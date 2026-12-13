#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "../mflash_unified.h"
#include "pt_delta_builder.hpp"

namespace mflash_unified {

// Per-QSA-layer Tier-1 (L2) Pinned DRAM slot manager.
// Features:
//  - Strict L1 HBM <-> L2 DRAM exclusion via remove_logical()
//  - Sparse __builtin_ctz ingestion from GPU L2 Touch Bitmap (local_vslot indexing)
//  - 2-bit CLOCK eviction with 2-hit admission doorkeeper (ac >= 2 at call sites)
class LayerDramPolicy {
public:
    struct SlotMeta {
        int32_t owner_lidx = -1;
        uint32_t batch_pin_seq = 0U;
        uint8_t freq = 0U;
    };

    uint64_t stat_evictions = 0ULL;
    uint64_t stat_touched_ingests = 0ULL;

    void init(int32_t q_idx, uint32_t slots_per_layer, uint32_t max_logical_blks) {
        q_idx_ = q_idx;
        slots_per_layer_ = slots_per_layer;
        layer_base_ = static_cast<uint32_t>(q_idx) * slots_per_layer_;
        max_logical_blks_ = max_logical_blks;
        slots_.resize(slots_per_layer_);
        reset();
    }

    uint32_t slots_per_layer() const { return slots_per_layer_; }
    int32_t slot_owner_lidx(uint32_t lslot) const {
        return (lslot < slots_per_layer_) ? slots_[lslot].owner_lidx : -1;
    }

    void reset() {
        for (SlotMeta &s : slots_) {
            s = SlotMeta{};
        }
        free_list_.clear();
        free_cursor_ = 0U;
        clock_hand_ = 0U;
        stat_evictions = 0ULL;
        stat_touched_ingests = 0ULL;
    }

    bool has_free_slot() const {
        return !free_list_.empty() || (free_cursor_ < slots_per_layer_);
    }

    // Enforces strict L1 HBM ∩ L2 DRAM = empty when admitting a block to L1 HBM.
    void remove_logical(int32_t lidx, int32_t *h_pt_layer, LayerPtDeltaBuilder *delta) {
        if (lidx < 0 || static_cast<uint32_t>(lidx) >= max_logical_blks_) return;
        const int32_t pte = h_pt_layer[lidx];
        if (pte < 0 || (pte & MFLASH_U_PTE_TIER_DRAM_BIT) == 0) return;

        const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
        h_pt_layer[lidx] = -1;
        if (delta) delta->mark_dirty(lidx);

        if (gslot < layer_base_) return;
        const uint32_t lslot = gslot - layer_base_;
        if (lslot < slots_per_layer_ && slots_[lslot].owner_lidx == lidx) {
            slots_[lslot] = SlotMeta{};
            free_list_.push_back(lslot);
        }
    }

    struct RemovedSlotSnapshot {
        bool valid = false;
        uint32_t lslot = 0U;
        int32_t prev_pte = -1;
        SlotMeta prev_meta{};
    };

    RemovedSlotSnapshot remove_logical_with_undo(int32_t lidx, int32_t *h_pt_layer, LayerPtDeltaBuilder *delta) {
        RemovedSlotSnapshot snap{};
        if (lidx < 0 || static_cast<uint32_t>(lidx) >= max_logical_blks_) return snap;
        const int32_t pte = h_pt_layer[lidx];
        if (pte < 0 || (pte & MFLASH_U_PTE_TIER_DRAM_BIT) == 0) return snap;

        snap.prev_pte = pte;
        const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
        h_pt_layer[lidx] = -1;
        if (delta) delta->mark_dirty(lidx);

        if (gslot < layer_base_) return snap;
        const uint32_t lslot = gslot - layer_base_;
        if (lslot < slots_per_layer_ && slots_[lslot].owner_lidx == lidx) {
            snap.valid = true;
            snap.lslot = lslot;
            snap.prev_meta = slots_[lslot];
            slots_[lslot] = SlotMeta{};
            free_list_.push_back(lslot);
        }
        return snap;
    }

    void restore_removed_slot(const RemovedSlotSnapshot &snap, int32_t *h_pt_layer) {
        if (!snap.valid || snap.lslot >= slots_per_layer_) return;
        for (auto it = free_list_.rbegin(); it != free_list_.rend(); ++it) {
            if (*it == snap.lslot) {
                free_list_.erase(std::next(it).base());
                break;
            }
        }
        slots_[snap.lslot] = snap.prev_meta;
        if (snap.prev_meta.owner_lidx >= 0 && static_cast<uint32_t>(snap.prev_meta.owner_lidx) < max_logical_blks_) {
            h_pt_layer[snap.prev_meta.owner_lidx] = snap.prev_pte;
        }
    }

    // Sparse scan of non-zero uint32 words flushed from d_dram_touched_bits[q_idx].
    void ingest_touch_bitmap(const uint32_t *h_touched_bits, uint32_t touched_words, uint32_t pin_seq) {
        if (slots_per_layer_ == 0U || h_touched_bits == nullptr) return;
        const uint32_t max_words = std::min<uint32_t>(touched_words, (slots_per_layer_ + 31U) >> 5);
        uint64_t touched_cnt = 0ULL;

        for (uint32_t w = 0U; w < max_words; ++w) {
            uint32_t word = h_touched_bits[w];
            while (word != 0U) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(word));
                word &= (word - 1U);
                const uint32_t lslot = (w << 5) | bit;
                if (lslot >= slots_per_layer_) continue;

                SlotMeta &sm = slots_[lslot];
                if (sm.owner_lidx < 0) continue;
                ++touched_cnt;
                if (pin_seq != 0U) sm.batch_pin_seq = pin_seq;
                if (sm.freq < 3U) ++sm.freq;
            }
        }
        stat_touched_ingests += touched_cnt;
    }

    // Allocates an L2 DRAM slot for lidx (returns global slot, or -1 if budget == 0 or all pinned).
    int32_t alloc_and_insert(
        int32_t lidx,
        uint32_t pin_seq,
        uint8_t init_freq,
        int32_t *h_pt_layer,
        LayerPtDeltaBuilder *delta,
        int32_t *out_evicted_lidx = nullptr
    ) {
        if (out_evicted_lidx) *out_evicted_lidx = -1;
        if (slots_per_layer_ == 0U || lidx < 0 || static_cast<uint32_t>(lidx) >= max_logical_blks_) {
            return -1;
        }
        if (init_freq > 3U) init_freq = 3U;

        const int32_t existing = h_pt_layer[lidx];
        if (existing >= 0 && (existing & MFLASH_U_PTE_TIER_DRAM_BIT) != 0) {
            const uint32_t gslot = static_cast<uint32_t>(existing & MFLASH_U_PTE_SLOT_MASK);
            if (gslot >= layer_base_) {
                const uint32_t lslot = gslot - layer_base_;
                if (lslot < slots_per_layer_ && slots_[lslot].owner_lidx == lidx) {
                    if (pin_seq != 0U) slots_[lslot].batch_pin_seq = pin_seq;
                    if (slots_[lslot].freq < init_freq) slots_[lslot].freq = init_freq;
                    return static_cast<int32_t>(gslot);
                }
            }
        }

        int32_t target_lslot = pop_free_slot();
        if (target_lslot < 0) {
            target_lslot = evict_clock(pin_seq);
            if (target_lslot < 0) return -1;
            const int32_t old_lidx = retire_victim(static_cast<uint32_t>(target_lslot), h_pt_layer, delta);
            if (out_evicted_lidx) *out_evicted_lidx = old_lidx;
        }

        SlotMeta &sm = slots_[static_cast<uint32_t>(target_lslot)];
        sm.owner_lidx = lidx;
        sm.batch_pin_seq = pin_seq;
        sm.freq = init_freq;

        const uint32_t gslot = layer_base_ + static_cast<uint32_t>(target_lslot);
        h_pt_layer[lidx] = MFLASH_U_PTE_TIER_DRAM_BIT | static_cast<int32_t>(gslot);
        if (delta) delta->mark_dirty(lidx);
        return static_cast<int32_t>(gslot);
    }

private:
    int32_t pop_free_slot() {
        if (!free_list_.empty()) {
            const uint32_t lslot = free_list_.back();
            free_list_.pop_back();
            return static_cast<int32_t>(lslot);
        }
        if (free_cursor_ < slots_per_layer_) {
            return static_cast<int32_t>(free_cursor_++);
        }
        return -1;
    }

    int32_t retire_victim(uint32_t lslot, int32_t *h_pt_layer, LayerPtDeltaBuilder *delta) {
        const int32_t old_lidx = slots_[lslot].owner_lidx;
        if (old_lidx >= 0 && static_cast<uint32_t>(old_lidx) < max_logical_blks_) {
            if ((h_pt_layer[old_lidx] & MFLASH_U_PTE_TIER_DRAM_BIT) != 0) {
                h_pt_layer[old_lidx] = -1;
                if (delta) delta->mark_dirty(old_lidx);
            }
            ++stat_evictions;
        }
        slots_[lslot] = SlotMeta{};
        return old_lidx;
    }

    int32_t evict_clock(uint32_t pin_seq) {
        const uint32_t max_scan = slots_per_layer_ * 4U;
        uint32_t hand = clock_hand_;
        for (uint32_t step = 0U; step < max_scan; ++step) {
            SlotMeta &sm = slots_[hand];
            const uint32_t next_hand = (hand + 1U < slots_per_layer_) ? (hand + 1U) : 0U;
            if (pin_seq == 0U || sm.batch_pin_seq != pin_seq) {
                if (sm.freq == 0U) {
                    clock_hand_ = next_hand;
                    return static_cast<int32_t>(hand);
                }
                --sm.freq;
            }
            hand = next_hand;
        }
        return -1;
    }

    int32_t q_idx_ = 0;
    uint32_t slots_per_layer_ = 0U;
    uint32_t layer_base_ = 0U;
    uint32_t max_logical_blks_ = 0U;

    std::vector<SlotMeta> slots_;
    std::vector<uint32_t> free_list_;
    uint32_t free_cursor_ = 0U;
    uint32_t clock_hand_ = 0U;
};

} // namespace mflash_unified
