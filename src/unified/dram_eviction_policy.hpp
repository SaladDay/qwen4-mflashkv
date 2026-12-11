#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "../mflash_unified.h"
#include "pt_delta_builder.hpp"

namespace mflash_unified {

// Per-QSA-layer Tier-1 Pinned DRAM slot manager.
// Features:
//  - Strict HBM <-> DRAM exclusion via remove_logical()
//  - Sparse __builtin_ctz ingestion from GPU L2 Touch Bitmap (local_vslot indexing)
//  - Pluggable EvictionPolicy: EVICT_2BIT_CLOCK, EVICT_EXACT_LRU, EVICT_S3_FIFO_LRU
//  - Monotonic uint64_t step_seq_ for Ghost window & 4-step dangling INT4 even-half pin protection
//  - Phase 2 Q1 zero-eviction neighbor admission via try_admit_neighbor_zero_evict()
class LayerDramPolicy {
public:
    static constexpr uint64_t kGhostWindowSteps = 256ULL;

    struct SlotMeta {
        int32_t owner_lidx = -1;
        uint32_t batch_pin_seq = 0U;
        uint64_t min_evict_step = 0ULL;
        int32_t prev = -1;
        int32_t next = -1;
        uint8_t freq = 0U;
        uint8_t queue_id = 0U; // 0 = free, 1 = SMALL/Probation, 2 = MAIN/Protected
    };

    uint64_t stat_evictions = 0ULL;
    uint64_t stat_ghost_hits = 0ULL;
    uint64_t stat_touched_ingests = 0ULL;
    uint64_t stat_neighbor_admits = 0ULL;
    uint64_t stat_neighbor_discards = 0ULL;

    void init(
        int32_t q_idx,
        uint32_t slots_per_layer,
        uint32_t max_logical_blks,
        EvictionPolicy policy
    ) {
        q_idx_ = q_idx;
        slots_per_layer_ = slots_per_layer;
        layer_base_ = static_cast<uint32_t>(q_idx) * slots_per_layer_;
        max_logical_blks_ = max_logical_blks;
        policy_ = policy;

        small_cap_ = (slots_per_layer_ > 0U)
                         ? std::max<uint32_t>(1U, (slots_per_layer_ * 15U) / 100U)
                         : 0U;
        main_cap_ = (slots_per_layer_ > small_cap_) ? (slots_per_layer_ - small_cap_) : 0U;

        slots_.resize(slots_per_layer_);
        ghost_step_.resize(max_logical_blks_);
        reset();
    }

    // Switching policy is valid after reset() (e.g., via mflash_u_reset_all + mflash_u_set_profile).
    void set_policy(EvictionPolicy policy) {
        policy_ = policy;
    }

    EvictionPolicy policy() const { return policy_; }
    uint32_t slots_per_layer() const { return slots_per_layer_; }
    uint64_t step_seq() const { return step_seq_; }

    void reset() {
        for (SlotMeta &s : slots_) {
            s = SlotMeta{};
        }
        std::fill(ghost_step_.begin(), ghost_step_.end(), 0ULL);
        free_list_.clear();
        free_cursor_ = 0U;
        clock_hand_ = 0U;
        small_head_ = -1;
        small_tail_ = -1;
        small_size_ = 0U;
        main_head_ = -1;
        main_tail_ = -1;
        main_size_ = 0U;
        step_seq_ = 1ULL;

        stat_evictions = 0ULL;
        stat_ghost_hits = 0ULL;
        stat_touched_ingests = 0ULL;
        stat_neighbor_admits = 0ULL;
        stat_neighbor_discards = 0ULL;
    }

    uint64_t advance_step() {
        return ++step_seq_;
    }

    bool has_free_slot() const {
        return !free_list_.empty() || (free_cursor_ < slots_per_layer_);
    }

    void pin_logical_until(int32_t lidx, uint64_t until_step, const int32_t *h_pt_layer) {
        if (lidx < 0 || static_cast<uint32_t>(lidx) >= max_logical_blks_) return;
        const int32_t pte = h_pt_layer[lidx];
        if (pte < 0 || (pte & MFLASH_U_PTE_TIER_DRAM_BIT) == 0) return;
        const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
        if (gslot < layer_base_) return;
        const uint32_t lslot = gslot - layer_base_;
        if (lslot < slots_per_layer_ && slots_[lslot].owner_lidx == lidx) {
            if (slots_[lslot].min_evict_step < until_step) {
                slots_[lslot].min_evict_step = until_step;
            }
        }
    }

    void unpin_logical(int32_t lidx, const int32_t *h_pt_layer) {
        if (lidx < 0 || static_cast<uint32_t>(lidx) >= max_logical_blks_) return;
        const int32_t pte = h_pt_layer[lidx];
        if (pte < 0 || (pte & MFLASH_U_PTE_TIER_DRAM_BIT) == 0) return;
        const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
        if (gslot < layer_base_) return;
        const uint32_t lslot = gslot - layer_base_;
        if (lslot < slots_per_layer_ && slots_[lslot].owner_lidx == lidx) {
            slots_[lslot].min_evict_step = 0ULL;
        }
    }

    // Enforces strict HBM ∩ DRAM = empty when admitting a block to Tier-0 HBM.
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
            detach_slot(static_cast<int32_t>(lslot));
            slots_[lslot] = SlotMeta{};
            free_list_.push_back(lslot);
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

                if (policy_ == EVICT_EXACT_LRU || policy_ == EVICT_S3_FIFO_LRU) {
                    if (sm.queue_id == 2 && static_cast<int32_t>(lslot) != main_head_) {
                        dll_unlink(main_head_, main_tail_, main_size_, static_cast<int32_t>(lslot));
                        dll_push_head(main_head_, main_tail_, main_size_, static_cast<int32_t>(lslot));
                    }
                }
            }
        }
        stat_touched_ingests += touched_cnt;
    }

    // Allocates a Tier-1 DRAM slot for lidx (global slot returned, -1 if budget == 0).
    // If h_pt_layer[lidx] already resides in DRAM, refreshes and returns its existing slot.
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

        const uint64_t g_step = ghost_step_[static_cast<size_t>(lidx)];
        const bool is_ghost =
            (policy_ == EVICT_S3_FIFO_LRU) && (g_step != 0ULL) &&
            ((step_seq_ - g_step) <= kGhostWindowSteps);

        // 1. Free slot path
        int32_t free_lslot = pop_free_slot();
        if (free_lslot >= 0) {
            install_slot(static_cast<uint32_t>(free_lslot), lidx, pin_seq, init_freq, is_ghost,
                         /*prefer_main_on_free=*/(is_ghost || main_size_ < main_cap_),
                         h_pt_layer, delta);
            return static_cast<int32_t>(layer_base_ + static_cast<uint32_t>(free_lslot));
        }

        // 2. Eviction path
        int32_t victim_lslot = -1;
        if (policy_ == EVICT_2BIT_CLOCK) {
            victim_lslot = evict_clock(pin_seq);
        } else if (policy_ == EVICT_EXACT_LRU) {
            victim_lslot = evict_lru_tail(pin_seq);
        } else {
            victim_lslot = evict_s3_fifo(pin_seq, is_ghost);
        }

        if (victim_lslot < 0) return -1;
        const int32_t old_lidx = retire_victim(static_cast<uint32_t>(victim_lslot), h_pt_layer, delta);
        if (out_evicted_lidx) *out_evicted_lidx = old_lidx;

        install_slot(static_cast<uint32_t>(victim_lslot), lidx, pin_seq, init_freq, is_ghost,
                     /*prefer_main_on_free=*/is_ghost, h_pt_layer, delta);
        return static_cast<int32_t>(layer_base_ + static_cast<uint32_t>(victim_lslot));
    }

    // Phase 2 Q1: Post-Doorbell zero-eviction neighbor admission for FMT_SYM_INT4_2K (lidx ^ 1).
    // Admits with init_freq = 0 ONLY when a free slot or an unpinned freq==0 Probation tail exists;
    // under hot/full cache pressure, strictly discards without displacing resident blocks.
    int32_t try_admit_neighbor_zero_evict(
        int32_t neighbor_lidx,
        uint32_t pin_seq,
        int32_t *h_pt_layer,
        LayerPtDeltaBuilder *delta,
        int32_t *out_evicted_lidx = nullptr
    ) {
        if (out_evicted_lidx) *out_evicted_lidx = -1;
        if (slots_per_layer_ == 0U || neighbor_lidx < 0 ||
            static_cast<uint32_t>(neighbor_lidx) >= max_logical_blks_) {
            ++stat_neighbor_discards;
            return -1;
        }
        // Skip if already resident in Tier-0 HBM or Tier-1 DRAM
        if (h_pt_layer[neighbor_lidx] >= 0) {
            return -1;
        }

        int32_t free_lslot = pop_free_slot();
        if (free_lslot >= 0) {
            const bool to_main = (policy_ != EVICT_S3_FIFO_LRU) || (main_size_ < main_cap_);
            install_slot(static_cast<uint32_t>(free_lslot), neighbor_lidx, pin_seq, 0U,
                         /*is_ghost=*/false, to_main, h_pt_layer, delta);
            ++stat_neighbor_admits;
            return static_cast<int32_t>(layer_base_ + static_cast<uint32_t>(free_lslot));
        }

        if (policy_ == EVICT_S3_FIFO_LRU && small_size_ > 0U && small_head_ >= 0) {
            // Q1: Check ONLY the oldest Probation FIFO entry (small_head_); discard if hot or pinned.
            const SlotMeta &sm = slots_[static_cast<uint32_t>(small_head_)];
            if (sm.freq == 0U && !is_protected(sm, pin_seq)) {
                const int32_t victim = small_head_;
                detach_slot(victim);
                const int32_t old_lidx =
                    retire_victim(static_cast<uint32_t>(victim), h_pt_layer, delta);
                if (out_evicted_lidx) *out_evicted_lidx = old_lidx;
                install_slot(static_cast<uint32_t>(victim), neighbor_lidx, pin_seq, 0U,
                             /*is_ghost=*/false, /*prefer_main_on_free=*/false, h_pt_layer,
                             delta);
                ++stat_neighbor_admits;
                return static_cast<int32_t>(layer_base_ + static_cast<uint32_t>(victim));
            }
        }

        ++stat_neighbor_discards;
        return -1;
    }

private:
    bool is_protected(const SlotMeta &sm, uint32_t pin_seq) const {
        if (pin_seq != 0U && sm.batch_pin_seq == pin_seq) return true;
        if (step_seq_ < sm.min_evict_step) return true;
        return false;
    }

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

    void dll_push_head(int32_t &head, int32_t &tail, uint32_t &sz, int32_t id) {
        slots_[static_cast<uint32_t>(id)].prev = -1;
        slots_[static_cast<uint32_t>(id)].next = head;
        if (head >= 0) slots_[static_cast<uint32_t>(head)].prev = id;
        else tail = id;
        head = id;
        ++sz;
    }

    void dll_push_tail(int32_t &head, int32_t &tail, uint32_t &sz, int32_t id) {
        slots_[static_cast<uint32_t>(id)].next = -1;
        slots_[static_cast<uint32_t>(id)].prev = tail;
        if (tail >= 0) slots_[static_cast<uint32_t>(tail)].next = id;
        else head = id;
        tail = id;
        ++sz;
    }

    void dll_unlink(int32_t &head, int32_t &tail, uint32_t &sz, int32_t id) {
        const int32_t p = slots_[static_cast<uint32_t>(id)].prev;
        const int32_t n = slots_[static_cast<uint32_t>(id)].next;
        if (p >= 0) slots_[static_cast<uint32_t>(p)].next = n;
        else head = n;
        if (n >= 0) slots_[static_cast<uint32_t>(n)].prev = p;
        else tail = p;
        slots_[static_cast<uint32_t>(id)].prev = -1;
        slots_[static_cast<uint32_t>(id)].next = -1;
        --sz;
    }

    void detach_slot(int32_t id) {
        const uint8_t qid = slots_[static_cast<uint32_t>(id)].queue_id;
        if (qid == 1U) {
            dll_unlink(small_head_, small_tail_, small_size_, id);
        } else if (qid == 2U) {
            dll_unlink(main_head_, main_tail_, main_size_, id);
        }
        slots_[static_cast<uint32_t>(id)].queue_id = 0U;
    }

    int32_t retire_victim(uint32_t lslot, int32_t *h_pt_layer, LayerPtDeltaBuilder *delta) {
        const int32_t old_lidx = slots_[lslot].owner_lidx;
        if (old_lidx >= 0 && static_cast<uint32_t>(old_lidx) < max_logical_blks_) {
            if ((h_pt_layer[old_lidx] & MFLASH_U_PTE_TIER_DRAM_BIT) != 0) {
                h_pt_layer[old_lidx] = -1;
                if (delta) delta->mark_dirty(old_lidx);
            }
            ghost_step_[static_cast<size_t>(old_lidx)] = step_seq_;
            ++stat_evictions;
        }
        slots_[lslot].owner_lidx = -1;
        slots_[lslot].min_evict_step = 0ULL;
        slots_[lslot].batch_pin_seq = 0U;
        slots_[lslot].freq = 0U;
        return old_lidx;
    }

    void install_slot(
        uint32_t lslot,
        int32_t lidx,
        uint32_t pin_seq,
        uint8_t init_freq,
        bool is_ghost,
        bool prefer_main,
        int32_t *h_pt_layer,
        LayerPtDeltaBuilder *delta
    ) {
        SlotMeta &sm = slots_[lslot];
        sm.owner_lidx = lidx;
        sm.batch_pin_seq = pin_seq;
        sm.min_evict_step = 0ULL;
        sm.freq = init_freq;
        sm.prev = -1;
        sm.next = -1;

        h_pt_layer[lidx] =
            MFLASH_U_PTE_TIER_DRAM_BIT | static_cast<int32_t>(layer_base_ + lslot);
        if (delta) delta->mark_dirty(lidx);

        if (is_ghost) {
            ghost_step_[static_cast<size_t>(lidx)] = 0ULL;
            ++stat_ghost_hits;
        }

        if (policy_ == EVICT_2BIT_CLOCK) {
            sm.queue_id = 2U;
        } else if (policy_ == EVICT_EXACT_LRU || prefer_main) {
            sm.queue_id = 2U;
            dll_push_head(main_head_, main_tail_, main_size_, static_cast<int32_t>(lslot));
        } else {
            sm.queue_id = 1U;
            dll_push_tail(small_head_, small_tail_, small_size_, static_cast<int32_t>(lslot));
        }
    }

    int32_t evict_clock(uint32_t pin_seq) {
        const uint32_t max_scan = slots_per_layer_ * 4U;
        uint32_t hand = clock_hand_;
        for (uint32_t step = 0U; step < max_scan; ++step) {
            SlotMeta &sm = slots_[hand];
            const uint32_t next_hand = (hand + 1U < slots_per_layer_) ? (hand + 1U) : 0U;
            if (!is_protected(sm, pin_seq)) {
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

    int32_t find_unpinned_tail(int32_t tail, uint32_t pin_seq, bool honor_min_step) const {
        int32_t cur = tail;
        while (cur >= 0) {
            const SlotMeta &sm = slots_[static_cast<uint32_t>(cur)];
            const bool batch_ok = (pin_seq == 0U || sm.batch_pin_seq != pin_seq);
            const bool step_ok = !honor_min_step || (step_seq_ >= sm.min_evict_step);
            if (batch_ok && step_ok) return cur;
            cur = sm.prev;
        }
        return -1;
    }

    int32_t find_unpinned_head(int32_t head, uint32_t pin_seq, bool honor_min_step) const {
        int32_t cur = head;
        while (cur >= 0) {
            const SlotMeta &sm = slots_[static_cast<uint32_t>(cur)];
            const bool batch_ok = (pin_seq == 0U || sm.batch_pin_seq != pin_seq);
            const bool step_ok = !honor_min_step || (step_seq_ >= sm.min_evict_step);
            if (batch_ok && step_ok) return cur;
            cur = sm.next;
        }
        return -1;
    }

    int32_t evict_lru_tail(uint32_t pin_seq) {
        int32_t victim = find_unpinned_tail(main_tail_, pin_seq, true);
        if (victim >= 0) detach_slot(victim);
        return victim;
    }

    int32_t evict_s3_fifo(uint32_t pin_seq, bool is_ghost) {
        if (is_ghost || small_size_ == 0U) {
            int32_t victim = find_unpinned_tail(main_tail_, pin_seq, true);
            if (victim < 0) victim = find_unpinned_head(small_head_, pin_seq, true);
            if (victim >= 0) detach_slot(victim);
            return victim;
        }

        // Scan SMALL from oldest (head) forward: evict freq==0, promote freq>0 to MAIN head.
        uint32_t budget = small_size_ + 1U;
        while (small_size_ > 0U && budget-- > 0U) {
            int32_t cand = find_unpinned_head(small_head_, pin_seq, true);
            if (cand < 0) break;
            if (slots_[static_cast<uint32_t>(cand)].freq == 0U) {
                detach_slot(cand);
                return cand;
            }
            // Promote hot SMALL survivor to MAIN head
            dll_unlink(small_head_, small_tail_, small_size_, cand);
            slots_[static_cast<uint32_t>(cand)].queue_id = 2U;
            slots_[static_cast<uint32_t>(cand)].freq = 0U;
            dll_push_head(main_head_, main_tail_, main_size_, cand);

            if (main_size_ > main_cap_) {
                int32_t mv = find_unpinned_tail(main_tail_, pin_seq, true);
                if (mv >= 0) {
                    detach_slot(mv);
                    return mv;
                }
            }
        }

        int32_t victim = find_unpinned_tail(main_tail_, pin_seq, true);
        if (victim < 0) victim = find_unpinned_head(small_head_, pin_seq, true);
        if (victim >= 0) detach_slot(victim);
        return victim;
    }

    int32_t q_idx_ = 0;
    uint32_t slots_per_layer_ = 0U;
    uint32_t layer_base_ = 0U;
    uint32_t max_logical_blks_ = 0U;
    EvictionPolicy policy_ = EVICT_2BIT_CLOCK;
    uint32_t small_cap_ = 0U;
    uint32_t main_cap_ = 0U;

    std::vector<SlotMeta> slots_;
    std::vector<uint64_t> ghost_step_;
    std::vector<uint32_t> free_list_;
    uint32_t free_cursor_ = 0U;
    uint32_t clock_hand_ = 0U;

    int32_t small_head_ = -1;
    int32_t small_tail_ = -1;
    uint32_t small_size_ = 0U;
    int32_t main_head_ = -1;
    int32_t main_tail_ = -1;
    uint32_t main_size_ = 0U;
    uint64_t step_seq_ = 1ULL;
};

} // namespace mflash_unified
