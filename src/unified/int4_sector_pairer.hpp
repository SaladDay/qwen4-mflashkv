#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../mflash_unified.h"

namespace mflash_unified {

// Phase 2 M1 Convention #1: FMT_SYM_INT4_2K requires max_logical_blks aligned up to an even count
// so no 4 KiB sector spans across adjacent QSA layers (q_idx and q_idx + 1).
constexpr uint32_t mflash_u_align_logical_blks(int32_t fmt, uint32_t n) {
    return (fmt == FMT_SYM_INT4_2K) ? ((n + 1U) & ~1U) : n;
}

// Phase 2 Section 8 Constraint #1:
// FMT_SYM_INT4_2K pairs adjacent logical blocks (2k, 2k+1) into one 4 KiB O_DIRECT sector.
// Because Decode produces one 2 KiB block every 4 tokens, even halves are staged per (req_slot, q_idx)
// until their matching odd partner completes or drain_dangling_halves() zero-pads on session save/drain.
class Int4SectorPairer {
public:
    void init(uint32_t max_bs, uint32_t num_layers, uint32_t max_logical_blks) {
        max_bs_ = max_bs;
        num_layers_ = num_layers;
        max_logical_blks_ = mflash_u_align_logical_blks(FMT_SYM_INT4_2K, max_logical_blks);
        const size_t n_slots = static_cast<size_t>(max_bs_) * static_cast<size_t>(num_layers_);
        even_lidx_.assign(n_slots, -1);
        even_buf_.assign(n_slots * static_cast<size_t>(MFLASH_U_INT4_BLOCK_BYTES), 0U);
    }

    uint32_t aligned_max_logical_blks() const { return max_logical_blks_; }

    void reset() {
        std::fill(even_lidx_.begin(), even_lidx_.end(), -1);
    }

    void reset_request(int32_t req_slot) {
        if (req_slot < 0 || static_cast<uint32_t>(req_slot) >= max_bs_) return;
        for (uint32_t q = 0U; q < num_layers_; ++q) {
            even_lidx_[slot_index(req_slot, static_cast<int32_t>(q))] = -1;
        }
    }

    // Seed trailing even 2 KiB half if Prefill ended on an odd logical block count.
    void seed_prefill_trailing_even(
        int32_t req_slot,
        int32_t q_idx,
        int32_t even_lidx,
        const uint8_t *data_2k
    ) {
        if (!valid_coord(req_slot, q_idx) || even_lidx < 0 || (even_lidx & 1) != 0) return;
        const size_t idx = slot_index(req_slot, q_idx);
        even_lidx_[idx] = even_lidx;
        std::memcpy(&even_buf_[idx * MFLASH_U_INT4_BLOCK_BYTES], data_2k, MFLASH_U_INT4_BLOCK_BYTES);
    }

    bool has_dangling_even(int32_t req_slot, int32_t q_idx, int32_t *out_lidx = nullptr) const {
        if (!valid_coord(req_slot, q_idx)) return false;
        const int32_t lidx = even_lidx_[slot_index(req_slot, q_idx)];
        if (out_lidx) *out_lidx = lidx;
        return lidx >= 0;
    }

    // Submits a completed 2 KiB Decode block.
    // Returns false when lidx is even (staged internally; caller should pin lidx for 4 steps).
    // Returns true when a full 4 KiB sector is ready in out_sector_4k at *out_lba_4k; if a matching
    // staged even half completed, *out_completed_even_lidx is set so the caller can release its pin.
    bool submit_decode_2k(
        int32_t req_slot,
        int32_t q_idx,
        int32_t lidx,
        const uint8_t *data_2k,
        uint8_t *out_sector_4k,
        uint32_t *out_lba_4k,
        int32_t *out_completed_even_lidx = nullptr
    ) {
        if (out_completed_even_lidx) *out_completed_even_lidx = -1;
        if (!valid_coord(req_slot, q_idx) || lidx < 0 || data_2k == nullptr) return false;

        const size_t idx = slot_index(req_slot, q_idx);
        uint8_t *staged = &even_buf_[idx * MFLASH_U_INT4_BLOCK_BYTES];

        if ((lidx & 1) == 0) {
            even_lidx_[idx] = lidx;
            std::memcpy(staged, data_2k, MFLASH_U_INT4_BLOCK_BYTES);
            return false;
        }

        if (even_lidx_[idx] == lidx - 1) {
            std::memcpy(out_sector_4k, staged, MFLASH_U_INT4_BLOCK_BYTES);
            if (out_completed_even_lidx) *out_completed_even_lidx = even_lidx_[idx];
            even_lidx_[idx] = -1;
        } else {
            std::memset(out_sector_4k, 0, MFLASH_U_INT4_BLOCK_BYTES);
        }
        std::memcpy(out_sector_4k + MFLASH_U_INT4_BLOCK_BYTES, data_2k, MFLASH_U_INT4_BLOCK_BYTES);
        *out_lba_4k =
            mflash_u_logical_to_lba(FMT_SYM_INT4_2K, max_logical_blks_, q_idx, lidx, nullptr);
        return true;
    }

    // Zero-pads all remaining dangling even halves for O_DIRECT flush in drain_flushes / save_session.
    // FlushFn signature: void(int32_t req_slot, int32_t q_idx, int32_t even_lidx, uint32_t lba_4k, const uint8_t *sector_4k)
    template <typename FlushFn>
    uint32_t drain_dangling_halves(FlushFn &&flush_fn) {
        uint8_t sector_4k[MFLASH_U_SECTOR_BYTES];
        uint32_t drained = 0U;
        for (uint32_t r = 0U; r < max_bs_; ++r) {
            for (uint32_t q = 0U; q < num_layers_; ++q) {
                const size_t idx = slot_index(static_cast<int32_t>(r), static_cast<int32_t>(q));
                const int32_t ev_lidx = even_lidx_[idx];
                if (ev_lidx < 0) continue;

                std::memcpy(sector_4k, &even_buf_[idx * MFLASH_U_INT4_BLOCK_BYTES],
                            MFLASH_U_INT4_BLOCK_BYTES);
                std::memset(sector_4k + MFLASH_U_INT4_BLOCK_BYTES, 0, MFLASH_U_INT4_BLOCK_BYTES);
                const uint32_t lba_4k = mflash_u_logical_to_lba(
                    FMT_SYM_INT4_2K, max_logical_blks_, static_cast<int32_t>(q), ev_lidx, nullptr);
                flush_fn(static_cast<int32_t>(r), static_cast<int32_t>(q), ev_lidx, lba_4k,
                         sector_4k);
                even_lidx_[idx] = -1;
                ++drained;
            }
        }
        return drained;
    }

private:
    bool valid_coord(int32_t req_slot, int32_t q_idx) const {
        return req_slot >= 0 && static_cast<uint32_t>(req_slot) < max_bs_ &&
               q_idx >= 0 && static_cast<uint32_t>(q_idx) < num_layers_;
    }

    size_t slot_index(int32_t req_slot, int32_t q_idx) const {
        return static_cast<size_t>(req_slot) * static_cast<size_t>(num_layers_) +
               static_cast<size_t>(q_idx);
    }

    uint32_t max_bs_ = 0U;
    uint32_t num_layers_ = 0U;
    uint32_t max_logical_blks_ = 0U;
    std::vector<int32_t> even_lidx_;
    std::vector<uint8_t> even_buf_;
};

} // namespace mflash_unified
