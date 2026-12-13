#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "../mflash_unified.h"

namespace mflash_unified {

// Per-QSA-layer deduplicating page-table delta tracker.
// Guarantees each logical block lidx appears at most once per step in UnifiedLayerDoorbell::pt_deltas,
// eliminating inter-thread write races when 256 GPU threads patch d_page_table in parallel.
class LayerPtDeltaBuilder {
public:
    void init(uint32_t max_logical_blks) {
        max_logical_blks_ = max_logical_blks;
        dirty_mark_.assign(max_logical_blks_, 0U);
        dirty_lidxs_.clear();
        dirty_lidxs_.reserve(4096U);
    }

    void reset() {
        for (int32_t lidx : dirty_lidxs_) {
            if (lidx >= 0 && static_cast<uint32_t>(lidx) < max_logical_blks_) {
                dirty_mark_[static_cast<size_t>(lidx)] = 0U;
            }
        }
        dirty_lidxs_.clear();
    }

    void mark_dirty(int32_t lidx) {
        if (lidx < 0 || static_cast<uint32_t>(lidx) >= max_logical_blks_) return;
        const size_t idx = static_cast<size_t>(lidx);
        if (dirty_mark_[idx] == 0U && dirty_lidxs_.size() < static_cast<size_t>(MFLASH_U_MAX_PT_DELTAS)) {
            dirty_mark_[idx] = 1U;
            dirty_lidxs_.push_back(lidx);
        }
    }

    uint32_t pending_count() const {
        return static_cast<uint32_t>(dirty_lidxs_.size());
    }

    void rollback_to(uint32_t prev_count) {
        while (dirty_lidxs_.size() > static_cast<size_t>(prev_count)) {
            const int32_t lidx = dirty_lidxs_.back();
            dirty_lidxs_.pop_back();
            if (lidx >= 0 && static_cast<uint32_t>(lidx) < max_logical_blks_) {
                dirty_mark_[static_cast<size_t>(lidx)] = 0U;
            }
        }
    }

    bool has_room(uint32_t need = 1U) const {
        return dirty_lidxs_.size() + static_cast<size_t>(need) <= static_cast<size_t>(MFLASH_U_MAX_PT_DELTAS);
    }

    // Materialize deduplicated 8-byte PtDelta records directly into UnifiedLayerDoorbell.
    uint32_t flush_to_doorbell(const int32_t *h_pt_layer, UnifiedLayerDoorbell *db) {
        uint32_t n = static_cast<uint32_t>(dirty_lidxs_.size());
        if (n > static_cast<uint32_t>(MFLASH_U_MAX_PT_DELTAS)) {
            n = static_cast<uint32_t>(MFLASH_U_MAX_PT_DELTAS);
        }
        uint32_t out_idx = 0U;
        for (uint32_t i = 0U; i < static_cast<uint32_t>(dirty_lidxs_.size()); ++i) {
            const int32_t lidx = dirty_lidxs_[i];
            if (lidx >= 0 && static_cast<uint32_t>(lidx) < max_logical_blks_) {
                const size_t idx = static_cast<size_t>(lidx);
                dirty_mark_[idx] = 0U;
                if (out_idx < n) {
                    db->pt_deltas[out_idx].lidx = lidx;
                    db->pt_deltas[out_idx].new_pte = h_pt_layer[idx];
                    ++out_idx;
                }
            }
        }
        dirty_lidxs_.clear();
        db->pt_delta_count = out_idx;
        return out_idx;
    }

private:
    uint32_t max_logical_blks_ = 0U;
    std::vector<uint8_t> dirty_mark_;
    std::vector<int32_t> dirty_lidxs_;
};

} // namespace mflash_unified
