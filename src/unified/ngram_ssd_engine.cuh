#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../mflash_unified.h"

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

namespace mflash_unified {

constexpr uint32_t MFLASH_U_NGRAM_EMPTY_TAG = 0xFFFFFFFFU;

MFLASH_U_HD uint32_t ngram_mix32(uint64_t x) {
    uint32_t h = static_cast<uint32_t>(x ^ (x >> 32));
    h ^= h >> 16;
    h *= 0x85ebca6bU;
    h ^= h >> 13;
    h *= 0xc2b2ae35U;
    h ^= h >> 16;
    return h;
}

struct alignas(8) NgramTagDelta {
    uint32_t slot;
    uint32_t new_tag;
};

struct alignas(4096) NgramDoorbell {
    volatile uint64_t posted_seq;
    volatile uint64_t ready_seq;
    uint32_t n_rows;
    volatile uint32_t miss_count;
    volatile uint32_t tag_delta_count;
    volatile uint32_t bypass;
    volatile uint32_t timeout_flag;
    uint32_t pad[5];
    alignas(16) uint32_t hit_slots[MFLASH_U_NGRAM_MAX_DECODE_ROWS];
    alignas(16) uint32_t miss_out_idx[MFLASH_U_NGRAM_MAX_DECODE_ROWS];
    alignas(16) int64_t miss_row_ids[MFLASH_U_NGRAM_MAX_DECODE_ROWS];
    alignas(16) NgramTagDelta tag_deltas[MFLASH_U_NGRAM_MAX_DECODE_ROWS];
    alignas(4096) uint8_t miss_fp8_out[MFLASH_U_NGRAM_MAX_DECODE_ROWS * MFLASH_U_NGRAM_ROW_BYTES];
};

static_assert(sizeof(NgramTagDelta) == 8, "NgramTagDelta must be 8 bytes");
static_assert(sizeof(NgramDoorbell) % 4096 == 0, "NgramDoorbell must be 4K aligned");
static_assert(offsetof(NgramDoorbell, hit_slots) % 16 == 0, "hit_slots 16B aligned");
static_assert(offsetof(NgramDoorbell, miss_row_ids) % 16 == 0, "miss_row_ids 16B aligned");
static_assert(offsetof(NgramDoorbell, tag_deltas) % 16 == 0, "tag_deltas 16B aligned");
static_assert(offsetof(NgramDoorbell, miss_fp8_out) % 4096 == 0, "miss_fp8_out 4K aligned");

// 4-Way Set-Associative 2-Bit CLOCK Cache with Current-Step Pinning & Deduplicated Tag Deltas
class NgramSetCache {
public:
    void init(uint64_t num_rows, uint64_t cache_bytes) {
        num_rows_ = num_rows;
        const uint64_t max_slots = cache_bytes / MFLASH_U_NGRAM_ROW_BYTES;
        uint64_t sets = max_slots / MFLASH_U_NGRAM_WAYS;
        uint32_t pow2_sets = 1U;
        while (static_cast<uint64_t>(pow2_sets) * 2ULL <= sets &&
               static_cast<uint64_t>(pow2_sets) * 2ULL <= (1ULL << 26)) {
            pow2_sets <<= 1;
        }
        if (sets == 0ULL) {
            num_sets_ = 0U;
            set_mask_ = 0U;
            total_slots_ = 0U;
        } else {
            num_sets_ = pow2_sets;
            set_mask_ = pow2_sets - 1U;
            total_slots_ = pow2_sets * MFLASH_U_NGRAM_WAYS;
        }
        h_tags_.assign(total_slots_, MFLASH_U_NGRAM_EMPTY_TAG);
        clock_bits_.assign(total_slots_, 0U);
        pin_seq_.assign(total_slots_, 0U);
        set_hand_.assign(num_sets_, 0U);
        dirty_words_.assign((total_slots_ + 31U) >> 5, 0U);
        dirty_slots_.clear();
        step_seq_ = 1U;
    }

    void reset() {
        std::fill(h_tags_.begin(), h_tags_.end(), MFLASH_U_NGRAM_EMPTY_TAG);
        std::fill(clock_bits_.begin(), clock_bits_.end(), 0U);
        std::fill(pin_seq_.begin(), pin_seq_.end(), 0U);
        std::fill(set_hand_.begin(), set_hand_.end(), 0U);
        std::fill(dirty_words_.begin(), dirty_words_.end(), 0U);
        dirty_slots_.clear();
        step_seq_ = 1U;
    }

    void advance_step() {
        ++step_seq_;
        if (step_seq_ == 0U) {
            std::fill(pin_seq_.begin(), pin_seq_.end(), 0U);
            step_seq_ = 1U;
        }
    }

    int32_t lookup_and_pin(uint64_t row_id) {
        if (total_slots_ == 0U || row_id >= num_rows_ || row_id >= static_cast<uint64_t>(MFLASH_U_NGRAM_EMPTY_TAG)) {
            return -1;
        }
        const uint32_t key = static_cast<uint32_t>(row_id);
        const uint32_t base = (ngram_mix32(row_id) & set_mask_) * MFLASH_U_NGRAM_WAYS;
        for (uint32_t w = 0U; w < MFLASH_U_NGRAM_WAYS; ++w) {
            const uint32_t slot = base + w;
            if (h_tags_[slot] == key) {
                pin_seq_[slot] = step_seq_;
                if (clock_bits_[slot] < 3U) ++clock_bits_[slot];
                return static_cast<int32_t>(slot);
            }
        }
        return -1;
    }

    bool pin_slot_if_valid(uint32_t slot) {
        if (slot >= total_slots_ || h_tags_[slot] == MFLASH_U_NGRAM_EMPTY_TAG) return false;
        pin_seq_[slot] = step_seq_;
        if (clock_bits_[slot] < 3U) ++clock_bits_[slot];
        return true;
    }

    // Returns cache slot index on insert/existing hit, or -1 if all 4 ways in the set are pinned in this step.
    int32_t insert_or_pin(uint64_t row_id, bool *out_inserted = nullptr, bool *out_evicted = nullptr) {
        if (out_inserted) *out_inserted = false;
        if (out_evicted) *out_evicted = false;
        if (total_slots_ == 0U || row_id >= num_rows_ || row_id >= static_cast<uint64_t>(MFLASH_U_NGRAM_EMPTY_TAG)) {
            return -1;
        }
        const uint32_t key = static_cast<uint32_t>(row_id);
        const uint32_t sidx = ngram_mix32(row_id) & set_mask_;
        const uint32_t base = sidx * MFLASH_U_NGRAM_WAYS;

        for (uint32_t w = 0U; w < MFLASH_U_NGRAM_WAYS; ++w) {
            const uint32_t slot = base + w;
            if (h_tags_[slot] == key) {
                pin_seq_[slot] = step_seq_;
                if (clock_bits_[slot] < 3U) ++clock_bits_[slot];
                return static_cast<int32_t>(slot);
            }
        }

        uint32_t hand = set_hand_[sidx] & 3U;
        for (uint32_t k = 0U; k < MFLASH_U_NGRAM_WAYS; ++k) {
            const uint32_t w = (hand + k) & 3U;
            const uint32_t slot = base + w;
            if (h_tags_[slot] == MFLASH_U_NGRAM_EMPTY_TAG) {
                set_hand_[sidx] = (w + 1U) & 3U;
                h_tags_[slot] = key;
                clock_bits_[slot] = 1U;
                pin_seq_[slot] = step_seq_;
                mark_dirty(slot);
                if (out_inserted) *out_inserted = true;
                return static_cast<int32_t>(slot);
            }
        }

        // 2-bit CLOCK over 4 ways (skipping any way pinned during step_seq_)
        for (uint32_t iter = 0U; iter < MFLASH_U_NGRAM_WAYS * 4U; ++iter) {
            const uint32_t slot = base + hand;
            const uint32_t next_h = (hand + 1U) & 3U;
            if (pin_seq_[slot] != step_seq_) {
                if (clock_bits_[slot] == 0U) {
                    set_hand_[sidx] = next_h;
                    h_tags_[slot] = key;
                    clock_bits_[slot] = 1U;
                    pin_seq_[slot] = step_seq_;
                    mark_dirty(slot);
                    if (out_inserted) *out_inserted = true;
                    if (out_evicted) *out_evicted = true;
                    return static_cast<int32_t>(slot);
                }
                --clock_bits_[slot];
            }
            hand = next_h;
        }
        return -1;
    }

    uint32_t flush_deltas(NgramTagDelta *out_deltas, uint32_t max_deltas) {
        uint32_t cnt = 0U;
        const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(dirty_slots_.size()), max_deltas);
        for (uint32_t i = 0U; i < lim; ++i) {
            const uint32_t slot = dirty_slots_[i];
            dirty_words_[slot >> 5] = 0U;
            out_deltas[cnt++] = {slot, h_tags_[slot]};
        }
        // Clear any leftover bits if capped
        for (uint32_t i = lim; i < static_cast<uint32_t>(dirty_slots_.size()); ++i) {
            dirty_words_[dirty_slots_[i] >> 5] = 0U;
        }
        dirty_slots_.clear();
        return cnt;
    }

    uint32_t flush_deltas(std::vector<NgramTagDelta> &out_deltas) {
        out_deltas.clear();
        out_deltas.reserve(dirty_slots_.size());
        for (uint32_t slot : dirty_slots_) {
            dirty_words_[slot >> 5] = 0U;
            out_deltas.push_back({slot, h_tags_[slot]});
        }
        dirty_slots_.clear();
        return static_cast<uint32_t>(out_deltas.size());
    }

    uint32_t num_sets() const { return num_sets_; }
    uint32_t set_mask() const { return set_mask_; }
    uint32_t total_slots() const { return total_slots_; }
    uint64_t num_rows() const { return num_rows_; }
    uint32_t cur_step_seq() const { return step_seq_; }
    const uint32_t *tags_data() const { return h_tags_.data(); }

private:
    void mark_dirty(uint32_t slot) {
        const uint32_t w = slot >> 5;
        const uint32_t bit = 1U << (slot & 31U);
        if ((dirty_words_[w] & bit) == 0U) {
            dirty_words_[w] |= bit;
            dirty_slots_.push_back(slot);
        }
    }

    uint64_t num_rows_ = 0ULL;
    uint32_t num_sets_ = 0U;
    uint32_t set_mask_ = 0U;
    uint32_t total_slots_ = 0U;
    uint32_t step_seq_ = 1U;
    std::vector<uint32_t> h_tags_;
    std::vector<uint8_t> clock_bits_;
    std::vector<uint32_t> pin_seq_;
    std::vector<uint8_t> set_hand_;
    std::vector<uint32_t> dirty_words_;
    std::vector<uint32_t> dirty_slots_;
};

#ifdef __CUDACC__

__device__ __forceinline__ uint16_t ngram_fp8_to_bf16_u16(uint8_t raw) {
    __nv_fp8_e4m3 f8;
    memcpy(&f8, &raw, 1);
    const __nv_bfloat16 bf = static_cast<__nv_bfloat16>(f8);
    uint16_t u16 = 0U;
    memcpy(&u16, &bf, 2);
    return u16;
}

__device__ __forceinline__ void ngram_convert_4fp8_to_bf16_store(
    uint32_t fp8_4bytes,
    uint16_t *__restrict__ dst_4bf16
) {
    const uint16_t b0 = ngram_fp8_to_bf16_u16(static_cast<uint8_t>(fp8_4bytes & 0xFFU));
    const uint16_t b1 = ngram_fp8_to_bf16_u16(static_cast<uint8_t>((fp8_4bytes >> 8) & 0xFFU));
    const uint16_t b2 = ngram_fp8_to_bf16_u16(static_cast<uint8_t>((fp8_4bytes >> 16) & 0xFFU));
    const uint16_t b3 = ngram_fp8_to_bf16_u16(static_cast<uint8_t>((fp8_4bytes >> 24) & 0xFFU));
    uint2 out;
    out.x = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
    out.y = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
    *reinterpret_cast<uint2 *>(dst_4bf16) = out;
}

__global__ void ngram_decode_prep_kernel(uint32_t n_rows, NgramDoorbell *__restrict__ db) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        db->n_rows = (n_rows <= MFLASH_U_NGRAM_MAX_DECODE_ROWS) ? n_rows : MFLASH_U_NGRAM_MAX_DECODE_ROWS;
        db->miss_count = 0U;
        db->tag_delta_count = 0U;
        db->bypass = 0U;
    }
}

// 1 warp (32 lanes) per row -> each lane loads 4 FP8 bytes (128B coalesced) and stores 4 BF16 elems (256B coalesced)
__global__ void ngram_decode_lookup_kernel(
    uint32_t n_rows,
    uint64_t num_rows,
    uint32_t set_mask,
    const int64_t *__restrict__ d_row_ids,
    const uint32_t *__restrict__ d_tags,
    const uint8_t *__restrict__ d_cache,
    NgramDoorbell *__restrict__ db,
    uint16_t *__restrict__ d_out_bf16
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp_in_cta = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t row_idx = static_cast<uint32_t>(blockIdx.x) * 8U + warp_in_cta;
    if (row_idx >= n_rows) return;

    uint32_t hit_slot = 0xFFFFFFFFU;
    int in_range = 0;
    if (lane == 0U) {
        const int64_t rid = d_row_ids[row_idx];
        if (rid >= 0 && static_cast<uint64_t>(rid) < num_rows &&
            static_cast<uint64_t>(rid) < static_cast<uint64_t>(MFLASH_U_NGRAM_EMPTY_TAG)) {
            in_range = 1;
            const uint32_t key = static_cast<uint32_t>(rid);
            const uint32_t set_idx = ngram_mix32(static_cast<uint64_t>(rid)) & set_mask;
            const uint4 tags4 = reinterpret_cast<const uint4 *>(d_tags)[set_idx];
            const uint32_t base = set_idx * MFLASH_U_NGRAM_WAYS;
            if (tags4.x == key) hit_slot = base + 0U;
            else if (tags4.y == key) hit_slot = base + 1U;
            else if (tags4.z == key) hit_slot = base + 2U;
            else if (tags4.w == key) hit_slot = base + 3U;

            db->hit_slots[row_idx] = hit_slot;
            if (hit_slot == 0xFFFFFFFFU) {
                const uint32_t m = atomicAdd(const_cast<uint32_t *>(&db->miss_count), 1U);
                if (m < MFLASH_U_NGRAM_MAX_DECODE_ROWS) {
                    db->miss_out_idx[m] = row_idx;
                    db->miss_row_ids[m] = rid;
                }
            }
        } else {
            db->hit_slots[row_idx] = 0xFFFFFFFFU;
        }
    }

    in_range = __shfl_sync(0xFFFFFFFFU, in_range, 0);
    hit_slot = __shfl_sync(0xFFFFFFFFU, hit_slot, 0);

    uint16_t *dst_row = d_out_bf16 + static_cast<size_t>(row_idx) * MFLASH_U_NGRAM_ROW_DIM + static_cast<size_t>(lane) * 4ULL;
    if (in_range == 0) {
        *reinterpret_cast<uint2 *>(dst_row) = uint2{0U, 0U};
        return;
    }
    if (hit_slot != 0xFFFFFFFFU) {
        const uint8_t *src = d_cache + static_cast<size_t>(hit_slot) * MFLASH_U_NGRAM_ROW_BYTES + static_cast<size_t>(lane) * 4ULL;
        const uint32_t fp8_4b = *reinterpret_cast<const uint32_t *>(src);
        ngram_convert_4fp8_to_bf16_store(fp8_4b, dst_row);
    }
}

__global__ void ngram_ring_doorbell_kernel(
    uint64_t *__restrict__ d_ngram_seq,
    NgramDoorbell *__restrict__ db,
    uint64_t *__restrict__ d_stat_gathers,
    uint64_t *__restrict__ d_stat_cache_hits,
    uint64_t *__restrict__ d_stat_decode_gathers
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint32_t n_rows = db->n_rows;
    const uint32_t mc = db->miss_count;
    if (d_stat_gathers != nullptr) *d_stat_gathers += static_cast<uint64_t>(n_rows);
    if (d_stat_decode_gathers != nullptr) *d_stat_decode_gathers += 1ULL;

    if (mc == 0U) {
        db->bypass = 1U;
        if (d_stat_cache_hits != nullptr) *d_stat_cache_hits += static_cast<uint64_t>(n_rows);
        return;
    }

    db->bypass = 0U;
    const uint64_t next_seq = (*d_ngram_seq) + 1ULL;
    *d_ngram_seq = next_seq;
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t *>(&db->posted_seq) = next_seq;
    __threadfence_system();
}

__global__ void ngram_wait_and_patch_kernel(
    const uint64_t *__restrict__ d_ngram_seq,
    NgramDoorbell *__restrict__ db,
    uint32_t *__restrict__ d_tags,
    uint32_t *__restrict__ d_timeout_flag
) {
    if (db->bypass != 0U) return;

    __shared__ uint32_t s_timed_out;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid == 0U) {
        s_timed_out = 0U;
        const uint64_t target = *d_ngram_seq;
        const volatile uint64_t *rseq = &db->ready_seq;
        const uint64_t t0 = clock64();
        constexpr uint64_t kTimeoutCycles = 12000000000ULL;
        while (*rseq < target) {
            if (clock64() - t0 > kTimeoutCycles) {
                s_timed_out = 1U;
                db->timeout_flag = 1U;
                if (d_timeout_flag != nullptr) *d_timeout_flag = 1U;
                break;
            }
#if __CUDA_ARCH__ >= 700
            __nanosleep(50);
#endif
        }
        __threadfence_system();
        if (db->timeout_flag != 0U) {
            s_timed_out = 1U;
            if (d_timeout_flag != nullptr) *d_timeout_flag = 1U;
        }
    }
    __syncthreads();
    if (s_timed_out != 0U) return;

    const uint32_t raw_dcnt = db->tag_delta_count;
    const uint32_t dcnt = (raw_dcnt <= MFLASH_U_NGRAM_MAX_DECODE_ROWS) ? raw_dcnt : MFLASH_U_NGRAM_MAX_DECODE_ROWS;
    for (uint32_t i = tid; i < dcnt; i += static_cast<uint32_t>(blockDim.x)) {
        const NgramTagDelta td = db->tag_deltas[i];
        d_tags[td.slot] = td.new_tag;
    }
}

__global__ void ngram_scatter_misses_kernel(
    const NgramDoorbell *__restrict__ db,
    const uint32_t *__restrict__ d_timeout_flag,
    uint16_t *__restrict__ d_out_bf16
) {
    if (db->bypass != 0U || (d_timeout_flag != nullptr && *d_timeout_flag != 0U)) return;
    const uint32_t raw_mc = db->miss_count;
    const uint32_t mc = (raw_mc <= MFLASH_U_NGRAM_MAX_DECODE_ROWS) ? raw_mc : MFLASH_U_NGRAM_MAX_DECODE_ROWS;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp_in_cta = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t m = static_cast<uint32_t>(blockIdx.x) * 8U + warp_in_cta;
    if (m >= mc) return;

    const uint32_t out_idx = db->miss_out_idx[m];
    const uint8_t *src = db->miss_fp8_out + static_cast<size_t>(m) * MFLASH_U_NGRAM_ROW_BYTES + static_cast<size_t>(lane) * 4ULL;
    const uint32_t fp8_4b = *reinterpret_cast<const uint32_t *>(src);
    uint16_t *dst_row = d_out_bf16 + static_cast<size_t>(out_idx) * MFLASH_U_NGRAM_ROW_DIM + static_cast<size_t>(lane) * 4ULL;
    ngram_convert_4fp8_to_bf16_store(fp8_4b, dst_row);
}

__global__ void ngram_patch_tags_kernel(
    uint32_t count,
    const NgramTagDelta *__restrict__ d_deltas,
    uint32_t *__restrict__ d_tags
) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) + static_cast<uint32_t>(threadIdx.x);
    if (idx >= count) return;
    const NgramTagDelta td = d_deltas[idx];
    d_tags[td.slot] = td.new_tag;
}

__global__ void ngram_cast_fp8_to_bf16_kernel(
    uint32_t n_rows,
    const uint8_t *__restrict__ d_in_fp8,
    uint16_t *__restrict__ d_out_bf16
) {
    const uint32_t tid = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) + static_cast<uint32_t>(threadIdx.x);
    const uint32_t total_quads = n_rows * 32U;
    if (tid >= total_quads) return;
    const uint32_t fp8_4b = reinterpret_cast<const uint32_t *>(d_in_fp8)[tid];
    ngram_convert_4fp8_to_bf16_store(fp8_4b, d_out_bf16 + static_cast<size_t>(tid) * 4ULL);
}

#endif // __CUDACC__

} // namespace mflash_unified
