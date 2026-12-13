#pragma once

#include <cstdint>

#include "../mflash_unified.h"

namespace mflash_unified {

// Work item queued on s_main and consumed asynchronously on s_uva (256 persistent CTAs).
// When dst_scratch_slot != UINT32_MAX (verify dedup DRAM scratch), writes raw 4 KiB FP8
// directly into d_dram_hbm_scratch[dst_scratch_slot]; otherwise unpacks directly to packed BF16.
struct alignas(16) UnifiedDramWorkItem {
    uint16_t b;
    uint16_t out_pos;
    uint32_t global_vslot;
    int32_t lidx;
    uint32_t dst_scratch_slot;
};
static_assert(sizeof(UnifiedDramWorkItem) == 16, "UnifiedDramWorkItem must be 16 bytes");

} // namespace mflash_unified

#ifdef __CUDACC__
namespace mflash_unified {

// ======================== GPU L2 Touch Bitmap (Zero-PCIe Fast Path) ========================

__device__ __forceinline__ void unified_touch_bitmap_set_dev(
    uint32_t *__restrict__ d_layer_bitmap,
    uint32_t local_vslot
) {
    if (d_layer_bitmap == nullptr) return;
    atomicOr(&d_layer_bitmap[local_vslot >> 5], 1U << (local_vslot & 31U));
}

// ======================== 256-CTA Async Direct-UVA Gather Kernel (Pure 4 KiB FP8) ========================

__global__ void unified_uva_gather_kernel(
    const uint16_t *__restrict__ d_fp8_to_bf16_lut,
    const uint32_t *__restrict__ d_dram_work_count,
    const UnifiedDramWorkItem *__restrict__ d_dram_worklist,
    const uint8_t *__restrict__ d_dram_pool,
    uint8_t *__restrict__ d_dram_hbm_scratch,
    uint16_t *__restrict__ packed_k_bf16,
    uint16_t *__restrict__ packed_v_bf16,
    int stride
) {
    const uint32_t n_work = *d_dram_work_count;
    if (n_work == 0U) return;

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ uint16_t s_lut[256];
    __shared__ uint8_t s_fp8[4096];
    s_lut[tid] = d_fp8_to_bf16_lut[tid];
    __syncthreads();

    for (uint32_t wi = blockIdx.x; wi < n_work; wi += gridDim.x) {
        const UnifiedDramWorkItem it = d_dram_worklist[wi];
        const uint4 *src = reinterpret_cast<const uint4 *>(
            d_dram_pool + static_cast<size_t>(it.global_vslot) * 4096ULL);

        if (it.dst_scratch_slot != 0xFFFFFFFFU) {
            if (d_dram_hbm_scratch != nullptr) {
                uint4 *dst_scratch = reinterpret_cast<uint4 *>(
                    d_dram_hbm_scratch + static_cast<size_t>(it.dst_scratch_slot) * 4096ULL);
                dst_scratch[tid] = src[tid];
            }
            continue;
        }
        if (packed_k_bf16 == nullptr || packed_v_bf16 == nullptr) continue;

        reinterpret_cast<uint4 *>(s_fp8)[tid] = src[tid];
        __syncthreads();

        const size_t row_base =
            (static_cast<size_t>(it.b) * static_cast<size_t>(stride) +
             static_cast<size_t>(it.out_pos) * 4ULL) * 512ULL;
        #pragma unroll
        for (int x = tid; x < 2048; x += 256) {
            const int t = x >> 9;
            const int hd = x & 511;
            const uint8_t kf = s_fp8[t * 1024 + hd];
            const uint8_t vf = s_fp8[t * 1024 + 512 + hd];
            const size_t out_idx = row_base + static_cast<size_t>(t) * 512ULL + static_cast<size_t>(hd);
            packed_k_bf16[out_idx] = s_lut[kf];
            packed_v_bf16[out_idx] = s_lut[vf];
        }
        __syncthreads();
    }
}

// ======================== Multi-CTA Dynamic Residency Bias Kernels ========================

#define MFLASH_U_BIAS_CHUNKS 32

__device__ __forceinline__ bool compute_residency_bias_params(
    int b,
    int bs,
    int num_cands,
    const float *__restrict__ d_bias_scalar,
    const int32_t *__restrict__ d_req_slots,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ d_seq_or_comp_lens,
    const int32_t *__restrict__ d_cand_bids,
    float &out_bias,
    int32_t &out_base,
    int &out_valid_limit
) {
    if (b >= bs) return false;
    const float bias = *d_bias_scalar;
    if (bias == 0.0f) return false;

    const int r_slot = d_req_slots[b];
    if (r_slot <= 0 || r_slot >= MFLASH_U_MAX_BS) return false;
    const int32_t base = d_req_base_blk[r_slot];
    if (base < 0) return false;

    const int valid_limit = (d_cand_bids == nullptr)
        ? min(num_cands, max(0, d_seq_or_comp_lens[b]))
        : min(num_cands, (max(0, d_seq_or_comp_lens[b]) + 3) >> 2);
    if (valid_limit <= 0) return false;
    if (d_cand_bids == nullptr && valid_limit <= MFLASH_U_TOPK_BLKS) return false;

    out_bias = bias;
    out_base = base;
    out_valid_limit = valid_limit;
    return true;
}

// Boosts resident blocks (L1 HBM U L2 DRAM, pte >= 0) across dense or sparse candidate lists.
__global__ void unified_add_residency_bias_kernel(
    int q_idx,
    int bs,
    int num_cands,
    uint32_t max_logical_blks,
    const float *__restrict__ d_bias_scalar,
    const int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ d_req_slots,
    const int32_t *__restrict__ d_seq_or_comp_lens,
    const int32_t *__restrict__ d_cand_bids,
    float *__restrict__ d_scores
) {
    const int b = static_cast<int>(blockIdx.x);
    float bias = 0.0f;
    int32_t base = 0;
    int valid_limit = 0;
    if (!compute_residency_bias_params(
            b, bs, num_cands, d_bias_scalar, d_req_slots, d_req_base_blk,
            d_seq_or_comp_lens, d_cand_bids, bias, base, valid_limit)) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    float *row_scores = d_scores + static_cast<size_t>(b) * static_cast<size_t>(num_cands);
    const int32_t *row_bids = (d_cand_bids != nullptr)
        ? (d_cand_bids + static_cast<size_t>(b) * static_cast<size_t>(num_cands))
        : nullptr;

    float local_sum = 0.0f;
    uint32_t local_cnt = 0U;
    for (int k = tid; k < valid_limit; k += static_cast<int>(blockDim.x)) {
        if (row_bids != nullptr && row_bids[k] < 0) continue;
        const float v = row_scores[k];
        if (v > -1e10f && v < 1e20f && v == v) {
            local_sum += v;
            ++local_cnt;
        }
    }
    __shared__ float s_sum[256];
    __shared__ uint32_t s_cnt[256];
    s_sum[tid] = local_sum;
    s_cnt[tid] = local_cnt;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }
    __shared__ float s_delta;
    if (tid == 0) {
        const float mean = (s_cnt[0] > 0U) ? (s_sum[0] / static_cast<float>(s_cnt[0])) : 0.0f;
        s_delta = bias * fmaxf(mean, 0.1f);
    }
    __syncthreads();
    const float delta = s_delta;

    const int32_t *pt_layer = d_page_table +
        static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
    for (int k = tid; k < valid_limit; k += static_cast<int>(blockDim.x)) {
        const int32_t bid = (row_bids != nullptr) ? row_bids[k] : k;
        if (bid < 0) continue;
        const int32_t lidx = base + bid;
        if (lidx < 0 || static_cast<uint32_t>(lidx) >= max_logical_blks) continue;
        if (pt_layer[lidx] < 0) continue;
        row_scores[k] += delta;
    }
}

__global__ void unified_residency_bias_reduce_kernel(
    int bs,
    int num_cands,
    int n_chunks,
    const float *__restrict__ d_bias_scalar,
    const int32_t *__restrict__ d_req_slots,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ d_seq_or_comp_lens,
    const int32_t *__restrict__ d_cand_bids,
    const float *__restrict__ d_scores,
    float *__restrict__ d_partial_sum,
    uint32_t *__restrict__ d_partial_cnt
) {
    const int b = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    if (by >= n_chunks) return;
    float bias = 0.0f;
    int32_t base = 0;
    int valid_limit = 0;
    if (!compute_residency_bias_params(
            b, bs, num_cands, d_bias_scalar, d_req_slots, d_req_base_blk,
            d_seq_or_comp_lens, d_cand_bids, bias, base, valid_limit)) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const float *row_scores = d_scores + static_cast<size_t>(b) * static_cast<size_t>(num_cands);
    const int32_t *row_bids = (d_cand_bids != nullptr)
        ? (d_cand_bids + static_cast<size_t>(b) * static_cast<size_t>(num_cands))
        : nullptr;

    float local_sum = 0.0f;
    uint32_t local_cnt = 0U;
    const int start_k = by * 256 + tid;
    const int step_k = n_chunks * 256;
    for (int k = start_k; k < valid_limit; k += step_k) {
        if (row_bids != nullptr && row_bids[k] < 0) continue;
        const float v = row_scores[k];
        if (v > -1e10f && v < 1e20f && v == v) {
            local_sum += v;
            ++local_cnt;
        }
    }
    __shared__ float s_sum[256];
    __shared__ uint32_t s_cnt[256];
    s_sum[tid] = local_sum;
    s_cnt[tid] = local_cnt;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const size_t out_idx = static_cast<size_t>(b) * static_cast<size_t>(n_chunks) + static_cast<size_t>(by);
        d_partial_sum[out_idx] = s_sum[0];
        d_partial_cnt[out_idx] = s_cnt[0];
    }
}

__global__ void unified_residency_bias_apply_kernel(
    int q_idx,
    int bs,
    int num_cands,
    int n_chunks,
    uint32_t max_logical_blks,
    const float *__restrict__ d_bias_scalar,
    const int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ d_req_slots,
    const int32_t *__restrict__ d_seq_or_comp_lens,
    const int32_t *__restrict__ d_cand_bids,
    const float *__restrict__ d_partial_sum,
    const uint32_t *__restrict__ d_partial_cnt,
    float *__restrict__ d_scores
) {
    const int b = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    if (by >= n_chunks) return;
    float bias = 0.0f;
    int32_t base = 0;
    int valid_limit = 0;
    if (!compute_residency_bias_params(
            b, bs, num_cands, d_bias_scalar, d_req_slots, d_req_base_blk,
            d_seq_or_comp_lens, d_cand_bids, bias, base, valid_limit)) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_sum[MFLASH_U_BIAS_CHUNKS];
    __shared__ uint32_t s_cnt[MFLASH_U_BIAS_CHUNKS];
    if (tid < n_chunks) {
        const size_t idx = static_cast<size_t>(b) * static_cast<size_t>(n_chunks) + static_cast<size_t>(tid);
        s_sum[tid] = d_partial_sum[idx];
        s_cnt[tid] = d_partial_cnt[idx];
    } else if (tid < MFLASH_U_BIAS_CHUNKS) {
        s_sum[tid] = 0.0f;
        s_cnt[tid] = 0U;
    }
    __syncthreads();
    for (int s = MFLASH_U_BIAS_CHUNKS >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }
    __shared__ float s_delta;
    if (tid == 0) {
        const float mean = (s_cnt[0] > 0U) ? (s_sum[0] / static_cast<float>(s_cnt[0])) : 0.0f;
        s_delta = bias * fmaxf(mean, 0.1f);
    }
    __syncthreads();
    const float delta = s_delta;

    float *row_scores = d_scores + static_cast<size_t>(b) * static_cast<size_t>(num_cands);
    const int32_t *row_bids = (d_cand_bids != nullptr)
        ? (d_cand_bids + static_cast<size_t>(b) * static_cast<size_t>(num_cands))
        : nullptr;
    const int32_t *pt_layer = d_page_table +
        static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);

    const int start_k = by * 256 + tid;
    const int step_k = n_chunks * 256;
    for (int k = start_k; k < valid_limit; k += step_k) {
        const int32_t bid = (row_bids != nullptr) ? row_bids[k] : k;
        if (bid < 0) continue;
        const int32_t lidx = base + bid;
        if (lidx < 0 || static_cast<uint32_t>(lidx) >= max_logical_blks) continue;
        if (pt_layer[lidx] < 0) continue;
        row_scores[k] += delta;
    }
}

} // namespace mflash_unified
#endif
