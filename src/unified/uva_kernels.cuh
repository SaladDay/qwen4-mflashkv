#pragma once

#include <cstdint>

#include "../mflash_unified.h"

namespace mflash_unified {

// Work item queued by unified_classify_and_route_kernel (s_main) and consumed asynchronously by
// unified_uva_gather_kernel<Fmt> (s_uva, 256 persistent CTAs).
// When dst_spec_slot != UINT32_MAX (--exact Phase 1 DRAM hit), FMT_FP8_4K writes raw 4 KiB FP8
// directly into d_spec_hbm[dst_spec_slot], bypassing CPU poller and host staging.
struct alignas(16) UnifiedDramWorkItem {
    uint16_t b;
    uint16_t out_pos;
    uint32_t global_vslot;
    int32_t lidx;
    uint32_t dst_spec_slot;
};
static_assert(sizeof(UnifiedDramWorkItem) == 16, "UnifiedDramWorkItem must be 16 bytes");

} // namespace mflash_unified

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace mflash_unified {

// ======================== GPU L2 Touch Bitmap (Zero-PCIe Fast Path) ========================

__device__ __forceinline__ void unified_touch_bitmap_set_dev(
    uint32_t *__restrict__ d_layer_bitmap,
    uint32_t local_vslot
) {
    if (d_layer_bitmap == nullptr) return;
    atomicOr(&d_layer_bitmap[local_vslot >> 5], 1U << (local_vslot & 31U));
}

// Cooperative 256-thread atomicExch flush into dynamically allocated external pinned host bitmap.
// Called ONLY when the layer wakes the host Doorbell (0 PCIe overhead on pure-DRAM / bypass steps).
__global__ void unified_flush_touch_bitmap_kernel(
    int q_idx,
    uint32_t touched_words,
    uint32_t *__restrict__ d_layer_bitmap,
    uint32_t *__restrict__ h_layer_bitmap,
    UnifiedLayerDoorbell *__restrict__ db
) {
    if (d_layer_bitmap != nullptr && h_layer_bitmap != nullptr && touched_words > 0U) {
        for (uint32_t w = static_cast<uint32_t>(threadIdx.x); w < touched_words; w += blockDim.x) {
            const uint32_t val = d_layer_bitmap[w];
            h_layer_bitmap[w] = (val != 0U) ? atomicExch(&d_layer_bitmap[w], 0U) : 0U;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        db->touched_words = touched_words;
        db->touched_dirty_flag = (touched_words > 0U && d_layer_bitmap != nullptr) ? 1U : 0U;
        __threadfence_system();
    }
}

// Disjoint parallel application of deduplicated 8 B PtDelta entries onto d_page_table[q_idx].
__global__ void unified_apply_pt_deltas_kernel(
    int q_idx,
    uint32_t max_logical_blks,
    const UnifiedLayerDoorbell *__restrict__ db,
    int32_t *__restrict__ d_page_table
) {
    const uint32_t cnt = db->pt_delta_count;
    int32_t *pt_layer = d_page_table + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
    for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < cnt; i += blockDim.x) {
        const PtDelta d = db->pt_deltas[i];
        if (d.lidx >= 0 && static_cast<uint32_t>(d.lidx) < max_logical_blks) {
            pt_layer[d.lidx] = d.new_pte;
        }
    }
}

// ======================== Sym-INT4 (g = 256) Device Quantizer ========================

__device__ __forceinline__ void unified_quantize_fp8_to_int4_dev(
    const uint8_t *s_blk_fp8_4k,
    const uint16_t *s_lut_256,
    uint8_t *dst_int4_2k,
    __half *dst_scales_16
) {
    const int tid = threadIdx.x;
    const int v = tid >> 4;
    const int g = tid & 15;
    const int t = v >> 2;
    const int is_v = (v >> 1) & 1;
    const int h = v & 1;
    const size_t blk_base =
        static_cast<size_t>(t) * 1024ULL +
        static_cast<size_t>(is_v) * 512ULL +
        static_cast<size_t>(h) * 256ULL +
        static_cast<size_t>(g) * 16ULL;

    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint16_t bf_bits = s_lut_256[s_blk_fp8_4k[blk_base + static_cast<size_t>(i)]];
        __nv_bfloat16 bf = *reinterpret_cast<__nv_bfloat16 *>(&bf_bits);
        const float fv = __bfloat162float(bf);
        vals[i] = fv;
        amax = fmaxf(amax, fabsf(fv));
    }
    for (int mask = 8; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, mask, 16));
    }

    const float sc = fmaxf(amax / 7.0f, 1e-8f);
    const __half h_sc = __float2half_rn(sc);
    const float sc_q = fmaxf(__half2float(h_sc), 1e-8f);
    const float inv_sc = 1.0f / sc_q;

    uint8_t packed8[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int q0 = __float2int_rn(vals[j * 2 + 0] * inv_sc);
        int q1 = __float2int_rn(vals[j * 2 + 1] * inv_sc);
        q0 = max(-7, min(7, q0)) + 8;
        q1 = max(-7, min(7, q1)) + 8;
        packed8[j] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
    uint64_t p64;
    memcpy(&p64, packed8, 8);
    reinterpret_cast<uint64_t *>(dst_int4_2k)[tid] = p64;
    if (g == 0) dst_scales_16[v] = h_sc;
}

__global__ void unified_prefill_quantize_kernel(
    int q_idx,
    int32_t base_lidx,
    uint32_t n_blks,
    uint32_t max_logical_blks,
    const uint16_t *__restrict__ d_fp8_to_bf16_lut,
    const uint8_t *__restrict__ src_fp8_blks,
    uint8_t *__restrict__ dst_int4_blks,
    __half *__restrict__ d_logical_scales
) {
    const uint32_t b = blockIdx.x;
    if (b >= n_blks) return;
    const int tid = threadIdx.x;
    __shared__ uint16_t s_lut[256];
    __shared__ uint8_t s_blk[4096];
    s_lut[tid] = d_fp8_to_bf16_lut[tid];
    reinterpret_cast<uint4 *>(s_blk)[tid] =
        reinterpret_cast<const uint4 *>(src_fp8_blks + static_cast<size_t>(b) * 4096ULL)[tid];
    __syncthreads();

    const uint32_t lidx = static_cast<uint32_t>(base_lidx) + b;
    __half *sc_dst = d_logical_scales +
        (static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks) + static_cast<size_t>(lidx)) *
            static_cast<size_t>(MFLASH_U_INT4_SCALES_PER_BLK);
    unified_quantize_fp8_to_int4_dev(
        s_blk, s_lut, dst_int4_blks + static_cast<size_t>(b) * MFLASH_U_INT4_BLOCK_BYTES, sc_dst);
}

// ======================== 256-CTA Async Direct-UVA Gather Kernel ========================

template <int32_t Fmt>
__global__ void unified_uva_gather_kernel(
    int q_idx,
    int stride,
    uint32_t max_logical_blks,
    const uint16_t *__restrict__ d_fp8_to_bf16_lut,
    const uint32_t *__restrict__ d_dram_work_count,
    const UnifiedDramWorkItem *__restrict__ d_dram_worklist,
    const uint8_t *__restrict__ d_dram_pool,
    const __half *__restrict__ d_logical_scales,
    uint8_t *__restrict__ d_spec_hbm_bank,
    uint16_t *__restrict__ packed_k_bf16,
    uint16_t *__restrict__ packed_v_bf16
) {
    const uint32_t n_work = *d_dram_work_count;
    if (n_work == 0U) return;

    const int tid = threadIdx.x;

    if constexpr (Fmt == FMT_FP8_4K) {
        __shared__ uint16_t s_lut[256];
        __shared__ uint8_t s_fp8[4096];
        s_lut[tid] = d_fp8_to_bf16_lut[tid];
        __syncthreads();

        for (uint32_t wi = blockIdx.x; wi < n_work; wi += gridDim.x) {
            const UnifiedDramWorkItem it = d_dram_worklist[wi];
            const uint4 *src = reinterpret_cast<const uint4 *>(
                d_dram_pool + static_cast<size_t>(it.global_vslot) * 4096ULL);

            if (it.dst_spec_slot != 0xFFFFFFFFU) {
                if (d_spec_hbm_bank != nullptr) {
                    uint4 *dst_spec = reinterpret_cast<uint4 *>(
                        d_spec_hbm_bank + static_cast<size_t>(it.dst_spec_slot) * 4096ULL);
                    dst_spec[tid] = src[tid];
                }
                continue;
            }
            if (packed_k_bf16 == nullptr) continue;
            const uint4 word = src[tid];

            reinterpret_cast<uint4 *>(s_fp8)[tid] = word;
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
    } else {
        const __half *sc_layer = d_logical_scales +
            static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks) *
                static_cast<size_t>(MFLASH_U_INT4_SCALES_PER_BLK);
        __shared__ uint8_t s_q[2048];
        __shared__ float s_sc[16];
        const int v = tid >> 4;
        const int g = tid & 15;
        const int t = v >> 2;
        const int is_v = (v >> 1) & 1;
        const int h = v & 1;
        const int q_byte_off = tid * 8;
        const size_t hd_off = static_cast<size_t>(h) * 256ULL + static_cast<size_t>(g) * 16ULL;

        for (uint32_t wi = blockIdx.x; wi < n_work; wi += gridDim.x) {
            const UnifiedDramWorkItem it = d_dram_worklist[wi];
            if (tid < 128) {
                reinterpret_cast<uint4 *>(s_q)[tid] = reinterpret_cast<const uint4 *>(
                    d_dram_pool + static_cast<size_t>(it.global_vslot) * 2048ULL)[tid];
            }
            if (tid < 16) {
                const size_t sc_idx =
                    static_cast<size_t>(it.lidx) * static_cast<size_t>(MFLASH_U_INT4_SCALES_PER_BLK) +
                    static_cast<size_t>(tid);
                s_sc[tid] = __half2float(sc_layer[sc_idx]);
            }
            __syncthreads();

            const float sc = s_sc[v];
            uint16_t bf_out[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t p = s_q[q_byte_off + j];
                const int lo = static_cast<int>(p & 0xFU) - 8;
                const int hi = static_cast<int>((p >> 4) & 0xFU) - 8;
                __nv_bfloat16 b0 = __float2bfloat16_rn(static_cast<float>(lo) * sc);
                __nv_bfloat16 b1 = __float2bfloat16_rn(static_cast<float>(hi) * sc);
                bf_out[j * 2 + 0] = *reinterpret_cast<uint16_t *>(&b0);
                bf_out[j * 2 + 1] = *reinterpret_cast<uint16_t *>(&b1);
            }

            uint16_t *dst_ptr = (is_v == 0 ? packed_k_bf16 : packed_v_bf16) +
                (static_cast<size_t>(it.b) * static_cast<size_t>(stride) +
                 static_cast<size_t>(it.out_pos) * 4ULL + static_cast<size_t>(t)) * 512ULL +
                hd_off;
            uint4 u0, u1;
            memcpy(&u0, &bf_out[0], 16);
            memcpy(&u1, &bf_out[8], 16);
            reinterpret_cast<uint4 *>(dst_ptr)[0] = u0;
            reinterpret_cast<uint4 *>(dst_ptr)[1] = u1;
            __syncthreads();
        }
    }
}

// ======================== Multi-CTA Dynamic Residency Bias Kernels ========================

#define MFLASH_U_BIAS_CHUNKS 32

__device__ __forceinline__ bool compute_residency_bias_params(
    int b,
    int bs,
    int num_cands,
    int is_spec,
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
    float bias = *d_bias_scalar;
    if (is_spec != 0 && bias < 0.0f) {
        if (bs <= 8) return false;
        bias = -bias;
    }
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

// Phase 2 M1 Convention #2:
//  - d_cand_bids == nullptr: dense scan over 0..num_cands-1 (bound by comp_len_or_seq[b] via d_seq_lens_ptr)
//  - d_cand_bids != nullptr: sparse gather from d_cand_bids[b * num_cands + k]
//  - is_spec == 0: boosts any resident block (HBM U DRAM, pte >= 0) for SEL_LOOKAHEAD_SINGLE
//  - is_spec == 1: boosts HBM-only blocks (!(pte & PTE_TIER_DRAM_BIT)) for Phase 1 NVMe-only mode
__global__ void unified_add_residency_bias_kernel(
    int q_idx,
    int bs,
    int num_cands,
    int is_spec,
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
            b, bs, num_cands, is_spec, d_bias_scalar, d_req_slots, d_req_base_blk,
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
        const int32_t pte = pt_layer[lidx];
        if (pte < 0) continue;
        if (is_spec != 0 && (pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0) continue;
        row_scores[k] += delta;
    }
}

__global__ void unified_residency_bias_reduce_kernel(
    int bs,
    int num_cands,
    int n_chunks,
    int is_spec,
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
            b, bs, num_cands, is_spec, d_bias_scalar, d_req_slots, d_req_base_blk,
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
    int is_spec,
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
            b, bs, num_cands, is_spec, d_bias_scalar, d_req_slots, d_req_base_blk,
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
        const int32_t pte = pt_layer[lidx];
        if (pte < 0) continue;
        if (is_spec != 0 && (pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0) continue;
        row_scores[k] += delta;
    }
}

} // namespace mflash_unified
#endif
