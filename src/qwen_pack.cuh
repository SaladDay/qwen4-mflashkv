#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

constexpr uint32_t BLOCK_BYTES = 4096U;
constexpr int NUM_QSA_LAYERS = 10;
#ifdef MFLASHKV_CUDA_LOCAL_ONLY
constexpr int LOCAL_MAX_BATCH = 128;
constexpr int MAX_BS = LOCAL_MAX_BATCH + 4;
#else
constexpr int MAX_BS = 68;
#endif
constexpr int TOPK_BLKS = 512;
#ifdef MFLASHKV_LOCAL_PAGES
static_assert(MFLASHKV_LOCAL_PAGES > 0 && MFLASHKV_LOCAL_PAGES <= INT32_MAX / NUM_QSA_LAYERS);
constexpr int MAX_LOGICAL_BLKS = MFLASHKV_LOCAL_PAGES;
#else
constexpr int MAX_LOGICAL_BLKS = 393216;
#endif
__constant__ uint16_t c_fp8_to_bf16_lut[256];

// One reduction per row, then independent tiles across the full directory.
// Preserve the original reduction order so a tie at the top-k boundary stays a tie.
struct QwenBonus {
    float scale;
    float delta[NUM_QSA_LAYERS][MAX_BS];
};

__global__ void residency_delta(int q, int logits_stride, QwenBonus *bonus, const int32_t *d_mode,
                                const int32_t *req_slots, const int32_t *comp_lens, const float *logits,
                                const float *price) {
    int b = blockIdx.x;
    if (threadIdx.x == 0) bonus->delta[q][b] = 0;
    int mode = *d_mode;
    if (mode != 1 && mode != 2) return;
    float bonus_scale = bonus->scale + (price ? price[q] : 0.0f);
    if (bonus_scale <= 0.0f) return;
    int clen = comp_lens[b];
    if (clen <= TOPK_BLKS || clen > logits_stride) return;
    int r_slot = req_slots[b];
    if (r_slot <= 0 || r_slot >= MAX_BS) return;

    int tid = threadIdx.x;
    const float *row = logits + (size_t)b * (size_t)logits_stride;
    float local_sum = 0.0f;
    uint32_t local_cnt = 0U;
    #pragma unroll 16
    for (int j = tid; j < clen; j += 256) {
        float v = row[j];
        if (v > -1e10f && v < 1e20f) {
            local_sum += v;
            ++local_cnt;
        }
    }
    __shared__ float s_sum[256];
    __shared__ uint32_t s_cnt[256];
    s_sum[tid] = local_sum;
    s_cnt[tid] = local_cnt;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_cnt[tid] += s_cnt[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float mean = (s_cnt[0] > 0U) ? (s_sum[0] / (float)s_cnt[0]) : 0.0f;
        bonus->delta[q][b] = bonus_scale * fmaxf(mean, 0.1f);
    }
}

template <class Directory>
__global__ void add_residency(int q, int stride, const QwenBonus *bonus, Directory directory,
                              const int32_t *bases, const int32_t *slots, const int32_t *lengths,
                              float *logits) {
    int b = blockIdx.y;
    float delta = bonus->delta[q][b];
    if (delta == 0) return;
    int base = bases[slots[b]];
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (base >= 0 && j < min(lengths[b], MAX_LOGICAL_BLKS - base) && directory[base + j] >= 0)
        logits[size_t(b) * stride + j] += delta;
}

template <class Directory>
inline void apply_residency(int q, int bs, int stride, QwenBonus *bonus, const int32_t *mode,
                            Directory directory, const int32_t *bases, const int32_t *slots,
                            const int32_t *lengths, float *logits, cudaStream_t stream,
                            const float *price = nullptr) {
    if (unsigned(q) >= NUM_QSA_LAYERS || bs <= 0 || bs > MAX_BS || stride <= TOPK_BLKS) return;
    residency_delta<<<bs, 256, 0, stream>>>(q, stride, bonus, mode, slots, lengths, logits, price);
    dim3 grid((stride + 255) / 256, bs);
    add_residency<<<grid, 256, 0, stream>>>(q, stride, bonus, directory, bases, slots, lengths, logits);
}

template <class WriteTail>
__global__ void mflash_pack_trtllm_kv_kernel(
    int q_idx,
    int stride,
    const int32_t *__restrict__ d_mode,
    WriteTail write_tail,
    const uint32_t *__restrict__ d_cur_valid_counts,
    const uint32_t *__restrict__ d_cur_resolved_slots,
    uint8_t *__restrict__ d_hbm_pool,
    uint8_t *__restrict__ d_tail_kv,
    const uint8_t *__restrict__ k_new_fp8, // [bs, 2, 256]
    const uint8_t *__restrict__ v_new_fp8, // [bs, 2, 256]
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    uint16_t *__restrict__ packed_k_bf16,  // [bs * stride, 2, 256]
    uint16_t *__restrict__ packed_v_bf16,  // [bs * stride, 2, 256]
    int32_t *__restrict__ valid_counts
) {
    __shared__ uint16_t s_lut[256];
    __shared__ __align__(16) uint8_t s_blk[BLOCK_BYTES];  // uint4 loads and stores

    int tid = threadIdx.x;
    s_lut[tid] = c_fp8_to_bf16_lut[tid];

    int b = blockIdx.x;
    int blk_idx = blockIdx.y;
    int mode = *d_mode;

    if (mode == 0) {
        if (blk_idx == 0) {
            if (tid == 0) valid_counts[b] = 1;
            size_t base = (size_t)b * (size_t)stride * 512ULL;
            for (int e = tid; e < 512; e += 256) {
                packed_k_bf16[base + e] = 0;
                packed_v_bf16[base + e] = 0;
            }
        }
        return;
    }

    uint32_t cnt_b = d_cur_valid_counts[b];

    if (blk_idx < TOPK_BLKS) {
        if ((uint32_t)blk_idx >= cnt_b) return;
        __syncthreads();
        uint32_t hbm_slot = d_cur_resolved_slots[b * TOPK_BLKS + blk_idx];
        const uint4 *src = (const uint4 *)(d_hbm_pool + (size_t)hbm_slot * 4096ULL);
        ((uint4 *)s_blk)[tid] = src[tid];
        __syncthreads();

        size_t row_base = ((size_t)b * (size_t)stride + (size_t)blk_idx * 4ULL) * 512ULL;
        for (int x = tid; x < 2048; x += 256) {
            int t = x >> 9;   // 0..3
            int hd = x & 511; // 0..511
            uint8_t kf = s_blk[t * 1024 + hd];
            uint8_t vf = s_blk[t * 1024 + 512 + hd];
            size_t out_idx = row_base + (size_t)t * 512ULL + hd;
            packed_k_bf16[out_idx] = s_lut[kf];
            packed_v_bf16[out_idx] = s_lut[vf];
        }
        return;
    }

    int r_slot = req_slots[b];
    int slen = seq_lens[b];
    if (r_slot <= 0 || slen <= 0) {
        if (tid == 0) valid_counts[b] = 1;
        size_t base = (size_t)b * (size_t)stride * 512ULL;
        for (int e = tid; e < 512; e += 256) {
            packed_k_bf16[base + e] = 0;
            packed_v_bf16[base + e] = 0;
        }
        return;
    }

    int pos = slen - 1;
    int tail_idx = pos & 3;
    int tail_cnt = tail_idx + 1;
    uint8_t *tail_blk = d_tail_kv + ((size_t)r_slot * (size_t)NUM_QSA_LAYERS + (size_t)q_idx) * 4096ULL;

    const uint8_t *kn = k_new_fp8 + (size_t)b * 512ULL;
    const uint8_t *vn = v_new_fp8 + (size_t)b * 512ULL;
    for (int e = tid; e < 512; e += 256) {
        tail_blk[tail_idx * 1024 + e] = kn[e];
        tail_blk[tail_idx * 1024 + 512 + e] = vn[e];
    }
    __syncthreads();

    ((uint4 *)s_blk)[tid] = ((const uint4 *)tail_blk)[tid];
    __syncthreads();

    size_t tail_out_base = ((size_t)b * (size_t)stride + (size_t)cnt_b * 4ULL) * 512ULL;
    int total_tail_elems = tail_cnt * 512;
    for (int x = tid; x < total_tail_elems; x += 256) {
        int t = x >> 9;
        int hd = x & 511;
        uint8_t kf = s_blk[t * 1024 + hd];
        uint8_t vf = s_blk[t * 1024 + 512 + hd];
        size_t out_idx = tail_out_base + (size_t)t * 512ULL + hd;
        packed_k_bf16[out_idx] = s_lut[kf];
        packed_v_bf16[out_idx] = s_lut[vf];
    }

    if (tid == 0) {
        valid_counts[b] = (int32_t)(cnt_b * 4U + (uint32_t)tail_cnt);
    }

    if (tail_idx == 3) {
        write_tail(q_idx, mode, b, tid, r_slot, pos, s_blk, d_hbm_pool);
    }
}
