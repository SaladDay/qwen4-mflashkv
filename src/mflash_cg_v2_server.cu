#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#define CPU_PAUSE() _mm_pause()
#else
#define CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#endif

static inline int sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}
static inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0);
}
static inline int sys_io_uring_register(int fd, unsigned opcode, const void *arg, unsigned nr_args) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

#ifndef IOSQE_FIXED_FILE
#define IOSQE_FIXED_FILE (1U << 0)
#endif

constexpr uint32_t BLOCK_BYTES = 4096U;
constexpr int NUM_QSA_LAYERS = 10;
constexpr int MAX_BS = 104;
constexpr int TOPK_BLKS = 512;
constexpr int STAGING_BANKS = 2;
constexpr int MAX_MISS_PER_LAYER = MAX_BS * (TOPK_BLKS + 2); // 53456 blocks (~208.8 MiB/bank)
constexpr int DEFAULT_MAX_LOGICAL_BLKS = 393216;     // 1.57M tokens default logical space per layer
constexpr int MAX_DECODE_FREE = 4096;                // Pre-reserved HBM decode slots per layer in Mode 3
constexpr int NUM_IO_WORKERS = 8;
constexpr int URING_DEPTH = 1024;
constexpr int FLUSH_RING_CAP = 4096;

__constant__ uint16_t c_fp8_to_bf16_lut[256];
__constant__ int32_t c_max_logical_blks;

__device__ __forceinline__ uint64_t ld_volatile_sys_u64(const volatile uint64_t *ptr) {
    uint64_t val;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint32_t ld_volatile_sys_u32(const volatile uint32_t *ptr) {
    uint32_t val;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

struct alignas(4096) LayerDoorbell {
    volatile uint64_t posted_seq;
    volatile uint64_t ready_seq;
    uint32_t batch_size;
    volatile uint32_t miss_count;
    volatile uint32_t pt_evict_count;
    volatile uint32_t pt_insert_count;
    uint32_t pad0[4];

    alignas(16) int32_t req_slots[MAX_BS];
    alignas(16) int32_t seq_lens[MAX_BS];
    alignas(16) int32_t blk_ids[MAX_BS * TOPK_BLKS];

    alignas(16) uint32_t miss_dst_slots[MAX_MISS_PER_LAYER];
    alignas(16) uint32_t resolved_slots[MAX_BS * TOPK_BLKS];
    alignas(16) uint32_t valid_blk_counts[MAX_BS];

    alignas(16) int32_t pt_evict_lidx[MAX_MISS_PER_LAYER];
    alignas(16) int32_t pt_insert_lidx[MAX_MISS_PER_LAYER];
    alignas(16) int32_t pt_insert_slot[MAX_MISS_PER_LAYER];

    volatile uint64_t slot_flush_seq[MAX_BS];
    int32_t flush_req_slots[MAX_BS];
    int32_t flush_blk_idx[MAX_BS];

    alignas(4096) uint8_t flush_data[MAX_BS][BLOCK_BYTES];
};

static_assert(sizeof(LayerDoorbell) % 4096 == 0, "LayerDoorbell must be 4K aligned");
static_assert(offsetof(LayerDoorbell, miss_dst_slots) % 16 == 0, "miss_dst_slots must be 16B aligned");
static_assert(offsetof(LayerDoorbell, resolved_slots) % 16 == 0, "resolved_slots must be 16B aligned");
static_assert(offsetof(LayerDoorbell, pt_evict_lidx) % 16 == 0, "pt_evict_lidx must be 16B aligned");
static_assert(offsetof(LayerDoorbell, flush_data) % 4096 == 0, "flush_data must be 4K aligned");

// ======================== CUDA Kernels (Unified Graph for Mode 3 + Mode 2/1) ========================

// Single-CTA fused post+ring doorbell <<<1, 256>>> inside CUDA Graph
__global__ void mflash_post_and_ring_doorbell_kernel(
    int q_idx,
    int required_mode,   // 2 = Lookahead L-3, 1 = Sync m=0
    int use_la_flag,     // 1 if controller uses L-3 lookahead, 0 if m=0
    int bs,
    int k_stride,
    const int32_t *__restrict__ blk_ids,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    const int32_t *__restrict__ d_mode,
    uint64_t *__restrict__ d_layer_seq,
    LayerDoorbell *__restrict__ d_doorbells,
    int32_t *__restrict__ d_layer_blk_ids
) {
    int mode = *d_mode;
    if (mode == 0) return;

    int tid = threadIdx.x;

    // Mode 3: RESIDENT_DIRECT_HBM -> copy blk_ids ONLY to GPU HBM (zero PCIe/CPU round-trip!)
    if (mode == 3) {
        int active_req_mode = (use_la_flag != 0) ? 2 : 1;
        if (required_mode != active_req_mode) return;
        for (int b = 0; b < bs; ++b) {
            int32_t *dst = d_layer_blk_ids + ((size_t)q_idx * MAX_BS + (size_t)b) * TOPK_BLKS;
            const int32_t *src = blk_ids + (size_t)b * (size_t)k_stride;
            for (int j = tid; j < TOPK_BLKS; j += 256) {
                dst[j] = (j < k_stride) ? src[j] : -1;
            }
        }
        return;
    }

    // Mode 1 / 2: Spill mode -> write LayerDoorbell over mapped host memory & ring doorbell cleanly
    if (mode != required_mode) return;
    LayerDoorbell *db = &d_doorbells[q_idx];
    if (tid == 0) {
        d_layer_seq[q_idx] += 1ULL;
        db->batch_size = (uint32_t)bs;
    }
    if (tid < bs) {
        db->req_slots[tid] = req_slots[tid];
        db->seq_lens[tid] = seq_lens[tid];
    }
    for (int b = 0; b < bs; ++b) {
        int32_t *db_dst = &db->blk_ids[b * TOPK_BLKS];
        const int32_t *src = blk_ids + (size_t)b * (size_t)k_stride;
        for (int j = tid; j < TOPK_BLKS; j += 256) {
            db_dst[j] = (j < k_stride) ? src[j] : -1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        *(volatile uint64_t *)&db->posted_seq = d_layer_seq[q_idx];
    }
}

// Launched as <<<bs, 256>>>:
// - Mode 3: pure GPU-HBM page-table lookup + warp-ballot prefix compaction (< 2 us total!)
// - Mode 1/2: fused wait on db->ready_seq + HBM copy of resolved_slots/miss_dst + d_page_table delta sync!
__global__ void mflash_wait_ready_kernel(
    int q_idx,
    int bs,
    const int32_t *__restrict__ d_mode,
    const uint64_t *__restrict__ d_layer_seq,
    LayerDoorbell *__restrict__ d_doorbells,
    uint64_t *__restrict__ d_wait_ns,
    uint64_t *__restrict__ d_steps,
    uint32_t *__restrict__ d_timeout_flag,
    uint32_t *__restrict__ d_cur_miss_count,
    uint32_t *__restrict__ d_cur_valid_counts,
    uint32_t *__restrict__ d_cur_miss_dst,
    uint32_t *__restrict__ d_cur_resolved_slots,
    const int32_t *__restrict__ d_layer_blk_ids,
    int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens
) {
    int mode = *d_mode;
    if (mode == 0) return;

    int b = blockIdx.x;
    int tid = threadIdx.x;

    if (mode == 3) {
        if (b == 0 && tid == 0) {
            *d_cur_miss_count = 0U;
            d_steps[q_idx] += 1ULL;
        }
        int r_slot = req_slots[b];
        int slen = seq_lens[b];
        if (r_slot <= 0 || r_slot >= MAX_BS || slen <= 4) {
            if (tid == 0) d_cur_valid_counts[b] = 0U;
            return;
        }
        int max_hist_blk = (slen - 1) >> 2;
        int32_t base = d_req_base_blk[r_slot];
        const int32_t *pt_layer = d_page_table + (size_t)q_idx * (size_t)c_max_logical_blks;
        const int32_t *bids = d_layer_blk_ids + ((size_t)q_idx * MAX_BS + (size_t)b) * TOPK_BLKS;

        int bid0 = bids[tid];
        int bid1 = bids[tid + 256];
        int s0 = (bid0 >= 0 && bid0 < max_hist_blk) ? pt_layer[base + bid0] : -1;
        int s1 = (bid1 >= 0 && bid1 < max_hist_blk) ? pt_layer[base + bid1] : -1;
        uint32_t v0 = (s0 >= 0) ? 1U : 0U;
        uint32_t v1 = (s1 >= 0) ? 1U : 0U;

        __shared__ uint16_t s_warp_tot0[8];
        __shared__ uint16_t s_warp_tot1[8];
        int warp = tid >> 5;
        int lane = tid & 31;
        uint32_t mask0 = __ballot_sync(0xFFFFFFFFU, v0 != 0U);
        uint32_t mask1 = __ballot_sync(0xFFFFFFFFU, v1 != 0U);
        uint32_t below = (lane == 0) ? 0U : ((1U << lane) - 1U);
        int w_off0 = __popc(mask0 & below);
        int w_off1 = __popc(mask1 & below);
        if (lane == 31) {
            s_warp_tot0[warp] = (uint16_t)__popc(mask0);
            s_warp_tot1[warp] = (uint16_t)__popc(mask1);
        }
        __syncthreads();
        if (tid == 0) {
            uint16_t acc = 0;
            for (int w = 0; w < 8; ++w) { uint16_t t = s_warp_tot0[w]; s_warp_tot0[w] = acc; acc += t; }
            for (int w = 0; w < 8; ++w) { uint16_t t = s_warp_tot1[w]; s_warp_tot1[w] = acc; acc += t; }
            d_cur_valid_counts[b] = (uint32_t)acc;
        }
        __syncthreads();
        if (v0) d_cur_resolved_slots[b * TOPK_BLKS + s_warp_tot0[warp] + w_off0] = (uint32_t)s0;
        if (v1) d_cur_resolved_slots[b * TOPK_BLKS + s_warp_tot1[warp] + w_off1] = (uint32_t)s1;
        return;
    }

    // Mode 1 / 2: Every CTA waits on ready_seq, fences sysmem, and copies its own metadata slice
    const LayerDoorbell *db = &d_doorbells[q_idx];
    __shared__ uint32_t s_mc;
    if (tid == 0) {
        uint64_t target = d_layer_seq[q_idx];
        const volatile uint64_t *ready_ptr = &db->ready_seq;
        uint64_t t0 = read_globaltimer_ns();
        const uint64_t max_ns = 20000000000ULL;
        while (ld_volatile_sys_u64(ready_ptr) < target) {
            if (read_globaltimer_ns() - t0 > max_ns) {
                *d_timeout_flag = 1U;
                break;
            }
        }
        uint64_t t1 = read_globaltimer_ns();
        __threadfence_system();
        if (b == 0) {
            d_wait_ns[q_idx] += (t1 - t0);
            d_steps[q_idx] += 1ULL;
            uint32_t mc_val = ld_volatile_sys_u32(&db->miss_count);
            *d_cur_miss_count = mc_val;
            s_mc = mc_val;
        }
    }
    __syncthreads();

    uint32_t cnt_b = db->valid_blk_counts[b];
    if (tid == 0) {
        d_cur_valid_counts[b] = cnt_b;
    }
    for (uint32_t j = (uint32_t)tid; j < cnt_b; j += 256U) {
        d_cur_resolved_slots[(size_t)b * TOPK_BLKS + j] = db->resolved_slots[(size_t)b * TOPK_BLKS + j];
    }

    if (b == 0) {
        uint32_t mc = s_mc;
        for (uint32_t i = (uint32_t)tid; i < mc; i += 256U) {
            d_cur_miss_dst[i] = db->miss_dst_slots[i];
        }
        int32_t *pt_layer_mut = d_page_table + (size_t)q_idx * (size_t)c_max_logical_blks;
        uint32_t nec = db->pt_evict_count;
        for (uint32_t i = (uint32_t)tid; i < nec; i += 256U) {
            int32_t lidx = db->pt_evict_lidx[i];
            if (lidx >= 0 && lidx < c_max_logical_blks) pt_layer_mut[lidx] = -1;
        }
        __syncthreads();
        uint32_t nic = db->pt_insert_count;
        for (uint32_t i = (uint32_t)tid; i < nic; i += 256U) {
            int32_t lidx = db->pt_insert_lidx[i];
            if (lidx >= 0 && lidx < c_max_logical_blks) pt_layer_mut[lidx] = db->pt_insert_slot[i];
        }
    }
}

// Residency-Aware Tail Tie-Breaking Kernel (Mode 1/2 only; no-op in Mode 0/3, bscale <= 0, or comp_len <= 512)
__global__ void mflash_residency_bonus_kernel(
    int q_idx,
    int bs,
    int logits_stride,
    const float *__restrict__ d_bonus_scale,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ comp_lens,
    float *__restrict__ logits
) {
    int mode = *d_mode;
    if (mode != 1 && mode != 2) return;
    float bonus_scale = *d_bonus_scale;
    if (bonus_scale <= 0.0f) return;
    int b = blockIdx.x;
    if (b >= bs) return;
    int clen = comp_lens[b];
    if (clen <= TOPK_BLKS) return;
    int r_slot = req_slots[b];
    if (r_slot <= 0 || r_slot >= MAX_BS) return;
    int32_t base = d_req_base_blk[r_slot];
    if (base < 0) return;

    int tid = threadIdx.x;
    float *row = logits + (size_t)b * (size_t)logits_stride;
    float local_sum = 0.0f;
    uint32_t local_cnt = 0U;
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
    __shared__ float s_delta;
    if (tid == 0) {
        float mean = (s_cnt[0] > 0U) ? (s_sum[0] / (float)s_cnt[0]) : 0.0f;
        s_delta = bonus_scale * fmaxf(mean, 0.1f);
    }
    __syncthreads();
    float delta = s_delta;
    const int32_t *pt_layer = d_page_table + (size_t)q_idx * (size_t)c_max_logical_blks;
    int lim = min(clen, c_max_logical_blks - base);
    for (int j = tid; j < lim; j += 256) {
        if (pt_layer[base + j] >= 0) {
            row[j] += delta;
        }
    }
}

__global__ void mflash_scatter_mapped_4k_kernel(
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_cur_miss_count,
    const uint32_t *__restrict__ d_cur_miss_dst,
    const uint4 *__restrict__ d_staging_bank,
    uint4 *__restrict__ d_hbm_pool
) {
    int mode = *d_mode;
    if (mode != 1 && mode != 2) return;
    uint32_t mc = *d_cur_miss_count;
    for (uint32_t blk = (uint32_t)blockIdx.x; blk < mc; blk += (uint32_t)gridDim.x) {
        uint32_t dst_slot = d_cur_miss_dst[blk];
        const uint4 *s = d_staging_bank + (size_t)blk * 256ULL;
        uint4 *d = d_hbm_pool + (size_t)dst_slot * 256ULL;
        d[threadIdx.x] = s[threadIdx.x];
    }
}

__global__ void mflash_scatter_gpu_blks_kernel(
    uint32_t count,
    const uint32_t *__restrict__ d_dst_slots,
    const uint4 *__restrict__ d_src_blks,
    uint4 *__restrict__ d_hbm_pool
) {
    for (uint32_t i = (uint32_t)blockIdx.x; i < count; i += (uint32_t)gridDim.x) {
        uint32_t dst_slot = d_dst_slots[i];
        const uint4 *s = d_src_blks + (size_t)i * 256ULL;
        uint4 *d = d_hbm_pool + (size_t)dst_slot * 256ULL;
        d[threadIdx.x] = s[threadIdx.x];
    }
}

__global__ void mflash_pack_trtllm_kv_kernel(
    int q_idx,
    int stride,
    const int32_t *__restrict__ d_mode,
    const uint64_t *__restrict__ d_layer_seq,
    LayerDoorbell *__restrict__ d_doorbells,
    const uint32_t *__restrict__ d_cur_valid_counts,
    const uint32_t *__restrict__ d_cur_resolved_slots,
    uint8_t *__restrict__ d_hbm_pool,
    uint8_t *__restrict__ d_tail_kv,
    int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    uint32_t *__restrict__ d_decode_free_head,
    const uint32_t *__restrict__ d_decode_free_pool,
    const uint8_t *__restrict__ k_new_fp8, // [bs, 2, 256]
    const uint8_t *__restrict__ v_new_fp8, // [bs, 2, 256]
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    uint16_t *__restrict__ packed_k_bf16,  // [bs * stride, 2, 256]
    uint16_t *__restrict__ packed_v_bf16,  // [bs * stride, 2, 256]
    int32_t *__restrict__ valid_counts
) {
    __shared__ uint16_t s_lut[256];
    __shared__ uint8_t s_blk[4096];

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
        if (mode == 3) {
            // Mode 3: direct GPU-side HBM allocation + GPU page table update (no CPU wait!)
            __shared__ uint32_t s_new_slot;
            if (tid == 0) {
                uint32_t fidx = atomicAdd(&d_decode_free_head[q_idx], 1U);
                if (fidx < (uint32_t)MAX_DECODE_FREE) {
                    s_new_slot = d_decode_free_pool[(size_t)q_idx * MAX_DECODE_FREE + fidx];
                } else {
                    s_new_slot = UINT32_MAX;
                }
            }
            __syncthreads();
            if (s_new_slot != UINT32_MAX) {
                ((uint4 *)(d_hbm_pool + (size_t)s_new_slot * 4096ULL))[tid] = ((const uint4 *)s_blk)[tid];
                if (tid == 0) {
                    int32_t lidx = d_req_base_blk[r_slot] + (pos >> 2);
                    if (lidx >= 0 && lidx < c_max_logical_blks) d_page_table[(size_t)q_idx * (size_t)c_max_logical_blks + (size_t)lidx] = (int32_t)s_new_slot;
                }
            }
        } else {
            // Mode 1/2: Stage completed 4K block to host for immediate HBM write-allocate & async SSD flush
            LayerDoorbell *db = &d_doorbells[q_idx];
            ((uint4 *)db->flush_data[b])[tid] = ((const uint4 *)s_blk)[tid];
            __syncthreads();
            if (tid == 0) {
                db->flush_req_slots[b] = r_slot;
                db->flush_blk_idx[b] = pos >> 2;
                __threadfence_system();
                // Use strictly monotonically increasing sequence per layer+batch slot
                *(volatile uint64_t *)&db->slot_flush_seq[b] = *(volatile uint64_t *)&db->slot_flush_seq[b] + 1ULL;
            }
        }
    }
}

// ======================== Multi-Queue io_uring + Async Flush + CLOCK Engine ========================

struct IoSpan {
    uint32_t lba0;
    uint32_t staging_off_blks;
    uint32_t n_blks;
};

struct MissReq {
    uint32_t lba;
    uint32_t hbm_slot;
};

struct UringRing {
    int ring_fd = -1;
    uint8_t *sq_ptr = nullptr;
    uint8_t *cq_ptr = nullptr;
    size_t sq_sz = 0, cq_sz = 0, sqes_sz = 0;
    struct io_uring_sqe *sqes = nullptr;
    uint32_t *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
    uint32_t *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    struct io_uring_cqe *cqes = nullptr;
    uint32_t sq_entries = 0;
    bool fixed_buf = false;
    bool fixed_file = false;

    int init(unsigned entries, void *reg_buf, size_t reg_bytes, int ssd_fd) {
        struct io_uring_params p{};
        ring_fd = sys_io_uring_setup(entries, &p);
        if (ring_fd < 0) return -errno;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz > sq_sz) sq_sz = cq_sz;
        }
        sq_ptr = (uint8_t *)mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE,
                                 MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) return -errno;
        cq_ptr = (p.features & IORING_FEAT_SINGLE_MMAP)
                     ? sq_ptr
                     : (uint8_t *)mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE,
                                       MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) return -errno;
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = (struct io_uring_sqe *)mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                                           MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqes == MAP_FAILED) return -errno;
        sq_entries = p.sq_entries;
        sq_head = (uint32_t *)(sq_ptr + p.sq_off.head);
        sq_tail = (uint32_t *)(sq_ptr + p.sq_off.tail);
        sq_mask = (uint32_t *)(sq_ptr + p.sq_off.ring_mask);
        sq_array = (uint32_t *)(sq_ptr + p.sq_off.array);
        cq_head = (uint32_t *)(cq_ptr + p.cq_off.head);
        cq_tail = (uint32_t *)(cq_ptr + p.cq_off.tail);
        cq_mask = (uint32_t *)(cq_ptr + p.cq_off.ring_mask);
        cqes = (struct io_uring_cqe *)(cq_ptr + p.cq_off.cqes);

        if (reg_buf && reg_bytes > 0) {
            struct iovec iov{reg_buf, reg_bytes};
            int rc = sys_io_uring_register(ring_fd, IORING_REGISTER_BUFFERS, &iov, 1);
            fixed_buf = (rc == 0);
        }
        if (ssd_fd >= 0) {
            int fds[1] = {ssd_fd};
            int rc2 = sys_io_uring_register(ring_fd, IORING_REGISTER_FILES, fds, 1);
            fixed_file = (rc2 == 0);
        }
        return 0;
    }

    int submit_and_reap_spans(int ssd_fd, const IoSpan *spans, uint32_t n_spans, uint8_t *buf_base) {
        if (n_spans == 0) return 0;
        uint32_t done = 0;
        while (done < n_spans) {
            uint32_t batch = n_spans - done;
            if (batch > sq_entries) batch = sq_entries;
            uint32_t tail = *sq_tail;
            uint32_t mask = *sq_mask;
            uint32_t expected_total = 0;
            for (uint32_t i = 0; i < batch; ++i) {
                const IoSpan &sp = spans[done + i];
                uint32_t idx = tail & mask;
                struct io_uring_sqe *sqe = &sqes[idx];
                memset(sqe, 0, sizeof(*sqe));
                sqe->opcode = fixed_buf ? IORING_OP_READ_FIXED : IORING_OP_READ;
                if (fixed_file) {
                    sqe->flags = IOSQE_FIXED_FILE;
                    sqe->fd = 0;
                } else {
                    sqe->fd = ssd_fd;
                }
                sqe->off = (uint64_t)sp.lba0 * (uint64_t)BLOCK_BYTES;
                sqe->addr = (uint64_t)(buf_base + (size_t)sp.staging_off_blks * BLOCK_BYTES);
                sqe->len = sp.n_blks * BLOCK_BYTES;
                sqe->buf_index = 0;
                sqe->user_data = sp.n_blks * BLOCK_BYTES;
                expected_total += sqe->len;
                sq_array[idx] = idx;
                ++tail;
            }
            (void)expected_total;
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail = tail;
            int ret = sys_io_uring_enter(ring_fd, batch, batch, IORING_ENTER_GETEVENTS);
            if (ret < 0) return -errno;
            uint32_t head = *cq_head;
            uint32_t c_mask = *cq_mask;
            uint32_t reaped = 0;
            while (reaped < batch) {
                std::atomic_thread_fence(std::memory_order_acquire);
                uint32_t ctail = *cq_tail;
                if (head == ctail) {
                    int r2 = sys_io_uring_enter(ring_fd, 0, 1, IORING_ENTER_GETEVENTS);
                    if (r2 < 0) return -errno;
                    continue;
                }
                while (head != ctail && reaped < batch) {
                    struct io_uring_cqe *cqe = &cqes[head & c_mask];
                    if (cqe->res <= 0 || (uint64_t)cqe->res != cqe->user_data) {
                        fprintf(stderr, "mflash_cg_v2 cqe err res=%d expect=%llu\n",
                                cqe->res, (unsigned long long)cqe->user_data);
                        return -EIO;
                    }
                    ++head;
                    ++reaped;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = head;
            }
            done += batch;
        }
        return 0;
    }

    void destroy() {
        if (fixed_file && ring_fd >= 0) {
            sys_io_uring_register(ring_fd, IORING_UNREGISTER_FILES, nullptr, 0);
            fixed_file = false;
        }
        if (fixed_buf && ring_fd >= 0) {
            sys_io_uring_register(ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
            fixed_buf = false;
        }
        if (sqes && sqes != MAP_FAILED) munmap(sqes, sqes_sz);
        if (cq_ptr && cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) munmap(cq_ptr, cq_sz);
        if (sq_ptr && sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
        if (ring_fd >= 0) close(ring_fd);
        sqes = nullptr; cq_ptr = nullptr; sq_ptr = nullptr; ring_fd = -1;
    }
};

struct alignas(8) SlotMeta {
    int32_t logical_idx;
    uint16_t last_disp;
    uint8_t freq;
    uint8_t pinned;
};
static_assert(sizeof(SlotMeta) == 8, "SlotMeta must be 8 bytes");

struct FlushJob {
    uint32_t lba;
    uint32_t seq;
    alignas(4096) uint8_t data[BLOCK_BYTES];
};

struct MFlashCGEngineV2 {
    int ssd_fd = -1;
    int flush_fd = -1;
    uint64_t num_ssd_blocks = 0;
    uint64_t ssd_cursor = 0;

    uint32_t num_hbm_slots = 0;
    uint32_t slots_per_layer = 0;
    int32_t max_logical_blks = DEFAULT_MAX_LOGICAL_BLKS;
    int use_la_flag = 1;
    uint8_t *d_hbm_pool = nullptr;
    uint8_t *d_tail_kv = nullptr;

    LayerDoorbell *h_doorbells = nullptr;
    LayerDoorbell *d_doorbells = nullptr;
    uint8_t *h_staging = nullptr;
    uint8_t *d_staging = nullptr;

    int32_t *d_mode = nullptr;
    float *d_bonus_scale = nullptr;
    int32_t current_mode = 0;
    uint64_t *d_layer_seq = nullptr;
    uint64_t *d_wait_ns = nullptr;
    uint64_t *d_steps = nullptr;
    uint32_t *d_timeout_flag = nullptr;

    uint32_t *d_cur_miss_count = nullptr;
    uint32_t *d_cur_valid_counts = nullptr;
    uint32_t *d_cur_miss_dst = nullptr;
    uint32_t *d_cur_resolved_slots = nullptr;

    // Mode 3 GPU-resident structures
    int32_t *d_layer_blk_ids = nullptr; // [10][MAX_BS][TOPK_BLKS]
    int32_t *d_page_table = nullptr;    // [10][e->max_logical_blks]
    int32_t *d_req_base_blk = nullptr;  // [MAX_BS]
    uint32_t *d_decode_free_head = nullptr; // [10]
    uint32_t *d_decode_free_pool = nullptr; // [10][MAX_DECODE_FREE]

    // Host Direct Page Table + LBA Table + 2Q Doorkeeper + Scan-Resistant Frequency-CLOCK
    std::vector<int32_t> h_page_table;  // [10 * e->max_logical_blks]
    std::vector<uint32_t> h_lba_table;  // [10 * e->max_logical_blks]
    std::vector<uint8_t> h_access_cnt;  // [10 * e->max_logical_blks] (3.93 MiB TinyLFU doorkeeper)
    std::vector<SlotMeta> slot_meta;    // [num_hbm_slots]
    uint32_t free_cursor[NUM_QSA_LAYERS]{};
    uint32_t clock_hand[NUM_QSA_LAYERS]{};

    // Request logical address range management + continuous-batching server slot recycling
    int32_t req_base_blk[MAX_BS]{};
    int32_t req_prefill_blks[MAX_BS]{}; // highest allocated 4-token block end per slot
    uint32_t slot_to_greq[MAX_BS]{};
    int32_t next_logical_cursor = 0;
    int32_t server_blks_per_slot = 0;   // > 0 activates deterministic per-slot logical & SSD partitioning
    uint16_t disp16 = 0;
    pthread_mutex_t eng_mtx = PTHREAD_MUTEX_INITIALIZER;
    std::vector<uint32_t> freed_slots[NUM_QSA_LAYERS];
    uint32_t *d_prefill_dst_slots = nullptr;
    uint32_t d_prefill_dst_cap = 0;
    std::vector<int32_t> prefill_alloc_tmp;

    // 8 Parallel io_uring Workers pinned to NUMA Node 1
    UringRing rings[NUM_IO_WORKERS];
    pthread_t io_threads[NUM_IO_WORKERS]{};
    bool io_threads_started = false;
    std::atomic<bool> stop_flag{false};

    // Epoch barrier for workers 1..NUM_IO_WORKERS-1
    std::atomic<uint64_t> io_epoch{0};
    const IoSpan *cur_spans = nullptr;
    uint32_t cur_num_spans = 0;
    int cur_active_workers = 1;
    uint8_t *cur_buf_base = nullptr;
    std::atomic<uint32_t> io_workers_done{0};
    std::atomic<int> io_worker_err{0};

    // Async Flush Writer Thread (decouples pwrite completely from poller & GPU)
    FlushJob *flush_ring = nullptr; // FLUSH_RING_CAP entries, 4K-aligned
    std::atomic<uint64_t> flush_prod_idx{0};
    std::atomic<uint64_t> flush_cons_idx{0};
    std::atomic<uint32_t> flush_seq_issued{0};
    std::atomic<uint32_t> flush_seq_done{0};
    std::vector<uint32_t> lba_flush_seq; // [NUM_SSD_BLOCKS] ticket per LBA
    pthread_t flush_thread{};
    bool flush_thread_started = false;

    // Background poller thread
    pthread_t poller_thread{};
    bool poller_started = false;
    std::atomic<bool> io_workers_awake{false};
    std::atomic<bool> reset_req{false};
    std::atomic<bool> reset_ack{false};

    uint64_t last_posted_seq[NUM_QSA_LAYERS]{};
    uint64_t last_flush_seq[NUM_QSA_LAYERS][MAX_BS]{};

    std::vector<MissReq> miss_reqs_tmp;
    std::vector<IoSpan> spans_tmp;

    std::atomic<uint64_t> stat_lookups{0};
    std::atomic<uint64_t> stat_hits{0};
    std::atomic<uint64_t> stat_misses{0};
    std::atomic<uint64_t> stat_evictions{0};
    std::atomic<uint64_t> stat_flushes{0};
    std::atomic<uint64_t> stat_spans{0};
    std::atomic<double> stat_bg_lru_us{0.0};
    std::atomic<double> stat_bg_uring_us{0.0};
    std::atomic<double> stat_bg_flush_us{0.0};
};

static inline void pin_cpu_numa1(int cpu_offset) {
#if defined(__linux__)
    const char *env_base = getenv("MFLASH_CPU_BASE");
    const char *env_w = getenv("MFLASH_WORKER_ID");
    int wslot = (env_w != nullptr) ? atoi(env_w) : 0;
    if (wslot < 0) wslot = 0;
    int base_cpu = (env_base != nullptr) ? atoi(env_base) : (32 + (wslot * 10));
    int target_cpu = (cpu_offset < 8)
        ? ((base_cpu + cpu_offset) % 128)
        : ((base_cpu + 96) % 128);
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(target_cpu, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
}

static void *io_worker_loop(void *arg) {
    auto *ctx = (std::pair<MFlashCGEngineV2 *, int> *)arg;
    MFlashCGEngineV2 *e = ctx->first;
    int wid = ctx->second;
    delete ctx;
    pin_cpu_numa1(1 + wid);

    uint64_t seen_epoch = 0;
    while (!e->stop_flag.load(std::memory_order_acquire)) {
        uint64_t ep = e->io_epoch.load(std::memory_order_acquire);
        if (ep > seen_epoch) {
            seen_epoch = ep;
            int n_act = e->cur_active_workers;
            if (wid < n_act) {
                uint32_t total = e->cur_num_spans;
                uint32_t start = (uint32_t)(((uint64_t)total * wid) / (uint64_t)n_act);
                uint32_t end = (uint32_t)(((uint64_t)total * (wid + 1)) / (uint64_t)n_act);
                if (end > start) {
                    int rc = e->rings[wid].submit_and_reap_spans(
                        e->ssd_fd, e->cur_spans + start, end - start, e->cur_buf_base
                    );
                    if (rc != 0) e->io_worker_err.store(rc, std::memory_order_release);
                }
                e->io_workers_done.fetch_add(1U, std::memory_order_acq_rel);
            }
        } else {
            if (!e->io_workers_awake.load(std::memory_order_acquire)) {
                usleep(250);
            } else {
                CPU_PAUSE();
            }
        }
    }
    return nullptr;
}

static int parallel_uring_read_spans(MFlashCGEngineV2 *e, const IoSpan *spans, uint32_t n_spans, uint8_t *buf_base) {
    if (n_spans == 0) return 0;
    if (n_spans <= 4) {
        return e->rings[0].submit_and_reap_spans(e->ssd_fd, spans, n_spans, buf_base);
    }
    int n_act = (int)((n_spans + 3U) / 4U);
    if (n_act > NUM_IO_WORKERS) n_act = NUM_IO_WORKERS;

    e->cur_spans = spans;
    e->cur_num_spans = n_spans;
    e->cur_active_workers = n_act;
    e->cur_buf_base = buf_base;
    bool prev_awake = e->io_workers_awake.exchange(true, std::memory_order_acq_rel);
    e->io_workers_done.store(0U, std::memory_order_release);
    e->io_worker_err.store(0, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    e->io_epoch.fetch_add(1ULL, std::memory_order_acq_rel);

    // Worker 0 executes slice 0 on poller thread directly!
    uint32_t start0 = 0;
    uint32_t end0 = (uint32_t)((uint64_t)n_spans / (uint64_t)n_act);
    if (end0 > start0) {
        int rc0 = e->rings[0].submit_and_reap_spans(e->ssd_fd, spans, end0, buf_base);
        if (rc0 != 0) e->io_worker_err.store(rc0, std::memory_order_release);
    }

    while (e->io_workers_done.load(std::memory_order_acquire) < (uint32_t)(n_act - 1)) {
        CPU_PAUSE();
    }
    if (!prev_awake && e->current_mode != 1 && e->current_mode != 2) {
        e->io_workers_awake.store(false, std::memory_order_release);
    }
    return e->io_worker_err.load(std::memory_order_acquire);
}

static void *flush_writer_loop(void *arg) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)arg;
    pin_cpu_numa1(10);
    while (!e->stop_flag.load(std::memory_order_acquire)) {
        uint64_t c = e->flush_cons_idx.load(std::memory_order_relaxed);
        uint64_t p = e->flush_prod_idx.load(std::memory_order_acquire);
        if (c < p) {
            FlushJob &job = e->flush_ring[c & (FLUSH_RING_CAP - 1)];
            auto t0 = std::chrono::steady_clock::now();
            ssize_t w = pwrite(e->flush_fd, job.data, BLOCK_BYTES, (off_t)job.lba * (off_t)BLOCK_BYTES);
            if (w != (ssize_t)BLOCK_BYTES) {
                fprintf(stderr, "mflash_cg_v2 async flush pwrite err=%ld errno=%d lba=%u\n",
                        w, errno, job.lba);
            }
            auto t1 = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double, std::micro>(t1 - t0).count();
            e->stat_bg_flush_us.store(e->stat_bg_flush_us.load(std::memory_order_relaxed) + dt, std::memory_order_relaxed);
            e->stat_flushes.fetch_add(1ULL, std::memory_order_relaxed);
            e->flush_seq_done.store(job.seq, std::memory_order_release);
            e->flush_cons_idx.store(c + 1ULL, std::memory_order_release);
        } else {
            if (!e->io_workers_awake.load(std::memory_order_acquire)) {
                usleep(250);
            } else {
                CPU_PAUSE();
            }
        }
    }
    return nullptr;
}

static inline void enqueue_async_flush(MFlashCGEngineV2 *e, uint32_t lba, const uint8_t *src_4k) {
    uint64_t p = e->flush_prod_idx.load(std::memory_order_relaxed);
    while ((p - e->flush_cons_idx.load(std::memory_order_acquire)) >= (uint64_t)(FLUSH_RING_CAP - 1)) {
        CPU_PAUSE();
    }
    FlushJob &job = e->flush_ring[p & (FLUSH_RING_CAP - 1)];
    uint32_t seq = e->flush_seq_issued.fetch_add(1U, std::memory_order_relaxed) + 1U;
    job.lba = lba;
    job.seq = seq;
    memcpy(job.data, src_4k, BLOCK_BYTES);
    e->lba_flush_seq[lba] = seq;
    e->flush_prod_idx.store(p + 1ULL, std::memory_order_release);
}

static uint32_t clock_alloc_slot(MFlashCGEngineV2 *e, int q_idx, int32_t new_logical_idx, uint16_t disp16, uint8_t init_freq, uint8_t init_pin, LayerDoorbell *db_delta = nullptr) {
    uint32_t layer_base = (uint32_t)q_idx * e->slots_per_layer;
    uint32_t spl = e->slots_per_layer;
    int32_t *pt = &e->h_page_table[(size_t)q_idx * (size_t)e->max_logical_blks];

    if (!e->freed_slots[q_idx].empty() || e->free_cursor[q_idx] < spl) {
        uint32_t gslot = 0;
        if (!e->freed_slots[q_idx].empty()) {
            gslot = e->freed_slots[q_idx].back();
            e->freed_slots[q_idx].pop_back();
        } else {
            uint32_t local = e->free_cursor[q_idx]++;
            gslot = layer_base + local;
        }
        SlotMeta &m = e->slot_meta[gslot];
        m.logical_idx = new_logical_idx;
        m.last_disp = disp16;
        m.freq = init_freq;
        m.pinned = init_pin;
        pt[new_logical_idx] = (int32_t)gslot;
        if (db_delta != nullptr) {
            uint32_t ic = db_delta->pt_insert_count;
            if (ic < (uint32_t)MAX_MISS_PER_LAYER) {
                db_delta->pt_insert_lidx[ic] = new_logical_idx;
                db_delta->pt_insert_slot[ic] = (int32_t)gslot;
                db_delta->pt_insert_count = ic + 1U;
            }
        }
        return gslot;
    }

    uint32_t hand = e->clock_hand[q_idx];
    uint32_t scanned = 0;
    uint32_t max_scan = spl * 16U;
    bool found = false;
    uint32_t victim_local = hand;
    while (scanned < max_scan) {
        uint32_t gslot = layer_base + hand;
        SlotMeta &m = e->slot_meta[gslot];
        if (!m.pinned && m.last_disp != disp16) {
            if (m.freq == 0) {
                victim_local = hand;
                hand = (hand + 1U < spl) ? (hand + 1U) : 0U;
                found = true;
                break;
            }
            --m.freq;
        }
        hand = (hand + 1U < spl) ? (hand + 1U) : 0U;
        ++scanned;
    }
    if (!found) {
        for (uint32_t k = 0; k < spl; ++k) {
            uint32_t gslot = layer_base + hand;
            SlotMeta &m = e->slot_meta[gslot];
            if (!m.pinned && m.last_disp != disp16) {
                victim_local = hand;
                hand = (hand + 1U < spl) ? (hand + 1U) : 0U;
                found = true;
                break;
            }
            hand = (hand + 1U < spl) ? (hand + 1U) : 0U;
        }
    }
    if (!found) {
        for (uint32_t k = 0; k < spl; ++k) {
            uint32_t gslot = layer_base + hand;
            if (e->slot_meta[gslot].last_disp != disp16) {
                victim_local = hand;
                hand = (hand + 1U < spl) ? (hand + 1U) : 0U;
                found = true;
                break;
            }
            hand = (hand + 1U < spl) ? (hand + 1U) : 0U;
        }
    }
    e->clock_hand[q_idx] = hand;
    uint32_t victim_gslot = layer_base + victim_local;
    SlotMeta &vs = e->slot_meta[victim_gslot];
    if (vs.logical_idx >= 0) {
        pt[vs.logical_idx] = -1;
        if (db_delta != nullptr) {
            uint32_t ec = db_delta->pt_evict_count;
            if (ec < (uint32_t)MAX_MISS_PER_LAYER) {
                db_delta->pt_evict_lidx[ec] = vs.logical_idx;
                db_delta->pt_evict_count = ec + 1U;
            }
        }
        e->stat_evictions.fetch_add(1ULL, std::memory_order_relaxed);
    }
    vs.logical_idx = new_logical_idx;
    vs.last_disp = disp16;
    vs.freq = init_freq;
    vs.pinned = init_pin;
    pt[new_logical_idx] = (int32_t)victim_gslot;
    if (db_delta != nullptr) {
        uint32_t ic = db_delta->pt_insert_count;
        if (ic < (uint32_t)MAX_MISS_PER_LAYER) {
            db_delta->pt_insert_lidx[ic] = new_logical_idx;
            db_delta->pt_insert_slot[ic] = (int32_t)victim_gslot;
            db_delta->pt_insert_count = ic + 1U;
        }
    }
    return victim_gslot;
}

static inline uint32_t alloc_or_get_lba(MFlashCGEngineV2 *e, int32_t r_slot, int q_idx, int32_t bid) {
    if (e->server_blks_per_slot > 0 && bid >= 0 && bid < e->server_blks_per_slot) {
        uint64_t part_lba = ((uint64_t)r_slot * (uint64_t)NUM_QSA_LAYERS + (uint64_t)q_idx) * (uint64_t)e->server_blks_per_slot + (uint64_t)bid;
        if (part_lba < e->num_ssd_blocks) return (uint32_t)part_lba;
    }
    if (e->ssd_cursor >= e->num_ssd_blocks) e->ssd_cursor = 0;
    return (uint32_t)(e->ssd_cursor++);
}

static void drain_flushes_spill(MFlashCGEngineV2 *e, int q_idx, std::vector<uint32_t> *out_scatter_slots, uint8_t *staging_bank_base, uint32_t *staging_count) {
    LayerDoorbell *db = &e->h_doorbells[q_idx];
    uint32_t *lba_layer = &e->h_lba_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    uint16_t d16 = e->disp16;

    for (int b = 0; b < MAX_BS; ++b) {
        uint64_t fseq = *(volatile uint64_t *)&db->slot_flush_seq[b];
        if (fseq > e->last_flush_seq[q_idx][b]) {
            std::atomic_thread_fence(std::memory_order_acquire);
            int32_t r_slot = db->flush_req_slots[b];
            int32_t bid = db->flush_blk_idx[b];
            if (r_slot > 0 && r_slot < MAX_BS && bid >= 0) {
                int32_t lidx = e->req_base_blk[r_slot] + bid;
                if (lidx >= 0 && lidx < e->max_logical_blks) {
                    if (e->ssd_cursor >= e->num_ssd_blocks) e->ssd_cursor = 0;
                    uint32_t lba = (uint32_t)(e->ssd_cursor++);
                    lba_layer[lidx] = lba;

                    // Immediate Write-Allocate into HBM staging (scattered on GPU before pack!)
                    if (staging_bank_base != nullptr && out_scatter_slots != nullptr && staging_count != nullptr) {
                        uint32_t slot = clock_alloc_slot(e, q_idx, lidx, d16, 5, (bid < 16) ? 1 : 0);
                        uint32_t idx = (*staging_count)++;
                        memcpy(staging_bank_base + (size_t)idx * BLOCK_BYTES, db->flush_data[b], BLOCK_BYTES);
                        out_scatter_slots->push_back(slot);
                    }
                    // Async SSD flush completely off critical path
                    enqueue_async_flush(e, lba, db->flush_data[b]);
                }
            }
            e->last_flush_seq[q_idx][b] = fseq;
        }
    }
}

static void process_doorbell(MFlashCGEngineV2 *e, int q_idx, uint64_t pseq) {
    std::atomic_thread_fence(std::memory_order_acquire);
    LayerDoorbell *db = &e->h_doorbells[q_idx];
    uint32_t bs = db->batch_size;
    if (bs > (uint32_t)MAX_BS) bs = (uint32_t)MAX_BS;

    e->disp16 += 1U;
    if (e->disp16 == 0) e->disp16 = 1U;
    uint16_t d16 = e->disp16;

    int bank = q_idx & 1;
    uint8_t *buf_base = e->h_staging + (size_t)bank * (size_t)MAX_MISS_PER_LAYER * BLOCK_BYTES;

    auto t_lru0 = std::chrono::steady_clock::now();

    db->pt_evict_count = 0;
    db->pt_insert_count = 0;
    uint8_t *ac_layer = &e->h_access_cnt[(size_t)q_idx * (size_t)e->max_logical_blks];

    // 1. Drain any completed 4-token blocks into HBM first (without touching staging slots yet)
    std::vector<uint32_t> write_alloc_slots;
    uint32_t write_alloc_cnt = 0;
    thread_local static uint8_t tl_flush_tmp[MAX_BS][BLOCK_BYTES];
    uint32_t *lba_layer = &e->h_lba_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    for (int b = 0; b < MAX_BS; ++b) {
        uint64_t fseq = *(volatile uint64_t *)&db->slot_flush_seq[b];
        if (fseq > e->last_flush_seq[q_idx][b]) {
            std::atomic_thread_fence(std::memory_order_acquire);
            int32_t r_slot = db->flush_req_slots[b];
            int32_t bid = db->flush_blk_idx[b];
            if (r_slot > 0 && r_slot < MAX_BS && bid >= 0) {
                int32_t lidx = e->req_base_blk[r_slot] + bid;
                if (lidx >= 0 && lidx < e->max_logical_blks) {
                    uint32_t lba = alloc_or_get_lba(e, r_slot, q_idx, bid);
                    lba_layer[lidx] = lba;
                    if (bid + 1 > e->req_prefill_blks[r_slot]) e->req_prefill_blks[r_slot] = bid + 1;
                    ac_layer[lidx] = 2;
                    uint32_t slot = clock_alloc_slot(e, q_idx, lidx, d16, 6, (bid < 16) ? 1 : 0, db);
                    memcpy(tl_flush_tmp[write_alloc_cnt], db->flush_data[b], BLOCK_BYTES);
                    write_alloc_slots.push_back(slot);
                    ++write_alloc_cnt;
                    enqueue_async_flush(e, lba, db->flush_data[b]);
                }
            }
            e->last_flush_seq[q_idx][b] = fseq;
        }
    }

    // 2. O(1) Direct Page-Table Lookup + 2Q Doorkeeper + Scan-Resistant Frequency-CLOCK
    int32_t *pt = &e->h_page_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    uint32_t misses = 0;
    uint32_t hits = 0;
    uint32_t lookups = 0;
    e->miss_reqs_tmp.clear();
    uint32_t max_flush_ticket_needed = 0;

    for (uint32_t b = 0; b < bs; ++b) {
        int32_t r_slot = db->req_slots[b];
        int32_t slen = db->seq_lens[b];
        if (r_slot <= 0 || r_slot >= MAX_BS || slen <= 4) {
            db->valid_blk_counts[b] = 0;
            continue;
        }
        int32_t base = e->req_base_blk[r_slot];
        int32_t max_hist_blk = (slen - 1) >> 2;
        uint32_t cnt_b = 0;
        const int32_t *b_in = &db->blk_ids[b * TOPK_BLKS];
        uint32_t *s_out = &db->resolved_slots[b * TOPK_BLKS];

        for (int j = 0; j < TOPK_BLKS; ++j) {
            int32_t bid = b_in[j];
            if (bid < 0 || bid >= max_hist_blk) continue;
            int32_t lidx = base + bid;
            if (lidx < 0 || lidx >= e->max_logical_blks) continue;
            ++lookups;
            uint8_t &ac = ac_layer[lidx];
            if (ac < 255) ++ac;
            int32_t slot = pt[lidx];
            if (slot >= 0) {
                ++hits;
                SlotMeta &sm = e->slot_meta[(uint32_t)slot];
                sm.last_disp = d16;
                sm.freq = (uint8_t)std::min<int>(15, (int)sm.freq + 2);
                s_out[cnt_b++] = (uint32_t)slot;
            } else {
                uint8_t init_freq = (ac >= 3) ? 4 : ((ac == 2) ? 2 : 0);
                uint32_t new_slot = clock_alloc_slot(e, q_idx, lidx, d16, init_freq, (bid < 16) ? 1 : 0, db);
                uint32_t lba = lba_layer[lidx];
                uint32_t ft = e->lba_flush_seq[lba];
                if (ft > max_flush_ticket_needed) max_flush_ticket_needed = ft;
                e->miss_reqs_tmp.push_back({lba, new_slot});
                ++misses;
                s_out[cnt_b++] = new_slot;
            }
        }
        db->valid_blk_counts[b] = cnt_b;
    }

    auto t_lru1 = std::chrono::steady_clock::now();

    // Ensure any pending async flush for an evicted miss LBA has completed pwrite before reading!
    if (max_flush_ticket_needed > 0) {
        while (e->flush_seq_done.load(std::memory_order_acquire) < max_flush_ticket_needed) {
            CPU_PAUSE();
        }
    }

    // 3. Sort Misses by LBA ascending + Coalesce contiguous runs + 8-Queue Parallel io_uring
    if (misses > 0) {
        std::sort(e->miss_reqs_tmp.begin(), e->miss_reqs_tmp.end(),
                  [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });

        e->spans_tmp.clear();
        uint32_t i = 0;
        while (i < misses) {
            uint32_t lba0 = e->miss_reqs_tmp[i].lba;
            db->miss_dst_slots[i] = e->miss_reqs_tmp[i].hbm_slot;
            uint32_t run = 1;
            while (i + run < misses && run < 32U && e->miss_reqs_tmp[i + run].lba == lba0 + run) {
                db->miss_dst_slots[i + run] = e->miss_reqs_tmp[i + run].hbm_slot;
                ++run;
            }
            e->spans_tmp.push_back({lba0, i, run});
            i += run;
        }
        e->stat_spans.fetch_add(e->spans_tmp.size(), std::memory_order_relaxed);
        int rc = parallel_uring_read_spans(e, e->spans_tmp.data(), (uint32_t)e->spans_tmp.size(), buf_base);
        if (rc != 0) {
            fprintf(stderr, "mflash_cg_v2 io_uring read err=%d q_idx=%d misses=%u\n", rc, q_idx, misses);
        }
    }

    // Append write-allocated tail blocks right after read misses so scatter copies them straight to d_hbm_pool!
    for (uint32_t k = 0; k < write_alloc_cnt; ++k) {
        db->miss_dst_slots[misses + k] = write_alloc_slots[k];
        memcpy(buf_base + (size_t)(misses + k) * BLOCK_BYTES, tl_flush_tmp[k], BLOCK_BYTES);
    }

    auto t_io1 = std::chrono::steady_clock::now();

    db->miss_count = misses + write_alloc_cnt;
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile uint64_t *)&db->ready_seq = pseq;

    e->last_posted_seq[q_idx] = pseq;
    e->stat_lookups.fetch_add(lookups, std::memory_order_relaxed);
    e->stat_hits.fetch_add(hits, std::memory_order_relaxed);
    e->stat_misses.fetch_add(misses, std::memory_order_relaxed);
    double lru_us = std::chrono::duration<double, std::micro>(t_lru1 - t_lru0).count();
    double io_us = std::chrono::duration<double, std::micro>(t_io1 - t_lru1).count();
    e->stat_bg_lru_us.store(e->stat_bg_lru_us.load(std::memory_order_relaxed) + lru_us, std::memory_order_relaxed);
    e->stat_bg_uring_us.store(e->stat_bg_uring_us.load(std::memory_order_relaxed) + io_us, std::memory_order_relaxed);
}

static void *poller_loop(void *arg) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)arg;
    pin_cpu_numa1(0);
    while (!e->stop_flag.load(std::memory_order_acquire)) {
        if (e->reset_req.load(std::memory_order_acquire)) {
            std::fill(e->h_page_table.begin(), e->h_page_table.end(), -1);
            std::fill(e->h_lba_table.begin(), e->h_lba_table.end(), 0U);
            std::fill(e->h_access_cnt.begin(), e->h_access_cnt.end(), 0);
            for (auto &m : e->slot_meta) { m.logical_idx = -1; m.last_disp = 0; m.freq = 0; m.pinned = 0; }
            for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
                e->freed_slots[q].clear();
                e->free_cursor[q] = 0;
                e->clock_hand[q] = 0;
                e->last_posted_seq[q] = 0;
                e->h_doorbells[q].posted_seq = 0;
                e->h_doorbells[q].ready_seq = 0;
                for (int b = 0; b < MAX_BS; ++b) {
                    e->last_flush_seq[q][b] = 0;
                    e->h_doorbells[q].slot_flush_seq[b] = 0;
                }
            }
            e->ssd_cursor = 0;
            e->next_logical_cursor = 0;
            e->disp16 = 0;
            if (e->server_blks_per_slot > 0) {
                for (int r = 0; r < MAX_BS; ++r) e->req_base_blk[r] = r * e->server_blks_per_slot;
            } else {
                memset(e->req_base_blk, 0, sizeof(e->req_base_blk));
            }
            memset(e->req_prefill_blks, 0, sizeof(e->req_prefill_blks));
            memset(e->slot_to_greq, 0, sizeof(e->slot_to_greq));
            std::atomic_thread_fence(std::memory_order_release);
            e->reset_req.store(false, std::memory_order_release);
            e->reset_ack.store(true, std::memory_order_release);
            continue;
        }
        bool did_work = false;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            uint64_t pseq = *(volatile uint64_t *)&e->h_doorbells[q].posted_seq;
            if (pseq > e->last_posted_seq[q]) {
                pthread_mutex_lock(&e->eng_mtx);
                process_doorbell(e, q, pseq);
                pthread_mutex_unlock(&e->eng_mtx);
                did_work = true;
            }
        }
        if (!did_work) {
            if (!e->io_workers_awake.load(std::memory_order_acquire) && !e->reset_req.load(std::memory_order_acquire)) {
                usleep(250);
            } else {
                CPU_PAUSE();
            }
        }
    }
    return nullptr;
}

extern "C" {

void mflash_cg_set_fp8_lut(const uint16_t *h_lut_256) {
    cudaMemcpyToSymbol(c_fp8_to_bf16_lut, h_lut_256, 256 * sizeof(uint16_t));
}

void mflash_cg_destroy(void *handle);

void *mflash_cg_create_v2(
    const char *ssd_path,
    uint64_t num_ssd_blocks,
    uint64_t d_hbm_pool_ptr,
    uint32_t num_hbm_slots,
    uint64_t d_tail_kv_ptr,
    int use_la_flag,
    uint32_t max_logical_blks
) {
    MFlashCGEngineV2 *e = new MFlashCGEngineV2();
    e->num_ssd_blocks = num_ssd_blocks;
    e->num_hbm_slots = num_hbm_slots;
    e->slots_per_layer = num_hbm_slots / (uint32_t)NUM_QSA_LAYERS;
    e->max_logical_blks = (int32_t)(max_logical_blks > 0U ? max_logical_blks : (uint32_t)DEFAULT_MAX_LOGICAL_BLKS);
    e->use_la_flag = use_la_flag;
    e->d_hbm_pool = (uint8_t *)(uintptr_t)d_hbm_pool_ptr;
    e->d_tail_kv = (uint8_t *)(uintptr_t)d_tail_kv_ptr;

    cudaError_t ce = cudaMemcpyToSymbol(c_max_logical_blks, &e->max_logical_blks, sizeof(int32_t));
    if (ce != cudaSuccess) {
        fprintf(stderr, "cudaMemcpyToSymbol(c_max_logical_blks) err=%s\n", cudaGetErrorString(ce));
        mflash_cg_destroy(e);
        return nullptr;
    }

#define CHECK_CUDA_ALLOC(call_expr) do { \
    cudaError_t _ce = (call_expr); \
    if (_ce != cudaSuccess) { \
        fprintf(stderr, "mflash_cg_v2_fulloom CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_ce)); \
        mflash_cg_destroy(e); \
        return nullptr; \
    } \
} while (0)

    // Allocate all CUDA device + pinned host memory FIRST so CUDA_OOM aborts immediately without writing SSD!
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_mode, sizeof(int32_t)));
    cudaMemset(e->d_mode, 0, sizeof(int32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_bonus_scale, sizeof(float)));
    cudaMemset(e->d_bonus_scale, 0, sizeof(float));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_layer_seq, NUM_QSA_LAYERS * sizeof(uint64_t)));
    cudaMemset(e->d_layer_seq, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_wait_ns, NUM_QSA_LAYERS * sizeof(uint64_t)));
    cudaMemset(e->d_wait_ns, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_steps, NUM_QSA_LAYERS * sizeof(uint64_t)));
    cudaMemset(e->d_steps, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_timeout_flag, sizeof(uint32_t)));
    cudaMemset(e->d_timeout_flag, 0, sizeof(uint32_t));

    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_cur_miss_count, sizeof(uint32_t)));
    cudaMemset(e->d_cur_miss_count, 0, sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_cur_valid_counts, MAX_BS * sizeof(uint32_t)));
    cudaMemset(e->d_cur_valid_counts, 0, MAX_BS * sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_cur_miss_dst, MAX_MISS_PER_LAYER * sizeof(uint32_t)));
    cudaMemset(e->d_cur_miss_dst, 0, MAX_MISS_PER_LAYER * sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_cur_resolved_slots, MAX_BS * TOPK_BLKS * sizeof(uint32_t)));
    cudaMemset(e->d_cur_resolved_slots, 0, MAX_BS * TOPK_BLKS * sizeof(uint32_t));

    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_layer_blk_ids, (size_t)NUM_QSA_LAYERS * MAX_BS * TOPK_BLKS * sizeof(int32_t)));
    cudaMemset(e->d_layer_blk_ids, 0xFF, (size_t)NUM_QSA_LAYERS * MAX_BS * TOPK_BLKS * sizeof(int32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_page_table, (size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks * sizeof(int32_t)));
    cudaMemset(e->d_page_table, 0xFF, (size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks * sizeof(int32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_req_base_blk, MAX_BS * sizeof(int32_t)));
    cudaMemset(e->d_req_base_blk, 0, MAX_BS * sizeof(int32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_decode_free_head, NUM_QSA_LAYERS * sizeof(uint32_t)));
    cudaMemset(e->d_decode_free_head, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_decode_free_pool, (size_t)NUM_QSA_LAYERS * MAX_DECODE_FREE * sizeof(uint32_t)));
    cudaMemset(e->d_decode_free_pool, 0, (size_t)NUM_QSA_LAYERS * MAX_DECODE_FREE * sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaDeviceSynchronize());

    size_t db_bytes = (size_t)NUM_QSA_LAYERS * sizeof(LayerDoorbell);
    if (posix_memalign((void **)&e->h_doorbells, 4096, db_bytes) != 0) { mflash_cg_destroy(e); return nullptr; }
    memset(e->h_doorbells, 0, db_bytes);
    CHECK_CUDA_ALLOC(cudaHostRegister(e->h_doorbells, db_bytes, cudaHostRegisterMapped));
    cudaHostGetDevicePointer((void **)&e->d_doorbells, e->h_doorbells, 0);

    size_t st_bytes = (size_t)STAGING_BANKS * (size_t)MAX_MISS_PER_LAYER * BLOCK_BYTES;
    if (posix_memalign((void **)&e->h_staging, 4096, st_bytes) != 0) { mflash_cg_destroy(e); return nullptr; }
    memset(e->h_staging, 0, st_bytes);
    CHECK_CUDA_ALLOC(cudaHostRegister(e->h_staging, st_bytes, cudaHostRegisterMapped));
    cudaHostGetDevicePointer((void **)&e->d_staging, e->h_staging, 0);
#undef CHECK_CUDA_ALLOC

    e->ssd_fd = open(ssd_path, O_CREAT | O_RDWR | O_DIRECT, 0644);
    e->flush_fd = open(ssd_path, O_RDWR | O_DIRECT, 0644);
    if (e->ssd_fd < 0 || e->flush_fd < 0) {
        fprintf(stderr, "mflash_cg_v2 open(%s) failed: %s\n", ssd_path, strerror(errno));
        mflash_cg_destroy(e);
        return nullptr;
    }

    size_t file_bytes = (size_t)num_ssd_blocks * BLOCK_BYTES;
    struct stat st{};
    if (fstat(e->ssd_fd, &st) != 0) { mflash_cg_destroy(e); return nullptr; }
    bool already_prezeroed = ((uint64_t)st.st_size >= (uint64_t)file_bytes) &&
                             ((uint64_t)st.st_blocks * 512ULL >= (uint64_t)file_bytes);
    if (!already_prezeroed) {
        if (posix_fallocate(e->ssd_fd, 0, (off_t)file_bytes) != 0) {
            if (ftruncate(e->ssd_fd, (off_t)file_bytes) != 0) { mflash_cg_destroy(e); return nullptr; }
        }
        void *zbuf = nullptr;
        size_t chunk_b = 4ULL * 1024ULL * 1024ULL;
        if (posix_memalign(&zbuf, 4096, chunk_b) == 0) {
            memset(zbuf, 0, chunk_b);
            for (size_t off = 0; off < file_bytes; off += chunk_b) {
                size_t cur = std::min(chunk_b, file_bytes - off);
                ssize_t w = pwrite(e->ssd_fd, zbuf, cur, (off_t)off);
                if (w != (ssize_t)cur) break;
            }
            fsync(e->ssd_fd);
            free(zbuf);
        }
    }

    for (int i = 0; i < NUM_IO_WORKERS; ++i) {
        int rc = e->rings[i].init(URING_DEPTH, e->h_staging, st_bytes, e->ssd_fd);
        if (rc != 0) {
            fprintf(stderr, "io_uring worker %d init failed rc=%d\n", i, rc);
            mflash_cg_destroy(e);
            return nullptr;
        }
    }

    e->h_page_table.assign((size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks, -1);
    e->h_lba_table.assign((size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks, 0U);
    e->h_access_cnt.assign((size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks, 0);
    e->slot_meta.resize(num_hbm_slots);
    for (auto &m : e->slot_meta) { m.logical_idx = -1; m.last_disp = 0; m.freq = 0; m.pinned = 0; }
    e->lba_flush_seq.assign((size_t)num_ssd_blocks, 0U);
    e->miss_reqs_tmp.reserve(MAX_MISS_PER_LAYER);
    e->spans_tmp.reserve(MAX_MISS_PER_LAYER);

    if (posix_memalign((void **)&e->flush_ring, 4096, (size_t)FLUSH_RING_CAP * sizeof(FlushJob)) != 0) {
        mflash_cg_destroy(e);
        return nullptr;
    }
    memset(e->flush_ring, 0, (size_t)FLUSH_RING_CAP * sizeof(FlushJob));

    for (int i = 1; i < NUM_IO_WORKERS; ++i) {
        auto *ctx = new std::pair<MFlashCGEngineV2 *, int>(e, i);
        pthread_create(&e->io_threads[i], nullptr, io_worker_loop, ctx);
    }
    e->io_threads_started = true;
    pthread_create(&e->flush_thread, nullptr, flush_writer_loop, e);
    e->flush_thread_started = true;
    pthread_create(&e->poller_thread, nullptr, poller_loop, e);
    e->poller_started = true;

    return (void *)e;
}

void *mflash_cg_create(
    const char *ssd_path,
    uint64_t num_ssd_blocks,
    uint64_t d_hbm_pool_ptr,
    uint32_t num_hbm_slots,
    uint64_t d_tail_kv_ptr,
    int use_la_flag
) {
    return mflash_cg_create_v2(
        ssd_path, num_ssd_blocks, d_hbm_pool_ptr, num_hbm_slots, d_tail_kv_ptr, use_la_flag, (uint32_t)DEFAULT_MAX_LOGICAL_BLKS
    );
}

void *mflash_cg_create_server(
    const char *ssd_path,
    uint64_t num_ssd_blocks,
    uint64_t d_hbm_pool_ptr,
    uint32_t num_hbm_slots,
    uint64_t d_tail_kv_ptr,
    int use_la_flag,
    int32_t max_slots,
    int32_t blks_per_slot
) {
    if (max_slots <= 0 || max_slots > MAX_BS) max_slots = MAX_BS;
    uint32_t max_logical = (uint32_t)max_slots * (uint32_t)blks_per_slot;
    void *h = mflash_cg_create_v2(
        ssd_path, num_ssd_blocks, d_hbm_pool_ptr, num_hbm_slots, d_tail_kv_ptr, use_la_flag, max_logical
    );
    if (!h) return nullptr;
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)h;
    e->server_blks_per_slot = blks_per_slot;
    for (int r = 0; r < MAX_BS; ++r) {
        e->req_base_blk[r] = (r < max_slots) ? (r * blks_per_slot) : 0;
        e->req_prefill_blks[r] = 0;
    }
    cudaMemcpy(e->d_req_base_blk, e->req_base_blk, MAX_BS * sizeof(int32_t), cudaMemcpyHostToDevice);
    return h;
}

void mflash_cg_destroy(void *handle) {
    if (!handle) return;
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    e->stop_flag.store(true, std::memory_order_release);
    if (e->poller_started) pthread_join(e->poller_thread, nullptr);
    if (e->flush_thread_started) pthread_join(e->flush_thread, nullptr);
    if (e->io_threads_started) {
        for (int i = 1; i < NUM_IO_WORKERS; ++i) pthread_join(e->io_threads[i], nullptr);
    }
    for (int i = 0; i < NUM_IO_WORKERS; ++i) e->rings[i].destroy();
    if (e->flush_ring) free(e->flush_ring);
    if (e->h_staging) { cudaHostUnregister(e->h_staging); free(e->h_staging); }
    if (e->h_doorbells) { cudaHostUnregister(e->h_doorbells); free(e->h_doorbells); }
    if (e->d_mode) cudaFree(e->d_mode);
    if (e->d_bonus_scale) cudaFree(e->d_bonus_scale);
    if (e->d_layer_seq) cudaFree(e->d_layer_seq);
    if (e->d_wait_ns) cudaFree(e->d_wait_ns);
    if (e->d_steps) cudaFree(e->d_steps);
    if (e->d_timeout_flag) cudaFree(e->d_timeout_flag);
    if (e->d_cur_miss_count) cudaFree(e->d_cur_miss_count);
    if (e->d_cur_valid_counts) cudaFree(e->d_cur_valid_counts);
    if (e->d_cur_miss_dst) cudaFree(e->d_cur_miss_dst);
    if (e->d_cur_resolved_slots) cudaFree(e->d_cur_resolved_slots);
    if (e->d_layer_blk_ids) cudaFree(e->d_layer_blk_ids);
    if (e->d_page_table) cudaFree(e->d_page_table);
    if (e->d_req_base_blk) cudaFree(e->d_req_base_blk);
    if (e->d_decode_free_head) cudaFree(e->d_decode_free_head);
    if (e->d_decode_free_pool) cudaFree(e->d_decode_free_pool);
    if (e->d_prefill_dst_slots) cudaFree(e->d_prefill_dst_slots);
    if (e->flush_fd >= 0) close(e->flush_fd);
    if (e->ssd_fd >= 0) close(e->ssd_fd);
    delete e;
}

void mflash_cg_set_mode(void *handle, int32_t mode) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    e->current_mode = mode;
    e->io_workers_awake.store(mode == 1 || mode == 2, std::memory_order_release);
    cudaMemcpy(e->d_mode, &mode, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

void mflash_cg_set_residency_bonus(void *handle, float bonus_scale) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    cudaMemcpy(e->d_bonus_scale, &bonus_scale, sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

void mflash_cg_drain_flushes(void *handle) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    cudaDeviceSynchronize();
    while (e->flush_cons_idx.load(std::memory_order_acquire) < e->flush_prod_idx.load(std::memory_order_acquire)) {
        CPU_PAUSE();
    }
}

void mflash_cg_reset_all(void *handle) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    mflash_cg_drain_flushes(handle);
    cudaMemset(e->d_layer_seq, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    cudaMemset(e->d_wait_ns, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    cudaMemset(e->d_steps, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    cudaMemset(e->d_timeout_flag, 0, sizeof(uint32_t));
    cudaMemset(e->d_page_table, 0xFF, (size_t)NUM_QSA_LAYERS * e->max_logical_blks * sizeof(int32_t));
    cudaMemset(e->d_req_base_blk, 0, MAX_BS * sizeof(int32_t));
    cudaMemset(e->d_decode_free_head, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
    cudaDeviceSynchronize();

    e->reset_ack.store(false, std::memory_order_release);
    e->reset_req.store(true, std::memory_order_release);
    while (!e->reset_ack.load(std::memory_order_acquire)) CPU_PAUSE();
}

void mflash_cg_reset_stats(void *handle) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    cudaDeviceSynchronize();
    cudaMemset(e->d_wait_ns, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    cudaMemset(e->d_steps, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    e->stat_lookups.store(0);
    e->stat_hits.store(0);
    e->stat_misses.store(0);
    e->stat_evictions.store(0);
    e->stat_flushes.store(0);
    e->stat_spans.store(0);
    e->stat_bg_lru_us.store(0.0);
    e->stat_bg_uring_us.store(0.0);
    e->stat_bg_flush_us.store(0.0);
}

void mflash_cg_get_host_stats(void *handle, uint64_t *out_u64_6) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    out_u64_6[0] = e->stat_lookups.load(std::memory_order_relaxed);
    out_u64_6[1] = e->stat_hits.load(std::memory_order_relaxed);
    out_u64_6[2] = e->stat_misses.load(std::memory_order_relaxed);
    out_u64_6[3] = e->stat_evictions.load(std::memory_order_relaxed);
    out_u64_6[4] = e->stat_flushes.load(std::memory_order_relaxed);
    out_u64_6[5] = e->stat_spans.load(std::memory_order_relaxed);
}

void mflash_cg_get_stats(void *handle, uint64_t *out_u64_8, double *out_f64_3) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    cudaDeviceSynchronize();
    uint64_t h_wn[NUM_QSA_LAYERS]{};
    uint32_t to_flag = 0;
    cudaMemcpy(h_wn, e->d_wait_ns, sizeof(h_wn), cudaMemcpyDeviceToHost);
    cudaMemcpy(&to_flag, e->d_timeout_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    uint64_t sum_wn = 0;
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) sum_wn += h_wn[q];
    out_u64_8[0] = e->stat_lookups.load();
    out_u64_8[1] = e->stat_hits.load();
    out_u64_8[2] = e->stat_misses.load();
    out_u64_8[3] = e->stat_evictions.load();
    out_u64_8[4] = e->stat_flushes.load();
    out_u64_8[5] = sum_wn;
    out_u64_8[6] = ((uint64_t)to_flag << 32) | (uint64_t)(e->rings[0].fixed_buf ? 1U : 0U);
    out_u64_8[7] = ((uint64_t)e->current_mode << 32) | (uint64_t)e->stat_spans.load();
    out_f64_3[0] = e->stat_bg_lru_us.load();
    out_f64_3[1] = e->stat_bg_uring_us.load();
    out_f64_3[2] = e->stat_bg_flush_us.load();
}

void mflash_cg_register_request(
    void *handle,
    int32_t r_slot,
    uint32_t greq,
    int32_t expected_max_tokens
) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    if (r_slot <= 0 || r_slot >= MAX_BS) return;

    if (e->server_blks_per_slot > 0) {
        // Ensure prior batch's GPU kernels & pending flushes referencing this recycled r_slot are drained
        mflash_cg_drain_flushes(handle);
        pthread_mutex_lock(&e->eng_mtx);
        int32_t base = e->req_base_blk[r_slot];
        int32_t old_blks = e->req_prefill_blks[r_slot];
        if (old_blks > e->server_blks_per_slot) old_blks = e->server_blks_per_slot;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            for (int b = 0; b < MAX_BS; ++b) {
                if (e->h_doorbells[q].flush_req_slots[b] == r_slot) {
                    e->last_flush_seq[q][b] = *(volatile uint64_t *)&e->h_doorbells[q].slot_flush_seq[b];
                }
            }
            if (old_blks > 0) {
                int32_t *pt_layer = &e->h_page_table[(size_t)q * (size_t)e->max_logical_blks];
                uint32_t *lba_layer = &e->h_lba_table[(size_t)q * (size_t)e->max_logical_blks];
                uint8_t *ac_layer = &e->h_access_cnt[(size_t)q * (size_t)e->max_logical_blks];
                for (int32_t bid = 0; bid < old_blks; ++bid) {
                    int32_t lidx = base + bid;
                    int32_t gs = pt_layer[lidx];
                    if (gs >= 0 && (uint32_t)gs < e->num_hbm_slots) {
                        e->slot_meta[(uint32_t)gs] = {-1, 0, 0, 0};
                        e->freed_slots[q].push_back((uint32_t)gs);
                    }
                    pt_layer[lidx] = -1;
                    ac_layer[lidx] = 0;
                    lba_layer[lidx] = 0U;
                }
                cudaMemset(e->d_page_table + (size_t)q * (size_t)e->max_logical_blks + (size_t)base,
                           0xFF, (size_t)old_blks * sizeof(int32_t));
            }
        }
        cudaMemset(e->d_tail_kv + ((size_t)r_slot * (size_t)NUM_QSA_LAYERS) * BLOCK_BYTES,
                   0, (size_t)NUM_QSA_LAYERS * BLOCK_BYTES);
        e->slot_to_greq[r_slot] = greq;
        e->req_prefill_blks[r_slot] = 0;
        pthread_mutex_unlock(&e->eng_mtx);
        return;
    }

    e->slot_to_greq[r_slot] = greq;
    int32_t reserve_blks = (expected_max_tokens + 3) / 4 + 64;
    if (e->next_logical_cursor + reserve_blks > e->max_logical_blks) {
        fprintf(stderr, "mflash_cg_v2 logical space overflow cur=%d reserve=%d\n",
                e->next_logical_cursor, reserve_blks);
        return;
    }
    e->req_base_blk[r_slot] = e->next_logical_cursor;
    e->req_prefill_blks[r_slot] = 0;
    e->next_logical_cursor += reserve_blks;
}

int mflash_cg_write_prefill_blocks(
    void *handle,
    int32_t r_slot,
    uint32_t greq,
    int q_idx,
    uint32_t start_blk,
    uint32_t count,
    const void *aligned_host_ptr,
    uint64_t d_gpu_blks_ptr
) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    if (r_slot <= 0 || r_slot >= MAX_BS) return -EINVAL;
    if (count == 0) return 0;

    pthread_mutex_lock(&e->eng_mtx);
    e->slot_to_greq[r_slot] = greq;
    int32_t base = e->req_base_blk[r_slot];
    if ((int32_t)(start_blk + count) > (e->server_blks_per_slot > 0 ? e->server_blks_per_slot : (e->max_logical_blks - base))) {
        pthread_mutex_unlock(&e->eng_mtx);
        fprintf(stderr, "mflash_cg_v2 write_prefill OOB r_slot=%d start=%u cnt=%u limit=%d\n",
                r_slot, start_blk, count, e->server_blks_per_slot);
        return -ENOMEM;
    }

    uint32_t *lba_layer = &e->h_lba_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    int32_t *pt_layer = &e->h_page_table[(size_t)q_idx * (size_t)e->max_logical_blks];

    uint32_t done = 0;
    while (done < count) {
        uint64_t lba0 = 0;
        uint32_t chunk = 0;
        if (e->server_blks_per_slot > 0 && ((uint64_t)(r_slot * NUM_QSA_LAYERS + q_idx + 1) * (uint64_t)e->server_blks_per_slot <= e->num_ssd_blocks)) {
            chunk = std::min<uint32_t>(count - done, 1024U);
            lba0 = alloc_or_get_lba(e, r_slot, q_idx, (int32_t)(start_blk + done));
        } else {
            if (e->ssd_cursor >= e->num_ssd_blocks) e->ssd_cursor = 0;
            chunk = count - done;
            if (chunk > 1024U) chunk = 1024U;
            if (e->ssd_cursor + chunk > e->num_ssd_blocks) {
                chunk = (uint32_t)(e->num_ssd_blocks - e->ssd_cursor);
                if (chunk == 0) { e->ssd_cursor = 0; continue; }
            }
            lba0 = e->ssd_cursor;
            e->ssd_cursor += chunk;
        }
        ssize_t bytes = (ssize_t)chunk * (ssize_t)BLOCK_BYTES;
        ssize_t w = pwrite(e->ssd_fd,
                           (const uint8_t *)aligned_host_ptr + (size_t)done * BLOCK_BYTES,
                           (size_t)bytes,
                           (off_t)lba0 * (off_t)BLOCK_BYTES);
        if (w != bytes) {
            pthread_mutex_unlock(&e->eng_mtx);
            fprintf(stderr, "mflash_cg_v2 write_prefill err w=%ld expect=%ld errno=%d\n",
                    w, bytes, errno);
            return -errno;
        }
        for (uint32_t i = 0; i < chunk; ++i) {
            int32_t lidx = base + (int32_t)(start_blk + done + i);
            lba_layer[lidx] = (uint32_t)(lba0 + i);
        }
        done += chunk;
    }

    int32_t end_blk = (int32_t)(start_blk + count);
    if (end_blk > e->req_prefill_blks[r_slot]) {
        e->req_prefill_blks[r_slot] = end_blk;
    }

    // Immediate GPU Write-Allocate from freed_slots (if any) or free_cursor + sync d_page_table
    uint32_t spl = e->slots_per_layer;
    uint32_t avail_free = (uint32_t)e->freed_slots[q_idx].size() + (spl > e->free_cursor[q_idx] ? (spl - e->free_cursor[q_idx]) : 0U);
    if (d_gpu_blks_ptr != 0 && avail_free > 0U) {
        uint32_t n_alloc = std::min<uint32_t>(count, avail_free);
        if (e->freed_slots[q_idx].empty() && e->free_cursor[q_idx] + n_alloc <= spl) {
            uint32_t local0 = e->free_cursor[q_idx];
            uint32_t gslot0 = (uint32_t)q_idx * spl + local0;
            cudaMemcpy(e->d_hbm_pool + (size_t)gslot0 * BLOCK_BYTES,
                       (const void *)(uintptr_t)d_gpu_blks_ptr,
                       (size_t)n_alloc * BLOCK_BYTES,
                       cudaMemcpyDeviceToDevice);
            for (uint32_t i = 0; i < n_alloc; ++i) {
                uint32_t gslot = gslot0 + i;
                int32_t bid = (int32_t)(start_blk + i);
                int32_t lidx = base + bid;
                e->slot_meta[gslot] = {lidx, e->disp16, 2, (uint8_t)((bid < 16) ? 1 : 0)};
                pt_layer[lidx] = (int32_t)gslot;
            }
            e->free_cursor[q_idx] += n_alloc;
        } else {
            e->prefill_alloc_tmp.resize(n_alloc);
            for (uint32_t i = 0; i < n_alloc; ++i) {
                uint32_t gslot = 0;
                if (!e->freed_slots[q_idx].empty()) {
                    gslot = e->freed_slots[q_idx].back();
                    e->freed_slots[q_idx].pop_back();
                } else {
                    gslot = (uint32_t)q_idx * spl + (e->free_cursor[q_idx]++);
                }
                int32_t bid = (int32_t)(start_blk + i);
                int32_t lidx = base + bid;
                e->slot_meta[gslot] = {lidx, e->disp16, 2, (uint8_t)((bid < 16) ? 1 : 0)};
                pt_layer[lidx] = (int32_t)gslot;
                e->prefill_alloc_tmp[i] = (int32_t)gslot;
            }
            if (n_alloc > e->d_prefill_dst_cap) {
                if (e->d_prefill_dst_slots) cudaFree(e->d_prefill_dst_slots);
                e->d_prefill_dst_cap = std::max<uint32_t>(n_alloc, 4096U);
                cudaMalloc((void **)&e->d_prefill_dst_slots, (size_t)e->d_prefill_dst_cap * sizeof(uint32_t));
            }
            cudaMemcpy(e->d_prefill_dst_slots, e->prefill_alloc_tmp.data(),
                       (size_t)n_alloc * sizeof(uint32_t), cudaMemcpyHostToDevice);
            uint32_t grid_n = std::min<uint32_t>(n_alloc, 256U);
            mflash_scatter_gpu_blks_kernel<<<grid_n, 256>>>(
                n_alloc, e->d_prefill_dst_slots,
                (const uint4 *)(uintptr_t)d_gpu_blks_ptr,
                (uint4 *)e->d_hbm_pool
            );
        }
        cudaMemcpy(e->d_page_table + (size_t)q_idx * (size_t)e->max_logical_blks + (size_t)(base + start_blk),
                   pt_layer + base + start_blk,
                   (size_t)n_alloc * sizeof(int32_t),
                   cudaMemcpyHostToDevice);
    }

    pthread_mutex_unlock(&e->eng_mtx);
    return 0;
}

int mflash_cg_read_prefill_blocks(
    void *handle,
    int32_t r_slot,
    int q_idx,
    uint32_t count,
    void *aligned_host_out
) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    if (r_slot <= 0 || r_slot >= MAX_BS) return -EINVAL;
    int32_t base = e->req_base_blk[r_slot];
    const uint32_t *lba_layer = &e->h_lba_table[(size_t)q_idx * (size_t)e->max_logical_blks];

    uint32_t i = 0;
    while (i < count) {
        uint32_t lba0 = lba_layer[base + (int32_t)i];
        uint32_t run = 1;
        while (i + run < count && run < 1024U && lba_layer[base + (int32_t)(i + run)] == lba0 + run) {
            ++run;
        }
        ssize_t bytes = (ssize_t)run * (ssize_t)BLOCK_BYTES;
        ssize_t r = pread(e->ssd_fd,
                          (uint8_t *)aligned_host_out + (size_t)i * BLOCK_BYTES,
                          (size_t)bytes,
                          (off_t)lba0 * (off_t)BLOCK_BYTES);
        if (r != bytes) {
            fprintf(stderr, "mflash_cg_v2 read_prefill err r=%ld expect=%ld errno=%d\n",
                    r, bytes, errno);
            return -errno;
        }
        i += run;
    }
    return 0;
}

// Prepares HBM residency + Mode selection (3 vs 2/1) for an active decode batch
int mflash_cg_prepare_decode(
    void *handle,
    const int32_t *active_req_slots,
    int num_reqs,
    int reserve_decode_blks_per_req,
    int force_spill_mode
) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    mflash_cg_drain_flushes(handle);

    int32_t total_prefill_blks = 0;
    for (int i = 0; i < num_reqs; ++i) {
        int32_t rs = active_req_slots[i];
        if (rs > 0 && rs < MAX_BS) {
            total_prefill_blks += e->req_prefill_blks[rs];
        }
    }

    uint32_t spl = e->slots_per_layer;
    int32_t reserve_tot = num_reqs * reserve_decode_blks_per_req;
    bool fits_resident = (!force_spill_mode) && ((total_prefill_blks + reserve_tot) <= (int32_t)spl);

    cudaMemcpy(e->d_req_base_blk, e->req_base_blk, MAX_BS * sizeof(int32_t), cudaMemcpyHostToDevice);

    if (fits_resident) {
        // Ensure ALL prefill blocks of all active requests are loaded in d_hbm_pool & sync d_page_table
        std::vector<uint32_t> free_slots_tmp(MAX_DECODE_FREE);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            int32_t *pt_layer = &e->h_page_table[(size_t)q * (size_t)e->max_logical_blks];
            const uint32_t *lba_layer = &e->h_lba_table[(size_t)q * (size_t)e->max_logical_blks];

            // Collect any missing blocks (e.g. if long prefill didn't fit earlier)
            e->miss_reqs_tmp.clear();
            for (int r = 0; r < num_reqs; ++r) {
                int32_t rs = active_req_slots[r];
                int32_t nblks = e->req_prefill_blks[rs];
                int32_t base = e->req_base_blk[rs];
                for (int32_t bid = 0; bid < nblks; ++bid) {
                    int32_t lidx = base + bid;
                    if (pt_layer[lidx] < 0) {
                        uint32_t gslot = (uint32_t)q * spl + (e->free_cursor[q]++);
                        e->slot_meta[gslot] = {lidx, 0, 2, (uint8_t)((bid < 16) ? 1 : 0)};
                        pt_layer[lidx] = (int32_t)gslot;
                        e->miss_reqs_tmp.push_back({lba_layer[lidx], gslot});
                    }
                }
            }
            if (!e->miss_reqs_tmp.empty()) {
                uint32_t nm = (uint32_t)e->miss_reqs_tmp.size();
                uint8_t *buf = e->h_staging;
                std::sort(e->miss_reqs_tmp.begin(), e->miss_reqs_tmp.end(),
                          [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });
                e->spans_tmp.clear();
                for (uint32_t i = 0; i < nm; ) {
                    uint32_t lba0 = e->miss_reqs_tmp[i].lba;
                    uint32_t run = 1;
                    while (i + run < nm && run < 32U && e->miss_reqs_tmp[i + run].lba == lba0 + run) ++run;
                    e->spans_tmp.push_back({lba0, i, run});
                    i += run;
                }
                parallel_uring_read_spans(e, e->spans_tmp.data(), (uint32_t)e->spans_tmp.size(), buf);
                for (uint32_t i = 0; i < nm; ++i) {
                    cudaMemcpy(e->d_hbm_pool + (size_t)e->miss_reqs_tmp[i].hbm_slot * BLOCK_BYTES,
                               buf + (size_t)i * BLOCK_BYTES, BLOCK_BYTES, cudaMemcpyHostToDevice);
                }
            }

            // Populate d_decode_free_pool[q] with remaining slots in layer q
            uint32_t rem = spl - e->free_cursor[q];
            uint32_t cnt = std::min(rem, (uint32_t)MAX_DECODE_FREE);
            for (uint32_t k = 0; k < cnt; ++k) {
                free_slots_tmp[k] = (uint32_t)q * spl + e->free_cursor[q] + k;
            }
            cudaMemcpy(e->d_decode_free_pool + (size_t)q * MAX_DECODE_FREE,
                       free_slots_tmp.data(), cnt * sizeof(uint32_t), cudaMemcpyHostToDevice);
        }
        cudaMemset(e->d_decode_free_head, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
        cudaMemcpy(e->d_page_table, e->h_page_table.data(),
                   (size_t)NUM_QSA_LAYERS * e->max_logical_blks * sizeof(int32_t), cudaMemcpyHostToDevice);
        mflash_cg_set_mode(handle, 3);
        return 3;
    }

    // Spill Mode (Mode 2 if use_la else Mode 1): Balanced Per-Request Hot-Zone HBM Population!
    std::vector<int32_t> keep_bids;
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        int32_t *pt_layer = &e->h_page_table[(size_t)q * (size_t)e->max_logical_blks];
        const uint32_t *lba_layer = &e->h_lba_table[(size_t)q * (size_t)e->max_logical_blks];
        uint8_t *ac_layer = &e->h_access_cnt[(size_t)q * (size_t)e->max_logical_blks];

        // Reset layer slots & page table cleanly before balanced loading
        std::fill(pt_layer, pt_layer + e->max_logical_blks, -1);
        std::fill(ac_layer, ac_layer + e->max_logical_blks, 0);
        for (uint32_t k = 0; k < spl; ++k) {
            e->slot_meta[(size_t)q * spl + k] = {-1, 0, 0, 0};
        }
        e->free_cursor[q] = 0;
        e->clock_hand[q] = 0;

        uint32_t quota = (num_reqs > 0) ? ((spl > 64U ? (spl - 64U) : spl) / (uint32_t)num_reqs) : spl;
        e->miss_reqs_tmp.clear();

        for (int r = 0; r < num_reqs; ++r) {
            int32_t rs = active_req_slots[r];
            int32_t nblks = e->req_prefill_blks[rs];
            int32_t base = e->req_base_blk[rs];
            if (nblks <= 0) continue;

            keep_bids.clear();
            int32_t cap_r = std::min((int32_t)quota, nblks);
            // 1. Attention sinks: 0 .. min(nblks, 64, max(16, cap_r / 8))
            int32_t n_sink = std::min(std::min(nblks, 64), std::max(16, cap_r / 8));
            n_sink = std::min(n_sink, cap_r);
            for (int32_t bid = 0; bid < n_sink; ++bid) keep_bids.push_back(bid);

            // 2. Recent sliding-window tail: 60% of remaining quota (up to 4096 multi-req / 16384 single-req)
            int32_t rem_r = cap_r - n_sink;
            int32_t tail_cap = (num_reqs == 1) ? 16384 : 4096;
            int32_t n_tail = std::min(std::min((rem_r * 3) / 5, tail_cap), std::max(0, nblks - n_sink));
            int32_t tail_start = nblks - n_tail;
            for (int32_t bid = tail_start; bid < nblks; ++bid) keep_bids.push_back(bid);

            // 3. Uniform strided middle blocks across [n_sink, tail_start)
            int32_t n_mid_want = cap_r - (int32_t)keep_bids.size();
            int32_t mid_len = tail_start - n_sink;
            if (n_mid_want > 0 && mid_len > 0) {
                for (int32_t k = 0; k < n_mid_want; ++k) {
                    int32_t bid = n_sink + (int32_t)(((int64_t)k * mid_len) / n_mid_want);
                    keep_bids.push_back(bid);
                }
            }

            for (int32_t bid : keep_bids) {
                if (e->free_cursor[q] >= spl) break;
                int32_t lidx = base + bid;
                if (pt_layer[lidx] >= 0) continue;
                uint32_t gslot = (uint32_t)q * spl + (e->free_cursor[q]++);
                uint8_t freq = (bid < n_sink) ? 8 : ((bid >= tail_start) ? 5 : 2);
                uint8_t pin = (bid < 16) ? 1 : 0;
                e->slot_meta[gslot] = {lidx, 0, freq, pin};
                pt_layer[lidx] = (int32_t)gslot;
                ac_layer[lidx] = 2;
                e->miss_reqs_tmp.push_back({lba_layer[lidx], gslot});
            }
        }

        // Batch read selected hot-zone blocks via 8-queue io_uring + H2D in chunks <= MAX_MISS_PER_LAYER
        uint32_t nm = (uint32_t)e->miss_reqs_tmp.size();
        if (nm > 0) {
            std::sort(e->miss_reqs_tmp.begin(), e->miss_reqs_tmp.end(),
                      [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });
            uint32_t off = 0;
            uint32_t chunk_lim = std::min((uint32_t)MAX_MISS_PER_LAYER, (uint32_t)16384);
            while (off < nm) {
                uint32_t cur = std::min(chunk_lim, nm - off);
                e->spans_tmp.clear();
                for (uint32_t i = 0; i < cur; ) {
                    uint32_t lba0 = e->miss_reqs_tmp[off + i].lba;
                    uint32_t run = 1;
                    while (i + run < cur && run < 32U && e->miss_reqs_tmp[off + i + run].lba == lba0 + run) ++run;
                    e->spans_tmp.push_back({lba0, i, run});
                    i += run;
                }
                parallel_uring_read_spans(e, e->spans_tmp.data(), (uint32_t)e->spans_tmp.size(), e->h_staging);
                for (uint32_t i = 0; i < cur; ++i) {
                    cudaMemcpy(e->d_hbm_pool + (size_t)e->miss_reqs_tmp[off + i].hbm_slot * BLOCK_BYTES,
                               e->h_staging + (size_t)i * BLOCK_BYTES, BLOCK_BYTES, cudaMemcpyHostToDevice);
                }
                off += cur;
            }
        }
    }

    // Sync initial Spill-Mode HBM residency page table to GPU for optional residency tie-breaking
    cudaMemcpy(e->d_page_table, e->h_page_table.data(),
               (size_t)NUM_QSA_LAYERS * e->max_logical_blks * sizeof(int32_t), cudaMemcpyHostToDevice);

    int target_mode = (e->use_la_flag != 0) ? 2 : 1;
    mflash_cg_set_mode(handle, target_mode);
    return target_mode;
}

int mflash_cg_read_selected_prefill_blocks(
    void *handle,
    int32_t r_slot,
    int q_idx,
    const int32_t *bids,
    uint32_t n_bids,
    void *aligned_host_out
) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    if (r_slot <= 0 || r_slot >= MAX_BS) return -EINVAL;
    if (n_bids == 0) return 0;
    int32_t base = e->req_base_blk[r_slot];
    const uint32_t *lba_layer = &e->h_lba_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    uint32_t chunk_lim = std::min((uint32_t)MAX_MISS_PER_LAYER, 32768U);
    uint32_t off = 0;
    while (off < n_bids) {
        uint32_t cur = std::min(chunk_lim, n_bids - off);
        e->spans_tmp.clear();
        for (uint32_t i = 0; i < cur; ) {
            uint32_t lba0 = lba_layer[base + bids[off + i]];
            uint32_t run = 1;
            while (i + run < cur && run < 64U && lba_layer[base + bids[off + i + run]] == lba0 + run) ++run;
            e->spans_tmp.push_back({lba0, i, run});
            i += run;
        }
        int rc = parallel_uring_read_spans(e, e->spans_tmp.data(), (uint32_t)e->spans_tmp.size(), e->h_staging);
        if (rc != 0) return rc;
        memcpy((uint8_t *)aligned_host_out + (size_t)off * BLOCK_BYTES, e->h_staging, (size_t)cur * BLOCK_BYTES);
        off += cur;
    }
    return 0;
}

int mflash_cg_bench_uring(void *handle, uint32_t n_blocks, uint32_t run_len, double *out_gbps, double *out_kiops) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    if (n_blocks > (uint32_t)MAX_MISS_PER_LAYER) n_blocks = (uint32_t)MAX_MISS_PER_LAYER;
    if (run_len == 0) run_len = 1;
    std::vector<IoSpan> spans;
    uint32_t stride_blks = std::max(1U, (uint32_t)((e->num_ssd_blocks - run_len - 1U) / std::max(1U, n_blocks / run_len)));
    uint32_t off = 0;
    uint32_t k = 0;
    while (off + run_len <= n_blocks) {
        uint32_t lba = (uint32_t)(((uint64_t)k * 2654435761ULL) % (e->num_ssd_blocks - run_len - 1U));
        spans.push_back({lba, off, run_len});
        off += run_len;
        ++k;
    }
    // Warmup once
    parallel_uring_read_spans(e, spans.data(), (uint32_t)spans.size(), e->h_staging);
    auto t0 = std::chrono::steady_clock::now();
    const int iters = 10;
    for (int it = 0; it < iters; ++it) {
        int rc = parallel_uring_read_spans(e, spans.data(), (uint32_t)spans.size(), e->h_staging);
        if (rc != 0) return rc;
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double tot_blks = (double)off * (double)iters;
    double tot_gb = (tot_blks * BLOCK_BYTES) / 1e9;
    *out_gbps = tot_gb / sec;
    *out_kiops = (tot_blks / sec) / 1000.0;
    return 0;
}

void mflash_cg_apply_residency_bonus(
    void *handle,
    int q_idx,
    int bs,
    int logits_stride,
    uint64_t d_logits_ptr,
    uint64_t d_comp_lens_ptr,
    uint64_t d_req_slots_ptr,
    float bonus_scale,
    uint64_t stream_raw
) {
    (void)bonus_scale;
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    cudaStream_t st = (cudaStream_t)(uintptr_t)stream_raw;
    mflash_residency_bonus_kernel<<<bs, 256, 0, st>>>(
        q_idx, bs, logits_stride, e->d_bonus_scale,
        e->d_mode, e->d_page_table, e->d_req_base_blk,
        (const int32_t *)(uintptr_t)d_req_slots_ptr,
        (const int32_t *)(uintptr_t)d_comp_lens_ptr,
        (float *)(uintptr_t)d_logits_ptr
    );
}

void mflash_cg_post_prefetch(
    void *handle,
    int q_idx,
    int required_mode,
    int bs,
    int k_stride,
    uint64_t d_blk_ids_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t d_seq_lens_ptr,
    uint64_t stream_raw
) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    cudaStream_t st = (cudaStream_t)(uintptr_t)stream_raw;
    mflash_post_and_ring_doorbell_kernel<<<1, 256, 0, st>>>(
        q_idx, required_mode, e->use_la_flag, bs, k_stride,
        (const int32_t *)(uintptr_t)d_blk_ids_ptr,
        (const int32_t *)(uintptr_t)d_req_slots_ptr,
        (const int32_t *)(uintptr_t)d_seq_lens_ptr,
        e->d_mode, e->d_layer_seq, e->d_doorbells, e->d_layer_blk_ids
    );
}

void mflash_cg_finish_and_pack(
    void *handle,
    int q_idx,
    int bs,
    int stride,
    uint64_t d_k_new_fp8_ptr,
    uint64_t d_v_new_fp8_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t d_seq_lens_ptr,
    uint64_t d_packed_k_bf16_ptr,
    uint64_t d_packed_v_bf16_ptr,
    uint64_t d_valid_counts_ptr,
    uint64_t stream_raw
) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    cudaStream_t st = (cudaStream_t)(uintptr_t)stream_raw;
    int bank = q_idx & 1;
    const uint4 *d_st_bank = (const uint4 *)(e->d_staging + (size_t)bank * (size_t)MAX_MISS_PER_LAYER * BLOCK_BYTES);

    mflash_wait_ready_kernel<<<bs, 256, 0, st>>>(
        q_idx, bs, e->d_mode, e->d_layer_seq, e->d_doorbells,
        e->d_wait_ns, e->d_steps, e->d_timeout_flag,
        e->d_cur_miss_count, e->d_cur_valid_counts,
        e->d_cur_miss_dst, e->d_cur_resolved_slots,
        e->d_layer_blk_ids, e->d_page_table, e->d_req_base_blk,
        (const int32_t *)(uintptr_t)d_req_slots_ptr,
        (const int32_t *)(uintptr_t)d_seq_lens_ptr
    );

    mflash_scatter_mapped_4k_kernel<<<256, 256, 0, st>>>(
        e->d_mode, e->d_cur_miss_count, e->d_cur_miss_dst, d_st_bank, (uint4 *)e->d_hbm_pool
    );

    dim3 grid((unsigned)bs, (unsigned)(TOPK_BLKS + 1), 1U);
    mflash_pack_trtllm_kv_kernel<<<grid, 256, 0, st>>>(
        q_idx, stride, e->d_mode, e->d_layer_seq, e->d_doorbells,
        e->d_cur_valid_counts, e->d_cur_resolved_slots,
        e->d_hbm_pool, e->d_tail_kv,
        e->d_page_table, e->d_req_base_blk,
        e->d_decode_free_head, e->d_decode_free_pool,
        (const uint8_t *)(uintptr_t)d_k_new_fp8_ptr,
        (const uint8_t *)(uintptr_t)d_v_new_fp8_ptr,
        (const int32_t *)(uintptr_t)d_req_slots_ptr,
        (const int32_t *)(uintptr_t)d_seq_lens_ptr,
        (uint16_t *)(uintptr_t)d_packed_k_bf16_ptr,
        (uint16_t *)(uintptr_t)d_packed_v_bf16_ptr,
        (int32_t *)(uintptr_t)d_valid_counts_ptr
    );
}

int mflash_cg_save_session(void *handle, int32_t r_slot, const char *meta_path) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    if (!e || r_slot <= 0 || r_slot >= MAX_BS) return -EINVAL;
    mflash_cg_drain_flushes(handle);
    if (fsync(e->ssd_fd) != 0) {
        fprintf(stderr, "mflash_cg_save_session fsync ssd failed: %s\n", strerror(errno));
    }
    int32_t base = e->req_base_blk[r_slot];
    int32_t nblks = e->req_prefill_blks[r_slot];
    uint64_t ssd_cursor = e->ssd_cursor;
    FILE *fp = fopen(meta_path, "wb");
    if (!fp) return -errno;
    uint32_t magic = 0x4D464B56U;
    uint32_t num_layers = (uint32_t)NUM_QSA_LAYERS;
    fwrite(&magic, sizeof(uint32_t), 1, fp);
    fwrite(&num_layers, sizeof(uint32_t), 1, fp);
    fwrite(&nblks, sizeof(int32_t), 1, fp);
    fwrite(&ssd_cursor, sizeof(uint64_t), 1, fp);
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        const uint32_t *lba_layer = &e->h_lba_table[(size_t)q * (size_t)e->max_logical_blks];
        if (nblks > 0) {
            fwrite(lba_layer + base, sizeof(uint32_t), (size_t)nblks, fp);
        }
    }
    fflush(fp);
    fsync(fileno(fp));
    fclose(fp);
    return 0;
}

int mflash_cg_load_session(
    void *handle,
    int32_t r_slot,
    uint32_t greq,
    int32_t expected_max_tokens,
    const char *meta_path
) {
    MFlashCGEngineV2 *e = (MFlashCGEngineV2 *)handle;
    if (!e || r_slot <= 0 || r_slot >= MAX_BS) return -EINVAL;
    FILE *fp = fopen(meta_path, "rb");
    if (!fp) return -errno;
    uint32_t magic = 0, num_layers = 0;
    int32_t nblks = 0;
    uint64_t ssd_cursor = 0;
    if (fread(&magic, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&num_layers, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&nblks, sizeof(int32_t), 1, fp) != 1 ||
        fread(&ssd_cursor, sizeof(uint64_t), 1, fp) != 1 ||
        magic != 0x4D464B56U || num_layers != (uint32_t)NUM_QSA_LAYERS || nblks < 0) {
        fclose(fp);
        return -EINVAL;
    }
    int32_t needed_tokens = std::max(expected_max_tokens, nblks * 4 + 512);
    mflash_cg_register_request(handle, r_slot, greq, needed_tokens);
    int32_t base = e->req_base_blk[r_slot];
    if (base + nblks > e->max_logical_blks) {
        fclose(fp);
        return -ENOMEM;
    }
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        uint32_t *lba_layer = &e->h_lba_table[(size_t)q * (size_t)e->max_logical_blks];
        if (nblks > 0 && fread(lba_layer + base, sizeof(uint32_t), (size_t)nblks, fp) != (size_t)nblks) {
            fclose(fp);
            return -EIO;
        }
    }
    e->req_prefill_blks[r_slot] = nblks;
    e->ssd_cursor = ssd_cursor;
    fclose(fp);
    return nblks;
}

} // extern "C"
