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

#ifndef IORING_SETUP_SQPOLL
#define IORING_SETUP_SQPOLL (1U << 1)
#endif
#ifndef IORING_SETUP_SQ_AFF
#define IORING_SETUP_SQ_AFF (1U << 2)
#endif
#ifndef IORING_SQ_NEED_WAKEUP
#define IORING_SQ_NEED_WAKEUP (1U << 0)
#endif
#ifndef IORING_ENTER_SQ_WAKEUP
#define IORING_ENTER_SQ_WAKEUP (1U << 1)
#endif
#ifndef IOSQE_FIXED_FILE
#define IOSQE_FIXED_FILE (1U << 0)
#endif

constexpr uint32_t BLOCK_BYTES = 4096U;
constexpr uint32_t TAIL_COMPLETED_SLOT = 0xFFFFFFFEU;
constexpr uint32_t SRC_TAG_VICTIM_BIT = 0x80000000U;
constexpr uint32_t SRC_TAG_SPEC_HBM_BIT = 0x40000000U;
constexpr uint32_t SRC_TAG_STAGING_BIT = 0x20000000U;
constexpr uint32_t SRC_TAG_MASK = 0x1FFFFFFFU;
constexpr int32_t SPEC_BID_SSD_OK_BIT = 0x40000000;
constexpr int32_t SPEC_BID_MASK = 0x3FFFFFFF;
constexpr int32_t PTE_TIER_DRAM_BIT = 0x40000000;
constexpr int32_t PTE_SLOT_MASK = 0x3FFFFFFF;

constexpr int NUM_QSA_LAYERS = 10;
constexpr int MAX_BS = 104;
constexpr int TOPK_BLKS = 512;
constexpr int STAGING_BANKS = 2;
constexpr int MAX_MISS_PER_LAYER = MAX_BS * (TOPK_BLKS + 2); // 53,456 blocks (~208.8 MiB/bank)
constexpr int MAX_PT_DELTAS = 2 * MAX_MISS_PER_LAYER;        // headroom for evict + insert per step
constexpr int SPEC_HBM_SLOTS_PER_BANK = 16384;               // 64 MiB/bank x 2 banks = 128 MiB VRAM
constexpr int DEFAULT_MAX_LOGICAL_BLKS = 393216;
constexpr int MAX_DECODE_FREE = 8192;
constexpr int NUM_IO_WORKERS = 8;
constexpr int URING_DEPTH = 1024;
constexpr int FLUSH_RING_CAP = 32768;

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

__device__ __forceinline__ void st_volatile_sys_u64(volatile uint64_t *ptr, uint64_t val) {
    asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

struct alignas(4096) LayerDoorbell {
    // Phase 2 / Sync (Layer L exact)
    volatile uint64_t posted_seq;
    volatile uint64_t ready_seq;
    uint32_t batch_size;
    volatile uint32_t miss_count;
    volatile uint32_t pt_evict_count;
    volatile uint32_t pt_insert_count;
    volatile uint32_t host_pt_dirty;
    uint32_t pad0[3];

    alignas(16) int32_t req_slots[MAX_BS];
    alignas(16) int32_t seq_lens[MAX_BS];
    alignas(16) int32_t blk_ids[MAX_BS * TOPK_BLKS];

    alignas(16) uint32_t miss_dst_slots[MAX_MISS_PER_LAYER];
    alignas(16) uint32_t miss_src_tags[MAX_MISS_PER_LAYER];
    alignas(16) uint32_t resolved_slots[MAX_BS * TOPK_BLKS];
    alignas(16) uint32_t valid_blk_counts[MAX_BS];

    alignas(16) int32_t pt_evict_lidx[MAX_PT_DELTAS];
    alignas(16) int32_t pt_insert_lidx[MAX_PT_DELTAS];
    alignas(16) int32_t pt_insert_slot[MAX_PT_DELTAS];

    // Phase 1 (Layer L-3 speculative, strictly disjoint from Phase 2 fields)
    volatile uint64_t spec_posted_seq;
    volatile uint64_t spec_ready_seq;
    uint32_t spec_batch_size;
    uint32_t spec_k_pre;
    volatile uint32_t spec_miss_count;
    uint32_t spec_pad[3];
    alignas(16) int32_t spec_req_slots[MAX_BS];
    alignas(16) int32_t spec_seq_lens[MAX_BS];
    alignas(16) int32_t spec_blk_ids[MAX_BS * TOPK_BLKS];
    alignas(16) uint32_t spec_miss_src[SPEC_HBM_SLOTS_PER_BANK];

    volatile uint64_t slot_flush_seq[MAX_BS];
    int32_t flush_req_slots[MAX_BS];
    int32_t flush_blk_idx[MAX_BS];

    alignas(4096) uint8_t flush_data[MAX_BS][BLOCK_BYTES];
};

static_assert(sizeof(LayerDoorbell) % 4096 == 0, "LayerDoorbell must be 4K aligned");
static_assert(offsetof(LayerDoorbell, miss_dst_slots) % 16 == 0, "miss_dst_slots must be 16B aligned");
static_assert(offsetof(LayerDoorbell, miss_src_tags) % 16 == 0, "miss_src_tags must be 16B aligned");
static_assert(offsetof(LayerDoorbell, resolved_slots) % 16 == 0, "resolved_slots must be 16B aligned");
static_assert(offsetof(LayerDoorbell, pt_evict_lidx) % 16 == 0, "pt_evict_lidx must be 16B aligned");
static_assert(offsetof(LayerDoorbell, spec_blk_ids) % 16 == 0, "spec_blk_ids must be 16B aligned");
static_assert(offsetof(LayerDoorbell, spec_miss_src) % 16 == 0, "spec_miss_src must be 16B aligned");
static_assert(offsetof(LayerDoorbell, flush_data) % 4096 == 0, "flush_data must be 4K aligned");

// ======================== CUDA Kernels ========================

// Mode 4 Phase 1 (Layer L-3): select exact top K_pre from unsorted fast_topk(512) output.
// When has_victim > 0: fast_topk ran on UNBIASED L-3 logits; this kernel keeps raw Top-k_pre
// for Host Victim Cache DMA AND tags SSD-eligible high-confidence entries with SPEC_BID_SSD_OK_BIT.
__global__ void mflash_select_kpre_phase1_kernel(
    int q_idx,
    int bs,
    int logits_stride,
    int has_victim,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ d_k_pre,
    const float *__restrict__ d_spec_bonus_scale,
    const int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ req_slots,
    const float *__restrict__ logits,
    const int32_t *__restrict__ blk512,
    const int32_t *__restrict__ comp_lens,
    LayerDoorbell *__restrict__ d_doorbells
) {
    if (*d_mode != 4) return;
    int b = blockIdx.x;
    if (b >= bs) return;
    int tid = threadIdx.x; // 0..511

    int k_pre = *d_k_pre;
    if (k_pre < 1) k_pre = 1;
    if (k_pre > TOPK_BLKS) k_pre = TOPK_BLKS;

    int32_t bid = blk512[(size_t)b * TOPK_BLKS + (size_t)tid];
    LayerDoorbell *db = &d_doorbells[q_idx];

    __shared__ float s_val[TOPK_BLKS];
    __shared__ int32_t s_id[TOPK_BLKS];
    __shared__ float s_boost[TOPK_BLKS];
    __shared__ float s_ssd_cutoff;

    int clen = comp_lens[b];
    const float *row = logits + (size_t)b * (size_t)logits_stride;
    float v = -1e30f;
    if (bid >= 0 && bid < clen) {
        float raw = row[bid];
        if (raw == raw) v = raw;
    }

    float ssd_bonus = *d_spec_bonus_scale;
    if (ssd_bonus < 0.0f) {
        ssd_bonus = (bs <= 8) ? 0.0f : (-ssd_bonus);
    }

    bool compute_ssd_mask = (has_victim != 0) && (ssd_bonus > 0.0f) && (clen > TOPK_BLKS);
    if (compute_ssd_mask) {
        int r_slot = req_slots[b];
        int32_t base = (r_slot > 0 && r_slot < MAX_BS) ? d_req_base_blk[r_slot] : -1;
        // Mean of all 512 top candidates (fast O(1) per thread, close proxy for upper-tail scale)
        // plus residency check
        s_val[tid] = (v > -1e10f && v < 1e20f) ? v : 0.0f;
        __syncthreads();
        for (int stride = 256; stride > 0; stride >>= 1) {
            if (tid < stride) s_val[tid] += s_val[tid + stride];
            __syncthreads();
        }
        float top_mean = fmaxf(s_val[0] / (float)TOPK_BLKS, 0.1f);
        bool is_res = false;
        if (base >= 0 && bid >= 0 && bid < clen && (base + bid) < c_max_logical_blks) {
            const int32_t *pt_layer = d_page_table + (size_t)q_idx * (size_t)c_max_logical_blks;
            is_res = (pt_layer[base + bid] >= 0);
        }
        // Note: row mean is smaller than top512 mean; scale gently (~0.5 * top_mean ~ row_mean)
        float boost_v = (is_res && v > -1e10f) ? (v + ssd_bonus * 0.65f * top_mean) : v;
        s_boost[tid] = boost_v;
        __syncthreads();
        for (int k = 2; k <= TOPK_BLKS; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int ixj = tid ^ j;
                if (ixj > tid) {
                    bool want_desc = ((tid & k) == 0);
                    float vi = s_boost[tid];
                    float vj = s_boost[ixj];
                    if (want_desc ? (vi < vj) : (vi > vj)) {
                        s_boost[tid] = vj;
                        s_boost[ixj] = vi;
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0) {
            s_ssd_cutoff = s_boost[k_pre - 1];
        }
        __syncthreads();
    } else if (tid == 0) {
        s_ssd_cutoff = -1e30f;
    }
    __syncthreads();

    if (k_pre >= TOPK_BLKS && !compute_ssd_mask) {
        db->spec_blk_ids[b * TOPK_BLKS + tid] = (bid >= 0) ? (bid | SPEC_BID_SSD_OK_BIT) : -1;
        return;
    }

    s_val[tid] = v;
    s_id[tid] = bid;
    __syncthreads();

    for (int k = 2; k <= TOPK_BLKS; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                bool want_desc = ((tid & k) == 0);
                float vi = s_val[tid];
                float vj = s_val[ixj];
                if (want_desc ? (vi < vj) : (vi > vj)) {
                    s_val[tid] = vj;
                    s_val[ixj] = vi;
                    int32_t idi = s_id[tid];
                    s_id[tid] = s_id[ixj];
                    s_id[ixj] = idi;
                }
            }
            __syncthreads();
        }
    }

    int32_t out_bid = -1;
    if (tid < k_pre && s_id[tid] >= 0) {
        out_bid = s_id[tid];
        if (!compute_ssd_mask || s_val[tid] >= s_ssd_cutoff) {
            out_bid |= SPEC_BID_SSD_OK_BIT;
        }
    }
    db->spec_blk_ids[b * TOPK_BLKS + tid] = out_bid;
}

__global__ void mflash_ring_phase1_doorbell_kernel(
    int q_idx,
    int bs,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ d_k_pre,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    uint64_t *__restrict__ d_spec_layer_seq,
    LayerDoorbell *__restrict__ d_doorbells
) {
    if (*d_mode != 4) return;
    int tid = threadIdx.x;
    LayerDoorbell *db = &d_doorbells[q_idx];
    if (tid == 0) {
        int kp = *d_k_pre;
        if (kp < 1) kp = 1;
        if (kp > TOPK_BLKS) kp = TOPK_BLKS;
        db->spec_batch_size = (uint32_t)bs;
        db->spec_k_pre = (uint32_t)kp;
    }
    if (tid < bs) {
        db->spec_req_slots[tid] = req_slots[tid];
        db->spec_seq_lens[tid] = seq_lens[tid];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        uint64_t ns = d_spec_layer_seq[q_idx] + 1ULL;
        d_spec_layer_seq[q_idx] = ns;
        st_volatile_sys_u64(&db->spec_posted_seq, ns);
    }
}

__global__ void mflash_mode5_p1_clear_kernel(
    int q_idx,
    const int32_t *__restrict__ d_mode,
    uint32_t *__restrict__ d_cur_spec_mc,
    const int32_t *__restrict__ d_spec_prev_lidx,
    int32_t *__restrict__ d_spec_slot
) {
    if (*d_mode != 5) return;
    uint32_t prev = d_cur_spec_mc[q_idx];
    if (prev > (uint32_t)SPEC_HBM_SLOTS_PER_BANK) prev = (uint32_t)SPEC_HBM_SLOTS_PER_BANK;
    int32_t *sl = d_spec_slot + (size_t)q_idx * (size_t)c_max_logical_blks;
    const int32_t *pl = d_spec_prev_lidx + (size_t)q_idx * (size_t)SPEC_HBM_SLOTS_PER_BANK;
    for (uint32_t i = (uint32_t)threadIdx.x; i < prev; i += 256U) {
        int32_t lidx = pl[i];
        if (lidx >= 0 && lidx < c_max_logical_blks) sl[lidx] = -1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        d_cur_spec_mc[q_idx] = 0U;
    }
}

__global__ void mflash_mode5_p1_collect_kernel(
    int q_idx,
    int bs,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ d_k_pre,
    const int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_victim_table,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ blk512,
    const int32_t *__restrict__ comp_lens,
    int32_t *__restrict__ d_spec_slot,
    uint32_t *__restrict__ d_cur_spec_mc,
    int32_t *__restrict__ d_spec_prev_lidx,
    uint32_t *__restrict__ d_spec_src_vslot
) {
    if (*d_mode != 5) return;
    int b = blockIdx.x;
    if (b >= bs) return;
    int tid = threadIdx.x; // 0..511
    int k_pre = *d_k_pre;
    if (k_pre < 1) k_pre = 1;
    if (k_pre > TOPK_BLKS) k_pre = TOPK_BLKS;
    if (tid >= k_pre) return;

    int r_slot = req_slots[b];
    if (r_slot <= 0 || r_slot >= MAX_BS) return;
    int clen = comp_lens[b];
    int32_t bid = blk512[(size_t)b * TOPK_BLKS + (size_t)tid];
    if (bid < 0 || bid >= clen) return;
    int32_t lidx = d_req_base_blk[r_slot] + bid;
    if (lidx < 0 || lidx >= c_max_logical_blks) return;

    const int32_t *pt_layer = d_page_table + (size_t)q_idx * (size_t)c_max_logical_blks;
    int32_t pte = pt_layer[lidx];
    if (pte >= 0 && !(pte & PTE_TIER_DRAM_BIT)) return;

    int32_t vslot = (pte >= 0 && (pte & PTE_TIER_DRAM_BIT))
                        ? (pte & PTE_SLOT_MASK)
                        : (d_victim_table ? d_victim_table[(size_t)q_idx * (size_t)c_max_logical_blks + (size_t)lidx] : -1);
    if (vslot < 0) return;

    int32_t *sl = d_spec_slot + (size_t)q_idx * (size_t)c_max_logical_blks;
    if (atomicCAS(&sl[lidx], -1, -2) == -1) {
        uint32_t s = atomicAdd(&d_cur_spec_mc[q_idx], 1U);
        if (s < (uint32_t)SPEC_HBM_SLOTS_PER_BANK) {
            sl[lidx] = (int32_t)s;
            size_t base_s = (size_t)q_idx * (size_t)SPEC_HBM_SLOTS_PER_BANK + (size_t)s;
            d_spec_prev_lidx[base_s] = lidx;
            d_spec_src_vslot[base_s] = (uint32_t)vslot;
        } else {
            sl[lidx] = -1;
        }
    }
}

__global__ void mflash_wait_phase1_dma_kernel(
    int q_idx,
    const int32_t *__restrict__ d_mode,
    const uint64_t *__restrict__ d_spec_layer_seq,
    const LayerDoorbell *__restrict__ d_doorbells,
    uint32_t *__restrict__ d_cur_spec_mc,
    uint32_t *__restrict__ d_timeout_flag
) {
    if (threadIdx.x != 0) return;
    int mode = *d_mode;
    if (mode != 4) {
        if (mode != 5) d_cur_spec_mc[q_idx] = 0U;
        return;
    }
    const LayerDoorbell *db = &d_doorbells[q_idx];
    uint64_t target = d_spec_layer_seq[q_idx];
    const volatile uint64_t *ready_ptr = &db->spec_ready_seq;
    uint64_t t0 = read_globaltimer_ns();
    const uint64_t max_ns = 20000000000ULL;
    while (ld_volatile_sys_u64(ready_ptr) < target) {
        if (read_globaltimer_ns() - t0 > max_ns) {
            *d_timeout_flag = 1U;
            d_cur_spec_mc[q_idx] = 0U;
            return;
        }
    }
    __threadfence_system();
    d_cur_spec_mc[q_idx] = ld_volatile_sys_u32(&db->spec_miss_count);
}

__global__ void mflash_spec_dma_scatter_kernel(
    int q_idx,
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_cur_spec_mc,
    const LayerDoorbell *__restrict__ d_doorbells,
    const uint32_t *__restrict__ d_spec_src_vslot,
    const uint4 *__restrict__ d_victim_pool,
    const uint4 *__restrict__ d_spec_staging_bank,
    uint4 *__restrict__ d_spec_hbm_bank
) {
    int mode = *d_mode;
    if (mode != 4 && mode != 5) return;
    uint32_t mc = d_cur_spec_mc[q_idx];
    if (mc > (uint32_t)SPEC_HBM_SLOTS_PER_BANK) mc = (uint32_t)SPEC_HBM_SLOTS_PER_BANK;
    if (mc == 0U) return;
    const LayerDoorbell *db = &d_doorbells[q_idx];
    const uint32_t *m5_vslots = d_spec_src_vslot ? (d_spec_src_vslot + (size_t)q_idx * (size_t)SPEC_HBM_SLOTS_PER_BANK) : nullptr;
    uint32_t tid = (uint32_t)threadIdx.x;
    uint32_t gstride = (uint32_t)gridDim.x;
    __shared__ uint32_t s_tag0;
    __shared__ uint32_t s_tag1;

    uint32_t blk = (uint32_t)blockIdx.x;
    for (; blk + gstride < mc; blk += 2U * gstride) {
        if (tid == 0) {
            if (mode == 5) {
                s_tag0 = SRC_TAG_VICTIM_BIT | m5_vslots[blk];
                s_tag1 = SRC_TAG_VICTIM_BIT | m5_vslots[blk + gstride];
            } else {
                s_tag0 = db->spec_miss_src[blk];
                s_tag1 = db->spec_miss_src[blk + gstride];
            }
        }
        __syncthreads();
        uint32_t t0 = s_tag0;
        uint32_t t1 = s_tag1;
        const uint4 *p0 = (t0 & SRC_TAG_VICTIM_BIT)
            ? (d_victim_pool + (size_t)(t0 & SRC_TAG_MASK) * 256ULL)
            : (d_spec_staging_bank + (size_t)(t0 & SRC_TAG_MASK) * 256ULL);
        const uint4 *p1 = (t1 & SRC_TAG_VICTIM_BIT)
            ? (d_victim_pool + (size_t)(t1 & SRC_TAG_MASK) * 256ULL)
            : (d_spec_staging_bank + (size_t)(t1 & SRC_TAG_MASK) * 256ULL);
        uint4 v0 = p0[tid];
        uint4 v1 = p1[tid];
        d_spec_hbm_bank[(size_t)blk * 256ULL + tid] = v0;
        d_spec_hbm_bank[(size_t)(blk + gstride) * 256ULL + tid] = v1;
        __syncthreads();
    }
    if (blk < mc) {
        if (tid == 0) {
            s_tag0 = (mode == 5) ? (SRC_TAG_VICTIM_BIT | m5_vslots[blk]) : db->spec_miss_src[blk];
        }
        __syncthreads();
        uint32_t t0 = s_tag0;
        const uint4 *p0 = (t0 & SRC_TAG_VICTIM_BIT)
            ? (d_victim_pool + (size_t)(t0 & SRC_TAG_MASK) * 256ULL)
            : (d_spec_staging_bank + (size_t)(t0 & SRC_TAG_MASK) * 256ULL);
        d_spec_hbm_bank[(size_t)blk * 256ULL + tid] = p0[tid];
    }
}

// Single-CTA fused post+ring doorbell <<<1, 256>>> inside CUDA Graph
__global__ void mflash_post_and_ring_doorbell_kernel(
    int q_idx,
    int required_mode,   // 2 = Mode 2 Lookahead-only, 1 = Layer L exact (Mode 1/3/4/5)
    int use_la_flag,
    int bs,
    int k_stride,
    const int32_t *__restrict__ blk_ids,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    const int32_t *__restrict__ d_mode,
    uint64_t *__restrict__ d_layer_seq,
    LayerDoorbell *__restrict__ d_doorbells,
    int32_t *__restrict__ d_layer_blk_ids,
    const int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    const uint32_t *__restrict__ d_flush_pending,
    uint32_t *__restrict__ d_layer_bypass
) {
    int mode = *d_mode;
    if (mode == 0) return;

    int tid = threadIdx.x;

    // Mode 3 & Mode 5: GPU-Direct -> copy blk_ids ONLY to GPU HBM (zero PCIe/CPU round-trip!)
    if (mode == 3 || mode == 5) {
        int active_req_mode = (use_la_flag == 2) ? 2 : 1;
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

    bool match = (mode == required_mode) || (mode == 4 && required_mode == 1);
    if (!match) return;

    __shared__ uint32_t s_need_cpu;
    if (tid == 0) {
        bool dirty = (ld_volatile_sys_u32(&d_doorbells[q_idx].host_pt_dirty) != 0U);
        bool need = (mode == 2) || dirty || (d_flush_pending != nullptr && d_flush_pending[q_idx] != 0U);
        s_need_cpu = need ? 1U : 0U;
    }
    __syncthreads();

    uint32_t local_cold = 0U;
    const int32_t *pt_layer = d_page_table ? (d_page_table + (size_t)q_idx * (size_t)c_max_logical_blks) : nullptr;
    for (int b = 0; b < bs; ++b) {
        int32_t *dst = d_layer_blk_ids + ((size_t)q_idx * MAX_BS + (size_t)b) * TOPK_BLKS;
        const int32_t *src = blk_ids + (size_t)b * (size_t)k_stride;
        int r_slot = req_slots[b];
        int slen = seq_lens[b];
        bool valid_req = (r_slot > 0 && r_slot < MAX_BS && slen >= 4);
        int max_hist_blk = valid_req ? ((slen - 1) >> 2) : 0;
        int32_t base = valid_req ? d_req_base_blk[r_slot] : 0;
        for (int j = tid; j < TOPK_BLKS; j += 256) {
            int32_t bid = (j < k_stride) ? src[j] : -1;
            dst[j] = bid;
            if (!s_need_cpu && valid_req && pt_layer && bid >= 0 && bid < max_hist_blk) {
                int32_t lidx = base + bid;
                if (lidx >= 0 && lidx < c_max_logical_blks && pt_layer[lidx] < 0) {
                    local_cold = 1U;
                }
            }
        }
    }
    if (local_cold) atomicOr(&s_need_cpu, 1U);
    __syncthreads();

    if (s_need_cpu == 0U && mode != 2) {
        if (tid == 0 && d_layer_bypass) d_layer_bypass[q_idx] = 1U;
        return;
    }
    if (tid == 0 && d_layer_bypass) d_layer_bypass[q_idx] = 0U;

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
        const int32_t *src = d_layer_blk_ids + ((size_t)q_idx * MAX_BS + (size_t)b) * TOPK_BLKS;
        for (int j = tid; j < TOPK_BLKS; j += 256) {
            db_dst[j] = src[j];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_volatile_sys_u64(&db->posted_seq, d_layer_seq[q_idx]);
    }
}

__global__ void mflash_wait_ready_kernel(
    int q_idx,
    int bs,
    int spec_active,
    const int32_t *__restrict__ d_mode,
    const uint64_t *__restrict__ d_layer_seq,
    LayerDoorbell *__restrict__ d_doorbells,
    uint64_t *__restrict__ d_wait_ns,
    uint64_t *__restrict__ d_steps,
    uint32_t *__restrict__ d_timeout_flag,
    uint32_t *__restrict__ d_cur_miss_count,
    uint32_t *__restrict__ d_cur_valid_counts,
    uint32_t *__restrict__ d_cur_miss_dst,
    uint32_t *__restrict__ d_cur_miss_src,
    uint32_t *__restrict__ d_cur_resolved_slots,
    const int32_t *__restrict__ d_layer_blk_ids,
    int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_victim_table,
    const int32_t *__restrict__ d_spec_slot,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    uint64_t *__restrict__ d_m5_stats,
    uint32_t *__restrict__ d_flush_pending,
    const uint32_t *__restrict__ d_layer_bypass,
    uint64_t *__restrict__ d_m4_bypass_stats
) {
    int mode = *d_mode;
    if (mode == 0) return;

    int b = blockIdx.x;
    int tid = threadIdx.x;
    bool gpu_bypass = (mode == 3 || mode == 5 || (mode != 2 && d_layer_bypass != nullptr && d_layer_bypass[q_idx] != 0U));

    if (gpu_bypass) {
        if (b == 0 && tid == 0) {
            *d_cur_miss_count = 0U;
            d_steps[q_idx] += 1ULL;
            if (mode != 3 && mode != 5 && d_m4_bypass_stats) {
                atomicAdd((unsigned long long *)&d_m4_bypass_stats[3], 1ULL);
            }
        }
        int r_slot = req_slots[b];
        int slen = seq_lens[b];
        if (r_slot <= 0 || r_slot >= MAX_BS || slen < 4) {
            if (tid == 0) d_cur_valid_counts[b] = 0U;
            return;
        }
        int max_hist_blk = (slen - 1) >> 2;
        int completed_tail_blk = ((slen & 3) == 0) ? max_hist_blk : -1;
        int32_t base = d_req_base_blk[r_slot];
        const int32_t *pt_layer = d_page_table + (size_t)q_idx * (size_t)c_max_logical_blks;
        const int32_t *vt_layer = (mode == 5 && d_victim_table) ? (d_victim_table + (size_t)q_idx * (size_t)c_max_logical_blks) : nullptr;
        const int32_t *sp_layer = (mode == 5 && spec_active && d_spec_slot) ? (d_spec_slot + (size_t)q_idx * (size_t)c_max_logical_blks) : nullptr;
        const int32_t *bids = d_layer_blk_ids + ((size_t)q_idx * MAX_BS + (size_t)b) * TOPK_BLKS;

        int bid0 = bids[tid];
        int bid1 = bids[tid + 256];
        uint32_t r0 = UINT32_MAX;
        uint8_t k0 = 0; // 1=hbm/tail, 2=spec_hbm, 3=uva
        if (bid0 >= 0) {
            if (bid0 < max_hist_blk) {
                int32_t lidx = base + bid0;
                if (lidx >= 0 && lidx < c_max_logical_blks) {
                    int32_t ps = pt_layer[lidx];
                    if (ps >= 0) {
                        if (ps & PTE_TIER_DRAM_BIT) {
                            r0 = SRC_TAG_VICTIM_BIT | (uint32_t)(ps & PTE_SLOT_MASK);
                            k0 = 3;
                        } else {
                            r0 = (uint32_t)ps;
                            k0 = 1;
                        }
                    } else if (mode == 5) {
                        if (sp_layer) {
                            int32_t sp = sp_layer[lidx];
                            if (sp >= 0) {
                                r0 = SRC_TAG_SPEC_HBM_BIT | (uint32_t)sp;
                                k0 = 2;
                            }
                        }
                        if (r0 == UINT32_MAX && vt_layer) {
                            int32_t vs = vt_layer[lidx];
                            if (vs >= 0) {
                                r0 = SRC_TAG_VICTIM_BIT | (uint32_t)vs;
                                k0 = 3;
                            }
                        }
                    }
                }
            } else if (bid0 == completed_tail_blk) {
                r0 = TAIL_COMPLETED_SLOT;
                k0 = 1;
            }
        }
        uint32_t r1 = UINT32_MAX;
        uint8_t k1 = 0;
        if (bid1 >= 0) {
            if (bid1 < max_hist_blk) {
                int32_t lidx = base + bid1;
                if (lidx >= 0 && lidx < c_max_logical_blks) {
                    int32_t ps = pt_layer[lidx];
                    if (ps >= 0) {
                        if (ps & PTE_TIER_DRAM_BIT) {
                            r1 = SRC_TAG_VICTIM_BIT | (uint32_t)(ps & PTE_SLOT_MASK);
                            k1 = 3;
                        } else {
                            r1 = (uint32_t)ps;
                            k1 = 1;
                        }
                    } else if (mode == 5) {
                        if (sp_layer) {
                            int32_t sp = sp_layer[lidx];
                            if (sp >= 0) {
                                r1 = SRC_TAG_SPEC_HBM_BIT | (uint32_t)sp;
                                k1 = 2;
                            }
                        }
                        if (r1 == UINT32_MAX && vt_layer) {
                            int32_t vs = vt_layer[lidx];
                            if (vs >= 0) {
                                r1 = SRC_TAG_VICTIM_BIT | (uint32_t)vs;
                                k1 = 3;
                            }
                        }
                    }
                }
            } else if (bid1 == completed_tail_blk) {
                r1 = TAIL_COMPLETED_SLOT;
                k1 = 1;
            }
        }
        uint32_t v0 = (r0 != UINT32_MAX) ? 1U : 0U;
        uint32_t v1 = (r1 != UINT32_MAX) ? 1U : 0U;

        __shared__ uint16_t s_warp_tot0[8];
        __shared__ uint16_t s_warp_tot1[8];
        __shared__ uint32_t s_m5_hbm;
        __shared__ uint32_t s_m5_spec;
        __shared__ uint32_t s_m5_uva;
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
        bool record_stats = (mode == 5 && d_m5_stats != nullptr) || (mode != 3 && mode != 5 && d_m4_bypass_stats != nullptr);
        if (record_stats) {
            if (tid == 0) { s_m5_hbm = 0U; s_m5_spec = 0U; s_m5_uva = 0U; }
            __syncthreads();
            uint32_t mh = __ballot_sync(0xFFFFFFFFU, k0 == 1);
            uint32_t mh1 = __ballot_sync(0xFFFFFFFFU, k1 == 1);
            uint32_t ms = __ballot_sync(0xFFFFFFFFU, k0 == 2);
            uint32_t ms1 = __ballot_sync(0xFFFFFFFFU, k1 == 2);
            uint32_t mu = __ballot_sync(0xFFFFFFFFU, k0 == 3);
            uint32_t mu1 = __ballot_sync(0xFFFFFFFFU, k1 == 3);
            if (lane == 0) {
                uint32_t ch = (uint32_t)(__popc(mh) + __popc(mh1));
                uint32_t cs = (uint32_t)(__popc(ms) + __popc(ms1));
                uint32_t cu = (uint32_t)(__popc(mu) + __popc(mu1));
                if (ch) atomicAdd(&s_m5_hbm, ch);
                if (cs) atomicAdd(&s_m5_spec, cs);
                if (cu) atomicAdd(&s_m5_uva, cu);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint16_t acc = 0;
            for (int w = 0; w < 8; ++w) { uint16_t t = s_warp_tot0[w]; s_warp_tot0[w] = acc; acc += t; }
            for (int w = 0; w < 8; ++w) { uint16_t t = s_warp_tot1[w]; s_warp_tot1[w] = acc; acc += t; }
            d_cur_valid_counts[b] = (uint32_t)acc;
            if (mode == 5 && d_m5_stats) {
                if (acc) atomicAdd((unsigned long long *)&d_m5_stats[0], (unsigned long long)acc);
                if (s_m5_hbm) atomicAdd((unsigned long long *)&d_m5_stats[1], (unsigned long long)s_m5_hbm);
                if (s_m5_spec) atomicAdd((unsigned long long *)&d_m5_stats[2], (unsigned long long)s_m5_spec);
                if (s_m5_uva) atomicAdd((unsigned long long *)&d_m5_stats[3], (unsigned long long)s_m5_uva);
            } else if (mode != 3 && mode != 5 && d_m4_bypass_stats) {
                if (acc) atomicAdd((unsigned long long *)&d_m4_bypass_stats[0], (unsigned long long)acc);
                if (s_m5_hbm) atomicAdd((unsigned long long *)&d_m4_bypass_stats[1], (unsigned long long)s_m5_hbm);
                if (s_m5_uva) atomicAdd((unsigned long long *)&d_m4_bypass_stats[2], (unsigned long long)s_m5_uva);
            }
        }
        __syncthreads();
        if (v0) d_cur_resolved_slots[b * TOPK_BLKS + s_warp_tot0[warp] + w_off0] = r0;
        if (v1) d_cur_resolved_slots[b * TOPK_BLKS + s_warp_tot1[warp] + w_off1] = r1;
        return;
    }

    // Mode 1 / 2 / 4: Wait on ready_seq, fence sysmem, copy metadata & sync d_page_table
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
        uint32_t mc_val = ld_volatile_sys_u32(&db->miss_count);
        s_mc = mc_val;
        if (b == 0) {
            d_wait_ns[q_idx] += (t1 - t0);
            d_steps[q_idx] += 1ULL;
            *d_cur_miss_count = mc_val;
            if (d_flush_pending) d_flush_pending[q_idx] = 0U;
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

    uint32_t mc = s_mc;
    uint32_t gtid = (uint32_t)b * 256U + (uint32_t)tid;
    uint32_t gstride = (uint32_t)bs * 256U;
    for (uint32_t i = gtid; i < mc; i += gstride) {
        d_cur_miss_dst[i] = db->miss_dst_slots[i];
        d_cur_miss_src[i] = db->miss_src_tags[i];
    }

    if (b == 0) {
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

// Residency-Aware Tie-Breaking Kernel
// - For Layer L (is_spec == 0): runs ONLY in Mode 1/2 (NEVER in Mode 4 --exact!)
// - For Phase 1 L-3 (is_spec == 1): runs ONLY in Mode 4 when no Victim Cache (or when explicitly enabled)
__global__ void mflash_residency_bonus_kernel(
    int q_idx,
    int bs,
    int logits_stride,
    int is_spec,
    const float *__restrict__ d_bonus_scale,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ comp_lens,
    float *__restrict__ logits
) {
    int mode = *d_mode;
    if (is_spec == 0) {
        if (mode != 1 && mode != 2) return;
    } else {
        if (mode != 4) return;
    }
    float bonus_scale = *d_bonus_scale;
    if (bonus_scale < 0.0f) {
        if (is_spec == 1 && bs <= 8) return;
        bonus_scale = -bonus_scale;
    }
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

// High-concurrency 2x-pipelined unified scatter from:
//  - d_spec_hbm_bank (HBM->HBM 1.8 TB/s, pre-staged at L-3!)
//  - d_victim_pool   (Zero-Copy UVA PCIe 50 GB/s!)
//  - d_staging_bank  (SSD delta / write-alloc PCIe 50 GB/s!)
__global__ void mflash_scatter_mapped_4k_kernel(
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_cur_miss_count,
    const uint32_t *__restrict__ d_cur_miss_dst,
    const uint32_t *__restrict__ d_cur_miss_src,
    const uint4 *__restrict__ d_staging_bank,
    const uint4 *__restrict__ d_victim_pool,
    const uint4 *__restrict__ d_spec_hbm_bank,
    uint4 *__restrict__ d_hbm_pool
) {
    int mode = *d_mode;
    if (mode != 1 && mode != 2 && mode != 4) return;
    uint32_t mc = *d_cur_miss_count;
    uint32_t tid = (uint32_t)threadIdx.x;
    uint32_t gstride = (uint32_t)gridDim.x;
    uint32_t blk = (uint32_t)blockIdx.x;

    auto get_src = [&](uint32_t tag) -> const uint4 * {
        if (tag & SRC_TAG_VICTIM_BIT) {
            return d_victim_pool + (size_t)(tag & SRC_TAG_MASK) * 256ULL;
        }
        if (tag & SRC_TAG_SPEC_HBM_BIT) {
            return d_spec_hbm_bank + (size_t)(tag & SRC_TAG_MASK) * 256ULL;
        }
        return d_staging_bank + (size_t)(tag & SRC_TAG_MASK) * 256ULL;
    };

    for (; blk + gstride < mc; blk += 2U * gstride) {
        uint32_t blk1 = blk + gstride;
        uint32_t dst0 = d_cur_miss_dst[blk];
        uint32_t dst1 = d_cur_miss_dst[blk1];
        uint32_t tag0 = d_cur_miss_src[blk];
        uint32_t tag1 = d_cur_miss_src[blk1];
        uint4 v0 = (dst0 != UINT32_MAX) ? get_src(tag0)[tid] : uint4{};
        uint4 v1 = (dst1 != UINT32_MAX) ? get_src(tag1)[tid] : uint4{};
        if (dst0 != UINT32_MAX) d_hbm_pool[(size_t)dst0 * 256ULL + tid] = v0;
        if (dst1 != UINT32_MAX) d_hbm_pool[(size_t)dst1 * 256ULL + tid] = v1;
    }
    if (blk < mc) {
        uint32_t dst0 = d_cur_miss_dst[blk];
        if (dst0 != UINT32_MAX) {
            uint32_t tag0 = d_cur_miss_src[blk];
            d_hbm_pool[(size_t)dst0 * 256ULL + tid] = get_src(tag0)[tid];
        }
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
    const uint8_t *__restrict__ d_victim_pool,
    const uint8_t *__restrict__ d_spec_hbm_bank,
    const uint8_t *__restrict__ d_staging_bank,
    uint8_t *__restrict__ d_tail_kv,
    int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    uint32_t *__restrict__ d_decode_free_head,
    const uint32_t *__restrict__ d_decode_free_pool,
    const uint8_t *__restrict__ k_new_fp8,
    const uint8_t *__restrict__ v_new_fp8,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    uint16_t *__restrict__ packed_k_bf16,
    uint16_t *__restrict__ packed_v_bf16,
    int32_t *__restrict__ valid_counts,
    uint32_t *__restrict__ d_flush_pending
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
        if (hbm_slot == TAIL_COMPLETED_SLOT) {
            int r_slot = req_slots[b];
            const uint8_t *tail_blk = d_tail_kv + ((size_t)r_slot * (size_t)NUM_QSA_LAYERS + (size_t)q_idx) * 4096ULL;
            for (int e = tid; e < 3072; e += 256) {
                s_blk[e] = tail_blk[e];
            }
            const uint8_t *kn = k_new_fp8 + (size_t)b * 512ULL;
            const uint8_t *vn = v_new_fp8 + (size_t)b * 512ULL;
            for (int e = tid; e < 512; e += 256) {
                s_blk[3072 + e] = kn[e];
                s_blk[3584 + e] = vn[e];
            }
        } else if (hbm_slot & SRC_TAG_VICTIM_BIT) {
            const uint4 *src = (const uint4 *)(d_victim_pool + (size_t)(hbm_slot & SRC_TAG_MASK) * 4096ULL);
            ((uint4 *)s_blk)[tid] = src[tid];
        } else if (hbm_slot & SRC_TAG_SPEC_HBM_BIT) {
            const uint4 *src = (const uint4 *)(d_spec_hbm_bank + (size_t)(hbm_slot & SRC_TAG_MASK) * 4096ULL);
            ((uint4 *)s_blk)[tid] = src[tid];
        } else if (hbm_slot & SRC_TAG_STAGING_BIT) {
            const uint4 *src = (const uint4 *)(d_staging_bank + (size_t)(hbm_slot & SRC_TAG_MASK) * 4096ULL);
            ((uint4 *)s_blk)[tid] = src[tid];
        } else {
            const uint4 *src = (const uint4 *)(d_hbm_pool + (size_t)hbm_slot * 4096ULL);
            ((uint4 *)s_blk)[tid] = src[tid];
        }
        __syncthreads();

        size_t row_base = ((size_t)b * (size_t)stride + (size_t)blk_idx * 4ULL) * 512ULL;
        for (int x = tid; x < 2048; x += 256) {
            int t = x >> 9;
            int hd = x & 511;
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
    int tail_cnt = (tail_idx == 3) ? 0 : (tail_idx + 1);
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

    if (tail_cnt > 0) {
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
    }

    if (tid == 0) {
        valid_counts[b] = (int32_t)(cnt_b * 4U + (uint32_t)tail_cnt);
    }

    if (tail_idx == 3) {
        if (mode == 3 || mode == 5) {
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
                    if (lidx >= 0 && lidx < c_max_logical_blks) {
                        d_page_table[(size_t)q_idx * (size_t)c_max_logical_blks + (size_t)lidx] = (int32_t)s_new_slot;
                    }
                }
            }
        } else {
            LayerDoorbell *db = &d_doorbells[q_idx];
            ((uint4 *)db->flush_data[b])[tid] = ((const uint4 *)s_blk)[tid];
            __syncthreads();
            if (tid == 0) {
                db->flush_req_slots[b] = r_slot;
                db->flush_blk_idx[b] = pos >> 2;
                if (d_flush_pending) d_flush_pending[q_idx] = 1U;
                __threadfence_system();
                *(volatile uint64_t *)&db->slot_flush_seq[b] = *(volatile uint64_t *)&db->slot_flush_seq[b] + 1ULL;
            }
        }
    }
}

// ======================== Multi-Queue io_uring + Zero-Copy Victim + CLOCK Engine ========================

struct IoSpan {
    uint32_t lba0;
    uint32_t staging_off_blks;
    uint32_t n_blks;
};

struct MissReq {
    uint32_t lba;
    uint32_t hbm_slot;
    int32_t logical_idx;
};

struct UringRing {
    int ring_fd = -1;
    uint8_t *sq_ptr = nullptr;
    uint8_t *cq_ptr = nullptr;
    size_t sq_sz = 0, cq_sz = 0, sqes_sz = 0;
    struct io_uring_sqe *sqes = nullptr;
    uint32_t *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_flags = nullptr, *sq_array = nullptr;
    uint32_t *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    struct io_uring_cqe *cqes = nullptr;
    uint32_t sq_entries = 0;
    bool fixed_buf = false;
    bool fixed_file = false;
    bool sqpoll = false;

    int init(unsigned entries, const struct iovec *iovs, unsigned nr_iovs, int ssd_fd, bool try_sqpoll = false, int sq_cpu = -1) {
        struct io_uring_params p{};
        sqpoll = false;
        ring_fd = -1;
        if (try_sqpoll && sq_cpu >= 0) {
            p.flags = IORING_SETUP_SQPOLL | IORING_SETUP_SQ_AFF;
            p.sq_thread_cpu = (uint32_t)sq_cpu;
            p.sq_thread_idle = 2000;
            ring_fd = sys_io_uring_setup(entries, &p);
            if (ring_fd >= 0) {
                sqpoll = true;
            } else {
                memset(&p, 0, sizeof(p));
            }
        }
        if (ring_fd < 0 && try_sqpoll) {
            p.flags = IORING_SETUP_SQPOLL;
            p.sq_thread_idle = 2000;
            ring_fd = sys_io_uring_setup(entries, &p);
            if (ring_fd >= 0) {
                sqpoll = true;
            } else {
                memset(&p, 0, sizeof(p));
            }
        }
        if (ring_fd < 0) {
            ring_fd = sys_io_uring_setup(entries, &p);
        }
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
        sq_flags = (uint32_t *)(sq_ptr + p.sq_off.flags);
        sq_array = (uint32_t *)(sq_ptr + p.sq_off.array);
        cq_head = (uint32_t *)(cq_ptr + p.cq_off.head);
        cq_tail = (uint32_t *)(cq_ptr + p.cq_off.tail);
        cq_mask = (uint32_t *)(cq_ptr + p.cq_off.ring_mask);
        cqes = (struct io_uring_cqe *)(cq_ptr + p.cq_off.cqes);

        if (iovs && nr_iovs > 0) {
            int rc = sys_io_uring_register(ring_fd, IORING_REGISTER_BUFFERS, iovs, nr_iovs);
            fixed_buf = (rc == 0);
        }
        if (ssd_fd >= 0) {
            int fds[1] = {ssd_fd};
            int rc2 = sys_io_uring_register(ring_fd, IORING_REGISTER_FILES, fds, 1);
            fixed_file = (rc2 == 0);
        }
        return 0;
    }

    int submit_and_reap_spans(int ssd_fd, const IoSpan *spans, uint32_t n_spans, uint8_t *buf_base, uint16_t buf_idx, bool use_fixed_buf) {
        if (n_spans == 0) return 0;
        const uint32_t qd = (sq_entries < 256U) ? sq_entries : 256U;
        uint32_t sub = 0;
        uint32_t done = 0;
        uint32_t inflight = 0;
        uint32_t mask = *sq_mask;
        uint32_t c_mask = *cq_mask;

        while (done < n_spans) {
            uint32_t tail = *sq_tail;
            uint32_t added = 0;
            while (inflight < qd && sub < n_spans) {
                const IoSpan &sp = spans[sub++];
                uint32_t idx = tail & mask;
                struct io_uring_sqe *sqe = &sqes[idx];
                memset(sqe, 0, sizeof(*sqe));
                sqe->opcode = (fixed_buf && use_fixed_buf) ? IORING_OP_READ_FIXED : IORING_OP_READ;
                if (fixed_file) {
                    sqe->flags = IOSQE_FIXED_FILE;
                    sqe->fd = 0;
                } else {
                    sqe->fd = ssd_fd;
                }
                sqe->off = (uint64_t)sp.lba0 * (uint64_t)BLOCK_BYTES;
                sqe->addr = (uint64_t)(buf_base + (size_t)sp.staging_off_blks * BLOCK_BYTES);
                sqe->len = sp.n_blks * BLOCK_BYTES;
                sqe->buf_index = buf_idx;
                sqe->user_data = sp.n_blks * BLOCK_BYTES;
                sq_array[idx] = idx;
                ++tail;
                ++inflight;
                ++added;
            }
            if (sqpoll) {
                if (added > 0) {
                    __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
                }
                if (__atomic_load_n(sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP) {
                    sys_io_uring_enter(ring_fd, 0, 0, IORING_ENTER_SQ_WAKEUP);
                }
                uint32_t head = *cq_head;
                uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                while (head == ctail) {
                    if (__atomic_load_n(sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP) {
                        sys_io_uring_enter(ring_fd, 0, 0, IORING_ENTER_SQ_WAKEUP);
                    }
                    CPU_PAUSE();
                    ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                }
                while (head != ctail) {
                    struct io_uring_cqe *cqe = &cqes[head & c_mask];
                    if (cqe->res <= 0 || (uint64_t)cqe->res != cqe->user_data) {
                        fprintf(stderr, "mflash_cg_v7 sqpoll cqe err res=%d expect=%llu\n",
                                cqe->res, (unsigned long long)cqe->user_data);
                        return -EIO;
                    }
                    ++head;
                    --inflight;
                    ++done;
                }
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            } else {
                if (added > 0) {
                    std::atomic_thread_fence(std::memory_order_release);
                    *sq_tail = tail;
                }
                uint32_t min_wait = (sub >= n_spans) ? inflight : std::min(inflight, 32U);
                int ret = sys_io_uring_enter(ring_fd, added, min_wait, IORING_ENTER_GETEVENTS);
                if (ret < 0) return -errno;

                uint32_t head = *cq_head;
                std::atomic_thread_fence(std::memory_order_acquire);
                uint32_t ctail = *cq_tail;
                while (head != ctail) {
                    struct io_uring_cqe *cqe = &cqes[head & c_mask];
                    if (cqe->res <= 0 || (uint64_t)cqe->res != cqe->user_data) {
                        fprintf(stderr, "mflash_cg_v7 cqe err res=%d expect=%llu\n",
                                cqe->res, (unsigned long long)cqe->user_data);
                        return -EIO;
                    }
                    ++head;
                    --inflight;
                    ++done;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = head;
            }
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

struct alignas(8) VictimMeta {
    int32_t logical_idx;
    uint16_t last_disp;
    uint8_t freq;
    uint8_t pad;
};
static_assert(sizeof(VictimMeta) == 8, "VictimMeta must be 8 bytes");

struct FlushJob {
    uint32_t lba;
    uint32_t seq;
    alignas(4096) uint8_t data[BLOCK_BYTES];
};

struct SpinLock {
    std::atomic_flag flag = ATOMIC_FLAG_INIT;
    inline void lock() {
        while (flag.test_and_set(std::memory_order_acquire)) CPU_PAUSE();
    }
    inline void unlock() {
        flag.clear(std::memory_order_release);
    }
};

struct SpecCand {
    uint16_t b;
    int32_t lidx;
    int32_t bid;
};

struct P1AdmitReq {
    int32_t lidx;
    uint32_t spec_idx;
    uint8_t ac;
};

struct MFlashCGEngineV3 {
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

    // Dedicated Phase 1 Speculative HBM Staging (double-buffered by q_idx & 1) + Non-blocking DMA stream
    uint8_t *d_spec_hbm = nullptr;
    cudaStream_t dma_stream = nullptr;
    cudaEvent_t ev_p1_start[NUM_QSA_LAYERS]{};
    cudaEvent_t ev_p1_done[NUM_QSA_LAYERS]{};
    uint32_t *d_cur_spec_mc = nullptr;

    LayerDoorbell *h_doorbells = nullptr;
    LayerDoorbell *d_doorbells = nullptr;
    uint8_t *h_staging = nullptr;
    uint8_t *d_staging = nullptr;
    uint8_t *h_spec_staging = nullptr;
    uint8_t *d_spec_staging = nullptr;

    int32_t *d_mode = nullptr;
    int32_t *d_k_pre = nullptr;
    float *d_bonus_scale = nullptr;
    float *d_spec_bonus_scale = nullptr;
    int32_t current_mode = 0;
    int32_t k_pre = TOPK_BLKS;
    uint32_t max_spec_ssd_blks = 0;
    int32_t max_gap_p1 = -1;
    int32_t max_gap_p2 = -1;
    uint64_t *d_layer_seq = nullptr;
    uint64_t *d_spec_layer_seq = nullptr;
    uint64_t *d_wait_ns = nullptr;
    uint64_t *d_steps = nullptr;
    uint32_t *d_timeout_flag = nullptr;

    uint32_t *d_cur_miss_count = nullptr;
    uint32_t *d_cur_valid_counts = nullptr;
    uint32_t *d_cur_miss_dst = nullptr;
    uint32_t *d_cur_miss_src = nullptr;
    uint32_t *d_cur_resolved_slots = nullptr;

    // Mode 3 / Mode 4 Bypass / Mode 5 GPU-Direct structures
    int32_t *d_layer_blk_ids = nullptr;
    int32_t *d_page_table = nullptr;
    int32_t *d_victim_table = nullptr;
    int32_t *d_spec_slot = nullptr;
    int32_t *d_spec_prev_lidx = nullptr;
    uint32_t *d_spec_src_vslot = nullptr;
    uint64_t *d_m5_stats = nullptr;
    uint32_t *d_layer_bypass = nullptr;
    uint32_t *d_flush_pending = nullptr;
    uint64_t *d_m4_bypass_stats = nullptr;
    int32_t *d_req_base_blk = nullptr;
    uint32_t *d_decode_free_head = nullptr;
    uint32_t *d_decode_free_pool = nullptr;

    // Unified Tagged Page Table Dirty Delta Tracker (poller-thread-only during decode)
    std::vector<int32_t> dirty_lidxs[NUM_QSA_LAYERS];
    std::vector<uint8_t> dirty_mark;
    std::vector<uint32_t> victim_free_list[NUM_QSA_LAYERS];
    std::vector<IoSpan> p1_spans_tmp[NUM_QSA_LAYERS];
    std::vector<uint32_t> miss_offs_tmp;

    // Host Direct Page Table + LBA Table + Reverse LBA Map + 2Q Doorkeeper + Scan-Resistant Frequency-CLOCK
    std::vector<int32_t> h_page_table;
    std::vector<uint32_t> h_lba_table;
    std::vector<int32_t> h_lba_to_lidx;
    std::vector<uint8_t> h_lba_to_qidx;
    std::vector<uint8_t> h_access_cnt;
    std::vector<SlotMeta> slot_meta;
    uint32_t free_cursor[NUM_QSA_LAYERS]{};
    uint32_t clock_hand[NUM_QSA_LAYERS]{};

    // Host Pinned Zero-Copy Victim Cache (--victim-gib V, 0 D2H copies, 0 decode CPU memcpy!)
    uint8_t *victim_pool = nullptr;
    uint8_t *d_victim_pool = nullptr;
    bool victim_pool_registered = false;
    size_t victim_pool_bytes = 0;
    uint32_t victim_slots_total = 0;
    uint32_t victim_slots_per_layer = 0;
    std::vector<int32_t> h_victim_slot;   // [NUM_QSA_LAYERS * max_logical_blks]
    std::vector<VictimMeta> victim_meta;  // [victim_slots_total]
    uint32_t victim_free_cursor[NUM_QSA_LAYERS]{};
    uint32_t victim_clock_hand[NUM_QSA_LAYERS]{};
    SpinLock victim_locks[NUM_QSA_LAYERS];

    // Phase 1 -> Phase 2 O(1) speculative lookup table (poller-only)
    std::vector<int32_t> spec_slot_of_lidx; // [NUM_QSA_LAYERS * max_logical_blks], -1 if not in d_spec_hbm
    std::vector<int32_t> cur_spec_lidxs[NUM_QSA_LAYERS];

    // Request logical address range management
    int32_t req_base_blk[MAX_BS]{};
    int32_t req_prefill_blks[MAX_BS]{};
    uint32_t slot_to_greq[MAX_BS]{};
    int32_t next_logical_cursor = 0;
    uint16_t disp16 = 0;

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
    uint16_t cur_buf_idx = 0;
    bool cur_use_fixed_buf = true;
    std::atomic<uint32_t> io_workers_done{0};
    std::atomic<int> io_worker_err{0};

    // Async Flush Writer Thread
    FlushJob *flush_ring = nullptr;
    std::atomic<uint64_t> flush_prod_idx{0};
    std::atomic<uint64_t> flush_cons_idx{0};
    std::atomic<uint32_t> flush_seq_issued{0};
    std::atomic<uint32_t> flush_seq_done{0};
    std::atomic<uint32_t> flush_target_seq{0};
    std::atomic<bool> flush_force_drain{false};
    std::vector<uint32_t> lba_flush_seq;
    std::vector<uint32_t> h_prefill_hotness;
    pthread_t flush_thread{};
    bool flush_thread_started = false;

    // Background poller thread
    pthread_t poller_thread{};
    bool poller_started = false;
    std::atomic<bool> io_workers_awake{false};
    std::atomic<bool> reset_req{false};
    std::atomic<bool> reset_ack{false};

    uint64_t last_posted_seq[NUM_QSA_LAYERS]{};
    uint64_t last_spec_posted_seq[NUM_QSA_LAYERS]{};
    uint64_t last_flush_seq[NUM_QSA_LAYERS][MAX_BS]{};

    // Per-layer Phase 1 -> Phase 2 handoff state (poller-thread-only)
    bool phase1_done_for_step[NUM_QSA_LAYERS]{};
    uint32_t cur_step_pinned[NUM_QSA_LAYERS]{};
    std::vector<uint32_t> cur_write_alloc_slots[NUM_QSA_LAYERS];
    uint32_t cur_write_alloc_cnt[NUM_QSA_LAYERS]{};
    uint8_t *cur_write_alloc_buf[NUM_QSA_LAYERS]{};

    std::vector<MissReq> miss_reqs_tmp;
    std::vector<P1AdmitReq> p1_admit_tmp;
    std::vector<IoSpan> spans_tmp;
    std::vector<SpecCand> spec_cands_tmp;
    std::vector<SpecCand> spec_chosen_tmp;
    std::vector<uint32_t> spec_by_b_cnt;
    std::vector<uint32_t> spec_by_b_off;

    // Detailed v3/v4 telemetry
    std::atomic<uint64_t> stat_lookups{0};
    std::atomic<uint64_t> stat_phase2_hits{0};
    std::atomic<uint64_t> stat_victim_hits{0};
    std::atomic<uint64_t> stat_ssd_misses{0};
    std::atomic<uint64_t> stat_spec_ssd_misses{0};
    std::atomic<uint64_t> stat_delta_ssd_misses{0};
    std::atomic<uint64_t> stat_spec_victim_hits{0};
    std::atomic<uint64_t> stat_delta_victim_hits{0};
    std::atomic<uint64_t> stat_evictions{0};
    std::atomic<uint64_t> stat_flushes{0};
    std::atomic<uint64_t> stat_spans{0};
    std::atomic<double> stat_bg_lru_us{0.0};
    std::atomic<double> stat_bg_uring_us{0.0};
    std::atomic<double> stat_bg_flush_us{0.0};
};

static inline void first_touch_on_cpu(void *ptr, size_t bytes, int cpu_id, int numa_node) {
#if defined(__linux__)
    if (!ptr || bytes == 0) return;
    cpu_set_t prev_set;
    bool have_prev = (sched_getaffinity(0, sizeof(cpu_set_t), &prev_set) == 0);
    cpu_set_t new_set;
    CPU_ZERO(&new_set);
    CPU_SET(cpu_id, &new_set);
    sched_setaffinity(0, sizeof(cpu_set_t), &new_set);
#ifdef __NR_mbind
    if (numa_node >= 0 && numa_node < 64) {
        unsigned long nodemask = (1UL << (unsigned)numa_node);
        syscall(__NR_mbind, ptr, bytes, 1 /*MPOL_PREFERRED*/, &nodemask, 64UL, 0U);
    }
#endif
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t off = 0; off < bytes; off += 4096ULL) {
        p[off] = 0;
    }
    if (have_prev) {
        sched_setaffinity(0, sizeof(cpu_set_t), &prev_set);
    }
#else
    (void)cpu_id;
    (void)numa_node;
    if (ptr && bytes > 0) memset(ptr, 0, bytes);
#endif
}

static inline void pin_cpu_numa1(int cpu_offset) {
#if defined(__linux__)
    const char *env_w = getenv("MFLASH_WORKER_ID");
    int wslot = (env_w != nullptr) ? atoi(env_w) : 0;
    if (wslot < 0) wslot = 0;
    int target_cpu = (cpu_offset < 8)
        ? (32 + ((wslot * 8 + cpu_offset) % 32))
        : (96 + ((wslot * 8) % 32));
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(target_cpu, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
}

static void *io_worker_loop(void *arg) {
    auto *ctx = (std::pair<MFlashCGEngineV3 *, int> *)arg;
    MFlashCGEngineV3 *e = ctx->first;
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
                        e->ssd_fd, e->cur_spans + start, end - start,
                        e->cur_buf_base, e->cur_buf_idx, e->cur_use_fixed_buf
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

static int parallel_uring_read_spans(
    MFlashCGEngineV3 *e, const IoSpan *spans, uint32_t n_spans,
    uint8_t *buf_base, uint16_t buf_idx = 0, bool use_fixed_buf = true
) {
    if (n_spans == 0) return 0;
    // Tuned for Intel D5-P5530 + 8 SQPOLL NUMA-1 rings: 1 ring <16, 4 rings 16..127, 8 rings >=128
    int n_act = 1;
    if (n_spans >= 16U && n_spans < 128U) {
        n_act = 4;
    } else if (n_spans >= 128U) {
        n_act = NUM_IO_WORKERS;
    }
    if (n_act == 1) {
        return e->rings[0].submit_and_reap_spans(e->ssd_fd, spans, n_spans, buf_base, buf_idx, use_fixed_buf);
    }

    e->cur_spans = spans;
    e->cur_num_spans = n_spans;
    e->cur_active_workers = n_act;
    e->cur_buf_base = buf_base;
    e->cur_buf_idx = buf_idx;
    e->cur_use_fixed_buf = use_fixed_buf;
    bool prev_awake = e->io_workers_awake.exchange(true, std::memory_order_acq_rel);
    e->io_workers_done.store(0U, std::memory_order_release);
    e->io_worker_err.store(0, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    e->io_epoch.fetch_add(1ULL, std::memory_order_acq_rel);

    uint32_t end0 = (uint32_t)((uint64_t)n_spans / (uint64_t)n_act);
    if (end0 > 0) {
        int rc0 = e->rings[0].submit_and_reap_spans(e->ssd_fd, spans, end0, buf_base, buf_idx, use_fixed_buf);
        if (rc0 != 0) e->io_worker_err.store(rc0, std::memory_order_release);
    }

    while (e->io_workers_done.load(std::memory_order_acquire) < (uint32_t)(n_act - 1)) {
        CPU_PAUSE();
    }
    if (!prev_awake && e->current_mode != 1 && e->current_mode != 2 && e->current_mode != 4) {
        e->io_workers_awake.store(false, std::memory_order_release);
    }
    return e->io_worker_err.load(std::memory_order_acquire);
}

static void *flush_writer_loop(void *arg) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)arg;
    pin_cpu_numa1(10);
    void *batch_buf = nullptr;
    if (posix_memalign(&batch_buf, 4096, 128ULL * BLOCK_BYTES) != 0) {
        batch_buf = nullptr;
    }
    while (!e->stop_flag.load(std::memory_order_acquire)) {
        uint64_t c = e->flush_cons_idx.load(std::memory_order_relaxed);
        uint64_t p = e->flush_prod_idx.load(std::memory_order_acquire);
        bool urgent = e->flush_force_drain.load(std::memory_order_acquire) ||
                      (e->flush_seq_done.load(std::memory_order_relaxed) < e->flush_target_seq.load(std::memory_order_acquire));
        if (c < p && ((p - c) >= 24576ULL || urgent)) {
            FlushJob &job0 = e->flush_ring[c & (FLUSH_RING_CAP - 1)];
            uint32_t batch = 1U;
            if (batch_buf != nullptr) {
                while (batch < 128U && (c + (uint64_t)batch) < p) {
                    FlushJob &jk = e->flush_ring[(c + (uint64_t)batch) & (FLUSH_RING_CAP - 1)];
                    if (jk.lba != job0.lba + batch) break;
                    ++batch;
                }
            }
            auto t0 = std::chrono::steady_clock::now();
            uint32_t last_seq = job0.seq;
            if (batch > 1U && batch_buf != nullptr) {
                uint8_t *dst = (uint8_t *)batch_buf;
                for (uint32_t k = 0; k < batch; ++k) {
                    FlushJob &jk = e->flush_ring[(c + (uint64_t)k) & (FLUSH_RING_CAP - 1)];
                    memcpy(dst + (size_t)k * BLOCK_BYTES, jk.data, BLOCK_BYTES);
                    last_seq = jk.seq;
                }
                ssize_t expect_b = (ssize_t)batch * (ssize_t)BLOCK_BYTES;
                ssize_t w = pwrite(e->flush_fd, dst, (size_t)expect_b, (off_t)job0.lba * (off_t)BLOCK_BYTES);
                if (w != expect_b) {
                    fprintf(stderr, "mflash_cg_v7 async coalesced flush err=%ld expect=%ld errno=%d lba=%u\n",
                            w, expect_b, errno, job0.lba);
                }
            } else {
                ssize_t w = pwrite(e->flush_fd, job0.data, BLOCK_BYTES, (off_t)job0.lba * (off_t)BLOCK_BYTES);
                if (w != (ssize_t)BLOCK_BYTES) {
                    fprintf(stderr, "mflash_cg_v7 async flush pwrite err=%ld errno=%d lba=%u\n",
                            w, errno, job0.lba);
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double, std::micro>(t1 - t0).count();
            e->stat_bg_flush_us.store(e->stat_bg_flush_us.load(std::memory_order_relaxed) + dt, std::memory_order_relaxed);
            e->stat_flushes.fetch_add((uint64_t)batch, std::memory_order_relaxed);
            e->flush_seq_done.store(last_seq, std::memory_order_release);
            e->flush_cons_idx.store(c + (uint64_t)batch, std::memory_order_release);
        } else {
            usleep(250);
        }
    }
    if (batch_buf) free(batch_buf);
    return nullptr;
}

static inline void enqueue_async_flush(MFlashCGEngineV3 *e, uint32_t lba, const uint8_t *src_4k) {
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

// ======================== Host Victim Cache Helpers ========================

// Zero-copy lookup: returns global victim slot (>=0) or -1. Never copies 4KB on CPU!
static inline int32_t victim_lookup_slot(MFlashCGEngineV3 *e, int q_idx, int32_t lidx, uint16_t disp16 = 0U) {
    if (e->victim_slots_per_layer == 0 || !e->victim_pool) return -1;
    e->victim_locks[q_idx].lock();
    int32_t vslot = e->h_victim_slot[(size_t)q_idx * (size_t)e->max_logical_blks + (size_t)lidx];
    if (vslot >= 0) {
        VictimMeta &vm = e->victim_meta[(uint32_t)vslot];
        if (vm.logical_idx == lidx) {
            if (disp16 != 0U) vm.last_disp = disp16;
            if (vm.freq < 3U) vm.freq = (uint8_t)(vm.freq + 1U);
        } else {
            vslot = -1;
        }
    }
    e->victim_locks[q_idx].unlock();
    return vslot;
}

static inline bool victim_lookup_copy(MFlashCGEngineV3 *e, int q_idx, int32_t lidx, uint8_t *dst_4k) {
    if (e->victim_slots_per_layer == 0 || !e->victim_pool) return false;
    e->victim_locks[q_idx].lock();
    int32_t vslot = e->h_victim_slot[(size_t)q_idx * (size_t)e->max_logical_blks + (size_t)lidx];
    bool ok = false;
    if (vslot >= 0) {
        VictimMeta &vm = e->victim_meta[(uint32_t)vslot];
        if (vm.logical_idx == lidx) {
            memcpy(dst_4k, e->victim_pool + (size_t)vslot * BLOCK_BYTES, BLOCK_BYTES);
            if (vm.freq < 3U) vm.freq = (uint8_t)(vm.freq + 1U);
            ok = true;
        }
    }
    e->victim_locks[q_idx].unlock();
    return ok;
}

static inline void mark_pt_dirty(MFlashCGEngineV3 *e, int q_idx, int32_t lidx) {
    if (lidx < 0 || lidx >= e->max_logical_blks || e->dirty_mark.empty()) return;
    size_t idx = (size_t)q_idx * (size_t)e->max_logical_blks + (size_t)lidx;
    if (!e->dirty_mark[idx]) {
        e->dirty_mark[idx] = 1;
        e->dirty_lidxs[q_idx].push_back(lidx);
    }
}

static inline void flush_pt_deltas_to_doorbell(MFlashCGEngineV3 *e, int q_idx, LayerDoorbell *db) {
    const int32_t *pt = &e->h_page_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    uint32_t ec = 0, ic = 0;
    for (int32_t lidx : e->dirty_lidxs[q_idx]) {
        e->dirty_mark[(size_t)q_idx * (size_t)e->max_logical_blks + (size_t)lidx] = 0;
        int32_t pte = pt[lidx];
        if (pte < 0) {
            if (ec < (uint32_t)MAX_PT_DELTAS) db->pt_evict_lidx[ec++] = lidx;
        } else {
            if (ic < (uint32_t)MAX_PT_DELTAS) {
                db->pt_insert_lidx[ic] = lidx;
                db->pt_insert_slot[ic] = pte;
                ++ic;
            }
        }
    }
    e->dirty_lidxs[q_idx].clear();
    db->pt_evict_count = ec;
    db->pt_insert_count = ic;
}

static inline void victim_remove(MFlashCGEngineV3 *e, int q_idx, int32_t lidx) {
    if (e->victim_slots_per_layer == 0 || !e->victim_pool) return;
    if (lidx < 0 || lidx >= e->max_logical_blks) return;
    e->victim_locks[q_idx].lock();
    int32_t *vpt = &e->h_victim_slot[(size_t)q_idx * (size_t)e->max_logical_blks];
    int32_t vslot = vpt[lidx];
    if (vslot >= 0) {
        VictimMeta &vm = e->victim_meta[(uint32_t)vslot];
        if (vm.logical_idx == lidx) {
            vm.logical_idx = -1;
            vm.last_disp = 0;
            vm.freq = 0;
            e->victim_free_list[q_idx].push_back((uint32_t)vslot);
        }
        vpt[lidx] = -1;
    }
    e->victim_locks[q_idx].unlock();
}

static inline int32_t victim_insert(
    MFlashCGEngineV3 *e, int q_idx, int32_t lidx, const uint8_t *src_4k, uint8_t init_freq, uint16_t disp16 = 0U, bool sync_unified_pt = false, bool allow_force_evict = true
) {
    if (e->victim_slots_per_layer == 0 || !e->victim_pool) return -1;
    if (lidx < 0 || lidx >= e->max_logical_blks) return -1;
    if (init_freq > 3U) init_freq = 3U;
    e->victim_locks[q_idx].lock();
    uint32_t vspl = e->victim_slots_per_layer;
    uint32_t vbase = (uint32_t)q_idx * vspl;
    int32_t *vpt = &e->h_victim_slot[(size_t)q_idx * (size_t)e->max_logical_blks];
    int32_t *pt = &e->h_page_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    int32_t existing = vpt[lidx];
    if (existing >= 0 && e->victim_meta[(uint32_t)existing].logical_idx == lidx) {
        VictimMeta &evm = e->victim_meta[(uint32_t)existing];
        if (disp16 != 0U) evm.last_disp = disp16;
        evm.freq = std::max(evm.freq, init_freq);
        if (sync_unified_pt && pt[lidx] != (PTE_TIER_DRAM_BIT | existing)) {
            pt[lidx] = PTE_TIER_DRAM_BIT | existing;
            mark_pt_dirty(e, q_idx, lidx);
        }
        e->victim_locks[q_idx].unlock();
        return existing;
    }

    uint32_t gvslot = 0;
    if (!e->victim_free_list[q_idx].empty()) {
        gvslot = e->victim_free_list[q_idx].back();
        e->victim_free_list[q_idx].pop_back();
    } else if (e->victim_free_cursor[q_idx] < vspl) {
        gvslot = vbase + (e->victim_free_cursor[q_idx]++);
    } else {
        uint32_t hand = e->victim_clock_hand[q_idx];
        uint32_t scanned = 0;
        uint32_t max_scan = vspl * 4U;
        bool found = false;
        while (scanned < max_scan) {
            uint32_t gs = vbase + hand;
            VictimMeta &vm = e->victim_meta[gs];
            if (disp16 == 0U || vm.last_disp != disp16) {
                if (vm.logical_idx < 0 || vm.freq == 0) {
                    gvslot = gs;
                    hand = (hand + 1U < vspl) ? (hand + 1U) : 0U;
                    found = true;
                    break;
                }
                --vm.freq;
            }
            hand = (hand + 1U < vspl) ? (hand + 1U) : 0U;
            ++scanned;
        }
        if (!found) {
            for (uint32_t k = 0; k < vspl; ++k) {
                uint32_t gs = vbase + hand;
                if (disp16 == 0U || e->victim_meta[gs].last_disp != disp16) {
                    gvslot = gs;
                    hand = (hand + 1U < vspl) ? (hand + 1U) : 0U;
                    found = true;
                    break;
                }
                hand = (hand + 1U < vspl) ? (hand + 1U) : 0U;
            }
        }
        if (!found) {
            if (!allow_force_evict) {
                e->victim_clock_hand[q_idx] = hand;
                e->victim_locks[q_idx].unlock();
                return -1;
            }
            gvslot = vbase + hand;
            hand = (hand + 1U < vspl) ? (hand + 1U) : 0U;
        }
        e->victim_clock_hand[q_idx] = hand;
        VictimMeta &old_vm = e->victim_meta[gvslot];
        int32_t old_lidx = old_vm.logical_idx;
        if (old_lidx >= 0 && old_lidx < e->max_logical_blks) {
            vpt[old_lidx] = -1;
            if (sync_unified_pt && pt[old_lidx] >= 0 && (pt[old_lidx] & PTE_TIER_DRAM_BIT)) {
                pt[old_lidx] = -1;
                mark_pt_dirty(e, q_idx, old_lidx);
            }
        }
    }
    memcpy(e->victim_pool + (size_t)gvslot * BLOCK_BYTES, src_4k, BLOCK_BYTES);
    e->victim_meta[gvslot].logical_idx = lidx;
    e->victim_meta[gvslot].last_disp = disp16;
    e->victim_meta[gvslot].freq = init_freq;
    vpt[lidx] = (int32_t)gvslot;
    if (sync_unified_pt) {
        pt[lidx] = PTE_TIER_DRAM_BIT | (int32_t)gvslot;
        mark_pt_dirty(e, q_idx, lidx);
    }
    e->victim_locks[q_idx].unlock();
    return (int32_t)gvslot;
}

// ======================== HBM 2-Bit CLOCK Allocator ========================

static uint32_t clock_alloc_slot(
    MFlashCGEngineV3 *e,
    int q_idx,
    int32_t new_logical_idx,
    uint16_t disp16,
    uint8_t init_freq,
    uint8_t init_pin,
    LayerDoorbell *db_delta = nullptr
) {
    uint32_t layer_base = (uint32_t)q_idx * e->slots_per_layer;
    uint32_t spl = e->slots_per_layer;
    int32_t *pt = &e->h_page_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    if (init_freq > 3U) init_freq = 3U;

    // Enforce strict exclusion VRAM intersect DRAM = empty before admitting to Tier-0 VRAM
    victim_remove(e, q_idx, new_logical_idx);

    if (e->free_cursor[q_idx] < spl) {
        uint32_t local = e->free_cursor[q_idx]++;
        uint32_t gslot = layer_base + local;
        SlotMeta &m = e->slot_meta[gslot];
        m.logical_idx = new_logical_idx;
        m.last_disp = disp16;
        m.freq = init_freq;
        m.pinned = init_pin;
        pt[new_logical_idx] = (int32_t)gslot;
        if (db_delta != nullptr) mark_pt_dirty(e, q_idx, new_logical_idx);
        return gslot;
    }

    uint32_t hand = e->clock_hand[q_idx];
    uint32_t scanned = 0;
    uint32_t max_scan = spl * 4U;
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
        if (db_delta != nullptr) mark_pt_dirty(e, q_idx, vs.logical_idx);
        e->stat_evictions.fetch_add(1ULL, std::memory_order_relaxed);
    }
    vs.logical_idx = new_logical_idx;
    vs.last_disp = disp16;
    vs.freq = init_freq;
    vs.pinned = init_pin;
    pt[new_logical_idx] = (int32_t)victim_gslot;
    if (db_delta != nullptr) mark_pt_dirty(e, q_idx, new_logical_idx);
    return victim_gslot;
}

static inline uint32_t alloc_contiguous_lba(MFlashCGEngineV3 *e, int q_idx, int32_t lidx) {
    if ((uint64_t)NUM_QSA_LAYERS * (uint64_t)e->max_logical_blks <= e->num_ssd_blocks &&
        lidx >= 0 && lidx < e->max_logical_blks) {
        return (uint32_t)((uint64_t)q_idx * (uint64_t)e->max_logical_blks + (uint64_t)lidx);
    }
    if (e->ssd_cursor >= e->num_ssd_blocks) e->ssd_cursor = 0;
    return (uint32_t)(e->ssd_cursor++);
}

static void drain_layer_flushes(MFlashCGEngineV3 *e, int q_idx, uint16_t d16, LayerDoorbell *db) {
    uint8_t *ac_layer = &e->h_access_cnt[(size_t)q_idx * (size_t)e->max_logical_blks];
    uint32_t *lba_layer = &e->h_lba_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    uint8_t *wa_buf = e->cur_write_alloc_buf[q_idx];

    for (int b = 0; b < MAX_BS; ++b) {
        uint64_t fseq = *(volatile uint64_t *)&db->slot_flush_seq[b];
        if (fseq > e->last_flush_seq[q_idx][b]) {
            std::atomic_thread_fence(std::memory_order_acquire);
            int32_t r_slot = db->flush_req_slots[b];
            int32_t bid = db->flush_blk_idx[b];
            if (r_slot > 0 && r_slot < MAX_BS && bid >= 0) {
                int32_t lidx = e->req_base_blk[r_slot] + bid;
                if (lidx >= 0 && lidx < e->max_logical_blks) {
                    uint32_t lba = alloc_contiguous_lba(e, q_idx, lidx);
                    lba_layer[lidx] = lba;
                    if (lba < e->num_ssd_blocks) {
                        e->h_lba_to_lidx[lba] = lidx;
                        e->h_lba_to_qidx[lba] = (uint8_t)q_idx;
                    }
                    ac_layer[lidx] = 2;
                    uint32_t slot = clock_alloc_slot(e, q_idx, lidx, d16, 3, (bid < 16) ? 1 : 0, db);
                    uint32_t idx = e->cur_write_alloc_cnt[q_idx]++;
                    memcpy(wa_buf + (size_t)idx * BLOCK_BYTES, db->flush_data[b], BLOCK_BYTES);
                    e->cur_write_alloc_slots[q_idx].push_back(slot);
                    ++e->cur_step_pinned[q_idx];
                    enqueue_async_flush(e, lba, db->flush_data[b]);
                }
            }
            e->last_flush_seq[q_idx][b] = fseq;
        }
    }
}

static inline void clear_spec_map_for_layer(MFlashCGEngineV3 *e, int q_idx) {
    int32_t *smap = &e->spec_slot_of_lidx[(size_t)q_idx * (size_t)e->max_logical_blks];
    for (int32_t lidx : e->cur_spec_lidxs[q_idx]) {
        smap[lidx] = -1;
    }
    e->cur_spec_lidxs[q_idx].clear();
}

// ======================== Phase 1 (L-3 Speculative Prefetch -> d_spec_hbm) ========================

static void process_phase1(MFlashCGEngineV3 *e, int q_idx, uint64_t spseq) {
    std::atomic_thread_fence(std::memory_order_acquire);
    LayerDoorbell *db = &e->h_doorbells[q_idx];
    uint32_t bs = db->spec_batch_size;
    if (bs > (uint32_t)MAX_BS) bs = (uint32_t)MAX_BS;
    uint32_t k_pre = db->spec_k_pre;
    if (k_pre > (uint32_t)TOPK_BLKS) k_pre = (uint32_t)TOPK_BLKS;

    e->disp16 += 1U;
    if (e->disp16 == 0) e->disp16 = 1U;
    uint16_t d16 = e->disp16;

    int bank = q_idx & 1;
    uint8_t *spec_stg_base = e->h_spec_staging + (size_t)bank * (size_t)SPEC_HBM_SLOTS_PER_BANK * BLOCK_BYTES;

    auto t0 = std::chrono::steady_clock::now();

    clear_spec_map_for_layer(e, q_idx);
    e->p1_spans_tmp[q_idx].clear();
    db->pt_evict_count = 0;
    db->pt_insert_count = 0;
    e->cur_write_alloc_slots[q_idx].clear();
    e->cur_write_alloc_cnt[q_idx] = 0;
    e->cur_step_pinned[q_idx] = 0;

    drain_layer_flushes(e, q_idx, d16, db);

    int32_t *pt = &e->h_page_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    int32_t *smap = &e->spec_slot_of_lidx[(size_t)q_idx * (size_t)e->max_logical_blks];
    const uint32_t *lba_layer = &e->h_lba_table[(size_t)q_idx * (size_t)e->max_logical_blks];

    uint32_t spl = e->slots_per_layer;
    uint32_t reserve_for_p2 = bs * (uint32_t)(TOPK_BLKS + 2);
    uint32_t max_pin_budget = (spl > reserve_for_p2) ? (spl - reserve_for_p2) : 0U;

    uint32_t spec_cnt = 0;
    uint32_t spec_vhits = 0;
    e->spec_cands_tmp.clear();
    e->spec_by_b_cnt.assign(bs, 0U);

    for (uint32_t b = 0; b < bs; ++b) {
        int32_t r_slot = db->spec_req_slots[b];
        int32_t slen = db->spec_seq_lens[b];
        if (r_slot <= 0 || r_slot >= MAX_BS || slen <= 4) continue;
        int32_t base = e->req_base_blk[r_slot];
        int32_t max_hist_blk = (slen - 1) >> 2;
        const int32_t *b_in = &db->spec_blk_ids[b * TOPK_BLKS];

        for (uint32_t j = 0; j < k_pre; ++j) {
            int32_t raw_bid = b_in[j];
            if (raw_bid < 0) continue;
            bool ssd_ok = (raw_bid & SPEC_BID_SSD_OK_BIT) != 0;
            int32_t bid = raw_bid & SPEC_BID_MASK;
            if (bid < 0 || bid >= max_hist_blk) continue;
            int32_t lidx = base + bid;
            if (lidx < 0 || lidx >= e->max_logical_blks) continue;

            int32_t pte = pt[lidx];
            if (pte >= 0) {
                if (!(pte & PTE_TIER_DRAM_BIT)) {
                    SlotMeta &sm = e->slot_meta[(uint32_t)pte];
                    if (sm.last_disp != d16 && e->cur_step_pinned[q_idx] < max_pin_budget) {
                        sm.last_disp = d16;
                        ++e->cur_step_pinned[q_idx];
                    }
                }
            } else if (smap[lidx] < 0 && ssd_ok) {
                if (spec_cnt < (uint32_t)SPEC_HBM_SLOTS_PER_BANK) {
                    e->spec_cands_tmp.push_back({(uint16_t)b, lidx, bid});
                    ++e->spec_by_b_cnt[b];
                }
            }
        }
    }

    uint32_t avail_spec = ((uint32_t)SPEC_HBM_SLOTS_PER_BANK > spec_cnt)
                              ? ((uint32_t)SPEC_HBM_SLOTS_PER_BANK - spec_cnt)
                              : 0U;
    uint32_t ssd_cap = avail_spec;
    if (e->max_spec_ssd_blks > 0 && e->max_spec_ssd_blks < ssd_cap) {
        ssd_cap = e->max_spec_ssd_blks;
    }

    uint32_t n_cands = (uint32_t)e->spec_cands_tmp.size();
    e->miss_reqs_tmp.clear();
    uint32_t max_flush_ticket_needed = 0;

    if (n_cands > 0 && ssd_cap > 0) {
        if (n_cands <= ssd_cap) {
            for (const auto &c : e->spec_cands_tmp) {
                if (pt[c.lidx] >= 0 || smap[c.lidx] >= 0) continue;
                uint32_t lba = lba_layer[c.lidx];
                uint32_t ft = e->lba_flush_seq[lba];
                if (ft > max_flush_ticket_needed) max_flush_ticket_needed = ft;
                uint32_t cur_sidx = spec_cnt + (uint32_t)e->miss_reqs_tmp.size();
                smap[c.lidx] = (int32_t)cur_sidx;
                e->cur_spec_lidxs[q_idx].push_back(c.lidx);
                e->miss_reqs_tmp.push_back({lba, cur_sidx, c.lidx});
            }
        } else {
            e->spec_by_b_off.assign(bs + 1, 0U);
            for (uint32_t b = 0; b < bs; ++b) {
                e->spec_by_b_off[b + 1] = e->spec_by_b_off[b] + e->spec_by_b_cnt[b];
            }
            e->spec_chosen_tmp.resize(n_cands);
            std::vector<uint32_t> curs = e->spec_by_b_off;
            for (const auto &c : e->spec_cands_tmp) {
                e->spec_chosen_tmp[curs[c.b]++] = c;
            }
            std::vector<uint32_t> pos_in_b = e->spec_by_b_off;
            uint32_t picked = 0;
            bool any_left = true;
            while (picked < ssd_cap && any_left) {
                any_left = false;
                for (uint32_t b = 0; b < bs && picked < ssd_cap; ++b) {
                    if (pos_in_b[b] < e->spec_by_b_off[b + 1]) {
                        const auto &c = e->spec_chosen_tmp[pos_in_b[b]++];
                        any_left = true;
                        if (pt[c.lidx] >= 0 || smap[c.lidx] >= 0) continue;
                        uint32_t lba = lba_layer[c.lidx];
                        uint32_t ft = e->lba_flush_seq[lba];
                        if (ft > max_flush_ticket_needed) max_flush_ticket_needed = ft;
                        uint32_t cur_sidx = spec_cnt + (uint32_t)e->miss_reqs_tmp.size();
                        smap[c.lidx] = (int32_t)cur_sidx;
                        e->cur_spec_lidxs[q_idx].push_back(c.lidx);
                        e->miss_reqs_tmp.push_back({lba, cur_sidx, c.lidx});
                        ++picked;
                    }
                }
            }
        }
    }

    auto t_lru1 = std::chrono::steady_clock::now();

    if (max_flush_ticket_needed > 0) {
        if (max_flush_ticket_needed > e->flush_seq_done.load(std::memory_order_acquire)) {
            uint32_t cur_t = e->flush_target_seq.load(std::memory_order_relaxed);
            while (cur_t < max_flush_ticket_needed &&
                   !e->flush_target_seq.compare_exchange_weak(cur_t, max_flush_ticket_needed, std::memory_order_release)) {}
        }
        while (e->flush_seq_done.load(std::memory_order_acquire) < max_flush_ticket_needed) {
            CPU_PAUSE();
        }
    }

    uint32_t n_ssd = (uint32_t)e->miss_reqs_tmp.size();
    if (n_ssd > 0) {
        std::sort(e->miss_reqs_tmp.begin(), e->miss_reqs_tmp.end(),
                  [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });
        uint32_t stg_cap = ((uint32_t)SPEC_HBM_SLOTS_PER_BANK > spec_cnt)
                               ? ((uint32_t)SPEC_HBM_SLOTS_PER_BANK - spec_cnt)
                               : 0U;
        uint32_t stg_cur = 0;
        uint32_t max_gap = (e->max_gap_p1 >= 0)
                               ? (uint32_t)e->max_gap_p1
                               : ((e->victim_slots_per_layer > 0) ? 6U : 0U);
        e->spans_tmp.clear();
        uint32_t i = 0;
        while (i < n_ssd) {
            uint32_t lba0 = e->miss_reqs_tmp[i].lba;
            uint32_t j = i;
            while (j + 1U < n_ssd) {
                uint32_t nlba = e->miss_reqs_tmp[j + 1U].lba;
                uint32_t plba = e->miss_reqs_tmp[j].lba;
                if (nlba < plba) break;
                uint32_t gap = (nlba > plba) ? (nlba - plba - 1U) : 0U;
                uint32_t new_span = (nlba - lba0) + 1U;
                uint32_t rem = n_ssd - (j + 2U);
                if (gap > max_gap || new_span > 32U || (stg_cur + new_span + rem) > stg_cap) break;
                ++j;
            }
            uint32_t span_blks = (e->miss_reqs_tmp[j].lba - lba0) + 1U;
            for (uint32_t t = i; t <= j; ++t) {
                uint32_t off = stg_cur + (e->miss_reqs_tmp[t].lba - lba0);
                uint32_t sidx = spec_cnt + t;
                smap[e->miss_reqs_tmp[t].logical_idx] = (int32_t)sidx;
                db->spec_miss_src[sidx] = off; // offset within d_spec_staging_bank
            }
            e->spans_tmp.push_back({lba0, stg_cur, span_blks});
            stg_cur += span_blks;
            i = j + 1U;
        }
        e->stat_spans.fetch_add(e->spans_tmp.size(), std::memory_order_relaxed);
        int rc = parallel_uring_read_spans(
            e, e->spans_tmp.data(), (uint32_t)e->spans_tmp.size(), spec_stg_base, 1, true
        );
        if (rc != 0) {
            fprintf(stderr, "mflash_cg_v5 phase1 io_uring read err=%d q_idx=%d n_ssd=%u\n", rc, q_idx, n_ssd);
        }
        spec_cnt += n_ssd;
    }

    auto t_io1 = std::chrono::steady_clock::now();

    // Release Phase 1 DMA doorbell; defer Tier-1 DRAM admission to Phase 2 so bypass stays 100% coherent
    db->spec_miss_count = spec_cnt;
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile uint64_t *)&db->spec_ready_seq = spseq;

    if (n_ssd > 0 && e->victim_slots_per_layer > 0) {
        e->p1_spans_tmp[q_idx] = e->spans_tmp;
    }

    e->phase1_done_for_step[q_idx] = true;
    e->last_spec_posted_seq[q_idx] = spseq;

    e->stat_victim_hits.fetch_add(spec_vhits, std::memory_order_relaxed);
    e->stat_spec_victim_hits.fetch_add(spec_vhits, std::memory_order_relaxed);
    e->stat_ssd_misses.fetch_add(n_ssd, std::memory_order_relaxed);
    e->stat_spec_ssd_misses.fetch_add(n_ssd, std::memory_order_relaxed);

    double lru_us = std::chrono::duration<double, std::micro>(t_lru1 - t0).count();
    double io_us = std::chrono::duration<double, std::micro>(t_io1 - t_lru1).count();
    e->stat_bg_lru_us.store(e->stat_bg_lru_us.load(std::memory_order_relaxed) + lru_us, std::memory_order_relaxed);
    e->stat_bg_uring_us.store(e->stat_bg_uring_us.load(std::memory_order_relaxed) + io_us, std::memory_order_relaxed);
}

// ======================== Phase 2 (Layer L Exact Delta Repair / Sync m=0) ========================

static void process_phase2(MFlashCGEngineV3 *e, int q_idx, uint64_t pseq) {
    std::atomic_thread_fence(std::memory_order_acquire);
    LayerDoorbell *db = &e->h_doorbells[q_idx];
    uint32_t bs = db->batch_size;
    if (bs > (uint32_t)MAX_BS) bs = (uint32_t)MAX_BS;

    int bank = q_idx & 1;
    uint8_t *buf_base = e->h_staging + (size_t)bank * (size_t)MAX_MISS_PER_LAYER * BLOCK_BYTES;

    auto t_lru0 = std::chrono::steady_clock::now();

    uint16_t d16;
    if (!e->phase1_done_for_step[q_idx]) {
        e->disp16 += 1U;
        if (e->disp16 == 0) e->disp16 = 1U;
        d16 = e->disp16;
        db->pt_evict_count = 0;
        db->pt_insert_count = 0;
        e->cur_write_alloc_slots[q_idx].clear();
        e->cur_write_alloc_cnt[q_idx] = 0;
        e->cur_step_pinned[q_idx] = 0;
    } else {
        d16 = e->disp16;
    }
    drain_layer_flushes(e, q_idx, d16, db);

    uint8_t *ac_layer = &e->h_access_cnt[(size_t)q_idx * (size_t)e->max_logical_blks];
    const uint32_t *lba_layer = &e->h_lba_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    int32_t *pt = &e->h_page_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    int32_t *smap = &e->spec_slot_of_lidx[(size_t)q_idx * (size_t)e->max_logical_blks];

    uint32_t mc = 0;
    uint32_t stg_cnt = 0;
    uint32_t delta_vhits = 0;
    uint32_t delta_ssd = 0;
    uint32_t p2_hits = 0;
    uint32_t lookups = 0;
    bool has_victim = (e->victim_slots_per_layer > 0 && e->victim_pool != nullptr);
    e->miss_reqs_tmp.clear();
    e->p1_admit_tmp.clear();
    uint32_t max_flush_ticket_needed = 0;

    for (uint32_t b = 0; b < bs; ++b) {
        int32_t r_slot = db->req_slots[b];
        int32_t slen = db->seq_lens[b];
        if (r_slot <= 0 || r_slot >= MAX_BS || slen < 4) {
            db->valid_blk_counts[b] = 0;
            continue;
        }
        int32_t base = e->req_base_blk[r_slot];
        int32_t max_hist_blk = (slen - 1) >> 2;
        int32_t completed_tail_blk = ((slen & 3) == 0) ? max_hist_blk : -1;
        uint32_t cnt_b = 0;
        const int32_t *b_in = &db->blk_ids[b * TOPK_BLKS];
        uint32_t *s_out = &db->resolved_slots[b * TOPK_BLKS];

        for (int j = 0; j < TOPK_BLKS; ++j) {
            int32_t bid = b_in[j];
            if (bid < 0) continue;
            if (bid == completed_tail_blk) {
                ++lookups;
                ++p2_hits;
                s_out[cnt_b++] = TAIL_COMPLETED_SLOT;
                continue;
            }
            if (bid >= max_hist_blk) continue;
            int32_t lidx = base + bid;
            if (lidx < 0 || lidx >= e->max_logical_blks) continue;
            ++lookups;
            uint8_t &ac = ac_layer[lidx];
            if (ac < 255) ++ac;
            int32_t pte = pt[lidx];
            if (pte >= 0) {
                if (!(pte & PTE_TIER_DRAM_BIT)) {
                    ++p2_hits;
                    SlotMeta &sm = e->slot_meta[(uint32_t)pte];
                    sm.last_disp = d16;
                    if (sm.freq < 3U) sm.freq = (uint8_t)(sm.freq + 1U);
                    s_out[cnt_b++] = (uint32_t)pte;
                } else {
                    uint32_t vslot = (uint32_t)(pte & PTE_SLOT_MASK);
                    if (vslot < e->victim_slots_total) {
                        VictimMeta &vm = e->victim_meta[vslot];
                        if (vm.logical_idx == lidx) {
                            vm.last_disp = d16;
                            if (vm.freq < 3U) vm.freq = (uint8_t)(vm.freq + 1U);
                        }
                    }
                    ++delta_vhits;
                    s_out[cnt_b++] = SRC_TAG_VICTIM_BIT | vslot;
                }
            } else {
                // First check O(1) speculative HBM buffer (already transferred during L-3..L!)
                int32_t spec_idx = smap[lidx];
                if (spec_idx >= 0) {
                    ++p2_hits;
                    if (has_victim) {
                        // Zero-drop Tri-Tier: serve directly from spec HBM & defer DRAM admission post-doorbell
                        s_out[cnt_b++] = SRC_TAG_SPEC_HBM_BIT | (uint32_t)spec_idx;
                        e->p1_admit_tmp.push_back({lidx, (uint32_t)spec_idx, ac});
                    } else if (ac >= 2) {
                        uint8_t init_freq = (ac >= 3) ? 2 : 1;
                        uint32_t new_slot = clock_alloc_slot(e, q_idx, lidx, d16, init_freq, (bid < 16) ? 1 : 0, db);
                        if (mc < (uint32_t)MAX_MISS_PER_LAYER) {
                            db->miss_dst_slots[mc] = new_slot;
                            db->miss_src_tags[mc] = SRC_TAG_SPEC_HBM_BIT | (uint32_t)spec_idx;
                            ++mc;
                        }
                        s_out[cnt_b++] = new_slot;
                    } else {
                        // 2Q scan-resistant Pure-NVMe (ac == 1): zero VRAM eviction, consume L-3 HBM directly
                        s_out[cnt_b++] = SRC_TAG_SPEC_HBM_BIT | (uint32_t)spec_idx;
                    }
                } else {
                    uint32_t lba = lba_layer[lidx];
                    uint32_t ft = e->lba_flush_seq[lba];
                    if (ft > max_flush_ticket_needed) max_flush_ticket_needed = ft;
                    if (!has_victim && ac >= 2) {
                        uint8_t init_freq = (ac >= 3) ? 2 : 1;
                        uint32_t new_slot = clock_alloc_slot(e, q_idx, lidx, d16, init_freq, (bid < 16) ? 1 : 0, db);
                        e->miss_reqs_tmp.push_back({lba, new_slot, lidx});
                        s_out[cnt_b++] = new_slot;
                    } else {
                        // Direct-staging UVA read (Zero-drop Tri-Tier OR Pure-NVMe 2Q ac == 1): zero VRAM eviction & zero scatter
                        uint32_t out_idx = (uint32_t)b * (uint32_t)TOPK_BLKS + cnt_b;
                        s_out[cnt_b++] = 0U;
                        e->miss_reqs_tmp.push_back({lba, 0x80000000U | out_idx, lidx});
                    }
                    ++delta_ssd;
                }
            }
        }
        db->valid_blk_counts[b] = cnt_b;
    }

    auto t_lru1 = std::chrono::steady_clock::now();

    if (max_flush_ticket_needed > 0) {
        if (max_flush_ticket_needed > e->flush_seq_done.load(std::memory_order_acquire)) {
            uint32_t cur_t = e->flush_target_seq.load(std::memory_order_relaxed);
            while (cur_t < max_flush_ticket_needed &&
                   !e->flush_target_seq.compare_exchange_weak(cur_t, max_flush_ticket_needed, std::memory_order_release)) {}
        }
        while (e->flush_seq_done.load(std::memory_order_acquire) < max_flush_ticket_needed) {
            CPU_PAUSE();
        }
    }

    uint32_t wa_cnt = e->cur_write_alloc_cnt[q_idx];
    if (delta_ssd > 0) {
        std::sort(e->miss_reqs_tmp.begin(), e->miss_reqs_tmp.end(),
                  [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });

        uint32_t stg_cap = ((uint32_t)MAX_MISS_PER_LAYER > stg_cnt + wa_cnt)
                               ? ((uint32_t)MAX_MISS_PER_LAYER - stg_cnt - wa_cnt)
                               : 0U;
        uint32_t stg_cur = 0;
        uint32_t max_gap = (e->max_gap_p2 >= 0) ? (uint32_t)e->max_gap_p2 : 0U;
        e->spans_tmp.clear();
        e->miss_offs_tmp.resize(delta_ssd);
        uint32_t i = 0;
        while (i < delta_ssd) {
            uint32_t lba0 = e->miss_reqs_tmp[i].lba;
            uint32_t j = i;
            while (j + 1U < delta_ssd) {
                uint32_t nlba = e->miss_reqs_tmp[j + 1U].lba;
                uint32_t plba = e->miss_reqs_tmp[j].lba;
                if (nlba < plba) break;
                uint32_t gap = (nlba > plba) ? (nlba - plba - 1U) : 0U;
                uint32_t new_span = (nlba - lba0) + 1U;
                uint32_t rem = delta_ssd - (j + 2U);
                if (gap > max_gap || new_span > 32U || (stg_cur + new_span + rem) > stg_cap) break;
                ++j;
            }
            uint32_t span_blks = (e->miss_reqs_tmp[j].lba - lba0) + 1U;
            for (uint32_t t = i; t <= j; ++t) {
                uint32_t off = stg_cnt + stg_cur + (e->miss_reqs_tmp[t].lba - lba0);
                e->miss_offs_tmp[t] = off;
                uint32_t hs = e->miss_reqs_tmp[t].hbm_slot;
                if (hs & 0x80000000U) {
                    db->resolved_slots[hs & 0x7FFFFFFFU] = SRC_TAG_STAGING_BIT | off;
                } else if (mc < (uint32_t)MAX_MISS_PER_LAYER) {
                    db->miss_dst_slots[mc] = hs;
                    db->miss_src_tags[mc] = off;
                    ++mc;
                }
            }
            e->spans_tmp.push_back({lba0, stg_cnt + stg_cur, span_blks});
            stg_cur += span_blks;
            i = j + 1U;
        }
        e->stat_spans.fetch_add(e->spans_tmp.size(), std::memory_order_relaxed);
        int rc = parallel_uring_read_spans(
            e, e->spans_tmp.data(), (uint32_t)e->spans_tmp.size(), buf_base, 0, true
        );
        if (rc != 0) {
            fprintf(stderr, "mflash_cg_v8 phase2 io_uring read err=%d q_idx=%d delta_ssd=%u\n", rc, q_idx, delta_ssd);
        }
        stg_cnt += stg_cur;
    }

    uint8_t *wa_buf = e->cur_write_alloc_buf[q_idx];
    for (uint32_t k = 0; k < wa_cnt; ++k) {
        if (mc >= (uint32_t)MAX_MISS_PER_LAYER || stg_cnt >= (uint32_t)MAX_MISS_PER_LAYER) break;
        db->miss_dst_slots[mc] = e->cur_write_alloc_slots[q_idx][k];
        db->miss_src_tags[mc] = stg_cnt;
        memcpy(buf_base + (size_t)stg_cnt * BLOCK_BYTES, wa_buf + (size_t)k * BLOCK_BYTES, BLOCK_BYTES);
        ++mc;
        ++stg_cnt;
    }

    flush_pt_deltas_to_doorbell(e, q_idx, db);
    bool do_post_admit = has_victim && (delta_ssd > 0 || !e->p1_admit_tmp.empty() || !e->p1_spans_tmp[q_idx].empty());
    db->host_pt_dirty = do_post_admit ? 1U : 0U;

    auto t_io1 = std::chrono::steady_clock::now();

    db->miss_count = mc;
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile uint64_t *)&db->ready_seq = pseq;

    // Off-critical-path Tier-1 DRAM admission AFTER waking GPU (zero critical-path memcpy!)
    if (has_victim) {
        auto has_free_vslot = [&]() -> bool {
            return (!e->victim_free_list[q_idx].empty()) || (e->victim_free_cursor[q_idx] < e->victim_slots_per_layer);
        };
        for (uint32_t t = 0; t < delta_ssd; ++t) {
            int32_t lidx = e->miss_reqs_tmp[t].logical_idx;
            uint8_t ac_v = ac_layer[lidx];
            if (pt[lidx] < 0 && (ac_v >= 2U || has_free_vslot())) {
                uint32_t off = e->miss_offs_tmp[t];
                uint8_t freq_v = (ac_v >= 3U) ? 3U : (uint8_t)std::max<uint8_t>(1U, ac_v);
                victim_insert(e, q_idx, lidx, buf_base + (size_t)off * BLOCK_BYTES, freq_v, d16, true, false);
            }
        }
        if (!e->p1_admit_tmp.empty() && e->h_spec_staging != nullptr) {
            const uint8_t *spec_stg_base = e->h_spec_staging + (size_t)bank * (size_t)SPEC_HBM_SLOTS_PER_BANK * BLOCK_BYTES;
            for (const auto &pa : e->p1_admit_tmp) {
                if (pa.spec_idx < (uint32_t)SPEC_HBM_SLOTS_PER_BANK &&
                    pt[pa.lidx] < 0 && (pa.ac >= 2U || has_free_vslot())) {
                    uint32_t stg_off = db->spec_miss_src[pa.spec_idx];
                    if (stg_off < (uint32_t)SPEC_HBM_SLOTS_PER_BANK) {
                        uint8_t freq_v = (pa.ac >= 3U) ? 3U : (uint8_t)std::max<uint8_t>(1U, pa.ac);
                        victim_insert(e, q_idx, pa.lidx, spec_stg_base + (size_t)stg_off * BLOCK_BYTES, freq_v, d16, true, false);
                    }
                }
            }
        }
        if (has_free_vslot() && !e->p1_spans_tmp[q_idx].empty() && e->h_spec_staging != nullptr) {
            const uint8_t *spec_stg_base = e->h_spec_staging + (size_t)bank * (size_t)SPEC_HBM_SLOTS_PER_BANK * BLOCK_BYTES;
            for (const auto &sp : e->p1_spans_tmp[q_idx]) {
                if (!has_free_vslot()) break;
                for (uint32_t k = 0; k < sp.n_blks && has_free_vslot(); ++k) {
                    uint32_t lba = sp.lba0 + k;
                    if (lba < e->num_ssd_blocks && e->h_lba_to_qidx[lba] == (uint8_t)q_idx) {
                        int32_t lidx = e->h_lba_to_lidx[lba];
                        if (lidx >= 0 && lidx < e->max_logical_blks && pt[lidx] < 0) {
                            victim_insert(e, q_idx, lidx, spec_stg_base + (size_t)(sp.staging_off_blks + k) * BLOCK_BYTES, 1, d16, true, false);
                        }
                    }
                }
            }
        }
        if (has_free_vslot() && delta_ssd > 0) {
            for (const auto &sp : e->spans_tmp) {
                if (!has_free_vslot()) break;
                for (uint32_t k = 0; k < sp.n_blks && has_free_vslot(); ++k) {
                    uint32_t lba = sp.lba0 + k;
                    if (lba < e->num_ssd_blocks && e->h_lba_to_qidx[lba] == (uint8_t)q_idx) {
                        int32_t lidx = e->h_lba_to_lidx[lba];
                        if (lidx >= 0 && lidx < e->max_logical_blks && pt[lidx] < 0) {
                            victim_insert(e, q_idx, lidx, buf_base + (size_t)(sp.staging_off_blks + k) * BLOCK_BYTES, 1, d16, true, false);
                        }
                    }
                }
            }
        }
    }
    e->p1_spans_tmp[q_idx].clear();
    e->p1_admit_tmp.clear();

    clear_spec_map_for_layer(e, q_idx);

    e->phase1_done_for_step[q_idx] = false;
    e->last_posted_seq[q_idx] = pseq;

    e->stat_lookups.fetch_add(lookups, std::memory_order_relaxed);
    e->stat_phase2_hits.fetch_add(p2_hits, std::memory_order_relaxed);
    e->stat_victim_hits.fetch_add(delta_vhits, std::memory_order_relaxed);
    e->stat_delta_victim_hits.fetch_add(delta_vhits, std::memory_order_relaxed);
    e->stat_ssd_misses.fetch_add(delta_ssd, std::memory_order_relaxed);
    e->stat_delta_ssd_misses.fetch_add(delta_ssd, std::memory_order_relaxed);

    double lru_us = std::chrono::duration<double, std::micro>(t_lru1 - t_lru0).count();
    double io_us = std::chrono::duration<double, std::micro>(t_io1 - t_lru1).count();
    e->stat_bg_lru_us.store(e->stat_bg_lru_us.load(std::memory_order_relaxed) + lru_us, std::memory_order_relaxed);
    e->stat_bg_uring_us.store(e->stat_bg_uring_us.load(std::memory_order_relaxed) + io_us, std::memory_order_relaxed);
}

static void *poller_loop(void *arg) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)arg;
    pin_cpu_numa1(0);
    while (!e->stop_flag.load(std::memory_order_acquire)) {
        if (e->reset_req.load(std::memory_order_acquire)) {
            std::fill(e->h_page_table.begin(), e->h_page_table.end(), -1);
            std::fill(e->h_lba_table.begin(), e->h_lba_table.end(), 0U);
            std::fill(e->h_lba_to_lidx.begin(), e->h_lba_to_lidx.end(), -1);
            std::fill(e->h_lba_to_qidx.begin(), e->h_lba_to_qidx.end(), (uint8_t)0xFF);
            std::fill(e->h_access_cnt.begin(), e->h_access_cnt.end(), 0);
            std::fill(e->h_prefill_hotness.begin(), e->h_prefill_hotness.end(), 0U);
            std::fill(e->spec_slot_of_lidx.begin(), e->spec_slot_of_lidx.end(), -1);
            std::fill(e->dirty_mark.begin(), e->dirty_mark.end(), 0);
            e->flush_target_seq.store(0U, std::memory_order_relaxed);
            e->flush_force_drain.store(false, std::memory_order_relaxed);
            for (auto &m : e->slot_meta) { m.logical_idx = -1; m.last_disp = 0; m.freq = 0; m.pinned = 0; }
            if (e->victim_slots_per_layer > 0) {
                std::fill(e->h_victim_slot.begin(), e->h_victim_slot.end(), -1);
                for (auto &vm : e->victim_meta) { vm.logical_idx = -1; vm.last_disp = 0; vm.freq = 0; vm.pad = 0; }
            }
            for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
                e->cur_spec_lidxs[q].clear();
                e->dirty_lidxs[q].clear();
                e->victim_free_list[q].clear();
                e->p1_spans_tmp[q].clear();
                e->free_cursor[q] = 0;
                e->clock_hand[q] = 0;
                e->victim_free_cursor[q] = 0;
                e->victim_clock_hand[q] = 0;
                e->last_posted_seq[q] = 0;
                e->last_spec_posted_seq[q] = 0;
                e->phase1_done_for_step[q] = false;
                e->cur_write_alloc_cnt[q] = 0;
                e->cur_write_alloc_slots[q].clear();
                e->h_doorbells[q].posted_seq = 0;
                e->h_doorbells[q].ready_seq = 0;
                e->h_doorbells[q].host_pt_dirty = 0;
                e->h_doorbells[q].spec_posted_seq = 0;
                e->h_doorbells[q].spec_ready_seq = 0;
                for (int b = 0; b < MAX_BS; ++b) {
                    e->last_flush_seq[q][b] = 0;
                    e->h_doorbells[q].slot_flush_seq[b] = 0;
                }
            }
            e->ssd_cursor = 0;
            e->next_logical_cursor = 0;
            e->disp16 = 0;
            memset(e->req_base_blk, 0, sizeof(e->req_base_blk));
            memset(e->req_prefill_blks, 0, sizeof(e->req_prefill_blks));
            memset(e->slot_to_greq, 0, sizeof(e->slot_to_greq));
            std::atomic_thread_fence(std::memory_order_release);
            e->reset_req.store(false, std::memory_order_release);
            e->reset_ack.store(true, std::memory_order_release);
            continue;
        }
        bool did_work = false;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            uint64_t spseq = *(volatile uint64_t *)&e->h_doorbells[q].spec_posted_seq;
            if (spseq > e->last_spec_posted_seq[q]) {
                process_phase1(e, q, spseq);
                did_work = true;
            }
            uint64_t pseq = *(volatile uint64_t *)&e->h_doorbells[q].posted_seq;
            if (pseq > e->last_posted_seq[q]) {
                process_phase2(e, q, pseq);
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

void *mflash_cg_create_v3(
    const char *ssd_path,
    uint64_t num_ssd_blocks,
    uint64_t d_hbm_pool_ptr,
    uint32_t num_hbm_slots,
    uint64_t d_tail_kv_ptr,
    int use_la_flag,
    uint32_t max_logical_blks,
    uint64_t victim_bytes
) {
    MFlashCGEngineV3 *e = new MFlashCGEngineV3();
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
        fprintf(stderr, "mflash_cg_v4_exact CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_ce)); \
        mflash_cg_destroy(e); \
        return nullptr; \
    } \
} while (0)

    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_mode, sizeof(int32_t)));
    cudaMemset(e->d_mode, 0, sizeof(int32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_k_pre, sizeof(int32_t)));
    cudaMemcpy(e->d_k_pre, &e->k_pre, sizeof(int32_t), cudaMemcpyHostToDevice);
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_bonus_scale, sizeof(float)));
    cudaMemset(e->d_bonus_scale, 0, sizeof(float));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_spec_bonus_scale, sizeof(float)));
    cudaMemset(e->d_spec_bonus_scale, 0, sizeof(float));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_layer_seq, NUM_QSA_LAYERS * sizeof(uint64_t)));
    cudaMemset(e->d_layer_seq, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_spec_layer_seq, NUM_QSA_LAYERS * sizeof(uint64_t)));
    cudaMemset(e->d_spec_layer_seq, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_wait_ns, NUM_QSA_LAYERS * sizeof(uint64_t)));
    cudaMemset(e->d_wait_ns, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_steps, NUM_QSA_LAYERS * sizeof(uint64_t)));
    cudaMemset(e->d_steps, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_timeout_flag, sizeof(uint32_t)));
    cudaMemset(e->d_timeout_flag, 0, sizeof(uint32_t));

    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_cur_miss_count, sizeof(uint32_t)));
    cudaMemset(e->d_cur_miss_count, 0, sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_cur_spec_mc, NUM_QSA_LAYERS * sizeof(uint32_t)));
    cudaMemset(e->d_cur_spec_mc, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_cur_valid_counts, MAX_BS * sizeof(uint32_t)));
    cudaMemset(e->d_cur_valid_counts, 0, MAX_BS * sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_cur_miss_dst, MAX_MISS_PER_LAYER * sizeof(uint32_t)));
    cudaMemset(e->d_cur_miss_dst, 0, MAX_MISS_PER_LAYER * sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_cur_miss_src, MAX_MISS_PER_LAYER * sizeof(uint32_t)));
    cudaMemset(e->d_cur_miss_src, 0, MAX_MISS_PER_LAYER * sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_cur_resolved_slots, MAX_BS * TOPK_BLKS * sizeof(uint32_t)));
    cudaMemset(e->d_cur_resolved_slots, 0, MAX_BS * TOPK_BLKS * sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_m5_stats, 4 * sizeof(uint64_t)));
    cudaMemset(e->d_m5_stats, 0, 4 * sizeof(uint64_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_layer_bypass, NUM_QSA_LAYERS * sizeof(uint32_t)));
    cudaMemset(e->d_layer_bypass, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_flush_pending, NUM_QSA_LAYERS * sizeof(uint32_t)));
    cudaMemset(e->d_flush_pending, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
    CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_m4_bypass_stats, 4 * sizeof(uint64_t)));
    cudaMemset(e->d_m4_bypass_stats, 0, 4 * sizeof(uint64_t));

    // Double-buffered L-3 speculative HBM staging buffer (only when lookahead is active)
    if (use_la_flag != 0) {
        CHECK_CUDA_ALLOC(cudaMalloc((void **)&e->d_spec_hbm, (size_t)STAGING_BANKS * (size_t)SPEC_HBM_SLOTS_PER_BANK * BLOCK_BYTES));
        CHECK_CUDA_ALLOC(cudaStreamCreateWithFlags(&e->dma_stream, cudaStreamNonBlocking));
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CHECK_CUDA_ALLOC(cudaEventCreateWithFlags(&e->ev_p1_start[q], cudaEventDisableTiming));
            CHECK_CUDA_ALLOC(cudaEventCreateWithFlags(&e->ev_p1_done[q], cudaEventDisableTiming));
        }
    }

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
    first_touch_on_cpu(e->h_doorbells, db_bytes, 0, 0);
    memset(e->h_doorbells, 0, db_bytes);
    CHECK_CUDA_ALLOC(cudaHostRegister(e->h_doorbells, db_bytes, cudaHostRegisterMapped));
    cudaHostGetDevicePointer((void **)&e->d_doorbells, e->h_doorbells, 0);

    size_t st_bytes = (size_t)STAGING_BANKS * (size_t)MAX_MISS_PER_LAYER * BLOCK_BYTES;
    if (posix_memalign((void **)&e->h_staging, 4096, st_bytes) != 0) { mflash_cg_destroy(e); return nullptr; }
    first_touch_on_cpu(e->h_staging, st_bytes, 32, 1);
    CHECK_CUDA_ALLOC(cudaHostRegister(e->h_staging, st_bytes, cudaHostRegisterMapped));
    cudaHostGetDevicePointer((void **)&e->d_staging, e->h_staging, 0);

    size_t sst_bytes = (use_la_flag != 0) ? ((size_t)STAGING_BANKS * (size_t)SPEC_HBM_SLOTS_PER_BANK * BLOCK_BYTES) : 0ULL;
    if (use_la_flag != 0) {
        if (posix_memalign((void **)&e->h_spec_staging, 4096, sst_bytes) != 0) { mflash_cg_destroy(e); return nullptr; }
        first_touch_on_cpu(e->h_spec_staging, sst_bytes, 32, 1);
        CHECK_CUDA_ALLOC(cudaHostRegister(e->h_spec_staging, sst_bytes, cudaHostRegisterMapped));
        cudaHostGetDevicePointer((void **)&e->d_spec_staging, e->h_spec_staging, 0);
    }
#undef CHECK_CUDA_ALLOC

    // Allocate optional Host Pinned Zero-Copy Victim Cache (4–24 GiB, NUMA-0 GPU-local, 0 D2H copies)
    if (victim_bytes >= (uint64_t)NUM_QSA_LAYERS * BLOCK_BYTES) {
        uint32_t total_vslots = (uint32_t)(victim_bytes / BLOCK_BYTES);
        uint32_t vspl = total_vslots / (uint32_t)NUM_QSA_LAYERS;
        if (vspl > 0) {
            size_t actual_bytes = (size_t)vspl * (size_t)NUM_QSA_LAYERS * BLOCK_BYTES;
            void *vp = mmap(nullptr, actual_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (vp != MAP_FAILED) {
                madvise(vp, actual_bytes, MADV_HUGEPAGE);
                first_touch_on_cpu(vp, actual_bytes, 0, 0);
                e->victim_pool = (uint8_t *)vp;
                e->victim_pool_bytes = actual_bytes;
                e->victim_slots_per_layer = vspl;
                e->victim_slots_total = vspl * (uint32_t)NUM_QSA_LAYERS;
                if (cudaHostRegister(vp, actual_bytes, cudaHostRegisterMapped) == cudaSuccess) {
                    e->victim_pool_registered = true;
                    cudaHostGetDevicePointer((void **)&e->d_victim_pool, vp, 0);
                } else {
                    fprintf(stderr, "mflash_cg_v4 warn: cudaHostRegister(victim_pool %.2f GiB) failed: %s\n",
                            actual_bytes / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(cudaGetLastError()));
                    mflash_cg_destroy(e);
                    return nullptr;
                }
                e->h_victim_slot.assign((size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks, -1);
                e->victim_meta.resize(e->victim_slots_total);
                for (auto &vm : e->victim_meta) { vm.logical_idx = -1; vm.last_disp = 0; vm.freq = 0; vm.pad = 0; }
                size_t tbl_bytes = (size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks * sizeof(int32_t);
                if (cudaMalloc((void **)&e->d_victim_table, tbl_bytes) != cudaSuccess) {
                    mflash_cg_destroy(e);
                    return nullptr;
                }
                cudaMemset(e->d_victim_table, 0xFF, tbl_bytes);
                if (use_la_flag != 0) {
                    size_t sp_arr_bytes = (size_t)NUM_QSA_LAYERS * (size_t)SPEC_HBM_SLOTS_PER_BANK * sizeof(uint32_t);
                    if (cudaMalloc((void **)&e->d_spec_slot, tbl_bytes) != cudaSuccess ||
                        cudaMalloc((void **)&e->d_spec_prev_lidx, sp_arr_bytes) != cudaSuccess ||
                        cudaMalloc((void **)&e->d_spec_src_vslot, sp_arr_bytes) != cudaSuccess) {
                        mflash_cg_destroy(e);
                        return nullptr;
                    }
                    cudaMemset(e->d_spec_slot, 0xFF, tbl_bytes);
                    cudaMemset(e->d_spec_prev_lidx, 0xFF, sp_arr_bytes);
                    cudaMemset(e->d_spec_src_vslot, 0, sp_arr_bytes);
                }
            }
        }
    }

    e->ssd_fd = open(ssd_path, O_CREAT | O_RDWR | O_DIRECT, 0644);
    e->flush_fd = open(ssd_path, O_RDWR | O_DIRECT, 0644);
    if (e->ssd_fd < 0 || e->flush_fd < 0) {
        fprintf(stderr, "mflash_cg_v4 open(%s) failed: %s\n", ssd_path, strerror(errno));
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

    struct iovec reg_iovs[2] = {
        {e->h_staging, st_bytes},
        {e->h_spec_staging, sst_bytes},
    };
    int nr_reg = (use_la_flag != 0) ? 2 : 1;
    for (int i = 0; i < NUM_IO_WORKERS; ++i) {
        int rc = e->rings[i].init(URING_DEPTH, reg_iovs, nr_reg, e->ssd_fd, true, 48 + i);
        if (rc != 0) {
            fprintf(stderr, "io_uring worker %d init failed rc=%d\n", i, rc);
            mflash_cg_destroy(e);
            return nullptr;
        }
    }

    e->h_page_table.assign((size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks, -1);
    e->h_lba_table.assign((size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks, 0U);
    e->h_lba_to_lidx.assign((size_t)num_ssd_blocks, -1);
    e->h_lba_to_qidx.assign((size_t)num_ssd_blocks, (uint8_t)0xFF);
    e->h_access_cnt.assign((size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks, 0);
    e->h_prefill_hotness.assign((size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks, 0U);
    e->dirty_mark.assign((size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks, 0);
    e->spec_slot_of_lidx.assign((size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks, -1);
    e->slot_meta.resize(num_hbm_slots);
    for (auto &m : e->slot_meta) { m.logical_idx = -1; m.last_disp = 0; m.freq = 0; m.pinned = 0; }
    e->lba_flush_seq.assign((size_t)num_ssd_blocks, 0U);
    e->miss_reqs_tmp.reserve(MAX_MISS_PER_LAYER);
    e->spans_tmp.reserve(MAX_MISS_PER_LAYER);
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        e->cur_write_alloc_buf[q] = (uint8_t *)malloc((size_t)MAX_BS * BLOCK_BYTES);
    }

    if (posix_memalign((void **)&e->flush_ring, 4096, (size_t)FLUSH_RING_CAP * sizeof(FlushJob)) != 0) {
        mflash_cg_destroy(e);
        return nullptr;
    }
    memset(e->flush_ring, 0, (size_t)FLUSH_RING_CAP * sizeof(FlushJob));

    for (int i = 1; i < NUM_IO_WORKERS; ++i) {
        auto *ctx = new std::pair<MFlashCGEngineV3 *, int>(e, i);
        pthread_create(&e->io_threads[i], nullptr, io_worker_loop, ctx);
    }
    e->io_threads_started = true;
    pthread_create(&e->flush_thread, nullptr, flush_writer_loop, e);
    e->flush_thread_started = true;
    pthread_create(&e->poller_thread, nullptr, poller_loop, e);
    e->poller_started = true;

    return (void *)e;
}

void *mflash_cg_create_v2(
    const char *ssd_path,
    uint64_t num_ssd_blocks,
    uint64_t d_hbm_pool_ptr,
    uint32_t num_hbm_slots,
    uint64_t d_tail_kv_ptr,
    int use_la_flag,
    uint32_t max_logical_blks
) {
    return mflash_cg_create_v3(
        ssd_path, num_ssd_blocks, d_hbm_pool_ptr, num_hbm_slots, d_tail_kv_ptr, use_la_flag, max_logical_blks, 0ULL
    );
}

void *mflash_cg_create(
    const char *ssd_path,
    uint64_t num_ssd_blocks,
    uint64_t d_hbm_pool_ptr,
    uint32_t num_hbm_slots,
    uint64_t d_tail_kv_ptr,
    int use_la_flag
) {
    return mflash_cg_create_v3(
        ssd_path, num_ssd_blocks, d_hbm_pool_ptr, num_hbm_slots, d_tail_kv_ptr, use_la_flag, (uint32_t)DEFAULT_MAX_LOGICAL_BLKS, 0ULL
    );
}

void mflash_cg_destroy(void *handle) {
    if (!handle) return;
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    e->stop_flag.store(true, std::memory_order_release);
    if (e->poller_started) pthread_join(e->poller_thread, nullptr);
    if (e->flush_thread_started) pthread_join(e->flush_thread, nullptr);
    if (e->io_threads_started) {
        for (int i = 1; i < NUM_IO_WORKERS; ++i) pthread_join(e->io_threads[i], nullptr);
    }
    for (int i = 0; i < NUM_IO_WORKERS; ++i) e->rings[i].destroy();
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        if (e->cur_write_alloc_buf[q]) free(e->cur_write_alloc_buf[q]);
        if (e->ev_p1_start[q]) cudaEventDestroy(e->ev_p1_start[q]);
        if (e->ev_p1_done[q]) cudaEventDestroy(e->ev_p1_done[q]);
    }
    if (e->dma_stream) cudaStreamDestroy(e->dma_stream);
    if (e->d_spec_hbm) cudaFree(e->d_spec_hbm);
    if (e->victim_pool) {
        if (e->victim_pool_registered) cudaHostUnregister(e->victim_pool);
        munmap(e->victim_pool, e->victim_pool_bytes);
    }
    if (e->flush_ring) free(e->flush_ring);
    if (e->h_spec_staging) { cudaHostUnregister(e->h_spec_staging); free(e->h_spec_staging); }
    if (e->h_staging) { cudaHostUnregister(e->h_staging); free(e->h_staging); }
    if (e->h_doorbells) { cudaHostUnregister(e->h_doorbells); free(e->h_doorbells); }
    if (e->d_mode) cudaFree(e->d_mode);
    if (e->d_k_pre) cudaFree(e->d_k_pre);
    if (e->d_bonus_scale) cudaFree(e->d_bonus_scale);
    if (e->d_spec_bonus_scale) cudaFree(e->d_spec_bonus_scale);
    if (e->d_layer_seq) cudaFree(e->d_layer_seq);
    if (e->d_spec_layer_seq) cudaFree(e->d_spec_layer_seq);
    if (e->d_wait_ns) cudaFree(e->d_wait_ns);
    if (e->d_steps) cudaFree(e->d_steps);
    if (e->d_timeout_flag) cudaFree(e->d_timeout_flag);
    if (e->d_cur_miss_count) cudaFree(e->d_cur_miss_count);
    if (e->d_cur_spec_mc) cudaFree(e->d_cur_spec_mc);
    if (e->d_cur_valid_counts) cudaFree(e->d_cur_valid_counts);
    if (e->d_cur_miss_dst) cudaFree(e->d_cur_miss_dst);
    if (e->d_cur_miss_src) cudaFree(e->d_cur_miss_src);
    if (e->d_cur_resolved_slots) cudaFree(e->d_cur_resolved_slots);
    if (e->d_layer_blk_ids) cudaFree(e->d_layer_blk_ids);
    if (e->d_page_table) cudaFree(e->d_page_table);
    if (e->d_victim_table) cudaFree(e->d_victim_table);
    if (e->d_spec_slot) cudaFree(e->d_spec_slot);
    if (e->d_spec_prev_lidx) cudaFree(e->d_spec_prev_lidx);
    if (e->d_spec_src_vslot) cudaFree(e->d_spec_src_vslot);
    if (e->d_m5_stats) cudaFree(e->d_m5_stats);
    if (e->d_layer_bypass) cudaFree(e->d_layer_bypass);
    if (e->d_flush_pending) cudaFree(e->d_flush_pending);
    if (e->d_m4_bypass_stats) cudaFree(e->d_m4_bypass_stats);
    if (e->d_req_base_blk) cudaFree(e->d_req_base_blk);
    if (e->d_decode_free_head) cudaFree(e->d_decode_free_head);
    if (e->d_decode_free_pool) cudaFree(e->d_decode_free_pool);
    if (e->flush_fd >= 0) close(e->flush_fd);
    if (e->ssd_fd >= 0) close(e->ssd_fd);
    delete e;
}

void mflash_cg_set_mode(void *handle, int32_t mode) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    e->current_mode = mode;
    e->io_workers_awake.store(mode == 1 || mode == 2 || mode == 4, std::memory_order_release);
    cudaMemcpy(e->d_mode, &mode, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

void mflash_cg_set_residency_bonus(void *handle, float bonus_scale) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    cudaMemcpy(e->d_bonus_scale, &bonus_scale, sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

void mflash_cg_set_spec_params(void *handle, int32_t k_pre, float spec_bonus_scale, uint32_t max_spec_ssd_blks) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    if (k_pre < 1) k_pre = 1;
    if (k_pre > TOPK_BLKS) k_pre = TOPK_BLKS;
    e->k_pre = k_pre;
    e->max_spec_ssd_blks = max_spec_ssd_blks;
    cudaMemcpy(e->d_k_pre, &k_pre, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(e->d_spec_bonus_scale, &spec_bonus_scale, sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

void mflash_cg_set_io_params(void *handle, int32_t max_gap_p1, int32_t max_gap_p2) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    if (!e) return;
    e->max_gap_p1 = (max_gap_p1 > 6) ? 6 : max_gap_p1;
    e->max_gap_p2 = (max_gap_p2 > 6) ? 6 : max_gap_p2;
}

void mflash_cg_drain_flushes(void *handle) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    cudaDeviceSynchronize();
    e->flush_force_drain.store(true, std::memory_order_release);
    while (e->flush_cons_idx.load(std::memory_order_acquire) < e->flush_prod_idx.load(std::memory_order_acquire)) {
        CPU_PAUSE();
    }
    e->flush_force_drain.store(false, std::memory_order_release);
}

void mflash_cg_reset_all(void *handle) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    mflash_cg_drain_flushes(handle);
    cudaMemset(e->d_layer_seq, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    cudaMemset(e->d_spec_layer_seq, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    cudaMemset(e->d_wait_ns, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    cudaMemset(e->d_steps, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    cudaMemset(e->d_timeout_flag, 0, sizeof(uint32_t));
    cudaMemset(e->d_page_table, 0xFF, (size_t)NUM_QSA_LAYERS * e->max_logical_blks * sizeof(int32_t));
    if (e->d_victim_table) cudaMemset(e->d_victim_table, 0xFF, (size_t)NUM_QSA_LAYERS * e->max_logical_blks * sizeof(int32_t));
    if (e->d_spec_slot) cudaMemset(e->d_spec_slot, 0xFF, (size_t)NUM_QSA_LAYERS * e->max_logical_blks * sizeof(int32_t));
    if (e->d_cur_spec_mc) cudaMemset(e->d_cur_spec_mc, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
    if (e->d_m5_stats) cudaMemset(e->d_m5_stats, 0, 4 * sizeof(uint64_t));
    if (e->d_layer_bypass) cudaMemset(e->d_layer_bypass, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
    if (e->d_flush_pending) cudaMemset(e->d_flush_pending, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
    if (e->d_m4_bypass_stats) cudaMemset(e->d_m4_bypass_stats, 0, 4 * sizeof(uint64_t));
    cudaMemset(e->d_req_base_blk, 0, MAX_BS * sizeof(int32_t));
    cudaMemset(e->d_decode_free_head, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
    cudaDeviceSynchronize();

    e->reset_ack.store(false, std::memory_order_release);
    e->reset_req.store(true, std::memory_order_release);
    while (!e->reset_ack.load(std::memory_order_acquire)) CPU_PAUSE();
}

void mflash_cg_reset_stats(void *handle) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    cudaDeviceSynchronize();
    cudaMemset(e->d_wait_ns, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    cudaMemset(e->d_steps, 0, NUM_QSA_LAYERS * sizeof(uint64_t));
    if (e->d_m5_stats) cudaMemset(e->d_m5_stats, 0, 4 * sizeof(uint64_t));
    if (e->d_m4_bypass_stats) cudaMemset(e->d_m4_bypass_stats, 0, 4 * sizeof(uint64_t));
    e->stat_lookups.store(0);
    e->stat_phase2_hits.store(0);
    e->stat_victim_hits.store(0);
    e->stat_ssd_misses.store(0);
    e->stat_spec_ssd_misses.store(0);
    e->stat_delta_ssd_misses.store(0);
    e->stat_spec_victim_hits.store(0);
    e->stat_delta_victim_hits.store(0);
    e->stat_evictions.store(0);
    e->stat_flushes.store(0);
    e->stat_spans.store(0);
    e->stat_bg_lru_us.store(0.0);
    e->stat_bg_uring_us.store(0.0);
    e->stat_bg_flush_us.store(0.0);
}

void mflash_cg_get_stats_v3(void *handle, uint64_t *out_u64_16, double *out_f64_4) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    cudaDeviceSynchronize();
    uint64_t h_wn[NUM_QSA_LAYERS]{};
    uint32_t to_flag = 0;
    cudaMemcpy(h_wn, e->d_wait_ns, sizeof(h_wn), cudaMemcpyDeviceToHost);
    cudaMemcpy(&to_flag, e->d_timeout_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    uint64_t sum_wn = 0;
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) sum_wn += h_wn[q];

    uint64_t lookups = e->stat_lookups.load();
    uint64_t p2_hits = e->stat_phase2_hits.load();
    uint64_t ssd_misses = e->stat_ssd_misses.load();
    uint64_t victim_hits = e->stat_victim_hits.load();
    uint64_t spec_vhits = e->stat_spec_victim_hits.load();
    uint64_t delta_vhits = e->stat_delta_victim_hits.load();
    if (e->current_mode == 5 && e->d_m5_stats) {
        uint64_t m5[4]{};
        cudaMemcpy(m5, e->d_m5_stats, sizeof(m5), cudaMemcpyDeviceToHost);
        lookups = m5[0];
        p2_hits = m5[1] + m5[2];
        ssd_misses = 0;
        victim_hits = m5[2] + m5[3];
        spec_vhits = m5[2];
        delta_vhits = m5[3];
    } else if ((e->current_mode == 1 || e->current_mode == 4) && e->d_m4_bypass_stats) {
        uint64_t m4b[4]{};
        cudaMemcpy(m4b, e->d_m4_bypass_stats, sizeof(m4b), cudaMemcpyDeviceToHost);
        lookups += m4b[0];
        p2_hits += m4b[1];
        victim_hits += m4b[2];
        delta_vhits += m4b[2];
    }

    out_u64_16[0] = lookups;
    out_u64_16[1] = p2_hits;
    out_u64_16[2] = ssd_misses;
    out_u64_16[3] = victim_hits;
    out_u64_16[4] = e->stat_evictions.load();
    out_u64_16[5] = e->stat_flushes.load();
    out_u64_16[6] = sum_wn;
    uint32_t io_flags = (e->rings[0].fixed_buf ? 1U : 0U) | (e->rings[0].sqpoll ? 2U : 0U);
    out_u64_16[7] = ((uint64_t)to_flag << 32) | (uint64_t)io_flags;
    out_u64_16[8] = ((uint64_t)e->current_mode << 32) | (uint64_t)e->stat_spans.load();
    out_u64_16[9] = e->stat_spec_ssd_misses.load();
    out_u64_16[10] = e->stat_delta_ssd_misses.load();
    out_u64_16[11] = spec_vhits;
    out_u64_16[12] = delta_vhits;
    out_u64_16[13] = (uint64_t)e->victim_slots_total;
    out_u64_16[14] = (uint64_t)e->k_pre;
    out_u64_16[15] = (uint64_t)e->max_spec_ssd_blks;

    out_f64_4[0] = e->stat_bg_lru_us.load();
    out_f64_4[1] = e->stat_bg_uring_us.load();
    out_f64_4[2] = e->stat_bg_flush_us.load();
    out_f64_4[3] = (double)e->victim_pool_bytes / (1024.0 * 1024.0 * 1024.0);
}

void mflash_cg_get_stats(void *handle, uint64_t *out_u64_8, double *out_f64_3) {
    uint64_t u16[16]{};
    double f4[4]{};
    mflash_cg_get_stats_v3(handle, u16, f4);
    out_u64_8[0] = u16[0];
    out_u64_8[1] = u16[1];
    out_u64_8[2] = u16[2];
    out_u64_8[3] = u16[4];
    out_u64_8[4] = u16[5];
    out_u64_8[5] = u16[6];
    out_u64_8[6] = u16[7];
    out_u64_8[7] = u16[8];
    out_f64_3[0] = f4[0];
    out_f64_3[1] = f4[1];
    out_f64_3[2] = f4[2];
}

void mflash_cg_register_request(
    void *handle,
    int32_t r_slot,
    uint32_t greq,
    int32_t expected_max_tokens
) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    if (r_slot <= 0 || r_slot >= MAX_BS) return;
    e->slot_to_greq[r_slot] = greq;
    int32_t reserve_blks = (expected_max_tokens + 3) / 4 + 64;
    if (e->next_logical_cursor + reserve_blks > e->max_logical_blks) {
        fprintf(stderr, "mflash_cg_v4 logical space overflow cur=%d reserve=%d max=%d\n",
                e->next_logical_cursor, reserve_blks, e->max_logical_blks);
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
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    if (r_slot <= 0 || r_slot >= MAX_BS) return -EINVAL;
    e->slot_to_greq[r_slot] = greq;
    if (count == 0) return 0;

    int32_t base = e->req_base_blk[r_slot];
    if (base + (int32_t)(start_blk + count) > e->max_logical_blks) {
        return -ENOMEM;
    }
    uint32_t *lba_layer = &e->h_lba_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    int32_t *pt_layer = &e->h_page_table[(size_t)q_idx * (size_t)e->max_logical_blks];

    uint32_t done = 0;
    bool use_contig = ((uint64_t)NUM_QSA_LAYERS * (uint64_t)e->max_logical_blks <= e->num_ssd_blocks);
    while (done < count) {
        uint64_t lba0 = 0;
        uint32_t chunk = count - done;
        if (chunk > 1024U) chunk = 1024U;
        if (use_contig) {
            int32_t lidx0 = base + (int32_t)(start_blk + done);
            lba0 = alloc_contiguous_lba(e, q_idx, lidx0);
        } else {
            if (e->ssd_cursor >= e->num_ssd_blocks) e->ssd_cursor = 0;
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
            fprintf(stderr, "mflash_cg_v4 write_prefill err w=%ld expect=%ld errno=%d\n",
                    w, bytes, errno);
            return -errno;
        }
        for (uint32_t i = 0; i < chunk; ++i) {
            int32_t lidx = base + (int32_t)(start_blk + done + i);
            uint32_t lba = (uint32_t)(lba0 + i);
            lba_layer[lidx] = lba;
            if (lba < e->num_ssd_blocks) {
                e->h_lba_to_lidx[lba] = lidx;
                e->h_lba_to_qidx[lba] = (uint8_t)q_idx;
            }
        }
        done += chunk;
    }

    if (e->victim_slots_per_layer > 0) {
        uint32_t vspl = e->victim_slots_per_layer;
        uint32_t i_start = (count > vspl) ? (count - vspl) : 0U;
        for (uint32_t i = i_start; i < count; ++i) {
            int32_t bid = (int32_t)(start_blk + i);
            int32_t lidx = base + bid;
            victim_insert(e, q_idx, lidx, (const uint8_t *)aligned_host_ptr + (size_t)i * BLOCK_BYTES, 1);
        }
    }

    int32_t end_blk = (int32_t)(start_blk + count);
    if (end_blk > e->req_prefill_blks[r_slot]) {
        e->req_prefill_blks[r_slot] = end_blk;
    }

    uint32_t spl = e->slots_per_layer;
    if (d_gpu_blks_ptr != 0 && e->free_cursor[q_idx] + count <= spl) {
        uint32_t local0 = e->free_cursor[q_idx];
        uint32_t gslot0 = (uint32_t)q_idx * spl + local0;
        cudaMemcpy(e->d_hbm_pool + (size_t)gslot0 * BLOCK_BYTES,
                   (const void *)(uintptr_t)d_gpu_blks_ptr,
                   (size_t)count * BLOCK_BYTES,
                   cudaMemcpyDeviceToDevice);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t gslot = gslot0 + i;
            int32_t bid = (int32_t)(start_blk + i);
            int32_t lidx = base + bid;
            e->slot_meta[gslot] = {lidx, 0, 2, (uint8_t)((bid < 16) ? 1 : 0)};
            pt_layer[lidx] = (int32_t)gslot;
        }
        e->free_cursor[q_idx] += count;
    }

    return 0;
}

void mflash_cg_add_prefill_hotness(
    void *handle,
    int32_t r_slot,
    int q_idx,
    const uint32_t *counts,
    uint32_t n_blks,
    uint32_t weight
) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    if (!e || r_slot <= 0 || r_slot >= MAX_BS || q_idx < 0 || q_idx >= NUM_QSA_LAYERS || !counts || n_blks == 0 || weight == 0) {
        return;
    }
    int32_t base = e->req_base_blk[r_slot];
    if (base < 0 || base >= e->max_logical_blks) return;
    uint32_t lim = std::min(n_blks, (uint32_t)(e->max_logical_blks - base));
    uint32_t *hot_layer = &e->h_prefill_hotness[(size_t)q_idx * (size_t)e->max_logical_blks];
    for (uint32_t bid = 0; bid < lim; ++bid) {
        uint32_t c = counts[bid];
        if (c > 0U) {
            uint64_t v = (uint64_t)hot_layer[base + (int32_t)bid] + (uint64_t)c * (uint64_t)weight;
            hot_layer[base + (int32_t)bid] = (v > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : (uint32_t)v;
        }
    }
}

int mflash_cg_read_prefill_blocks(
    void *handle,
    int32_t r_slot,
    int q_idx,
    uint32_t count,
    void *aligned_host_out
) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    if (r_slot <= 0 || r_slot >= MAX_BS) return -EINVAL;
    int32_t base = e->req_base_blk[r_slot];
    const uint32_t *lba_layer = &e->h_lba_table[(size_t)q_idx * (size_t)e->max_logical_blks];

    uint32_t i = 0;
    while (i < count) {
        if (victim_lookup_copy(e, q_idx, base + (int32_t)i, (uint8_t *)aligned_host_out + (size_t)i * BLOCK_BYTES)) {
            ++i;
            continue;
        }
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
            fprintf(stderr, "mflash_cg_v4 read_prefill err r=%ld expect=%ld errno=%d\n",
                    r, bytes, errno);
            return -errno;
        }
        i += run;
    }
    return 0;
}

int mflash_cg_prepare_decode(
    void *handle,
    const int32_t *active_req_slots,
    int num_reqs,
    int reserve_decode_blks_per_req,
    int force_spill_mode,
    int exact_mode
) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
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
    if (e->d_layer_bypass) cudaMemset(e->d_layer_bypass, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
    if (e->d_flush_pending) cudaMemset(e->d_flush_pending, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        e->h_doorbells[q].host_pt_dirty = 0U;
    }

    if (fits_resident) {
        std::vector<uint32_t> free_slots_tmp(MAX_DECODE_FREE);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            int32_t *pt_layer = &e->h_page_table[(size_t)q * (size_t)e->max_logical_blks];
            const uint32_t *lba_layer = &e->h_lba_table[(size_t)q * (size_t)e->max_logical_blks];

            e->miss_reqs_tmp.clear();
            for (int r = 0; r < num_reqs; ++r) {
                int32_t rs = active_req_slots[r];
                int32_t nblks = e->req_prefill_blks[rs];
                int32_t base = e->req_base_blk[rs];
                for (int32_t bid = 0; bid < nblks; ++bid) {
                    int32_t lidx = base + bid;
                    if (pt_layer[lidx] < 0 || (pt_layer[lidx] & PTE_TIER_DRAM_BIT)) {
                        uint32_t gslot = (uint32_t)q * spl + (e->free_cursor[q]++);
                        e->slot_meta[gslot] = {lidx, 0, 2, (uint8_t)((bid < 16) ? 1 : 0)};
                        pt_layer[lidx] = (int32_t)gslot;
                        e->miss_reqs_tmp.push_back({lba_layer[lidx], gslot, lidx});
                    }
                }
            }
            if (!e->miss_reqs_tmp.empty()) {
                uint32_t nm = (uint32_t)e->miss_reqs_tmp.size();
                uint8_t *buf = e->h_staging;
                std::vector<MissReq> ssd_reqs;
                for (uint32_t i = 0; i < nm; ++i) {
                    int32_t vslot = victim_lookup_slot(e, q, e->miss_reqs_tmp[i].logical_idx);
                    if (vslot >= 0) {
                        cudaMemcpy(e->d_hbm_pool + (size_t)e->miss_reqs_tmp[i].hbm_slot * BLOCK_BYTES,
                                   e->victim_pool + (size_t)vslot * BLOCK_BYTES, BLOCK_BYTES, cudaMemcpyHostToDevice);
                        victim_remove(e, q, e->miss_reqs_tmp[i].logical_idx);
                    } else {
                        ssd_reqs.push_back(e->miss_reqs_tmp[i]);
                    }
                }
                if (!ssd_reqs.empty()) {
                    uint32_t n_ssd = (uint32_t)ssd_reqs.size();
                    std::sort(ssd_reqs.begin(), ssd_reqs.end(),
                              [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });
                    uint32_t off = 0;
                    uint32_t chunk_lim = std::min((uint32_t)MAX_MISS_PER_LAYER, 16384U);
                    while (off < n_ssd) {
                        uint32_t cur = std::min(chunk_lim, n_ssd - off);
                        e->spans_tmp.clear();
                        for (uint32_t i = 0; i < cur; ) {
                            uint32_t lba0 = ssd_reqs[off + i].lba;
                            uint32_t run = 1;
                            while (i + run < cur && run < 32U && ssd_reqs[off + i + run].lba == lba0 + run) ++run;
                            e->spans_tmp.push_back({lba0, i, run});
                            i += run;
                        }
                        parallel_uring_read_spans(e, e->spans_tmp.data(), (uint32_t)e->spans_tmp.size(), buf, 0, true);
                        for (uint32_t i = 0; i < cur; ++i) {
                            cudaMemcpy(e->d_hbm_pool + (size_t)ssd_reqs[off + i].hbm_slot * BLOCK_BYTES,
                                       buf + (size_t)i * BLOCK_BYTES, BLOCK_BYTES, cudaMemcpyHostToDevice);
                        }
                        off += cur;
                    }
                }
            }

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

    // Mode 5 (GPU-Direct Host Pinned UVA) vs Exclusive Tri-Tier Mode 4 (NVMe + Host Victim Spill)
    uint32_t dec_res = (num_reqs > 0 && reserve_decode_blks_per_req > 0)
                           ? (uint32_t)(num_reqs * reserve_decode_blks_per_req)
                           : 0U;
    bool can_mode5 = (force_spill_mode == 0) && (exact_mode != 0) &&
                     (e->victim_slots_per_layer > 0) && (e->d_victim_pool != nullptr) &&
                     (e->d_victim_table != nullptr) &&
                     (dec_res <= std::min((uint32_t)MAX_DECODE_FREE, (spl > 256U) ? (spl - 256U) : 0U)) &&
                     ((uint64_t)total_prefill_blks <= (uint64_t)(spl - dec_res) + (uint64_t)e->victim_slots_per_layer);

    if (e->current_mode == 5 && can_mode5) {
        std::vector<int32_t> prev_pt((size_t)NUM_QSA_LAYERS * (size_t)e->max_logical_blks, -1);
        cudaMemcpy(prev_pt.data(), e->d_page_table, prev_pt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        uint8_t tmp_4k[BLOCK_BYTES];
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            int32_t *pp = &prev_pt[(size_t)q * (size_t)e->max_logical_blks];
            for (int r = 0; r < num_reqs; ++r) {
                int32_t rs = active_req_slots[r];
                int32_t nblks = e->req_prefill_blks[rs];
                int32_t base = e->req_base_blk[rs];
                for (int32_t bid = nblks; base + bid < e->max_logical_blks; ++bid) {
                    int32_t gslot = pp[base + bid];
                    if (gslot < 0) break;
                    cudaMemcpy(tmp_4k, e->d_hbm_pool + (size_t)gslot * BLOCK_BYTES, BLOCK_BYTES, cudaMemcpyDeviceToHost);
                    victim_insert(e, q, base + bid, tmp_4k, 2);
                }
            }
        }
    }

    // Balanced Per-Request Hot-Zone HBM Population + Exclusive Tier-1 DRAM Repack
    uint32_t eff_spl = can_mode5 ? (spl - dec_res) : spl;
    uint32_t usable_spl = can_mode5 ? eff_spl
                                    : ((e->victim_slots_per_layer > 0)
                                           ? ((spl > 512U) ? (spl - 512U) : spl)
                                           : ((spl > 64U) ? (spl - 64U) : spl));
    std::vector<uint32_t> m5_free_tmp(dec_res);
    std::vector<int32_t> keep_bids;
    std::vector<MissReq> dram_fill_reqs;
    for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
        int32_t *pt_layer = &e->h_page_table[(size_t)q * (size_t)e->max_logical_blks];
        const uint32_t *lba_layer = &e->h_lba_table[(size_t)q * (size_t)e->max_logical_blks];
        uint8_t *ac_layer = &e->h_access_cnt[(size_t)q * (size_t)e->max_logical_blks];

        std::fill(pt_layer, pt_layer + e->max_logical_blks, -1);
        std::fill(ac_layer, ac_layer + e->max_logical_blks, 0);
        clear_spec_map_for_layer(e, q);
        e->p1_spans_tmp[q].clear();
        e->dirty_lidxs[q].clear();
        if (!e->dirty_mark.empty()) {
            uint8_t *dm_layer = &e->dirty_mark[(size_t)q * (size_t)e->max_logical_blks];
            std::fill(dm_layer, dm_layer + e->max_logical_blks, 0);
        }
        for (uint32_t k = 0; k < spl; ++k) {
            e->slot_meta[(size_t)q * spl + k] = {-1, 0, 0, 0};
        }
        e->free_cursor[q] = 0;
        e->clock_hand[q] = 0;

        uint32_t quota = (num_reqs > 0) ? (usable_spl / (uint32_t)num_reqs) : usable_spl;
        const uint32_t *hot_layer = &e->h_prefill_hotness[(size_t)q * (size_t)e->max_logical_blks];
        e->miss_reqs_tmp.clear();

        for (int r = 0; r < num_reqs; ++r) {
            int32_t rs = active_req_slots[r];
            int32_t nblks = e->req_prefill_blks[rs];
            int32_t base = e->req_base_blk[rs];
            if (nblks <= 0) continue;

            keep_bids.clear();
            int32_t cap_r = std::min((int32_t)quota, nblks);
            bool has_hot = false;
            for (int32_t bid = 0; bid < nblks; ++bid) {
                if (hot_layer[base + bid] > 0U) {
                    has_hot = true;
                    break;
                }
            }
            int32_t n_sink = 0;
            int32_t tail_start = nblks;
            if (has_hot) {
                n_sink = std::min(std::min(nblks, 32), std::max(16, cap_r / 16));
                n_sink = std::min(n_sink, cap_r);
                for (int32_t bid = 0; bid < n_sink; ++bid) keep_bids.push_back(bid);

                int32_t tail_cap = (num_reqs == 1) ? 4096 : 256;
                int32_t n_tail = std::min(std::max(0, nblks - n_sink), std::min(cap_r - n_sink, tail_cap));
                tail_start = nblks - n_tail;
                for (int32_t bid = tail_start; bid < nblks; ++bid) keep_bids.push_back(bid);

                int32_t n_mid_want = cap_r - (int32_t)keep_bids.size();
                int32_t mid_len = tail_start - n_sink;
                if (n_mid_want > 0 && mid_len > 0) {
                    std::vector<std::pair<uint32_t, int32_t>> mid_cands;
                    mid_cands.reserve((size_t)mid_len);
                    for (int32_t bid = n_sink; bid < tail_start; ++bid) {
                        mid_cands.push_back({hot_layer[base + bid], bid});
                    }
                    if ((int32_t)mid_cands.size() > n_mid_want) {
                        std::nth_element(
                            mid_cands.begin(), mid_cands.begin() + n_mid_want, mid_cands.end(),
                            [](const std::pair<uint32_t, int32_t> &a, const std::pair<uint32_t, int32_t> &b) {
                                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                            }
                        );
                    }
                    int32_t take = std::min(n_mid_want, (int32_t)mid_cands.size());
                    for (int32_t k = 0; k < take; ++k) keep_bids.push_back(mid_cands[k].second);
                }
            } else {
                n_sink = std::min(std::min(nblks, 64), std::max(16, cap_r / 8));
                n_sink = std::min(n_sink, cap_r);
                for (int32_t bid = 0; bid < n_sink; ++bid) keep_bids.push_back(bid);

                int32_t rem_r = cap_r - n_sink;
                int32_t tail_cap = (num_reqs == 1) ? 16384 : 4096;
                int32_t n_tail = std::min(std::min((rem_r * 3) / 5, tail_cap), std::max(0, nblks - n_sink));
                tail_start = nblks - n_tail;
                for (int32_t bid = tail_start; bid < nblks; ++bid) keep_bids.push_back(bid);

                int32_t n_mid_want = cap_r - (int32_t)keep_bids.size();
                int32_t mid_len = tail_start - n_sink;
                if (n_mid_want > 0 && mid_len > 0) {
                    for (int32_t k = 0; k < n_mid_want; ++k) {
                        int32_t bid = n_sink + (int32_t)(((int64_t)k * mid_len) / n_mid_want);
                        keep_bids.push_back(bid);
                    }
                }
            }

            for (int32_t bid : keep_bids) {
                if (e->free_cursor[q] >= eff_spl) break;
                int32_t lidx = base + bid;
                if (pt_layer[lidx] >= 0) continue;
                uint32_t gslot = (uint32_t)q * spl + (e->free_cursor[q]++);
                uint8_t freq = (bid < n_sink) ? 3 : ((bid >= tail_start || (has_hot && hot_layer[lidx] > 0U)) ? 2 : 1);
                uint8_t pin = (bid < 16) ? 1 : 0;
                e->slot_meta[gslot] = {lidx, 0, freq, pin};
                pt_layer[lidx] = (int32_t)gslot;
                ac_layer[lidx] = 2;
                e->miss_reqs_tmp.push_back({lba_layer[lidx], gslot, lidx});
            }
            if (has_hot) {
                for (int32_t bid = 0; bid < nblks; ++bid) {
                    int32_t lidx = base + bid;
                    if (pt_layer[lidx] < 0 && hot_layer[lidx] >= 2U) {
                        ac_layer[lidx] = 1;
                    }
                }
            }
        }

        uint32_t nm = (uint32_t)e->miss_reqs_tmp.size();
        if (nm > 0) {
            std::vector<MissReq> ssd_reqs;
            uint8_t *buf = e->h_staging;
            uint32_t chunk_lim = std::min((uint32_t)MAX_MISS_PER_LAYER, 16384U);

            for (uint32_t i = 0; i < nm; ++i) {
                int32_t vslot = victim_lookup_slot(e, q, e->miss_reqs_tmp[i].logical_idx);
                if (vslot >= 0) {
                    cudaMemcpy(e->d_hbm_pool + (size_t)e->miss_reqs_tmp[i].hbm_slot * BLOCK_BYTES,
                               e->victim_pool + (size_t)vslot * BLOCK_BYTES, BLOCK_BYTES, cudaMemcpyHostToDevice);
                    // Enforce strict exclusion VRAM intersect DRAM = empty; reclaim DRAM slot for cold blocks!
                    victim_remove(e, q, e->miss_reqs_tmp[i].logical_idx);
                } else {
                    ssd_reqs.push_back(e->miss_reqs_tmp[i]);
                }
            }

            uint32_t n_ssd = (uint32_t)ssd_reqs.size();
            if (n_ssd > 0) {
                std::sort(ssd_reqs.begin(), ssd_reqs.end(),
                          [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });
                uint32_t off = 0;
                while (off < n_ssd) {
                    uint32_t cur = std::min(chunk_lim, n_ssd - off);
                    e->spans_tmp.clear();
                    for (uint32_t i = 0; i < cur; ) {
                        uint32_t lba0 = ssd_reqs[off + i].lba;
                        uint32_t run = 1;
                        while (i + run < cur && run < 32U && ssd_reqs[off + i + run].lba == lba0 + run) ++run;
                        e->spans_tmp.push_back({lba0, i, run});
                        i += run;
                    }
                    parallel_uring_read_spans(e, e->spans_tmp.data(), (uint32_t)e->spans_tmp.size(), buf, 0, true);
                    for (uint32_t i = 0; i < cur; ++i) {
                        cudaMemcpy(e->d_hbm_pool + (size_t)ssd_reqs[off + i].hbm_slot * BLOCK_BYTES,
                                   buf + (size_t)i * BLOCK_BYTES, BLOCK_BYTES, cudaMemcpyHostToDevice);
                    }
                    off += cur;
                }
            }
        }

        // Backfill freed Tier-1 DRAM slots sequentially from SSD so VRAM union DRAM maximizes coverage
        if (e->victim_slots_per_layer > 0) {
            e->disp16 += 1U;
            if (e->disp16 == 0) e->disp16 = 1U;
            uint16_t keep_tag = e->disp16;
            dram_fill_reqs.clear();
            uint32_t active_in_dram = 0;
            for (int r = 0; r < num_reqs; ++r) {
                int32_t rs = active_req_slots[r];
                int32_t nblks = e->req_prefill_blks[rs];
                int32_t base = e->req_base_blk[rs];
                for (int32_t bid = 0; bid < nblks; ++bid) {
                    int32_t lidx = base + bid;
                    if (pt_layer[lidx] >= 0) continue;
                    int32_t vslot = victim_lookup_slot(e, q, lidx, keep_tag);
                    if (vslot >= 0) {
                        ++active_in_dram;
                    } else {
                        dram_fill_reqs.push_back({lba_layer[lidx], 0U, lidx});
                    }
                }
            }
            uint32_t vspl = e->victim_slots_per_layer;
            uint32_t fill_cap = (vspl > active_in_dram) ? (vspl - active_in_dram) : 0U;
            uint32_t n_miss = (uint32_t)dram_fill_reqs.size();
            if (n_miss > 0 && fill_cap > 0) {
                if (n_miss > fill_cap) {
                    bool any_hot_dram = false;
                    for (const auto &mr : dram_fill_reqs) {
                        if (hot_layer[mr.logical_idx] > 0U) {
                            any_hot_dram = true;
                            break;
                        }
                    }
                    if (any_hot_dram) {
                        std::nth_element(
                            dram_fill_reqs.begin(), dram_fill_reqs.begin() + fill_cap, dram_fill_reqs.end(),
                            [hot_layer](const MissReq &a, const MissReq &b) {
                                uint32_t ha = hot_layer[a.logical_idx];
                                uint32_t hb = hot_layer[b.logical_idx];
                                return (ha != hb) ? (ha > hb) : (a.logical_idx < b.logical_idx);
                            }
                        );
                        dram_fill_reqs.resize(fill_cap);
                        n_miss = fill_cap;
                    } else {
                        std::vector<MissReq> sampled;
                        sampled.reserve(fill_cap);
                        for (uint32_t k = 0; k < fill_cap; ++k) {
                            uint32_t idx = (uint32_t)(((uint64_t)k * n_miss) / fill_cap);
                            sampled.push_back(dram_fill_reqs[idx]);
                        }
                        dram_fill_reqs.swap(sampled);
                        n_miss = fill_cap;
                    }
                }
                std::sort(dram_fill_reqs.begin(), dram_fill_reqs.end(),
                          [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });
                uint8_t *buf = e->h_staging;
                uint32_t chunk_lim = std::min((uint32_t)MAX_MISS_PER_LAYER, 16384U);
                uint32_t off = 0;
                while (off < n_miss) {
                    uint32_t cur = std::min(chunk_lim, n_miss - off);
                    e->spans_tmp.clear();
                    for (uint32_t i = 0; i < cur; ) {
                        uint32_t lba0 = dram_fill_reqs[off + i].lba;
                        uint32_t run = 1;
                        while (i + run < cur && run < 32U && dram_fill_reqs[off + i + run].lba == lba0 + run) ++run;
                        e->spans_tmp.push_back({lba0, i, run});
                        i += run;
                    }
                    parallel_uring_read_spans(e, e->spans_tmp.data(), (uint32_t)e->spans_tmp.size(), buf, 0, true);
                    for (uint32_t i = 0; i < cur; ++i) {
                        victim_insert(e, q, dram_fill_reqs[off + i].logical_idx, buf + (size_t)i * BLOCK_BYTES, 1, keep_tag, false);
                    }
                    off += cur;
                }
            }
        }

        if (can_mode5 && dec_res > 0) {
            for (uint32_t k = 0; k < dec_res; ++k) {
                m5_free_tmp[k] = (uint32_t)q * spl + eff_spl + k;
            }
            cudaMemcpy(e->d_decode_free_pool + (size_t)q * MAX_DECODE_FREE,
                       m5_free_tmp.data(), dec_res * sizeof(uint32_t), cudaMemcpyHostToDevice);
        }
    }

    if (can_mode5) {
        for (int q = 0; q < NUM_QSA_LAYERS && can_mode5; ++q) {
            const int32_t *pt_layer = &e->h_page_table[(size_t)q * (size_t)e->max_logical_blks];
            const int32_t *vpt_layer = &e->h_victim_slot[(size_t)q * (size_t)e->max_logical_blks];
            for (int r = 0; r < num_reqs && can_mode5; ++r) {
                int32_t rs = active_req_slots[r];
                int32_t nblks = e->req_prefill_blks[rs];
                int32_t base = e->req_base_blk[rs];
                for (int32_t bid = 0; bid < nblks; ++bid) {
                    int32_t lidx = base + bid;
                    if (pt_layer[lidx] < 0 && vpt_layer[lidx] < 0) {
                        can_mode5 = false;
                        break;
                    }
                }
            }
        }
    }

    // In Mode 1/4, unify Tier-0 VRAM + Tier-1 DRAM into tagged GPU page table (PTE_TIER_DRAM_BIT)
    if (!can_mode5 && e->victim_slots_per_layer > 0) {
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            int32_t *pt_layer = &e->h_page_table[(size_t)q * (size_t)e->max_logical_blks];
            const int32_t *vpt_layer = &e->h_victim_slot[(size_t)q * (size_t)e->max_logical_blks];
            for (int32_t lidx = 0; lidx < e->max_logical_blks; ++lidx) {
                if (pt_layer[lidx] < 0 && vpt_layer[lidx] >= 0) {
                    pt_layer[lidx] = PTE_TIER_DRAM_BIT | vpt_layer[lidx];
                }
            }
        }
    }

    cudaMemcpy(e->d_page_table, e->h_page_table.data(),
               (size_t)NUM_QSA_LAYERS * e->max_logical_blks * sizeof(int32_t), cudaMemcpyHostToDevice);

    if (can_mode5) {
        cudaMemset(e->d_decode_free_head, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
        cudaMemcpy(e->d_victim_table, e->h_victim_slot.data(),
                   (size_t)NUM_QSA_LAYERS * e->max_logical_blks * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (e->d_spec_slot) {
            cudaMemset(e->d_spec_slot, 0xFF, (size_t)NUM_QSA_LAYERS * e->max_logical_blks * sizeof(int32_t));
        }
        cudaMemset(e->d_cur_spec_mc, 0, NUM_QSA_LAYERS * sizeof(uint32_t));
        mflash_cg_set_mode(handle, 5);
        return 5;
    }

    int target_mode = (exact_mode != 0) ? ((e->use_la_flag != 0) ? 4 : 1) : ((e->use_la_flag != 0) ? 2 : 1);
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
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    if (r_slot <= 0 || r_slot >= MAX_BS) return -EINVAL;
    if (n_bids == 0) return 0;
    int32_t base = e->req_base_blk[r_slot];
    const uint32_t *lba_layer = &e->h_lba_table[(size_t)q_idx * (size_t)e->max_logical_blks];
    uint8_t *out_u8 = (uint8_t *)aligned_host_out;

    std::vector<std::pair<uint32_t, uint32_t>> ssd_items;
    ssd_items.reserve(n_bids);
    for (uint32_t i = 0; i < n_bids; ++i) {
        int32_t lidx = base + bids[i];
        if (!victim_lookup_copy(e, q_idx, lidx, out_u8 + (size_t)i * BLOCK_BYTES)) {
            ssd_items.push_back({lba_layer[lidx], i});
        }
    }
    uint32_t n_ssd = (uint32_t)ssd_items.size();
    if (n_ssd == 0) return 0;

    uint32_t chunk_lim = std::min((uint32_t)MAX_MISS_PER_LAYER, 32768U);
    uint32_t off = 0;
    while (off < n_ssd) {
        uint32_t cur = std::min(chunk_lim, n_ssd - off);
        e->spans_tmp.clear();
        for (uint32_t i = 0; i < cur; ) {
            uint32_t lba0 = ssd_items[off + i].first;
            uint32_t run = 1;
            while (i + run < cur && run < 64U && ssd_items[off + i + run].first == lba0 + run) ++run;
            e->spans_tmp.push_back({lba0, i, run});
            i += run;
        }
        int rc = parallel_uring_read_spans(e, e->spans_tmp.data(), (uint32_t)e->spans_tmp.size(), e->h_staging, 0, true);
        if (rc != 0) return rc;
        for (uint32_t i = 0; i < cur; ++i) {
            uint32_t out_idx = ssd_items[off + i].second;
            memcpy(out_u8 + (size_t)out_idx * BLOCK_BYTES, e->h_staging + (size_t)i * BLOCK_BYTES, BLOCK_BYTES);
        }
        off += cur;
    }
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
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    cudaStream_t st = (cudaStream_t)(uintptr_t)stream_raw;
    mflash_residency_bonus_kernel<<<bs, 256, 0, st>>>(
        q_idx, bs, logits_stride, 0, e->d_bonus_scale,
        e->d_mode, e->d_page_table, e->d_req_base_blk,
        (const int32_t *)(uintptr_t)d_req_slots_ptr,
        (const int32_t *)(uintptr_t)d_comp_lens_ptr,
        (float *)(uintptr_t)d_logits_ptr
    );
}

void mflash_cg_apply_spec_residency_bonus(
    void *handle,
    int q_idx,
    int bs,
    int logits_stride,
    uint64_t d_logits_ptr,
    uint64_t d_comp_lens_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t stream_raw
) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    // When Host Victim Cache is active, keep fast_topk UNBIASED so L-3 catches all Victim hits!
    if (e->use_la_flag == 0 || !e->d_spec_hbm || e->victim_slots_per_layer > 0) return;
    cudaStream_t st = (cudaStream_t)(uintptr_t)stream_raw;
    mflash_residency_bonus_kernel<<<bs, 256, 0, st>>>(
        q_idx, bs, logits_stride, 1, e->d_spec_bonus_scale,
        e->d_mode, e->d_page_table, e->d_req_base_blk,
        (const int32_t *)(uintptr_t)d_req_slots_ptr,
        (const int32_t *)(uintptr_t)d_comp_lens_ptr,
        (float *)(uintptr_t)d_logits_ptr
    );
}

void mflash_cg_post_phase1_select(
    void *handle,
    int q_idx,
    int bs,
    int logits_stride,
    uint64_t d_logits_ptr,
    uint64_t d_blk512_ptr,
    uint64_t d_comp_lens_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t d_seq_lens_ptr,
    uint64_t stream_raw
) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    if (e->use_la_flag == 0 || !e->d_spec_hbm) return;
    cudaStream_t st = (cudaStream_t)(uintptr_t)stream_raw;
    int has_victim = (e->victim_slots_per_layer > 0) ? 1 : 0;
    mflash_select_kpre_phase1_kernel<<<bs, TOPK_BLKS, 0, st>>>(
        q_idx, bs, logits_stride, has_victim, e->d_mode, e->d_k_pre, e->d_spec_bonus_scale,
        e->d_page_table, e->d_req_base_blk,
        (const int32_t *)(uintptr_t)d_req_slots_ptr,
        (const float *)(uintptr_t)d_logits_ptr,
        (const int32_t *)(uintptr_t)d_blk512_ptr,
        (const int32_t *)(uintptr_t)d_comp_lens_ptr,
        e->d_doorbells
    );
    mflash_ring_phase1_doorbell_kernel<<<1, 256, 0, st>>>(
        q_idx, bs, e->d_mode, e->d_k_pre,
        (const int32_t *)(uintptr_t)d_req_slots_ptr,
        (const int32_t *)(uintptr_t)d_seq_lens_ptr,
        e->d_spec_layer_seq, e->d_doorbells
    );

    if (e->d_spec_slot != nullptr && e->d_victim_table != nullptr) {
        mflash_mode5_p1_clear_kernel<<<1, 256, 0, st>>>(
            q_idx, e->d_mode, e->d_cur_spec_mc, e->d_spec_prev_lidx, e->d_spec_slot
        );
        mflash_mode5_p1_collect_kernel<<<bs, TOPK_BLKS, 0, st>>>(
            q_idx, bs, e->d_mode, e->d_k_pre, e->d_page_table, e->d_victim_table, e->d_req_base_blk,
            (const int32_t *)(uintptr_t)d_req_slots_ptr,
            (const int32_t *)(uintptr_t)d_blk512_ptr,
            (const int32_t *)(uintptr_t)d_comp_lens_ptr,
            e->d_spec_slot, e->d_cur_spec_mc, e->d_spec_prev_lidx, e->d_spec_src_vslot
        );
    }

    // Multi-stream CUDA Graph Fork: asynchronously pull Victim/SSD blocks into d_spec_hbm behind L-3..L compute
    int bank = q_idx & 1;
    const uint4 *d_spec_stg_bank = (const uint4 *)(e->d_spec_staging + (size_t)bank * (size_t)SPEC_HBM_SLOTS_PER_BANK * BLOCK_BYTES);
    uint4 *d_spec_hbm_bank = (uint4 *)(e->d_spec_hbm + (size_t)bank * (size_t)SPEC_HBM_SLOTS_PER_BANK * BLOCK_BYTES);

    cudaEventRecord(e->ev_p1_start[q_idx], st);
    cudaStreamWaitEvent(e->dma_stream, e->ev_p1_start[q_idx], 0);
    mflash_wait_phase1_dma_kernel<<<1, 1, 0, e->dma_stream>>>(
        q_idx, e->d_mode, e->d_spec_layer_seq, e->d_doorbells, e->d_cur_spec_mc, e->d_timeout_flag
    );
    mflash_spec_dma_scatter_kernel<<<256, 256, 0, e->dma_stream>>>(
        q_idx, e->d_mode, e->d_cur_spec_mc, e->d_doorbells, e->d_spec_src_vslot,
        (const uint4 *)e->d_victim_pool, d_spec_stg_bank, d_spec_hbm_bank
    );
    cudaEventRecord(e->ev_p1_done[q_idx], e->dma_stream);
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
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    cudaStream_t st = (cudaStream_t)(uintptr_t)stream_raw;
    mflash_post_and_ring_doorbell_kernel<<<1, 256, 0, st>>>(
        q_idx, required_mode, e->use_la_flag, bs, k_stride,
        (const int32_t *)(uintptr_t)d_blk_ids_ptr,
        (const int32_t *)(uintptr_t)d_req_slots_ptr,
        (const int32_t *)(uintptr_t)d_seq_lens_ptr,
        e->d_mode, e->d_layer_seq, e->d_doorbells, e->d_layer_blk_ids,
        e->d_page_table, e->d_req_base_blk, e->d_flush_pending, e->d_layer_bypass
    );
}

void mflash_cg_finish_and_pack_v4(
    void *handle,
    int q_idx,
    int bs,
    int stride,
    int spec_fork_enabled,
    uint64_t d_k_new_fp8_ptr,
    uint64_t d_v_new_fp8_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t d_seq_lens_ptr,
    uint64_t d_packed_k_bf16_ptr,
    uint64_t d_packed_v_bf16_ptr,
    uint64_t d_valid_counts_ptr,
    uint64_t stream_raw
) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
    cudaStream_t st = (cudaStream_t)(uintptr_t)stream_raw;
    int bank = q_idx & 1;
    const uint4 *d_st_bank = (const uint4 *)(e->d_staging + (size_t)bank * (size_t)MAX_MISS_PER_LAYER * BLOCK_BYTES);
    const uint4 *d_spec_hbm_bank = e->d_spec_hbm
        ? (const uint4 *)(e->d_spec_hbm + (size_t)bank * (size_t)SPEC_HBM_SLOTS_PER_BANK * BLOCK_BYTES)
        : nullptr;
    int spec_active = (spec_fork_enabled != 0 && e->use_la_flag != 0 && e->d_spec_hbm != nullptr) ? 1 : 0;

    mflash_wait_ready_kernel<<<bs, 256, 0, st>>>(
        q_idx, bs, spec_active, e->d_mode, e->d_layer_seq, e->d_doorbells,
        e->d_wait_ns, e->d_steps, e->d_timeout_flag,
        e->d_cur_miss_count, e->d_cur_valid_counts,
        e->d_cur_miss_dst, e->d_cur_miss_src, e->d_cur_resolved_slots,
        e->d_layer_blk_ids, e->d_page_table, e->d_victim_table, e->d_spec_slot, e->d_req_base_blk,
        (const int32_t *)(uintptr_t)d_req_slots_ptr,
        (const int32_t *)(uintptr_t)d_seq_lens_ptr,
        e->d_m5_stats, e->d_flush_pending, e->d_layer_bypass, e->d_m4_bypass_stats
    );

    if (spec_active != 0) {
        cudaStreamWaitEvent(st, e->ev_p1_done[q_idx], 0);
    }

    mflash_scatter_mapped_4k_kernel<<<1024, 256, 0, st>>>(
        e->d_mode, e->d_cur_miss_count, e->d_cur_miss_dst, e->d_cur_miss_src,
        d_st_bank, (const uint4 *)e->d_victim_pool, d_spec_hbm_bank, (uint4 *)e->d_hbm_pool
    );

    dim3 grid((unsigned)bs, (unsigned)(TOPK_BLKS + 1), 1U);
    mflash_pack_trtllm_kv_kernel<<<grid, 256, 0, st>>>(
        q_idx, stride, e->d_mode, e->d_layer_seq, e->d_doorbells,
        e->d_cur_valid_counts, e->d_cur_resolved_slots,
        e->d_hbm_pool, e->d_victim_pool, (const uint8_t *)d_spec_hbm_bank, (const uint8_t *)d_st_bank, e->d_tail_kv,
        e->d_page_table, e->d_req_base_blk,
        e->d_decode_free_head, e->d_decode_free_pool,
        (const uint8_t *)(uintptr_t)d_k_new_fp8_ptr,
        (const uint8_t *)(uintptr_t)d_v_new_fp8_ptr,
        (const int32_t *)(uintptr_t)d_req_slots_ptr,
        (const int32_t *)(uintptr_t)d_seq_lens_ptr,
        (uint16_t *)(uintptr_t)d_packed_k_bf16_ptr,
        (uint16_t *)(uintptr_t)d_packed_v_bf16_ptr,
        (int32_t *)(uintptr_t)d_valid_counts_ptr,
        e->d_flush_pending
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
    mflash_cg_finish_and_pack_v4(
        handle, q_idx, bs, stride, 0,
        d_k_new_fp8_ptr, d_v_new_fp8_ptr, d_req_slots_ptr, d_seq_lens_ptr,
        d_packed_k_bf16_ptr, d_packed_v_bf16_ptr, d_valid_counts_ptr, stream_raw
    );
}

int mflash_cg_save_session(void *handle, int32_t r_slot, const char *meta_path) {
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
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
        if (nblks > 0) fwrite(lba_layer + base, sizeof(uint32_t), (size_t)nblks, fp);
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
    MFlashCGEngineV3 *e = (MFlashCGEngineV3 *)handle;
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
        for (int32_t bid = 0; bid < nblks; ++bid) {
            uint32_t lba = lba_layer[base + bid];
            if (lba < e->num_ssd_blocks) {
                e->h_lba_to_lidx[lba] = base + bid;
                e->h_lba_to_qidx[lba] = (uint8_t)q;
            }
        }
    }
    e->req_prefill_blks[r_slot] = nblks;
    e->ssd_cursor = ssd_cursor;
    fclose(fp);
    return nblks;
}

} // extern "C"
