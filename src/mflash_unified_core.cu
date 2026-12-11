// Unified 3-Tier Exclusive KV Cache Engine (HBM FP8 ∩ NUMA-0 Pinned DRAM = empty + Contiguous LBA NVMe)
// Supports PROFILE_EXACT (SEL_EXACT_TWOPASS + FMT_FP8_4K), PROFILE_APPROX_FP8 (SEL_LOOKAHEAD_SINGLE + FMT_FP8_4K),
// and PROFILE_APPROX_INT4 (SEL_LOOKAHEAD_SINGLE + FMT_SYM_INT4_2K) over a single frozen C ABI (src/mflash_unified.h).

#include "mflash_unified.h"
#include "unified/dram_eviction_policy.hpp"
#include "unified/int4_sector_pairer.hpp"
#include "unified/pt_delta_builder.hpp"
#include "unified/uva_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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
#include <cmath>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#define CPU_PAUSE() _mm_pause()
#else
#define CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#endif

using namespace mflash_unified;

// ======================== Syscall & io_uring Helpers ========================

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

constexpr int U_URING_DEPTH = 1024;
constexpr int U_FLUSH_RING_CAP = 32768;
constexpr int U_MAX_IO_WORKERS = 8;

// Global FP8->BF16 LUT cache so mflash_u_set_fp8_lut works before or after mflash_u_create.
static uint16_t g_fp8_lut_host[256]{};
static std::atomic<uint64_t> g_fp8_lut_gen{0ULL};

// ======================== Device Low-Level Primitives ========================

__device__ __forceinline__ uint64_t u_ld_volatile_sys_u64(const volatile uint64_t *ptr) {
    uint64_t val;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint32_t u_ld_volatile_sys_u32(const volatile uint32_t *ptr) {
    uint32_t val;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void u_st_volatile_sys_u64(volatile uint64_t *ptr, uint64_t val) {
    asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t u_read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// ======================== Phase 1 (L-3 Speculative) CUDA Kernels ========================

__global__ void unified_p1_clear_kernel(
    int q_idx,
    uint32_t max_logical_blks,
    uint32_t spec_slots_per_bank,
    const int32_t *__restrict__ d_mode,
    uint32_t *__restrict__ d_p1_dram_cnt,
    uint32_t *__restrict__ d_p1_ssd_cnt,
    uint32_t *__restrict__ d_p1_woke_cpu,
    uint32_t *__restrict__ d_cur_spec_mc,
    const int32_t *__restrict__ d_spec_prev_lidx,
    int32_t *__restrict__ d_spec_slot
) {
    if (*d_mode != ROUTE_TRITIER_SPILL) return;
    if (d_spec_slot != nullptr && d_spec_prev_lidx != nullptr && d_cur_spec_mc != nullptr) {
        uint32_t prev = d_cur_spec_mc[q_idx];
        if (prev > spec_slots_per_bank) prev = spec_slots_per_bank;
        int32_t *sl = d_spec_slot + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
        const int32_t *pl = d_spec_prev_lidx + static_cast<size_t>(q_idx) * static_cast<size_t>(spec_slots_per_bank);
        for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < prev; i += blockDim.x) {
            const int32_t lidx = pl[i];
            if (lidx >= 0 && static_cast<uint32_t>(lidx) < max_logical_blks) sl[lidx] = -1;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        d_p1_dram_cnt[q_idx] = 0U;
        d_p1_ssd_cnt[q_idx] = 0U;
        d_p1_woke_cpu[q_idx] = 0U;
        if (d_cur_spec_mc) d_cur_spec_mc[q_idx] = 0U;
    }
}

__global__ void unified_p1_select_and_route_kernel(
    int q_idx,
    int bs,
    int k_stride,
    int logits_stride,
    uint32_t max_logical_blks,
    uint32_t spec_slots_per_bank,
    uint32_t dram_slots_per_layer,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ d_k_pre,
    const float *__restrict__ d_spec_bonus_scale,
    const int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ req_slots,
    const float *__restrict__ logits,
    const int32_t *__restrict__ blk_ids,
    const int32_t *__restrict__ comp_lens,
    const int32_t *__restrict__ seq_lens,
    uint32_t *__restrict__ d_dram_touched_bits,
    int32_t *__restrict__ d_spec_slot,
    int32_t *__restrict__ d_spec_prev_lidx,
    uint32_t *__restrict__ d_cur_spec_mc,
    uint32_t *__restrict__ d_p1_dram_cnt,
    uint32_t *__restrict__ d_p1_ssd_cnt,
    UnifiedDramWorkItem *__restrict__ d_p1_dram_worklist,
    UnifiedLayerDoorbell *__restrict__ d_doorbells
) {
    if (*d_mode != ROUTE_TRITIER_SPILL) return;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= bs) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..511

    int k_pre = *d_k_pre;
    if (k_pre < 1) k_pre = 1;
    if (k_pre > MFLASH_U_TOPK_BLKS) k_pre = MFLASH_U_TOPK_BLKS;

    const int32_t bid = (tid < k_stride) ? blk_ids[static_cast<size_t>(b) * static_cast<size_t>(k_stride) + tid] : -1;
    UnifiedLayerDoorbell *db = &d_doorbells[q_idx];

    __shared__ float s_val[MFLASH_U_TOPK_BLKS];
    __shared__ int32_t s_id[MFLASH_U_TOPK_BLKS];
    __shared__ float s_boost[MFLASH_U_TOPK_BLKS];
    __shared__ float s_ssd_cutoff;

    const int r_slot = req_slots[b];
    const int32_t base = (r_slot > 0 && r_slot < MFLASH_U_MAX_BS) ? d_req_base_blk[r_slot] : -1;
    const int slen = (seq_lens != nullptr) ? seq_lens[b] : 0;
    const int max_hist_blk = (slen > 4) ? ((slen - 1) >> 2) : 0;
    const int clen = (comp_lens != nullptr) ? comp_lens[b] : max_hist_blk;

    const bool has_dram = (dram_slots_per_layer > 0U);
    const int32_t *pt_layer = d_page_table + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);

    int32_t chosen_bid = -1;
    bool ssd_ok = false;

    if (logits != nullptr && comp_lens != nullptr && logits_stride > 0) {
        const float *row = logits + static_cast<size_t>(b) * static_cast<size_t>(logits_stride);
        float v = -1e30f;
        if (bid >= 0 && bid < clen) {
            const float raw = row[bid];
            if (raw == raw) v = raw;
        }
        float ssd_bonus = *d_spec_bonus_scale;
        if (ssd_bonus < 0.0f) {
            ssd_bonus = (bs <= 8) ? 0.0f : (-ssd_bonus);
        }
        const bool compute_ssd_mask = has_dram && (ssd_bonus > 0.0f) && (clen > MFLASH_U_TOPK_BLKS);
        if (compute_ssd_mask) {
            s_val[tid] = (v > -1e10f && v < 1e20f) ? v : 0.0f;
            __syncthreads();
            for (int st = 256; st > 0; st >>= 1) {
                if (tid < st) s_val[tid] += s_val[tid + st];
                __syncthreads();
            }
            const float top_mean = fmaxf(s_val[0] / static_cast<float>(MFLASH_U_TOPK_BLKS), 0.1f);
            bool is_res = false;
            if (base >= 0 && bid >= 0 && bid < clen) {
                const int32_t lidx = base + bid;
                if (lidx >= 0 && static_cast<uint32_t>(lidx) < max_logical_blks) {
                    is_res = (pt_layer[lidx] >= 0);
                }
            }
            const float boost_v = (is_res && v > -1e10f) ? (v + ssd_bonus * 0.65f * top_mean) : v;
            s_boost[tid] = boost_v;
            __syncthreads();
            for (int k = 2; k <= MFLASH_U_TOPK_BLKS; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const bool want_desc = ((tid & k) == 0);
                        const float vi = s_boost[tid];
                        const float vj = s_boost[ixj];
                        if (want_desc ? (vi < vj) : (vi > vj)) {
                            s_boost[tid] = vj;
                            s_boost[ixj] = vi;
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0) s_ssd_cutoff = s_boost[k_pre - 1];
            __syncthreads();
        } else if (tid == 0) {
            s_ssd_cutoff = -1e30f;
        }
        __syncthreads();

        if (k_pre >= MFLASH_U_TOPK_BLKS && !compute_ssd_mask) {
            chosen_bid = bid;
            ssd_ok = (bid >= 0);
        } else {
            s_val[tid] = v;
            s_id[tid] = bid;
            __syncthreads();
            for (int k = 2; k <= MFLASH_U_TOPK_BLKS; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const bool want_desc = ((tid & k) == 0);
                        const float vi = s_val[tid];
                        const float vj = s_val[ixj];
                        if (want_desc ? (vi < vj) : (vi > vj)) {
                            s_val[tid] = vj;
                            s_val[ixj] = vi;
                            const int32_t idi = s_id[tid];
                            s_id[tid] = s_id[ixj];
                            s_id[ixj] = idi;
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid < k_pre && s_id[tid] >= 0) {
                chosen_bid = s_id[tid];
                ssd_ok = (!compute_ssd_mask || s_val[tid] >= s_ssd_cutoff);
            }
        }
    } else {
        if (tid < k_pre && bid >= 0) {
            chosen_bid = bid;
            ssd_ok = true;
        }
    }

    int32_t out_spec_bid = -1;
    if (tid < k_pre && chosen_bid >= 0 && chosen_bid < max_hist_blk && base >= 0) {
        const int32_t lidx = base + chosen_bid;
        if (lidx >= 0 && static_cast<uint32_t>(lidx) < max_logical_blks) {
            const int32_t pte = pt_layer[lidx];
            if (pte >= 0) {
                if ((pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0) {
                    const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
                    const uint32_t layer_vbase = static_cast<uint32_t>(q_idx) * dram_slots_per_layer;
                    if (d_dram_touched_bits != nullptr && gslot >= layer_vbase && gslot < layer_vbase + dram_slots_per_layer) {
                        const uint32_t touched_words = (dram_slots_per_layer + 31U) >> 5;
                        unified_touch_bitmap_set_dev(
                            d_dram_touched_bits + static_cast<size_t>(q_idx) * static_cast<size_t>(touched_words),
                            gslot - layer_vbase
                        );
                    }
                    if (d_spec_slot != nullptr && d_p1_dram_worklist != nullptr) {
                        int32_t *sl = d_spec_slot + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
                        if (atomicCAS(&sl[lidx], -1, -2) == -1) {
                            const uint32_t s = atomicAdd(&d_p1_dram_cnt[q_idx], 1U);
                            if (s < spec_slots_per_bank) {
                                sl[lidx] = static_cast<int32_t>(s);
                                atomicMax(&d_cur_spec_mc[q_idx], s + 1U);
                                d_spec_prev_lidx[static_cast<size_t>(q_idx) * static_cast<size_t>(spec_slots_per_bank) + s] = lidx;
                                d_p1_dram_worklist[static_cast<size_t>(q_idx) * static_cast<size_t>(spec_slots_per_bank) + s] =
                                    UnifiedDramWorkItem{static_cast<uint16_t>(b), 0U, gslot, lidx, s};
                            } else {
                                sl[lidx] = -1;
                            }
                        }
                    }
                }
            } else if (ssd_ok) {
                out_spec_bid = chosen_bid | MFLASH_U_SPEC_BID_SSD_OK_BIT;
                atomicAdd(&d_p1_ssd_cnt[q_idx], 1U);
            }
        }
    }
    db->spec_blk_ids[static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS + static_cast<size_t>(tid)] = out_spec_bid;
}

__global__ void unified_p1_ring_doorbell_kernel(
    int q_idx,
    int bs,
    uint32_t spec_slots_per_bank,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ d_k_pre,
    uint32_t *__restrict__ d_p1_dram_cnt,
    const uint32_t *__restrict__ d_p1_ssd_cnt,
    uint32_t *__restrict__ d_p1_woke_cpu,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    uint64_t *__restrict__ d_spec_layer_seq,
    UnifiedLayerDoorbell *__restrict__ d_doorbells
) {
    if (*d_mode != ROUTE_TRITIER_SPILL) return;
    if (threadIdx.x == 0 && d_p1_dram_cnt[q_idx] > spec_slots_per_bank) {
        d_p1_dram_cnt[q_idx] = spec_slots_per_bank;
    }
    if (d_p1_ssd_cnt[q_idx] == 0U) {
        if (threadIdx.x == 0) d_p1_woke_cpu[q_idx] = 0U;
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    UnifiedLayerDoorbell *db = &d_doorbells[q_idx];
    if (tid == 0) {
        int kp = *d_k_pre;
        if (kp < 1) kp = 1;
        if (kp > MFLASH_U_TOPK_BLKS) kp = MFLASH_U_TOPK_BLKS;
        uint32_t dram_used = d_p1_dram_cnt[q_idx];
        if (dram_used > spec_slots_per_bank) dram_used = spec_slots_per_bank;
        db->spec_batch_size = static_cast<uint32_t>(bs);
        db->spec_k_pre = static_cast<uint32_t>(kp);
        db->spec_pad[0] = dram_used; // base slot offset in d_spec_hbm_bank for CPU-prefetched NVMe blocks
        d_p1_woke_cpu[q_idx] = 1U;
    }
    if (tid < bs) {
        db->spec_req_slots[tid] = req_slots[tid];
        db->spec_seq_lens[tid] = seq_lens[tid];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint64_t ns = d_spec_layer_seq[q_idx] + 1ULL;
        d_spec_layer_seq[q_idx] = ns;
        u_st_volatile_sys_u64(&db->spec_posted_seq, ns);
    }
}

__global__ void unified_p1_wait_cpu_kernel(
    int q_idx,
    uint32_t spec_slots_per_bank,
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_p1_woke_cpu,
    const uint64_t *__restrict__ d_spec_layer_seq,
    const UnifiedLayerDoorbell *__restrict__ d_doorbells,
    uint32_t *__restrict__ d_cur_spec_mc,
    uint32_t *__restrict__ d_timeout_flag
) {
    if (threadIdx.x != 0) return;
    if (*d_mode != ROUTE_TRITIER_SPILL) return;
    if (d_p1_woke_cpu[q_idx] == 0U) return;

    const UnifiedLayerDoorbell *db = &d_doorbells[q_idx];
    const uint64_t target = d_spec_layer_seq[q_idx];
    const volatile uint64_t *ready_ptr = &db->spec_ready_seq;
    const uint64_t t0 = u_read_globaltimer_ns();
    constexpr uint64_t kMaxNs = 20000000000ULL;
    while (u_ld_volatile_sys_u64(ready_ptr) < target) {
        if (u_read_globaltimer_ns() - t0 > kMaxNs) {
            *d_timeout_flag = 1U;
            return;
        }
    }
    __threadfence_system();
    uint32_t ssd_cnt = u_ld_volatile_sys_u32(&db->spec_miss_count);
    uint32_t dram_base = db->spec_pad[0];
    uint32_t tot = dram_base + ssd_cnt;
    if (tot > spec_slots_per_bank) tot = spec_slots_per_bank;
    d_cur_spec_mc[q_idx] = tot;
}

__global__ void unified_p1_scatter_staging_kernel(
    int q_idx,
    uint32_t spec_slots_per_bank,
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_p1_woke_cpu,
    const uint32_t *__restrict__ d_cur_spec_mc,
    const UnifiedLayerDoorbell *__restrict__ d_doorbells,
    const uint4 *__restrict__ d_spec_staging_bank,
    uint4 *__restrict__ d_spec_hbm_bank
) {
    if (*d_mode != ROUTE_TRITIER_SPILL || d_p1_woke_cpu[q_idx] == 0U) return;
    const UnifiedLayerDoorbell *db = &d_doorbells[q_idx];
    const uint32_t dram_base = db->spec_pad[0];
    uint32_t tot = d_cur_spec_mc[q_idx];
    if (tot > spec_slots_per_bank) tot = spec_slots_per_bank;
    if (tot <= dram_base || d_spec_staging_bank == nullptr || d_spec_hbm_bank == nullptr) return;
    const uint32_t ssd_mc = tot - dram_base;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t gstride = static_cast<uint32_t>(gridDim.x);

    __shared__ uint32_t s_tag0;
    __shared__ uint32_t s_tag1;
    uint32_t idx = static_cast<uint32_t>(blockIdx.x);
    for (; idx + gstride < ssd_mc; idx += 2U * gstride) {
        if (tid == 0) {
            s_tag0 = db->spec_miss_src[idx];
            s_tag1 = db->spec_miss_src[idx + gstride];
        }
        __syncthreads();
        const uint4 v0 = d_spec_staging_bank[static_cast<size_t>(s_tag0 & MFLASH_U_SRC_TAG_MASK) * 256ULL + tid];
        const uint4 v1 = d_spec_staging_bank[static_cast<size_t>(s_tag1 & MFLASH_U_SRC_TAG_MASK) * 256ULL + tid];
        d_spec_hbm_bank[static_cast<size_t>(dram_base + idx) * 256ULL + tid] = v0;
        d_spec_hbm_bank[static_cast<size_t>(dram_base + idx + gstride) * 256ULL + tid] = v1;
        __syncthreads();
    }
    if (idx < ssd_mc) {
        if (tid == 0) s_tag0 = db->spec_miss_src[idx];
        __syncthreads();
        const uint4 v0 = d_spec_staging_bank[static_cast<size_t>(s_tag0 & MFLASH_U_SRC_TAG_MASK) * 256ULL + tid];
        d_spec_hbm_bank[static_cast<size_t>(dram_base + idx) * 256ULL + tid] = v0;
    }
}

// ======================== Phase 2 / Unified Decode Kernels ========================

__global__ void unified_reset_layer_work_kernel(
    int q_idx,
    uint32_t *__restrict__ d_dram_work_count,
    uint32_t *__restrict__ d_nvme_miss_count,
    uint32_t *__restrict__ d_tmp_hbm_cnt,
    uint32_t *__restrict__ d_tmp_dram_cnt,
    uint32_t *__restrict__ d_tmp_spec_cnt
) {
    *d_dram_work_count = 0U;
    *d_nvme_miss_count = 0U;
    d_tmp_hbm_cnt[q_idx] = 0U;
    d_tmp_dram_cnt[q_idx] = 0U;
    d_tmp_spec_cnt[q_idx] = 0U;
}

__global__ void unified_classify_and_route_kernel(
    int q_idx,
    int bs,
    int k_stride,
    int sel_mode,
    uint32_t max_logical_blks,
    uint32_t dram_slots_per_layer,
    uint32_t total_la_hbm_slots,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ blk_ids,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_spec_slot,
    int32_t *__restrict__ d_layer_blk_ids,
    uint32_t *__restrict__ d_dram_touched_bits,
    uint32_t *__restrict__ d_cur_valid_counts,
    uint32_t *__restrict__ d_cur_resolved_slots,
    int32_t *__restrict__ d_cur_resolved_lidxs,
    UnifiedDramWorkItem *__restrict__ d_dram_worklist,
    uint32_t *__restrict__ d_dram_work_count,
    uint32_t *__restrict__ d_nvme_miss_count,
    uint32_t *__restrict__ d_tmp_hbm_cnt,
    uint32_t *__restrict__ d_tmp_dram_cnt,
    uint32_t *__restrict__ d_tmp_spec_cnt
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= bs) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int mode = *d_mode;

    int32_t *layer_bids_dst = d_layer_blk_ids + (static_cast<size_t>(q_idx) * MFLASH_U_MAX_BS + static_cast<size_t>(b)) * MFLASH_U_TOPK_BLKS;
    const int32_t *bids_src = blk_ids + static_cast<size_t>(b) * static_cast<size_t>(k_stride);

    const int32_t bid0 = (tid < k_stride) ? bids_src[tid] : -1;
    const int32_t bid1 = (tid + 256 < k_stride) ? bids_src[tid + 256] : -1;
    layer_bids_dst[tid] = bid0;
    layer_bids_dst[tid + 256] = bid1;

    if (mode == ROUTE_IDLE) {
        if (tid == 0) d_cur_valid_counts[b] = 0U;
        return;
    }

    const int r_slot = req_slots[b];
    const int slen = seq_lens[b];
    if (r_slot <= 0 || r_slot >= MFLASH_U_MAX_BS || slen < 4) {
        if (tid == 0) d_cur_valid_counts[b] = 0U;
        return;
    }
    const int32_t base = d_req_base_blk[r_slot];
    if (base < 0) {
        if (tid == 0) d_cur_valid_counts[b] = 0U;
        return;
    }

    const int max_hist_blk = (slen - 1) >> 2;
    const int completed_tail_blk = ((slen & 3) == 0) ? max_hist_blk : -1;
    const int32_t *pt_layer = d_page_table + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
    const int32_t *sp_layer = (sel_mode == SEL_EXACT_TWOPASS && d_spec_slot != nullptr)
        ? (d_spec_slot + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks))
        : nullptr;

    const uint32_t layer_vbase = static_cast<uint32_t>(q_idx) * dram_slots_per_layer;
    const uint32_t touched_words = (dram_slots_per_layer + 31U) >> 5;
    uint32_t *tbits_layer = (d_dram_touched_bits != nullptr && touched_words > 0U)
        ? (d_dram_touched_bits + static_cast<size_t>(q_idx) * static_cast<size_t>(touched_words))
        : nullptr;

    auto resolve_one = [&](int32_t bid, uint32_t &out_slot, int32_t &out_lidx, uint8_t &kind) {
        // kind: 0=invalid, 1=hbm/tail, 2=spec_hbm, 3=dram, 4=nvme_miss
        out_slot = 0xFFFFFFFFU;
        out_lidx = -1;
        kind = 0;
        if (bid < 0) return;
        if (bid < max_hist_blk) {
            const int32_t lidx = base + bid;
            if (lidx >= 0 && static_cast<uint32_t>(lidx) < max_logical_blks) {
                out_lidx = lidx;
                const int32_t pte = pt_layer[lidx];
                if (pte >= 0) {
                    if ((pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0) {
                        const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
                        out_slot = MFLASH_U_SRC_TAG_DRAM_BIT | gslot;
                        kind = 3;
                        if (tbits_layer != nullptr && gslot >= layer_vbase && gslot < layer_vbase + dram_slots_per_layer) {
                            unified_touch_bitmap_set_dev(tbits_layer, gslot - layer_vbase);
                        }
                    } else {
                        out_slot = static_cast<uint32_t>(pte);
                        kind = 1;
                    }
                } else if (sp_layer != nullptr) {
                    const int32_t sp = sp_layer[lidx];
                    if (sp >= 0) {
                        out_slot = MFLASH_U_SRC_TAG_SPEC_HBM_BIT | static_cast<uint32_t>(sp);
                        kind = 2;
                    } else {
                        kind = 4;
                    }
                } else {
                    kind = 4;
                }
            }
        } else if (bid == completed_tail_blk) {
            out_slot = MFLASH_U_TAIL_COMPLETED_SLOT;
            kind = 1;
        }
    };

    uint32_t r0 = 0xFFFFFFFFU, r1 = 0xFFFFFFFFU;
    int32_t l0 = -1, l1 = -1;
    uint8_t k0 = 0, k1 = 0;
    resolve_one(bid0, r0, l0, k0);
    resolve_one(bid1, r1, l1, k1);

    const bool v0 = (k0 != 0);
    const bool v1 = (k1 != 0);
    const bool dm0 = (k0 == 3);
    const bool dm1 = (k1 == 3);

    __shared__ uint16_t s_v0[8], s_v1[8], s_d0[8], s_d1[8];
    __shared__ uint32_t s_dram_base;
    __shared__ uint32_t s_hbm_tot, s_spec_tot, s_nvme_tot;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t below = (lane == 0) ? 0U : ((1U << lane) - 1U);

    const uint32_t mv0 = __ballot_sync(0xFFFFFFFFU, v0), mv1 = __ballot_sync(0xFFFFFFFFU, v1);
    const uint32_t md0 = __ballot_sync(0xFFFFFFFFU, dm0), md1 = __ballot_sync(0xFFFFFFFFU, dm1);
    const int wv0 = __popc(mv0 & below), wv1 = __popc(mv1 & below);
    const int wd0 = __popc(md0 & below), wd1 = __popc(md1 & below);

    const uint32_t mh = __ballot_sync(0xFFFFFFFFU, k0 == 1) , mh1 = __ballot_sync(0xFFFFFFFFU, k1 == 1);
    const uint32_t ms = __ballot_sync(0xFFFFFFFFU, k0 == 2) , ms1 = __ballot_sync(0xFFFFFFFFU, k1 == 2);
    const uint32_t mn = __ballot_sync(0xFFFFFFFFU, k0 == 4) , mn1 = __ballot_sync(0xFFFFFFFFU, k1 == 4);

    if (tid == 0) { s_hbm_tot = 0; s_spec_tot = 0; s_nvme_tot = 0; }
    if (lane == 31) {
        s_v0[warp] = static_cast<uint16_t>(__popc(mv0));
        s_v1[warp] = static_cast<uint16_t>(__popc(mv1));
        s_d0[warp] = static_cast<uint16_t>(__popc(md0));
        s_d1[warp] = static_cast<uint16_t>(__popc(md1));
    }
    __syncthreads();

    if (lane == 0) {
        const uint32_t ch = static_cast<uint32_t>(__popc(mh) + __popc(mh1));
        const uint32_t cs = static_cast<uint32_t>(__popc(ms) + __popc(ms1));
        const uint32_t cn = static_cast<uint32_t>(__popc(mn) + __popc(mn1));
        if (ch) atomicAdd(&s_hbm_tot, ch);
        if (cs) atomicAdd(&s_spec_tot, cs);
        if (cn) atomicAdd(&s_nvme_tot, cn);
    }
    __syncthreads();

    if (tid == 0) {
        uint16_t av = 0, ad = 0;
        for (int w = 0; w < 8; ++w) { uint16_t t = s_v0[w]; s_v0[w] = av; av += t; }
        for (int w = 0; w < 8; ++w) { uint16_t t = s_v1[w]; s_v1[w] = av; av += t; }
        for (int w = 0; w < 8; ++w) { uint16_t t = s_d0[w]; s_d0[w] = ad; ad += t; }
        for (int w = 0; w < 8; ++w) { uint16_t t = s_d1[w]; s_d1[w] = ad; ad += t; }
        d_cur_valid_counts[b] = static_cast<uint32_t>(av);
        s_dram_base = (ad > 0) ? atomicAdd(d_dram_work_count, static_cast<uint32_t>(ad)) : 0U;
        if (s_nvme_tot > 0U) atomicAdd(d_nvme_miss_count, s_nvme_tot);
        if (s_hbm_tot > 0U) atomicAdd(&d_tmp_hbm_cnt[q_idx], s_hbm_tot);
        if (ad > 0) atomicAdd(&d_tmp_dram_cnt[q_idx], static_cast<uint32_t>(ad));
        if (s_spec_tot > 0U) atomicAdd(&d_tmp_spec_cnt[q_idx], s_spec_tot);
    }
    __syncthreads();

    if (v0) {
        const uint32_t p0 = static_cast<uint32_t>(s_v0[warp]) + static_cast<uint32_t>(wv0);
        const size_t idx0 = static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS + p0;
        uint32_t out_r0 = r0;
        if (dm0) {
            const uint32_t wi = s_dram_base + static_cast<uint32_t>(s_d0[warp]) + static_cast<uint32_t>(wd0);
            const uint32_t dst_spec = (wi < total_la_hbm_slots) ? wi : 0xFFFFFFFFU;
            if (dst_spec != 0xFFFFFFFFU) {
                out_r0 = MFLASH_U_SRC_TAG_SPEC_HBM_BIT | dst_spec;
            }
            d_dram_worklist[wi] = UnifiedDramWorkItem{
                static_cast<uint16_t>(b),
                static_cast<uint16_t>(p0),
                r0 & MFLASH_U_PTE_SLOT_MASK,
                l0,
                dst_spec
            };
        }
        d_cur_resolved_slots[idx0] = out_r0;
        d_cur_resolved_lidxs[idx0] = l0;
    }
    if (v1) {
        const uint32_t p1 = static_cast<uint32_t>(s_v1[warp]) + static_cast<uint32_t>(wd1 * 0 + wv1);
        const size_t idx1 = static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS + p1;
        uint32_t out_r1 = r1;
        if (dm1) {
            const uint32_t wi = s_dram_base + static_cast<uint32_t>(s_d1[warp]) + static_cast<uint32_t>(wd1);
            const uint32_t dst_spec = (wi < total_la_hbm_slots) ? wi : 0xFFFFFFFFU;
            if (dst_spec != 0xFFFFFFFFU) {
                out_r1 = MFLASH_U_SRC_TAG_SPEC_HBM_BIT | dst_spec;
            }
            d_dram_worklist[wi] = UnifiedDramWorkItem{
                static_cast<uint16_t>(b),
                static_cast<uint16_t>(p1),
                r1 & MFLASH_U_PTE_SLOT_MASK,
                l1,
                dst_spec
            };
        }
        d_cur_resolved_slots[idx1] = out_r1;
        d_cur_resolved_lidxs[idx1] = l1;
    }
}

__global__ void unified_ring_doorbell_and_flush_bitmap_kernel(
    int q_idx,
    int bs,
    uint32_t touched_words,
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_nvme_miss_count,
    const uint32_t *__restrict__ d_flush_pending,
    const uint32_t *__restrict__ d_p1_woke_cpu,
    uint32_t *__restrict__ d_dram_touched_bits_layer,
    uint32_t *__restrict__ h_dram_touched_bits_layer,
    const int32_t *__restrict__ d_layer_blk_ids,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    uint64_t *__restrict__ d_layer_seq,
    UnifiedLayerDoorbell *__restrict__ d_doorbells,
    uint32_t *__restrict__ d_layer_bypass,
    uint32_t *__restrict__ d_layer_was_dirty,
    const uint32_t *__restrict__ d_tmp_hbm_cnt,
    const uint32_t *__restrict__ d_tmp_dram_cnt,
    const uint32_t *__restrict__ d_tmp_spec_cnt,
    uint64_t *__restrict__ d_stat_hbm_hits,
    uint64_t *__restrict__ d_stat_dram_hits,
    uint64_t *__restrict__ d_stat_spec_hits,
    uint64_t *__restrict__ d_stat_gpu_bypass_steps
) {
    const int mode = *d_mode;
    if (mode == ROUTE_IDLE) return;
    const int tid = static_cast<int>(threadIdx.x);
    UnifiedLayerDoorbell *db = &d_doorbells[q_idx];

    if ((mode == ROUTE_HBM_ONLY || mode == ROUTE_DIRECT_UVA) &&
        (d_flush_pending == nullptr || d_flush_pending[q_idx] == 0U)) {
        if (tid == 0) {
            d_layer_bypass[q_idx] = 1U;
            d_layer_was_dirty[q_idx] = 0U;
            d_stat_hbm_hits[q_idx] += static_cast<uint64_t>(d_tmp_hbm_cnt[q_idx]);
            d_stat_dram_hits[q_idx] += static_cast<uint64_t>(d_tmp_dram_cnt[q_idx]);
            d_stat_spec_hits[q_idx] += static_cast<uint64_t>(d_tmp_spec_cnt[q_idx]);
            d_stat_gpu_bypass_steps[q_idx] += 1ULL;
        }
        return;
    }

    __shared__ uint32_t s_need_cpu;
    if (tid == 0) {
        const uint32_t dirty = u_ld_volatile_sys_u32(&db->host_pt_dirty);
        d_layer_was_dirty[q_idx] = (dirty != 0U) ? 1U : 0U;
        const bool need = (*d_nvme_miss_count > 0U) || (dirty != 0U) ||
                          (d_flush_pending != nullptr && d_flush_pending[q_idx] != 0U) ||
                          (d_p1_woke_cpu != nullptr && d_p1_woke_cpu[q_idx] != 0U);
        s_need_cpu = need ? 1U : 0U;
    }
    __syncthreads();

    if (s_need_cpu == 0U) {
        if (tid == 0) {
            d_layer_bypass[q_idx] = 1U;
            d_stat_hbm_hits[q_idx] += static_cast<uint64_t>(d_tmp_hbm_cnt[q_idx]);
            d_stat_dram_hits[q_idx] += static_cast<uint64_t>(d_tmp_dram_cnt[q_idx]);
            d_stat_spec_hits[q_idx] += static_cast<uint64_t>(d_tmp_spec_cnt[q_idx]);
            d_stat_gpu_bypass_steps[q_idx] += 1ULL;
        }
        return;
    }

    if (tid == 0) d_layer_bypass[q_idx] = 0U;

    // Cooperative 256-thread GPU L2 Touch Bitmap flush (only on Doorbell wakeup)
    if (d_dram_touched_bits_layer != nullptr && h_dram_touched_bits_layer != nullptr && touched_words > 0U) {
        for (uint32_t w = static_cast<uint32_t>(tid); w < touched_words; w += blockDim.x) {
            const uint32_t val = d_dram_touched_bits_layer[w];
            h_dram_touched_bits_layer[w] = (val != 0U) ? atomicExch(&d_dram_touched_bits_layer[w], 0U) : 0U;
        }
    }

    if (tid == 0) {
        d_layer_seq[q_idx] += 1ULL;
        db->batch_size = static_cast<uint32_t>(bs);
        db->touched_words = touched_words;
        db->touched_dirty_flag = (touched_words > 0U && d_dram_touched_bits_layer != nullptr) ? 1U : 0U;
    }
    if (tid < bs) {
        db->req_slots[tid] = req_slots[tid];
        db->seq_lens[tid] = seq_lens[tid];
    }
    for (int b = 0; b < bs; ++b) {
        int32_t *db_dst = &db->blk_ids[static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS];
        const int32_t *src = d_layer_blk_ids + (static_cast<size_t>(q_idx) * MFLASH_U_MAX_BS + static_cast<size_t>(b)) * MFLASH_U_TOPK_BLKS;
        for (int j = tid; j < MFLASH_U_TOPK_BLKS; j += 256) {
            db_dst[j] = src[j];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        u_st_volatile_sys_u64(&db->posted_seq, d_layer_seq[q_idx]);
    }
}

__global__ void unified_wait_and_patch_pt_kernel(
    int q_idx,
    int bs,
    uint32_t max_logical_blks,
    int is_la_fp8_staged,
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_layer_bypass,
    const uint32_t *__restrict__ d_layer_was_dirty,
    const uint64_t *__restrict__ d_layer_seq,
    UnifiedLayerDoorbell *__restrict__ d_doorbells,
    uint64_t *__restrict__ d_wait_ns,
    uint64_t *__restrict__ d_steps,
    uint32_t *__restrict__ d_timeout_flag,
    uint32_t *__restrict__ d_cur_miss_count,
    uint32_t *__restrict__ d_cur_valid_counts,
    uint32_t *__restrict__ d_cur_miss_dst,
    uint32_t *__restrict__ d_cur_miss_src,
    uint32_t *__restrict__ d_cur_resolved_slots,
    int32_t *__restrict__ d_page_table,
    uint32_t *__restrict__ d_flush_pending
) {
    if (*d_mode == ROUTE_IDLE) return;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= bs) return;
    const int tid = static_cast<int>(threadIdx.x);

    if (d_layer_bypass[q_idx] != 0U) {
        if (b == 0 && tid == 0) {
            *d_cur_miss_count = 0U;
            d_steps[q_idx] += 1ULL;
        }
        return;
    }

    UnifiedLayerDoorbell *db = &d_doorbells[q_idx];
    __shared__ uint32_t s_mc;
    __shared__ uint32_t s_timed_out;
    if (tid == 0) {
        s_timed_out = 0U;
        const uint64_t target = d_layer_seq[q_idx];
        const volatile uint64_t *ready_ptr = &db->ready_seq;
        const uint64_t t0 = u_read_globaltimer_ns();
        constexpr uint64_t kMaxNs = 20000000000ULL;
        while (u_ld_volatile_sys_u64(ready_ptr) < target) {
            if (u_read_globaltimer_ns() - t0 > kMaxNs) {
                *d_timeout_flag = 1U;
                db->timeout_flag = 1U;
                s_timed_out = 1U;
                break;
            }
        }
        if (s_timed_out == 0U) {
            const uint64_t t1 = u_read_globaltimer_ns();
            __threadfence_system();
            const uint32_t mc_val = u_ld_volatile_sys_u32(&db->miss_count);
            s_mc = mc_val;
            if (b == 0) {
                d_wait_ns[q_idx] += (t1 - t0);
                d_steps[q_idx] += 1ULL;
                *d_cur_miss_count = mc_val;
                if (d_flush_pending) d_flush_pending[q_idx] = 0U;
            }
        } else {
            s_mc = 0U;
        }
    }
    __syncthreads();
    if (s_timed_out != 0U) {
        if (b == 0 && tid == 0) *d_cur_miss_count = 0U;
        if (tid == 0) d_cur_valid_counts[b] = 0U;
        return;
    }

    const uint32_t cnt_b = db->valid_blk_counts[b];
    if (tid == 0) d_cur_valid_counts[b] = cnt_b;
    const bool preserve_spec = (is_la_fp8_staged != 0) && (d_layer_was_dirty != nullptr && d_layer_was_dirty[q_idx] == 0U);
    for (uint32_t j = static_cast<uint32_t>(tid); j < cnt_b; j += 256U) {
        const size_t idx = static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS + j;
        const uint32_t cur = d_cur_resolved_slots[idx];
        const bool is_staged_spec = (cur != 0xFFFFFFFFU) && (cur != MFLASH_U_TAIL_COMPLETED_SLOT) &&
                                    ((cur & MFLASH_U_SRC_TAG_SPEC_HBM_BIT) != 0U);
        if (!preserve_spec || !is_staged_spec) {
            d_cur_resolved_slots[idx] = db->resolved_slots[idx];
        }
    }

    const uint32_t mc = s_mc;
    const uint32_t gtid = static_cast<uint32_t>(b) * 256U + static_cast<uint32_t>(tid);
    const uint32_t gstride = static_cast<uint32_t>(bs) * 256U;
    for (uint32_t i = gtid; i < mc; i += gstride) {
        d_cur_miss_dst[i] = db->miss_dst_slots[i];
        d_cur_miss_src[i] = db->miss_src_tags[i];
    }

    if (b == 0) {
        const uint32_t pcnt = db->pt_delta_count;
        int32_t *pt_layer = d_page_table + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
        for (uint32_t i = static_cast<uint32_t>(tid); i < pcnt; i += 256U) {
            const PtDelta d = db->pt_deltas[i];
            if (d.lidx >= 0 && static_cast<uint32_t>(d.lidx) < max_logical_blks) {
                pt_layer[d.lidx] = d.new_pte;
            }
        }
    }
}

__global__ void unified_scatter_to_hbm_kernel(
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_timeout_flag,
    const uint32_t *__restrict__ d_cur_miss_count,
    const uint32_t *__restrict__ d_cur_miss_dst,
    const uint32_t *__restrict__ d_cur_miss_src,
    const uint4 *__restrict__ d_staging_bank,
    const uint4 *__restrict__ d_dram_pool,
    const uint4 *__restrict__ d_spec_hbm_bank,
    uint4 *__restrict__ d_hbm_pool
) {
    if (*d_mode == ROUTE_IDLE || (d_timeout_flag != nullptr && *d_timeout_flag != 0U)) return;
    const uint32_t mc = *d_cur_miss_count;
    if (mc == 0U) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t gstride = static_cast<uint32_t>(gridDim.x);
    uint32_t blk = static_cast<uint32_t>(blockIdx.x);

    auto get_src = [&](uint32_t tag) -> const uint4 * {
        if ((tag & MFLASH_U_SRC_TAG_DRAM_BIT) && d_dram_pool != nullptr) {
            return d_dram_pool + static_cast<size_t>(tag & MFLASH_U_SRC_TAG_MASK) * 256ULL;
        }
        if ((tag & MFLASH_U_SRC_TAG_SPEC_HBM_BIT) && d_spec_hbm_bank != nullptr) {
            return d_spec_hbm_bank + static_cast<size_t>(tag & MFLASH_U_SRC_TAG_MASK) * 256ULL;
        }
        return d_staging_bank + static_cast<size_t>(tag & MFLASH_U_SRC_TAG_MASK) * 256ULL;
    };

    for (; blk + gstride < mc; blk += 2U * gstride) {
        const uint32_t blk1 = blk + gstride;
        const uint32_t dst0 = d_cur_miss_dst[blk];
        const uint32_t dst1 = d_cur_miss_dst[blk1];
        const uint32_t tag0 = d_cur_miss_src[blk];
        const uint32_t tag1 = d_cur_miss_src[blk1];
        const uint4 v0 = (dst0 != 0xFFFFFFFFU) ? get_src(tag0)[tid] : uint4{};
        const uint4 v1 = (dst1 != 0xFFFFFFFFU) ? get_src(tag1)[tid] : uint4{};
        if (dst0 != 0xFFFFFFFFU) d_hbm_pool[static_cast<size_t>(dst0) * 256ULL + tid] = v0;
        if (dst1 != 0xFFFFFFFFU) d_hbm_pool[static_cast<size_t>(dst1) * 256ULL + tid] = v1;
    }
    if (blk < mc) {
        const uint32_t dst0 = d_cur_miss_dst[blk];
        if (dst0 != 0xFFFFFFFFU) {
            const uint32_t tag0 = d_cur_miss_src[blk];
            d_hbm_pool[static_cast<size_t>(dst0) * 256ULL + tid] = get_src(tag0)[tid];
        }
    }
}

__global__ void unified_filter_uva_work_if_dirty_kernel(
    int q_idx,
    const uint32_t *__restrict__ d_layer_was_dirty,
    uint32_t *__restrict__ d_dram_work_count
) {
    if (d_layer_was_dirty[q_idx] != 0U) {
        *d_dram_work_count = 0U;
    }
}

template <int32_t Fmt>
__global__ void unified_pack_and_tail_kernel(
    int q_idx,
    int stride,
    uint32_t max_logical_blks,
    uint32_t decode_free_per_layer,
    const int32_t *__restrict__ d_mode,
    const uint16_t *__restrict__ d_fp8_lut,
    const uint32_t *__restrict__ d_layer_was_dirty,
    UnifiedLayerDoorbell *__restrict__ d_doorbells,
    const uint32_t *__restrict__ d_cur_valid_counts,
    const uint32_t *__restrict__ d_cur_resolved_slots,
    const int32_t *__restrict__ d_cur_resolved_lidxs,
    uint8_t *__restrict__ d_hbm_pool,
    const uint8_t *__restrict__ d_dram_pool,
    const uint8_t *__restrict__ d_spec_hbm_bank,
    const uint8_t *__restrict__ d_staging_bank,
    __half *__restrict__ d_logical_scales,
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

    const int tid = static_cast<int>(threadIdx.x);
    s_lut[tid] = d_fp8_lut[tid];

    const int b = static_cast<int>(blockIdx.x);
    const int blk_idx = static_cast<int>(blockIdx.y);
    const int mode = *d_mode;

    if (mode == ROUTE_IDLE) {
        if (blk_idx == 0) {
            if (tid == 0) valid_counts[b] = 1;
            const size_t base = static_cast<size_t>(b) * static_cast<size_t>(stride) * 512ULL;
            for (int e = tid; e < 512; e += 256) {
                packed_k_bf16[base + e] = 0;
                packed_v_bf16[base + e] = 0;
            }
        }
        return;
    }

    const uint32_t cnt_b = d_cur_valid_counts[b];

    if (blk_idx < MFLASH_U_TOPK_BLKS) {
        if (static_cast<uint32_t>(blk_idx) >= cnt_b) return;
        const size_t item_idx = static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS + static_cast<size_t>(blk_idx);
        const uint32_t slot = d_cur_resolved_slots[item_idx];
        if (slot == 0xFFFFFFFFU) return;

        // When previous step had no post-doorbell dirty PT, s_uva handles all DRAM hits asynchronously.
        const bool handle_dram_here = (d_layer_was_dirty[q_idx] != 0U);
        if (slot != MFLASH_U_TAIL_COMPLETED_SLOT && (slot & MFLASH_U_SRC_TAG_DRAM_BIT) != 0U && !handle_dram_here) return;

        __syncthreads();

        // Sym-INT4 2K dequantization path (for STAGING or fallback DRAM when was_dirty != 0)
        if constexpr (Fmt == FMT_SYM_INT4_2K) {
            if (slot != MFLASH_U_TAIL_COMPLETED_SLOT && ((slot & MFLASH_U_SRC_TAG_DRAM_BIT) != 0U || (slot & MFLASH_U_SRC_TAG_STAGING_BIT) != 0U)) {
                const uint32_t off_2k = slot & MFLASH_U_SRC_TAG_MASK;
                const uint8_t *src_2k = ((slot & MFLASH_U_SRC_TAG_DRAM_BIT) != 0U)
                    ? (d_dram_pool + static_cast<size_t>(off_2k) * MFLASH_U_INT4_BLOCK_BYTES)
                    : (d_staging_bank + static_cast<size_t>(off_2k) * MFLASH_U_INT4_BLOCK_BYTES);
                const int32_t lidx = d_cur_resolved_lidxs[item_idx];
                __shared__ float s_sc[16];
                if (tid < 128) {
                    reinterpret_cast<uint4 *>(s_blk)[tid] = reinterpret_cast<const uint4 *>(src_2k)[tid];
                }
                if (tid < 16 && lidx >= 0) {
                    const size_t sc_idx =
                        (static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks) + static_cast<size_t>(lidx)) *
                            MFLASH_U_INT4_SCALES_PER_BLK +
                        static_cast<size_t>(tid);
                    s_sc[tid] = __half2float(d_logical_scales[sc_idx]);
                }
                __syncthreads();

                const int v = tid >> 4;
                const int g = tid & 15;
                const int t = v >> 2;
                const int is_v = (v >> 1) & 1;
                const int h = v & 1;
                const float sc = s_sc[v];
                const int q_byte_off = tid * 8;
                uint16_t bf_out[16];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t p = s_blk[q_byte_off + j];
                    const int lo = static_cast<int>(p & 0xFU) - 8;
                    const int hi = static_cast<int>((p >> 4) & 0xFU) - 8;
                    __nv_bfloat16 b0 = __float2bfloat16_rn(static_cast<float>(lo) * sc);
                    __nv_bfloat16 b1 = __float2bfloat16_rn(static_cast<float>(hi) * sc);
                    bf_out[j * 2 + 0] = *reinterpret_cast<uint16_t *>(&b0);
                    bf_out[j * 2 + 1] = *reinterpret_cast<uint16_t *>(&b1);
                }
                const size_t hd_off = static_cast<size_t>(h) * 256ULL + static_cast<size_t>(g) * 16ULL;
                uint16_t *dst_ptr = (is_v == 0 ? packed_k_bf16 : packed_v_bf16) +
                    (static_cast<size_t>(b) * static_cast<size_t>(stride) +
                     static_cast<size_t>(blk_idx) * 4ULL + static_cast<size_t>(t)) * 512ULL +
                    hd_off;
                uint4 u0, u1;
                memcpy(&u0, &bf_out[0], 16);
                memcpy(&u1, &bf_out[8], 16);
                reinterpret_cast<uint4 *>(dst_ptr)[0] = u0;
                reinterpret_cast<uint4 *>(dst_ptr)[1] = u1;
                return;
            }
        }

        if (slot == MFLASH_U_TAIL_COMPLETED_SLOT) {
            const int r_slot = req_slots[b];
            const uint8_t *tail_blk = d_tail_kv + (static_cast<size_t>(r_slot) * MFLASH_U_NUM_QSA_LAYERS + static_cast<size_t>(q_idx)) * 4096ULL;
            for (int e = tid; e < 3072; e += 256) {
                s_blk[e] = tail_blk[e];
            }
            const uint8_t *kn = k_new_fp8 + static_cast<size_t>(b) * 512ULL;
            const uint8_t *vn = v_new_fp8 + static_cast<size_t>(b) * 512ULL;
            for (int e = tid; e < 512; e += 256) {
                s_blk[3072 + e] = kn[e];
                s_blk[3584 + e] = vn[e];
            }
        } else if ((slot & MFLASH_U_SRC_TAG_DRAM_BIT) != 0U) {
            const uint4 *src = reinterpret_cast<const uint4 *>(
                d_dram_pool + static_cast<size_t>(slot & MFLASH_U_SRC_TAG_MASK) * 4096ULL);
            reinterpret_cast<uint4 *>(s_blk)[tid] = src[tid];
        } else if ((slot & MFLASH_U_SRC_TAG_SPEC_HBM_BIT) != 0U) {
            const uint4 *src = reinterpret_cast<const uint4 *>(
                d_spec_hbm_bank + static_cast<size_t>(slot & MFLASH_U_SRC_TAG_MASK) * 4096ULL);
            reinterpret_cast<uint4 *>(s_blk)[tid] = src[tid];
        } else if ((slot & MFLASH_U_SRC_TAG_STAGING_BIT) != 0U) {
            const uint4 *src = reinterpret_cast<const uint4 *>(
                d_staging_bank + static_cast<size_t>(slot & MFLASH_U_SRC_TAG_MASK) * 4096ULL);
            reinterpret_cast<uint4 *>(s_blk)[tid] = src[tid];
        } else {
            const uint4 *src = reinterpret_cast<const uint4 *>(
                d_hbm_pool + static_cast<size_t>(slot) * 4096ULL);
            reinterpret_cast<uint4 *>(s_blk)[tid] = src[tid];
        }
        __syncthreads();

        const size_t row_base = (static_cast<size_t>(b) * static_cast<size_t>(stride) + static_cast<size_t>(blk_idx) * 4ULL) * 512ULL;
        for (int x = tid; x < 2048; x += 256) {
            const int t = x >> 9;
            const int hd = x & 511;
            const uint8_t kf = s_blk[t * 1024 + hd];
            const uint8_t vf = s_blk[t * 1024 + 512 + hd];
            const size_t out_idx = row_base + static_cast<size_t>(t) * 512ULL + static_cast<size_t>(hd);
            packed_k_bf16[out_idx] = s_lut[kf];
            packed_v_bf16[out_idx] = s_lut[vf];
        }
        return;
    }

    // blk_idx == MFLASH_U_TOPK_BLKS: Tail KV append + 4-token block completion
    const int r_slot = req_slots[b];
    const int slen = seq_lens[b];
    if (r_slot <= 0 || r_slot >= MFLASH_U_MAX_BS || slen <= 0) {
        if (tid == 0) valid_counts[b] = 1;
        const size_t base = static_cast<size_t>(b) * static_cast<size_t>(stride) * 512ULL;
        for (int e = tid; e < 512; e += 256) {
            packed_k_bf16[base + e] = 0;
            packed_v_bf16[base + e] = 0;
        }
        return;
    }

    const int pos = slen - 1;
    const int tail_idx = pos & 3;
    const int tail_cnt = (tail_idx == 3) ? 0 : (tail_idx + 1);
    uint8_t *tail_blk = d_tail_kv + (static_cast<size_t>(r_slot) * MFLASH_U_NUM_QSA_LAYERS + static_cast<size_t>(q_idx)) * 4096ULL;

    const uint8_t *kn = k_new_fp8 + static_cast<size_t>(b) * 512ULL;
    const uint8_t *vn = v_new_fp8 + static_cast<size_t>(b) * 512ULL;
    for (int e = tid; e < 512; e += 256) {
        tail_blk[tail_idx * 1024 + e] = kn[e];
        tail_blk[tail_idx * 1024 + 512 + e] = vn[e];
    }
    __syncthreads();
    reinterpret_cast<uint4 *>(s_blk)[tid] = reinterpret_cast<const uint4 *>(tail_blk)[tid];
    __syncthreads();

    if (tail_cnt > 0) {
        const size_t tail_out_base = (static_cast<size_t>(b) * static_cast<size_t>(stride) + static_cast<size_t>(cnt_b) * 4ULL) * 512ULL;
        const int total_tail_elems = tail_cnt * 512;
        for (int x = tid; x < total_tail_elems; x += 256) {
            const int t = x >> 9;
            const int hd = x & 511;
            const uint8_t kf = s_blk[t * 1024 + hd];
            const uint8_t vf = s_blk[t * 1024 + 512 + hd];
            const size_t out_idx = tail_out_base + static_cast<size_t>(t) * 512ULL + static_cast<size_t>(hd);
            packed_k_bf16[out_idx] = s_lut[kf];
            packed_v_bf16[out_idx] = s_lut[vf];
        }
    }

    if (tid == 0) {
        valid_counts[b] = static_cast<int32_t>(cnt_b * 4U + static_cast<uint32_t>(tail_cnt));
    }

    if (tail_idx == 3) {
        const int32_t lidx = d_req_base_blk[r_slot] + (pos >> 2);
        if constexpr (Fmt == FMT_SYM_INT4_2K) {
            if (d_logical_scales != nullptr && lidx >= 0 && static_cast<uint32_t>(lidx) < max_logical_blks) {
                uint8_t tmp_q[8];
                __half *sc_dst = d_logical_scales +
                    (static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks) + static_cast<size_t>(lidx)) *
                        MFLASH_U_INT4_SCALES_PER_BLK;
                const int v = tid >> 4;
                const int g = tid & 15;
                const int t = v >> 2;
                const int is_v = (v >> 1) & 1;
                const int h = v & 1;
                const size_t blk_base = static_cast<size_t>(t) * 1024ULL + static_cast<size_t>(is_v) * 512ULL +
                                        static_cast<size_t>(h) * 256ULL + static_cast<size_t>(g) * 16ULL;
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    uint16_t bf_bits = s_lut[s_blk[blk_base + static_cast<size_t>(i)]];
                    __nv_bfloat16 bf = *reinterpret_cast<__nv_bfloat16 *>(&bf_bits);
                    amax = fmaxf(amax, fabsf(__bfloat162float(bf)));
                }
                for (int mask = 8; mask > 0; mask >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, mask, 16));
                }
                const float sc = fmaxf(amax / 7.0f, 1e-8f);
                const __half h_sc = __float2half_rn(sc);
                if (g == 0) sc_dst[v] = h_sc;
                (void)tmp_q;
            }
        }

        if (mode == ROUTE_HBM_ONLY || mode == ROUTE_DIRECT_UVA) {
            __shared__ uint32_t s_new_slot;
            if (tid == 0) {
                const uint32_t fidx = atomicAdd(&d_decode_free_head[q_idx], 1U);
                s_new_slot = (fidx < decode_free_per_layer)
                    ? d_decode_free_pool[static_cast<size_t>(q_idx) * MFLASH_U_MAX_DECODE_FREE + fidx]
                    : 0xFFFFFFFFU;
            }
            __syncthreads();
            if (s_new_slot != 0xFFFFFFFFU) {
                reinterpret_cast<uint4 *>(d_hbm_pool + static_cast<size_t>(s_new_slot) * 4096ULL)[tid] =
                    reinterpret_cast<const uint4 *>(s_blk)[tid];
                if (tid == 0 && lidx >= 0 && static_cast<uint32_t>(lidx) < max_logical_blks) {
                    d_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks) + static_cast<size_t>(lidx)] =
                        static_cast<int32_t>(s_new_slot);
                }
                return;
            }
        }

        // ROUTE_TRITIER_SPILL (or decode_free_pool overflow fallback): send 4 KiB FP8 to CPU Doorbell flush ring
        UnifiedLayerDoorbell *db = &d_doorbells[q_idx];
        reinterpret_cast<uint4 *>(db->flush_data[b])[tid] = reinterpret_cast<const uint4 *>(s_blk)[tid];
        __syncthreads();
        if (tid == 0) {
            db->flush_req_slots[b] = r_slot;
            db->flush_blk_idx[b] = pos >> 2;
            if (d_flush_pending) d_flush_pending[q_idx] = 1U;
            __threadfence_system();
            const uint64_t cur = u_ld_volatile_sys_u64(&db->slot_flush_seq[b]);
            u_st_volatile_sys_u64(&db->slot_flush_seq[b], cur + 1ULL);
        }
    }
}

__global__ void unified_timestamp_kernel(
    int q_idx,
    int is_after,
    const int32_t *__restrict__ d_mode,
    uint64_t *__restrict__ d_t0_ns,
    uint64_t *__restrict__ d_wait_ns
) {
    if (*d_mode == ROUTE_IDLE) return;
    const uint64_t now = u_read_globaltimer_ns();
    if (!is_after) {
        d_t0_ns[q_idx] = now;
    } else {
        d_wait_ns[q_idx] += (now - d_t0_ns[q_idx]);
    }
}

// ======================== Prefill & HBM-Warming Conversion Kernels ========================

__global__ void unified_fp8_blks_to_bf16_kernel(
    uint32_t n_blks,
    const uint16_t *__restrict__ d_fp8_lut,
    const uint8_t *__restrict__ src_fp8,
    uint16_t *__restrict__ dst_bf16
) {
    const uint32_t b = blockIdx.x;
    if (b >= n_blks) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ uint16_t s_lut[256];
    __shared__ uint8_t s_blk[4096];
    s_lut[tid] = d_fp8_lut[tid];
    reinterpret_cast<uint4 *>(s_blk)[tid] =
        reinterpret_cast<const uint4 *>(src_fp8 + static_cast<size_t>(b) * 4096ULL)[tid];
    __syncthreads();

    // src layout: [4, 2, 2, 256] -> dst layout: [4, 2, 256] K then [4, 2, 256] V?
    // Wait: let's match unified_int4_blks_to_bf16_kernel and triflash_3t_prefill_read_selected_kernel:
    // Output [n_blks, 4, 2, 512] BF16 or [n_blks, 2, 4, 512]?
    // In triflash_3t_prefill_read_selected_kernel (L821):
    // v = 0..15 (t = v>>2, is_v = (v>>1)&1, h = v&1), dst = out_bf16 + i*4096 + v*256 + g*16 -> [n_blks, 4, 2, 2, 256] BF16!
    const size_t dst_base = static_cast<size_t>(b) * 4096ULL;
    for (int i = tid; i < 4096; i += 256) {
        dst_bf16[dst_base + static_cast<size_t>(i)] = s_lut[s_blk[i]];
    }
}

__global__ void unified_int4_blks_to_bf16_kernel(
    int q_idx,
    uint32_t n_blks,
    uint32_t max_logical_blks,
    const int32_t *__restrict__ d_lidxs,
    const uint8_t *__restrict__ src_int4_2k,
    const __half *__restrict__ d_logical_scales,
    uint16_t *__restrict__ dst_bf16
) {
    const uint32_t i = blockIdx.x;
    if (i >= n_blks) return;
    const int32_t lidx = d_lidxs[i];
    if (lidx < 0 || static_cast<uint32_t>(lidx) >= max_logical_blks) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ uint8_t s_q[2048];
    __shared__ float s_sc[16];
    if (tid < 128) {
        reinterpret_cast<uint4 *>(s_q)[tid] =
            reinterpret_cast<const uint4 *>(src_int4_2k + static_cast<size_t>(i) * MFLASH_U_INT4_BLOCK_BYTES)[tid];
    }
    if (tid < 16) {
        const size_t sc_idx =
            (static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks) + static_cast<size_t>(lidx)) *
                MFLASH_U_INT4_SCALES_PER_BLK +
            static_cast<size_t>(tid);
        s_sc[tid] = __half2float(d_logical_scales[sc_idx]);
    }
    __syncthreads();

    const int v = tid >> 4;
    const int g = tid & 15;
    const float sc = s_sc[v];
    const int q_byte_off = tid * 8;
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
    uint16_t *dst = dst_bf16 + static_cast<size_t>(i) * 4096ULL + static_cast<size_t>(v) * 256ULL + static_cast<size_t>(g) * 16ULL;
    uint4 u0, u1;
    memcpy(&u0, &bf_out[0], 16);
    memcpy(&u1, &bf_out[8], 16);
    reinterpret_cast<uint4 *>(dst)[0] = u0;
    reinterpret_cast<uint4 *>(dst)[1] = u1;
}

__global__ void unified_int4_to_hbm_fp8_kernel(
    int q_idx,
    uint32_t n_blks,
    uint32_t max_logical_blks,
    const int32_t *__restrict__ d_lidxs,
    const uint32_t *__restrict__ d_hbm_slots,
    const uint8_t *__restrict__ src_int4_2k,
    const __half *__restrict__ d_logical_scales,
    uint8_t *__restrict__ d_hbm_pool
) {
    const uint32_t i = blockIdx.x;
    if (i >= n_blks) return;
    const int32_t lidx = d_lidxs[i];
    if (lidx < 0 || static_cast<uint32_t>(lidx) >= max_logical_blks) return;
    const uint32_t hslot = d_hbm_slots[i];
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ uint8_t s_q[2048];
    __shared__ float s_sc[16];
    if (tid < 128) {
        reinterpret_cast<uint4 *>(s_q)[tid] =
            reinterpret_cast<const uint4 *>(src_int4_2k + static_cast<size_t>(i) * MFLASH_U_INT4_BLOCK_BYTES)[tid];
    }
    if (tid < 16) {
        const size_t sc_idx =
            (static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks) + static_cast<size_t>(lidx)) *
                MFLASH_U_INT4_SCALES_PER_BLK +
            static_cast<size_t>(tid);
        s_sc[tid] = __half2float(d_logical_scales[sc_idx]);
    }
    __syncthreads();

    const int v = tid >> 4;
    const int g = tid & 15;
    const int t = v >> 2;
    const int is_v = (v >> 1) & 1;
    const int h = v & 1;
    const float sc = s_sc[v];
    const int q_byte_off = tid * 8;
    uint8_t fp8_out[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t p = s_q[q_byte_off + j];
        const int lo = static_cast<int>(p & 0xFU) - 8;
        const int hi = static_cast<int>((p >> 4) & 0xFU) - 8;
        __nv_fp8_e4m3 f0(static_cast<float>(lo) * sc);
        __nv_fp8_e4m3 f1(static_cast<float>(hi) * sc);
        fp8_out[j * 2 + 0] = f0.__x;
        fp8_out[j * 2 + 1] = f1.__x;
    }
    uint8_t *dst = d_hbm_pool + static_cast<size_t>(hslot) * 4096ULL +
                   static_cast<size_t>(t) * 1024ULL + static_cast<size_t>(is_v) * 512ULL +
                   static_cast<size_t>(h) * 256ULL + static_cast<size_t>(g) * 16ULL;
    uint4 u0;
    memcpy(&u0, fp8_out, 16);
    *reinterpret_cast<uint4 *>(dst) = u0;
}

// ======================== Host-Side Helpers: CPU Quantize, NUMA, io_uring ========================

static inline float fp8_u8_to_float_host(uint8_t u) {
    uint16_t bf_bits = g_fp8_lut_host[u];
    uint32_t f32_bits = static_cast<uint32_t>(bf_bits) << 16;
    float f;
    memcpy(&f, &f32_bits, sizeof(float));
    return f;
}

static void quantize_fp8_4k_to_int4_2k_cpu(
    const uint8_t *src_fp8_4k,
    uint8_t *dst_int4_2k,
    __half *dst_scales_16
) {
    for (int v = 0; v < 16; ++v) {
        const int t = v >> 2;
        const int is_v = (v >> 1) & 1;
        const int h = v & 1;
        const size_t v_base = static_cast<size_t>(t) * 1024ULL + static_cast<size_t>(is_v) * 512ULL + static_cast<size_t>(h) * 256ULL;
        float vals[256];
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float fv = fp8_u8_to_float_host(src_fp8_4k[v_base + static_cast<size_t>(i)]);
            vals[i] = fv;
            const float af = std::fabs(fv);
            if (af > amax) amax = af;
        }
        const float sc = std::fmax(amax / 7.0f, 1e-8f);
        const __half h_sc = __float2half_rn(sc);
        const float sc_q = std::fmax(__half2float(h_sc), 1e-8f);
        const float inv_sc = 1.0f / sc_q;
        if (dst_scales_16) {
            dst_scales_16[v] = h_sc;
        }
        uint8_t *dst_v = dst_int4_2k + static_cast<size_t>(v) * 128ULL;
        for (int j = 0; j < 128; ++j) {
            int q0 = static_cast<int>(std::lrintf(vals[j * 2 + 0] * inv_sc));
            int q1 = static_cast<int>(std::lrintf(vals[j * 2 + 1] * inv_sc));
            q0 = std::max(-7, std::min(7, q0)) + 8;
            q1 = std::max(-7, std::min(7, q1)) + 8;
            dst_v[j] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }
}

struct IoSpan {
    uint32_t lba0;
    uint32_t staging_off_blks;
    uint32_t n_blks;
};

struct MissReq {
    uint32_t lba;
    uint32_t hbm_slot;
    int32_t logical_idx;
    uint32_t lba_sub; // 0 or 1 for FMT_SYM_INT4_2K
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
            p.sq_thread_cpu = static_cast<uint32_t>(sq_cpu);
            p.sq_thread_idle = 200;
            ring_fd = sys_io_uring_setup(entries, &p);
            if (ring_fd >= 0) sqpoll = true;
            else memset(&p, 0, sizeof(p));
        }
        if (ring_fd < 0 && try_sqpoll) {
            p.flags = IORING_SETUP_SQPOLL;
            p.sq_thread_idle = 200;
            ring_fd = sys_io_uring_setup(entries, &p);
            if (ring_fd >= 0) sqpoll = true;
            else memset(&p, 0, sizeof(p));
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
        sq_ptr = static_cast<uint8_t *>(mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING));
        if (sq_ptr == MAP_FAILED) return -errno;
        cq_ptr = (p.features & IORING_FEAT_SINGLE_MMAP)
            ? sq_ptr
            : static_cast<uint8_t *>(mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING));
        if (cq_ptr == MAP_FAILED) return -errno;
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe *>(mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) return -errno;
        sq_entries = p.sq_entries;
        sq_head = reinterpret_cast<uint32_t *>(sq_ptr + p.sq_off.head);
        sq_tail = reinterpret_cast<uint32_t *>(sq_ptr + p.sq_off.tail);
        sq_mask = reinterpret_cast<uint32_t *>(sq_ptr + p.sq_off.ring_mask);
        sq_flags = reinterpret_cast<uint32_t *>(sq_ptr + p.sq_off.flags);
        sq_array = reinterpret_cast<uint32_t *>(sq_ptr + p.sq_off.array);
        cq_head = reinterpret_cast<uint32_t *>(cq_ptr + p.cq_off.head);
        cq_tail = reinterpret_cast<uint32_t *>(cq_ptr + p.cq_off.tail);
        cq_mask = reinterpret_cast<uint32_t *>(cq_ptr + p.cq_off.ring_mask);
        cqes = reinterpret_cast<struct io_uring_cqe *>(cq_ptr + p.cq_off.cqes);

        // Anti-Regression Invariant #4: register ONLY h_staging and h_spec_staging (never dram_pool)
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
        if (n_spans == 0 || ssd_fd < 0) return 0;
        const uint32_t qd = (sq_entries < 256U) ? sq_entries : 256U;
        uint32_t sub = 0, done = 0, inflight = 0;
        const uint32_t mask = *sq_mask;
        const uint32_t c_mask = *cq_mask;

        while (done < n_spans) {
            uint32_t tail = *sq_tail;
            uint32_t added = 0;
            while (inflight < qd && sub < n_spans) {
                const IoSpan &sp = spans[sub++];
                const uint32_t idx = tail & mask;
                struct io_uring_sqe *sqe = &sqes[idx];
                memset(sqe, 0, sizeof(*sqe));
                sqe->opcode = (fixed_buf && use_fixed_buf) ? IORING_OP_READ_FIXED : IORING_OP_READ;
                if (fixed_file) {
                    sqe->flags = IOSQE_FIXED_FILE;
                    sqe->fd = 0;
                } else {
                    sqe->fd = ssd_fd;
                }
                sqe->off = static_cast<uint64_t>(sp.lba0) * static_cast<uint64_t>(MFLASH_U_SECTOR_BYTES);
                sqe->addr = reinterpret_cast<uint64_t>(buf_base + static_cast<size_t>(sp.staging_off_blks) * MFLASH_U_SECTOR_BYTES);
                sqe->len = sp.n_blks * MFLASH_U_SECTOR_BYTES;
                sqe->buf_index = buf_idx;
                sqe->user_data = static_cast<uint64_t>(sp.n_blks) * MFLASH_U_SECTOR_BYTES;
                sq_array[idx] = idx;
                ++tail;
                ++inflight;
                ++added;
            }
            if (sqpoll) {
                if (added > 0) __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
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
                    if (cqe->res <= 0 || static_cast<uint64_t>(cqe->res) != cqe->user_data) {
                        fprintf(stderr, "mflash_unified sqpoll cqe err res=%d expect=%llu\n",
                                cqe->res, static_cast<unsigned long long>(cqe->user_data));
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
                const uint32_t min_wait = (sub >= n_spans) ? inflight : std::min(inflight, 32U);
                const int ret = sys_io_uring_enter(ring_fd, added, min_wait, IORING_ENTER_GETEVENTS);
                if (ret < 0) return -errno;

                uint32_t head = *cq_head;
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t ctail = *cq_tail;
                while (head != ctail) {
                    struct io_uring_cqe *cqe = &cqes[head & c_mask];
                    if (cqe->res <= 0 || static_cast<uint64_t>(cqe->res) != cqe->user_data) {
                        fprintf(stderr, "mflash_unified cqe err res=%d expect=%llu\n",
                                cqe->res, static_cast<unsigned long long>(cqe->user_data));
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
        sqes = nullptr;
        cq_ptr = nullptr;
        sq_ptr = nullptr;
        ring_fd = -1;
    }
};

struct alignas(8) HbmSlotMeta {
    int32_t logical_idx = -1;
    uint32_t batch_pin_seq = 0U;
    uint64_t min_evict_step = 0ULL; // 4-step pin protection for INT4 dangling even half
    uint8_t freq = 0U;
    uint8_t pinned = 0U;
    uint8_t pad[2]{};
};

struct FlushJob {
    uint32_t lba;
    uint32_t seq;
    alignas(4096) uint8_t data[MFLASH_U_SECTOR_BYTES];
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

struct MFlashUnifiedEngine {
    UnifiedConfig cfg{};
    UnifiedProfile profile = PROFILE_EXACT;
    SelectionMode sel_mode = SEL_EXACT_TWOPASS;
    PayloadFmt payload_fmt = FMT_FP8_4K;
    IndexFmt index_fmt = IDX_FP8_320B;
    EvictionPolicy dram_policy = EVICT_2BIT_CLOCK;

    uint32_t num_qsa_layers = MFLASH_U_NUM_QSA_LAYERS;
    uint32_t max_bs = MFLASH_U_MAX_BS;
    uint32_t max_logical_blks = MFLASH_U_DEFAULT_MAX_LOGICAL_BLKS;
    uint32_t hbm_slots_total = 0U;
    uint32_t hbm_slots_per_layer = 0U;
    uint32_t spec_hbm_slots_per_bank = 0U;
    uint32_t decode_free_per_layer = MFLASH_U_MAX_DECODE_FREE;
    uint32_t uva_ctas = 256U;
    uint32_t io_workers = U_MAX_IO_WORKERS;

    int ssd_fd = -1;
    int flush_fd = -1;
    uint64_t num_ssd_sectors = 0ULL;
    uint64_t ssd_cursor = 0ULL;

    uint8_t *d_hbm_pool = nullptr;
    uint8_t *d_tail_kv = nullptr;
    uint16_t *d_fp8_lut = nullptr;
    uint64_t lut_gen = 0ULL;

    // Tier-1 NUMA-0 Pinned DRAM Pool + Dynamic External Touch Bitmap
    uint8_t *h_dram_pool = nullptr;
    uint8_t *d_dram_pool = nullptr;
    bool dram_pool_registered = false;
    size_t dram_pool_bytes = 0ULL;
    uint32_t dram_slot_bytes = MFLASH_U_FP8_BLOCK_BYTES;
    uint32_t dram_slots_total = 0U;
    uint32_t dram_slots_per_layer = 0U;
    uint32_t touched_words = 0U;
    uint32_t *d_dram_touched_bits = nullptr;
    uint32_t *h_dram_touched_bits = nullptr;
    uint32_t *d_host_dram_touched_bits = nullptr;

    // Sym-INT4 Scales (HBM or Pinned DRAM)
    __half *d_logical_scales = nullptr;
    __half *h_logical_scales = nullptr;
    bool scales_on_hbm = true;
    size_t scales_bytes = 0ULL;

    // Phase 1 Speculative Double Buffer + Stream/Events
    uint8_t *d_spec_hbm = nullptr;
    uint8_t *d_spec_hbm_ext[MFLASH_U_NUM_QSA_LAYERS]{};
    uint8_t *h_spec_staging = nullptr;
    uint8_t *d_spec_staging = nullptr;
    cudaStream_t s_uva = nullptr;
    cudaEvent_t ev_p1_start[MFLASH_U_NUM_QSA_LAYERS]{};
    cudaEvent_t ev_p1_done[MFLASH_U_NUM_QSA_LAYERS]{};
    cudaEvent_t ev_p2_uva_start[MFLASH_U_NUM_QSA_LAYERS]{};
    cudaEvent_t ev_p2_uva_done[MFLASH_U_NUM_QSA_LAYERS]{};

    // Pinned Doorbells & Staging (ONLY h_staging + h_spec_staging registered with io_uring!)
    UnifiedLayerDoorbell *h_doorbells = nullptr;
    UnifiedLayerDoorbell *d_doorbells = nullptr;
    uint8_t *h_staging = nullptr;
    uint8_t *d_staging = nullptr;

    // Runtime Knobs & Mode
    int32_t *d_mode = nullptr;
    int32_t *d_k_pre = nullptr;
    float *d_residency_bias = nullptr;
    float *d_spec_bonus_scale = nullptr;
    float *d_spec_bonus_pos = nullptr;
    float *d_bias_partial_sum = nullptr;
    uint32_t *d_bias_partial_cnt = nullptr;
    RouteTier active_route = ROUTE_IDLE;
    RouteTier prepared_route = ROUTE_IDLE;
    float residency_bias = 0.0f;
    float spec_bonus_scale = 0.35f;
    int32_t k_pre = MFLASH_U_TOPK_BLKS;
    uint32_t max_spec_ssd_blks = 0U;
    int32_t max_gap_p1 = 0;
    int32_t max_gap_p2 = 1;

    // Control & Telemetry Device Arrays
    uint64_t *d_layer_seq = nullptr;
    uint64_t *d_spec_layer_seq = nullptr;
    uint64_t *d_wait_ns = nullptr;
    uint64_t *d_uva_t0_ns = nullptr;
    uint64_t *d_uva_wait_ns = nullptr;
    uint64_t *d_steps = nullptr;
    uint32_t *d_timeout_flag = nullptr;
    uint64_t *d_stat_hbm_hits = nullptr;
    uint64_t *d_stat_dram_hits = nullptr;
    uint64_t *d_stat_spec_hits = nullptr;
    uint64_t *d_stat_gpu_bypass_steps = nullptr;
    uint32_t *d_tmp_hbm_cnt = nullptr;
    uint32_t *d_tmp_dram_cnt = nullptr;
    uint32_t *d_tmp_spec_cnt = nullptr;

    uint32_t *d_cur_miss_count = nullptr;
    uint32_t *d_cur_valid_counts = nullptr;
    uint32_t *d_cur_miss_dst = nullptr;
    uint32_t *d_cur_miss_src = nullptr;
    uint32_t *d_cur_resolved_slots = nullptr;
    int32_t *d_cur_resolved_lidxs = nullptr;

    UnifiedDramWorkItem *d_dram_worklist = nullptr;
    uint32_t *d_dram_work_count = nullptr;
    uint32_t *d_nvme_miss_count = nullptr;

    int32_t *d_layer_blk_ids = nullptr;
    int32_t *d_page_table = nullptr;
    int32_t *d_spec_slot = nullptr;
    int32_t *d_spec_prev_lidx = nullptr;
    uint32_t *d_cur_spec_mc = nullptr;
    uint32_t *d_p1_dram_cnt = nullptr;
    uint32_t *d_p1_ssd_cnt = nullptr;
    uint32_t *d_p1_woke_cpu = nullptr;
    UnifiedDramWorkItem *d_p1_dram_worklist = nullptr;

    uint32_t *d_layer_bypass = nullptr;
    uint32_t *d_layer_was_dirty = nullptr;
    uint32_t *d_flush_pending = nullptr;
    int32_t *d_req_base_blk = nullptr;
    uint32_t *d_decode_free_head = nullptr;
    uint32_t *d_decode_free_pool = nullptr;

    // Prefill scratch / bounce buffers
    uint8_t *h_pf_bounce = nullptr;
    size_t pf_bounce_bytes = 0ULL;
    uint8_t *d_pf_int4_scratch = nullptr;
    size_t pf_int4_scratch_bytes = 0ULL;
    uint8_t *d_pf_read_scratch = nullptr;
    size_t pf_read_scratch_bytes = 0ULL;
    int32_t *d_pf_lidxs = nullptr;
    uint32_t *d_pf_hslots = nullptr;
    size_t pf_lidx_cap = 0ULL;
    size_t pf_hslots_cap = 0ULL;

    // Host Control Plane (NO h_lba_to_lidx / h_lba_to_qidx reverse tables!)
    std::vector<int32_t> h_page_table;
    std::vector<uint32_t> h_lba_table;
    std::vector<uint8_t> h_access_cnt;
    std::vector<uint32_t> h_prefill_hotness;
    std::vector<HbmSlotMeta> hbm_meta;
    uint32_t hbm_free_cursor[MFLASH_U_NUM_QSA_LAYERS]{};
    uint32_t hbm_clock_hand[MFLASH_U_NUM_QSA_LAYERS]{};

    LayerDramPolicy dram_policies[MFLASH_U_NUM_QSA_LAYERS];
    LayerPtDeltaBuilder delta_builders[MFLASH_U_NUM_QSA_LAYERS];
    Int4SectorPairer sector_pairer;

    std::vector<int32_t> spec_slot_of_lidx;
    std::vector<int32_t> cur_spec_lidxs[MFLASH_U_NUM_QSA_LAYERS];
    std::vector<IoSpan> p1_spans_tmp[MFLASH_U_NUM_QSA_LAYERS];

    int32_t req_base_blk[MFLASH_U_MAX_BS]{};
    int32_t req_prefill_blks[MFLASH_U_MAX_BS]{};
    int32_t req_saved_blks[MFLASH_U_MAX_BS]{};
    int32_t next_logical_cursor = 0;
    uint32_t host_pin_seq = 1U;
    uint64_t hbm_step_seq[MFLASH_U_NUM_QSA_LAYERS]{};

    // 8 Parallel io_uring Workers pinned to NUMA Node 1
    UringRing rings[U_MAX_IO_WORKERS];
    pthread_t io_threads[U_MAX_IO_WORKERS]{};
    bool io_threads_started = false;
    std::atomic<bool> stop_flag{false};

    std::atomic<uint64_t> io_epoch{0ULL};
    const IoSpan *cur_spans = nullptr;
    uint32_t cur_num_spans = 0U;
    int cur_active_workers = 1;
    uint8_t *cur_buf_base = nullptr;
    uint16_t cur_buf_idx = 0U;
    bool cur_use_fixed_buf = true;
    std::atomic<uint32_t> io_workers_done{0U};
    std::atomic<int> io_worker_err{0};

    // 512 KiB Deferred Append Flush Writer Thread
    FlushJob *flush_ring = nullptr;
    std::atomic<uint64_t> flush_prod_idx{0ULL};
    std::atomic<uint64_t> flush_cons_idx{0ULL};
    std::atomic<uint32_t> flush_seq_issued{0U};
    std::atomic<uint32_t> flush_seq_done{0U};
    std::atomic<uint32_t> flush_target_seq{0U};
    std::atomic<bool> flush_force_drain{false};
    std::vector<uint32_t> lba_flush_seq;
    pthread_t flush_thread{};
    bool flush_thread_started = false;

    // Background Poller Thread
    pthread_t poller_thread{};
    bool poller_started = false;
    std::atomic<bool> io_workers_awake{false};
    std::atomic<bool> poller_idle{true};
    std::atomic<bool> reset_req{false};
    std::atomic<bool> reset_ack{false};
    std::atomic<bool> drain_mb_req{false};
    std::atomic<bool> drain_mb_ack{false};

    uint64_t last_posted_seq[MFLASH_U_NUM_QSA_LAYERS]{};
    uint64_t last_spec_posted_seq[MFLASH_U_NUM_QSA_LAYERS]{};
    uint64_t last_flush_seq[MFLASH_U_NUM_QSA_LAYERS][MFLASH_U_MAX_BS]{};
    bool phase1_done_for_step[MFLASH_U_NUM_QSA_LAYERS]{};

    std::vector<uint32_t> cur_write_alloc_slots[MFLASH_U_NUM_QSA_LAYERS];
    uint32_t cur_write_alloc_cnt[MFLASH_U_NUM_QSA_LAYERS]{};
    uint8_t *cur_write_alloc_buf[MFLASH_U_NUM_QSA_LAYERS]{};

    std::vector<MissReq> miss_reqs_tmp;
    std::vector<P1AdmitReq> p1_admit_tmp;
    std::vector<IoSpan> spans_tmp;
    std::vector<uint32_t> miss_offs_tmp;
    std::vector<SpecCand> spec_cands_tmp;
    std::vector<SpecCand> spec_chosen_tmp;
    std::vector<uint32_t> spec_by_b_cnt;
    std::vector<uint32_t> spec_by_b_off;

    // CPU-side Stats (merged with GPU bypass stats in get_stats)
    std::atomic<uint64_t> stat_cpu_hbm_hits{0ULL};
    std::atomic<uint64_t> stat_cpu_dram_hits{0ULL};
    std::atomic<uint64_t> stat_cpu_spec_hits{0ULL};
    std::atomic<uint64_t> stat_spec_ssd_misses{0ULL};
    std::atomic<uint64_t> stat_delta_ssd_misses{0ULL};
    std::atomic<uint64_t> stat_hbm_evictions{0ULL};
    std::atomic<uint64_t> stat_spans{0ULL};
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
        unsigned long nodemask = (1UL << static_cast<unsigned>(numa_node));
        syscall(__NR_mbind, ptr, bytes, 1 /*MPOL_PREFERRED*/, &nodemask, 64UL, 0U);
    }
#endif
    volatile uint8_t *p = static_cast<volatile uint8_t *>(ptr);
    for (size_t off = 0; off < bytes; off += 4096ULL) {
        p[off] = 0;
    }
    if (have_prev) sched_setaffinity(0, sizeof(cpu_set_t), &prev_set);
#else
    (void)cpu_id;
    (void)numa_node;
    if (ptr && bytes > 0) memset(ptr, 0, bytes);
#endif
}

static inline int compute_numa1_cpu(int cpu_offset) {
#if defined(__linux__)
    const long n_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    const int n_onln = (n_cpus > 0) ? static_cast<int>(n_cpus) : 1;
    if (n_onln <= 16) return cpu_offset % n_onln;

    const char *env_w = getenv("MFLASH_WORKER_ID");
    int wslot = (env_w != nullptr) ? atoi(env_w) : 0;
    if (wslot < 0) wslot = 0;

    const char *env_base = getenv("MFLASH_CPU_BASE");
    // Default to NUMA-0 free CPUs (16-31 / 80-95 on 128-CPU hosts), staying off 0-15 and 64-79.
    int cpu_base = (n_onln >= 128) ? (16 + (wslot & 1) * 8) : (16 + wslot * 8);
    if (env_base != nullptr && env_base[0] != '\0') {
        cpu_base = atoi(env_base);
    }
    if (cpu_base < 16) cpu_base = 16;
    if (n_onln >= 128 && cpu_base >= 64 && cpu_base < 80) cpu_base = 80;

    if (n_onln >= 128) {
        // NUMA node 0 free pools: primary 16..31, HT siblings 80..95
        if (cpu_base >= 16 && cpu_base < 32) {
            if (cpu_offset >= 64) {
                return 80 + ((cpu_base - 16 + (cpu_offset - 64)) % 16);
            }
            return 16 + ((cpu_base - 16 + cpu_offset) % 16);
        }
        if (cpu_base >= 80 && cpu_base < 96) {
            if (cpu_offset >= 64) {
                return 16 + ((cpu_base - 80 + (cpu_offset - 64)) % 16);
            }
            return 80 + ((cpu_base - 80 + cpu_offset) % 16);
        }
        // NUMA node 1 pools (32..63, 96..127) if explicitly requested
        if (cpu_base >= 32 && cpu_base < 64) {
            if (cpu_offset >= 64) {
                return 96 + ((cpu_base - 32 + (cpu_offset - 64)) % 32);
            }
            return 32 + ((cpu_base - 32 + cpu_offset) % 32);
        }
        if (cpu_base >= 96) {
            if (cpu_offset >= 64) {
                return 32 + ((cpu_base - 96 + (cpu_offset - 64)) % 32);
            }
            return 96 + ((cpu_base - 96 + cpu_offset) % 32);
        }
    }

    const int avail = n_onln - 16;
    const int off = (cpu_offset >= 64) ? (cpu_offset - 64) : cpu_offset;
    return 16 + ((cpu_base - 16 + off) % avail);
#else
    return cpu_offset;
#endif
}

static inline void pin_cpu_numa1(int cpu_offset) {
#if defined(__linux__)
    const int target_cpu = compute_numa1_cpu(cpu_offset);
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(target_cpu, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#else
    (void)cpu_offset;
#endif
}

static void *io_worker_loop(void *arg) {
    auto *ctx = static_cast<std::pair<MFlashUnifiedEngine *, int> *>(arg);
    MFlashUnifiedEngine *e = ctx->first;
    int wid = ctx->second;
    delete ctx;
    pin_cpu_numa1(1 + wid);

    uint64_t seen_epoch = 0ULL;
    while (!e->stop_flag.load(std::memory_order_acquire)) {
        const uint64_t ep = e->io_epoch.load(std::memory_order_acquire);
        if (ep > seen_epoch) {
            seen_epoch = ep;
            const int n_act = e->cur_active_workers;
            if (wid < n_act) {
                const uint32_t total = e->cur_num_spans;
                const uint32_t start = static_cast<uint32_t>((static_cast<uint64_t>(total) * wid) / static_cast<uint64_t>(n_act));
                const uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(total) * (wid + 1)) / static_cast<uint64_t>(n_act));
                if (end > start) {
                    const int rc = e->rings[wid].submit_and_reap_spans(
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
    MFlashUnifiedEngine *e,
    const IoSpan *spans,
    uint32_t n_spans,
    uint8_t *buf_base,
    uint16_t buf_idx = 0U,
    bool use_fixed_buf = true
) {
    if (n_spans == 0U || e->ssd_fd < 0) return 0;
    int n_act = 1;
    if (n_spans >= 16U && n_spans < 128U) n_act = std::min<int>(4, static_cast<int>(e->io_workers));
    else if (n_spans >= 128U) n_act = static_cast<int>(e->io_workers);
    if (n_act <= 1) {
        return e->rings[0].submit_and_reap_spans(e->ssd_fd, spans, n_spans, buf_base, buf_idx, use_fixed_buf);
    }

    e->cur_spans = spans;
    e->cur_num_spans = n_spans;
    e->cur_active_workers = n_act;
    e->cur_buf_base = buf_base;
    e->cur_buf_idx = buf_idx;
    e->cur_use_fixed_buf = use_fixed_buf;
    const bool prev_awake = e->io_workers_awake.exchange(true, std::memory_order_acq_rel);
    e->io_workers_done.store(0U, std::memory_order_release);
    e->io_worker_err.store(0, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    e->io_epoch.fetch_add(1ULL, std::memory_order_acq_rel);

    const uint32_t end0 = static_cast<uint32_t>(static_cast<uint64_t>(n_spans) / static_cast<uint64_t>(n_act));
    if (end0 > 0U) {
        const int rc0 = e->rings[0].submit_and_reap_spans(e->ssd_fd, spans, end0, buf_base, buf_idx, use_fixed_buf);
        if (rc0 != 0) e->io_worker_err.store(rc0, std::memory_order_release);
    }
    while (e->io_workers_done.load(std::memory_order_acquire) < static_cast<uint32_t>(n_act - 1)) {
        CPU_PAUSE();
    }
    if (!prev_awake && e->active_route != ROUTE_TRITIER_SPILL) {
        e->io_workers_awake.store(false, std::memory_order_release);
    }
    return e->io_worker_err.load(std::memory_order_acquire);
}

static void *flush_writer_loop(void *arg) {
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(arg);
    pin_cpu_numa1(10);
    void *batch_buf = nullptr;
    if (posix_memalign(&batch_buf, 4096, 128ULL * MFLASH_U_SECTOR_BYTES) != 0) {
        batch_buf = nullptr;
    }
    while (!e->stop_flag.load(std::memory_order_acquire)) {
        const uint64_t c = e->flush_cons_idx.load(std::memory_order_relaxed);
        const uint64_t p = e->flush_prod_idx.load(std::memory_order_acquire);
        const bool urgent = e->flush_force_drain.load(std::memory_order_acquire) ||
                            (e->flush_seq_done.load(std::memory_order_relaxed) < e->flush_target_seq.load(std::memory_order_acquire));
        if (c < p && ((p - c) >= 24576ULL || urgent)) {
            const FlushJob &job0 = e->flush_ring[c & (U_FLUSH_RING_CAP - 1)];
            uint32_t batch = 1U;
            if (batch_buf != nullptr) {
                while (batch < 128U && (c + static_cast<uint64_t>(batch)) < p) {
                    const FlushJob &jk = e->flush_ring[(c + static_cast<uint64_t>(batch)) & (U_FLUSH_RING_CAP - 1)];
                    if (jk.lba != job0.lba + batch) break;
                    ++batch;
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            uint32_t last_seq = job0.seq;
            if (e->flush_fd >= 0) {
                if (batch > 1U && batch_buf != nullptr) {
                    uint8_t *dst = static_cast<uint8_t *>(batch_buf);
                    for (uint32_t k = 0; k < batch; ++k) {
                        const FlushJob &jk = e->flush_ring[(c + static_cast<uint64_t>(k)) & (U_FLUSH_RING_CAP - 1)];
                        memcpy(dst + static_cast<size_t>(k) * MFLASH_U_SECTOR_BYTES, jk.data, MFLASH_U_SECTOR_BYTES);
                        last_seq = jk.seq;
                    }
                    const ssize_t expect_b = static_cast<ssize_t>(batch) * static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES);
                    const ssize_t w = pwrite(e->flush_fd, dst, static_cast<size_t>(expect_b),
                                             static_cast<off_t>(job0.lba) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                    if (w != expect_b) {
                        fprintf(stderr, "mflash_unified coalesced flush err=%ld expect=%ld errno=%d lba=%u\n",
                                w, expect_b, errno, job0.lba);
                    }
                } else {
                    const ssize_t w = pwrite(e->flush_fd, job0.data, MFLASH_U_SECTOR_BYTES,
                                             static_cast<off_t>(job0.lba) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                    if (w != static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES)) {
                        fprintf(stderr, "mflash_unified flush pwrite err=%ld errno=%d lba=%u\n", w, errno, job0.lba);
                    }
                }
            } else {
                for (uint32_t k = 0; k < batch; ++k) {
                    last_seq = e->flush_ring[(c + static_cast<uint64_t>(k)) & (U_FLUSH_RING_CAP - 1)].seq;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double, std::micro>(t1 - t0).count();
            e->stat_bg_flush_us.store(e->stat_bg_flush_us.load(std::memory_order_relaxed) + dt, std::memory_order_relaxed);
            e->flush_seq_done.store(last_seq, std::memory_order_release);
            e->flush_cons_idx.store(c + static_cast<uint64_t>(batch), std::memory_order_release);
        } else {
            usleep(e->poller_idle.load(std::memory_order_acquire) ? 2000 : 250);
        }
    }
    if (batch_buf) free(batch_buf);
    return nullptr;
}

static inline void enqueue_async_flush(MFlashUnifiedEngine *e, uint32_t lba_4k, const uint8_t *src_4k) {
    const uint64_t p = e->flush_prod_idx.load(std::memory_order_relaxed);
    while ((p - e->flush_cons_idx.load(std::memory_order_acquire)) >= static_cast<uint64_t>(U_FLUSH_RING_CAP - 1)) {
        CPU_PAUSE();
    }
    FlushJob &job = e->flush_ring[p & (U_FLUSH_RING_CAP - 1)];
    const uint32_t seq = e->flush_seq_issued.fetch_add(1U, std::memory_order_relaxed) + 1U;
    job.lba = lba_4k;
    job.seq = seq;
    memcpy(job.data, src_4k, MFLASH_U_SECTOR_BYTES);
    if (lba_4k < e->lba_flush_seq.size()) e->lba_flush_seq[lba_4k] = seq;
    e->flush_prod_idx.store(p + 1ULL, std::memory_order_release);
}

static inline void wait_flush_ticket(MFlashUnifiedEngine *e, uint32_t ticket) {
    if (ticket == 0U) return;
    if (ticket > e->flush_seq_done.load(std::memory_order_acquire)) {
        uint32_t cur_t = e->flush_target_seq.load(std::memory_order_relaxed);
        while (cur_t < ticket &&
               !e->flush_target_seq.compare_exchange_weak(cur_t, ticket, std::memory_order_release)) {}
    }
    while (e->flush_seq_done.load(std::memory_order_acquire) < ticket) {
        CPU_PAUSE();
    }
}

// ======================== HBM 2-Bit CLOCK + Strict Exclusion ========================

static uint32_t hbm_clock_alloc_slot(
    MFlashUnifiedEngine *e,
    int q_idx,
    int32_t new_lidx,
    uint32_t pin_seq,
    uint8_t init_freq,
    uint8_t init_pin,
    bool emit_delta
) {
    const uint32_t spl = e->hbm_slots_per_layer;
    if (spl == 0U) return 0xFFFFFFFFU;
    const uint32_t layer_base = static_cast<uint32_t>(q_idx) * spl;
    int32_t *pt = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    LayerPtDeltaBuilder *delta = emit_delta ? &e->delta_builders[q_idx] : nullptr;
    if (delta != nullptr && !delta->has_room(2U)) return 0xFFFFFFFFU;
    if (init_freq > 3U) init_freq = 3U;

    // Strict HBM ∩ DRAM = empty exclusion
    e->dram_policies[q_idx].remove_logical(new_lidx, pt, delta);

    if (e->hbm_free_cursor[q_idx] < spl) {
        const uint32_t local = e->hbm_free_cursor[q_idx]++;
        const uint32_t gslot = layer_base + local;
        HbmSlotMeta &m = e->hbm_meta[gslot];
        m.logical_idx = new_lidx;
        m.batch_pin_seq = pin_seq;
        m.min_evict_step = 0ULL;
        m.freq = init_freq;
        m.pinned = init_pin;
        pt[new_lidx] = static_cast<int32_t>(gslot);
        if (delta) delta->mark_dirty(new_lidx);
        return gslot;
    }

    uint32_t hand = e->hbm_clock_hand[q_idx];
    const uint32_t max_scan = spl * 4U;
    const uint64_t cur_step = e->hbm_step_seq[q_idx];
    bool found = false;
    uint32_t victim_local = hand;

    for (uint32_t scanned = 0; scanned < max_scan; ++scanned) {
        const uint32_t gslot = layer_base + hand;
        HbmSlotMeta &m = e->hbm_meta[gslot];
        const uint32_t next_h = (hand + 1U < spl) ? (hand + 1U) : 0U;
        if (!m.pinned && m.batch_pin_seq != pin_seq && cur_step >= m.min_evict_step) {
            if (m.freq == 0U) {
                victim_local = hand;
                hand = next_h;
                found = true;
                break;
            }
            --m.freq;
        }
        hand = next_h;
    }
    if (!found) {
        for (uint32_t k = 0; k < spl; ++k) {
            const uint32_t gslot = layer_base + hand;
            const HbmSlotMeta &m = e->hbm_meta[gslot];
            const uint32_t next_h = (hand + 1U < spl) ? (hand + 1U) : 0U;
            if (!m.pinned && m.batch_pin_seq != pin_seq && cur_step >= m.min_evict_step) {
                victim_local = hand;
                hand = next_h;
                found = true;
                break;
            }
            hand = next_h;
        }
    }
    if (!found) {
        for (uint32_t k = 0; k < spl; ++k) {
            const uint32_t gslot = layer_base + hand;
            const HbmSlotMeta &m = e->hbm_meta[gslot];
            const uint32_t next_h = (hand + 1U < spl) ? (hand + 1U) : 0U;
            if (m.batch_pin_seq != pin_seq && cur_step >= m.min_evict_step) {
                victim_local = hand;
                hand = next_h;
                found = true;
                break;
            }
            hand = next_h;
        }
    }
    if (!found) {
        return 0xFFFFFFFFU;
    }

    e->hbm_clock_hand[q_idx] = hand;
    const uint32_t victim_gslot = layer_base + victim_local;
    HbmSlotMeta &vs = e->hbm_meta[victim_gslot];
    if (vs.logical_idx >= 0) {
        pt[vs.logical_idx] = -1;
        if (delta) delta->mark_dirty(vs.logical_idx);
        e->stat_hbm_evictions.fetch_add(1ULL, std::memory_order_relaxed);
    }
    vs.logical_idx = new_lidx;
    vs.batch_pin_seq = pin_seq;
    vs.min_evict_step = 0ULL;
    vs.freq = init_freq;
    vs.pinned = init_pin;
    pt[new_lidx] = static_cast<int32_t>(victim_gslot);
    if (delta) delta->mark_dirty(new_lidx);
    return victim_gslot;
}

static inline uint32_t contiguous_or_alloc_lba(MFlashUnifiedEngine *e, int q_idx, int32_t lidx) {
    const uint32_t stride = mflash_u_lba_stride(e->payload_fmt, e->max_logical_blks);
    if (static_cast<uint64_t>(e->num_qsa_layers) * static_cast<uint64_t>(stride) <= e->num_ssd_sectors &&
        lidx >= 0 && static_cast<uint32_t>(lidx) < e->max_logical_blks) {
        return mflash_u_logical_to_lba(e->payload_fmt, e->max_logical_blks, q_idx, lidx, nullptr);
    }
    if (e->ssd_cursor >= e->num_ssd_sectors) e->ssd_cursor = 0ULL;
    return static_cast<uint32_t>(e->ssd_cursor++);
}

// ======================== Poller: Drain Flushes, Phase 1, Phase 2 ========================

static void drain_layer_flushes(MFlashUnifiedEngine *e, int q_idx, uint32_t pin_seq, UnifiedLayerDoorbell *db, bool alloc_hbm = true) {
    uint8_t *ac_layer = &e->h_access_cnt[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    int32_t *pt_layer = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    uint8_t *wa_buf = e->cur_write_alloc_buf[q_idx];
    const uint32_t stride_lba = mflash_u_lba_stride(e->payload_fmt, e->max_logical_blks);
    const bool use_contig = (static_cast<uint64_t>(e->num_qsa_layers) * static_cast<uint64_t>(stride_lba) <= e->num_ssd_sectors);

    for (uint32_t b = 0; b < e->max_bs; ++b) {
        const uint64_t fseq = *reinterpret_cast<const volatile uint64_t *>(&db->slot_flush_seq[b]);
        if (fseq > e->last_flush_seq[q_idx][b]) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const int32_t r_slot = db->flush_req_slots[b];
            const int32_t bid = db->flush_blk_idx[b];
            if (r_slot > 0 && static_cast<uint32_t>(r_slot) < e->max_bs && bid >= 0) {
                const int32_t lidx = e->req_base_blk[r_slot] + bid;
                if (lidx >= 0 && static_cast<uint32_t>(lidx) < e->max_logical_blks) {
                    if (bid + 1 > e->req_saved_blks[r_slot]) e->req_saved_blks[r_slot] = bid + 1;
                    uint32_t lba = 0U;
                    if (e->payload_fmt == FMT_SYM_INT4_2K && !use_contig && (lidx & 1) != 0) {
                        int32_t ev_l = -1;
                        if (e->sector_pairer.has_dangling_even(r_slot, q_idx, &ev_l) && ev_l == lidx - 1 &&
                            lba_layer[ev_l] != 0xFFFFFFFFU) {
                            lba = lba_layer[ev_l];
                        } else if (bid > 0 && lba_layer[lidx - 1] != 0xFFFFFFFFU) {
                            lba = lba_layer[lidx - 1];
                        } else {
                            lba = contiguous_or_alloc_lba(e, q_idx, lidx);
                        }
                    } else {
                        lba = contiguous_or_alloc_lba(e, q_idx, lidx);
                    }
                    lba_layer[lidx] = lba;
                    ac_layer[lidx] = 2U;

                    uint32_t slot = 0xFFFFFFFFU;
                    if (alloc_hbm) {
                        slot = hbm_clock_alloc_slot(e, q_idx, lidx, pin_seq, 3U, (bid < 16) ? 1U : 0U, true);
                        if (slot != 0xFFFFFFFFU) {
                            const uint32_t idx = e->cur_write_alloc_cnt[q_idx]++;
                            memcpy(wa_buf + static_cast<size_t>(idx) * MFLASH_U_FP8_BLOCK_BYTES, db->flush_data[b], MFLASH_U_FP8_BLOCK_BYTES);
                            e->cur_write_alloc_slots[q_idx].push_back(slot);
                        }
                    }

                    if (e->payload_fmt == FMT_FP8_4K) {
                        enqueue_async_flush(e, lba, db->flush_data[b]);
                    } else {
                        uint8_t int4_2k[MFLASH_U_INT4_BLOCK_BYTES];
                        __half sc16[MFLASH_U_INT4_SCALES_PER_BLK];
                        quantize_fp8_4k_to_int4_2k_cpu(db->flush_data[b], int4_2k, sc16);
                        if (!e->scales_on_hbm && e->h_logical_scales != nullptr) {
                            const size_t sc_off =
                                (static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks) + static_cast<size_t>(lidx)) *
                                MFLASH_U_INT4_SCALES_PER_BLK;
                            memcpy(e->h_logical_scales + sc_off, sc16, MFLASH_U_INT4_SCALES_PER_BLK * sizeof(__half));
                        }
                        alignas(4096) uint8_t sector_4k[MFLASH_U_SECTOR_BYTES];
                        uint32_t flush_lba = 0U;
                        int32_t completed_even = -1;
                        if (e->sector_pairer.submit_decode_2k(r_slot, q_idx, lidx, int4_2k, sector_4k, &flush_lba, &completed_even)) {
                            flush_lba = lba;
                            if (completed_even >= 0) {
                                e->dram_policies[q_idx].unpin_logical(completed_even, pt_layer);
                                const int32_t ev_pte = pt_layer[completed_even];
                                if (ev_pte >= 0 && (ev_pte & MFLASH_U_PTE_TIER_DRAM_BIT) == 0) {
                                    e->hbm_meta[static_cast<uint32_t>(ev_pte)].min_evict_step = 0ULL;
                                }
                            } else if ((lidx & 1) != 0 && e->ssd_fd >= 0) {
                                // Preserve previously flushed even half on NVMe (e.g. after explicit drain/load_session)
                                const uint32_t ft = (flush_lba < e->lba_flush_seq.size()) ? e->lba_flush_seq[flush_lba] : 0U;
                                wait_flush_ticket(e, ft);
                                alignas(4096) uint8_t prev_sec[MFLASH_U_SECTOR_BYTES];
                                const ssize_t rr = pread(e->ssd_fd, prev_sec, MFLASH_U_SECTOR_BYTES,
                                                         static_cast<off_t>(flush_lba) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                                if (rr == static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES)) {
                                    memcpy(sector_4k, prev_sec, MFLASH_U_INT4_BLOCK_BYTES);
                                }
                            }
                            enqueue_async_flush(e, flush_lba, sector_4k);
                        } else if (alloc_hbm && slot != 0xFFFFFFFFU) {
                            // Anti-Regression Invariant #5: 4-step pin on dangling even half
                            e->hbm_meta[slot].min_evict_step = e->hbm_step_seq[q_idx] + 4ULL;
                            e->dram_policies[q_idx].pin_logical_until(lidx, e->dram_policies[q_idx].step_seq() + 4ULL, pt_layer);
                        }
                    }
                }
            }
            e->last_flush_seq[q_idx][b] = fseq;
        }
    }
}

static inline void clear_spec_map_for_layer(MFlashUnifiedEngine *e, int q_idx) {
    if (e->spec_slot_of_lidx.empty()) return;
    int32_t *smap = &e->spec_slot_of_lidx[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    for (int32_t lidx : e->cur_spec_lidxs[q_idx]) {
        smap[lidx] = -1;
    }
    e->cur_spec_lidxs[q_idx].clear();
}

static void process_phase1(MFlashUnifiedEngine *e, int q_idx, uint64_t spseq) {
    std::atomic_thread_fence(std::memory_order_acquire);
    UnifiedLayerDoorbell *db = &e->h_doorbells[q_idx];
    uint32_t bs = db->spec_batch_size;
    if (bs > e->max_bs) bs = e->max_bs;
    uint32_t k_pre = db->spec_k_pre;
    if (k_pre > static_cast<uint32_t>(MFLASH_U_TOPK_BLKS)) k_pre = static_cast<uint32_t>(MFLASH_U_TOPK_BLKS);

    const uint32_t dram_base = db->spec_pad[0];
    const uint32_t spec_cap = e->spec_hbm_slots_per_bank;
    const uint32_t avail_spec = (spec_cap > dram_base) ? (spec_cap - dram_base) : 0U;

    e->host_pin_seq += 1U;
    if (e->host_pin_seq == 0U) e->host_pin_seq = 1U;
    const uint32_t pin_seq = e->host_pin_seq;
    ++e->hbm_step_seq[q_idx];
    e->dram_policies[q_idx].advance_step();

    const int bank = q_idx & 1;
    uint8_t *spec_stg_base = e->h_spec_staging + static_cast<size_t>(bank) * static_cast<size_t>(spec_cap) * MFLASH_U_SECTOR_BYTES;

    const auto t0 = std::chrono::steady_clock::now();

    clear_spec_map_for_layer(e, q_idx);
    e->p1_spans_tmp[q_idx].clear();
    e->cur_write_alloc_slots[q_idx].clear();
    e->cur_write_alloc_cnt[q_idx] = 0U;

    drain_layer_flushes(e, q_idx, pin_seq, db);

    const int32_t *pt = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    int32_t *smap = &e->spec_slot_of_lidx[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    const uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];

    e->spec_cands_tmp.clear();
    e->spec_by_b_cnt.assign(bs, 0U);

    for (uint32_t b = 0; b < bs; ++b) {
        const int32_t r_slot = db->spec_req_slots[b];
        const int32_t slen = db->spec_seq_lens[b];
        if (r_slot <= 0 || static_cast<uint32_t>(r_slot) >= e->max_bs || slen <= 4) continue;
        const int32_t base = e->req_base_blk[r_slot];
        const int32_t max_hist_blk = (slen - 1) >> 2;
        const int32_t *b_in = &db->spec_blk_ids[static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS];

        for (uint32_t j = 0; j < k_pre; ++j) {
            const int32_t raw_bid = b_in[j];
            if (raw_bid < 0) continue;
            const bool ssd_ok = (raw_bid & MFLASH_U_SPEC_BID_SSD_OK_BIT) != 0;
            const int32_t bid = raw_bid & MFLASH_U_SPEC_BID_MASK;
            if (bid < 0 || bid >= max_hist_blk) continue;
            const int32_t lidx = base + bid;
            if (lidx < 0 || static_cast<uint32_t>(lidx) >= e->max_logical_blks) continue;

            const int32_t pte = pt[lidx];
            if (pte >= 0) {
                if ((pte & MFLASH_U_PTE_TIER_DRAM_BIT) == 0) {
                    e->hbm_meta[static_cast<uint32_t>(pte)].batch_pin_seq = pin_seq;
                }
            } else if (smap[lidx] < 0 && ssd_ok) {
                e->spec_cands_tmp.push_back({static_cast<uint16_t>(b), lidx, bid});
                ++e->spec_by_b_cnt[b];
            }
        }
    }

    uint32_t ssd_cap = avail_spec;
    if (e->max_spec_ssd_blks > 0U && e->max_spec_ssd_blks < ssd_cap) {
        ssd_cap = e->max_spec_ssd_blks;
    }

    const uint32_t n_cands = static_cast<uint32_t>(e->spec_cands_tmp.size());
    e->miss_reqs_tmp.clear();
    uint32_t max_flush_ticket_needed = 0U;

    if (n_cands > 0U && ssd_cap > 0U) {
        if (n_cands <= ssd_cap) {
            for (const auto &c : e->spec_cands_tmp) {
                if (pt[c.lidx] >= 0 || smap[c.lidx] >= 0) continue;
                const uint32_t lba = lba_layer[c.lidx];
                const uint32_t ft = (lba < e->lba_flush_seq.size()) ? e->lba_flush_seq[lba] : 0U;
                if (ft > max_flush_ticket_needed) max_flush_ticket_needed = ft;
                const uint32_t cur_sidx = dram_base + static_cast<uint32_t>(e->miss_reqs_tmp.size());
                smap[c.lidx] = static_cast<int32_t>(cur_sidx);
                e->cur_spec_lidxs[q_idx].push_back(c.lidx);
                e->miss_reqs_tmp.push_back({lba, cur_sidx, c.lidx, 0U});
            }
        } else {
            e->spec_by_b_off.assign(bs + 1U, 0U);
            for (uint32_t b = 0; b < bs; ++b) {
                e->spec_by_b_off[b + 1U] = e->spec_by_b_off[b] + e->spec_by_b_cnt[b];
            }
            e->spec_chosen_tmp.resize(n_cands);
            std::vector<uint32_t> curs = e->spec_by_b_off;
            for (const auto &c : e->spec_cands_tmp) {
                e->spec_chosen_tmp[curs[c.b]++] = c;
            }
            std::vector<uint32_t> pos_in_b = e->spec_by_b_off;
            uint32_t picked = 0U;
            bool any_left = true;
            while (picked < ssd_cap && any_left) {
                any_left = false;
                for (uint32_t b = 0; b < bs && picked < ssd_cap; ++b) {
                    if (pos_in_b[b] < e->spec_by_b_off[b + 1U]) {
                        const auto &c = e->spec_chosen_tmp[pos_in_b[b]++];
                        any_left = true;
                        if (pt[c.lidx] >= 0 || smap[c.lidx] >= 0) continue;
                        const uint32_t lba = lba_layer[c.lidx];
                        const uint32_t ft = (lba < e->lba_flush_seq.size()) ? e->lba_flush_seq[lba] : 0U;
                        if (ft > max_flush_ticket_needed) max_flush_ticket_needed = ft;
                        const uint32_t cur_sidx = dram_base + static_cast<uint32_t>(e->miss_reqs_tmp.size());
                        smap[c.lidx] = static_cast<int32_t>(cur_sidx);
                        e->cur_spec_lidxs[q_idx].push_back(c.lidx);
                        e->miss_reqs_tmp.push_back({lba, cur_sidx, c.lidx, 0U});
                        ++picked;
                    }
                }
            }
        }
    }

    const auto t_lru1 = std::chrono::steady_clock::now();
    wait_flush_ticket(e, max_flush_ticket_needed);

    const uint32_t n_ssd = static_cast<uint32_t>(e->miss_reqs_tmp.size());
    if (n_ssd > 0U) {
        std::sort(e->miss_reqs_tmp.begin(), e->miss_reqs_tmp.end(),
                  [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });
        uint32_t stg_cur = 0U;
        const uint32_t max_gap = (e->max_gap_p1 >= 0) ? static_cast<uint32_t>(e->max_gap_p1) : 0U;
        e->spans_tmp.clear();
        uint32_t i = 0U;
        while (i < n_ssd) {
            const uint32_t lba0 = e->miss_reqs_tmp[i].lba;
            uint32_t j = i;
            while (j + 1U < n_ssd) {
                const uint32_t nlba = e->miss_reqs_tmp[j + 1U].lba;
                const uint32_t plba = e->miss_reqs_tmp[j].lba;
                if (nlba < plba) break;
                const uint32_t gap = (nlba > plba) ? (nlba - plba - 1U) : 0U;
                const uint32_t new_span = (nlba - lba0) + 1U;
                const uint32_t rem = n_ssd - (j + 2U);
                if (gap > max_gap || new_span > 32U || (stg_cur + new_span + rem) > avail_spec) break;
                ++j;
            }
            const uint32_t span_blks = (e->miss_reqs_tmp[j].lba - lba0) + 1U;
            for (uint32_t t = i; t <= j; ++t) {
                const uint32_t off = stg_cur + (e->miss_reqs_tmp[t].lba - lba0);
                const uint32_t sidx = dram_base + t;
                smap[e->miss_reqs_tmp[t].logical_idx] = static_cast<int32_t>(sidx);
                db->spec_miss_src[t] = off; // offset within d_spec_staging_bank
            }
            e->spans_tmp.push_back({lba0, stg_cur, span_blks});
            stg_cur += span_blks;
            i = j + 1U;
        }
        e->stat_spans.fetch_add(e->spans_tmp.size(), std::memory_order_relaxed);
        const int rc = parallel_uring_read_spans(
            e, e->spans_tmp.data(), static_cast<uint32_t>(e->spans_tmp.size()), spec_stg_base, 1U, true
        );
        if (rc != 0) {
            fprintf(stderr, "mflash_unified phase1 io_uring read err=%d q_idx=%d n_ssd=%u\n", rc, q_idx, n_ssd);
        }
    }

    const auto t_io1 = std::chrono::steady_clock::now();

    // Defer Tier-1 DRAM admission until Phase 2 completes (Anti-Regression Invariant #3)
    db->spec_miss_count = n_ssd;
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint64_t *>(&db->spec_ready_seq) = spseq;

    if (n_ssd > 0U && e->dram_slots_per_layer > 0U) {
        e->p1_spans_tmp[q_idx] = e->spans_tmp;
    }
    e->phase1_done_for_step[q_idx] = true;
    e->last_spec_posted_seq[q_idx] = spseq;
    e->stat_spec_ssd_misses.fetch_add(n_ssd, std::memory_order_relaxed);

    const double lru_us = std::chrono::duration<double, std::micro>(t_lru1 - t0).count();
    const double io_us = std::chrono::duration<double, std::micro>(t_io1 - t_lru1).count();
    e->stat_bg_lru_us.store(e->stat_bg_lru_us.load(std::memory_order_relaxed) + lru_us, std::memory_order_relaxed);
    e->stat_bg_uring_us.store(e->stat_bg_uring_us.load(std::memory_order_relaxed) + io_us, std::memory_order_relaxed);
}

static void process_phase2(MFlashUnifiedEngine *e, int q_idx, uint64_t pseq) {
    std::atomic_thread_fence(std::memory_order_acquire);
    UnifiedLayerDoorbell *db = &e->h_doorbells[q_idx];
    uint32_t bs = db->batch_size;
    if (bs > e->max_bs) bs = e->max_bs;

    const int bank = q_idx & 1;
    uint8_t *buf_base = e->h_staging + static_cast<size_t>(bank) * static_cast<size_t>(MFLASH_U_MAX_MISS_PER_LAYER) * MFLASH_U_SECTOR_BYTES;

    const auto t_lru0 = std::chrono::steady_clock::now();

    if (!e->phase1_done_for_step[q_idx]) {
        e->host_pin_seq += 1U;
        if (e->host_pin_seq == 0U) e->host_pin_seq = 1U;
        ++e->hbm_step_seq[q_idx];
        e->dram_policies[q_idx].advance_step();
        e->cur_write_alloc_slots[q_idx].clear();
        e->cur_write_alloc_cnt[q_idx] = 0U;
    }
    const uint32_t pin_seq = e->host_pin_seq;

    // 1. Ingest GPU L2 Touch Bitmap flushed by GPU before ringing Doorbell
    const uint32_t *h_bits_layer = (e->dram_slots_per_layer > 0U && e->h_dram_touched_bits != nullptr)
        ? (e->h_dram_touched_bits + static_cast<size_t>(q_idx) * static_cast<size_t>(e->touched_words))
        : nullptr;
    if (db->touched_dirty_flag != 0U && h_bits_layer != nullptr) {
        e->dram_policies[q_idx].ingest_touch_bitmap(h_bits_layer, db->touched_words, pin_seq);
    }

    drain_layer_flushes(e, q_idx, pin_seq, db);

    uint8_t *ac_layer = &e->h_access_cnt[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    const uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    int32_t *pt = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    const int32_t *smap = e->spec_slot_of_lidx.empty()
        ? nullptr
        : &e->spec_slot_of_lidx[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];

    uint32_t mc = 0U;
    uint32_t stg_cnt = 0U; // in 4 KiB sectors
    uint32_t hbm_hits = 0U;
    uint32_t dram_hits = 0U;
    uint32_t spec_hits = 0U;
    uint32_t delta_ssd = 0U;
    const bool has_dram = (e->dram_slots_per_layer > 0U && e->h_dram_pool != nullptr);
    const bool is_int4 = (e->payload_fmt == FMT_SYM_INT4_2K);

    e->miss_reqs_tmp.clear();
    e->p1_admit_tmp.clear();
    uint32_t max_flush_ticket_needed = 0U;
    std::vector<uint32_t> cpu_dram_touch_bits(has_dram ? e->touched_words : 0U, 0U);
    bool any_cpu_dram_touch = false;
    const uint32_t layer_dram_base = static_cast<uint32_t>(q_idx) * e->dram_slots_per_layer;

    for (uint32_t b = 0; b < bs; ++b) {
        const int32_t r_slot = db->req_slots[b];
        const int32_t slen = db->seq_lens[b];
        if (r_slot <= 0 || static_cast<uint32_t>(r_slot) >= e->max_bs || slen < 4) {
            db->valid_blk_counts[b] = 0U;
            continue;
        }
        const int32_t base = e->req_base_blk[r_slot];
        if (base < 0) {
            db->valid_blk_counts[b] = 0U;
            continue;
        }
        const int32_t max_hist_blk = (slen - 1) >> 2;
        const int32_t completed_tail_blk = ((slen & 3) == 0) ? max_hist_blk : -1;
        uint32_t cnt_b = 0U;
        const int32_t *b_in = &db->blk_ids[static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS];
        uint32_t *s_out = &db->resolved_slots[static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS];

        for (int j = 0; j < MFLASH_U_TOPK_BLKS; ++j) {
            const int32_t bid = b_in[j];
            if (bid < 0) continue;
            if (bid == completed_tail_blk) {
                ++hbm_hits;
                s_out[cnt_b++] = MFLASH_U_TAIL_COMPLETED_SLOT;
                continue;
            }
            if (bid >= max_hist_blk) continue;
            const int32_t lidx = base + bid;
            if (lidx < 0 || static_cast<uint32_t>(lidx) >= e->max_logical_blks) continue;

            uint8_t &ac = ac_layer[lidx];
            if (ac < 255U) ++ac;

            const int32_t pte = pt[lidx];
            if (pte >= 0) {
                if ((pte & MFLASH_U_PTE_TIER_DRAM_BIT) == 0) {
                    ++hbm_hits;
                    HbmSlotMeta &sm = e->hbm_meta[static_cast<uint32_t>(pte)];
                    sm.batch_pin_seq = pin_seq;
                    if (sm.freq < 3U) ++sm.freq;
                    s_out[cnt_b++] = static_cast<uint32_t>(pte);
                } else {
                    const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
                    ++dram_hits;
                    s_out[cnt_b++] = MFLASH_U_SRC_TAG_DRAM_BIT | gslot;
                    if (has_dram && gslot >= layer_dram_base) {
                        const uint32_t lslot = gslot - layer_dram_base;
                        if (lslot < e->dram_slots_per_layer) {
                            const uint32_t w = lslot >> 5;
                            const uint32_t bit = 1U << (lslot & 31U);
                            if (db->touched_dirty_flag == 0U || h_bits_layer == nullptr || (h_bits_layer[w] & bit) == 0U) {
                                cpu_dram_touch_bits[w] |= bit;
                                any_cpu_dram_touch = true;
                            }
                        }
                    }
                }
            } else {
                const int32_t spec_idx = (smap != nullptr && e->sel_mode == SEL_EXACT_TWOPASS) ? smap[lidx] : -1;
                if (spec_idx >= 0) {
                    ++spec_hits;
                    if (has_dram) {
                        s_out[cnt_b++] = MFLASH_U_SRC_TAG_SPEC_HBM_BIT | static_cast<uint32_t>(spec_idx);
                        e->p1_admit_tmp.push_back({lidx, static_cast<uint32_t>(spec_idx), ac});
                    } else if (ac >= 2U) {
                        const uint8_t init_freq = (ac >= 3U) ? 2U : 1U;
                        const uint32_t new_slot = (mc < static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER))
                            ? hbm_clock_alloc_slot(e, q_idx, lidx, pin_seq, init_freq, (bid < 16) ? 1U : 0U, true)
                            : 0xFFFFFFFFU;
                        if (new_slot != 0xFFFFFFFFU) {
                            db->miss_dst_slots[mc] = new_slot;
                            db->miss_src_tags[mc] = MFLASH_U_SRC_TAG_SPEC_HBM_BIT | static_cast<uint32_t>(spec_idx);
                            ++mc;
                            s_out[cnt_b++] = new_slot;
                        } else {
                            // Fall back directly to d_spec_hbm_bank when all HBM slots are batch-pinned
                            s_out[cnt_b++] = MFLASH_U_SRC_TAG_SPEC_HBM_BIT | static_cast<uint32_t>(spec_idx);
                        }
                    } else {
                        // 2Q scan-resistant Pure-NVMe (ac == 1)
                        s_out[cnt_b++] = MFLASH_U_SRC_TAG_SPEC_HBM_BIT | static_cast<uint32_t>(spec_idx);
                    }
                } else {
                    const uint32_t lba = lba_layer[lidx];
                    const uint32_t ft = (lba < e->lba_flush_seq.size()) ? e->lba_flush_seq[lba] : 0U;
                    if (ft > max_flush_ticket_needed) max_flush_ticket_needed = ft;

                    uint32_t alloc_slot = 0xFFFFFFFFU;
                    if (!has_dram && ac >= 2U && !is_int4) {
                        const uint8_t init_freq = (ac >= 3U) ? 2U : 1U;
                        alloc_slot = hbm_clock_alloc_slot(e, q_idx, lidx, pin_seq, init_freq, (bid < 16) ? 1U : 0U, true);
                    }
                    if (alloc_slot != 0xFFFFFFFFU) {
                        e->miss_reqs_tmp.push_back({lba, alloc_slot, lidx, 0U});
                        s_out[cnt_b++] = alloc_slot;
                    } else {
                        const uint32_t out_idx = b * static_cast<uint32_t>(MFLASH_U_TOPK_BLKS) + cnt_b;
                        s_out[cnt_b++] = 0U;
                        const uint32_t sub = is_int4 ? (static_cast<uint32_t>(lidx) & 1U) : 0U;
                        e->miss_reqs_tmp.push_back({lba, 0x80000000U | out_idx, lidx, sub});
                    }
                    ++delta_ssd;
                }
            }
        }
        db->valid_blk_counts[b] = cnt_b;
    }

    if (any_cpu_dram_touch && has_dram) {
        e->dram_policies[q_idx].ingest_touch_bitmap(cpu_dram_touch_bits.data(), e->touched_words, pin_seq);
    }

    const auto t_lru1 = std::chrono::steady_clock::now();
    wait_flush_ticket(e, max_flush_ticket_needed);

    const uint32_t wa_cnt = e->cur_write_alloc_cnt[q_idx];
    if (delta_ssd > 0U) {
        std::sort(e->miss_reqs_tmp.begin(), e->miss_reqs_tmp.end(),
                  [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });

        const uint32_t stg_cap = (static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER) > stg_cnt + wa_cnt)
            ? (static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER) - stg_cnt - wa_cnt)
            : 0U;
        uint32_t stg_cur = 0U;
        const uint32_t max_gap = (e->max_gap_p2 >= 0) ? static_cast<uint32_t>(e->max_gap_p2) : 1U;
        e->spans_tmp.clear();
        e->miss_offs_tmp.resize(delta_ssd);

        uint32_t i = 0U;
        while (i < delta_ssd) {
            const uint32_t lba0 = e->miss_reqs_tmp[i].lba;
            uint32_t j = i;
            while (j + 1U < delta_ssd) {
                const uint32_t nlba = e->miss_reqs_tmp[j + 1U].lba;
                const uint32_t plba = e->miss_reqs_tmp[j].lba;
                if (nlba < plba) break;
                const uint32_t gap = (nlba > plba) ? (nlba - plba - 1U) : 0U;
                const uint32_t new_span = (nlba - lba0) + 1U;
                const uint32_t rem = delta_ssd - (j + 2U);
                if (gap > max_gap || new_span > 32U || (stg_cur + new_span + rem) > stg_cap) break;
                ++j;
            }
            const uint32_t span_blks = (e->miss_reqs_tmp[j].lba - lba0) + 1U;
            for (uint32_t t = i; t <= j; ++t) {
                const uint32_t sec_off = stg_cnt + stg_cur + (e->miss_reqs_tmp[t].lba - lba0);
                const uint32_t blk_off = is_int4 ? (sec_off * 2U + e->miss_reqs_tmp[t].lba_sub) : sec_off;
                e->miss_offs_tmp[t] = sec_off;
                const uint32_t hs = e->miss_reqs_tmp[t].hbm_slot;
                if (hs & 0x80000000U) {
                    db->resolved_slots[hs & 0x7FFFFFFFU] = MFLASH_U_SRC_TAG_STAGING_BIT | blk_off;
                } else if (mc < static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER)) {
                    db->miss_dst_slots[mc] = hs;
                    db->miss_src_tags[mc] = blk_off;
                    ++mc;
                }
            }
            e->spans_tmp.push_back({lba0, stg_cnt + stg_cur, span_blks});
            stg_cur += span_blks;
            i = j + 1U;
        }
        e->stat_spans.fetch_add(e->spans_tmp.size(), std::memory_order_relaxed);
        const int rc = parallel_uring_read_spans(
            e, e->spans_tmp.data(), static_cast<uint32_t>(e->spans_tmp.size()), buf_base, 0U, true
        );
        if (rc != 0) {
            fprintf(stderr, "mflash_unified phase2 io_uring read err=%d q_idx=%d delta_ssd=%u\n", rc, q_idx, delta_ssd);
        }
        stg_cnt += stg_cur;
    }

    uint8_t *wa_buf = e->cur_write_alloc_buf[q_idx];
    for (uint32_t k = 0; k < wa_cnt; ++k) {
        if (mc >= static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER) || stg_cnt >= static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER)) break;
        db->miss_dst_slots[mc] = e->cur_write_alloc_slots[q_idx][k];
        db->miss_src_tags[mc] = stg_cnt;
        memcpy(buf_base + static_cast<size_t>(stg_cnt) * MFLASH_U_SECTOR_BYTES,
               wa_buf + static_cast<size_t>(k) * MFLASH_U_FP8_BLOCK_BYTES, MFLASH_U_FP8_BLOCK_BYTES);
        ++mc;
        ++stg_cnt;
    }

    // Flush deduplicated PtDelta entries (from write-alloc HBM slots or prior step)
    e->delta_builders[q_idx].flush_to_doorbell(pt, db);
    const bool do_post_admit = has_dram && (delta_ssd > 0U || !e->p1_admit_tmp.empty() || !e->p1_spans_tmp[q_idx].empty());
    db->host_pt_dirty = do_post_admit ? 1U : 0U;

    const auto t_io1 = std::chrono::steady_clock::now();

    db->miss_count = mc;
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint64_t *>(&db->ready_seq) = pseq;

    // Off-critical-path Tier-1 DRAM admission AFTER waking GPU
    if (has_dram) {
        LayerDramPolicy &pol = e->dram_policies[q_idx];
        LayerPtDeltaBuilder &delta = e->delta_builders[q_idx];
        const uint32_t stride_lba = mflash_u_lba_stride(e->payload_fmt, e->max_logical_blks);
        const bool contig_ok = (static_cast<uint64_t>(e->num_qsa_layers) * static_cast<uint64_t>(stride_lba) <= e->num_ssd_sectors);

        auto admit_dram_block = [&](int32_t lidx, const uint8_t *src_blk, uint8_t init_freq) {
            if (lidx < 0 || static_cast<uint32_t>(lidx) >= e->max_logical_blks || pt[lidx] >= 0) return;
            if (init_freq == 0U && !pol.has_free_slot()) return;
            const int32_t gslot = pol.alloc_and_insert(lidx, pin_seq, init_freq, pt, &delta);
            if (gslot >= 0) {
                memcpy(e->h_dram_pool + static_cast<size_t>(gslot) * e->dram_slot_bytes, src_blk, e->dram_slot_bytes);
            }
        };

        for (uint32_t t = 0; t < delta_ssd; ++t) {
            const int32_t lidx = e->miss_reqs_tmp[t].logical_idx;
            const uint8_t ac_v = ac_layer[lidx];
            if (pt[lidx] < 0 && (ac_v >= 2U || pol.has_free_slot())) {
                const uint32_t sec_off = e->miss_offs_tmp[t];
                const uint8_t *src_ptr = buf_base + static_cast<size_t>(sec_off) * MFLASH_U_SECTOR_BYTES +
                                         (is_int4 ? static_cast<size_t>(e->miss_reqs_tmp[t].lba_sub) * MFLASH_U_INT4_BLOCK_BYTES : 0ULL);
                const uint8_t freq_v = (ac_v >= 3U) ? 3U : static_cast<uint8_t>(std::max<uint8_t>(1U, ac_v));
                admit_dram_block(lidx, src_ptr, freq_v);
            }
        }

        if (!e->p1_admit_tmp.empty() && e->h_spec_staging != nullptr) {
            const uint8_t *spec_stg_base = e->h_spec_staging + static_cast<size_t>(bank) * static_cast<size_t>(e->spec_hbm_slots_per_bank) * MFLASH_U_SECTOR_BYTES;
            const uint32_t dram_base = db->spec_pad[0];
            for (const auto &pa : e->p1_admit_tmp) {
                if (pa.spec_idx >= dram_base) {
                    const uint32_t ssd_idx = pa.spec_idx - dram_base;
                    if (ssd_idx < e->spec_hbm_slots_per_bank && pt[pa.lidx] < 0 && (pa.ac >= 2U || pol.has_free_slot())) {
                        const uint32_t stg_off = db->spec_miss_src[ssd_idx];
                        if (stg_off < e->spec_hbm_slots_per_bank) {
                            const uint8_t freq_v = (pa.ac >= 3U) ? 3U : static_cast<uint8_t>(std::max<uint8_t>(1U, pa.ac));
                            admit_dram_block(pa.lidx, spec_stg_base + static_cast<size_t>(stg_off) * MFLASH_U_SECTOR_BYTES, freq_v);
                        }
                    }
                }
            }
        }

        // Phase 2 Q1: Zero-eviction neighbor admission (lidx ^ 1) for INT4 + free-slot span backfill via Contiguous LBA
        if (contig_ok && is_int4 && delta_ssd > 0U && delta.has_room(2U)) {
            for (const auto &sp : e->spans_tmp) {
                if (!delta.has_room(2U)) break;
                for (uint32_t k = 0; k < sp.n_blks && delta.has_room(2U); ++k) {
                    const uint32_t lba = sp.lba0 + k;
                    int32_t out_q = -1, lidx_even = -1;
                    mflash_u_lba_to_logical_base(FMT_SYM_INT4_2K, e->max_logical_blks, lba, &out_q, &lidx_even);
                    if (out_q != q_idx || lidx_even < 0) continue;
                    const uint8_t *sec_ptr = buf_base + static_cast<size_t>(sp.staging_off_blks + k) * MFLASH_U_SECTOR_BYTES;
                    for (int sub = 0; sub < 2 && delta.has_room(2U); ++sub) {
                        const int32_t nb = lidx_even + sub;
                        if (nb >= 0 && static_cast<uint32_t>(nb) < e->max_logical_blks && pt[nb] < 0) {
                            const int32_t gslot = pol.try_admit_neighbor_zero_evict(nb, pin_seq, pt, &delta);
                            if (gslot >= 0) {
                                memcpy(e->h_dram_pool + static_cast<size_t>(gslot) * MFLASH_U_INT4_BLOCK_BYTES,
                                       sec_ptr + static_cast<size_t>(sub) * MFLASH_U_INT4_BLOCK_BYTES,
                                       MFLASH_U_INT4_BLOCK_BYTES);
                            }
                        }
                    }
                }
            }
        } else if (contig_ok && !is_int4 && pol.has_free_slot() && delta.has_room(2U)) {
            if (!e->p1_spans_tmp[q_idx].empty() && e->h_spec_staging != nullptr) {
                const uint8_t *spec_stg_base = e->h_spec_staging + static_cast<size_t>(bank) * static_cast<size_t>(e->spec_hbm_slots_per_bank) * MFLASH_U_SECTOR_BYTES;
                for (const auto &sp : e->p1_spans_tmp[q_idx]) {
                    if (!pol.has_free_slot() || !delta.has_room(2U)) break;
                    for (uint32_t k = 0; k < sp.n_blks && pol.has_free_slot() && delta.has_room(2U); ++k) {
                        int32_t out_q = -1, lidx = -1;
                        mflash_u_lba_to_logical_base(FMT_FP8_4K, e->max_logical_blks, sp.lba0 + k, &out_q, &lidx);
                        if (out_q == q_idx && lidx >= 0 && static_cast<uint32_t>(lidx) < e->max_logical_blks && pt[lidx] < 0) {
                            admit_dram_block(lidx, spec_stg_base + static_cast<size_t>(sp.staging_off_blks + k) * MFLASH_U_FP8_BLOCK_BYTES, 1U);
                        }
                    }
                }
            }
            if (delta_ssd > 0U && pol.has_free_slot() && delta.has_room(2U)) {
                for (const auto &sp : e->spans_tmp) {
                    if (!pol.has_free_slot() || !delta.has_room(2U)) break;
                    for (uint32_t k = 0; k < sp.n_blks && pol.has_free_slot() && delta.has_room(2U); ++k) {
                        int32_t out_q = -1, lidx = -1;
                        mflash_u_lba_to_logical_base(FMT_FP8_4K, e->max_logical_blks, sp.lba0 + k, &out_q, &lidx);
                        if (out_q == q_idx && lidx >= 0 && static_cast<uint32_t>(lidx) < e->max_logical_blks && pt[lidx] < 0) {
                            admit_dram_block(lidx, buf_base + static_cast<size_t>(sp.staging_off_blks + k) * MFLASH_U_FP8_BLOCK_BYTES, 1U);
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

    e->stat_cpu_hbm_hits.fetch_add(hbm_hits, std::memory_order_relaxed);
    e->stat_cpu_dram_hits.fetch_add(dram_hits, std::memory_order_relaxed);
    e->stat_cpu_spec_hits.fetch_add(spec_hits, std::memory_order_relaxed);
    e->stat_delta_ssd_misses.fetch_add(delta_ssd, std::memory_order_relaxed);

    const double lru_us = std::chrono::duration<double, std::micro>(t_lru1 - t_lru0).count();
    const double io_us = std::chrono::duration<double, std::micro>(t_io1 - t_lru1).count();
    e->stat_bg_lru_us.store(e->stat_bg_lru_us.load(std::memory_order_relaxed) + lru_us, std::memory_order_relaxed);
    e->stat_bg_uring_us.store(e->stat_bg_uring_us.load(std::memory_order_relaxed) + io_us, std::memory_order_relaxed);
}

static void *poller_loop(void *arg) {
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(arg);
    pin_cpu_numa1(0);
    while (!e->stop_flag.load(std::memory_order_acquire)) {
        if (e->reset_req.load(std::memory_order_acquire)) {
            std::fill(e->h_page_table.begin(), e->h_page_table.end(), -1);
            std::fill(e->h_lba_table.begin(), e->h_lba_table.end(), 0xFFFFFFFFU);
            std::fill(e->h_access_cnt.begin(), e->h_access_cnt.end(), 0U);
            std::fill(e->h_prefill_hotness.begin(), e->h_prefill_hotness.end(), 0U);
            if (!e->spec_slot_of_lidx.empty()) std::fill(e->spec_slot_of_lidx.begin(), e->spec_slot_of_lidx.end(), -1);
            e->flush_target_seq.store(0U, std::memory_order_relaxed);
            e->flush_force_drain.store(false, std::memory_order_relaxed);
            for (auto &m : e->hbm_meta) m = HbmSlotMeta{};
            e->sector_pairer.reset();
            for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
                e->dram_policies[q].reset();
                e->delta_builders[q].reset();
                e->cur_spec_lidxs[q].clear();
                e->p1_spans_tmp[q].clear();
                e->hbm_free_cursor[q] = 0U;
                e->hbm_clock_hand[q] = 0U;
                e->hbm_step_seq[q] = 0ULL;
                e->last_posted_seq[q] = 0ULL;
                e->last_spec_posted_seq[q] = 0ULL;
                e->phase1_done_for_step[q] = false;
                e->cur_write_alloc_cnt[q] = 0U;
                e->cur_write_alloc_slots[q].clear();
                e->h_doorbells[q].posted_seq = 0ULL;
                e->h_doorbells[q].ready_seq = 0ULL;
                e->h_doorbells[q].host_pt_dirty = 0U;
                e->h_doorbells[q].touched_dirty_flag = 0U;
                e->h_doorbells[q].pt_delta_count = 0U;
                e->h_doorbells[q].spec_posted_seq = 0ULL;
                e->h_doorbells[q].spec_ready_seq = 0ULL;
                e->h_doorbells[q].timeout_flag = 0U;
                for (uint32_t b = 0; b < e->max_bs; ++b) {
                    e->last_flush_seq[q][b] = 0ULL;
                    e->h_doorbells[q].slot_flush_seq[b] = 0ULL;
                }
            }
            if (e->h_dram_touched_bits && e->touched_words > 0U) {
                memset(e->h_dram_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->touched_words * sizeof(uint32_t));
            }
            e->ssd_cursor = 0ULL;
            e->next_logical_cursor = 0;
            e->host_pin_seq = 1U;
            std::fill(e->req_base_blk, e->req_base_blk + MFLASH_U_MAX_BS, -1);
            std::fill(e->req_prefill_blks, e->req_prefill_blks + MFLASH_U_MAX_BS, 0);
            std::fill(e->req_saved_blks, e->req_saved_blks + MFLASH_U_MAX_BS, 0);
            std::atomic_thread_fence(std::memory_order_release);
            e->reset_req.store(false, std::memory_order_release);
            e->reset_ack.store(true, std::memory_order_release);
            continue;
        }
        if (e->drain_mb_req.load(std::memory_order_acquire)) {
            for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
                drain_layer_flushes(e, static_cast<int>(q), e->host_pin_seq, &e->h_doorbells[q], false);
            }
            std::atomic_thread_fence(std::memory_order_release);
            e->drain_mb_req.store(false, std::memory_order_release);
            e->drain_mb_ack.store(true, std::memory_order_release);
            continue;
        }
        bool did_work = false;
        for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
            const uint64_t spseq = *reinterpret_cast<const volatile uint64_t *>(&e->h_doorbells[q].spec_posted_seq);
            if (spseq > e->last_spec_posted_seq[q]) {
                process_phase1(e, static_cast<int>(q), spseq);
                did_work = true;
            }
            const uint64_t pseq = *reinterpret_cast<const volatile uint64_t *>(&e->h_doorbells[q].posted_seq);
            if (pseq > e->last_posted_seq[q]) {
                process_phase2(e, static_cast<int>(q), pseq);
                did_work = true;
            }
        }
        if (!did_work) {
            if (e->poller_idle.load(std::memory_order_acquire) && !e->reset_req.load(std::memory_order_acquire)) {
                usleep(2000);
            } else if (!e->io_workers_awake.load(std::memory_order_acquire) && !e->reset_req.load(std::memory_order_acquire)) {
                usleep(250);
            } else {
                CPU_PAUSE();
            }
        }
    }
    return nullptr;
}

static inline void sync_lut_if_needed(MFlashUnifiedEngine *e) {
    const uint64_t gen = g_fp8_lut_gen.load(std::memory_order_acquire);
    if (gen != e->lut_gen && e->d_fp8_lut != nullptr) {
        cudaMemcpy(e->d_fp8_lut, g_fp8_lut_host, 256 * sizeof(uint16_t), cudaMemcpyHostToDevice);
        e->lut_gen = gen;
    }
}

static int ensure_pf_bounce(MFlashUnifiedEngine *e, size_t need_bytes) {
    if (e->pf_bounce_bytes >= need_bytes) return 0;
    if (e->h_pf_bounce) free(e->h_pf_bounce);
    e->h_pf_bounce = nullptr;
    size_t alloc_b = ((need_bytes + 4095ULL) / 4096ULL) * 4096ULL;
    if (alloc_b == 0ULL) alloc_b = 4096ULL;
    if (posix_memalign(reinterpret_cast<void **>(&e->h_pf_bounce), 4096, alloc_b) != 0) {
        e->pf_bounce_bytes = 0ULL;
        return -ENOMEM;
    }
    e->pf_bounce_bytes = alloc_b;
    return 0;
}

// ======================== Unified C ABI Implementation ========================

extern "C" {

void mflash_u_set_fp8_lut(const uint16_t *h_lut_256) {
    if (!h_lut_256) return;
    memcpy(g_fp8_lut_host, h_lut_256, 256 * sizeof(uint16_t));
    g_fp8_lut_gen.fetch_add(1ULL, std::memory_order_release);
}

void *mflash_u_create(const UnifiedConfig *cfg, uint64_t d_hbm_pool_ptr, uint64_t d_tail_kv_ptr) {
    if (!cfg || cfg->abi_version != MFLASH_U_ABI_VERSION) {
        fprintf(stderr, "mflash_u_create: invalid cfg or abi_version\n");
        return nullptr;
    }
    if (cfg->payload_fmt != FMT_FP8_4K && cfg->payload_fmt != FMT_SYM_INT4_2K) {
        fprintf(stderr, "mflash_u_create: invalid payload_fmt=%d\n", cfg->payload_fmt);
        return nullptr;
    }

    MFlashUnifiedEngine *e = new MFlashUnifiedEngine();
    e->cfg = *cfg;
    e->payload_fmt = static_cast<PayloadFmt>(cfg->payload_fmt);
    e->profile = static_cast<UnifiedProfile>(cfg->profile);
    e->sel_mode = (e->profile == PROFILE_EXACT) ? SEL_EXACT_TWOPASS : SEL_LOOKAHEAD_SINGLE;
    e->index_fmt = static_cast<IndexFmt>(cfg->index_fmt);
    e->dram_policy = static_cast<EvictionPolicy>(cfg->dram_policy);

    e->num_qsa_layers = (cfg->num_qsa_layers > 0U) ? cfg->num_qsa_layers : static_cast<uint32_t>(MFLASH_U_NUM_QSA_LAYERS);
    if (e->num_qsa_layers != static_cast<uint32_t>(MFLASH_U_NUM_QSA_LAYERS)) {
        fprintf(stderr, "mflash_u_create: num_qsa_layers=%u must be %d\n", e->num_qsa_layers, MFLASH_U_NUM_QSA_LAYERS);
        delete e;
        return nullptr;
    }
    e->max_bs = (cfg->max_bs > 0U && cfg->max_bs <= static_cast<uint32_t>(MFLASH_U_MAX_BS))
        ? cfg->max_bs
        : static_cast<uint32_t>(MFLASH_U_MAX_BS);

    // Phase 2 M1 Convention #1: align max_logical_blks up to even under FMT_SYM_INT4_2K
    const uint32_t raw_blks = (cfg->max_logical_blks > 0U) ? cfg->max_logical_blks : MFLASH_U_DEFAULT_MAX_LOGICAL_BLKS;
    e->max_logical_blks = mflash_u_align_logical_blks(e->payload_fmt, raw_blks);

    e->hbm_slots_total = cfg->hbm_slots_total;
    e->hbm_slots_per_layer = e->hbm_slots_total / e->num_qsa_layers;
    e->spec_hbm_slots_per_bank = std::min<uint32_t>(cfg->spec_hbm_slots_per_bank, static_cast<uint32_t>(MFLASH_U_DEFAULT_SPEC_HBM_SLOTS));
    if (e->payload_fmt == FMT_SYM_INT4_2K) {
        e->spec_hbm_slots_per_bank = 0U;
    }
    e->decode_free_per_layer = (cfg->decode_free_per_layer > 0U)
        ? std::min<uint32_t>(cfg->decode_free_per_layer, MFLASH_U_MAX_DECODE_FREE)
        : MFLASH_U_MAX_DECODE_FREE;
    e->uva_ctas = (cfg->uva_ctas > 0U) ? cfg->uva_ctas : 256U;
    e->io_workers = (cfg->io_workers > 0U) ? std::min<uint32_t>(cfg->io_workers, U_MAX_IO_WORKERS) : U_MAX_IO_WORKERS;

    e->d_hbm_pool = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(d_hbm_pool_ptr));
    e->d_tail_kv = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(d_tail_kv_ptr));
    e->dram_slot_bytes = (e->payload_fmt == FMT_SYM_INT4_2K) ? MFLASH_U_INT4_BLOCK_BYTES : MFLASH_U_FP8_BLOCK_BYTES;
    e->num_ssd_sectors = cfg->nvme_cap_bytes / MFLASH_U_SECTOR_BYTES;
    e->scales_on_hbm = (cfg->scales_on_hbm != 0U);

    std::fill(e->req_base_blk, e->req_base_blk + MFLASH_U_MAX_BS, -1);

#define U_CHECK_CUDA(expr) do { \
    cudaError_t _ce = (expr); \
    if (_ce != cudaSuccess) { \
        fprintf(stderr, "mflash_u_create CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_ce)); \
        mflash_u_destroy(e); \
        return nullptr; \
    } \
} while (0)

    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_fp8_lut), 256 * sizeof(uint16_t)));
    sync_lut_if_needed(e);

    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_mode), sizeof(int32_t)));
    U_CHECK_CUDA(cudaMemset(e->d_mode, 0, sizeof(int32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_k_pre), sizeof(int32_t)));
    U_CHECK_CUDA(cudaMemcpy(e->d_k_pre, &e->k_pre, sizeof(int32_t), cudaMemcpyHostToDevice));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_residency_bias), sizeof(float)));
    U_CHECK_CUDA(cudaMemset(e->d_residency_bias, 0, sizeof(float)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_spec_bonus_scale), sizeof(float)));
    U_CHECK_CUDA(cudaMemcpy(e->d_spec_bonus_scale, &e->spec_bonus_scale, sizeof(float), cudaMemcpyHostToDevice));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_spec_bonus_pos), sizeof(float)));
    U_CHECK_CUDA(cudaMemcpy(e->d_spec_bonus_pos, &e->spec_bonus_scale, sizeof(float), cudaMemcpyHostToDevice));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_bias_partial_sum),
                            static_cast<size_t>(e->max_bs) * MFLASH_U_BIAS_CHUNKS * sizeof(float)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_bias_partial_cnt),
                            static_cast<size_t>(e->max_bs) * MFLASH_U_BIAS_CHUNKS * sizeof(uint32_t)));
    const int stg_cpu = compute_numa1_cpu(0);
    const int stg_numa = ((stg_cpu >= 32 && stg_cpu < 64) || stg_cpu >= 96) ? 1 : 0;

    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_layer_seq), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_layer_seq, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_spec_layer_seq), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_spec_layer_seq, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_wait_ns), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_wait_ns, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_uva_t0_ns), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_uva_t0_ns, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_uva_wait_ns), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_uva_wait_ns, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_steps), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_steps, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_timeout_flag), sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMemset(e->d_timeout_flag, 0, sizeof(uint32_t)));

    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_stat_hbm_hits), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_stat_hbm_hits, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_stat_dram_hits), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_stat_dram_hits, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_stat_spec_hits), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_stat_spec_hits, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_stat_gpu_bypass_steps), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_stat_gpu_bypass_steps, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_tmp_hbm_cnt), e->num_qsa_layers * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_tmp_dram_cnt), e->num_qsa_layers * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_tmp_spec_cnt), e->num_qsa_layers * sizeof(uint32_t)));

    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_cur_miss_count), sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_cur_valid_counts), MFLASH_U_MAX_BS * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_cur_miss_dst), MFLASH_U_MAX_MISS_PER_LAYER * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_cur_miss_src), MFLASH_U_MAX_MISS_PER_LAYER * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_cur_resolved_slots), MFLASH_U_MAX_BS * MFLASH_U_TOPK_BLKS * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_cur_resolved_lidxs), MFLASH_U_MAX_BS * MFLASH_U_TOPK_BLKS * sizeof(int32_t)));

    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_dram_worklist), MFLASH_U_MAX_BS * MFLASH_U_TOPK_BLKS * sizeof(UnifiedDramWorkItem)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_dram_work_count), sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_nvme_miss_count), sizeof(uint32_t)));

    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_layer_blk_ids), static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_BS * MFLASH_U_TOPK_BLKS * sizeof(int32_t)));
    U_CHECK_CUDA(cudaMemset(e->d_layer_blk_ids, 0xFF, static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_BS * MFLASH_U_TOPK_BLKS * sizeof(int32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_page_table), static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t)));
    U_CHECK_CUDA(cudaMemset(e->d_page_table, 0xFF, static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t)));

    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_layer_bypass), e->num_qsa_layers * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMemset(e->d_layer_bypass, 0, e->num_qsa_layers * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_layer_was_dirty), e->num_qsa_layers * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMemset(e->d_layer_was_dirty, 0, e->num_qsa_layers * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_flush_pending), e->num_qsa_layers * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMemset(e->d_flush_pending, 0, e->num_qsa_layers * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_req_base_blk), MFLASH_U_MAX_BS * sizeof(int32_t)));
    U_CHECK_CUDA(cudaMemset(e->d_req_base_blk, 0xFF, MFLASH_U_MAX_BS * sizeof(int32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_decode_free_head), e->num_qsa_layers * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMemset(e->d_decode_free_head, 0, e->num_qsa_layers * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_decode_free_pool), static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_DECODE_FREE * sizeof(uint32_t)));

    U_CHECK_CUDA(cudaStreamCreateWithFlags(&e->s_uva, cudaStreamNonBlocking));
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        U_CHECK_CUDA(cudaEventCreateWithFlags(&e->ev_p1_start[q], cudaEventDisableTiming));
        U_CHECK_CUDA(cudaEventCreateWithFlags(&e->ev_p1_done[q], cudaEventDisableTiming));
        U_CHECK_CUDA(cudaEventCreateWithFlags(&e->ev_p2_uva_start[q], cudaEventDisableTiming));
        U_CHECK_CUDA(cudaEventCreateWithFlags(&e->ev_p2_uva_done[q], cudaEventDisableTiming));
    }

    // Speculative Phase-1 HBM double buffer & staging (only when spec_hbm_slots_per_bank > 0)
    if (e->spec_hbm_slots_per_bank > 0U) {
        U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_spec_hbm),
                                static_cast<size_t>(MFLASH_U_STAGING_BANKS) * e->spec_hbm_slots_per_bank * MFLASH_U_FP8_BLOCK_BYTES));
        U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_spec_slot),
                                static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t)));
        U_CHECK_CUDA(cudaMemset(e->d_spec_slot, 0xFF, static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t)));
        U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_spec_prev_lidx),
                                static_cast<size_t>(e->num_qsa_layers) * e->spec_hbm_slots_per_bank * sizeof(int32_t)));
        U_CHECK_CUDA(cudaMemset(e->d_spec_prev_lidx, 0xFF, static_cast<size_t>(e->num_qsa_layers) * e->spec_hbm_slots_per_bank * sizeof(int32_t)));
        U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_cur_spec_mc), e->num_qsa_layers * sizeof(uint32_t)));
        U_CHECK_CUDA(cudaMemset(e->d_cur_spec_mc, 0, e->num_qsa_layers * sizeof(uint32_t)));
        U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_p1_dram_cnt), e->num_qsa_layers * sizeof(uint32_t)));
        U_CHECK_CUDA(cudaMemset(e->d_p1_dram_cnt, 0, e->num_qsa_layers * sizeof(uint32_t)));
        U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_p1_ssd_cnt), e->num_qsa_layers * sizeof(uint32_t)));
        U_CHECK_CUDA(cudaMemset(e->d_p1_ssd_cnt, 0, e->num_qsa_layers * sizeof(uint32_t)));
        U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_p1_woke_cpu), e->num_qsa_layers * sizeof(uint32_t)));
        U_CHECK_CUDA(cudaMemset(e->d_p1_woke_cpu, 0, e->num_qsa_layers * sizeof(uint32_t)));
        U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_p1_dram_worklist),
                                static_cast<size_t>(e->num_qsa_layers) * e->spec_hbm_slots_per_bank * sizeof(UnifiedDramWorkItem)));

        const size_t sst_bytes = static_cast<size_t>(MFLASH_U_STAGING_BANKS) * e->spec_hbm_slots_per_bank * MFLASH_U_SECTOR_BYTES;
        if (posix_memalign(reinterpret_cast<void **>(&e->h_spec_staging), 4096, sst_bytes) != 0) {
            mflash_u_destroy(e);
            return nullptr;
        }
        first_touch_on_cpu(e->h_spec_staging, sst_bytes, stg_cpu, stg_numa);
        U_CHECK_CUDA(cudaHostRegister(e->h_spec_staging, sst_bytes, cudaHostRegisterMapped));
        U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_spec_staging), e->h_spec_staging, 0));
    } else {
        U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_p1_woke_cpu), e->num_qsa_layers * sizeof(uint32_t)));
        U_CHECK_CUDA(cudaMemset(e->d_p1_woke_cpu, 0, e->num_qsa_layers * sizeof(uint32_t)));
    }

    // Doorbells & Staging
    const size_t db_bytes = static_cast<size_t>(e->num_qsa_layers) * sizeof(UnifiedLayerDoorbell);
    if (posix_memalign(reinterpret_cast<void **>(&e->h_doorbells), 4096, db_bytes) != 0) {
        mflash_u_destroy(e);
        return nullptr;
    }
    first_touch_on_cpu(e->h_doorbells, db_bytes, 0, 0);
    memset(e->h_doorbells, 0, db_bytes);
    U_CHECK_CUDA(cudaHostRegister(e->h_doorbells, db_bytes, cudaHostRegisterMapped));
    U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_doorbells), e->h_doorbells, 0));

    const size_t st_bytes = static_cast<size_t>(MFLASH_U_STAGING_BANKS) * MFLASH_U_MAX_MISS_PER_LAYER * MFLASH_U_SECTOR_BYTES;
    if (posix_memalign(reinterpret_cast<void **>(&e->h_staging), 4096, st_bytes) != 0) {
        mflash_u_destroy(e);
        return nullptr;
    }
    first_touch_on_cpu(e->h_staging, st_bytes, stg_cpu, stg_numa);
    U_CHECK_CUDA(cudaHostRegister(e->h_staging, st_bytes, cudaHostRegisterMapped));
    U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_staging), e->h_staging, 0));

    // Tier-1 NUMA-0 Pinned DRAM Pool + Dynamic Touch Bitmap
    if (cfg->dram_budget_bytes >= static_cast<uint64_t>(e->num_qsa_layers) * e->dram_slot_bytes) {
        const uint64_t total_vslots = cfg->dram_budget_bytes / e->dram_slot_bytes;
        const uint32_t vspl = static_cast<uint32_t>(total_vslots / e->num_qsa_layers);
        if (vspl > 0U) {
            const size_t actual_bytes = static_cast<size_t>(vspl) * e->num_qsa_layers * e->dram_slot_bytes;
            void *vp = mmap(nullptr, actual_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (vp == MAP_FAILED) {
                mflash_u_destroy(e);
                return nullptr;
            }
            madvise(vp, actual_bytes, MADV_HUGEPAGE);
            first_touch_on_cpu(vp, actual_bytes, 0, 0);
            e->h_dram_pool = static_cast<uint8_t *>(vp);
            e->dram_pool_bytes = actual_bytes;
            e->dram_slots_per_layer = vspl;
            e->dram_slots_total = vspl * e->num_qsa_layers;
            if (cudaHostRegister(vp, actual_bytes, cudaHostRegisterMapped) == cudaSuccess) {
                e->dram_pool_registered = true;
                U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_dram_pool), vp, 0));
            } else {
                fprintf(stderr, "mflash_u_create warn: cudaHostRegister(dram_pool %.2f GiB) failed: %s\n",
                        actual_bytes / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(cudaGetLastError()));
                mflash_u_destroy(e);
                return nullptr;
            }

            e->touched_words = (vspl + 31U) >> 5;
            const size_t bmp_bytes = static_cast<size_t>(e->num_qsa_layers) * e->touched_words * sizeof(uint32_t);
            U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_dram_touched_bits), bmp_bytes));
            U_CHECK_CUDA(cudaMemset(e->d_dram_touched_bits, 0, bmp_bytes));
            if (posix_memalign(reinterpret_cast<void **>(&e->h_dram_touched_bits), 4096, std::max<size_t>(bmp_bytes, 4096ULL)) != 0) {
                mflash_u_destroy(e);
                return nullptr;
            }
            memset(e->h_dram_touched_bits, 0, bmp_bytes);
            U_CHECK_CUDA(cudaHostRegister(e->h_dram_touched_bits, std::max<size_t>(bmp_bytes, 4096ULL), cudaHostRegisterMapped));
            U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_host_dram_touched_bits), e->h_dram_touched_bits, 0));
        }
    }

    // Sym-INT4 Scales Allocation
    if (e->payload_fmt == FMT_SYM_INT4_2K) {
        e->scales_bytes = static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * MFLASH_U_INT4_SCALES_PER_BLK * sizeof(__half);
        if (e->scales_on_hbm) {
            U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_logical_scales), e->scales_bytes));
            U_CHECK_CUDA(cudaMemset(e->d_logical_scales, 0, e->scales_bytes));
        } else {
            void *sp = mmap(nullptr, e->scales_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (sp == MAP_FAILED) {
                mflash_u_destroy(e);
                return nullptr;
            }
            first_touch_on_cpu(sp, e->scales_bytes, 0, 0);
            e->h_logical_scales = static_cast<__half *>(sp);
            U_CHECK_CUDA(cudaHostRegister(sp, e->scales_bytes, cudaHostRegisterMapped));
            U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_logical_scales), sp, 0));
        }
        e->sector_pairer.init(e->max_bs, e->num_qsa_layers, e->max_logical_blks);
    }

    U_CHECK_CUDA(cudaDeviceSynchronize());
#undef U_CHECK_CUDA

    // Backing NVMe O_DIRECT file & io_uring setup (never register dram_pool!)
    if (cfg->nvme_path && cfg->nvme_path[0] != '\0' && e->num_ssd_sectors > 0ULL) {
        e->ssd_fd = open(cfg->nvme_path, O_CREAT | O_RDWR | O_DIRECT, 0644);
        e->flush_fd = open(cfg->nvme_path, O_RDWR | O_DIRECT, 0644);
        if (e->ssd_fd < 0 || e->flush_fd < 0) {
            fprintf(stderr, "mflash_u_create open(%s) failed: %s\n", cfg->nvme_path, strerror(errno));
            mflash_u_destroy(e);
            return nullptr;
        }
        const size_t file_bytes = static_cast<size_t>(e->num_ssd_sectors) * MFLASH_U_SECTOR_BYTES;
        struct stat st{};
        if (fstat(e->ssd_fd, &st) != 0) {
            mflash_u_destroy(e);
            return nullptr;
        }
        if (static_cast<uint64_t>(st.st_size) < static_cast<uint64_t>(file_bytes)) {
            if (posix_fallocate(e->ssd_fd, 0, static_cast<off_t>(file_bytes)) != 0) {
                if (ftruncate(e->ssd_fd, static_cast<off_t>(file_bytes)) != 0) {
                    mflash_u_destroy(e);
                    return nullptr;
                }
                void *zbuf = nullptr;
                const size_t chunk_b = 4ULL * 1024ULL * 1024ULL;
                if (posix_memalign(&zbuf, 4096, chunk_b) == 0) {
                    memset(zbuf, 0, chunk_b);
                    for (size_t off = 0; off < file_bytes; off += chunk_b) {
                        const size_t cur = std::min(chunk_b, file_bytes - off);
                        const ssize_t w = pwrite(e->ssd_fd, zbuf, cur, static_cast<off_t>(off));
                        if (w != static_cast<ssize_t>(cur)) break;
                    }
                    fsync(e->ssd_fd);
                    free(zbuf);
                }
            }
        }
    }

    const size_t sst_bytes = (e->spec_hbm_slots_per_bank > 0U)
        ? (static_cast<size_t>(MFLASH_U_STAGING_BANKS) * e->spec_hbm_slots_per_bank * MFLASH_U_SECTOR_BYTES)
        : 0ULL;
    struct iovec reg_iovs[2] = {
        {e->h_staging, st_bytes},
        {e->h_spec_staging, sst_bytes},
    };
    const int nr_reg = (e->h_spec_staging != nullptr && sst_bytes > 0ULL) ? 2 : 1;
    for (uint32_t i = 0; i < e->io_workers; ++i) {
        const int rc = e->rings[i].init(U_URING_DEPTH, reg_iovs, nr_reg, e->ssd_fd, true, compute_numa1_cpu(64 + static_cast<int>(i)));
        if (rc != 0) {
            fprintf(stderr, "mflash_u_create io_uring worker %u init failed rc=%d\n", i, rc);
            mflash_u_destroy(e);
            return nullptr;
        }
    }

    // Host metadata (Contiguous LBA -> zero h_lba_to_lidx / h_lba_to_qidx!)
    const size_t pt_elems = static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks;
    e->h_page_table.assign(pt_elems, -1);
    e->h_lba_table.assign(pt_elems, 0xFFFFFFFFU);
    e->h_access_cnt.assign(pt_elems, 0U);
    e->h_prefill_hotness.assign(pt_elems, 0U);
    e->hbm_meta.resize(e->hbm_slots_total);
    if (e->spec_hbm_slots_per_bank > 0U) {
        e->spec_slot_of_lidx.assign(pt_elems, -1);
    }
    e->lba_flush_seq.assign(static_cast<size_t>(e->num_ssd_sectors), 0U);
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        e->dram_policies[q].init(static_cast<int32_t>(q), e->dram_slots_per_layer, e->max_logical_blks, e->dram_policy);
        e->delta_builders[q].init(e->max_logical_blks);
        e->cur_write_alloc_buf[q] = static_cast<uint8_t *>(malloc(static_cast<size_t>(e->max_bs) * MFLASH_U_FP8_BLOCK_BYTES));
    }

    if (posix_memalign(reinterpret_cast<void **>(&e->flush_ring), 4096, static_cast<size_t>(U_FLUSH_RING_CAP) * sizeof(FlushJob)) != 0) {
        mflash_u_destroy(e);
        return nullptr;
    }
    memset(e->flush_ring, 0, static_cast<size_t>(U_FLUSH_RING_CAP) * sizeof(FlushJob));

    for (uint32_t i = 1; i < e->io_workers; ++i) {
        auto *ctx = new std::pair<MFlashUnifiedEngine *, int>(e, static_cast<int>(i));
        pthread_create(&e->io_threads[i], nullptr, io_worker_loop, ctx);
    }
    e->io_threads_started = true;
    pthread_create(&e->flush_thread, nullptr, flush_writer_loop, e);
    e->flush_thread_started = true;
    pthread_create(&e->poller_thread, nullptr, poller_loop, e);
    e->poller_started = true;

    return static_cast<void *>(e);
}

void mflash_u_destroy(void *handle) {
    if (!handle) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    e->stop_flag.store(true, std::memory_order_release);
    if (e->poller_started) pthread_join(e->poller_thread, nullptr);
    if (e->flush_thread_started) pthread_join(e->flush_thread, nullptr);
    if (e->io_threads_started) {
        for (uint32_t i = 1; i < e->io_workers; ++i) pthread_join(e->io_threads[i], nullptr);
    }
    for (uint32_t i = 0; i < e->io_workers; ++i) e->rings[i].destroy();
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        if (e->cur_write_alloc_buf[q]) free(e->cur_write_alloc_buf[q]);
        if (e->ev_p1_start[q]) cudaEventDestroy(e->ev_p1_start[q]);
        if (e->ev_p1_done[q]) cudaEventDestroy(e->ev_p1_done[q]);
        if (e->ev_p2_uva_start[q]) cudaEventDestroy(e->ev_p2_uva_start[q]);
        if (e->ev_p2_uva_done[q]) cudaEventDestroy(e->ev_p2_uva_done[q]);
    }
    if (e->s_uva) cudaStreamDestroy(e->s_uva);
    if (e->d_spec_hbm) cudaFree(e->d_spec_hbm);
    if (e->h_spec_staging) { cudaHostUnregister(e->h_spec_staging); free(e->h_spec_staging); }
    if (e->h_staging) { cudaHostUnregister(e->h_staging); free(e->h_staging); }
    if (e->h_doorbells) { cudaHostUnregister(e->h_doorbells); free(e->h_doorbells); }
    if (e->h_dram_pool) {
        if (e->dram_pool_registered) cudaHostUnregister(e->h_dram_pool);
        munmap(e->h_dram_pool, e->dram_pool_bytes);
    }
    if (e->h_dram_touched_bits) { cudaHostUnregister(e->h_dram_touched_bits); free(e->h_dram_touched_bits); }
    if (e->d_dram_touched_bits) cudaFree(e->d_dram_touched_bits);
    if (e->scales_on_hbm) {
        if (e->d_logical_scales) cudaFree(e->d_logical_scales);
    } else if (e->h_logical_scales) {
        cudaHostUnregister(e->h_logical_scales);
        munmap(e->h_logical_scales, e->scales_bytes);
    }
    if (e->flush_ring) free(e->flush_ring);
    if (e->h_pf_bounce) free(e->h_pf_bounce);
    if (e->d_pf_int4_scratch) cudaFree(e->d_pf_int4_scratch);
    if (e->d_pf_read_scratch) cudaFree(e->d_pf_read_scratch);
    if (e->d_pf_lidxs) cudaFree(e->d_pf_lidxs);
    if (e->d_pf_hslots) cudaFree(e->d_pf_hslots);

    if (e->d_fp8_lut) cudaFree(e->d_fp8_lut);
    if (e->d_mode) cudaFree(e->d_mode);
    if (e->d_k_pre) cudaFree(e->d_k_pre);
    if (e->d_residency_bias) cudaFree(e->d_residency_bias);
    if (e->d_spec_bonus_scale) cudaFree(e->d_spec_bonus_scale);
    if (e->d_spec_bonus_pos) cudaFree(e->d_spec_bonus_pos);
    if (e->d_bias_partial_sum) cudaFree(e->d_bias_partial_sum);
    if (e->d_bias_partial_cnt) cudaFree(e->d_bias_partial_cnt);
    if (e->d_layer_seq) cudaFree(e->d_layer_seq);
    if (e->d_spec_layer_seq) cudaFree(e->d_spec_layer_seq);
    if (e->d_wait_ns) cudaFree(e->d_wait_ns);
    if (e->d_uva_t0_ns) cudaFree(e->d_uva_t0_ns);
    if (e->d_uva_wait_ns) cudaFree(e->d_uva_wait_ns);
    if (e->d_steps) cudaFree(e->d_steps);
    if (e->d_timeout_flag) cudaFree(e->d_timeout_flag);
    if (e->d_stat_hbm_hits) cudaFree(e->d_stat_hbm_hits);
    if (e->d_stat_dram_hits) cudaFree(e->d_stat_dram_hits);
    if (e->d_stat_spec_hits) cudaFree(e->d_stat_spec_hits);
    if (e->d_stat_gpu_bypass_steps) cudaFree(e->d_stat_gpu_bypass_steps);
    if (e->d_tmp_hbm_cnt) cudaFree(e->d_tmp_hbm_cnt);
    if (e->d_tmp_dram_cnt) cudaFree(e->d_tmp_dram_cnt);
    if (e->d_tmp_spec_cnt) cudaFree(e->d_tmp_spec_cnt);
    if (e->d_cur_miss_count) cudaFree(e->d_cur_miss_count);
    if (e->d_cur_valid_counts) cudaFree(e->d_cur_valid_counts);
    if (e->d_cur_miss_dst) cudaFree(e->d_cur_miss_dst);
    if (e->d_cur_miss_src) cudaFree(e->d_cur_miss_src);
    if (e->d_cur_resolved_slots) cudaFree(e->d_cur_resolved_slots);
    if (e->d_cur_resolved_lidxs) cudaFree(e->d_cur_resolved_lidxs);
    if (e->d_dram_worklist) cudaFree(e->d_dram_worklist);
    if (e->d_dram_work_count) cudaFree(e->d_dram_work_count);
    if (e->d_nvme_miss_count) cudaFree(e->d_nvme_miss_count);
    if (e->d_layer_blk_ids) cudaFree(e->d_layer_blk_ids);
    if (e->d_page_table) cudaFree(e->d_page_table);
    if (e->d_spec_slot) cudaFree(e->d_spec_slot);
    if (e->d_spec_prev_lidx) cudaFree(e->d_spec_prev_lidx);
    if (e->d_cur_spec_mc) cudaFree(e->d_cur_spec_mc);
    if (e->d_p1_dram_cnt) cudaFree(e->d_p1_dram_cnt);
    if (e->d_p1_ssd_cnt) cudaFree(e->d_p1_ssd_cnt);
    if (e->d_p1_woke_cpu) cudaFree(e->d_p1_woke_cpu);
    if (e->d_p1_dram_worklist) cudaFree(e->d_p1_dram_worklist);
    if (e->d_layer_bypass) cudaFree(e->d_layer_bypass);
    if (e->d_layer_was_dirty) cudaFree(e->d_layer_was_dirty);
    if (e->d_flush_pending) cudaFree(e->d_flush_pending);
    if (e->d_req_base_blk) cudaFree(e->d_req_base_blk);
    if (e->d_decode_free_head) cudaFree(e->d_decode_free_head);
    if (e->d_decode_free_pool) cudaFree(e->d_decode_free_pool);
    if (e->flush_fd >= 0) close(e->flush_fd);
    if (e->ssd_fd >= 0) close(e->ssd_fd);
    delete e;
}

void mflash_u_reset_all(void *handle) {
    if (!handle) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    mflash_u_drain_flushes(handle);
    cudaMemset(e->d_layer_seq, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_spec_layer_seq, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_wait_ns, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_uva_t0_ns, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_uva_wait_ns, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_steps, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_timeout_flag, 0, sizeof(uint32_t));
    cudaMemset(e->d_page_table, 0xFF, static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t));
    if (e->d_spec_slot) cudaMemset(e->d_spec_slot, 0xFF, static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t));
    if (e->d_spec_prev_lidx && e->spec_hbm_slots_per_bank > 0U) {
        cudaMemset(e->d_spec_prev_lidx, 0xFF, static_cast<size_t>(e->num_qsa_layers) * e->spec_hbm_slots_per_bank * sizeof(int32_t));
    }
    if (e->d_cur_spec_mc) cudaMemset(e->d_cur_spec_mc, 0, e->num_qsa_layers * sizeof(uint32_t));
    if (e->d_p1_dram_cnt) cudaMemset(e->d_p1_dram_cnt, 0, e->num_qsa_layers * sizeof(uint32_t));
    if (e->d_p1_ssd_cnt) cudaMemset(e->d_p1_ssd_cnt, 0, e->num_qsa_layers * sizeof(uint32_t));
    if (e->d_p1_woke_cpu) cudaMemset(e->d_p1_woke_cpu, 0, e->num_qsa_layers * sizeof(uint32_t));
    if (e->d_dram_touched_bits && e->touched_words > 0U) {
        cudaMemset(e->d_dram_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->touched_words * sizeof(uint32_t));
    }
    cudaMemset(e->d_layer_bypass, 0, e->num_qsa_layers * sizeof(uint32_t));
    cudaMemset(e->d_layer_was_dirty, 0, e->num_qsa_layers * sizeof(uint32_t));
    cudaMemset(e->d_flush_pending, 0, e->num_qsa_layers * sizeof(uint32_t));
    cudaMemset(e->d_req_base_blk, 0xFF, MFLASH_U_MAX_BS * sizeof(int32_t));
    cudaMemset(e->d_decode_free_head, 0, e->num_qsa_layers * sizeof(uint32_t));
    cudaDeviceSynchronize();

    e->reset_ack.store(false, std::memory_order_release);
    e->reset_req.store(true, std::memory_order_release);
    while (!e->reset_ack.load(std::memory_order_acquire)) CPU_PAUSE();
    mflash_u_reset_stats(handle);
}

void mflash_u_set_idle(void *handle, int idle) {
    if (!handle) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (idle != 0) {
        e->active_route = ROUTE_IDLE;
        e->io_workers_awake.store(false, std::memory_order_release);
        e->poller_idle.store(true, std::memory_order_release);
    } else {
        e->active_route = e->prepared_route;
        e->io_workers_awake.store(e->active_route == ROUTE_TRITIER_SPILL, std::memory_order_release);
        e->poller_idle.store(false, std::memory_order_release);
    }
    const int32_t m = static_cast<int32_t>(e->active_route);
    cudaMemcpy(e->d_mode, &m, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

int mflash_u_set_profile(void *handle, UnifiedProfile profile, IndexFmt idx_fmt, EvictionPolicy policy) {
    if (!handle) return -EINVAL;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (e->payload_fmt == FMT_FP8_4K && profile == PROFILE_APPROX_INT4) return -EINVAL;
    if (e->payload_fmt == FMT_SYM_INT4_2K && profile != PROFILE_APPROX_INT4) return -EINVAL;

    e->profile = profile;
    e->sel_mode = (profile == PROFILE_EXACT) ? SEL_EXACT_TWOPASS : SEL_LOOKAHEAD_SINGLE;
    e->index_fmt = idx_fmt;
    e->dram_policy = policy;
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        e->dram_policies[q].set_policy(policy);
    }
    return 0;
}

void mflash_u_set_runtime_knobs(
    void *handle,
    float residency_bias,
    float spec_bonus_scale,
    int32_t k_pre,
    uint32_t max_spec_ssd_blks,
    int32_t max_gap_p1,
    int32_t max_gap_p2
) {
    if (!handle) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (k_pre < 1) k_pre = 1;
    if (k_pre > MFLASH_U_TOPK_BLKS) k_pre = MFLASH_U_TOPK_BLKS;
    e->residency_bias = residency_bias;
    e->spec_bonus_scale = spec_bonus_scale;
    e->k_pre = k_pre;
    e->max_spec_ssd_blks = max_spec_ssd_blks;
    e->max_gap_p1 = (max_gap_p1 > 6) ? 6 : max_gap_p1;
    e->max_gap_p2 = (max_gap_p2 > 6) ? 6 : max_gap_p2;

    const float spec_pos = std::fabs(spec_bonus_scale);
    cudaMemcpy(e->d_residency_bias, &residency_bias, sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(e->d_spec_bonus_scale, &spec_bonus_scale, sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(e->d_spec_bonus_pos, &spec_pos, sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(e->d_k_pre, &k_pre, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

int mflash_u_register_request(void *handle, int32_t req_slot, uint32_t expected_tokens, int32_t base_override) {
    if (!handle) return -EINVAL;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (req_slot <= 0 || static_cast<uint32_t>(req_slot) >= e->max_bs) return -EINVAL;

    int32_t reserve_blks = static_cast<int32_t>((expected_tokens + 3U) / 4U + 64U);
    if (e->payload_fmt == FMT_SYM_INT4_2K) {
        reserve_blks = (reserve_blks + 1) & ~1;
    }

    int32_t base = 0;
    if (base_override >= 0) {
        base = (e->payload_fmt == FMT_SYM_INT4_2K) ? ((base_override + 1) & ~1) : base_override;
    } else {
        base = (e->payload_fmt == FMT_SYM_INT4_2K) ? ((e->next_logical_cursor + 1) & ~1) : e->next_logical_cursor;
    }
    if (base + reserve_blks > static_cast<int32_t>(e->max_logical_blks)) {
        fprintf(stderr, "mflash_u_register_request logical overflow base=%d reserve=%d max=%u\n",
                base, reserve_blks, e->max_logical_blks);
        return -ENOMEM;
    }

    e->req_base_blk[req_slot] = base;
    e->req_prefill_blks[req_slot] = 0;
    e->req_saved_blks[req_slot] = 0;
    if (e->payload_fmt == FMT_SYM_INT4_2K) e->sector_pairer.reset_request(req_slot);
    if (base + reserve_blks > e->next_logical_cursor) {
        e->next_logical_cursor = base + reserve_blks;
    }
    cudaMemcpy(e->d_req_base_blk + req_slot, &base, sizeof(int32_t), cudaMemcpyHostToDevice);
    return base;
}

int mflash_u_write_prefill(
    void *handle,
    int32_t req_slot,
    int q_idx,
    uint32_t start_blk,
    uint32_t n_blks,
    uint64_t d_fp8_blks_ptr,
    uint64_t stream_ptr
) {
    if (!handle) return -EINVAL;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (req_slot <= 0 || static_cast<uint32_t>(req_slot) >= e->max_bs || q_idx < 0 || static_cast<uint32_t>(q_idx) >= e->num_qsa_layers) {
        return -EINVAL;
    }
    if (n_blks == 0U) return 0;

    const int32_t base = e->req_base_blk[req_slot];
    if (base < 0 || static_cast<uint32_t>(base) + start_blk + n_blks > e->max_logical_blks) return -ENOMEM;

    sync_lut_if_needed(e);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_ptr));
    uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    int32_t *pt_layer = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    const uint32_t stride_lba = mflash_u_lba_stride(e->payload_fmt, e->max_logical_blks);
    const bool use_contig = (static_cast<uint64_t>(e->num_qsa_layers) * static_cast<uint64_t>(stride_lba) <= e->num_ssd_sectors);

    if (e->payload_fmt == FMT_FP8_4K) {
        const size_t nbytes = static_cast<size_t>(n_blks) * MFLASH_U_FP8_BLOCK_BYTES;
        if (ensure_pf_bounce(e, nbytes) != 0) return -ENOMEM;
        if (d_fp8_blks_ptr != 0ULL) {
            cudaMemcpyAsync(e->h_pf_bounce, reinterpret_cast<const void *>(static_cast<uintptr_t>(d_fp8_blks_ptr)),
                            nbytes, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
        }

        uint32_t done = 0U;
        while (done < n_blks) {
            uint32_t chunk = std::min<uint32_t>(n_blks - done, 1024U);
            uint32_t lba0 = 0U;
            if (use_contig) {
                lba0 = contiguous_or_alloc_lba(e, q_idx, base + static_cast<int32_t>(start_blk + done));
            } else {
                if (e->ssd_cursor >= e->num_ssd_sectors) e->ssd_cursor = 0ULL;
                if (e->ssd_cursor + chunk > e->num_ssd_sectors) {
                    chunk = static_cast<uint32_t>(e->num_ssd_sectors - e->ssd_cursor);
                    if (chunk == 0U) { e->ssd_cursor = 0ULL; continue; }
                }
                lba0 = static_cast<uint32_t>(e->ssd_cursor);
                e->ssd_cursor += chunk;
            }
            if (e->ssd_fd >= 0) {
                const ssize_t bytes = static_cast<ssize_t>(chunk) * static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES);
                const ssize_t w = pwrite(e->ssd_fd, e->h_pf_bounce + static_cast<size_t>(done) * MFLASH_U_SECTOR_BYTES,
                                         static_cast<size_t>(bytes), static_cast<off_t>(lba0) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                if (w != bytes) return -errno;
            }
            for (uint32_t i = 0; i < chunk; ++i) {
                lba_layer[base + static_cast<int32_t>(start_blk + done + i)] = lba0 + i;
            }
            done += chunk;
        }

        if (e->dram_slots_per_layer > 0U && e->h_dram_pool != nullptr) {
            const uint32_t i_start = (n_blks > e->dram_slots_per_layer) ? (n_blks - e->dram_slots_per_layer) : 0U;
            for (uint32_t i = i_start; i < n_blks; ++i) {
                const int32_t lidx = base + static_cast<int32_t>(start_blk + i);
                const int32_t gslot = e->dram_policies[q_idx].alloc_and_insert(lidx, 0U, 1U, pt_layer, nullptr);
                if (gslot >= 0) {
                    memcpy(e->h_dram_pool + static_cast<size_t>(gslot) * MFLASH_U_FP8_BLOCK_BYTES,
                           e->h_pf_bounce + static_cast<size_t>(i) * MFLASH_U_FP8_BLOCK_BYTES, MFLASH_U_FP8_BLOCK_BYTES);
                }
            }
        }
    } else {
        // FMT_SYM_INT4_2K: quantize on GPU -> D2H 2 KiB blocks -> Pair-to-Sector 4 KiB O_DIRECT pwrite
        const size_t int4_bytes = static_cast<size_t>(n_blks) * MFLASH_U_INT4_BLOCK_BYTES;
        if (e->pf_int4_scratch_bytes < int4_bytes) {
            if (e->d_pf_int4_scratch) { cudaFree(e->d_pf_int4_scratch); e->d_pf_int4_scratch = nullptr; e->pf_int4_scratch_bytes = 0ULL; }
            if (cudaMalloc(reinterpret_cast<void **>(&e->d_pf_int4_scratch), int4_bytes) != cudaSuccess) return -ENOMEM;
            e->pf_int4_scratch_bytes = int4_bytes;
        }
        const int32_t base_lidx = base + static_cast<int32_t>(start_blk);
        unified_prefill_quantize_kernel<<<n_blks, 256, 0, st>>>(
            q_idx, base_lidx, n_blks, e->max_logical_blks, e->d_fp8_lut,
            reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d_fp8_blks_ptr)),
            e->d_pf_int4_scratch, e->d_logical_scales
        );
        const size_t sector_scratch_bytes = static_cast<size_t>(std::min<uint32_t>(n_blks + 2U, 1024U)) * MFLASH_U_SECTOR_BYTES;
        if (ensure_pf_bounce(e, int4_bytes + sector_scratch_bytes) != 0) return -ENOMEM;
        cudaMemcpyAsync(e->h_pf_bounce, e->d_pf_int4_scratch, int4_bytes, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);

        uint8_t *sec_buf = e->h_pf_bounce + ((int4_bytes + 4095ULL) & ~4095ULL);
        uint32_t i = 0U;
        while (i < n_blks) {
            const int32_t lidx = base_lidx + static_cast<int32_t>(i);
            const uint32_t lba_4k = contiguous_or_alloc_lba(e, q_idx, lidx);
            if ((lidx & 1) != 0) {
                // Leading odd block: pair with dangling even half or pread existing sector
                if (e->ssd_fd >= 0) {
                    int32_t ev_l = -1;
                    if (e->sector_pairer.has_dangling_even(req_slot, q_idx, &ev_l) && ev_l == lidx - 1) {
                        uint8_t dummy[MFLASH_U_SECTOR_BYTES];
                        uint32_t out_lba = 0U;
                        e->sector_pairer.submit_decode_2k(req_slot, q_idx, lidx,
                                                          e->h_pf_bounce + static_cast<size_t>(i) * MFLASH_U_INT4_BLOCK_BYTES,
                                                          dummy, &out_lba, nullptr);
                        memcpy(sec_buf, dummy, MFLASH_U_SECTOR_BYTES);
                    } else {
                        memset(sec_buf, 0, MFLASH_U_SECTOR_BYTES);
                        const ssize_t r_prev = pread(e->ssd_fd, sec_buf, MFLASH_U_SECTOR_BYTES,
                                                     static_cast<off_t>(lba_4k) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                        (void)r_prev;
                        memcpy(sec_buf + MFLASH_U_INT4_BLOCK_BYTES,
                               e->h_pf_bounce + static_cast<size_t>(i) * MFLASH_U_INT4_BLOCK_BYTES,
                               MFLASH_U_INT4_BLOCK_BYTES);
                    }
                    const ssize_t w = pwrite(e->ssd_fd, sec_buf, MFLASH_U_SECTOR_BYTES,
                                             static_cast<off_t>(lba_4k) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                    if (w != static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES)) return -errno;
                }
                lba_layer[lidx] = lba_4k;
                ++i;
            } else if (i + 1U < n_blks) {
                // Batch contiguous paired sectors up to 512 sectors (2 MiB)
                uint32_t pairs = 0U;
                bool wrote_extra = false;
                uint32_t extra_lba = 0U;
                while (i + 1U < n_blks && pairs < 512U) {
                    const int32_t cur_l = base_lidx + static_cast<int32_t>(i);
                    const uint32_t cur_lba = (pairs == 0U) ? lba_4k : contiguous_or_alloc_lba(e, q_idx, cur_l);
                    if (cur_lba != lba_4k + pairs) {
                        // Non-contiguous wrap under !use_contig: write this single paired sector separately after batch
                        memcpy(sec_buf + static_cast<size_t>(pairs) * MFLASH_U_SECTOR_BYTES,
                               e->h_pf_bounce + static_cast<size_t>(i) * MFLASH_U_INT4_BLOCK_BYTES,
                               2ULL * MFLASH_U_INT4_BLOCK_BYTES);
                        lba_layer[cur_l] = cur_lba;
                        lba_layer[cur_l + 1] = cur_lba;
                        extra_lba = cur_lba;
                        wrote_extra = true;
                        i += 2U;
                        break;
                    }
                    memcpy(sec_buf + static_cast<size_t>(pairs) * MFLASH_U_SECTOR_BYTES,
                           e->h_pf_bounce + static_cast<size_t>(i) * MFLASH_U_INT4_BLOCK_BYTES,
                           2ULL * MFLASH_U_INT4_BLOCK_BYTES);
                    lba_layer[cur_l] = cur_lba;
                    lba_layer[cur_l + 1] = cur_lba;
                    ++pairs;
                    i += 2U;
                }
                if (e->ssd_fd >= 0 && pairs > 0U) {
                    const ssize_t bytes = static_cast<ssize_t>(pairs) * static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES);
                    const ssize_t w = pwrite(e->ssd_fd, sec_buf, static_cast<size_t>(bytes),
                                             static_cast<off_t>(lba_4k) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                    if (w != bytes) return -errno;
                }
                if (e->ssd_fd >= 0 && wrote_extra) {
                    const ssize_t w = pwrite(e->ssd_fd,
                                             sec_buf + static_cast<size_t>(pairs) * MFLASH_U_SECTOR_BYTES,
                                             MFLASH_U_SECTOR_BYTES,
                                             static_cast<off_t>(extra_lba) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                    if (w != static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES)) return -errno;
                }
            } else {
                // Trailing even block: zero-pad sector on NVMe AND seed Int4SectorPairer for decode partner
                const uint8_t *ev_ptr = e->h_pf_bounce + static_cast<size_t>(i) * MFLASH_U_INT4_BLOCK_BYTES;
                e->sector_pairer.seed_prefill_trailing_even(req_slot, q_idx, lidx, ev_ptr);
                if (e->ssd_fd >= 0) {
                    memcpy(sec_buf, ev_ptr, MFLASH_U_INT4_BLOCK_BYTES);
                    memset(sec_buf + MFLASH_U_INT4_BLOCK_BYTES, 0, MFLASH_U_INT4_BLOCK_BYTES);
                    const ssize_t w = pwrite(e->ssd_fd, sec_buf, MFLASH_U_SECTOR_BYTES,
                                             static_cast<off_t>(lba_4k) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                    if (w != static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES)) return -errno;
                }
                lba_layer[lidx] = lba_4k;
                ++i;
            }
        }

        if (e->dram_slots_per_layer > 0U && e->h_dram_pool != nullptr) {
            const uint32_t i_start = (n_blks > e->dram_slots_per_layer) ? (n_blks - e->dram_slots_per_layer) : 0U;
            for (uint32_t k = i_start; k < n_blks; ++k) {
                const int32_t lidx = base_lidx + static_cast<int32_t>(k);
                const int32_t gslot = e->dram_policies[q_idx].alloc_and_insert(lidx, 0U, 1U, pt_layer, nullptr);
                if (gslot >= 0) {
                    memcpy(e->h_dram_pool + static_cast<size_t>(gslot) * MFLASH_U_INT4_BLOCK_BYTES,
                           e->h_pf_bounce + static_cast<size_t>(k) * MFLASH_U_INT4_BLOCK_BYTES,
                           MFLASH_U_INT4_BLOCK_BYTES);
                }
            }
        }
    }

    const int32_t end_blk = static_cast<int32_t>(start_blk + n_blks);
    if (end_blk > e->req_prefill_blks[req_slot]) e->req_prefill_blks[req_slot] = end_blk;
    if (end_blk > e->req_saved_blks[req_slot]) e->req_saved_blks[req_slot] = end_blk;

    // Warm Tier-0 HBM if free slots remain
    const uint32_t spl = e->hbm_slots_per_layer;
    if (d_fp8_blks_ptr != 0ULL && e->hbm_free_cursor[q_idx] + n_blks <= spl) {
        const uint32_t local0 = e->hbm_free_cursor[q_idx];
        const uint32_t gslot0 = static_cast<uint32_t>(q_idx) * spl + local0;
        cudaMemcpyAsync(e->d_hbm_pool + static_cast<size_t>(gslot0) * MFLASH_U_FP8_BLOCK_BYTES,
                        reinterpret_cast<const void *>(static_cast<uintptr_t>(d_fp8_blks_ptr)),
                        static_cast<size_t>(n_blks) * MFLASH_U_FP8_BLOCK_BYTES,
                        cudaMemcpyDeviceToDevice, st);
        for (uint32_t i = 0; i < n_blks; ++i) {
            const uint32_t gslot = gslot0 + i;
            const int32_t bid = static_cast<int32_t>(start_blk + i);
            const int32_t lidx = base + bid;
            e->dram_policies[q_idx].remove_logical(lidx, pt_layer, nullptr);
            e->hbm_meta[gslot] = {lidx, 0U, 0ULL, 2U, static_cast<uint8_t>((bid < 16) ? 1U : 0U), {}};
            pt_layer[lidx] = static_cast<int32_t>(gslot);
        }
        e->hbm_free_cursor[q_idx] += n_blks;
    }
    return 0;
}

void mflash_u_add_prefill_hotness(
    void *handle,
    int32_t req_slot,
    int q_idx,
    const uint32_t *h_blk_counts,
    uint32_t n_blks,
    uint32_t weight
) {
    if (!handle || !h_blk_counts || n_blks == 0U || weight == 0U) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (req_slot <= 0 || static_cast<uint32_t>(req_slot) >= e->max_bs || q_idx < 0 || static_cast<uint32_t>(q_idx) >= e->num_qsa_layers) return;
    const int32_t base = e->req_base_blk[req_slot];
    if (base < 0 || static_cast<uint32_t>(base) >= e->max_logical_blks) return;
    const uint32_t lim = std::min<uint32_t>(n_blks, e->max_logical_blks - static_cast<uint32_t>(base));
    uint32_t *hot_layer = &e->h_prefill_hotness[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    for (uint32_t bid = 0; bid < lim; ++bid) {
        const uint32_t c = h_blk_counts[bid];
        if (c > 0U) {
            const uint64_t v = static_cast<uint64_t>(hot_layer[base + static_cast<int32_t>(bid)]) +
                               static_cast<uint64_t>(c) * static_cast<uint64_t>(weight);
            hot_layer[base + static_cast<int32_t>(bid)] = (v > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<uint32_t>(v);
        }
    }
}

int mflash_u_read_selected_prefill(
    void *handle,
    int32_t req_slot,
    int q_idx,
    const int32_t *h_bids,
    uint32_t n_bids,
    uint64_t d_out_bf16_ptr,
    uint64_t stream_ptr
) {
    if (!handle || !h_bids) return -EINVAL;
    if (n_bids == 0U) return 0;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (req_slot <= 0 || static_cast<uint32_t>(req_slot) >= e->max_bs || q_idx < 0 || static_cast<uint32_t>(q_idx) >= e->num_qsa_layers) {
        return -EINVAL;
    }
    const int32_t base = e->req_base_blk[req_slot];
    if (base < 0) return -EINVAL;
    sync_lut_if_needed(e);

    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    const int32_t *pt_layer = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];

    const size_t raw_bytes = static_cast<size_t>(n_bids) * e->dram_slot_bytes;
    if (ensure_pf_bounce(e, raw_bytes) != 0) return -ENOMEM;

    struct SelMiss { uint32_t lba; uint32_t out_idx; uint32_t sub; };
    std::vector<SelMiss> ssd_items;
    ssd_items.reserve(n_bids);
    std::vector<int32_t> lidxs(n_bids);

    for (uint32_t i = 0; i < n_bids; ++i) {
        const int32_t lidx = base + h_bids[i];
        lidxs[i] = lidx;
        if (lidx < 0 || static_cast<uint32_t>(lidx) >= e->max_logical_blks) return -EINVAL;
        const int32_t pte = pt_layer[lidx];
        if (pte >= 0 && (pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0 && e->h_dram_pool != nullptr) {
            const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
            memcpy(e->h_pf_bounce + static_cast<size_t>(i) * e->dram_slot_bytes,
                   e->h_dram_pool + static_cast<size_t>(gslot) * e->dram_slot_bytes,
                   e->dram_slot_bytes);
        } else {
            const uint32_t sub = (e->payload_fmt == FMT_SYM_INT4_2K) ? (static_cast<uint32_t>(lidx) & 1U) : 0U;
            ssd_items.push_back({lba_layer[lidx], i, sub});
        }
    }

    if (!ssd_items.empty()) {
        std::sort(ssd_items.begin(), ssd_items.end(),
                  [](const SelMiss &a, const SelMiss &b) { return a.lba < b.lba; });
        const uint32_t n_ssd = static_cast<uint32_t>(ssd_items.size());
        const uint32_t chunk_lim = std::min<uint32_t>(static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER), 32768U);
        uint32_t off = 0U;
        while (off < n_ssd) {
            const uint32_t cur = std::min<uint32_t>(chunk_lim, n_ssd - off);
            e->spans_tmp.clear();
            uint32_t stg_sec = 0U;
            std::vector<uint32_t> sec_offs(cur);
            for (uint32_t i = 0; i < cur; ) {
                const uint32_t lba0 = ssd_items[off + i].lba;
                uint32_t j = i;
                while (j + 1U < cur) {
                    const uint32_t nlba = ssd_items[off + j + 1U].lba;
                    const uint32_t plba = ssd_items[off + j].lba;
                    if (nlba < plba || (nlba - plba) > 1U || (nlba - lba0 + 1U) > 64U) break;
                    ++j;
                }
                const uint32_t n_sec = (ssd_items[off + j].lba - lba0) + 1U;
                for (uint32_t t = i; t <= j; ++t) {
                    sec_offs[t] = stg_sec + (ssd_items[off + t].lba - lba0);
                }
                e->spans_tmp.push_back({lba0, stg_sec, n_sec});
                stg_sec += n_sec;
                i = j + 1U;
            }
            const int rc = parallel_uring_read_spans(e, e->spans_tmp.data(), static_cast<uint32_t>(e->spans_tmp.size()), e->h_staging, 0U, true);
            if (rc != 0) return rc;
            for (uint32_t i = 0; i < cur; ++i) {
                const uint32_t out_idx = ssd_items[off + i].out_idx;
                const uint8_t *src = e->h_staging + static_cast<size_t>(sec_offs[i]) * MFLASH_U_SECTOR_BYTES +
                                     (e->payload_fmt == FMT_SYM_INT4_2K ? static_cast<size_t>(ssd_items[off + i].sub) * MFLASH_U_INT4_BLOCK_BYTES : 0ULL);
                memcpy(e->h_pf_bounce + static_cast<size_t>(out_idx) * e->dram_slot_bytes, src, e->dram_slot_bytes);
            }
            off += cur;
        }
    }

    if (e->pf_read_scratch_bytes < raw_bytes) {
        if (e->d_pf_read_scratch) { cudaFree(e->d_pf_read_scratch); e->d_pf_read_scratch = nullptr; e->pf_read_scratch_bytes = 0ULL; }
        if (cudaMalloc(reinterpret_cast<void **>(&e->d_pf_read_scratch), raw_bytes) != cudaSuccess) return -ENOMEM;
        e->pf_read_scratch_bytes = raw_bytes;
    }
    cudaMemcpyAsync(e->d_pf_read_scratch, e->h_pf_bounce, raw_bytes, cudaMemcpyHostToDevice, st);

    if (e->payload_fmt == FMT_FP8_4K) {
        unified_fp8_blks_to_bf16_kernel<<<n_bids, 256, 0, st>>>(
            n_bids, e->d_fp8_lut, e->d_pf_read_scratch, reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d_out_bf16_ptr))
        );
    } else {
        if (e->pf_lidx_cap < n_bids) {
            if (e->d_pf_lidxs) { cudaFree(e->d_pf_lidxs); e->d_pf_lidxs = nullptr; e->pf_lidx_cap = 0ULL; }
            if (cudaMalloc(reinterpret_cast<void **>(&e->d_pf_lidxs), n_bids * sizeof(int32_t)) != cudaSuccess) return -ENOMEM;
            e->pf_lidx_cap = n_bids;
        }
        cudaMemcpyAsync(e->d_pf_lidxs, lidxs.data(), n_bids * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        unified_int4_blks_to_bf16_kernel<<<n_bids, 256, 0, st>>>(
            q_idx, n_bids, e->max_logical_blks, e->d_pf_lidxs, e->d_pf_read_scratch,
            e->d_logical_scales, reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d_out_bf16_ptr))
        );
    }
    cudaStreamSynchronize(st);
    return 0;
}

static void drain_flush_ring_only(MFlashUnifiedEngine *e) {
    cudaDeviceSynchronize();
    e->flush_force_drain.store(true, std::memory_order_release);
    while (e->flush_cons_idx.load(std::memory_order_acquire) < e->flush_prod_idx.load(std::memory_order_acquire)) {
        CPU_PAUSE();
    }
    e->flush_force_drain.store(false, std::memory_order_release);
}

int mflash_u_prepare_decode(
    void *handle,
    const int32_t *active_req_slots,
    int num_reqs,
    int reserve_decode_blks_per_req,
    int force_spill_mode
) {
    if (!handle) return ROUTE_IDLE;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    // Drain pending background writes without clearing seeded trailing prefill even halves.
    drain_flush_ring_only(e);
    sync_lut_if_needed(e);

    int32_t total_prefill_blks = 0;
    for (int i = 0; i < num_reqs; ++i) {
        const int32_t rs = active_req_slots[i];
        if (rs > 0 && static_cast<uint32_t>(rs) < e->max_bs) {
            total_prefill_blks += e->req_prefill_blks[rs];
        }
    }

    const uint32_t spl = e->hbm_slots_per_layer;
    const int32_t reserve_tot = std::max(0, num_reqs) * std::max(0, reserve_decode_blks_per_req);
    const bool fits_hbm = (force_spill_mode == 0) &&
                          ((total_prefill_blks + reserve_tot) <= static_cast<int32_t>(spl)) &&
                          (reserve_tot <= static_cast<int32_t>(e->decode_free_per_layer));

    const uint32_t dec_res = static_cast<uint32_t>(reserve_tot);
    const bool can_direct_uva = (!fits_hbm) && (force_spill_mode == 0) &&
                                (e->dram_slots_per_layer > 0U) && (e->h_dram_pool != nullptr) &&
                                (dec_res <= std::min<uint32_t>(e->decode_free_per_layer, (spl > 256U) ? (spl - 256U) : 0U)) &&
                                (static_cast<uint64_t>(total_prefill_blks) <= static_cast<uint64_t>(spl - dec_res) + static_cast<uint64_t>(e->dram_slots_per_layer));

    cudaMemcpy(e->d_req_base_blk, e->req_base_blk, MFLASH_U_MAX_BS * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(e->d_layer_bypass, 0, e->num_qsa_layers * sizeof(uint32_t));
    cudaMemset(e->d_layer_was_dirty, 0, e->num_qsa_layers * sizeof(uint32_t));
    cudaMemset(e->d_flush_pending, 0, e->num_qsa_layers * sizeof(uint32_t));
    if (e->d_p1_woke_cpu) cudaMemset(e->d_p1_woke_cpu, 0, e->num_qsa_layers * sizeof(uint32_t));
    if (e->d_dram_touched_bits && e->touched_words > 0U) {
        cudaMemset(e->d_dram_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->touched_words * sizeof(uint32_t));
    }
    if (e->h_dram_touched_bits && e->touched_words > 0U) {
        memset(e->h_dram_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->touched_words * sizeof(uint32_t));
    }
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        e->h_doorbells[q].host_pt_dirty = 0U;
        e->h_doorbells[q].touched_dirty_flag = 0U;
        e->h_doorbells[q].pt_delta_count = 0U;
        e->delta_builders[q].reset();
    }

    const bool is_int4 = (e->payload_fmt == FMT_SYM_INT4_2K);

    auto upload_hbm_from_host_raw = [&](int q_idx, const std::vector<int32_t> &lidxs, const std::vector<uint32_t> &hslots, const uint8_t *host_buf) {
        const uint32_t cnt = static_cast<uint32_t>(lidxs.size());
        if (cnt == 0U) return;
        if (!is_int4) {
            for (uint32_t i = 0; i < cnt; ++i) {
                cudaMemcpy(e->d_hbm_pool + static_cast<size_t>(hslots[i]) * MFLASH_U_FP8_BLOCK_BYTES,
                           host_buf + static_cast<size_t>(i) * MFLASH_U_FP8_BLOCK_BYTES,
                           MFLASH_U_FP8_BLOCK_BYTES, cudaMemcpyHostToDevice);
            }
        } else {
            const size_t raw_b = static_cast<size_t>(cnt) * MFLASH_U_INT4_BLOCK_BYTES;
            if (e->pf_int4_scratch_bytes < raw_b) {
                if (e->d_pf_int4_scratch) { cudaFree(e->d_pf_int4_scratch); e->d_pf_int4_scratch = nullptr; e->pf_int4_scratch_bytes = 0ULL; }
                if (cudaMalloc(reinterpret_cast<void **>(&e->d_pf_int4_scratch), raw_b) != cudaSuccess) return;
                e->pf_int4_scratch_bytes = raw_b;
            }
            if (e->pf_lidx_cap < cnt) {
                if (e->d_pf_lidxs) { cudaFree(e->d_pf_lidxs); e->d_pf_lidxs = nullptr; e->pf_lidx_cap = 0ULL; }
                if (cudaMalloc(reinterpret_cast<void **>(&e->d_pf_lidxs), cnt * sizeof(int32_t)) != cudaSuccess) return;
                e->pf_lidx_cap = cnt;
            }
            if (e->pf_hslots_cap < cnt) {
                if (e->d_pf_hslots) { cudaFree(e->d_pf_hslots); e->d_pf_hslots = nullptr; e->pf_hslots_cap = 0ULL; }
                if (cudaMalloc(reinterpret_cast<void **>(&e->d_pf_hslots), cnt * sizeof(uint32_t)) != cudaSuccess) return;
                e->pf_hslots_cap = cnt;
            }
            cudaMemcpy(e->d_pf_int4_scratch, host_buf, raw_b, cudaMemcpyHostToDevice);
            cudaMemcpy(e->d_pf_lidxs, lidxs.data(), cnt * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(e->d_pf_hslots, hslots.data(), cnt * sizeof(uint32_t), cudaMemcpyHostToDevice);
            unified_int4_to_hbm_fp8_kernel<<<cnt, 256>>>(
                q_idx, cnt, e->max_logical_blks, e->d_pf_lidxs, e->d_pf_hslots,
                e->d_pf_int4_scratch, e->d_logical_scales, e->d_hbm_pool
            );
            cudaDeviceSynchronize();
        }
    };

    auto load_missing_hbm_blocks = [&](int q_idx, const std::vector<MissReq> &reqs, const std::vector<int32_t> &dram_gslots) {
        if (reqs.empty()) return;
        const uint32_t nm = static_cast<uint32_t>(reqs.size());
        std::vector<int32_t> dram_lidxs;
        std::vector<uint32_t> dram_hslots;
        std::vector<uint8_t> dram_raw;
        std::vector<MissReq> ssd_reqs;

        for (uint32_t i = 0; i < nm; ++i) {
            if (dram_gslots[i] >= 0 && e->h_dram_pool != nullptr) {
                dram_lidxs.push_back(reqs[i].logical_idx);
                dram_hslots.push_back(reqs[i].hbm_slot);
                const size_t prev_sz = dram_raw.size();
                dram_raw.resize(prev_sz + e->dram_slot_bytes);
                memcpy(dram_raw.data() + prev_sz,
                       e->h_dram_pool + static_cast<size_t>(dram_gslots[i]) * e->dram_slot_bytes,
                       e->dram_slot_bytes);
            } else {
                ssd_reqs.push_back(reqs[i]);
            }
        }
        if (!dram_lidxs.empty()) {
            upload_hbm_from_host_raw(q_idx, dram_lidxs, dram_hslots, dram_raw.data());
        }
        if (!ssd_reqs.empty()) {
            const uint32_t n_ssd = static_cast<uint32_t>(ssd_reqs.size());
            std::sort(ssd_reqs.begin(), ssd_reqs.end(),
                      [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });
            const uint32_t chunk_lim = std::min<uint32_t>(static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER), 16384U);
            uint32_t off = 0U;
            std::vector<int32_t> slidxs;
            std::vector<uint32_t> shslots;
            std::vector<uint8_t> sraw;
            while (off < n_ssd) {
                const uint32_t cur = std::min<uint32_t>(chunk_lim, n_ssd - off);
                e->spans_tmp.clear();
                uint32_t stg_sec = 0U;
                std::vector<uint32_t> sec_offs(cur);
                for (uint32_t i = 0; i < cur; ) {
                    const uint32_t lba0 = ssd_reqs[off + i].lba;
                    uint32_t j = i;
                    while (j + 1U < cur) {
                        const uint32_t nlba = ssd_reqs[off + j + 1U].lba;
                        const uint32_t plba = ssd_reqs[off + j].lba;
                        if (nlba < plba || (nlba - plba) > 1U || (nlba - lba0 + 1U) > 32U) break;
                        ++j;
                    }
                    const uint32_t run = (ssd_reqs[off + j].lba - lba0) + 1U;
                    for (uint32_t t = i; t <= j; ++t) sec_offs[t] = stg_sec + (ssd_reqs[off + t].lba - lba0);
                    e->spans_tmp.push_back({lba0, stg_sec, run});
                    stg_sec += run;
                    i = j + 1U;
                }
                parallel_uring_read_spans(e, e->spans_tmp.data(), static_cast<uint32_t>(e->spans_tmp.size()), e->h_staging, 0U, true);
                slidxs.resize(cur);
                shslots.resize(cur);
                sraw.resize(static_cast<size_t>(cur) * e->dram_slot_bytes);
                for (uint32_t i = 0; i < cur; ++i) {
                    slidxs[i] = ssd_reqs[off + i].logical_idx;
                    shslots[i] = ssd_reqs[off + i].hbm_slot;
                    const uint8_t *src = e->h_staging + static_cast<size_t>(sec_offs[i]) * MFLASH_U_SECTOR_BYTES +
                                         (is_int4 ? static_cast<size_t>(ssd_reqs[off + i].lba_sub) * MFLASH_U_INT4_BLOCK_BYTES : 0ULL);
                    memcpy(sraw.data() + static_cast<size_t>(i) * e->dram_slot_bytes, src, e->dram_slot_bytes);
                }
                upload_hbm_from_host_raw(q_idx, slidxs, shslots, sraw.data());
                off += cur;
            }
        }
    };

    memset(e->d_spec_hbm_ext, 0, sizeof(e->d_spec_hbm_ext));
    cudaMemset(e->d_decode_free_pool, 0xFF, static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_DECODE_FREE * sizeof(uint32_t));

    if (fits_hbm) {
        std::vector<uint32_t> free_slots_tmp(MFLASH_U_MAX_DECODE_FREE, 0xFFFFFFFFU);
        for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
            int32_t *pt_layer = &e->h_page_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
            const uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
            e->miss_reqs_tmp.clear();
            std::vector<int32_t> dram_gslots;
            for (int r = 0; r < num_reqs; ++r) {
                const int32_t rs = active_req_slots[r];
                if (rs <= 0 || static_cast<uint32_t>(rs) >= e->max_bs) continue;
                const int32_t nblks = e->req_prefill_blks[rs];
                const int32_t base = e->req_base_blk[rs];
                for (int32_t bid = 0; bid < nblks; ++bid) {
                    const int32_t lidx = base + bid;
                    const int32_t pte = pt_layer[lidx];
                    if (pte < 0 || (pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0) {
                        const int32_t dg = (pte >= 0 && (pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0)
                            ? (pte & MFLASH_U_PTE_SLOT_MASK)
                            : -1;
                        e->dram_policies[q].remove_logical(lidx, pt_layer, nullptr);
                        const uint32_t gslot = q * spl + (e->hbm_free_cursor[q]++);
                        e->hbm_meta[gslot] = {lidx, 0U, 0ULL, 2U, static_cast<uint8_t>((bid < 16) ? 1U : 0U), {}};
                        pt_layer[lidx] = static_cast<int32_t>(gslot);
                        const uint32_t sub = is_int4 ? (static_cast<uint32_t>(lidx) & 1U) : 0U;
                        e->miss_reqs_tmp.push_back({lba_layer[lidx], gslot, lidx, sub});
                        dram_gslots.push_back(dg);
                    }
                }
            }
            load_missing_hbm_blocks(static_cast<int>(q), e->miss_reqs_tmp, dram_gslots);

            const uint32_t rem = (spl > e->hbm_free_cursor[q]) ? (spl - e->hbm_free_cursor[q]) : 0U;
            const uint32_t cnt = std::min<uint32_t>(rem, e->decode_free_per_layer);
            for (uint32_t k = 0; k < cnt; ++k) free_slots_tmp[k] = q * spl + e->hbm_free_cursor[q] + k;
            cudaMemcpy(e->d_decode_free_pool + static_cast<size_t>(q) * MFLASH_U_MAX_DECODE_FREE,
                       free_slots_tmp.data(), cnt * sizeof(uint32_t), cudaMemcpyHostToDevice);
        }
        cudaMemset(e->d_decode_free_head, 0, e->num_qsa_layers * sizeof(uint32_t));
        cudaMemcpy(e->d_page_table, e->h_page_table.data(),
                   static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t), cudaMemcpyHostToDevice);
        e->prepared_route = ROUTE_HBM_ONLY;
        mflash_u_set_idle(handle, 0);
        return ROUTE_HBM_ONLY;
    }

    // Balanced Per-Request Hot-Zone HBM Population + Exclusive Tier-1 DRAM Repack
    const uint32_t eff_spl = can_direct_uva ? (spl - dec_res) : spl;
    const uint32_t usable_spl = can_direct_uva
        ? eff_spl
        : ((e->dram_slots_per_layer > 0U) ? ((spl > 512U) ? (spl - 512U) : spl) : ((spl > 64U) ? (spl - 64U) : spl));

    std::vector<uint32_t> m5_free_tmp(dec_res);
    std::vector<int32_t> keep_bids;
    std::vector<MissReq> dram_fill_reqs;

    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        int32_t *pt_layer = &e->h_page_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
        const uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
        uint8_t *ac_layer = &e->h_access_cnt[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
        const uint32_t *hot_layer = &e->h_prefill_hotness[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];

        // Snapshot previous DRAM residency BEFORE clearing HBM entries in pt_layer
        std::vector<int32_t> prev_dram_gslot(e->max_logical_blks, -1);
        for (uint32_t lidx = 0; lidx < e->max_logical_blks; ++lidx) {
            if (pt_layer[lidx] >= 0 && (pt_layer[lidx] & MFLASH_U_PTE_TIER_DRAM_BIT) != 0) {
                prev_dram_gslot[lidx] = pt_layer[lidx] & MFLASH_U_PTE_SLOT_MASK;
            } else {
                pt_layer[lidx] = -1;
            }
        }
        std::fill(ac_layer, ac_layer + e->max_logical_blks, 0U);
        clear_spec_map_for_layer(e, static_cast<int>(q));
        e->p1_spans_tmp[q].clear();
        for (uint32_t k = 0; k < spl; ++k) e->hbm_meta[static_cast<size_t>(q) * spl + k] = HbmSlotMeta{};
        e->hbm_free_cursor[q] = 0U;
        e->hbm_clock_hand[q] = 0U;

        const uint32_t quota = (num_reqs > 0) ? (usable_spl / static_cast<uint32_t>(num_reqs)) : usable_spl;
        e->miss_reqs_tmp.clear();
        std::vector<int32_t> hbm_dram_gslots;

        for (int r = 0; r < num_reqs; ++r) {
            const int32_t rs = active_req_slots[r];
            if (rs <= 0 || static_cast<uint32_t>(rs) >= e->max_bs) continue;
            const int32_t nblks = e->req_prefill_blks[rs];
            const int32_t base = e->req_base_blk[rs];
            if (nblks <= 0) continue;

            keep_bids.clear();
            const int32_t cap_r = std::min<int32_t>(static_cast<int32_t>(quota), nblks);
            bool has_hot = false;
            for (int32_t bid = 0; bid < nblks; ++bid) {
                if (hot_layer[base + bid] > 0U) { has_hot = true; break; }
            }
            int32_t n_sink = 0;
            int32_t tail_start = nblks;
            if (has_hot) {
                n_sink = std::min(std::min(nblks, 32), std::max(16, cap_r / 16));
                n_sink = std::min(n_sink, cap_r);
                for (int32_t bid = 0; bid < n_sink; ++bid) keep_bids.push_back(bid);

                const int32_t tail_cap = (num_reqs == 1) ? 4096 : 256;
                const int32_t n_tail = std::min(std::max(0, nblks - n_sink), std::min(cap_r - n_sink, tail_cap));
                tail_start = nblks - n_tail;
                for (int32_t bid = tail_start; bid < nblks; ++bid) keep_bids.push_back(bid);

                const int32_t n_mid_want = cap_r - static_cast<int32_t>(keep_bids.size());
                const int32_t mid_len = tail_start - n_sink;
                if (n_mid_want > 0 && mid_len > 0) {
                    std::vector<std::pair<uint32_t, int32_t>> mid_cands;
                    mid_cands.reserve(static_cast<size_t>(mid_len));
                    for (int32_t bid = n_sink; bid < tail_start; ++bid) {
                        mid_cands.push_back({hot_layer[base + bid], bid});
                    }
                    if (static_cast<int32_t>(mid_cands.size()) > n_mid_want) {
                        std::nth_element(
                            mid_cands.begin(), mid_cands.begin() + n_mid_want, mid_cands.end(),
                            [](const auto &a, const auto &b) {
                                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                            }
                        );
                    }
                    const int32_t take = std::min<int32_t>(n_mid_want, static_cast<int32_t>(mid_cands.size()));
                    for (int32_t k = 0; k < take; ++k) keep_bids.push_back(mid_cands[k].second);
                }
            } else {
                n_sink = std::min(std::min(nblks, 64), std::max(16, cap_r / 8));
                n_sink = std::min(n_sink, cap_r);
                for (int32_t bid = 0; bid < n_sink; ++bid) keep_bids.push_back(bid);

                const int32_t rem_r = cap_r - n_sink;
                const int32_t tail_cap = (num_reqs == 1) ? 16384 : 4096;
                const int32_t n_tail = std::min(std::min((rem_r * 3) / 5, tail_cap), std::max(0, nblks - n_sink));
                tail_start = nblks - n_tail;
                for (int32_t bid = tail_start; bid < nblks; ++bid) keep_bids.push_back(bid);

                const int32_t n_mid_want = cap_r - static_cast<int32_t>(keep_bids.size());
                const int32_t mid_len = tail_start - n_sink;
                if (n_mid_want > 0 && mid_len > 0) {
                    for (int32_t k = 0; k < n_mid_want; ++k) {
                        keep_bids.push_back(n_sink + static_cast<int32_t>((static_cast<int64_t>(k) * mid_len) / n_mid_want));
                    }
                }
            }

            for (int32_t bid : keep_bids) {
                if (e->hbm_free_cursor[q] >= eff_spl) break;
                const int32_t lidx = base + bid;
                if (pt_layer[lidx] >= 0 && (pt_layer[lidx] & MFLASH_U_PTE_TIER_DRAM_BIT) == 0) continue;

                const int32_t dg = prev_dram_gslot[lidx];
                e->dram_policies[q].remove_logical(lidx, pt_layer, nullptr);
                const uint32_t gslot = q * spl + (e->hbm_free_cursor[q]++);
                const uint8_t freq = (bid < n_sink) ? 3U : ((bid >= tail_start || (has_hot && hot_layer[lidx] > 0U)) ? 2U : 1U);
                const uint8_t pin = (bid < 16) ? 1U : 0U;
                e->hbm_meta[gslot] = {lidx, 0U, 0ULL, freq, pin, {}};
                pt_layer[lidx] = static_cast<int32_t>(gslot);
                ac_layer[lidx] = 2U;
                const uint32_t sub = is_int4 ? (static_cast<uint32_t>(lidx) & 1U) : 0U;
                e->miss_reqs_tmp.push_back({lba_layer[lidx], gslot, lidx, sub});
                hbm_dram_gslots.push_back(dg);
            }
            if (has_hot) {
                for (int32_t bid = 0; bid < nblks; ++bid) {
                    const int32_t lidx = base + bid;
                    if (pt_layer[lidx] < 0 && hot_layer[lidx] >= 2U) ac_layer[lidx] = 1U;
                }
            }
        }

        load_missing_hbm_blocks(static_cast<int>(q), e->miss_reqs_tmp, hbm_dram_gslots);

        // Backfill freed Tier-1 DRAM slots sequentially from SSD so HBM U DRAM maximizes coverage
        if (e->dram_slots_per_layer > 0U && e->h_dram_pool != nullptr) {
            e->host_pin_seq += 1U;
            if (e->host_pin_seq == 0U) e->host_pin_seq = 1U;
            const uint32_t keep_pin = e->host_pin_seq;
            dram_fill_reqs.clear();
            uint32_t active_in_dram = 0U;
            for (int r = 0; r < num_reqs; ++r) {
                const int32_t rs = active_req_slots[r];
                if (rs <= 0 || static_cast<uint32_t>(rs) >= e->max_bs) continue;
                const int32_t nblks = e->req_prefill_blks[rs];
                const int32_t base = e->req_base_blk[rs];
                for (int32_t bid = 0; bid < nblks; ++bid) {
                    const int32_t lidx = base + bid;
                    const int32_t pte = pt_layer[lidx];
                    if (pte >= 0 && (pte & MFLASH_U_PTE_TIER_DRAM_BIT) == 0) continue; // in HBM
                    if (pte >= 0 && (pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0) {
                        // Refresh pin on active DRAM block
                        e->dram_policies[q].alloc_and_insert(lidx, keep_pin, 1U, pt_layer, nullptr);
                        ++active_in_dram;
                    } else {
                        const uint32_t sub = is_int4 ? (static_cast<uint32_t>(lidx) & 1U) : 0U;
                        dram_fill_reqs.push_back({lba_layer[lidx], 0U, lidx, sub});
                    }
                }
            }

            const uint32_t vspl = e->dram_slots_per_layer;
            const uint32_t fill_cap = (vspl > active_in_dram) ? (vspl - active_in_dram) : 0U;
            uint32_t n_miss = static_cast<uint32_t>(dram_fill_reqs.size());
            if (n_miss > 0U && fill_cap > 0U) {
                if (n_miss > fill_cap) {
                    bool any_hot_dram = false;
                    for (const auto &mr : dram_fill_reqs) {
                        if (hot_layer[mr.logical_idx] > 0U) { any_hot_dram = true; break; }
                    }
                    if (any_hot_dram) {
                        std::nth_element(
                            dram_fill_reqs.begin(), dram_fill_reqs.begin() + fill_cap, dram_fill_reqs.end(),
                            [hot_layer](const MissReq &a, const MissReq &b) {
                                const uint32_t ha = hot_layer[a.logical_idx];
                                const uint32_t hb = hot_layer[b.logical_idx];
                                return (ha != hb) ? (ha > hb) : (a.logical_idx < b.logical_idx);
                            }
                        );
                        dram_fill_reqs.resize(fill_cap);
                        n_miss = fill_cap;
                    } else {
                        std::vector<MissReq> sampled;
                        sampled.reserve(fill_cap);
                        for (uint32_t k = 0; k < fill_cap; ++k) {
                            const uint32_t idx = static_cast<uint32_t>((static_cast<uint64_t>(k) * n_miss) / fill_cap);
                            sampled.push_back(dram_fill_reqs[idx]);
                        }
                        dram_fill_reqs.swap(sampled);
                        n_miss = fill_cap;
                    }
                }
                std::sort(dram_fill_reqs.begin(), dram_fill_reqs.end(),
                          [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });
                const uint32_t chunk_lim = std::min<uint32_t>(static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER), 16384U);
                uint32_t off = 0U;
                while (off < n_miss) {
                    const uint32_t cur = std::min<uint32_t>(chunk_lim, n_miss - off);
                    e->spans_tmp.clear();
                    uint32_t stg_sec = 0U;
                    std::vector<uint32_t> sec_offs(cur);
                    for (uint32_t i = 0; i < cur; ) {
                        const uint32_t lba0 = dram_fill_reqs[off + i].lba;
                        uint32_t j = i;
                        while (j + 1U < cur) {
                            const uint32_t nlba = dram_fill_reqs[off + j + 1U].lba;
                            const uint32_t plba = dram_fill_reqs[off + j].lba;
                            if (nlba < plba || (nlba - plba) > 1U || (nlba - lba0 + 1U) > 32U) break;
                            ++j;
                        }
                        const uint32_t run = (dram_fill_reqs[off + j].lba - lba0) + 1U;
                        for (uint32_t t = i; t <= j; ++t) sec_offs[t] = stg_sec + (dram_fill_reqs[off + t].lba - lba0);
                        e->spans_tmp.push_back({lba0, stg_sec, run});
                        stg_sec += run;
                        i = j + 1U;
                    }
                    parallel_uring_read_spans(e, e->spans_tmp.data(), static_cast<uint32_t>(e->spans_tmp.size()), e->h_staging, 0U, true);
                    for (uint32_t i = 0; i < cur; ++i) {
                        const int32_t lidx = dram_fill_reqs[off + i].logical_idx;
                        if (pt_layer[lidx] < 0) {
                            const int32_t gslot = e->dram_policies[q].alloc_and_insert(lidx, keep_pin, 1U, pt_layer, nullptr);
                            if (gslot >= 0) {
                                const uint8_t *src = e->h_staging + static_cast<size_t>(sec_offs[i]) * MFLASH_U_SECTOR_BYTES +
                                                     (is_int4 ? static_cast<size_t>(dram_fill_reqs[off + i].lba_sub) * MFLASH_U_INT4_BLOCK_BYTES : 0ULL);
                                memcpy(e->h_dram_pool + static_cast<size_t>(gslot) * e->dram_slot_bytes, src, e->dram_slot_bytes);
                            }
                        }
                    }
                    off += cur;
                }
            }
        }

        if (can_direct_uva && dec_res > 0U) {
            for (uint32_t k = 0; k < dec_res; ++k) m5_free_tmp[k] = q * spl + eff_spl + k;
            cudaMemcpy(e->d_decode_free_pool + static_cast<size_t>(q) * MFLASH_U_MAX_DECODE_FREE,
                       m5_free_tmp.data(), dec_res * sizeof(uint32_t), cudaMemcpyHostToDevice);
        }
    }

    bool actually_direct_uva = can_direct_uva;
    if (actually_direct_uva) {
        for (uint32_t q = 0; q < e->num_qsa_layers && actually_direct_uva; ++q) {
            const int32_t *pt_layer = &e->h_page_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
            for (int r = 0; r < num_reqs && actually_direct_uva; ++r) {
                const int32_t rs = active_req_slots[r];
                if (rs <= 0 || static_cast<uint32_t>(rs) >= e->max_bs) continue;
                const int32_t nblks = e->req_prefill_blks[rs];
                const int32_t base = e->req_base_blk[rs];
                for (int32_t bid = 0; bid < nblks; ++bid) {
                    if (pt_layer[base + bid] < 0) {
                        actually_direct_uva = false;
                        break;
                    }
                }
            }
        }
    }

    if (e->d_spec_slot) cudaMemset(e->d_spec_slot, 0xFF, static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t));
    if (e->d_spec_prev_lidx && e->spec_hbm_slots_per_bank > 0U) {
        cudaMemset(e->d_spec_prev_lidx, 0xFF, static_cast<size_t>(e->num_qsa_layers) * e->spec_hbm_slots_per_bank * sizeof(int32_t));
    }
    if (e->d_cur_spec_mc) cudaMemset(e->d_cur_spec_mc, 0, e->num_qsa_layers * sizeof(uint32_t));
    if (e->d_p1_dram_cnt) cudaMemset(e->d_p1_dram_cnt, 0, e->num_qsa_layers * sizeof(uint32_t));
    if (e->d_p1_ssd_cnt) cudaMemset(e->d_p1_ssd_cnt, 0, e->num_qsa_layers * sizeof(uint32_t));
    if (e->d_p1_woke_cpu) cudaMemset(e->d_p1_woke_cpu, 0, e->num_qsa_layers * sizeof(uint32_t));
    cudaMemcpy(e->d_page_table, e->h_page_table.data(),
               static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (actually_direct_uva) {
        cudaMemset(e->d_decode_free_head, 0, e->num_qsa_layers * sizeof(uint32_t));
        e->prepared_route = ROUTE_DIRECT_UVA;
        mflash_u_set_idle(handle, 0);
        return ROUTE_DIRECT_UVA;
    }

    e->prepared_route = ROUTE_TRITIER_SPILL;
    mflash_u_set_idle(handle, 0);
    return ROUTE_TRITIER_SPILL;
}

void mflash_u_apply_residency_bias(
    void *handle,
    int q_idx,
    int bs,
    int num_cands,
    int is_spec,
    uint64_t d_scores_ptr,
    uint64_t d_cand_bids_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t d_seq_lens_ptr,
    uint64_t stream_ptr
) {
    if (!handle || bs <= 0 || num_cands <= 0 || d_scores_ptr == 0ULL) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= e->num_qsa_layers) return;

    // Phase 2 M1 Convention #2 + Anti-Regression Invariant #3:
    //  - is_spec == 0: ONLY active for SEL_LOOKAHEAD_SINGLE (PROFILE_EXACT Layer L MUST stay unbiased!)
    //  - is_spec == 1: ONLY active for SEL_EXACT_TWOPASS Pure-NVMe (dram_slots_per_layer == 0)
    const float *d_bias = nullptr;
    if (is_spec == 0) {
        if (e->sel_mode != SEL_LOOKAHEAD_SINGLE) return;
        d_bias = e->d_residency_bias;
    } else {
        if (e->sel_mode != SEL_EXACT_TWOPASS || e->dram_slots_per_layer > 0U || e->spec_hbm_slots_per_bank == 0U) return;
        d_bias = e->d_spec_bonus_scale;
    }

    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int32_t *d_req_slots = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_req_slots_ptr));
    const int32_t *d_seq_lens = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_seq_lens_ptr));
    const int32_t *d_cand_bids = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_cand_bids_ptr));
    float *d_scores = reinterpret_cast<float *>(static_cast<uintptr_t>(d_scores_ptr));

    const int n_chunks = (num_cands >= 16384 && e->d_bias_partial_sum != nullptr && e->d_bias_partial_cnt != nullptr &&
                          bs <= static_cast<int>(e->max_bs))
        ? ((bs <= 8) ? MFLASH_U_BIAS_CHUNKS : 8)
        : 1;
    if (n_chunks > 1) {
        const dim3 grid(static_cast<unsigned>(bs), static_cast<unsigned>(n_chunks), 1U);
        unified_residency_bias_reduce_kernel<<<grid, 256, 0, st>>>(
            bs, num_cands, n_chunks, is_spec,
            d_bias, d_req_slots, e->d_req_base_blk, d_seq_lens, d_cand_bids,
            d_scores, e->d_bias_partial_sum, e->d_bias_partial_cnt
        );
        unified_residency_bias_apply_kernel<<<grid, 256, 0, st>>>(
            q_idx, bs, num_cands, n_chunks, is_spec, e->max_logical_blks,
            d_bias, e->d_page_table, e->d_req_base_blk, d_req_slots, d_seq_lens, d_cand_bids,
            e->d_bias_partial_sum, e->d_bias_partial_cnt, d_scores
        );
    } else {
        unified_add_residency_bias_kernel<<<static_cast<unsigned>(bs), 256, 0, st>>>(
            q_idx, bs, num_cands, is_spec, e->max_logical_blks,
            d_bias, e->d_page_table, e->d_req_base_blk,
            d_req_slots, d_seq_lens, d_cand_bids, d_scores
        );
    }
}

void mflash_u_post_phase1(
    void *handle,
    int q_idx,
    int bs,
    int k_stride,
    int logits_stride,
    uint64_t d_blk_ids_ptr,
    uint64_t d_logits_ptr,
    uint64_t d_comp_lens_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t d_seq_lens_ptr,
    uint64_t d_hbm_spec_out_ptr,
    uint64_t s_main_ptr,
    uint64_t s_uva_ptr
) {
    if (!handle || bs <= 0) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= e->num_qsa_layers) return;
    if (e->sel_mode != SEL_EXACT_TWOPASS || e->spec_hbm_slots_per_bank == 0U || e->d_spec_hbm == nullptr) return;

    sync_lut_if_needed(e);
    cudaStream_t s_main = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s_main_ptr));
    cudaStream_t s_uva = (s_uva_ptr != 0ULL) ? reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s_uva_ptr)) : e->s_uva;

    const int bank = q_idx & 1;
    // Phase 2 M1 Convention #3: d_hbm_spec_out_ptr == 0 uses internal d_spec_hbm double buffer
    uint8_t *d_spec_ext = (d_hbm_spec_out_ptr != 0ULL)
        ? reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(d_hbm_spec_out_ptr))
        : nullptr;
    e->d_spec_hbm_ext[q_idx] = d_spec_ext;
    uint8_t *d_spec_hbm_bank = (d_spec_ext != nullptr)
        ? d_spec_ext
        : (e->d_spec_hbm + static_cast<size_t>(bank) * e->spec_hbm_slots_per_bank * MFLASH_U_FP8_BLOCK_BYTES);
    const uint4 *d_spec_stg_bank = reinterpret_cast<const uint4 *>(
        e->d_spec_staging + static_cast<size_t>(bank) * e->spec_hbm_slots_per_bank * MFLASH_U_SECTOR_BYTES);

    unified_p1_clear_kernel<<<1, 256, 0, s_main>>>(
        q_idx, e->max_logical_blks, e->spec_hbm_slots_per_bank, e->d_mode,
        e->d_p1_dram_cnt, e->d_p1_ssd_cnt, e->d_p1_woke_cpu,
        e->d_cur_spec_mc, e->d_spec_prev_lidx, e->d_spec_slot
    );

    unified_p1_select_and_route_kernel<<<static_cast<unsigned>(bs), MFLASH_U_TOPK_BLKS, 0, s_main>>>(
        q_idx, bs, k_stride, logits_stride, e->max_logical_blks, e->spec_hbm_slots_per_bank, e->dram_slots_per_layer,
        e->d_mode, e->d_k_pre, e->d_spec_bonus_scale, e->d_page_table, e->d_req_base_blk,
        reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_req_slots_ptr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(d_logits_ptr)),
        reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_blk_ids_ptr)),
        reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_comp_lens_ptr)),
        reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_seq_lens_ptr)),
        e->d_dram_touched_bits, e->d_spec_slot, e->d_spec_prev_lidx, e->d_cur_spec_mc,
        e->d_p1_dram_cnt, e->d_p1_ssd_cnt,
        e->d_p1_dram_worklist,
        e->d_doorbells
    );

    unified_p1_ring_doorbell_kernel<<<1, 256, 0, s_main>>>(
        q_idx, bs, e->spec_hbm_slots_per_bank, e->d_mode, e->d_k_pre,
        e->d_p1_dram_cnt, e->d_p1_ssd_cnt, e->d_p1_woke_cpu,
        reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_req_slots_ptr)),
        reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_seq_lens_ptr)),
        e->d_spec_layer_seq, e->d_doorbells
    );

    // Fork s_uva asynchronously for Phase 1 DRAM->d_spec_hbm direct copy + NVMe staging scatter
    cudaEventRecord(e->ev_p1_start[q_idx], s_main);
    cudaStreamWaitEvent(s_uva, e->ev_p1_start[q_idx], 0);

    if (e->dram_slots_per_layer > 0U && e->d_dram_pool != nullptr) {
        unified_uva_gather_kernel<FMT_FP8_4K><<<e->uva_ctas, 256, 0, s_uva>>>(
            q_idx, 0, e->max_logical_blks, e->d_fp8_lut,
            e->d_p1_dram_cnt + q_idx,
            e->d_p1_dram_worklist + static_cast<size_t>(q_idx) * e->spec_hbm_slots_per_bank,
            e->d_dram_pool, nullptr, d_spec_hbm_bank, nullptr, nullptr
        );
    }

    unified_p1_wait_cpu_kernel<<<1, 1, 0, s_uva>>>(
        q_idx, e->spec_hbm_slots_per_bank, e->d_mode, e->d_p1_woke_cpu,
        e->d_spec_layer_seq, e->d_doorbells, e->d_cur_spec_mc, e->d_timeout_flag
    );
    unified_p1_scatter_staging_kernel<<<256, 256, 0, s_uva>>>(
        q_idx, e->spec_hbm_slots_per_bank, e->d_mode, e->d_p1_woke_cpu,
        e->d_cur_spec_mc, e->d_doorbells, d_spec_stg_bank, reinterpret_cast<uint4 *>(d_spec_hbm_bank)
    );
    cudaEventRecord(e->ev_p1_done[q_idx], s_uva);
}

void mflash_u_post_layer(
    void *handle,
    int q_idx,
    int bs,
    int k_stride,
    uint64_t d_blk_ids_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t d_seq_lens_ptr,
    uint64_t s_main_ptr,
    uint64_t s_uva_ptr
) {
    if (!handle || bs <= 0) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= e->num_qsa_layers) return;
    (void)s_uva_ptr;

    cudaStream_t s_main = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s_main_ptr));
    cudaStream_t s_uva = (s_uva_ptr != 0ULL) ? reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s_uva_ptr)) : e->s_uva;
    const int32_t *d_bids = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_blk_ids_ptr));
    const int32_t *d_reqs = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_req_slots_ptr));
    const int32_t *d_seqs = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_seq_lens_ptr));

    const bool la_fp8_staged = (e->sel_mode == SEL_LOOKAHEAD_SINGLE && e->payload_fmt == FMT_FP8_4K &&
                                e->dram_slots_per_layer > 0U && e->d_spec_hbm != nullptr && e->spec_hbm_slots_per_bank > 0U);
    const uint32_t total_la_hbm_slots = la_fp8_staged ? (2U * e->spec_hbm_slots_per_bank) : 0U;

    unified_reset_layer_work_kernel<<<1, 1, 0, s_main>>>(
        q_idx, e->d_dram_work_count, e->d_nvme_miss_count,
        e->d_tmp_hbm_cnt, e->d_tmp_dram_cnt, e->d_tmp_spec_cnt
    );

    unified_classify_and_route_kernel<<<static_cast<unsigned>(bs), 256, 0, s_main>>>(
        q_idx, bs, k_stride, static_cast<int>(e->sel_mode), e->max_logical_blks, e->dram_slots_per_layer,
        total_la_hbm_slots,
        e->d_mode, d_bids, d_reqs, d_seqs, e->d_req_base_blk, e->d_page_table, e->d_spec_slot,
        e->d_layer_blk_ids, e->d_dram_touched_bits, e->d_cur_valid_counts,
        e->d_cur_resolved_slots, e->d_cur_resolved_lidxs,
        e->d_dram_worklist, e->d_dram_work_count, e->d_nvme_miss_count,
        e->d_tmp_hbm_cnt, e->d_tmp_dram_cnt, e->d_tmp_spec_cnt
    );

    uint32_t *d_tbits_l = (e->d_dram_touched_bits != nullptr && e->touched_words > 0U)
        ? (e->d_dram_touched_bits + static_cast<size_t>(q_idx) * e->touched_words)
        : nullptr;
    uint32_t *h_tbits_l = (e->d_host_dram_touched_bits != nullptr && e->touched_words > 0U)
        ? (e->d_host_dram_touched_bits + static_cast<size_t>(q_idx) * e->touched_words)
        : nullptr;

    unified_ring_doorbell_and_flush_bitmap_kernel<<<1, 256, 0, s_main>>>(
        q_idx, bs, e->touched_words, e->d_mode, e->d_nvme_miss_count, e->d_flush_pending, e->d_p1_woke_cpu,
        d_tbits_l, h_tbits_l, e->d_layer_blk_ids, d_reqs, d_seqs,
        e->d_layer_seq, e->d_doorbells, e->d_layer_bypass, e->d_layer_was_dirty,
        e->d_tmp_hbm_cnt, e->d_tmp_dram_cnt, e->d_tmp_spec_cnt,
        e->d_stat_hbm_hits, e->d_stat_dram_hits, e->d_stat_spec_hits, e->d_stat_gpu_bypass_steps
    );

    // L-3 async 256-CTA s_uva FP8 staging for PROFILE_APPROX_FP8 (hidden behind 3 GDN+MoE layers)
    if (la_fp8_staged) {
        cudaEventRecord(e->ev_p2_uva_start[q_idx], s_main);
        cudaStreamWaitEvent(s_uva, e->ev_p2_uva_start[q_idx], 0);
        unified_filter_uva_work_if_dirty_kernel<<<1, 1, 0, s_uva>>>(q_idx, e->d_layer_was_dirty, e->d_dram_work_count);
        unified_uva_gather_kernel<FMT_FP8_4K><<<e->uva_ctas, 256, 0, s_uva>>>(
            q_idx, 0, e->max_logical_blks, e->d_fp8_lut,
            e->d_dram_work_count, e->d_dram_worklist, e->d_dram_pool,
            nullptr, e->d_spec_hbm, nullptr, nullptr
        );
        cudaEventRecord(e->ev_p2_uva_done[q_idx], s_uva);
    }
}

void mflash_u_finish_and_pack(
    void *handle,
    int q_idx,
    int bs,
    int stride,
    int spec_fork_enabled,
    uint64_t d_k_new_ptr,
    uint64_t d_v_new_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t d_seq_lens_ptr,
    uint64_t d_packed_k_ptr,
    uint64_t d_packed_v_ptr,
    uint64_t d_valid_counts_ptr,
    uint64_t s_main_ptr,
    uint64_t s_uva_ptr
) {
    if (!handle || bs <= 0) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= e->num_qsa_layers) return;

    sync_lut_if_needed(e);
    cudaStream_t s_main = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s_main_ptr));
    cudaStream_t s_uva = (s_uva_ptr != 0ULL) ? reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s_uva_ptr)) : e->s_uva;

    const bool la_fp8_staged = (e->sel_mode == SEL_LOOKAHEAD_SINGLE && e->payload_fmt == FMT_FP8_4K &&
                                e->dram_slots_per_layer > 0U && e->d_spec_hbm != nullptr && e->spec_hbm_slots_per_bank > 0U);
    const bool use_p2_uva = (e->dram_slots_per_layer > 0U && e->d_dram_pool != nullptr);
    if (spec_fork_enabled == 0) {
        e->d_spec_hbm_ext[q_idx] = nullptr;
    }
    const int bank = q_idx & 1;
    const uint8_t *d_st_bank = e->d_staging + static_cast<size_t>(bank) * MFLASH_U_MAX_MISS_PER_LAYER * MFLASH_U_SECTOR_BYTES;
    const uint8_t *d_spec_hbm_bank = la_fp8_staged
        ? e->d_spec_hbm
        : ((e->d_spec_hbm_ext[q_idx] != nullptr)
            ? e->d_spec_hbm_ext[q_idx]
            : ((e->d_spec_hbm != nullptr)
                ? (e->d_spec_hbm + static_cast<size_t>(bank) * e->spec_hbm_slots_per_bank * MFLASH_U_FP8_BLOCK_BYTES)
                : nullptr));
    uint16_t *packed_k = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d_packed_k_ptr));
    uint16_t *packed_v = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d_packed_v_ptr));
    const int32_t *d_reqs = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_req_slots_ptr));
    const int32_t *d_seqs = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_seq_lens_ptr));

    // Phase 2 M1 Convention #3: guard Dual CUDA Graph against dangling wait on Phase 1 event
    if (spec_fork_enabled != 0 && e->sel_mode == SEL_EXACT_TWOPASS && e->spec_hbm_slots_per_bank > 0U && e->d_spec_hbm != nullptr) {
        cudaStreamWaitEvent(s_main, e->ev_p1_done[q_idx], 0);
    }
    // Join L-3 async s_uva FP8 staging (already hidden behind 3 GDN+MoE layers) into s_main
    if (la_fp8_staged) {
        cudaStreamWaitEvent(s_main, e->ev_p2_uva_done[q_idx], 0);
    }

    // Fork 256-CTA Direct-UVA Gather asynchronously on s_uva (only when Tier-1 DRAM is active)
    if (use_p2_uva) {
        cudaEventRecord(e->ev_p2_uva_start[q_idx], s_main);
        cudaStreamWaitEvent(s_uva, e->ev_p2_uva_start[q_idx], 0);
        unified_filter_uva_work_if_dirty_kernel<<<1, 1, 0, s_uva>>>(q_idx, e->d_layer_was_dirty, e->d_dram_work_count);
        if (e->payload_fmt == FMT_FP8_4K) {
            unified_uva_gather_kernel<FMT_FP8_4K><<<e->uva_ctas, 256, 0, s_uva>>>(
                q_idx, stride, e->max_logical_blks, e->d_fp8_lut,
                e->d_dram_work_count, e->d_dram_worklist, e->d_dram_pool,
                nullptr, nullptr, packed_k, packed_v
            );
        } else {
            unified_uva_gather_kernel<FMT_SYM_INT4_2K><<<e->uva_ctas, 256, 0, s_uva>>>(
                q_idx, stride, e->max_logical_blks, e->d_fp8_lut,
                e->d_dram_work_count, e->d_dram_worklist, e->d_dram_pool,
                e->d_logical_scales, nullptr, packed_k, packed_v
            );
        }
        cudaEventRecord(e->ev_p2_uva_done[q_idx], s_uva);
    }

    // Parallel on s_main: wait CPU ready (if not bypassed) + patch PtDelta + scatter HBM + pack HBM/Staging/Tail
    unified_wait_and_patch_pt_kernel<<<static_cast<unsigned>(bs), 256, 0, s_main>>>(
        q_idx, bs, e->max_logical_blks, la_fp8_staged ? 1 : 0, e->d_mode, e->d_layer_bypass, e->d_layer_was_dirty, e->d_layer_seq, e->d_doorbells,
        e->d_wait_ns, e->d_steps, e->d_timeout_flag,
        e->d_cur_miss_count, e->d_cur_valid_counts,
        e->d_cur_miss_dst, e->d_cur_miss_src, e->d_cur_resolved_slots,
        e->d_page_table, e->d_flush_pending
    );

    unified_scatter_to_hbm_kernel<<<1024, 256, 0, s_main>>>(
        e->d_mode, e->d_timeout_flag, e->d_cur_miss_count, e->d_cur_miss_dst, e->d_cur_miss_src,
        reinterpret_cast<const uint4 *>(d_st_bank),
        reinterpret_cast<const uint4 *>(e->d_dram_pool),
        reinterpret_cast<const uint4 *>(d_spec_hbm_bank),
        reinterpret_cast<uint4 *>(e->d_hbm_pool)
    );

    const dim3 grid(static_cast<unsigned>(bs), static_cast<unsigned>(MFLASH_U_TOPK_BLKS + 1), 1U);
    if (e->payload_fmt == FMT_FP8_4K) {
        unified_pack_and_tail_kernel<FMT_FP8_4K><<<grid, 256, 0, s_main>>>(
            q_idx, stride, e->max_logical_blks, e->decode_free_per_layer,
            e->d_mode, e->d_fp8_lut, e->d_layer_was_dirty, e->d_doorbells,
            e->d_cur_valid_counts, e->d_cur_resolved_slots, e->d_cur_resolved_lidxs,
            e->d_hbm_pool, e->d_dram_pool, d_spec_hbm_bank, d_st_bank, e->d_logical_scales, e->d_tail_kv,
            e->d_page_table, e->d_req_base_blk, e->d_decode_free_head, e->d_decode_free_pool,
            reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d_k_new_ptr)),
            reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d_v_new_ptr)),
            d_reqs, d_seqs, packed_k, packed_v,
            reinterpret_cast<int32_t *>(static_cast<uintptr_t>(d_valid_counts_ptr)),
            e->d_flush_pending
        );
    } else {
        unified_pack_and_tail_kernel<FMT_SYM_INT4_2K><<<grid, 256, 0, s_main>>>(
            q_idx, stride, e->max_logical_blks, e->decode_free_per_layer,
            e->d_mode, e->d_fp8_lut, e->d_layer_was_dirty, e->d_doorbells,
            e->d_cur_valid_counts, e->d_cur_resolved_slots, e->d_cur_resolved_lidxs,
            e->d_hbm_pool, e->d_dram_pool, d_spec_hbm_bank, d_st_bank, e->d_logical_scales, e->d_tail_kv,
            e->d_page_table, e->d_req_base_blk, e->d_decode_free_head, e->d_decode_free_pool,
            reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d_k_new_ptr)),
            reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d_v_new_ptr)),
            d_reqs, d_seqs, packed_k, packed_v,
            reinterpret_cast<int32_t *>(static_cast<uintptr_t>(d_valid_counts_ptr)),
            e->d_flush_pending
        );
    }

    if (use_p2_uva) {
        unified_timestamp_kernel<<<1, 1, 0, s_main>>>(q_idx, 0, e->d_mode, e->d_uva_t0_ns, e->d_uva_wait_ns);
        cudaStreamWaitEvent(s_main, e->ev_p2_uva_done[q_idx], 0);
        unified_timestamp_kernel<<<1, 1, 0, s_main>>>(q_idx, 1, e->d_mode, e->d_uva_t0_ns, e->d_uva_wait_ns);
    }
}

void mflash_u_drain_flushes(void *handle) {
    if (!handle) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    cudaDeviceSynchronize();
    if (e->poller_started && !e->stop_flag.load(std::memory_order_acquire)) {
        e->drain_mb_ack.store(false, std::memory_order_release);
        e->drain_mb_req.store(true, std::memory_order_release);
        while (!e->drain_mb_ack.load(std::memory_order_acquire) &&
               !e->stop_flag.load(std::memory_order_acquire)) {
            CPU_PAUSE();
        }
    } else {
        for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
            drain_layer_flushes(e, static_cast<int>(q), e->host_pin_seq, &e->h_doorbells[q], false);
        }
    }
    if (e->payload_fmt == FMT_SYM_INT4_2K) {
        const uint32_t stride_lba = mflash_u_lba_stride(e->payload_fmt, e->max_logical_blks);
        const bool use_contig = (static_cast<uint64_t>(e->num_qsa_layers) * static_cast<uint64_t>(stride_lba) <= e->num_ssd_sectors);
        e->sector_pairer.drain_dangling_halves([&](int32_t req_slot, int32_t q_idx, int32_t ev_lidx, uint32_t lba_4k, const uint8_t *sector_4k) {
            (void)req_slot;
            int32_t *pt_layer = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
            uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
            uint32_t dst_lba = lba_4k;
            if (!use_contig && ev_lidx >= 0 && static_cast<uint32_t>(ev_lidx) < e->max_logical_blks) {
                dst_lba = (lba_layer[ev_lidx] != 0xFFFFFFFFU)
                    ? lba_layer[ev_lidx]
                    : contiguous_or_alloc_lba(e, q_idx, ev_lidx);
                lba_layer[ev_lidx] = dst_lba;
            }
            e->dram_policies[q_idx].unpin_logical(ev_lidx, pt_layer);
            enqueue_async_flush(e, dst_lba, sector_4k);
        });
    }
    drain_flush_ring_only(e);
}

int mflash_u_save_session(void *handle, int32_t req_slot, const char *meta_path) {
    if (!handle || !meta_path) return -EINVAL;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (req_slot <= 0 || static_cast<uint32_t>(req_slot) >= e->max_bs) return -EINVAL;

    mflash_u_drain_flushes(handle);

    const int32_t base = e->req_base_blk[req_slot];
    if (base < 0) return -EINVAL;
    int32_t nblks = std::max(e->req_prefill_blks[req_slot], e->req_saved_blks[req_slot]);

    // Persist any GPU-direct decode blocks written into d_decode_free_pool (ROUTE_HBM_ONLY / ROUTE_DIRECT_UVA)
    if (static_cast<uint32_t>(base + nblks) < e->max_logical_blks) {
        const uint32_t max_rem = e->max_logical_blks - static_cast<uint32_t>(base);
        const uint32_t scan_lim = std::min<uint32_t>(max_rem, static_cast<uint32_t>(nblks) + MFLASH_U_MAX_DECODE_FREE);
        if (scan_lim > static_cast<uint32_t>(nblks)) {
            const uint32_t span = scan_lim - static_cast<uint32_t>(nblks);
            std::vector<int32_t> d_pt_tail(span);
            alignas(4096) uint8_t fp8_4k[MFLASH_U_FP8_BLOCK_BYTES];
            const uint32_t stride_lba = mflash_u_lba_stride(e->payload_fmt, e->max_logical_blks);
            const bool use_contig = (static_cast<uint64_t>(e->num_qsa_layers) * static_cast<uint64_t>(stride_lba) <= e->num_ssd_sectors);
            for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
                uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
                const int32_t *d_pt_src = e->d_page_table + static_cast<size_t>(q) * e->max_logical_blks + static_cast<size_t>(base + nblks);
                cudaMemcpy(d_pt_tail.data(), d_pt_src, span * sizeof(int32_t), cudaMemcpyDeviceToHost);
                for (uint32_t off = 0; off < span; ++off) {
                    const int32_t pte = d_pt_tail[off];
                    const int32_t bid = nblks + static_cast<int32_t>(off);
                    const int32_t lidx = base + bid;
                    if (pte < 0 || (pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0 || lba_layer[lidx] != 0xFFFFFFFFU) continue;
                    const uint32_t hslot = static_cast<uint32_t>(pte);
                    cudaMemcpy(fp8_4k, e->d_hbm_pool + static_cast<size_t>(hslot) * MFLASH_U_FP8_BLOCK_BYTES,
                               MFLASH_U_FP8_BLOCK_BYTES, cudaMemcpyDeviceToHost);
                    uint32_t lba = 0U;
                    if (e->payload_fmt == FMT_SYM_INT4_2K && !use_contig && (lidx & 1) != 0 && bid > 0 && lba_layer[lidx - 1] != 0xFFFFFFFFU) {
                        lba = lba_layer[lidx - 1];
                    } else {
                        lba = contiguous_or_alloc_lba(e, static_cast<int>(q), lidx);
                    }
                    lba_layer[lidx] = lba;
                    if (bid + 1 > e->req_saved_blks[req_slot]) e->req_saved_blks[req_slot] = bid + 1;
                    if (e->payload_fmt == FMT_FP8_4K) {
                        if (e->ssd_fd >= 0) {
                            const ssize_t w = pwrite(e->ssd_fd, fp8_4k, MFLASH_U_SECTOR_BYTES,
                                                     static_cast<off_t>(lba) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                            if (w != static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES)) return -errno;
                        }
                    } else {
                        uint8_t int4_2k[MFLASH_U_INT4_BLOCK_BYTES];
                        __half sc16[MFLASH_U_INT4_SCALES_PER_BLK];
                        quantize_fp8_4k_to_int4_2k_cpu(fp8_4k, int4_2k, sc16);
                        if (!e->scales_on_hbm && e->h_logical_scales != nullptr) {
                            const size_t sc_off =
                                (static_cast<size_t>(q) * e->max_logical_blks + static_cast<size_t>(lidx)) * MFLASH_U_INT4_SCALES_PER_BLK;
                            memcpy(e->h_logical_scales + sc_off, sc16, MFLASH_U_INT4_SCALES_PER_BLK * sizeof(__half));
                        }
                        alignas(4096) uint8_t sector_4k[MFLASH_U_SECTOR_BYTES];
                        uint32_t flush_lba = 0U;
                        int32_t completed_even = -1;
                        if (e->sector_pairer.submit_decode_2k(req_slot, static_cast<int>(q), lidx, int4_2k, sector_4k, &flush_lba, &completed_even)) {
                            flush_lba = lba;
                            if (completed_even < 0 && (lidx & 1) != 0 && e->ssd_fd >= 0) {
                                alignas(4096) uint8_t prev_sec[MFLASH_U_SECTOR_BYTES];
                                if (pread(e->ssd_fd, prev_sec, MFLASH_U_SECTOR_BYTES,
                                          static_cast<off_t>(flush_lba) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES)) == static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES)) {
                                    memcpy(sector_4k, prev_sec, MFLASH_U_INT4_BLOCK_BYTES);
                                }
                            }
                            if (e->ssd_fd >= 0) {
                                const ssize_t w = pwrite(e->ssd_fd, sector_4k, MFLASH_U_SECTOR_BYTES,
                                                         static_cast<off_t>(flush_lba) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                                if (w != static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES)) return -errno;
                            }
                        }
                    }
                }
            }
            if (e->payload_fmt == FMT_SYM_INT4_2K) {
                int drain_err = 0;
                e->sector_pairer.drain_dangling_halves([&](int32_t rs, int32_t q_i, int32_t ev_lidx, uint32_t lba_4k, const uint8_t *sec_4k) {
                    (void)rs;
                    uint32_t *lba_l = &e->h_lba_table[static_cast<size_t>(q_i) * e->max_logical_blks];
                    const uint32_t dst_lba = (!use_contig && ev_lidx >= 0 && lba_l[ev_lidx] != 0xFFFFFFFFU) ? lba_l[ev_lidx] : lba_4k;
                    alignas(4096) uint8_t aligned_sec[MFLASH_U_SECTOR_BYTES];
                    memcpy(aligned_sec, sec_4k, MFLASH_U_SECTOR_BYTES);
                    if (e->ssd_fd >= 0) {
                        const ssize_t w = pwrite(e->ssd_fd, aligned_sec, MFLASH_U_SECTOR_BYTES,
                                                 static_cast<off_t>(dst_lba) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                        if (w != static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES) && drain_err == 0) drain_err = -errno;
                    }
                });
                if (drain_err != 0) return drain_err;
            }
            nblks = std::max(nblks, e->req_saved_blks[req_slot]);
        }
    }
    if (e->ssd_fd >= 0) fsync(e->ssd_fd);

    FILE *fp = fopen(meta_path, "wb");
    if (!fp) return -errno;
    const uint32_t magic = 0x4D465531U; // "MFU1"
    const int32_t fmt = static_cast<int32_t>(e->payload_fmt);
    fwrite(&magic, sizeof(uint32_t), 1, fp);
    fwrite(&fmt, sizeof(int32_t), 1, fp);
    fwrite(&e->num_qsa_layers, sizeof(uint32_t), 1, fp);
    fwrite(&nblks, sizeof(int32_t), 1, fp);
    fwrite(&e->ssd_cursor, sizeof(uint64_t), 1, fp);

    std::vector<__half> tmp_sc;
    if (e->payload_fmt == FMT_SYM_INT4_2K && nblks > 0) {
        tmp_sc.resize(static_cast<size_t>(nblks) * MFLASH_U_INT4_SCALES_PER_BLK);
    }

    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        const uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
        if (nblks > 0) fwrite(lba_layer + base, sizeof(uint32_t), static_cast<size_t>(nblks), fp);
        if (e->payload_fmt == FMT_SYM_INT4_2K && nblks > 0) {
            const size_t sc_off = (static_cast<size_t>(q) * e->max_logical_blks + static_cast<size_t>(base)) * MFLASH_U_INT4_SCALES_PER_BLK;
            if (e->scales_on_hbm) {
                cudaMemcpy(tmp_sc.data(), e->d_logical_scales + sc_off, tmp_sc.size() * sizeof(__half), cudaMemcpyDeviceToHost);
                fwrite(tmp_sc.data(), sizeof(__half), tmp_sc.size(), fp);
            } else if (e->h_logical_scales != nullptr) {
                fwrite(e->h_logical_scales + sc_off, sizeof(__half), tmp_sc.size(), fp);
            }
        }
    }
    fflush(fp);
    fsync(fileno(fp));
    fclose(fp);
    return 0;
}

int mflash_u_load_session(void *handle, int32_t req_slot, const char *meta_path, int32_t expected_max_tokens) {
    if (!handle || !meta_path) return -EINVAL;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (req_slot <= 0 || static_cast<uint32_t>(req_slot) >= e->max_bs) return -EINVAL;

    FILE *fp = fopen(meta_path, "rb");
    if (!fp) return -errno;
    uint32_t magic = 0U, num_layers = 0U;
    int32_t fmt = -1, nblks = 0;
    uint64_t ssd_cursor = 0ULL;
    if (fread(&magic, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&fmt, sizeof(int32_t), 1, fp) != 1 ||
        fread(&num_layers, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&nblks, sizeof(int32_t), 1, fp) != 1 ||
        fread(&ssd_cursor, sizeof(uint64_t), 1, fp) != 1 ||
        magic != 0x4D465531U || fmt != static_cast<int32_t>(e->payload_fmt) ||
        num_layers != e->num_qsa_layers || nblks < 0) {
        fclose(fp);
        return -EINVAL;
    }

    const int32_t needed_tokens = std::max<int32_t>(expected_max_tokens, nblks * 4 + 512);
    const int base = mflash_u_register_request(handle, req_slot, static_cast<uint32_t>(needed_tokens), -1);
    if (base < 0 || static_cast<uint32_t>(base + nblks) > e->max_logical_blks) {
        fclose(fp);
        return -ENOMEM;
    }

    std::vector<__half> tmp_sc;
    if (e->payload_fmt == FMT_SYM_INT4_2K && nblks > 0) {
        tmp_sc.resize(static_cast<size_t>(nblks) * MFLASH_U_INT4_SCALES_PER_BLK);
    }
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
        if (nblks > 0 && fread(lba_layer + base, sizeof(uint32_t), static_cast<size_t>(nblks), fp) != static_cast<size_t>(nblks)) {
            fclose(fp);
            return -EIO;
        }
        if (e->payload_fmt == FMT_SYM_INT4_2K && nblks > 0) {
            if (fread(tmp_sc.data(), sizeof(__half), tmp_sc.size(), fp) != tmp_sc.size()) {
                fclose(fp);
                return -EIO;
            }
            const size_t sc_off = (static_cast<size_t>(q) * e->max_logical_blks + static_cast<size_t>(base)) * MFLASH_U_INT4_SCALES_PER_BLK;
            if (e->scales_on_hbm) {
                cudaMemcpy(e->d_logical_scales + sc_off, tmp_sc.data(), tmp_sc.size() * sizeof(__half), cudaMemcpyHostToDevice);
            } else if (e->h_logical_scales != nullptr) {
                memcpy(e->h_logical_scales + sc_off, tmp_sc.data(), tmp_sc.size() * sizeof(__half));
            }
        }
    }
    e->req_prefill_blks[req_slot] = nblks;
    e->req_saved_blks[req_slot] = nblks;
    e->ssd_cursor = ssd_cursor;
    fclose(fp);
    return nblks;
}

void mflash_u_reset_stats(void *handle) {
    if (!handle) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    cudaDeviceSynchronize();
    cudaMemset(e->d_wait_ns, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_uva_t0_ns, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_uva_wait_ns, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_steps, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_stat_hbm_hits, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_stat_dram_hits, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_stat_spec_hits, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_stat_gpu_bypass_steps, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_timeout_flag, 0, sizeof(uint32_t));
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        e->h_doorbells[q].timeout_flag = 0U;
        e->dram_policies[q].stat_evictions = 0ULL;
        e->dram_policies[q].stat_ghost_hits = 0ULL;
    }
    e->stat_cpu_hbm_hits.store(0ULL);
    e->stat_cpu_dram_hits.store(0ULL);
    e->stat_cpu_spec_hits.store(0ULL);
    e->stat_spec_ssd_misses.store(0ULL);
    e->stat_delta_ssd_misses.store(0ULL);
    e->stat_hbm_evictions.store(0ULL);
    e->stat_spans.store(0ULL);
    e->stat_bg_lru_us.store(0.0);
    e->stat_bg_uring_us.store(0.0);
    e->stat_bg_flush_us.store(0.0);
}

void mflash_u_get_stats(void *handle, UnifiedStats *out_stats) {
    if (!handle || !out_stats) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    memset(out_stats, 0, sizeof(UnifiedStats));
    cudaDeviceSynchronize();

    uint64_t h_wn[MFLASH_U_NUM_QSA_LAYERS]{};
    uint64_t h_un[MFLASH_U_NUM_QSA_LAYERS]{};
    uint64_t h_st[MFLASH_U_NUM_QSA_LAYERS]{};
    uint64_t h_hh[MFLASH_U_NUM_QSA_LAYERS]{};
    uint64_t h_dh[MFLASH_U_NUM_QSA_LAYERS]{};
    uint64_t h_sh[MFLASH_U_NUM_QSA_LAYERS]{};
    uint64_t h_bp[MFLASH_U_NUM_QSA_LAYERS]{};
    uint32_t to_flag = 0U;

    cudaMemcpy(h_wn, e->d_wait_ns, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_un, e->d_uva_wait_ns, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_st, e->d_steps, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_hh, e->d_stat_hbm_hits, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dh, e->d_stat_dram_hits, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sh, e->d_stat_spec_hits, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bp, e->d_stat_gpu_bypass_steps, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&to_flag, e->d_timeout_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost);

    uint64_t sum_wn = 0ULL, sum_un = 0ULL, sum_st = 0ULL;
    uint64_t sum_hh = 0ULL, sum_dh = 0ULL, sum_sh = 0ULL, sum_bp = 0ULL;
    uint64_t dram_evicts = 0ULL, dram_ghosts = 0ULL;

    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        sum_wn += h_wn[q];
        sum_un += h_un[q];
        sum_st += h_st[q];
        sum_hh += h_hh[q];
        sum_dh += h_dh[q];
        sum_sh += h_sh[q];
        sum_bp += h_bp[q];
        to_flag |= e->h_doorbells[q].timeout_flag;
        dram_evicts += e->dram_policies[q].stat_evictions;
        dram_ghosts += e->dram_policies[q].stat_ghost_hits;
    }

    out_stats->decode_steps = sum_st;
    out_stats->hbm_hits = sum_hh + e->stat_cpu_hbm_hits.load();
    out_stats->dram_hits = sum_dh + e->stat_cpu_dram_hits.load();
    out_stats->spec_hits = sum_sh + e->stat_cpu_spec_hits.load();
    out_stats->spec_ssd_misses = e->stat_spec_ssd_misses.load();
    out_stats->delta_ssd_misses = e->stat_delta_ssd_misses.load();
    out_stats->nvme_misses = out_stats->spec_ssd_misses + out_stats->delta_ssd_misses;
    out_stats->io_spans = e->stat_spans.load();
    out_stats->gpu_bypass_steps = sum_bp;
    out_stats->evictions = dram_evicts + e->stat_hbm_evictions.load();
    out_stats->ghost_hits = dram_ghosts;
    out_stats->flush_enqueued = e->flush_seq_issued.load();
    out_stats->flush_completed = e->flush_seq_done.load();
    out_stats->timeout_flag = static_cast<uint64_t>(to_flag);
    out_stats->active_route = static_cast<int32_t>(e->active_route);
    out_stats->uring_caps =
        (e->rings[0].sqpoll ? MFLASH_U_URING_CAP_SQPOLL : 0U) |
        (e->rings[0].fixed_buf ? MFLASH_U_URING_CAP_FIXED_BUF : 0U) |
        (e->rings[0].fixed_file ? MFLASH_U_URING_CAP_FIXED_FILE : 0U);

    const double denom = static_cast<double>(std::max<uint64_t>(1ULL, sum_st));
    out_stats->uva_wait_ms_avg = (static_cast<double>(sum_un) / 1e6) / denom;
    out_stats->io_wait_ms_avg = (static_cast<double>(sum_wn) / 1e6) / denom;
    out_stats->flush_drain_ms_avg = (e->stat_bg_flush_us.load() / 1e3) / denom;
    out_stats->bg_lru_ms_avg = (e->stat_bg_lru_us.load() / 1e3) / denom;
}

} // extern "C"
