// Unified 3-Tier Exclusive L1/L2/NVMe Cache Engine (L1 GPU HBM ∩ L2 NUMA-0 Pinned DRAM = empty + Contiguous LBA NVMe)
// Pure 4 KiB FP8 KV payload over ABI v2 (src/mflash_unified.h).

#include "mflash_unified.h"
#include "unified/dram_eviction_policy.hpp"
#include "unified/ngram_ssd_engine.cuh"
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
#include <mutex>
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

__device__ __forceinline__ void u_st_volatile_sys_u32(volatile uint32_t *ptr, uint32_t val) {
    asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint64_t u_read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Internal compact GPU miss list structures (zero ABI impact on src/mflash_unified.h)
struct alignas(8) CompactMissItem {
    uint16_t b;
    uint16_t pos;
    int32_t lidx;
};

struct alignas(8) CompactResolvedSlot {
    uint16_t b;
    uint16_t pos;
    uint32_t resolved_slot;
};

struct alignas(4096) CompactLayerCtrl {
    volatile uint32_t miss_cnt;
    volatile uint32_t overflow;
    volatile uint32_t gpu_compact_eligible;
    volatile uint32_t use_compact;
    volatile uint32_t resolved_cnt;
    volatile uint32_t hbm_hits;
    volatile uint32_t dram_hits;
    uint32_t pad0;
    alignas(16) CompactMissItem misses[MFLASH_U_MAX_MISS_PER_LAYER];
    alignas(16) CompactResolvedSlot resolved[MFLASH_U_MAX_MISS_PER_LAYER];
};

// ======================== Unified Decode Kernels ========================

__global__ void unified_reset_layer_work_kernel(
    int q_idx,
    uint32_t *__restrict__ d_dram_work_count,
    uint32_t *__restrict__ d_nvme_miss_count,
    uint32_t *__restrict__ d_tmp_hbm_cnt,
    uint32_t *__restrict__ d_tmp_dram_cnt,
    CompactLayerCtrl *__restrict__ d_compact
) {
    *d_dram_work_count = 0U;
    *d_nvme_miss_count = 0U;
    d_tmp_hbm_cnt[q_idx] = 0U;
    d_tmp_dram_cnt[q_idx] = 0U;
    if (d_compact != nullptr) {
        CompactLayerCtrl *cl = &d_compact[q_idx];
        cl->miss_cnt = 0U;
        cl->overflow = 0U;
        cl->gpu_compact_eligible = 0U;
        cl->use_compact = 0U;
        cl->resolved_cnt = 0U;
    }
}

__global__ void unified_classify_and_route_kernel(
    int q_idx,
    int bs,
    int k_stride,
    uint32_t max_logical_blks,
    uint32_t dram_slots_per_layer,
    uint32_t hbm_slots_per_layer,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ blk_ids,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ d_page_table,
    int32_t *__restrict__ d_layer_blk_ids,
    uint32_t *__restrict__ d_dram_touched_bits,
    uint32_t *__restrict__ d_hbm_touched_bits,
    uint32_t *__restrict__ d_cur_valid_counts,
    uint32_t *__restrict__ d_cur_resolved_slots,
    int32_t *__restrict__ d_cur_resolved_lidxs,
    UnifiedDramWorkItem *__restrict__ d_dram_worklist,
    uint32_t *__restrict__ d_dram_work_count,
    uint32_t *__restrict__ d_nvme_miss_count,
    uint32_t *__restrict__ d_tmp_hbm_cnt,
    uint32_t *__restrict__ d_tmp_dram_cnt,
    CompactLayerCtrl *__restrict__ d_compact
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

    if (mode == CACHE_IDLE) {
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

    const uint32_t layer_vbase = static_cast<uint32_t>(q_idx) * dram_slots_per_layer;
    const uint32_t touched_words = (dram_slots_per_layer + 31U) >> 5;
    uint32_t *tbits_layer = (d_dram_touched_bits != nullptr && touched_words > 0U)
        ? (d_dram_touched_bits + static_cast<size_t>(q_idx) * static_cast<size_t>(touched_words))
        : nullptr;
    const uint32_t layer_hbase = static_cast<uint32_t>(q_idx) * hbm_slots_per_layer;
    const uint32_t hbm_touched_words = (hbm_slots_per_layer + 31U) >> 5;
    uint32_t *hbits_layer = (dram_slots_per_layer > 0U && d_hbm_touched_bits != nullptr && hbm_touched_words > 0U)
        ? (d_hbm_touched_bits + static_cast<size_t>(q_idx) * static_cast<size_t>(hbm_touched_words))
        : nullptr;

    auto resolve_one = [&](int32_t bid, uint32_t &out_slot, int32_t &out_lidx, uint8_t &kind) {
        // kind: 0=invalid, 1=hbm/tail, 3=dram, 4=nvme_miss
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
                        const uint32_t gslot = static_cast<uint32_t>(pte);
                        out_slot = gslot;
                        kind = 1;
                        if (hbits_layer != nullptr && gslot >= layer_hbase && gslot < layer_hbase + hbm_slots_per_layer) {
                            unified_touch_bitmap_set_dev(hbits_layer, gslot - layer_hbase);
                        }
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
    __shared__ uint32_t s_hbm_tot, s_nvme_tot;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t below = (lane == 0) ? 0U : ((1U << lane) - 1U);

    const uint32_t mv0 = __ballot_sync(0xFFFFFFFFU, v0), mv1 = __ballot_sync(0xFFFFFFFFU, v1);
    const uint32_t md0 = __ballot_sync(0xFFFFFFFFU, dm0), md1 = __ballot_sync(0xFFFFFFFFU, dm1);
    const int wv0 = __popc(mv0 & below), wv1 = __popc(mv1 & below);
    const int wd0 = __popc(md0 & below), wd1 = __popc(md1 & below);

    const uint32_t mh = __ballot_sync(0xFFFFFFFFU, k0 == 1), mh1 = __ballot_sync(0xFFFFFFFFU, k1 == 1);
    const uint32_t mn = __ballot_sync(0xFFFFFFFFU, k0 == 4), mn1 = __ballot_sync(0xFFFFFFFFU, k1 == 4);

    if (tid == 0) { s_hbm_tot = 0; s_nvme_tot = 0; }
    if (lane == 31) {
        s_v0[warp] = static_cast<uint16_t>(__popc(mv0));
        s_v1[warp] = static_cast<uint16_t>(__popc(mv1));
        s_d0[warp] = static_cast<uint16_t>(__popc(md0));
        s_d1[warp] = static_cast<uint16_t>(__popc(md1));
    }
    __syncthreads();

    if (lane == 0) {
        const uint32_t ch = static_cast<uint32_t>(__popc(mh) + __popc(mh1));
        const uint32_t cn = static_cast<uint32_t>(__popc(mn) + __popc(mn1));
        if (ch) atomicAdd(&s_hbm_tot, ch);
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
    }
    __syncthreads();

    CompactLayerCtrl *cl_ptr = (d_compact != nullptr) ? &d_compact[q_idx] : nullptr;
    if (v0) {
        const uint32_t p0 = static_cast<uint32_t>(s_v0[warp]) + static_cast<uint32_t>(wv0);
        const size_t idx0 = static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS + p0;
        if (dm0) {
            const uint32_t wi = s_dram_base + static_cast<uint32_t>(s_d0[warp]) + static_cast<uint32_t>(wd0);
            d_dram_worklist[wi] = UnifiedDramWorkItem{
                static_cast<uint16_t>(b),
                static_cast<uint16_t>(p0),
                r0 & MFLASH_U_PTE_SLOT_MASK,
                l0,
                0xFFFFFFFFU
            };
        } else if (k0 == 4 && cl_ptr != nullptr) {
            const uint32_t ci = atomicAdd(const_cast<uint32_t *>(&cl_ptr->miss_cnt), 1U);
            if (ci < static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER)) {
                cl_ptr->misses[ci] = CompactMissItem{static_cast<uint16_t>(b), static_cast<uint16_t>(p0), l0};
            } else {
                cl_ptr->overflow = 1U;
            }
        }
        d_cur_resolved_slots[idx0] = r0;
        d_cur_resolved_lidxs[idx0] = l0;
    }
    if (v1) {
        const uint32_t p1 = static_cast<uint32_t>(s_v1[warp]) + static_cast<uint32_t>(wv1);
        const size_t idx1 = static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS + p1;
        if (dm1) {
            const uint32_t wi = s_dram_base + static_cast<uint32_t>(s_d1[warp]) + static_cast<uint32_t>(wd1);
            d_dram_worklist[wi] = UnifiedDramWorkItem{
                static_cast<uint16_t>(b),
                static_cast<uint16_t>(p1),
                r1 & MFLASH_U_PTE_SLOT_MASK,
                l1,
                0xFFFFFFFFU
            };
        } else if (k1 == 4 && cl_ptr != nullptr) {
            const uint32_t ci = atomicAdd(const_cast<uint32_t *>(&cl_ptr->miss_cnt), 1U);
            if (ci < static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER)) {
                cl_ptr->misses[ci] = CompactMissItem{static_cast<uint16_t>(b), static_cast<uint16_t>(p1), l1};
            } else {
                cl_ptr->overflow = 1U;
            }
        }
        d_cur_resolved_slots[idx1] = r1;
        d_cur_resolved_lidxs[idx1] = l1;
    }
}

__global__ void unified_ring_doorbell_and_flush_bitmap_kernel(
    int q_idx,
    int bs,
    uint32_t dram_slots_per_layer,
    uint32_t touched_words,
    uint32_t hbm_touched_words,
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_nvme_miss_count,
    const uint32_t *__restrict__ d_flush_pending,
    uint32_t *__restrict__ d_dram_touched_bits_layer,
    uint32_t *__restrict__ h_dram_touched_bits_layer,
    uint32_t *__restrict__ d_hbm_touched_bits_layer,
    uint32_t *__restrict__ h_hbm_touched_bits_layer,
    const int32_t *__restrict__ d_layer_blk_ids,
    const int32_t *__restrict__ req_slots,
    const int32_t *__restrict__ seq_lens,
    uint64_t *__restrict__ d_layer_seq,
    UnifiedLayerDoorbell *__restrict__ d_doorbells,
    uint32_t *__restrict__ d_layer_bypass,
    uint32_t *__restrict__ d_layer_was_dirty,
    const uint32_t *__restrict__ d_tmp_hbm_cnt,
    const uint32_t *__restrict__ d_tmp_dram_cnt,
    uint64_t *__restrict__ d_stat_hbm_hits,
    uint64_t *__restrict__ d_stat_dram_hits,
    uint64_t *__restrict__ d_stat_gpu_bypass_steps,
    CompactLayerCtrl *__restrict__ d_compact
) {
    const int mode = *d_mode;
    if (mode == CACHE_IDLE) return;
    const int tid = static_cast<int>(threadIdx.x);
    UnifiedLayerDoorbell *db = &d_doorbells[q_idx];

    if ((mode == CACHE_RESIDENT_L1 || mode == CACHE_RESIDENT_L1_L2) &&
        (*d_nvme_miss_count == 0U) &&
        (u_ld_volatile_sys_u32(&db->host_pt_dirty) == 0U) &&
        (d_flush_pending == nullptr || d_flush_pending[q_idx] == 0U)) {
        if (d_hbm_touched_bits_layer != nullptr && hbm_touched_words > 0U) {
            for (uint32_t w = static_cast<uint32_t>(tid); w < hbm_touched_words; w += blockDim.x) {
                if (d_hbm_touched_bits_layer[w] != 0U) d_hbm_touched_bits_layer[w] = 0U;
            }
        }
        if (tid == 0) {
            d_layer_bypass[q_idx] = 1U;
            d_layer_was_dirty[q_idx] = 0U;
            d_stat_hbm_hits[q_idx] += static_cast<uint64_t>(d_tmp_hbm_cnt[q_idx]);
            d_stat_dram_hits[q_idx] += static_cast<uint64_t>(d_tmp_dram_cnt[q_idx]);
            d_stat_gpu_bypass_steps[q_idx] += 1ULL;
        }
        return;
    }

    __shared__ uint32_t s_need_cpu;
    __shared__ uint32_t s_skip_blk_copy;
    CompactLayerCtrl *cl_ptr = (d_compact != nullptr) ? &d_compact[q_idx] : nullptr;
    if (tid == 0) {
        const uint32_t dirty = u_ld_volatile_sys_u32(&db->host_pt_dirty);
        d_layer_was_dirty[q_idx] = (dirty != 0U) ? 1U : 0U;
        const bool flush_pending = (d_flush_pending != nullptr && d_flush_pending[q_idx] != 0U);
        const bool need = (*d_nvme_miss_count > 0U) || (dirty != 0U) || flush_pending;
        s_need_cpu = need ? 1U : 0U;
        const bool compact_ok = !flush_pending && (dirty == 0U) &&
                                (dram_slots_per_layer > 0U) && (cl_ptr != nullptr) &&
                                (cl_ptr->overflow == 0U) &&
                                (cl_ptr->miss_cnt <= static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER));
        s_skip_blk_copy = compact_ok ? 1U : 0U;
        if (cl_ptr != nullptr) {
            cl_ptr->gpu_compact_eligible = compact_ok ? 1U : 0U;
            cl_ptr->hbm_hits = d_tmp_hbm_cnt[q_idx];
            cl_ptr->dram_hits = d_tmp_dram_cnt[q_idx];
        }
    }
    __syncthreads();

    if (s_need_cpu == 0U) {
        if (d_hbm_touched_bits_layer != nullptr && hbm_touched_words > 0U) {
            for (uint32_t w = static_cast<uint32_t>(tid); w < hbm_touched_words; w += blockDim.x) {
                if (d_hbm_touched_bits_layer[w] != 0U) d_hbm_touched_bits_layer[w] = 0U;
            }
        }
        if (tid == 0) {
            d_layer_bypass[q_idx] = 1U;
            d_stat_hbm_hits[q_idx] += static_cast<uint64_t>(d_tmp_hbm_cnt[q_idx]);
            d_stat_dram_hits[q_idx] += static_cast<uint64_t>(d_tmp_dram_cnt[q_idx]);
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
    if (d_hbm_touched_bits_layer != nullptr && h_hbm_touched_bits_layer != nullptr && hbm_touched_words > 0U) {
        for (uint32_t w = static_cast<uint32_t>(tid); w < hbm_touched_words; w += blockDim.x) {
            const uint32_t val = d_hbm_touched_bits_layer[w];
            h_hbm_touched_bits_layer[w] = (val != 0U) ? atomicExch(&d_hbm_touched_bits_layer[w], 0U) : 0U;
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
    if (s_skip_blk_copy == 0U) {
        for (int b = 0; b < bs; ++b) {
            int32_t *db_dst = &db->blk_ids[static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS];
            const int32_t *src = d_layer_blk_ids + (static_cast<size_t>(q_idx) * MFLASH_U_MAX_BS + static_cast<size_t>(b)) * MFLASH_U_TOPK_BLKS;
            for (int j = tid; j < MFLASH_U_TOPK_BLKS; j += 256) {
                db_dst[j] = src[j];
            }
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
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_layer_bypass,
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
    uint32_t *__restrict__ d_flush_pending,
    const CompactLayerCtrl *__restrict__ d_compact
) {
    if (*d_mode == CACHE_IDLE) return;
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
                u_st_volatile_sys_u32(d_timeout_flag, 1U);
                db->timeout_flag = 1U;
                s_timed_out = 1U;
                break;
            }
        }
        if (s_timed_out == 0U) {
            const uint64_t t1 = u_read_globaltimer_ns();
            __threadfence_system();
            if (u_ld_volatile_sys_u32(&db->timeout_flag) != 0U || u_ld_volatile_sys_u32(d_timeout_flag) != 0U) {
                u_st_volatile_sys_u32(d_timeout_flag, 1U);
                s_timed_out = 1U;
                s_mc = 0U;
                if (b == 0) *d_cur_miss_count = 0U;
            } else {
                const uint32_t mc_val = u_ld_volatile_sys_u32(&db->miss_count);
                s_mc = mc_val;
                if (b == 0) {
                    d_wait_ns[q_idx] += (t1 - t0);
                    d_steps[q_idx] += 1ULL;
                    *d_cur_miss_count = mc_val;
                    if (d_flush_pending) d_flush_pending[q_idx] = 0U;
                }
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

    const CompactLayerCtrl *cl_ptr = (d_compact != nullptr) ? &d_compact[q_idx] : nullptr;
    const bool is_compact = (cl_ptr != nullptr && cl_ptr->use_compact != 0U);
    const uint32_t gtid = static_cast<uint32_t>(b) * 256U + static_cast<uint32_t>(tid);
    const uint32_t gstride = static_cast<uint32_t>(bs) * 256U;

    if (is_compact) {
        const uint32_t rcnt = cl_ptr->resolved_cnt;
        for (uint32_t i = gtid; i < rcnt; i += gstride) {
            const CompactResolvedSlot crs = cl_ptr->resolved[i];
            const size_t idx = static_cast<size_t>(crs.b) * MFLASH_U_TOPK_BLKS + static_cast<size_t>(crs.pos);
            d_cur_resolved_slots[idx] = crs.resolved_slot;
        }
    } else {
        const uint32_t cnt_b = db->valid_blk_counts[b];
        if (tid == 0) d_cur_valid_counts[b] = cnt_b;
        for (uint32_t j = static_cast<uint32_t>(tid); j < cnt_b; j += 256U) {
            const size_t idx = static_cast<size_t>(b) * MFLASH_U_TOPK_BLKS + j;
            d_cur_resolved_slots[idx] = db->resolved_slots[idx];
        }
    }

    const uint32_t mc = s_mc;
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
    uint4 *__restrict__ d_hbm_pool
) {
    if (*d_mode == CACHE_IDLE) return;
    const uint32_t mc = *d_cur_miss_count;
    if (mc == 0U || static_cast<uint32_t>(blockIdx.x) >= mc) return;
    __shared__ uint32_t s_to;
    if (threadIdx.x == 0) {
        s_to = (d_timeout_flag != nullptr && u_ld_volatile_sys_u32(d_timeout_flag) != 0U) ? 1U : 0U;
    }
    __syncthreads();
    if (s_to != 0U) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t gstride = static_cast<uint32_t>(gridDim.x);
    uint32_t blk = static_cast<uint32_t>(blockIdx.x);

    auto get_src = [&](uint32_t tag) -> const uint4 * {
        if ((tag & MFLASH_U_SRC_TAG_DRAM_BIT) && d_dram_pool != nullptr) {
            return d_dram_pool + static_cast<size_t>(tag & MFLASH_U_SRC_TAG_MASK) * 256ULL;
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
    uint8_t *__restrict__ d_hbm_pool,
    const uint8_t *__restrict__ d_dram_pool,
    const uint8_t *__restrict__ d_staging_bank,
    uint8_t *__restrict__ d_tail_kv,
    int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    uint32_t *__restrict__ d_decode_free_head,
    const uint32_t *__restrict__ d_decode_free_pool,
    PtDelta *__restrict__ d_decode_allocs,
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

    if (mode == CACHE_IDLE) {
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
        if (mode == CACHE_RESIDENT_L1 || mode == CACHE_RESIDENT_L1_L2) {
            __shared__ uint32_t s_new_slot;
            __shared__ uint32_t s_fidx;
            if (tid == 0) {
                const uint32_t fidx = atomicAdd(&d_decode_free_head[q_idx], 1U);
                s_fidx = fidx;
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
                    if (d_decode_allocs != nullptr && s_fidx < decode_free_per_layer) {
                        d_decode_allocs[static_cast<size_t>(q_idx) * MFLASH_U_MAX_DECODE_FREE + s_fidx] =
                            PtDelta{lidx, static_cast<int32_t>(s_new_slot)};
                    }
                }
                return;
            }
        }

        // CACHE_SPILL_NVME (or decode_free_pool overflow fallback): send 4 KiB FP8 to CPU Doorbell flush ring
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
    if (*d_mode == CACHE_IDLE) return;
    const uint64_t now = u_read_globaltimer_ns();
    if (!is_after) {
        d_t0_ns[q_idx] = now;
    } else {
        d_wait_ns[q_idx] += (now - d_t0_ns[q_idx]);
    }
}

// ======================== DFlash2 Speculative Verify & Commit Kernels ========================

constexpr uint32_t MFLASH_U_MAX_VERIFY_K = 16U;
constexpr uint32_t MFLASH_U_MAX_VERIFY_ROWS = 1024U;
constexpr uint32_t MFLASH_U_MAX_VERIFY_DEDUP = 16384U;
constexpr uint32_t MFLASH_U_DEFAULT_VERIFY_SCRATCH_SLOTS = 16384U;
constexpr uint32_t MFLASH_U_VERIFY_DEDUP_EMPTY = 0xFFFFFFFFU;
constexpr uint32_t MFLASH_U_VERIFY_DEDUP_PENDING = 0xFFFFFFFEU;
constexpr uint32_t MFLASH_U_VERIFY_SCRATCH_BIT = 0x40000000U;
constexpr uint32_t MFLASH_U_VERIFY_MISS_SLOT_BIT = 0x10000000U;
constexpr uint32_t MFLASH_U_VERIFY_FLUSH_CAP = 512U;

struct alignas(64) VerifyFlushEntry {
    volatile uint64_t seq;
    int32_t req_slot;
    int32_t bid;
    uint8_t pad[48];
    alignas(16) uint8_t fp8_blk[MFLASH_U_FP8_BLOCK_BYTES];
};

struct alignas(64) VerifyFlushLayerRing {
    uint64_t flush_head;
    uint8_t pad[56];
    VerifyFlushEntry entries[MFLASH_U_VERIFY_FLUSH_CAP];
};

struct alignas(64) VerifyMissDoorbell {
    volatile uint64_t posted_seq;
    volatile uint64_t ready_seq;
    volatile uint32_t miss_cnt;
    volatile uint32_t overflow_flag;
    volatile uint32_t timeout_flag;
    uint32_t pad[3];
    alignas(16) int32_t miss_lidx[MFLASH_U_MAX_MISS_PER_LAYER];
    alignas(16) uint32_t miss_resolved[MFLASH_U_MAX_MISS_PER_LAYER];
};

__global__ void unified_verify_save_kv_kernel(
    int q_idx,
    int K,
    uint32_t num_qsa_layers,
    uint32_t max_verify_k,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ d_req_slots,
    const uint8_t *__restrict__ k_new_fp8,
    const uint8_t *__restrict__ v_new_fp8,
    uint8_t *__restrict__ d_verify_kv
) {
    if (*d_mode == CACHE_IDLE) return;
    const int r = static_cast<int>(blockIdx.x);
    const int b = r / K;
    const int k_off = r - b * K;
    const int r_slot = d_req_slots[b];
    if (r_slot <= 0 || r_slot >= MFLASH_U_MAX_BS || static_cast<uint32_t>(k_off) >= max_verify_k) return;

    const int tid = static_cast<int>(threadIdx.x);
    uint8_t *dst = d_verify_kv +
        ((static_cast<size_t>(r_slot) * static_cast<size_t>(num_qsa_layers) + static_cast<size_t>(q_idx)) *
         static_cast<size_t>(max_verify_k) + static_cast<size_t>(k_off)) * 1024ULL;
    const uint8_t *kn = k_new_fp8 + static_cast<size_t>(r) * 512ULL;
    const uint8_t *vn = v_new_fp8 + static_cast<size_t>(r) * 512ULL;
    for (int e = tid; e < 512; e += 256) {
        dst[e] = kn[e];
        dst[512 + e] = vn[e];
    }
}

__global__ void unified_verify_clear_dedup_kernel(
    int q_idx,
    uint32_t max_logical_blks,
    const int32_t *__restrict__ d_mode,
    const UnifiedLayerDoorbell *__restrict__ d_doorbells,
    VerifyMissDoorbell *__restrict__ d_verify_miss_db,
    uint32_t *__restrict__ d_verify_dedup_slot,
    const int32_t *__restrict__ d_verify_dedup_lidxs,
    uint32_t *__restrict__ d_verify_dedup_cnt,
    uint32_t *__restrict__ d_verify_dram_cnt,
    uint32_t *__restrict__ d_verify_miss_cnt,
    uint32_t *__restrict__ d_verify_aborted,
    uint32_t *__restrict__ d_verify_force_cpu,
    uint32_t *__restrict__ d_tmp_hbm_cnt,
    uint32_t *__restrict__ d_tmp_dram_cnt
) {
    if (*d_mode == CACHE_IDLE) return;
    const int tid = static_cast<int>(threadIdx.x);
    uint32_t *dedup_layer = d_verify_dedup_slot + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
    const uint32_t prev_cnt = d_verify_dedup_cnt[q_idx];
    if (prev_cnt > MFLASH_U_MAX_VERIFY_DEDUP) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < max_logical_blks; i += blockDim.x) {
            dedup_layer[i] = MFLASH_U_VERIFY_DEDUP_EMPTY;
        }
    } else {
        const int32_t *lidx_layer = d_verify_dedup_lidxs + static_cast<size_t>(q_idx) * MFLASH_U_MAX_VERIFY_DEDUP;
        for (uint32_t i = static_cast<uint32_t>(tid); i < prev_cnt; i += blockDim.x) {
            const int32_t lidx = lidx_layer[i];
            if (lidx >= 0 && static_cast<uint32_t>(lidx) < max_logical_blks) {
                dedup_layer[lidx] = MFLASH_U_VERIFY_DEDUP_EMPTY;
            }
        }
    }
    if (tid == 0) {
        d_verify_dedup_cnt[q_idx] = 0U;
        d_verify_dram_cnt[q_idx] = 0U;
        d_verify_miss_cnt[q_idx] = 0U;
        d_verify_aborted[q_idx] = 0U;
        if (d_tmp_hbm_cnt != nullptr) d_tmp_hbm_cnt[q_idx] = 0U;
        if (d_tmp_dram_cnt != nullptr) d_tmp_dram_cnt[q_idx] = 0U;
        VerifyMissDoorbell *vdb = &d_verify_miss_db[q_idx];
        vdb->miss_cnt = 0U;
        vdb->overflow_flag = 0U;
        vdb->timeout_flag = 0U;
        const bool dirty = (u_ld_volatile_sys_u32(&d_doorbells[q_idx].host_pt_dirty) != 0U);
        d_verify_force_cpu[q_idx] = dirty ? 1U : 0U;
    }
}

__global__ void unified_verify_classify_kernel(
    int q_idx,
    int K,
    int k_stride,
    uint32_t max_logical_blks,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ d_topk_bids,
    const int32_t *__restrict__ d_req_slots,
    const int32_t *__restrict__ d_row_seq_lens,
    const int32_t *__restrict__ d_req_base_blk,
    const int32_t *__restrict__ d_page_table,
    uint32_t *__restrict__ d_verify_dedup_slot,
    int32_t *__restrict__ d_verify_dedup_lidxs,
    uint32_t *__restrict__ d_verify_dedup_cnt,
    int32_t *__restrict__ d_verify_row_bids,
    uint32_t *__restrict__ d_verify_row_valid_counts,
    uint32_t *__restrict__ d_tmp_hbm_cnt
) {
    if (*d_mode == CACHE_IDLE) return;
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int b = r / K;
    const int r_slot = d_req_slots[b];
    const int slen = d_row_seq_lens[r];
    if (r_slot <= 0 || r_slot >= MFLASH_U_MAX_BS || slen <= 0) {
        if (tid == 0) d_verify_row_valid_counts[r] = 0U;
        return;
    }
    const int32_t base = d_req_base_blk[r_slot];
    if (base < 0) {
        if (tid == 0) d_verify_row_valid_counts[r] = 0U;
        return;
    }

    const int slen0 = d_row_seq_lens[b * K];
    const int P_b = (slen0 > 0) ? (slen0 - 1) : 0;
    const int32_t F = P_b >> 2;
    const int32_t C = slen >> 2;

    const int32_t *row_in = d_topk_bids + static_cast<size_t>(r) * static_cast<size_t>(k_stride);
    const int j0 = tid;
    const int j1 = tid + 256;
    const int32_t bid0 = (j0 < k_stride) ? row_in[j0] : -1;
    const int32_t bid1 = (j1 < k_stride) ? row_in[j1] : -1;
    const bool v0 = (bid0 >= 0 && bid0 < C);
    const bool v1 = (bid1 >= 0 && bid1 < C);

    __shared__ uint16_t s_v0[8], s_v1[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t below = (lane == 0) ? 0U : ((1U << lane) - 1U);
    const uint32_t mv0 = __ballot_sync(0xFFFFFFFFU, v0);
    const uint32_t mv1 = __ballot_sync(0xFFFFFFFFU, v1);
    const int wv0 = __popc(mv0 & below);
    const int wv1 = __popc(mv1 & below);
    if (lane == 31) {
        s_v0[warp] = static_cast<uint16_t>(__popc(mv0));
        s_v1[warp] = static_cast<uint16_t>(__popc(mv1));
    }
    __syncthreads();
    if (tid == 0) {
        uint16_t av = 0U;
        for (int w = 0; w < 8; ++w) { uint16_t t = s_v0[w]; s_v0[w] = av; av += t; }
        for (int w = 0; w < 8; ++w) { uint16_t t = s_v1[w]; s_v1[w] = av; av += t; }
        d_verify_row_valid_counts[r] = static_cast<uint32_t>(av);
    }
    __syncthreads();

    int32_t *row_out = d_verify_row_bids + static_cast<size_t>(r) * MFLASH_U_TOPK_BLKS;
    const int32_t *pt_layer = d_page_table + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
    uint32_t *dedup_layer = d_verify_dedup_slot + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
    int32_t *lidx_layer = d_verify_dedup_lidxs + static_cast<size_t>(q_idx) * MFLASH_U_MAX_VERIFY_DEDUP;

    const bool is_anchor_row = ((r % K) == 0);
    auto maybe_enqueue_hist = [&](int32_t bid) -> uint32_t {
        if (bid >= F) return 0U;
        const int32_t lidx = base + bid;
        if (lidx < 0 || static_cast<uint32_t>(lidx) >= max_logical_blks) return 0U;
        const int32_t pte = pt_layer[lidx];
        const bool clean_hbm = (pte >= 0 && (pte & MFLASH_U_PTE_TIER_DRAM_BIT) == 0);
        if (clean_hbm) return is_anchor_row ? 1U : 0U;
        if (atomicCAS(&dedup_layer[lidx], MFLASH_U_VERIFY_DEDUP_EMPTY, MFLASH_U_VERIFY_DEDUP_PENDING) ==
            MFLASH_U_VERIFY_DEDUP_EMPTY) {
            const uint32_t ui = atomicAdd(&d_verify_dedup_cnt[q_idx], 1U);
            if (ui < MFLASH_U_MAX_VERIFY_DEDUP) {
                lidx_layer[ui] = lidx;
            }
        }
        return 0U;
    };

    uint32_t local_hbm = 0U;
    if (v0) {
        const uint32_t p0 = static_cast<uint32_t>(s_v0[warp]) + static_cast<uint32_t>(wv0);
        if (p0 < static_cast<uint32_t>(MFLASH_U_TOPK_BLKS)) {
            row_out[p0] = bid0;
        }
        local_hbm += maybe_enqueue_hist(bid0);
    }
    if (v1) {
        const uint32_t p1 = static_cast<uint32_t>(s_v1[warp]) + static_cast<uint32_t>(wv1);
        if (p1 < static_cast<uint32_t>(MFLASH_U_TOPK_BLKS)) {
            row_out[p1] = bid1;
        }
        local_hbm += maybe_enqueue_hist(bid1);
    }
    if (d_tmp_hbm_cnt != nullptr && is_anchor_row) {
        for (int off = 16; off > 0; off >>= 1) {
            local_hbm += __shfl_down_sync(0xFFFFFFFFU, local_hbm, off);
        }
        __shared__ uint32_t s_hbm_w[8];
        if (lane == 0) s_hbm_w[warp] = local_hbm;
        __syncthreads();
        if (tid == 0) {
            uint32_t tot_hbm = 0U;
            for (int w = 0; w < 8; ++w) tot_hbm += s_hbm_w[w];
            if (tot_hbm > 0U) atomicAdd(&d_tmp_hbm_cnt[q_idx], tot_hbm);
        }
    }
}

__global__ void unified_verify_route_uniq_kernel(
    int q_idx,
    uint32_t max_logical_blks,
    uint32_t dram_slots_per_layer,
    uint32_t verify_dram_hbm_slots,
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_verify_force_cpu,
    const int32_t *__restrict__ d_page_table,
    uint32_t *__restrict__ d_verify_dedup_slot,
    const int32_t *__restrict__ d_verify_dedup_lidxs,
    const uint32_t *__restrict__ d_verify_dedup_cnt,
    UnifiedDramWorkItem *__restrict__ d_verify_dram_worklist,
    uint32_t *__restrict__ d_verify_dram_cnt,
    uint32_t *__restrict__ d_verify_miss_cnt,
    VerifyMissDoorbell *__restrict__ d_verify_miss_db,
    uint32_t *__restrict__ d_tmp_dram_cnt
) {
    if (*d_mode == CACHE_IDLE) return;
    const uint32_t raw_cnt = d_verify_dedup_cnt[q_idx];
    const uint32_t n_uniq = (raw_cnt < MFLASH_U_MAX_VERIFY_DEDUP) ? raw_cnt : MFLASH_U_MAX_VERIFY_DEDUP;
    VerifyMissDoorbell *vdb = &d_verify_miss_db[q_idx];
    const bool force_cpu = (d_verify_force_cpu[q_idx] != 0U);
    if (raw_cnt > MFLASH_U_MAX_VERIFY_DEDUP && blockIdx.x == 0 && threadIdx.x == 0) {
        vdb->overflow_flag = 1U;
    }
    if (n_uniq == 0U) return;

    const int32_t *pt_layer = d_page_table + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
    uint32_t *dedup_layer = d_verify_dedup_slot + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
    const int32_t *lidx_layer = d_verify_dedup_lidxs + static_cast<size_t>(q_idx) * MFLASH_U_MAX_VERIFY_DEDUP;
    UnifiedDramWorkItem *wl_layer = d_verify_dram_worklist + static_cast<size_t>(q_idx) * MFLASH_U_MAX_VERIFY_DEDUP;

    const uint32_t gtid = static_cast<uint32_t>(blockIdx.x) * blockDim.x + static_cast<uint32_t>(threadIdx.x);
    const uint32_t gstride = static_cast<uint32_t>(gridDim.x) * blockDim.x;
    uint32_t local_dram = 0U;
    for (uint32_t i = gtid; i < n_uniq; i += gstride) {
        const int32_t lidx = lidx_layer[i];
        const int32_t pte = pt_layer[lidx];
        if (!force_cpu && dram_slots_per_layer > 0U && pte >= 0 && (pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0) {
            ++local_dram;
            const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
            if (verify_dram_hbm_slots > 0U) {
                const uint32_t dslot = atomicAdd(&d_verify_dram_cnt[q_idx], 1U);
                if (dslot < verify_dram_hbm_slots) {
                    wl_layer[dslot] = UnifiedDramWorkItem{0U, 0U, gslot, lidx, dslot};
                    dedup_layer[lidx] = MFLASH_U_VERIFY_SCRATCH_BIT | dslot;
                } else {
                    dedup_layer[lidx] = MFLASH_U_SRC_TAG_DRAM_BIT | gslot;
                }
            } else {
                dedup_layer[lidx] = MFLASH_U_SRC_TAG_DRAM_BIT | gslot;
            }
        } else {
            const uint32_t m = atomicAdd(&d_verify_miss_cnt[q_idx], 1U);
            if (m < static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER)) {
                vdb->miss_lidx[m] = lidx;
                dedup_layer[lidx] = MFLASH_U_VERIFY_MISS_SLOT_BIT | m;
            } else {
                vdb->overflow_flag = 1U;
                dedup_layer[lidx] = MFLASH_U_VERIFY_DEDUP_EMPTY;
            }
        }
    }
    if (d_tmp_dram_cnt != nullptr) {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int off = 16; off > 0; off >>= 1) {
            local_dram += __shfl_down_sync(0xFFFFFFFFU, local_dram, off);
        }
        __shared__ uint32_t s_dram_w[8];
        if (lane == 0) s_dram_w[warp] = local_dram;
        __syncthreads();
        if (tid == 0) {
            uint32_t tot_dram = 0U;
            for (int w = 0; w < 8; ++w) tot_dram += s_dram_w[w];
            if (tot_dram > 0U) atomicAdd(&d_tmp_dram_cnt[q_idx], tot_dram);
        }
    }
}

__global__ void unified_verify_ring_doorbell_and_clamp_kernel(
    int q_idx,
    uint32_t verify_dram_hbm_slots,
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_flush_pending,
    uint32_t *__restrict__ d_verify_dram_cnt,
    const uint32_t *__restrict__ d_verify_miss_cnt,
    uint32_t *__restrict__ d_verify_need_cpu,
    uint64_t *__restrict__ d_verify_layer_seq,
    VerifyMissDoorbell *__restrict__ d_verify_miss_db
) {
    if (*d_mode == CACHE_IDLE) return;
    if (d_verify_dram_cnt[q_idx] > verify_dram_hbm_slots) {
        d_verify_dram_cnt[q_idx] = verify_dram_hbm_slots;
    }
    VerifyMissDoorbell *vdb = &d_verify_miss_db[q_idx];
    uint32_t mc = d_verify_miss_cnt[q_idx];
    if (mc > static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER)) {
        mc = static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER);
        vdb->overflow_flag = 1U;
    }
    vdb->miss_cnt = mc;
    const bool fpend = (d_flush_pending != nullptr && d_flush_pending[q_idx] != 0U);
    const bool need = (mc > 0U) || fpend || (vdb->overflow_flag != 0U);
    d_verify_need_cpu[q_idx] = need ? 1U : 0U;
    if (need) {
        const uint64_t next_seq = d_verify_layer_seq[q_idx] + 1ULL;
        d_verify_layer_seq[q_idx] = next_seq;
        __threadfence_system();
        u_st_volatile_sys_u64(&vdb->posted_seq, next_seq);
    }
}

__global__ void unified_verify_wait_kernel(
    int q_idx,
    const int32_t *__restrict__ d_mode,
    const uint32_t *__restrict__ d_verify_need_cpu,
    const uint64_t *__restrict__ d_verify_layer_seq,
    VerifyMissDoorbell *__restrict__ d_verify_miss_db,
    uint32_t *__restrict__ d_flush_pending,
    uint32_t *__restrict__ d_verify_aborted,
    uint32_t *__restrict__ d_timeout_flag,
    const uint32_t *__restrict__ d_tmp_hbm_cnt,
    const uint32_t *__restrict__ d_tmp_dram_cnt,
    uint64_t *__restrict__ d_stat_hbm_hits,
    uint64_t *__restrict__ d_stat_dram_hits,
    uint64_t *__restrict__ d_steps
) {
    if (*d_mode == CACHE_IDLE) return;
    if (d_verify_need_cpu[q_idx] == 0U) {
        if (d_verify_aborted != nullptr) d_verify_aborted[q_idx] = 0U;
        if (d_tmp_hbm_cnt != nullptr && d_stat_hbm_hits != nullptr) {
            d_stat_hbm_hits[q_idx] += static_cast<uint64_t>(d_tmp_hbm_cnt[q_idx]);
        }
        if (d_tmp_dram_cnt != nullptr && d_stat_dram_hits != nullptr) {
            d_stat_dram_hits[q_idx] += static_cast<uint64_t>(d_tmp_dram_cnt[q_idx]);
        }
        if (d_steps != nullptr) d_steps[q_idx] += 1ULL;
        return;
    }
    VerifyMissDoorbell *vdb = &d_verify_miss_db[q_idx];
    const uint64_t target = d_verify_layer_seq[q_idx];
    const volatile uint64_t *ready_ptr = &vdb->ready_seq;
    const uint64_t t0 = u_read_globaltimer_ns();
    constexpr uint64_t kMaxNs = 20000000000ULL;
    bool timed_out = false;
    while (u_ld_volatile_sys_u64(ready_ptr) < target) {
        if (u_read_globaltimer_ns() - t0 > kMaxNs) {
            u_st_volatile_sys_u32(d_timeout_flag, 1U);
            vdb->timeout_flag = 1U;
            timed_out = true;
            break;
        }
    }
    if (!timed_out) {
        __threadfence_system();
    }
    const bool aborted = timed_out || (u_ld_volatile_sys_u32(&vdb->timeout_flag) != 0U);
    if (aborted) {
        u_st_volatile_sys_u32(d_timeout_flag, 1U);
        d_verify_aborted[q_idx] = 1U;
        return;
    }
    d_verify_aborted[q_idx] = 0U;
    if (d_flush_pending != nullptr) d_flush_pending[q_idx] = 0U;
    if (d_tmp_hbm_cnt != nullptr && d_stat_hbm_hits != nullptr) {
        d_stat_hbm_hits[q_idx] += static_cast<uint64_t>(d_tmp_hbm_cnt[q_idx]);
    }
    if (d_tmp_dram_cnt != nullptr && d_stat_dram_hits != nullptr) {
        d_stat_dram_hits[q_idx] += static_cast<uint64_t>(d_tmp_dram_cnt[q_idx]);
    }
    if (d_steps != nullptr) d_steps[q_idx] += 1ULL;
}

__global__ void unified_verify_pack_kernel(
    int q_idx,
    int K,
    int stride,
    uint32_t max_logical_blks,
    const int32_t *__restrict__ d_mode,
    const uint16_t *__restrict__ d_fp8_lut,
    const uint32_t *__restrict__ d_verify_aborted,
    const VerifyMissDoorbell *__restrict__ d_verify_miss_db,
    const uint32_t *__restrict__ d_verify_dedup_slot,
    const int32_t *__restrict__ d_verify_row_bids,
    const uint32_t *__restrict__ d_verify_row_valid_counts,
    const int32_t *__restrict__ d_page_table,
    const int32_t *__restrict__ d_req_base_blk,
    const uint8_t *__restrict__ d_hbm_pool,
    const uint8_t *__restrict__ d_dram_pool,
    const uint8_t *__restrict__ d_verify_dram_hbm,
    const uint8_t *__restrict__ d_staging_bank,
    const uint8_t *__restrict__ d_tail_kv,
    const uint8_t *__restrict__ k_new_fp8,
    const uint8_t *__restrict__ v_new_fp8,
    const int32_t *__restrict__ d_req_slots,
    const int32_t *__restrict__ d_row_seq_lens,
    uint16_t *__restrict__ packed_k_bf16,
    uint16_t *__restrict__ packed_v_bf16,
    int32_t *__restrict__ valid_counts
) {
    __shared__ uint16_t s_lut[256];
    __shared__ uint8_t s_blk[4096];
    __shared__ uint32_t s_aborted;

    const int tid = static_cast<int>(threadIdx.x);
    s_lut[tid] = d_fp8_lut[tid];

    const int r = static_cast<int>(blockIdx.x);
    const int blk_idx = static_cast<int>(blockIdx.y);
    if (*d_mode == CACHE_IDLE) {
        if (blk_idx == 0) {
            if (tid == 0) valid_counts[r] = 1;
            const size_t base = static_cast<size_t>(r) * static_cast<size_t>(stride) * 512ULL;
            for (int e = tid; e < 512; e += 256) {
                packed_k_bf16[base + e] = 0;
                packed_v_bf16[base + e] = 0;
            }
        }
        return;
    }

    if (tid == 0) {
        s_aborted = (d_verify_aborted != nullptr && d_verify_aborted[q_idx] != 0U) ? 1U : 0U;
    }
    __syncthreads();
    if (s_aborted != 0U) {
        if (blk_idx == MFLASH_U_TOPK_BLKS && tid == 0) valid_counts[r] = 0;
        return;
    }

    const int b = r / K;
    const int r_slot = d_req_slots[b];
    const int slen = d_row_seq_lens[r];
    if (r_slot <= 0 || r_slot >= MFLASH_U_MAX_BS || slen <= 0) {
        if (blk_idx == MFLASH_U_TOPK_BLKS && tid == 0) valid_counts[r] = 1;
        if (blk_idx == 0) {
            const size_t base = static_cast<size_t>(r) * static_cast<size_t>(stride) * 512ULL;
            for (int e = tid; e < 512; e += 256) {
                packed_k_bf16[base + e] = 0;
                packed_v_bf16[base + e] = 0;
            }
        }
        return;
    }

    const uint32_t cnt_r = d_verify_row_valid_counts[r];
    const int slen0 = d_row_seq_lens[b * K];
    const int P_b = (slen0 > 0) ? (slen0 - 1) : 0;
    const int32_t F = P_b >> 2;
    const int32_t C = slen >> 2;
    const uint8_t *tail_blk = d_tail_kv + (static_cast<size_t>(r_slot) * MFLASH_U_NUM_QSA_LAYERS + static_cast<size_t>(q_idx)) * 4096ULL;

    if (blk_idx < MFLASH_U_TOPK_BLKS) {
        if (static_cast<uint32_t>(blk_idx) >= cnt_r) return;
        const int32_t bid = d_verify_row_bids[static_cast<size_t>(r) * MFLASH_U_TOPK_BLKS + static_cast<size_t>(blk_idx)];
        if (bid < 0 || bid >= C) return;

        if (bid >= F) {
            for (int x = tid; x < 2048; x += 256) {
                const int t = x >> 9;
                const int hd = x & 511;
                const int gpos = (bid << 2) + t;
                uint8_t kf = 0U, vf = 0U;
                if (gpos < P_b) {
                    kf = tail_blk[t * 1024 + hd];
                    vf = tail_blk[t * 1024 + 512 + hd];
                } else {
                    const size_t row_off = static_cast<size_t>(b * K + (gpos - P_b)) * 512ULL + static_cast<size_t>(hd);
                    kf = k_new_fp8[row_off];
                    vf = v_new_fp8[row_off];
                }
                s_blk[t * 1024 + hd] = kf;
                s_blk[t * 1024 + 512 + hd] = vf;
            }
        } else {
            __shared__ uint32_t s_tag;
            if (tid == 0) {
                const int32_t lidx = d_req_base_blk[r_slot] + bid;
                const uint32_t *dedup_layer = d_verify_dedup_slot + static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks);
                uint32_t tag = dedup_layer[lidx];
                if (tag == MFLASH_U_VERIFY_DEDUP_EMPTY || tag == MFLASH_U_VERIFY_DEDUP_PENDING) {
                    const int32_t pte = d_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(max_logical_blks) + static_cast<size_t>(lidx)];
                    tag = (pte >= 0) ? static_cast<uint32_t>(pte) : 0U;
                } else if ((tag & 0xE0000000U) == 0U && (tag & MFLASH_U_VERIFY_MISS_SLOT_BIT) != 0U) {
                    const uint32_t m = tag & 0x0FFFFFFFU;
                    tag = (m < static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER))
                        ? d_verify_miss_db[q_idx].miss_resolved[m]
                        : 0U;
                }
                s_tag = tag;
            }
            __syncthreads();
            const uint32_t tag = s_tag;
            const uint4 *src = nullptr;
            if ((tag & MFLASH_U_VERIFY_SCRATCH_BIT) != 0U && d_verify_dram_hbm != nullptr) {
                src = reinterpret_cast<const uint4 *>(d_verify_dram_hbm + static_cast<size_t>(tag & MFLASH_U_SRC_TAG_MASK) * 4096ULL);
            } else if ((tag & MFLASH_U_SRC_TAG_DRAM_BIT) != 0U) {
                src = reinterpret_cast<const uint4 *>(d_dram_pool + static_cast<size_t>(tag & MFLASH_U_SRC_TAG_MASK) * 4096ULL);
            } else if ((tag & MFLASH_U_SRC_TAG_STAGING_BIT) != 0U) {
                src = reinterpret_cast<const uint4 *>(d_staging_bank + static_cast<size_t>(tag & MFLASH_U_SRC_TAG_MASK) * 4096ULL);
            } else {
                src = reinterpret_cast<const uint4 *>(d_hbm_pool + static_cast<size_t>(tag & MFLASH_U_SRC_TAG_MASK) * 4096ULL);
            }
            reinterpret_cast<uint4 *>(s_blk)[tid] = src[tid];
        }
        __syncthreads();

        const size_t row_base = (static_cast<size_t>(r) * static_cast<size_t>(stride) + static_cast<size_t>(blk_idx) * 4ULL) * 512ULL;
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

    // blk_idx == MFLASH_U_TOPK_BLKS: read-only causal uncompleted tail [C*4 .. slen-1]
    __syncthreads();
    const int tail_cnt = slen & 3;
    if (tail_cnt > 0) {
        const size_t tail_out_base = (static_cast<size_t>(r) * static_cast<size_t>(stride) + static_cast<size_t>(cnt_r) * 4ULL) * 512ULL;
        const int total_tail_elems = tail_cnt * 512;
        for (int x = tid; x < total_tail_elems; x += 256) {
            const int t = x >> 9;
            const int hd = x & 511;
            const int gpos = (C << 2) + t;
            uint8_t kf = 0U, vf = 0U;
            if (gpos < P_b) {
                kf = tail_blk[t * 1024 + hd];
                vf = tail_blk[t * 1024 + 512 + hd];
            } else {
                const size_t row_off = static_cast<size_t>(b * K + (gpos - P_b)) * 512ULL + static_cast<size_t>(hd);
                kf = k_new_fp8[row_off];
                vf = v_new_fp8[row_off];
            }
            const size_t out_idx = tail_out_base + static_cast<size_t>(t) * 512ULL + static_cast<size_t>(hd);
            packed_k_bf16[out_idx] = s_lut[kf];
            packed_v_bf16[out_idx] = s_lut[vf];
        }
    }
    if (tid == 0) {
        valid_counts[r] = static_cast<int32_t>(cnt_r * 4U + static_cast<uint32_t>(tail_cnt));
    }
}

__global__ void unified_commit_verify_kernel(
    uint32_t num_qsa_layers,
    uint32_t max_logical_blks,
    uint32_t decode_free_per_layer,
    uint32_t max_verify_k,
    const int32_t *__restrict__ d_mode,
    const int32_t *__restrict__ d_req_slots,
    const int32_t *__restrict__ d_prefix_lens,
    const int32_t *__restrict__ d_commit_lens,
    const int32_t *__restrict__ d_req_base_blk,
    const uint8_t *__restrict__ d_verify_kv,
    uint8_t *__restrict__ d_tail_kv,
    uint8_t *__restrict__ d_hbm_pool,
    int32_t *__restrict__ d_page_table,
    uint32_t *__restrict__ d_decode_free_head,
    const uint32_t *__restrict__ d_decode_free_pool,
    PtDelta *__restrict__ d_decode_allocs,
    uint64_t *__restrict__ d_verify_flush_head,
    VerifyFlushLayerRing *__restrict__ d_verify_flush_rings,
    uint32_t *__restrict__ d_verify_flush_touched
) {
    const int mode = *d_mode;
    if (mode == CACHE_IDLE) return;
    const int b = static_cast<int>(blockIdx.x);
    const int q_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int r_slot = d_req_slots[b];
    const int P_b = d_prefix_lens[b];
    const int c_len = d_commit_lens[b];
    if (r_slot <= 0 || r_slot >= MFLASH_U_MAX_BS || c_len <= 0 || static_cast<uint32_t>(c_len) > max_verify_k) return;
    const int32_t base = d_req_base_blk[r_slot];
    if (base < 0) return;

    uint8_t *tail_blk = d_tail_kv + (static_cast<size_t>(r_slot) * static_cast<size_t>(num_qsa_layers) + static_cast<size_t>(q_idx)) * 4096ULL;
    const uint8_t *vkv_layer = d_verify_kv +
        (static_cast<size_t>(r_slot) * static_cast<size_t>(num_qsa_layers) + static_cast<size_t>(q_idx)) *
        static_cast<size_t>(max_verify_k) * 1024ULL;

    const int F_before = P_b >> 2;
    const int new_len = P_b + c_len;
    const int F_after = new_len >> 2;
    const int tail_after = new_len & 3;

    __shared__ uint8_t s_blk[4096];

    for (int bid = F_before; bid < F_after; ++bid) {
        for (int x = tid; x < 4096; x += 256) {
            const int t = x >> 10;
            const int off = x & 1023;
            const int gpos = (bid << 2) + t;
            s_blk[x] = (gpos < P_b)
                ? tail_blk[t * 1024 + off]
                : vkv_layer[static_cast<size_t>(gpos - P_b) * 1024ULL + static_cast<size_t>(off)];
        }
        __syncthreads();

        const int32_t lidx = base + bid;
        bool wrote_hbm = false;
        if (mode == CACHE_RESIDENT_L1 || mode == CACHE_RESIDENT_L1_L2) {
            __shared__ uint32_t s_new_slot;
            __shared__ uint32_t s_fidx;
            if (tid == 0) {
                const uint32_t fidx = atomicAdd(&d_decode_free_head[q_idx], 1U);
                s_fidx = fidx;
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
                    if (d_decode_allocs != nullptr && s_fidx < decode_free_per_layer) {
                        d_decode_allocs[static_cast<size_t>(q_idx) * MFLASH_U_MAX_DECODE_FREE + s_fidx] =
                            PtDelta{lidx, static_cast<int32_t>(s_new_slot)};
                    }
                }
                wrote_hbm = true;
            }
        }
        if (!wrote_hbm) {
            VerifyFlushLayerRing *ring = &d_verify_flush_rings[q_idx];
            __shared__ uint64_t s_seq;
            if (tid == 0) {
                s_seq = atomicAdd(reinterpret_cast<unsigned long long *>(&d_verify_flush_head[q_idx]), 1ULL);
            }
            __syncthreads();
            const uint32_t rslot = static_cast<uint32_t>(s_seq & (MFLASH_U_VERIFY_FLUSH_CAP - 1U));
            VerifyFlushEntry *ent = &ring->entries[rslot];
            reinterpret_cast<uint4 *>(ent->fp8_blk)[tid] = reinterpret_cast<const uint4 *>(s_blk)[tid];
            __syncthreads();
            if (tid == 0) {
                ent->req_slot = r_slot;
                ent->bid = bid;
                d_verify_flush_touched[q_idx] = 1U;
                __threadfence_system();
                u_st_volatile_sys_u64(&ent->seq, s_seq + 1ULL);
            }
        }
        __syncthreads();
    }

    for (int t = 0; t < tail_after; ++t) {
        const int gpos = (F_after << 2) + t;
        if (gpos >= P_b) {
            const uint8_t *src = vkv_layer + static_cast<size_t>(gpos - P_b) * 1024ULL;
            for (int e = tid; e < 1024; e += 256) {
                tail_blk[t * 1024 + e] = src[e];
            }
        }
    }
}

__global__ void unified_commit_mark_flush_pending_kernel(
    uint32_t num_qsa_layers,
    const int32_t *__restrict__ d_mode,
    uint32_t *__restrict__ d_verify_flush_touched,
    uint32_t *__restrict__ d_flush_pending
) {
    if (*d_mode == CACHE_IDLE) return;
    const uint32_t q = static_cast<uint32_t>(threadIdx.x);
    if (q < num_qsa_layers && d_verify_flush_touched[q] != 0U) {
        d_flush_pending[q] = 1U;
        d_verify_flush_touched[q] = 0U;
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

    const size_t dst_base = static_cast<size_t>(b) * 4096ULL;
    for (int i = tid; i < 4096; i += 256) {
        dst_bf16[dst_base + static_cast<size_t>(i)] = s_lut[s_blk[i]];
    }
}

// ======================== Host-Side Helpers: NUMA, io_uring ========================

struct IoSpan {
    uint32_t lba0;
    uint32_t staging_off_blks;
    uint32_t n_blks;
};

struct MissReq {
    uint32_t lba;
    uint32_t hbm_slot;
    int32_t logical_idx;
    uint16_t out_b;
    uint16_t out_pos;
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
    bool broken = false;
    int reg_fds[2] = {-1, -1};
    int nr_reg_fds = 0;
    unsigned saved_entries = 0U;
    struct iovec saved_iovs[4]{};
    unsigned saved_nr_iovs = 0U;
    int saved_ssd_fd = -1;
    bool saved_try_sqpoll = false;
    int saved_sq_cpu = -1;

    int reregister(const struct iovec *iovs, unsigned nr_iovs, const int *fds, int nr_fds) {
        if (ring_fd < 0) return -EINVAL;
        if (iovs && nr_iovs > 0U && nr_iovs <= 4U) {
            for (unsigned i = 0U; i < nr_iovs; ++i) saved_iovs[i] = iovs[i];
            saved_nr_iovs = nr_iovs;
        }
        if (fds && nr_fds > 0) {
            const int k = std::min(nr_fds, 2);
            for (int i = 0; i < k; ++i) reg_fds[i] = fds[i];
            nr_reg_fds = k;
        }
        if (fixed_file) {
            sys_io_uring_register(ring_fd, IORING_UNREGISTER_FILES, nullptr, 0);
            fixed_file = false;
            nr_reg_fds = 0;
            reg_fds[0] = -1;
            reg_fds[1] = -1;
        }
        if (fixed_buf) {
            sys_io_uring_register(ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
            fixed_buf = false;
        }
        if (iovs && nr_iovs > 0U) {
            const int rc = sys_io_uring_register(ring_fd, IORING_REGISTER_BUFFERS, iovs, nr_iovs);
            fixed_buf = (rc == 0);
            if (rc != 0) return rc;
        }
        if (fds && nr_fds > 0) {
            const int k = std::min(nr_fds, 2);
            for (int i = 0; i < k; ++i) reg_fds[i] = fds[i];
            const int rc2 = sys_io_uring_register(ring_fd, IORING_REGISTER_FILES, const_cast<int *>(fds), static_cast<unsigned>(k));
            fixed_file = (rc2 == 0);
            if (fixed_file) nr_reg_fds = k;
        }
        return 0;
    }

    int init(unsigned entries, const struct iovec *iovs, unsigned nr_iovs, int ssd_fd, bool try_sqpoll = false, int sq_cpu = -1) {
        saved_entries = entries;
        saved_ssd_fd = ssd_fd;
        saved_try_sqpoll = try_sqpoll;
        saved_sq_cpu = sq_cpu;
        if (iovs && nr_iovs > 0U && nr_iovs <= 4U) {
            for (unsigned i = 0U; i < nr_iovs; ++i) saved_iovs[i] = iovs[i];
            saved_nr_iovs = nr_iovs;
        }
        broken = false;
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

        // Anti-Regression Invariant #4: register ONLY h_staging and ngram.h_staging (never dram_pool)
        if (iovs && nr_iovs > 0) {
            int rc = sys_io_uring_register(ring_fd, IORING_REGISTER_BUFFERS, iovs, nr_iovs);
            fixed_buf = (rc == 0);
        }
        if (ssd_fd >= 0) {
            int fds[1] = {ssd_fd};
            int rc2 = sys_io_uring_register(ring_fd, IORING_REGISTER_FILES, fds, 1);
            fixed_file = (rc2 == 0);
            if (fixed_file) {
                reg_fds[0] = ssd_fd;
                nr_reg_fds = 1;
            }
        }
        return 0;
    }

    int reinit() {
        const unsigned entries = saved_entries ? saved_entries : 512U;
        struct iovec iovs_copy[4]{};
        const unsigned nr_iov = saved_nr_iovs;
        for (unsigned i = 0U; i < nr_iov && i < 4U; ++i) iovs_copy[i] = saved_iovs[i];
        int fds_copy[2] = {reg_fds[0], reg_fds[1]};
        int nr_f = nr_reg_fds;
        destroy();
        const int rc = init(entries, (nr_iov > 0U) ? iovs_copy : nullptr, nr_iov, saved_ssd_fd, saved_try_sqpoll, saved_sq_cpu);
        if (rc != 0) {
            broken = true;
            return rc;
        }
        if (nr_f > 0) {
            reregister((nr_iov > 0U) ? iovs_copy : nullptr, nr_iov, fds_copy, nr_f);
        }
        broken = false;
        return 0;
    }

    int submit_and_reap_spans(int target_fd, const IoSpan *spans, uint32_t n_spans, uint8_t *buf_base, uint16_t buf_idx, bool use_fixed_buf) {
        if (n_spans == 0 || target_fd < 0) return 0;
        if (broken && reinit() != 0) return -EIO;
        const uint32_t qd = (sq_entries < 256U) ? sq_entries : 256U;
        uint32_t sub = 0, done = 0, inflight = 0;
        const uint32_t mask = *sq_mask;
        const uint32_t c_mask = *cq_mask;
        int fidx = -1;
        if (fixed_file) {
            for (int k = 0; k < nr_reg_fds; ++k) {
                if (reg_fds[k] == target_fd) { fidx = k; break; }
            }
        }

        int first_err = 0;
        while ((sub < n_spans && first_err == 0) || inflight > 0U) {
            uint32_t tail = *sq_tail;
            uint32_t added = 0;
            if (first_err == 0) {
                while (inflight < qd && sub < n_spans) {
                    const IoSpan &sp = spans[sub++];
                    const uint32_t idx = tail & mask;
                    struct io_uring_sqe *sqe = &sqes[idx];
                    memset(sqe, 0, sizeof(*sqe));
                    sqe->opcode = (fixed_buf && use_fixed_buf) ? IORING_OP_READ_FIXED : IORING_OP_READ;
                    if (fidx >= 0) {
                        sqe->flags = IOSQE_FIXED_FILE;
                        sqe->fd = fidx;
                    } else {
                        sqe->fd = target_fd;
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
            }
            if (sqpoll) {
                if (added > 0) __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
                if (__atomic_load_n(sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP) {
                    int wrc = 0;
                    do {
                        wrc = sys_io_uring_enter(ring_fd, 0, 0, IORING_ENTER_SQ_WAKEUP);
                    } while (wrc < 0 && errno == EINTR);
                    if (wrc < 0) {
                        first_err = -errno;
                        broken = true;
                    }
                }
                uint32_t head = *cq_head;
                uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                while (!broken && head == ctail) {
                    if (__atomic_load_n(sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP) {
                        int wrc = 0;
                        do {
                            wrc = sys_io_uring_enter(ring_fd, 0, 0, IORING_ENTER_SQ_WAKEUP);
                        } while (wrc < 0 && errno == EINTR);
                        if (wrc < 0) {
                            first_err = -errno;
                            broken = true;
                            break;
                        }
                    }
                    CPU_PAUSE();
                    ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                }
                while (head != ctail) {
                    struct io_uring_cqe *cqe = &cqes[head & c_mask];
                    if (cqe->res <= 0 || static_cast<uint64_t>(cqe->res) != cqe->user_data) {
                        if (first_err == 0) {
                            fprintf(stderr, "mflash_unified sqpoll cqe err res=%d expect=%llu\n",
                                    cqe->res, static_cast<unsigned long long>(cqe->user_data));
                            first_err = -EIO;
                        }
                    }
                    ++head;
                    if (inflight > 0U) --inflight;
                    ++done;
                }
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
                if (broken) {
                    const uint32_t unsub = tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                    inflight = (inflight > unsub) ? (inflight - unsub) : 0U;
                    if (inflight > 0U) {
                        uint32_t w_rem = inflight;
                        while (w_rem > 0U) {
                            int r2 = 0;
                            do {
                                r2 = sys_io_uring_enter(ring_fd, 0U, 1U, IORING_ENTER_GETEVENTS);
                            } while (r2 < 0 && errno == EINTR);
                            if (r2 < 0) break;
                            uint32_t h2 = *cq_head;
                            std::atomic_thread_fence(std::memory_order_acquire);
                            const uint32_t t2 = *cq_tail;
                            if (h2 == t2) break;
                            while (h2 != t2) {
                                ++h2;
                                if (w_rem > 0U) --w_rem;
                            }
                            std::atomic_thread_fence(std::memory_order_release);
                            *cq_head = h2;
                        }
                    }
                    destroy();
                    broken = true;
                    break;
                }
            } else {
                if (added > 0) {
                    std::atomic_thread_fence(std::memory_order_release);
                    *sq_tail = tail;
                }
                const uint32_t min_wait = (sub >= n_spans || first_err != 0) ? inflight : std::min(inflight, 32U);
                int ret = 0;
                do {
                    const uint32_t pending_sq = tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                    ret = sys_io_uring_enter(ring_fd, pending_sq, min_wait, IORING_ENTER_GETEVENTS);
                } while (ret < 0 && errno == EINTR);
                if (ret < 0) {
                    if (first_err == 0) first_err = -errno;
                    broken = true;
                    sub = n_spans;
                    const uint32_t unsub = tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                    inflight = (inflight > unsub) ? (inflight - unsub) : 0U;
                }

                uint32_t head = *cq_head;
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t ctail = *cq_tail;
                while (head != ctail) {
                    struct io_uring_cqe *cqe = &cqes[head & c_mask];
                    if (cqe->res <= 0 || static_cast<uint64_t>(cqe->res) != cqe->user_data) {
                        if (first_err == 0) {
                            fprintf(stderr, "mflash_unified cqe err res=%d expect=%llu\n",
                                    cqe->res, static_cast<unsigned long long>(cqe->user_data));
                            first_err = -EIO;
                        }
                    }
                    ++head;
                    if (inflight > 0U) --inflight;
                    ++done;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = head;
                if (ret < 0) {
                    if (inflight > 0U) {
                        uint32_t w_rem = inflight;
                        while (w_rem > 0U) {
                            int r2 = 0;
                            do {
                                r2 = sys_io_uring_enter(ring_fd, 0U, 1U, IORING_ENTER_GETEVENTS);
                            } while (r2 < 0 && errno == EINTR);
                            if (r2 < 0) {
                                broken = true;
                                break;
                            }
                            uint32_t h2 = *cq_head;
                            std::atomic_thread_fence(std::memory_order_acquire);
                            const uint32_t t2 = *cq_tail;
                            if (h2 == t2) break;
                            while (h2 != t2) {
                                ++h2;
                                if (w_rem > 0U) --w_rem;
                            }
                            std::atomic_thread_fence(std::memory_order_release);
                            *cq_head = h2;
                        }
                    }
                    break;
                }
            }
        }
        return first_err;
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
        nr_reg_fds = 0;
        reg_fds[0] = -1;
        reg_fds[1] = -1;
    }
};

struct alignas(8) HbmSlotMeta {
    int32_t logical_idx = -1;
    uint32_t batch_pin_seq = 0U;
    uint8_t freq = 0U;
    uint8_t pinned = 0U;
    uint8_t pad[2]{};
};

struct FlushJob {
    uint32_t lba;
    uint32_t seq;
    alignas(4096) uint8_t data[MFLASH_U_SECTOR_BYTES];
};

struct HbmFreqUndo {
    uint32_t gslot;
    uint8_t prev_freq;
};

struct HbmAllocUndo {
    uint32_t gslot;
    HbmSlotMeta prev_meta;
    uint32_t prev_hand;
    uint32_t prev_free_cursor;
    int32_t new_lidx;
    int32_t prev_new_pte;
    int32_t prev_evicted_pte;
    bool evicted;
    LayerDramPolicy::RemovedSlotSnapshot dram_undo;
    std::vector<HbmFreqUndo> freq_undos;
};

struct MFlashUnifiedEngine {
    UnifiedConfig cfg{};

    uint32_t num_qsa_layers = MFLASH_U_NUM_QSA_LAYERS;
    uint32_t max_bs = MFLASH_U_MAX_BS;
    uint32_t max_logical_blks = MFLASH_U_DEFAULT_MAX_LOGICAL_BLKS;
    uint32_t hbm_slots_total = 0U;
    uint32_t hbm_slots_per_layer = 0U;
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

    // Tier-2 NUMA-0 Pinned DRAM Pool + Dynamic External Touch Bitmap
    uint8_t *h_dram_pool = nullptr;
    uint8_t *d_dram_pool = nullptr;
    bool dram_pool_registered = false;
    size_t dram_pool_bytes = 0ULL;
    uint32_t dram_slots_total = 0U;
    uint32_t dram_slots_per_layer = 0U;
    uint32_t touched_words = 0U;
    uint32_t *d_dram_touched_bits = nullptr;
    uint32_t *h_dram_touched_bits = nullptr;
    uint32_t *d_host_dram_touched_bits = nullptr;
    uint32_t hbm_touched_words = 0U;
    uint32_t *d_hbm_touched_bits = nullptr;
    uint32_t *h_hbm_touched_bits = nullptr;
    uint32_t *d_host_hbm_touched_bits = nullptr;

    // Async Direct-UVA Stream & Events
    cudaStream_t s_uva = nullptr;
    cudaEvent_t ev_p2_uva_start[MFLASH_U_NUM_QSA_LAYERS]{};
    cudaEvent_t ev_p2_uva_done[MFLASH_U_NUM_QSA_LAYERS]{};

    // Pinned Doorbells & Staging (ONLY h_staging + ngram.h_staging registered with io_uring!)
    UnifiedLayerDoorbell *h_doorbells = nullptr;
    UnifiedLayerDoorbell *d_doorbells = nullptr;
    CompactLayerCtrl *h_compact = nullptr;
    CompactLayerCtrl *d_compact = nullptr;
    uint8_t *h_staging = nullptr;
    uint8_t *d_staging = nullptr;

    // Runtime Knobs & Mode
    int32_t *d_mode = nullptr;
    float *d_residency_bias = nullptr;
    float *d_bias_partial_sum = nullptr;
    uint32_t *d_bias_partial_cnt = nullptr;
    CacheTierState active_tier = CACHE_IDLE;
    CacheTierState prepared_tier = CACHE_IDLE;
    float residency_bias = 0.0f;
    int32_t max_gap = 1;

    // Control & Telemetry Device Arrays
    uint64_t *d_layer_seq = nullptr;
    uint64_t *d_wait_ns = nullptr;
    uint64_t *d_uva_t0_ns = nullptr;
    uint64_t *d_uva_wait_ns = nullptr;
    uint64_t *d_steps = nullptr;
    uint32_t *h_timeout_flag = nullptr;
    uint32_t *d_timeout_flag = nullptr;
    uint64_t *d_stat_hbm_hits = nullptr;
    uint64_t *d_stat_dram_hits = nullptr;
    uint64_t *d_stat_gpu_bypass_steps = nullptr;
    uint32_t *d_tmp_hbm_cnt = nullptr;
    uint32_t *d_tmp_dram_cnt = nullptr;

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

    uint32_t *d_layer_bypass = nullptr;
    uint32_t *d_layer_was_dirty = nullptr;
    uint32_t *d_flush_pending = nullptr;
    int32_t *d_req_base_blk = nullptr;
    uint32_t *h_decode_free_head = nullptr;
    uint32_t *d_decode_free_head = nullptr;
    uint32_t *d_decode_free_pool = nullptr;
    PtDelta *h_decode_allocs = nullptr;
    PtDelta *d_decode_allocs = nullptr;
    uint32_t host_decode_free_synced[MFLASH_U_NUM_QSA_LAYERS]{};

    // Speculative Verify & Commit State
    std::atomic<bool> verify_initialized{false};
    uint32_t verify_max_rows = 0U;
    uint32_t verify_max_k = MFLASH_U_MAX_VERIFY_K;
    uint32_t verify_dram_hbm_slots = 0U;
    uint8_t *d_verify_kv = nullptr;
    uint32_t *d_verify_dedup_slot = nullptr;
    int32_t *d_verify_dedup_lidxs = nullptr;
    uint32_t *d_verify_dedup_cnt = nullptr;
    uint32_t *d_verify_dram_cnt = nullptr;
    uint32_t *d_verify_miss_cnt = nullptr;
    uint32_t *d_verify_aborted = nullptr;
    uint32_t *d_verify_force_cpu = nullptr;
    uint32_t *d_verify_need_cpu = nullptr;
    UnifiedDramWorkItem *d_verify_dram_worklist = nullptr;
    uint8_t *d_verify_dram_hbm = nullptr;
    int32_t *d_verify_row_bids = nullptr;
    uint32_t *d_verify_row_valid_counts = nullptr;
    uint64_t *d_verify_layer_seq = nullptr;
    uint64_t *d_verify_flush_head = nullptr;
    uint32_t *d_verify_flush_touched = nullptr;
    VerifyMissDoorbell *h_verify_miss_db = nullptr;
    VerifyMissDoorbell *d_verify_miss_db = nullptr;
    VerifyFlushLayerRing *h_verify_flush_rings = nullptr;
    VerifyFlushLayerRing *d_verify_flush_rings = nullptr;
    uint64_t last_verify_posted_seq[MFLASH_U_NUM_QSA_LAYERS]{};
    uint64_t last_verify_flush_seq[MFLASH_U_NUM_QSA_LAYERS]{};

    // Prefill scratch / bounce buffers
    uint8_t *h_pf_bounce = nullptr;
    size_t pf_bounce_bytes = 0ULL;
    uint8_t *d_pf_read_scratch = nullptr;
    size_t pf_read_scratch_bytes = 0ULL;

    // Host Control Plane (NO h_lba_to_lidx / h_lba_to_qidx reverse tables!)
    std::vector<int32_t> h_page_table;
    std::vector<uint32_t> h_lba_table;
    std::vector<uint8_t> h_access_cnt;
    std::vector<uint32_t> h_prefill_hotness;
    std::vector<HbmSlotMeta> hbm_meta;
    uint32_t hbm_free_cursor[MFLASH_U_NUM_QSA_LAYERS]{};
    uint32_t hbm_clock_hand[MFLASH_U_NUM_QSA_LAYERS]{};
    uint32_t hbm_decode_pool_start[MFLASH_U_NUM_QSA_LAYERS]{};
    uint32_t hbm_decode_pool_cnt[MFLASH_U_NUM_QSA_LAYERS]{};

    LayerDramPolicy dram_policies[MFLASH_U_NUM_QSA_LAYERS];
    LayerPtDeltaBuilder delta_builders[MFLASH_U_NUM_QSA_LAYERS];

    bool step_txn_open[MFLASH_U_NUM_QSA_LAYERS]{};
    uint32_t step_prev_delta_cnt[MFLASH_U_NUM_QSA_LAYERS]{};
    std::vector<HbmAllocUndo> step_hbm_undos[MFLASH_U_NUM_QSA_LAYERS];

    int32_t req_base_blk[MFLASH_U_MAX_BS]{};
    int32_t req_prefill_blks[MFLASH_U_MAX_BS]{};
    int32_t req_saved_blks[MFLASH_U_MAX_BS]{};
    int32_t next_logical_cursor = 0;
    uint32_t host_pin_seq = 1U;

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
    int cur_target_fd = -1;
    std::atomic<uint32_t> io_workers_done{0U};
    std::atomic<int> io_worker_err{0};
    std::mutex uring_read_mutex;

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
    uint64_t last_flush_seq[MFLASH_U_NUM_QSA_LAYERS][MFLASH_U_MAX_BS]{};

    std::vector<uint32_t> cur_write_alloc_slots[MFLASH_U_NUM_QSA_LAYERS];
    uint32_t cur_write_alloc_cnt[MFLASH_U_NUM_QSA_LAYERS]{};
    uint8_t *cur_write_alloc_buf[MFLASH_U_NUM_QSA_LAYERS]{};

    std::vector<MissReq> miss_reqs_tmp;
    std::vector<IoSpan> spans_tmp;
    std::vector<uint32_t> miss_offs_tmp;

    // CPU-side Stats (merged with GPU bypass stats in get_stats)
    std::atomic<uint64_t> stat_cpu_hbm_hits{0ULL};
    std::atomic<uint64_t> stat_cpu_dram_hits{0ULL};
    std::atomic<uint64_t> stat_ssd_misses{0ULL};
    std::atomic<uint64_t> stat_hbm_evictions{0ULL};
    std::atomic<uint64_t> stat_spans{0ULL};
    std::atomic<double> stat_bg_lru_us{0.0};
    std::atomic<double> stat_bg_uring_us{0.0};
    std::atomic<double> stat_bg_flush_us{0.0};

    // Unified 4-Way N-gram SSD Cache State (shares poller & 8-ring io_uring SQPOLL pool)
    struct MFlashNgramState {
        std::atomic<bool> attached{false};
        int fd = -1;
        uint64_t num_rows = 0ULL;
        uint64_t file_bytes = 0ULL;
        uint8_t *h_cache = nullptr;
        uint8_t *d_cache = nullptr;
        size_t cache_mmap_bytes = 0ULL;
        uint8_t *h_staging = nullptr;
        uint16_t buf_idx = 0U;
        NgramDoorbell *h_db = nullptr;
        NgramDoorbell *d_db = nullptr;
        uint32_t *d_tags = nullptr;
        uint64_t *d_seq = nullptr;
        uint32_t *d_timeout_flag = nullptr;
        uint64_t *d_stat_gathers = nullptr;
        uint64_t *d_stat_cache_hits = nullptr;
        uint64_t *d_stat_decode_gathers = nullptr;
        uint64_t last_posted_seq = 0ULL;
        NgramSetCache cache;

        int64_t *h_pf_ids = nullptr;
        uint8_t *h_pf_fp8 = nullptr;
        NgramTagDelta *h_pf_deltas = nullptr;
        uint8_t *d_pf_fp8 = nullptr;
        NgramTagDelta *d_pf_deltas = nullptr;
        size_t pf_row_cap = 0ULL;
        size_t pf_delta_cap = 0ULL;

        std::atomic<bool> reg_req{false};
        std::atomic<bool> reg_ack{false};
        std::atomic<int> reg_rc{0};
        std::atomic<bool> prefill_req{false};
        std::atomic<bool> prefill_ack{false};
        uint32_t prefill_n_rows = 0U;
        uint32_t prefill_n_deltas = 0U;
        int prefill_rc = 0;

        std::vector<std::pair<uint64_t, uint32_t>> pf_miss_tmp;
        std::vector<uint64_t> pf_secs_tmp;
        std::vector<IoSpan> spans_tmp;
        std::vector<NgramTagDelta> deltas_tmp;

        std::atomic<uint64_t> stat_cpu_hits{0ULL};
        std::atomic<uint64_t> stat_cpu_misses{0ULL};
        std::atomic<uint64_t> stat_unique_sectors{0ULL};
        std::atomic<uint64_t> stat_io_spans{0ULL};
        std::atomic<uint64_t> stat_evictions{0ULL};
        std::atomic<uint64_t> stat_prefill_gathers{0ULL};
        std::atomic<double> stat_io_wait_us{0.0};

        void destroy() {
            attached.store(false, std::memory_order_release);
            if (fd >= 0) { close(fd); fd = -1; }
            if (h_staging) { free(h_staging); h_staging = nullptr; }
            if (h_db) { cudaHostUnregister(h_db); free(h_db); h_db = nullptr; }
            d_db = nullptr;
            if (h_cache) {
                cudaHostUnregister(h_cache);
                munmap(h_cache, cache_mmap_bytes);
                h_cache = nullptr;
            }
            d_cache = nullptr;
            cache_mmap_bytes = 0ULL;
            if (d_tags) { cudaFree(d_tags); d_tags = nullptr; }
            if (d_seq) { cudaFree(d_seq); d_seq = nullptr; }
            if (d_timeout_flag) { cudaFree(d_timeout_flag); d_timeout_flag = nullptr; }
            if (d_stat_gathers) { cudaFree(d_stat_gathers); d_stat_gathers = nullptr; }
            if (d_stat_cache_hits) { cudaFree(d_stat_cache_hits); d_stat_cache_hits = nullptr; }
            if (d_stat_decode_gathers) { cudaFree(d_stat_decode_gathers); d_stat_decode_gathers = nullptr; }
            if (h_pf_ids) { cudaFreeHost(h_pf_ids); h_pf_ids = nullptr; }
            if (h_pf_fp8) { cudaFreeHost(h_pf_fp8); h_pf_fp8 = nullptr; }
            if (h_pf_deltas) { cudaFreeHost(h_pf_deltas); h_pf_deltas = nullptr; }
            if (d_pf_fp8) { cudaFree(d_pf_fp8); d_pf_fp8 = nullptr; }
            if (d_pf_deltas) { cudaFree(d_pf_deltas); d_pf_deltas = nullptr; }
            pf_row_cap = 0ULL;
            pf_delta_cap = 0ULL;
            last_posted_seq = 0ULL;
            num_rows = 0ULL;
            file_bytes = 0ULL;
            cache.reset();
        }
    } ngram;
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
                        e->cur_target_fd, e->cur_spans + start, end - start,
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
    bool use_fixed_buf = true,
    int target_fd = -1
) {
    const int fd = (target_fd >= 0) ? target_fd : e->ssd_fd;
    if (n_spans == 0U || fd < 0) return 0;
    std::lock_guard<std::mutex> read_lock(e->uring_read_mutex);
    int n_act = 1;
    if (n_spans >= 16U && n_spans < 128U) n_act = std::min<int>(4, static_cast<int>(e->io_workers));
    else if (n_spans >= 128U) n_act = static_cast<int>(e->io_workers);
    if (n_act <= 1) {
        return e->rings[0].submit_and_reap_spans(fd, spans, n_spans, buf_base, buf_idx, use_fixed_buf);
    }

    e->cur_spans = spans;
    e->cur_num_spans = n_spans;
    e->cur_active_workers = n_act;
    e->cur_buf_base = buf_base;
    e->cur_buf_idx = buf_idx;
    e->cur_use_fixed_buf = use_fixed_buf;
    e->cur_target_fd = fd;
    const bool prev_awake = e->io_workers_awake.exchange(true, std::memory_order_acq_rel);
    e->io_workers_done.store(0U, std::memory_order_release);
    e->io_worker_err.store(0, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    e->io_epoch.fetch_add(1ULL, std::memory_order_acq_rel);

    const uint32_t end0 = static_cast<uint32_t>(static_cast<uint64_t>(n_spans) / static_cast<uint64_t>(n_act));
    if (end0 > 0U) {
        const int rc0 = e->rings[0].submit_and_reap_spans(fd, spans, end0, buf_base, buf_idx, use_fixed_buf);
        if (rc0 != 0) e->io_worker_err.store(rc0, std::memory_order_release);
    }
    while (e->io_workers_done.load(std::memory_order_acquire) < static_cast<uint32_t>(n_act - 1)) {
        CPU_PAUSE();
    }
    if (!prev_awake && e->active_tier != CACHE_SPILL_NVME) {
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
    bool emit_delta,
    std::vector<HbmAllocUndo> *undo_log = nullptr
) {
    const uint32_t spl = e->hbm_slots_per_layer;
    if (spl == 0U) return 0xFFFFFFFFU;
    const uint32_t layer_base = static_cast<uint32_t>(q_idx) * spl;
    int32_t *pt = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    LayerPtDeltaBuilder *delta = emit_delta ? &e->delta_builders[q_idx] : nullptr;
    if (delta != nullptr && !delta->has_room(2U)) return 0xFFFFFFFFU;
    if (init_freq > 3U) init_freq = 3U;

    const int32_t orig_new_pte = (new_lidx >= 0 && static_cast<uint32_t>(new_lidx) < e->max_logical_blks) ? pt[new_lidx] : -1;

    // Strict HBM ∩ DRAM = empty exclusion
    const LayerDramPolicy::RemovedSlotSnapshot dram_snap = (undo_log != nullptr)
        ? e->dram_policies[q_idx].remove_logical_with_undo(new_lidx, pt, delta)
        : (e->dram_policies[q_idx].remove_logical(new_lidx, pt, delta), LayerDramPolicy::RemovedSlotSnapshot{});

    if (e->hbm_free_cursor[q_idx] < spl) {
        const uint32_t prev_fc = e->hbm_free_cursor[q_idx];
        const uint32_t local = e->hbm_free_cursor[q_idx]++;
        const uint32_t gslot = layer_base + local;
        HbmSlotMeta &m = e->hbm_meta[gslot];
        if (undo_log != nullptr) {
            undo_log->push_back(HbmAllocUndo{
                gslot, m, e->hbm_clock_hand[q_idx], prev_fc,
                new_lidx, orig_new_pte, -1, false, dram_snap, {}
            });
        }
        m.logical_idx = new_lidx;
        m.batch_pin_seq = pin_seq;
        m.freq = init_freq;
        m.pinned = init_pin;
        pt[new_lidx] = static_cast<int32_t>(gslot);
        if (delta) delta->mark_dirty(new_lidx);
        return gslot;
    }

    const uint32_t prev_hand = e->hbm_clock_hand[q_idx];
    uint32_t hand = prev_hand;
    const uint32_t max_scan = spl * 4U;
    bool found = false;
    bool saw_evictable = false;
    uint32_t victim_local = hand;
    std::vector<HbmFreqUndo> freq_undos;

    for (uint32_t scanned = 0; scanned < max_scan; ++scanned) {
        const uint32_t gslot = layer_base + hand;
        HbmSlotMeta &m = e->hbm_meta[gslot];
        const uint32_t next_h = (hand + 1U < spl) ? (hand + 1U) : 0U;
        if (!m.pinned && m.batch_pin_seq != pin_seq) {
            saw_evictable = true;
            if (m.freq == 0U) {
                victim_local = hand;
                hand = next_h;
                found = true;
                break;
            }
            if (undo_log != nullptr) freq_undos.push_back(HbmFreqUndo{gslot, m.freq});
            --m.freq;
        }
        hand = next_h;
        if (scanned + 1U == spl && !saw_evictable) break;
    }
    if (!found) {
        for (uint32_t k = 0; k < spl; ++k) {
            const uint32_t gslot = layer_base + hand;
            const HbmSlotMeta &m = e->hbm_meta[gslot];
            const uint32_t next_h = (hand + 1U < spl) ? (hand + 1U) : 0U;
            if (!m.pinned && m.batch_pin_seq != pin_seq) {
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
            if (m.batch_pin_seq != pin_seq) {
                victim_local = hand;
                hand = next_h;
                found = true;
                break;
            }
            hand = next_h;
        }
    }
    if (!found) {
        for (size_t fi = freq_undos.size(); fi > 0U; --fi) {
            e->hbm_meta[freq_undos[fi - 1U].gslot].freq = freq_undos[fi - 1U].prev_freq;
        }
        e->dram_policies[q_idx].restore_removed_slot(dram_snap, pt);
        return 0xFFFFFFFFU;
    }

    e->hbm_clock_hand[q_idx] = hand;
    const uint32_t victim_gslot = layer_base + victim_local;
    HbmSlotMeta &vs = e->hbm_meta[victim_gslot];
    const bool did_evict = (vs.logical_idx >= 0);
    if (undo_log != nullptr) {
        undo_log->push_back(HbmAllocUndo{
            victim_gslot, vs, prev_hand, e->hbm_free_cursor[q_idx],
            new_lidx, orig_new_pte, did_evict ? pt[vs.logical_idx] : -1, did_evict, dram_snap, std::move(freq_undos)
        });
    }
    if (did_evict) {
        pt[vs.logical_idx] = -1;
        if (delta) delta->mark_dirty(vs.logical_idx);
        e->stat_hbm_evictions.fetch_add(1ULL, std::memory_order_relaxed);
    }
    vs.logical_idx = new_lidx;
    vs.batch_pin_seq = pin_seq;
    vs.freq = init_freq;
    vs.pinned = init_pin;
    pt[new_lidx] = static_cast<int32_t>(victim_gslot);
    if (delta) delta->mark_dirty(new_lidx);
    return victim_gslot;
}

static inline uint32_t contiguous_or_alloc_lba(MFlashUnifiedEngine *e, int q_idx, int32_t lidx) {
    const uint32_t stride = mflash_u_lba_stride(e->max_logical_blks);
    if (static_cast<uint64_t>(e->num_qsa_layers) * static_cast<uint64_t>(stride) <= e->num_ssd_sectors &&
        lidx >= 0 && static_cast<uint32_t>(lidx) < e->max_logical_blks) {
        return mflash_u_logical_to_lba(e->max_logical_blks, q_idx, lidx);
    }
    if (e->ssd_cursor >= e->num_ssd_sectors) e->ssd_cursor = 0ULL;
    return static_cast<uint32_t>(e->ssd_cursor++);
}

// ======================== Poller: Drain Flushes & Decode Misses ========================

static void rollback_layer_step_tx(MFlashUnifiedEngine *e, int q_idx) {
    int32_t *pt = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    std::vector<HbmAllocUndo> &undos = e->step_hbm_undos[q_idx];
    for (size_t ui = undos.size(); ui > 0U; --ui) {
        const HbmAllocUndo &u = undos[ui - 1U];
        if (u.new_lidx >= 0 && static_cast<uint32_t>(u.new_lidx) < e->max_logical_blks) {
            pt[u.new_lidx] = u.prev_new_pte;
        }
        if (u.evicted && u.prev_meta.logical_idx >= 0 && static_cast<uint32_t>(u.prev_meta.logical_idx) < e->max_logical_blks) {
            pt[u.prev_meta.logical_idx] = u.prev_evicted_pte;
            e->stat_hbm_evictions.fetch_sub(1ULL, std::memory_order_relaxed);
        }
        e->hbm_meta[u.gslot] = u.prev_meta;
        for (size_t fi = u.freq_undos.size(); fi > 0U; --fi) {
            e->hbm_meta[u.freq_undos[fi - 1U].gslot].freq = u.freq_undos[fi - 1U].prev_freq;
        }
        e->hbm_clock_hand[q_idx] = u.prev_hand;
        e->hbm_free_cursor[q_idx] = u.prev_free_cursor;
        e->dram_policies[q_idx].restore_removed_slot(u.dram_undo, pt);
    }
    undos.clear();
    e->delta_builders[q_idx].rollback_to(e->step_prev_delta_cnt[q_idx]);
    e->cur_write_alloc_cnt[q_idx] = 0U;
    e->cur_write_alloc_slots[q_idx].clear();
    e->h_doorbells[q_idx].host_pt_dirty = (e->step_prev_delta_cnt[q_idx] > 0U) ? 1U : 0U;
    e->step_txn_open[q_idx] = false;
}

static void sync_gpu_decode_allocs(MFlashUnifiedEngine *e, int q_idx, uint32_t pin_seq) {
    if (e->h_decode_free_head == nullptr || e->h_decode_allocs == nullptr || e->decode_free_per_layer == 0U) return;
    const uint32_t raw_head = *reinterpret_cast<const volatile uint32_t *>(&e->h_decode_free_head[q_idx]);
    const uint32_t cur_head = std::min<uint32_t>(raw_head, e->decode_free_per_layer);
    if (cur_head <= e->host_decode_free_synced[q_idx]) return;
    int32_t *pt_layer = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    uint8_t *ac_layer = &e->h_access_cnt[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    const size_t base_off = static_cast<size_t>(q_idx) * MFLASH_U_MAX_DECODE_FREE;
    for (uint32_t i = e->host_decode_free_synced[q_idx]; i < cur_head; ++i) {
        const PtDelta a = e->h_decode_allocs[base_off + i];
        if (a.lidx >= 0 && static_cast<uint32_t>(a.lidx) < e->max_logical_blks && a.new_pte >= 0) {
            pt_layer[a.lidx] = a.new_pte;
            ac_layer[a.lidx] = 2U;
            const uint32_t gslot = static_cast<uint32_t>(a.new_pte);
            if (gslot < e->hbm_slots_total) {
                // GPU decode-free blocks have no NVMe copy; permanently pin them in HBM until reset/prepare_decode.
                e->hbm_meta[gslot] = HbmSlotMeta{a.lidx, pin_seq, 3U, 1U, {}};
            }
        }
    }
    e->host_decode_free_synced[q_idx] = cur_head;
}

static void drain_verify_layer_flushes(
    MFlashUnifiedEngine *e,
    int q_idx,
    uint32_t pin_seq,
    bool alloc_hbm = false,
    std::vector<HbmAllocUndo> *undo_log = nullptr
) {
    if (!e->verify_initialized.load(std::memory_order_acquire) || e->h_verify_flush_rings == nullptr) return;
    uint8_t *ac_layer = &e->h_access_cnt[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    uint8_t *wa_buf = e->cur_write_alloc_buf[q_idx];
    VerifyFlushLayerRing *ring = &e->h_verify_flush_rings[q_idx];

    while (true) {
        const uint64_t next_seq = e->last_verify_flush_seq[q_idx] + 1ULL;
        const uint32_t rslot = static_cast<uint32_t>(e->last_verify_flush_seq[q_idx] & (MFLASH_U_VERIFY_FLUSH_CAP - 1U));
        const VerifyFlushEntry *ent = &ring->entries[rslot];
        if (*reinterpret_cast<const volatile uint64_t *>(&ent->seq) != next_seq) break;
        std::atomic_thread_fence(std::memory_order_acquire);

        const int32_t r_slot = ent->req_slot;
        const int32_t bid = ent->bid;
        if (r_slot > 0 && static_cast<uint32_t>(r_slot) < e->max_bs && bid >= 0) {
            const int32_t lidx = e->req_base_blk[r_slot] + bid;
            if (lidx >= 0 && static_cast<uint32_t>(lidx) < e->max_logical_blks) {
                if (bid + 1 > e->req_saved_blks[r_slot]) e->req_saved_blks[r_slot] = bid + 1;
                const uint32_t lba = contiguous_or_alloc_lba(e, q_idx, lidx);
                lba_layer[lidx] = lba;
                ac_layer[lidx] = 2U;
                if (alloc_hbm && wa_buf != nullptr) {
                    const uint32_t slot = hbm_clock_alloc_slot(e, q_idx, lidx, pin_seq, 3U, (bid < 16) ? 1U : 0U, true, undo_log);
                    if (slot != 0xFFFFFFFFU) {
                        const uint32_t idx = e->cur_write_alloc_cnt[q_idx]++;
                        memcpy(wa_buf + static_cast<size_t>(idx) * MFLASH_U_FP8_BLOCK_BYTES, ent->fp8_blk, MFLASH_U_FP8_BLOCK_BYTES);
                        e->cur_write_alloc_slots[q_idx].push_back(slot);
                    }
                }
                enqueue_async_flush(e, lba, ent->fp8_blk);
            }
        }
        e->last_verify_flush_seq[q_idx] = next_seq;
    }
}

static void drain_layer_flushes(MFlashUnifiedEngine *e, int q_idx, uint32_t pin_seq, UnifiedLayerDoorbell *db, bool alloc_hbm = true, std::vector<HbmAllocUndo> *undo_log = nullptr) {
    sync_gpu_decode_allocs(e, q_idx, pin_seq);
    drain_verify_layer_flushes(e, q_idx, pin_seq, alloc_hbm, undo_log);
    uint8_t *ac_layer = &e->h_access_cnt[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    uint8_t *wa_buf = e->cur_write_alloc_buf[q_idx];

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
                    const uint32_t lba = contiguous_or_alloc_lba(e, q_idx, lidx);
                    lba_layer[lidx] = lba;
                    ac_layer[lidx] = 2U;

                    if (alloc_hbm) {
                        const uint32_t slot = hbm_clock_alloc_slot(e, q_idx, lidx, pin_seq, 3U, (bid < 16) ? 1U : 0U, true, undo_log);
                        if (slot != 0xFFFFFFFFU) {
                            const uint32_t idx = e->cur_write_alloc_cnt[q_idx]++;
                            memcpy(wa_buf + static_cast<size_t>(idx) * MFLASH_U_FP8_BLOCK_BYTES, db->flush_data[b], MFLASH_U_FP8_BLOCK_BYTES);
                            e->cur_write_alloc_slots[q_idx].push_back(slot);
                        }
                    }

                    enqueue_async_flush(e, lba, db->flush_data[b]);
                }
            }
            e->last_flush_seq[q_idx][b] = fseq;
        }
    }
}

static void process_decode_miss(MFlashUnifiedEngine *e, int q_idx, uint64_t pseq) {
    std::atomic_thread_fence(std::memory_order_acquire);
    UnifiedLayerDoorbell *db = &e->h_doorbells[q_idx];
    uint32_t bs = db->batch_size;
    if (bs > e->max_bs) bs = e->max_bs;

    const int bank = q_idx & 1;
    uint8_t *buf_base = e->h_staging + static_cast<size_t>(bank) * static_cast<size_t>(MFLASH_U_MAX_MISS_PER_LAYER) * MFLASH_U_SECTOR_BYTES;

    const auto t_lru0 = std::chrono::steady_clock::now();

    e->host_pin_seq += 1U;
    if (e->host_pin_seq == 0U) e->host_pin_seq = 1U;
    e->cur_write_alloc_slots[q_idx].clear();
    e->cur_write_alloc_cnt[q_idx] = 0U;
    const uint32_t pin_seq = e->host_pin_seq;

    // 1. Ingest GPU L2 Touch Bitmap flushed by GPU before ringing Doorbell
    const uint32_t *h_bits_layer = (e->dram_slots_per_layer > 0U && e->h_dram_touched_bits != nullptr)
        ? (e->h_dram_touched_bits + static_cast<size_t>(q_idx) * static_cast<size_t>(e->touched_words))
        : nullptr;
    if (db->touched_dirty_flag != 0U && h_bits_layer != nullptr) {
        e->dram_policies[q_idx].ingest_touch_bitmap(h_bits_layer, db->touched_words, pin_seq);
    }

    if (!e->step_txn_open[q_idx]) {
        e->step_txn_open[q_idx] = true;
        e->step_prev_delta_cnt[q_idx] = e->delta_builders[q_idx].pending_count();
        e->step_hbm_undos[q_idx].clear();
    }
    drain_layer_flushes(e, q_idx, pin_seq, db, true, &e->step_hbm_undos[q_idx]);

    uint8_t *ac_layer = &e->h_access_cnt[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    const uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    int32_t *pt = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];

    uint32_t mc = 0U;
    uint32_t stg_cnt = 0U; // in 4 KiB sectors
    uint32_t hbm_hits = 0U;
    uint32_t dram_hits = 0U;
    uint32_t ssd_misses = 0U;
    const bool has_dram = (e->dram_slots_per_layer > 0U && e->h_dram_pool != nullptr);

    e->miss_reqs_tmp.clear();
    uint32_t max_flush_ticket_needed = 0U;
    std::vector<uint32_t> cpu_dram_touch_bits(has_dram ? e->touched_words : 0U, 0U);
    bool any_cpu_dram_touch = false;
    const uint32_t layer_dram_base = static_cast<uint32_t>(q_idx) * e->dram_slots_per_layer;

    const uint32_t wa_cnt_cur = e->cur_write_alloc_cnt[q_idx];
    uint32_t ssd_hbm_alloc_cnt = 0U;
    CompactLayerCtrl *clc = (e->h_compact != nullptr) ? &e->h_compact[q_idx] : nullptr;
    const bool use_compact = (clc != nullptr && clc->gpu_compact_eligible != 0U && has_dram &&
                              clc->overflow == 0U &&
                              clc->miss_cnt <= static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER));
    uint32_t compact_res_cnt = 0U;

    struct CompactDramStage {
        uint32_t gslot;
        uint16_t b;
        uint16_t pos;
    };
    std::vector<CompactDramStage> compact_dram_stage;

    if (use_compact) {
        hbm_hits = clc->hbm_hits;
        dram_hits = clc->dram_hits;
        if (e->h_hbm_touched_bits != nullptr && e->hbm_touched_words > 0U) {
            const uint32_t *h_hbm_bits = e->h_hbm_touched_bits + static_cast<size_t>(q_idx) * static_cast<size_t>(e->hbm_touched_words);
            const uint32_t layer_hbase = static_cast<uint32_t>(q_idx) * e->hbm_slots_per_layer;
            for (uint32_t w = 0U; w < e->hbm_touched_words; ++w) {
                uint32_t word = h_hbm_bits[w];
                while (word != 0U) {
                    const unsigned bit = static_cast<unsigned>(__builtin_ctz(word));
                    word &= (word - 1U);
                    const uint32_t lslot = (w << 5) + bit;
                    if (lslot < e->hbm_slots_per_layer) {
                        HbmSlotMeta &sm = e->hbm_meta[layer_hbase + lslot];
                        sm.batch_pin_seq = pin_seq;
                        if (sm.freq < 3U) ++sm.freq;
                        if (sm.logical_idx >= 0 && static_cast<uint32_t>(sm.logical_idx) < e->max_logical_blks) {
                            uint8_t &ac = ac_layer[sm.logical_idx];
                            if (ac < 255U) ++ac;
                        }
                    }
                }
            }
        }
        if (db->touched_dirty_flag != 0U && h_bits_layer != nullptr) {
            const LayerDramPolicy &pol_ref = e->dram_policies[q_idx];
            for (uint32_t w = 0U; w < db->touched_words; ++w) {
                uint32_t word = h_bits_layer[w];
                while (word != 0U) {
                    const unsigned bit = static_cast<unsigned>(__builtin_ctz(word));
                    word &= (word - 1U);
                    const int32_t dl = pol_ref.slot_owner_lidx((w << 5) + bit);
                    if (dl >= 0 && static_cast<uint32_t>(dl) < e->max_logical_blks) {
                        uint8_t &ac = ac_layer[dl];
                        if (ac < 255U) ++ac;
                    }
                }
            }
        }
        const uint32_t cm_cnt = clc->miss_cnt;
        for (uint32_t k = 0U; k < cm_cnt; ++k) {
            const CompactMissItem item = clc->misses[k];
            const int32_t lidx = item.lidx;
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
                    clc->resolved[compact_res_cnt++] = CompactResolvedSlot{item.b, item.pos, static_cast<uint32_t>(pte)};
                } else {
                    const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
                    ++dram_hits;
                    compact_dram_stage.push_back(CompactDramStage{gslot, item.b, item.pos});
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
                continue;
            }
            const uint32_t lba = lba_layer[lidx];
            const uint32_t ft = (lba < e->lba_flush_seq.size()) ? e->lba_flush_seq[lba] : 0U;
            if (ft > max_flush_ticket_needed) max_flush_ticket_needed = ft;
            e->miss_reqs_tmp.push_back({lba, 0x80000000U, lidx, item.b, item.pos});
            ++ssd_misses;
        }
    } else {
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
                    const uint32_t lba = lba_layer[lidx];
                    const uint32_t ft = (lba < e->lba_flush_seq.size()) ? e->lba_flush_seq[lba] : 0U;
                    if (ft > max_flush_ticket_needed) max_flush_ticket_needed = ft;

                    uint32_t alloc_slot = 0xFFFFFFFFU;
                    if (!has_dram && ac >= 2U &&
                        (mc + ssd_hbm_alloc_cnt + wa_cnt_cur) < static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER)) {
                        const uint8_t init_freq = (ac >= 3U) ? 2U : 1U;
                        alloc_slot = hbm_clock_alloc_slot(e, q_idx, lidx, pin_seq, init_freq, (bid < 16) ? 1U : 0U, true, &e->step_hbm_undos[q_idx]);
                    }
                    if (alloc_slot != 0xFFFFFFFFU) {
                        e->miss_reqs_tmp.push_back({lba, alloc_slot, lidx, 0U, 0U});
                        s_out[cnt_b++] = alloc_slot;
                        ++ssd_hbm_alloc_cnt;
                    } else {
                        const uint32_t out_idx = b * static_cast<uint32_t>(MFLASH_U_TOPK_BLKS) + cnt_b;
                        s_out[cnt_b++] = 0U;
                        e->miss_reqs_tmp.push_back({lba, 0x80000000U | out_idx, lidx, 0U, 0U});
                    }
                    ++ssd_misses;
                }
            }
            db->valid_blk_counts[b] = cnt_b;
        }
    }

    if (any_cpu_dram_touch && has_dram) {
        e->dram_policies[q_idx].ingest_touch_bitmap(cpu_dram_touch_bits.data(), e->touched_words, pin_seq);
    }

    const auto t_lru1 = std::chrono::steady_clock::now();
    wait_flush_ticket(e, max_flush_ticket_needed);

    auto rollback_p2_on_error = [&]() {
        rollback_layer_step_tx(e, q_idx);
        db->timeout_flag = 1U;
        if (e->h_timeout_flag != nullptr) __atomic_store_n(e->h_timeout_flag, 1U, __ATOMIC_RELEASE);
        db->miss_count = 0U;
        db->pt_delta_count = 0U;
        if (clc != nullptr) {
            clc->use_compact = 0U;
            clc->resolved_cnt = 0U;
        }
        for (uint32_t b = 0; b < bs; ++b) db->valid_blk_counts[b] = 0U;
        e->last_posted_seq[q_idx] = pseq;
        std::atomic_thread_fence(std::memory_order_release);
        *reinterpret_cast<volatile uint64_t *>(&db->ready_seq) = pseq;
    };

    if (e->h_timeout_flag != nullptr && __atomic_load_n(e->h_timeout_flag, __ATOMIC_ACQUIRE) != 0U) {
        rollback_p2_on_error();
        return;
    }

    const uint32_t wa_cnt = e->cur_write_alloc_cnt[q_idx];
    const uint64_t need_stg = static_cast<uint64_t>(stg_cnt) + static_cast<uint64_t>(wa_cnt) +
                              static_cast<uint64_t>(ssd_misses) + static_cast<uint64_t>(compact_dram_stage.size());
    if (need_stg > static_cast<uint64_t>(MFLASH_U_MAX_MISS_PER_LAYER)) {
        fprintf(stderr, "mflash_unified decode staging overflow q_idx=%d need_stg=%llu > max=%d\n",
                q_idx, static_cast<unsigned long long>(need_stg), MFLASH_U_MAX_MISS_PER_LAYER);
        rollback_p2_on_error();
        return;
    }

    if (ssd_misses > 0U) {
        std::sort(e->miss_reqs_tmp.begin(), e->miss_reqs_tmp.end(),
                  [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });

        const uint32_t stg_cap = (static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER) > stg_cnt + wa_cnt + static_cast<uint32_t>(compact_dram_stage.size()))
            ? (static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER) - stg_cnt - wa_cnt - static_cast<uint32_t>(compact_dram_stage.size()))
            : 0U;
        uint32_t stg_cur = 0U;
        const uint32_t gap_limit = (e->max_gap >= 0) ? static_cast<uint32_t>(e->max_gap) : 1U;
        e->spans_tmp.clear();
        e->miss_offs_tmp.resize(ssd_misses);

        uint32_t i = 0U;
        while (i < ssd_misses) {
            const uint32_t lba0 = e->miss_reqs_tmp[i].lba;
            uint32_t j = i;
            while (j + 1U < ssd_misses) {
                const uint32_t nlba = e->miss_reqs_tmp[j + 1U].lba;
                const uint32_t plba = e->miss_reqs_tmp[j].lba;
                if (nlba < plba) break;
                const uint32_t gap = (nlba > plba) ? (nlba - plba - 1U) : 0U;
                const uint32_t new_span = (nlba - lba0) + 1U;
                const uint32_t rem = ssd_misses - (j + 2U);
                if (gap > gap_limit || new_span > 32U || (stg_cur + new_span + rem) > stg_cap) break;
                ++j;
            }
            const uint32_t span_blks = (e->miss_reqs_tmp[j].lba - lba0) + 1U;
            for (uint32_t t = i; t <= j; ++t) {
                const uint32_t sec_off = stg_cnt + stg_cur + (e->miss_reqs_tmp[t].lba - lba0);
                e->miss_offs_tmp[t] = sec_off;
                const uint32_t hs = e->miss_reqs_tmp[t].hbm_slot;
                if (hs & 0x80000000U) {
                    if (use_compact) {
                        clc->resolved[compact_res_cnt++] = CompactResolvedSlot{
                            e->miss_reqs_tmp[t].out_b,
                            e->miss_reqs_tmp[t].out_pos,
                            MFLASH_U_SRC_TAG_STAGING_BIT | sec_off
                        };
                    } else {
                        db->resolved_slots[hs & 0x7FFFFFFFU] = MFLASH_U_SRC_TAG_STAGING_BIT | sec_off;
                    }
                } else if (mc < static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER)) {
                    db->miss_dst_slots[mc] = hs;
                    db->miss_src_tags[mc] = sec_off;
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
            fprintf(stderr, "mflash_unified decode io_uring read err=%d q_idx=%d ssd_misses=%u\n", rc, q_idx, ssd_misses);
            rollback_p2_on_error();
            return;
        }
        stg_cnt += stg_cur;
    }
    if (!compact_dram_stage.empty() && e->h_dram_pool != nullptr) {
        for (const auto &ds : compact_dram_stage) {
            if (stg_cnt >= static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER)) break;
            memcpy(buf_base + static_cast<size_t>(stg_cnt) * MFLASH_U_SECTOR_BYTES,
                   e->h_dram_pool + static_cast<size_t>(ds.gslot) * MFLASH_U_FP8_BLOCK_BYTES, MFLASH_U_FP8_BLOCK_BYTES);
            clc->resolved[compact_res_cnt++] = CompactResolvedSlot{ds.b, ds.pos, MFLASH_U_SRC_TAG_STAGING_BIT | stg_cnt};
            ++stg_cnt;
        }
    }
    if (clc != nullptr) {
        clc->resolved_cnt = compact_res_cnt;
        clc->use_compact = use_compact ? 1U : 0U;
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

    if (e->h_timeout_flag != nullptr && __atomic_load_n(e->h_timeout_flag, __ATOMIC_ACQUIRE) != 0U) {
        rollback_p2_on_error();
        return;
    }

    // Flush deduplicated PtDelta entries (from write-alloc HBM slots or prior step)
    e->delta_builders[q_idx].flush_to_doorbell(pt, db);
    const bool do_post_admit = has_dram && (ssd_misses > 0U);
    db->host_pt_dirty = do_post_admit ? 1U : 0U;

    const auto t_io1 = std::chrono::steady_clock::now();

    db->miss_count = mc;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (e->h_timeout_flag != nullptr && __atomic_load_n(e->h_timeout_flag, __ATOMIC_ACQUIRE) != 0U) {
        rollback_p2_on_error();
        return;
    }
    e->step_txn_open[q_idx] = false;
    e->step_hbm_undos[q_idx].clear();
    *reinterpret_cast<volatile uint64_t *>(&db->ready_seq) = pseq;

    // Off-critical-path Tier-2 DRAM admission AFTER waking GPU
    if (has_dram) {
        LayerDramPolicy &pol = e->dram_policies[q_idx];
        LayerPtDeltaBuilder &delta = e->delta_builders[q_idx];
        const uint32_t stride_lba = mflash_u_lba_stride(e->max_logical_blks);
        const bool contig_ok = (static_cast<uint64_t>(e->num_qsa_layers) * static_cast<uint64_t>(stride_lba) <= e->num_ssd_sectors);

        auto admit_dram_block = [&](int32_t lidx, const uint8_t *src_blk, uint8_t init_freq) {
            if (lidx < 0 || static_cast<uint32_t>(lidx) >= e->max_logical_blks || pt[lidx] >= 0) return;
            if (init_freq == 0U && !pol.has_free_slot()) return;
            const int32_t gslot = pol.alloc_and_insert(lidx, pin_seq, init_freq, pt, &delta);
            if (gslot >= 0) {
                memcpy(e->h_dram_pool + static_cast<size_t>(gslot) * MFLASH_U_FP8_BLOCK_BYTES, src_blk, MFLASH_U_FP8_BLOCK_BYTES);
            }
        };

        for (uint32_t t = 0; t < ssd_misses; ++t) {
            const int32_t lidx = e->miss_reqs_tmp[t].logical_idx;
            const uint8_t ac_v = ac_layer[lidx];
            if (pt[lidx] < 0 && (ac_v >= 2U || pol.has_free_slot())) {
                const uint32_t sec_off = e->miss_offs_tmp[t];
                const uint8_t *src_ptr = buf_base + static_cast<size_t>(sec_off) * MFLASH_U_SECTOR_BYTES;
                const uint8_t freq_v = (ac_v >= 3U) ? 3U : static_cast<uint8_t>(std::max<uint8_t>(1U, ac_v));
                admit_dram_block(lidx, src_ptr, freq_v);
            }
        }

        // Free-slot span backfill via Contiguous LBA
        if (contig_ok && pol.has_free_slot() && delta.has_room(2U) && ssd_misses > 0U) {
            for (const auto &sp : e->spans_tmp) {
                if (!pol.has_free_slot() || !delta.has_room(2U)) break;
                for (uint32_t k = 0; k < sp.n_blks && pol.has_free_slot() && delta.has_room(2U); ++k) {
                    int32_t out_q = -1, lidx = -1;
                    mflash_u_lba_to_logical_base(e->max_logical_blks, sp.lba0 + k, &out_q, &lidx);
                    if (out_q == q_idx && lidx >= 0 && static_cast<uint32_t>(lidx) < e->max_logical_blks && pt[lidx] < 0) {
                        admit_dram_block(lidx, buf_base + static_cast<size_t>(sp.staging_off_blks + k) * MFLASH_U_FP8_BLOCK_BYTES, 1U);
                    }
                }
            }
        }
    }

    e->last_posted_seq[q_idx] = pseq;

    e->stat_cpu_hbm_hits.fetch_add(hbm_hits, std::memory_order_relaxed);
    e->stat_cpu_dram_hits.fetch_add(dram_hits, std::memory_order_relaxed);
    e->stat_ssd_misses.fetch_add(ssd_misses, std::memory_order_relaxed);

    const double lru_us = std::chrono::duration<double, std::micro>(t_lru1 - t_lru0).count();
    const double io_us = std::chrono::duration<double, std::micro>(t_io1 - t_lru1).count();
    e->stat_bg_lru_us.store(e->stat_bg_lru_us.load(std::memory_order_relaxed) + lru_us, std::memory_order_relaxed);
    e->stat_bg_uring_us.store(e->stat_bg_uring_us.load(std::memory_order_relaxed) + io_us, std::memory_order_relaxed);
}

static void process_verify_phase2(MFlashUnifiedEngine *e, int q_idx, uint64_t vseq) {
    std::atomic_thread_fence(std::memory_order_acquire);
    VerifyMissDoorbell *vdb = &e->h_verify_miss_db[q_idx];
    const auto t0 = std::chrono::steady_clock::now();

    if (vdb->overflow_flag != 0U) {
        vdb->timeout_flag = 1U;
        if (e->h_timeout_flag != nullptr) __atomic_store_n(e->h_timeout_flag, 1U, __ATOMIC_RELEASE);
        std::atomic_thread_fence(std::memory_order_release);
        *reinterpret_cast<volatile uint64_t *>(&vdb->ready_seq) = vseq;
        e->last_verify_posted_seq[q_idx] = vseq;
        return;
    }

    e->host_pin_seq += 1U;
    if (e->host_pin_seq == 0U) e->host_pin_seq = 1U;
    const uint32_t pin_seq = e->host_pin_seq;

    drain_layer_flushes(e, q_idx, pin_seq, &e->h_doorbells[q_idx], false);

    uint8_t *ac_layer = &e->h_access_cnt[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    const uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
    const int32_t *pt = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];

    uint32_t mc = vdb->miss_cnt;
    if (mc > static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER)) mc = static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER);

    e->miss_reqs_tmp.clear();
    uint32_t max_flush_ticket_needed = 0U;
    uint32_t hbm_hits = 0U;
    uint32_t dram_hits = 0U;

    for (uint32_t m = 0U; m < mc; ++m) {
        const int32_t lidx = vdb->miss_lidx[m];
        if (lidx < 0 || static_cast<uint32_t>(lidx) >= e->max_logical_blks) {
            vdb->miss_resolved[m] = 0U;
            continue;
        }
        uint8_t &ac = ac_layer[lidx];
        if (ac < 255U) ++ac;

        const int32_t pte = pt[lidx];
        if (pte >= 0) {
            if ((pte & MFLASH_U_PTE_TIER_DRAM_BIT) == 0) {
                ++hbm_hits;
                const uint32_t hslot = static_cast<uint32_t>(pte);
                if (hslot < e->hbm_slots_total) {
                    e->hbm_meta[hslot].batch_pin_seq = pin_seq;
                    if (e->hbm_meta[hslot].freq < 3U) ++e->hbm_meta[hslot].freq;
                }
                vdb->miss_resolved[m] = hslot;
            } else {
                ++dram_hits;
                const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
                vdb->miss_resolved[m] = MFLASH_U_SRC_TAG_DRAM_BIT | gslot;
            }
        } else {
            const uint32_t lba = lba_layer[lidx];
            if (lba == 0xFFFFFFFFU) {
                fprintf(stderr, "mflash_unified verify unmapped lidx=%d q_idx=%d\n", lidx, q_idx);
                vdb->timeout_flag = 1U;
                if (e->h_timeout_flag != nullptr) __atomic_store_n(e->h_timeout_flag, 1U, __ATOMIC_RELEASE);
                std::atomic_thread_fence(std::memory_order_release);
                *reinterpret_cast<volatile uint64_t *>(&vdb->ready_seq) = vseq;
                e->last_verify_posted_seq[q_idx] = vseq;
                return;
            }
            const uint32_t ft = (lba < e->lba_flush_seq.size()) ? e->lba_flush_seq[lba] : 0U;
            if (ft > max_flush_ticket_needed) max_flush_ticket_needed = ft;
            e->miss_reqs_tmp.push_back({lba, m, lidx, 0U, 0U});
        }
    }

    const auto t_lru1 = std::chrono::steady_clock::now();
    wait_flush_ticket(e, max_flush_ticket_needed);

    const uint32_t ssd_cnt = static_cast<uint32_t>(e->miss_reqs_tmp.size());
    if (ssd_cnt > 0U) {
        const int bank = q_idx & 1;
        uint8_t *buf_base = e->h_staging + static_cast<size_t>(bank) * static_cast<size_t>(MFLASH_U_MAX_MISS_PER_LAYER) * MFLASH_U_SECTOR_BYTES;
        std::sort(e->miss_reqs_tmp.begin(), e->miss_reqs_tmp.end(),
                  [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });

        const uint32_t stg_cap = static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER);
        const uint32_t gap_limit = (e->max_gap >= 0) ? static_cast<uint32_t>(e->max_gap) : 1U;
        uint32_t stg_cur = 0U;
        e->spans_tmp.clear();

        uint32_t i = 0U;
        while (i < ssd_cnt) {
            const uint32_t lba0 = e->miss_reqs_tmp[i].lba;
            uint32_t j = i;
            while (j + 1U < ssd_cnt) {
                const uint32_t nlba = e->miss_reqs_tmp[j + 1U].lba;
                const uint32_t plba = e->miss_reqs_tmp[j].lba;
                if (nlba < plba) break;
                const uint32_t gap = (nlba > plba) ? (nlba - plba - 1U) : 0U;
                const uint32_t new_span = (nlba - lba0) + 1U;
                const uint32_t rem = ssd_cnt - (j + 2U);
                if (gap > gap_limit || new_span > 32U || (stg_cur + new_span + rem) > stg_cap) break;
                ++j;
            }
            const uint32_t span_blks = (e->miss_reqs_tmp[j].lba - lba0) + 1U;
            if ((stg_cur + span_blks) > stg_cap) {
                vdb->overflow_flag = 1U;
                vdb->timeout_flag = 1U;
                if (e->h_timeout_flag != nullptr) __atomic_store_n(e->h_timeout_flag, 1U, __ATOMIC_RELEASE);
                std::atomic_thread_fence(std::memory_order_release);
                *reinterpret_cast<volatile uint64_t *>(&vdb->ready_seq) = vseq;
                e->last_verify_posted_seq[q_idx] = vseq;
                return;
            }
            for (uint32_t t = i; t <= j; ++t) {
                const uint32_t sec_off = stg_cur + (e->miss_reqs_tmp[t].lba - lba0);
                const uint32_t m_idx = e->miss_reqs_tmp[t].hbm_slot;
                vdb->miss_resolved[m_idx] = MFLASH_U_SRC_TAG_STAGING_BIT | sec_off;
            }
            e->spans_tmp.push_back({lba0, stg_cur, span_blks});
            stg_cur += span_blks;
            i = j + 1U;
        }
        e->stat_spans.fetch_add(e->spans_tmp.size(), std::memory_order_relaxed);
        const int rc = parallel_uring_read_spans(
            e, e->spans_tmp.data(), static_cast<uint32_t>(e->spans_tmp.size()), buf_base, 0U, true
        );
        if (rc != 0) {
            fprintf(stderr, "mflash_unified verify io_uring err=%d q_idx=%d ssd_cnt=%u\n", rc, q_idx, ssd_cnt);
            vdb->timeout_flag = 1U;
            if (e->h_timeout_flag != nullptr) __atomic_store_n(e->h_timeout_flag, 1U, __ATOMIC_RELEASE);
        }
    }

    const auto t_io1 = std::chrono::steady_clock::now();
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint64_t *>(&vdb->ready_seq) = vseq;
    e->last_verify_posted_seq[q_idx] = vseq;

    e->stat_cpu_hbm_hits.fetch_add(hbm_hits, std::memory_order_relaxed);
    e->stat_cpu_dram_hits.fetch_add(dram_hits, std::memory_order_relaxed);
    e->stat_ssd_misses.fetch_add(ssd_cnt, std::memory_order_relaxed);
    const double lru_us = std::chrono::duration<double, std::micro>(t_lru1 - t0).count();
    const double io_us = std::chrono::duration<double, std::micro>(t_io1 - t_lru1).count();
    e->stat_bg_lru_us.store(e->stat_bg_lru_us.load(std::memory_order_relaxed) + lru_us, std::memory_order_relaxed);
    e->stat_bg_uring_us.store(e->stat_bg_uring_us.load(std::memory_order_relaxed) + io_us, std::memory_order_relaxed);
}

static void handle_ngram_reg(MFlashUnifiedEngine *e) {
    struct iovec iovs[2]{};
    unsigned nr_iovs = 0U;
    const size_t st_bytes = static_cast<size_t>(MFLASH_U_STAGING_BANKS) * MFLASH_U_MAX_MISS_PER_LAYER * MFLASH_U_SECTOR_BYTES;
    if (e->h_staging != nullptr) {
        iovs[nr_iovs++] = {e->h_staging, st_bytes};
    }
    e->ngram.buf_idx = static_cast<uint16_t>(nr_iovs);
    if (e->ngram.h_staging != nullptr) {
        iovs[nr_iovs++] = {e->ngram.h_staging, static_cast<size_t>(MFLASH_U_NGRAM_STAGING_BYTES)};
    }

    int fds[2]{};
    int nr_fds = 0;
    if (e->ssd_fd >= 0) fds[nr_fds++] = e->ssd_fd;
    if (e->ngram.fd >= 0) fds[nr_fds++] = e->ngram.fd;

    int rc = 0;
    for (uint32_t i = 0U; i < e->io_workers; ++i) {
        const int rci = e->rings[i].reregister(iovs, nr_iovs, fds, nr_fds);
        if (rci != 0 && rc == 0) rc = rci;
    }
    e->ngram.reg_rc.store(rc, std::memory_order_release);
    e->ngram.reg_req.store(false, std::memory_order_release);
    e->ngram.reg_ack.store(true, std::memory_order_release);
}

static void process_ngram_decode(MFlashUnifiedEngine *e, uint64_t seq) {
    std::atomic_thread_fence(std::memory_order_acquire);
    const auto t0 = std::chrono::steady_clock::now();
    NgramDoorbell *db = e->ngram.h_db;
    e->ngram.cache.advance_step();

    const uint32_t n_rows = std::min<uint32_t>(static_cast<uint32_t>(db->n_rows), MFLASH_U_NGRAM_MAX_DECODE_ROWS);
    uint64_t hits = 0ULL;
    for (uint32_t i = 0U; i < n_rows; ++i) {
        const uint32_t sl = db->hit_slots[i];
        if (sl != 0xFFFFFFFFU) {
            e->ngram.cache.pin_slot_if_valid(sl);
            ++hits;
        }
    }

    const uint32_t mc = std::min<uint32_t>(static_cast<uint32_t>(db->miss_count), MFLASH_U_NGRAM_MAX_DECODE_ROWS);
    e->ngram.pf_miss_tmp.clear();
    e->ngram.pf_secs_tmp.clear();
    e->ngram.spans_tmp.clear();
    uint64_t evicts = 0ULL;

    for (uint32_t m = 0U; m < mc; ++m) {
        const int64_t srid = db->miss_row_ids[m];
        if (srid < 0 || static_cast<uint64_t>(srid) >= e->ngram.num_rows) {
            memset(db->miss_fp8_out + static_cast<size_t>(m) * MFLASH_U_NGRAM_ROW_BYTES, 0, MFLASH_U_NGRAM_ROW_BYTES);
            continue;
        }
        e->ngram.pf_miss_tmp.push_back({static_cast<uint64_t>(srid), m});
    }

    if (!e->ngram.pf_miss_tmp.empty()) {
        std::sort(e->ngram.pf_miss_tmp.begin(), e->ngram.pf_miss_tmp.end(),
                  [](const std::pair<uint64_t, uint32_t> &a, const std::pair<uint64_t, uint32_t> &b) {
                      return a.first < b.first;
                  });
        for (const auto &pr : e->ngram.pf_miss_tmp) {
            const uint64_t sec = pr.first >> 5;
            if (e->ngram.pf_secs_tmp.empty() || e->ngram.pf_secs_tmp.back() != sec) {
                e->ngram.pf_secs_tmp.push_back(sec);
            }
        }
        const uint32_t n_secs = static_cast<uint32_t>(e->ngram.pf_secs_tmp.size());
        constexpr uint32_t kMaxWaveSectors = MFLASH_U_NGRAM_STAGING_BYTES / MFLASH_U_SECTOR_BYTES;
        uint32_t sec_base = 0U;
        size_t miss_cursor = 0ULL;
        uint64_t total_spans = 0ULL;

        while (sec_base < n_secs) {
            const uint32_t wave_secs = std::min<uint32_t>(kMaxWaveSectors, n_secs - sec_base);
            const uint32_t wave_end = sec_base + wave_secs;
            e->ngram.spans_tmp.clear();
            uint32_t i = sec_base;
            while (i < wave_end) {
                const uint64_t lba0 = e->ngram.pf_secs_tmp[i];
                uint32_t j = i;
                while (j + 1U < wave_end &&
                       e->ngram.pf_secs_tmp[j + 1U] == e->ngram.pf_secs_tmp[j] + 1ULL &&
                       (j + 1U - i) < 32U) {
                    ++j;
                }
                e->ngram.spans_tmp.push_back({static_cast<uint32_t>(lba0), i - sec_base, (j - i) + 1U});
                i = j + 1U;
            }
            total_spans += e->ngram.spans_tmp.size();

            const int rc = parallel_uring_read_spans(
                e, e->ngram.spans_tmp.data(), static_cast<uint32_t>(e->ngram.spans_tmp.size()),
                e->ngram.h_staging, e->ngram.buf_idx, true, e->ngram.fd
            );
            if (rc != 0) {
                fprintf(stderr, "mflash_unified ngram decode io_uring err=%d mc=%u wave=%u\n", rc, mc, sec_base);
                db->timeout_flag = 1U;
                db->tag_delta_count = 0U;
                std::atomic_thread_fence(std::memory_order_release);
                *reinterpret_cast<volatile uint64_t *>(&db->ready_seq) = seq;
                e->ngram.last_posted_seq = seq;
                return;
            }

            const uint64_t last_wave_sec = e->ngram.pf_secs_tmp[wave_end - 1U];
            uint32_t local_sec_cursor = 0U;
            while (miss_cursor < e->ngram.pf_miss_tmp.size()) {
                const uint64_t rid = e->ngram.pf_miss_tmp[miss_cursor].first;
                const uint64_t sec = rid >> 5;
                if (sec > last_wave_sec) break;
                const uint32_t m = e->ngram.pf_miss_tmp[miss_cursor].second;
                while (local_sec_cursor < wave_secs && e->ngram.pf_secs_tmp[sec_base + local_sec_cursor] < sec) {
                    ++local_sec_cursor;
                }
                const uint8_t *row_ptr = e->ngram.h_staging +
                    static_cast<size_t>(local_sec_cursor) * MFLASH_U_SECTOR_BYTES +
                    static_cast<size_t>(rid & 31ULL) * MFLASH_U_NGRAM_ROW_BYTES;
                memcpy(db->miss_fp8_out + static_cast<size_t>(m) * MFLASH_U_NGRAM_ROW_BYTES, row_ptr, MFLASH_U_NGRAM_ROW_BYTES);
                bool inserted = false, evicted = false;
                const int32_t ins_slot = e->ngram.cache.insert_or_pin(rid, &inserted, &evicted);
                if (ins_slot >= 0 && inserted) {
                    memcpy(e->ngram.h_cache + static_cast<size_t>(ins_slot) * MFLASH_U_NGRAM_ROW_BYTES,
                           row_ptr, MFLASH_U_NGRAM_ROW_BYTES);
                    if (evicted) ++evicts;
                }
                ++miss_cursor;
            }
            sec_base = wave_end;
        }
        e->ngram.stat_unique_sectors.fetch_add(n_secs, std::memory_order_relaxed);
        e->ngram.stat_io_spans.fetch_add(total_spans, std::memory_order_relaxed);
    }

    db->tag_delta_count = e->ngram.cache.flush_deltas(db->tag_deltas, MFLASH_U_NGRAM_MAX_DECODE_ROWS);
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint64_t *>(&db->ready_seq) = seq;
    e->ngram.last_posted_seq = seq;

    const auto t1 = std::chrono::steady_clock::now();
    const double io_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    e->ngram.stat_cpu_hits.fetch_add(hits, std::memory_order_relaxed);
    e->ngram.stat_cpu_misses.fetch_add(mc, std::memory_order_relaxed);
    e->ngram.stat_evictions.fetch_add(evicts, std::memory_order_relaxed);
    e->ngram.stat_io_wait_us.store(e->ngram.stat_io_wait_us.load(std::memory_order_relaxed) + io_us, std::memory_order_relaxed);
}

static void process_ngram_prefill(MFlashUnifiedEngine *e) {
    std::atomic_thread_fence(std::memory_order_acquire);
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t n_rows = e->ngram.prefill_n_rows;
    e->ngram.cache.advance_step();

    uint64_t hits = 0ULL, misses = 0ULL, uniq_secs = 0ULL, spans_cnt = 0ULL, evicts = 0ULL;
    e->ngram.pf_miss_tmp.clear();
    e->ngram.pf_secs_tmp.clear();

    for (uint32_t i = 0U; i < n_rows; ++i) {
        const int64_t srid = e->ngram.h_pf_ids[i];
        if (srid < 0 || static_cast<uint64_t>(srid) >= e->ngram.num_rows) {
            memset(e->ngram.h_pf_fp8 + static_cast<size_t>(i) * MFLASH_U_NGRAM_ROW_BYTES, 0, MFLASH_U_NGRAM_ROW_BYTES);
            continue;
        }
        const uint64_t rid = static_cast<uint64_t>(srid);
        const int32_t slot = e->ngram.cache.lookup_and_pin(rid);
        if (slot >= 0) {
            memcpy(e->ngram.h_pf_fp8 + static_cast<size_t>(i) * MFLASH_U_NGRAM_ROW_BYTES,
                   e->ngram.h_cache + static_cast<size_t>(slot) * MFLASH_U_NGRAM_ROW_BYTES,
                   MFLASH_U_NGRAM_ROW_BYTES);
            ++hits;
        } else {
            e->ngram.pf_miss_tmp.push_back({rid, i});
            ++misses;
        }
    }

    int rc = 0;
    if (!e->ngram.pf_miss_tmp.empty()) {
        std::sort(e->ngram.pf_miss_tmp.begin(), e->ngram.pf_miss_tmp.end(),
                  [](const std::pair<uint64_t, uint32_t> &a, const std::pair<uint64_t, uint32_t> &b) {
                      return a.first < b.first;
                  });
        for (const auto &pr : e->ngram.pf_miss_tmp) {
            const uint64_t sec = pr.first >> 5;
            if (e->ngram.pf_secs_tmp.empty() || e->ngram.pf_secs_tmp.back() != sec) {
                e->ngram.pf_secs_tmp.push_back(sec);
            }
        }
        uniq_secs = e->ngram.pf_secs_tmp.size();
        constexpr size_t kMaxWaveSectors = MFLASH_U_NGRAM_STAGING_BYTES / MFLASH_U_SECTOR_BYTES; // 2048
        size_t w0 = 0ULL;
        size_t m_pos = 0ULL;
        const size_t total_misses = e->ngram.pf_miss_tmp.size();

        while (w0 < e->ngram.pf_secs_tmp.size()) {
            const uint32_t w_cnt = static_cast<uint32_t>(std::min(kMaxWaveSectors, e->ngram.pf_secs_tmp.size() - w0));
            e->ngram.spans_tmp.clear();
            uint32_t i = 0U;
            while (i < w_cnt) {
                const uint64_t lba0 = e->ngram.pf_secs_tmp[w0 + i];
                uint32_t j = i;
                while (j + 1U < w_cnt &&
                       e->ngram.pf_secs_tmp[w0 + j + 1U] == e->ngram.pf_secs_tmp[w0 + j] + 1ULL &&
                       (j + 1U - i) < 32U) {
                    ++j;
                }
                e->ngram.spans_tmp.push_back({static_cast<uint32_t>(lba0), i, (j - i) + 1U});
                i = j + 1U;
            }
            const int wrc = parallel_uring_read_spans(
                e, e->ngram.spans_tmp.data(), static_cast<uint32_t>(e->ngram.spans_tmp.size()),
                e->ngram.h_staging, e->ngram.buf_idx, true, e->ngram.fd
            );
            if (wrc != 0) {
                fprintf(stderr, "mflash_unified ngram prefill io_uring err=%d\n", wrc);
                rc = wrc;
                break;
            }
            spans_cnt += e->ngram.spans_tmp.size();

            const uint64_t max_wave_sec = e->ngram.pf_secs_tmp[w0 + w_cnt - 1U];
            size_t sec_cursor = w0;
            while (m_pos < total_misses) {
                const uint64_t rid = e->ngram.pf_miss_tmp[m_pos].first;
                const uint64_t sec = rid >> 5;
                if (sec > max_wave_sec) break;
                while (sec_cursor < w0 + w_cnt && e->ngram.pf_secs_tmp[sec_cursor] < sec) {
                    ++sec_cursor;
                }
                const size_t local_sec = sec_cursor - w0;
                const uint8_t *row_ptr = e->ngram.h_staging +
                    local_sec * MFLASH_U_SECTOR_BYTES +
                    static_cast<size_t>(rid & 31ULL) * MFLASH_U_NGRAM_ROW_BYTES;
                const uint32_t out_i = e->ngram.pf_miss_tmp[m_pos].second;
                memcpy(e->ngram.h_pf_fp8 + static_cast<size_t>(out_i) * MFLASH_U_NGRAM_ROW_BYTES,
                       row_ptr, MFLASH_U_NGRAM_ROW_BYTES);
                bool inserted = false, evicted = false;
                const int32_t ins_slot = e->ngram.cache.insert_or_pin(rid, &inserted, &evicted);
                if (ins_slot >= 0 && inserted) {
                    memcpy(e->ngram.h_cache + static_cast<size_t>(ins_slot) * MFLASH_U_NGRAM_ROW_BYTES,
                           row_ptr, MFLASH_U_NGRAM_ROW_BYTES);
                    if (evicted) ++evicts;
                }
                ++m_pos;
            }
            w0 += w_cnt;
        }
    }

    const uint32_t nd = e->ngram.cache.flush_deltas(e->ngram.deltas_tmp);
    const uint32_t copy_nd = static_cast<uint32_t>(std::min<size_t>(nd, e->ngram.pf_delta_cap));
    if (copy_nd > 0U && e->ngram.h_pf_deltas != nullptr) {
        memcpy(e->ngram.h_pf_deltas, e->ngram.deltas_tmp.data(), static_cast<size_t>(copy_nd) * sizeof(NgramTagDelta));
    }
    e->ngram.prefill_n_deltas = copy_nd;
    e->ngram.prefill_rc = rc;

    const auto t1 = std::chrono::steady_clock::now();
    const double io_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    e->ngram.stat_cpu_hits.fetch_add(hits, std::memory_order_relaxed);
    e->ngram.stat_cpu_misses.fetch_add(misses, std::memory_order_relaxed);
    e->ngram.stat_unique_sectors.fetch_add(uniq_secs, std::memory_order_relaxed);
    e->ngram.stat_io_spans.fetch_add(spans_cnt, std::memory_order_relaxed);
    e->ngram.stat_evictions.fetch_add(evicts, std::memory_order_relaxed);
    e->ngram.stat_prefill_gathers.fetch_add(1ULL, std::memory_order_relaxed);
    e->ngram.stat_io_wait_us.store(e->ngram.stat_io_wait_us.load(std::memory_order_relaxed) + io_us, std::memory_order_relaxed);

    std::atomic_thread_fence(std::memory_order_release);
    e->ngram.prefill_req.store(false, std::memory_order_release);
    e->ngram.prefill_ack.store(true, std::memory_order_release);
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
            e->flush_target_seq.store(0U, std::memory_order_relaxed);
            e->flush_force_drain.store(false, std::memory_order_relaxed);
            for (auto &m : e->hbm_meta) m = HbmSlotMeta{};
            for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
                e->dram_policies[q].reset();
                e->delta_builders[q].reset();
                e->hbm_free_cursor[q] = 0U;
                e->hbm_clock_hand[q] = 0U;
                e->hbm_decode_pool_start[q] = 0U;
                e->hbm_decode_pool_cnt[q] = 0U;
                e->last_posted_seq[q] = 0ULL;
                e->step_txn_open[q] = false;
                e->step_prev_delta_cnt[q] = 0U;
                e->step_hbm_undos[q].clear();
                e->host_decode_free_synced[q] = 0U;
                e->cur_write_alloc_cnt[q] = 0U;
                e->cur_write_alloc_slots[q].clear();
                e->h_doorbells[q].posted_seq = 0ULL;
                e->h_doorbells[q].ready_seq = 0ULL;
                e->h_doorbells[q].host_pt_dirty = 0U;
                e->h_doorbells[q].touched_dirty_flag = 0U;
                e->h_doorbells[q].pt_delta_count = 0U;
                e->h_doorbells[q].timeout_flag = 0U;
                if (e->h_compact != nullptr) {
                    e->h_compact[q].miss_cnt = 0U;
                    e->h_compact[q].overflow = 0U;
                    e->h_compact[q].gpu_compact_eligible = 0U;
                    e->h_compact[q].use_compact = 0U;
                    e->h_compact[q].resolved_cnt = 0U;
                }
                for (uint32_t b = 0; b < e->max_bs; ++b) {
                    e->last_flush_seq[q][b] = 0ULL;
                    e->h_doorbells[q].slot_flush_seq[b] = 0ULL;
                }
                e->last_verify_posted_seq[q] = 0ULL;
                e->last_verify_flush_seq[q] = 0ULL;
                if (e->h_verify_miss_db != nullptr) {
                    e->h_verify_miss_db[q].posted_seq = 0ULL;
                    e->h_verify_miss_db[q].ready_seq = 0ULL;
                    e->h_verify_miss_db[q].miss_cnt = 0U;
                    e->h_verify_miss_db[q].overflow_flag = 0U;
                    e->h_verify_miss_db[q].timeout_flag = 0U;
                }
                if (e->h_verify_flush_rings != nullptr) {
                    e->h_verify_flush_rings[q].flush_head = 0ULL;
                    for (uint32_t vi = 0U; vi < MFLASH_U_VERIFY_FLUSH_CAP; ++vi) {
                        e->h_verify_flush_rings[q].entries[vi].seq = 0ULL;
                    }
                }
            }
            if (e->h_dram_touched_bits && e->touched_words > 0U) {
                memset(e->h_dram_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->touched_words * sizeof(uint32_t));
            }
            if (e->h_hbm_touched_bits && e->hbm_touched_words > 0U) {
                memset(e->h_hbm_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->hbm_touched_words * sizeof(uint32_t));
            }
            if (e->h_decode_free_head) {
                memset(e->h_decode_free_head, 0, static_cast<size_t>(e->num_qsa_layers) * sizeof(uint32_t));
            }
            if (e->h_decode_allocs) {
                memset(e->h_decode_allocs, 0xFF, static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_DECODE_FREE * sizeof(PtDelta));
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
        if (e->ngram.reg_req.load(std::memory_order_acquire)) {
            handle_ngram_reg(e);
            continue;
        }
        if (e->ngram.prefill_req.load(std::memory_order_acquire)) {
            process_ngram_prefill(e);
            continue;
        }
        bool did_work = false;
        if (e->ngram.attached.load(std::memory_order_acquire) && e->ngram.h_db != nullptr) {
            const uint64_t nseq = *reinterpret_cast<const volatile uint64_t *>(&e->ngram.h_db->posted_seq);
            if (nseq > e->ngram.last_posted_seq) {
                process_ngram_decode(e, nseq);
                did_work = true;
            }
        }
        for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
            const uint64_t pseq = *reinterpret_cast<const volatile uint64_t *>(&e->h_doorbells[q].posted_seq);
            if (pseq > e->last_posted_seq[q]) {
                process_decode_miss(e, static_cast<int>(q), pseq);
                did_work = true;
            }
            if (e->verify_initialized.load(std::memory_order_acquire) && e->h_verify_miss_db != nullptr) {
                const uint64_t vpseq = *reinterpret_cast<const volatile uint64_t *>(&e->h_verify_miss_db[q].posted_seq);
                if (vpseq > e->last_verify_posted_seq[q]) {
                    process_verify_phase2(e, static_cast<int>(q), vpseq);
                    did_work = true;
                }
            }
        }
        if (!did_work) {
            const bool has_ngram_pending =
                e->ngram.reg_req.load(std::memory_order_acquire) ||
                e->ngram.prefill_req.load(std::memory_order_acquire);
            if (has_ngram_pending) {
                continue;
            }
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

    MFlashUnifiedEngine *e = new MFlashUnifiedEngine();
    e->cfg = *cfg;

    e->num_qsa_layers = (cfg->num_qsa_layers > 0U) ? cfg->num_qsa_layers : static_cast<uint32_t>(MFLASH_U_NUM_QSA_LAYERS);
    if (e->num_qsa_layers != static_cast<uint32_t>(MFLASH_U_NUM_QSA_LAYERS)) {
        fprintf(stderr, "mflash_u_create: num_qsa_layers=%u must be %d\n", e->num_qsa_layers, MFLASH_U_NUM_QSA_LAYERS);
        delete e;
        return nullptr;
    }
    e->max_bs = (cfg->max_bs > 0U && cfg->max_bs <= static_cast<uint32_t>(MFLASH_U_MAX_BS))
        ? cfg->max_bs
        : static_cast<uint32_t>(MFLASH_U_MAX_BS);

    const uint32_t raw_blks = (cfg->max_logical_blks > 0U) ? cfg->max_logical_blks : MFLASH_U_DEFAULT_MAX_LOGICAL_BLKS;
    e->max_logical_blks = raw_blks;

    e->hbm_slots_total = cfg->hbm_slots_total;
    e->hbm_slots_per_layer = e->hbm_slots_total / e->num_qsa_layers;
    e->decode_free_per_layer = (cfg->decode_free_per_layer > 0U)
        ? std::min<uint32_t>(cfg->decode_free_per_layer, MFLASH_U_MAX_DECODE_FREE)
        : MFLASH_U_MAX_DECODE_FREE;
    e->uva_ctas = (cfg->uva_ctas > 0U) ? cfg->uva_ctas : 256U;
    e->io_workers = (cfg->io_workers > 0U) ? std::min<uint32_t>(cfg->io_workers, U_MAX_IO_WORKERS) : U_MAX_IO_WORKERS;

    e->d_hbm_pool = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(d_hbm_pool_ptr));
    e->d_tail_kv = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(d_tail_kv_ptr));
    e->num_ssd_sectors = cfg->nvme_cap_bytes / MFLASH_U_SECTOR_BYTES;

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
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_residency_bias), sizeof(float)));
    U_CHECK_CUDA(cudaMemset(e->d_residency_bias, 0, sizeof(float)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_bias_partial_sum),
                            static_cast<size_t>(e->max_bs) * MFLASH_U_BIAS_CHUNKS * sizeof(float)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_bias_partial_cnt),
                            static_cast<size_t>(e->max_bs) * MFLASH_U_BIAS_CHUNKS * sizeof(uint32_t)));
    const int stg_cpu = compute_numa1_cpu(0);
    const int stg_numa = ((stg_cpu >= 32 && stg_cpu < 64) || stg_cpu >= 96) ? 1 : 0;

    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_layer_seq), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_layer_seq, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_wait_ns), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_wait_ns, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_uva_t0_ns), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_uva_t0_ns, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_uva_wait_ns), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_uva_wait_ns, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_steps), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_steps, 0, e->num_qsa_layers * sizeof(uint64_t)));
    if (posix_memalign(reinterpret_cast<void **>(&e->h_timeout_flag), 4096, 4096) != 0) {
        mflash_u_destroy(e);
        return nullptr;
    }
    *e->h_timeout_flag = 0U;
    U_CHECK_CUDA(cudaHostRegister(e->h_timeout_flag, 4096, cudaHostRegisterMapped));
    U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_timeout_flag), e->h_timeout_flag, 0));

    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_stat_hbm_hits), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_stat_hbm_hits, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_stat_dram_hits), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_stat_dram_hits, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_stat_gpu_bypass_steps), e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMemset(e->d_stat_gpu_bypass_steps, 0, e->num_qsa_layers * sizeof(uint64_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_tmp_hbm_cnt), e->num_qsa_layers * sizeof(uint32_t)));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_tmp_dram_cnt), e->num_qsa_layers * sizeof(uint32_t)));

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
    const size_t dfh_bytes = std::max<size_t>(static_cast<size_t>(e->num_qsa_layers) * sizeof(uint32_t), 4096ULL);
    if (posix_memalign(reinterpret_cast<void **>(&e->h_decode_free_head), 4096, dfh_bytes) != 0) {
        mflash_u_destroy(e);
        return nullptr;
    }
    memset(e->h_decode_free_head, 0, dfh_bytes);
    U_CHECK_CUDA(cudaHostRegister(e->h_decode_free_head, dfh_bytes, cudaHostRegisterMapped));
    U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_decode_free_head), e->h_decode_free_head, 0));

    const size_t dfa_bytes = static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_DECODE_FREE * sizeof(PtDelta);
    if (posix_memalign(reinterpret_cast<void **>(&e->h_decode_allocs), 4096, dfa_bytes) != 0) {
        mflash_u_destroy(e);
        return nullptr;
    }
    memset(e->h_decode_allocs, 0xFF, dfa_bytes);
    U_CHECK_CUDA(cudaHostRegister(e->h_decode_allocs, dfa_bytes, cudaHostRegisterMapped));
    U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_decode_allocs), e->h_decode_allocs, 0));
    U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_decode_free_pool), static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_DECODE_FREE * sizeof(uint32_t)));

    U_CHECK_CUDA(cudaStreamCreateWithFlags(&e->s_uva, cudaStreamNonBlocking));
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        U_CHECK_CUDA(cudaEventCreateWithFlags(&e->ev_p2_uva_start[q], cudaEventDisableTiming));
        U_CHECK_CUDA(cudaEventCreateWithFlags(&e->ev_p2_uva_done[q], cudaEventDisableTiming));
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

    const size_t cmp_bytes = static_cast<size_t>(e->num_qsa_layers) * sizeof(CompactLayerCtrl);
    if (posix_memalign(reinterpret_cast<void **>(&e->h_compact), 4096, cmp_bytes) != 0) {
        mflash_u_destroy(e);
        return nullptr;
    }
    first_touch_on_cpu(e->h_compact, cmp_bytes, 0, 0);
    memset(e->h_compact, 0, cmp_bytes);
    U_CHECK_CUDA(cudaHostRegister(e->h_compact, cmp_bytes, cudaHostRegisterMapped));
    U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_compact), e->h_compact, 0));

    const size_t st_bytes = static_cast<size_t>(MFLASH_U_STAGING_BANKS) * MFLASH_U_MAX_MISS_PER_LAYER * MFLASH_U_SECTOR_BYTES;
    if (posix_memalign(reinterpret_cast<void **>(&e->h_staging), 4096, st_bytes) != 0) {
        mflash_u_destroy(e);
        return nullptr;
    }
    first_touch_on_cpu(e->h_staging, st_bytes, stg_cpu, stg_numa);
    U_CHECK_CUDA(cudaHostRegister(e->h_staging, st_bytes, cudaHostRegisterMapped));
    U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_staging), e->h_staging, 0));

    // Tier-2 NUMA-0 Pinned DRAM Pool + Dynamic Touch Bitmap (optional: dram_budget_bytes == 0 supported cleanly)
    if (cfg->dram_budget_bytes >= static_cast<uint64_t>(e->num_qsa_layers) * MFLASH_U_FP8_BLOCK_BYTES) {
        const uint64_t total_vslots = cfg->dram_budget_bytes / MFLASH_U_FP8_BLOCK_BYTES;
        const uint32_t vspl = static_cast<uint32_t>(total_vslots / e->num_qsa_layers);
        if (vspl > 0U) {
            const size_t actual_bytes = static_cast<size_t>(vspl) * e->num_qsa_layers * MFLASH_U_FP8_BLOCK_BYTES;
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

    if (e->hbm_slots_per_layer > 0U && e->dram_slots_per_layer > 0U) {
        e->hbm_touched_words = (e->hbm_slots_per_layer + 31U) >> 5;
        const size_t hbmp_bytes = static_cast<size_t>(e->num_qsa_layers) * e->hbm_touched_words * sizeof(uint32_t);
        U_CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&e->d_hbm_touched_bits), hbmp_bytes));
        U_CHECK_CUDA(cudaMemset(e->d_hbm_touched_bits, 0, hbmp_bytes));
        if (posix_memalign(reinterpret_cast<void **>(&e->h_hbm_touched_bits), 4096, std::max<size_t>(hbmp_bytes, 4096ULL)) != 0) {
            mflash_u_destroy(e);
            return nullptr;
        }
        memset(e->h_hbm_touched_bits, 0, hbmp_bytes);
        U_CHECK_CUDA(cudaHostRegister(e->h_hbm_touched_bits, std::max<size_t>(hbmp_bytes, 4096ULL), cudaHostRegisterMapped));
        U_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_host_hbm_touched_bits), e->h_hbm_touched_bits, 0));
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

    struct iovec reg_iovs[1] = {
        {e->h_staging, st_bytes},
    };
    for (uint32_t i = 0; i < e->io_workers; ++i) {
        const int rc = e->rings[i].init(U_URING_DEPTH, reg_iovs, 1U, e->ssd_fd, true, compute_numa1_cpu(64 + static_cast<int>(i)));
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
    e->lba_flush_seq.assign(static_cast<size_t>(e->num_ssd_sectors), 0U);
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        e->dram_policies[q].init(static_cast<int32_t>(q), e->dram_slots_per_layer, e->max_logical_blks);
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
    e->ngram.destroy();
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        if (e->cur_write_alloc_buf[q]) free(e->cur_write_alloc_buf[q]);
        if (e->ev_p2_uva_start[q]) cudaEventDestroy(e->ev_p2_uva_start[q]);
        if (e->ev_p2_uva_done[q]) cudaEventDestroy(e->ev_p2_uva_done[q]);
    }
    if (e->s_uva) cudaStreamDestroy(e->s_uva);
    if (e->h_staging) { cudaHostUnregister(e->h_staging); free(e->h_staging); }
    if (e->h_compact) { cudaHostUnregister(e->h_compact); free(e->h_compact); }
    if (e->h_doorbells) { cudaHostUnregister(e->h_doorbells); free(e->h_doorbells); }
    if (e->h_dram_pool) {
        if (e->dram_pool_registered) cudaHostUnregister(e->h_dram_pool);
        munmap(e->h_dram_pool, e->dram_pool_bytes);
    }
    if (e->h_dram_touched_bits) { cudaHostUnregister(e->h_dram_touched_bits); free(e->h_dram_touched_bits); }
    if (e->d_dram_touched_bits) cudaFree(e->d_dram_touched_bits);
    if (e->h_hbm_touched_bits) { cudaHostUnregister(e->h_hbm_touched_bits); free(e->h_hbm_touched_bits); }
    if (e->d_hbm_touched_bits) cudaFree(e->d_hbm_touched_bits);
    if (e->flush_ring) free(e->flush_ring);
    if (e->h_pf_bounce) free(e->h_pf_bounce);
    if (e->d_pf_read_scratch) cudaFree(e->d_pf_read_scratch);

    if (e->d_fp8_lut) cudaFree(e->d_fp8_lut);
    if (e->d_mode) cudaFree(e->d_mode);
    if (e->d_residency_bias) cudaFree(e->d_residency_bias);
    if (e->d_bias_partial_sum) cudaFree(e->d_bias_partial_sum);
    if (e->d_bias_partial_cnt) cudaFree(e->d_bias_partial_cnt);
    if (e->d_layer_seq) cudaFree(e->d_layer_seq);
    if (e->d_wait_ns) cudaFree(e->d_wait_ns);
    if (e->d_uva_t0_ns) cudaFree(e->d_uva_t0_ns);
    if (e->d_uva_wait_ns) cudaFree(e->d_uva_wait_ns);
    if (e->d_steps) cudaFree(e->d_steps);
    if (e->h_timeout_flag) { cudaHostUnregister(e->h_timeout_flag); free(e->h_timeout_flag); }
    if (e->d_stat_hbm_hits) cudaFree(e->d_stat_hbm_hits);
    if (e->d_stat_dram_hits) cudaFree(e->d_stat_dram_hits);
    if (e->d_stat_gpu_bypass_steps) cudaFree(e->d_stat_gpu_bypass_steps);
    if (e->d_tmp_hbm_cnt) cudaFree(e->d_tmp_hbm_cnt);
    if (e->d_tmp_dram_cnt) cudaFree(e->d_tmp_dram_cnt);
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
    if (e->d_layer_bypass) cudaFree(e->d_layer_bypass);
    if (e->d_layer_was_dirty) cudaFree(e->d_layer_was_dirty);
    if (e->d_flush_pending) cudaFree(e->d_flush_pending);
    if (e->d_req_base_blk) cudaFree(e->d_req_base_blk);
    if (e->h_decode_free_head) { cudaHostUnregister(e->h_decode_free_head); free(e->h_decode_free_head); }
    if (e->h_decode_allocs) { cudaHostUnregister(e->h_decode_allocs); free(e->h_decode_allocs); }
    if (e->d_decode_free_pool) cudaFree(e->d_decode_free_pool);
    if (e->d_verify_kv) cudaFree(e->d_verify_kv);
    if (e->d_verify_dedup_slot) cudaFree(e->d_verify_dedup_slot);
    if (e->d_verify_dedup_lidxs) cudaFree(e->d_verify_dedup_lidxs);
    if (e->d_verify_dedup_cnt) cudaFree(e->d_verify_dedup_cnt);
    if (e->d_verify_dram_cnt) cudaFree(e->d_verify_dram_cnt);
    if (e->d_verify_miss_cnt) cudaFree(e->d_verify_miss_cnt);
    if (e->d_verify_aborted) cudaFree(e->d_verify_aborted);
    if (e->d_verify_force_cpu) cudaFree(e->d_verify_force_cpu);
    if (e->d_verify_need_cpu) cudaFree(e->d_verify_need_cpu);
    if (e->d_verify_dram_worklist) cudaFree(e->d_verify_dram_worklist);
    if (e->d_verify_dram_hbm) cudaFree(e->d_verify_dram_hbm);
    if (e->d_verify_row_bids) cudaFree(e->d_verify_row_bids);
    if (e->d_verify_row_valid_counts) cudaFree(e->d_verify_row_valid_counts);
    if (e->d_verify_layer_seq) cudaFree(e->d_verify_layer_seq);
    if (e->d_verify_flush_head) cudaFree(e->d_verify_flush_head);
    if (e->d_verify_flush_touched) cudaFree(e->d_verify_flush_touched);
    if (e->h_verify_miss_db) { cudaHostUnregister(e->h_verify_miss_db); free(e->h_verify_miss_db); }
    if (e->h_verify_flush_rings) { cudaHostUnregister(e->h_verify_flush_rings); free(e->h_verify_flush_rings); }
    if (e->flush_fd >= 0) close(e->flush_fd);
    if (e->ssd_fd >= 0) close(e->ssd_fd);
    delete e;
}

void mflash_u_reset_all(void *handle) {
    if (!handle) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    mflash_u_drain_flushes(handle);
    cudaMemset(e->d_layer_seq, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_wait_ns, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_uva_t0_ns, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_uva_wait_ns, 0, e->num_qsa_layers * sizeof(uint64_t));
    cudaMemset(e->d_steps, 0, e->num_qsa_layers * sizeof(uint64_t));
    if (e->h_timeout_flag) __atomic_store_n(e->h_timeout_flag, 0U, __ATOMIC_RELEASE);
    cudaMemset(e->d_page_table, 0xFF, static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t));
    if (e->d_dram_touched_bits && e->touched_words > 0U) {
        cudaMemset(e->d_dram_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->touched_words * sizeof(uint32_t));
    }
    if (e->d_hbm_touched_bits && e->hbm_touched_words > 0U) {
        cudaMemset(e->d_hbm_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->hbm_touched_words * sizeof(uint32_t));
    }
    cudaMemset(e->d_layer_bypass, 0, e->num_qsa_layers * sizeof(uint32_t));
    cudaMemset(e->d_layer_was_dirty, 0, e->num_qsa_layers * sizeof(uint32_t));
    cudaMemset(e->d_flush_pending, 0, e->num_qsa_layers * sizeof(uint32_t));
    if (e->d_verify_flush_touched) cudaMemset(e->d_verify_flush_touched, 0, e->num_qsa_layers * sizeof(uint32_t));
    cudaMemset(e->d_req_base_blk, 0xFF, MFLASH_U_MAX_BS * sizeof(int32_t));
    if (e->h_decode_free_head) memset(e->h_decode_free_head, 0, static_cast<size_t>(e->num_qsa_layers) * sizeof(uint32_t));
    if (e->h_decode_allocs) memset(e->h_decode_allocs, 0xFF, static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_DECODE_FREE * sizeof(PtDelta));
    if (e->verify_initialized.load(std::memory_order_acquire)) {
        if (e->d_verify_layer_seq) cudaMemset(e->d_verify_layer_seq, 0, e->num_qsa_layers * sizeof(uint64_t));
        if (e->d_verify_flush_head) cudaMemset(e->d_verify_flush_head, 0, e->num_qsa_layers * sizeof(uint64_t));
        if (e->d_verify_flush_touched) cudaMemset(e->d_verify_flush_touched, 0, e->num_qsa_layers * sizeof(uint32_t));
        if (e->d_verify_dedup_cnt) cudaMemset(e->d_verify_dedup_cnt, 0, e->num_qsa_layers * sizeof(uint32_t));
        if (e->d_verify_dram_cnt) cudaMemset(e->d_verify_dram_cnt, 0, e->num_qsa_layers * sizeof(uint32_t));
        if (e->d_verify_miss_cnt) cudaMemset(e->d_verify_miss_cnt, 0, e->num_qsa_layers * sizeof(uint32_t));
        if (e->d_verify_aborted) cudaMemset(e->d_verify_aborted, 0, e->num_qsa_layers * sizeof(uint32_t));
        if (e->d_verify_dedup_slot) {
            cudaMemset(e->d_verify_dedup_slot, 0xFF, static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(uint32_t));
        }
    }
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
        e->active_tier = CACHE_IDLE;
        e->io_workers_awake.store(false, std::memory_order_release);
        e->poller_idle.store(true, std::memory_order_release);
    } else {
        e->active_tier = e->prepared_tier;
        e->io_workers_awake.store(e->active_tier == CACHE_SPILL_NVME, std::memory_order_release);
        e->poller_idle.store(false, std::memory_order_release);
    }
    const int32_t m = static_cast<int32_t>(e->active_tier);
    cudaMemcpy(e->d_mode, &m, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

void mflash_u_set_runtime_knobs(
    void *handle,
    float residency_bias,
    int32_t max_gap
) {
    if (!handle) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    e->residency_bias = residency_bias;
    e->max_gap = (max_gap < 0) ? 0 : ((max_gap > 6) ? 6 : max_gap);

    cudaMemcpy(e->d_residency_bias, &residency_bias, sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

int mflash_u_register_request(void *handle, int32_t req_slot, uint32_t expected_tokens, int32_t base_override) {
    if (!handle) return -EINVAL;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (req_slot <= 0 || static_cast<uint32_t>(req_slot) >= e->max_bs) return -EINVAL;

    const int32_t reserve_blks = static_cast<int32_t>((expected_tokens + 3U) / 4U + 64U);
    const int32_t base = (base_override >= 0) ? base_override : e->next_logical_cursor;
    if (base + reserve_blks > static_cast<int32_t>(e->max_logical_blks)) {
        fprintf(stderr, "mflash_u_register_request logical overflow base=%d reserve=%d max=%u\n",
                base, reserve_blks, e->max_logical_blks);
        return -ENOMEM;
    }

    e->req_base_blk[req_slot] = base;
    e->req_prefill_blks[req_slot] = 0;
    e->req_saved_blks[req_slot] = 0;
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
    const uint32_t stride_lba = mflash_u_lba_stride(e->max_logical_blks);
    const bool use_contig = (static_cast<uint64_t>(e->num_qsa_layers) * static_cast<uint64_t>(stride_lba) <= e->num_ssd_sectors);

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
            e->hbm_meta[gslot] = {lidx, 0U, 2U, static_cast<uint8_t>((bid < 16) ? 1U : 0U), {}};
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

    const size_t raw_bytes = static_cast<size_t>(n_bids) * MFLASH_U_FP8_BLOCK_BYTES;
    if (ensure_pf_bounce(e, raw_bytes) != 0) return -ENOMEM;

    struct SelMiss { uint32_t lba; uint32_t out_idx; };
    std::vector<SelMiss> ssd_items;
    ssd_items.reserve(n_bids);

    for (uint32_t i = 0; i < n_bids; ++i) {
        const int32_t lidx = base + h_bids[i];
        if (lidx < 0 || static_cast<uint32_t>(lidx) >= e->max_logical_blks) return -EINVAL;
        const int32_t pte = pt_layer[lidx];
        if (pte >= 0 && (pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0 && e->h_dram_pool != nullptr) {
            const uint32_t gslot = static_cast<uint32_t>(pte & MFLASH_U_PTE_SLOT_MASK);
            memcpy(e->h_pf_bounce + static_cast<size_t>(i) * MFLASH_U_FP8_BLOCK_BYTES,
                   e->h_dram_pool + static_cast<size_t>(gslot) * MFLASH_U_FP8_BLOCK_BYTES,
                   MFLASH_U_FP8_BLOCK_BYTES);
        } else {
            ssd_items.push_back({lba_layer[lidx], i});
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
                const uint8_t *src = e->h_staging + static_cast<size_t>(sec_offs[i]) * MFLASH_U_SECTOR_BYTES;
                memcpy(e->h_pf_bounce + static_cast<size_t>(out_idx) * MFLASH_U_FP8_BLOCK_BYTES, src, MFLASH_U_FP8_BLOCK_BYTES);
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

    unified_fp8_blks_to_bf16_kernel<<<n_bids, 256, 0, st>>>(
        n_bids, e->d_fp8_lut, e->d_pf_read_scratch, reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d_out_bf16_ptr))
    );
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
    if (!handle) return CACHE_IDLE;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (e->h_timeout_flag) __atomic_store_n(e->h_timeout_flag, 0U, __ATOMIC_RELEASE);
    bool prep_io_err = false;
    auto check_cuda = [&](cudaError_t ce, const char *where) {
        if (ce != cudaSuccess) {
            fprintf(stderr, "mflash_u_prepare_decode CUDA error at %s: %s\n", where, cudaGetErrorString(ce));
            prep_io_err = true;
            if (e->h_timeout_flag) __atomic_store_n(e->h_timeout_flag, 1U, __ATOMIC_RELEASE);
        }
    };
    // Ensure any in-flight GPU Doorbell flushes complete before draining Doorbells and clearing flush flags.
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        drain_layer_flushes(e, static_cast<int>(q), e->host_pin_seq, &e->h_doorbells[q], false);
    }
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
    const bool fits_l1 = (force_spill_mode == 0) &&
                         ((total_prefill_blks + reserve_tot) <= static_cast<int32_t>(spl)) &&
                         (reserve_tot <= static_cast<int32_t>(e->decode_free_per_layer));

    const uint32_t dec_res = static_cast<uint32_t>(reserve_tot);
    const bool can_resident_l1_l2 = (!fits_l1) && (force_spill_mode == 0) &&
                                    (e->dram_slots_per_layer > 0U) && (e->h_dram_pool != nullptr) &&
                                    (dec_res <= std::min<uint32_t>(e->decode_free_per_layer, (spl > 256U) ? (spl - 256U) : 0U)) &&
                                    (static_cast<uint64_t>(total_prefill_blks) <= static_cast<uint64_t>(spl - dec_res) + static_cast<uint64_t>(e->dram_slots_per_layer));

    check_cuda(cudaMemcpy(e->d_req_base_blk, e->req_base_blk, MFLASH_U_MAX_BS * sizeof(int32_t), cudaMemcpyHostToDevice), "d_req_base_blk");
    check_cuda(cudaMemset(e->d_layer_bypass, 0, e->num_qsa_layers * sizeof(uint32_t)), "d_layer_bypass");
    check_cuda(cudaMemset(e->d_layer_was_dirty, 0, e->num_qsa_layers * sizeof(uint32_t)), "d_layer_was_dirty");
    check_cuda(cudaMemset(e->d_flush_pending, 0, e->num_qsa_layers * sizeof(uint32_t)), "d_flush_pending");
    if (e->d_verify_flush_touched) check_cuda(cudaMemset(e->d_verify_flush_touched, 0, e->num_qsa_layers * sizeof(uint32_t)), "d_verify_flush_touched");
    if (e->d_dram_touched_bits && e->touched_words > 0U) {
        check_cuda(cudaMemset(e->d_dram_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->touched_words * sizeof(uint32_t)), "d_dram_touched_bits");
    }
    if (e->h_dram_touched_bits && e->touched_words > 0U) {
        memset(e->h_dram_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->touched_words * sizeof(uint32_t));
    }
    if (e->d_hbm_touched_bits && e->hbm_touched_words > 0U) {
        check_cuda(cudaMemset(e->d_hbm_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->hbm_touched_words * sizeof(uint32_t)), "d_hbm_touched_bits");
    }
    if (e->h_hbm_touched_bits && e->hbm_touched_words > 0U) {
        memset(e->h_hbm_touched_bits, 0, static_cast<size_t>(e->num_qsa_layers) * e->hbm_touched_words * sizeof(uint32_t));
    }
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        e->h_doorbells[q].host_pt_dirty = 0U;
        e->h_doorbells[q].touched_dirty_flag = 0U;
        e->h_doorbells[q].pt_delta_count = 0U;
        e->delta_builders[q].reset();
    }

    auto upload_hbm_from_host_raw = [&](const std::vector<uint32_t> &hslots, const uint8_t *host_buf) {
        const uint32_t cnt = static_cast<uint32_t>(hslots.size());
        if (cnt == 0U) return;
        for (uint32_t i = 0; i < cnt; ++i) {
            check_cuda(cudaMemcpy(e->d_hbm_pool + static_cast<size_t>(hslots[i]) * MFLASH_U_FP8_BLOCK_BYTES,
                                  host_buf + static_cast<size_t>(i) * MFLASH_U_FP8_BLOCK_BYTES,
                                  MFLASH_U_FP8_BLOCK_BYTES, cudaMemcpyHostToDevice), "upload_hbm_raw");
        }
    };

    auto load_missing_hbm_blocks = [&](int q_idx, const std::vector<MissReq> &reqs, const std::vector<int32_t> &dram_gslots) {
        if (reqs.empty()) return;
        const uint32_t nm = static_cast<uint32_t>(reqs.size());
        std::vector<uint32_t> dram_hslots;
        std::vector<uint8_t> dram_raw;
        std::vector<MissReq> ssd_reqs;

        for (uint32_t i = 0; i < nm; ++i) {
            if (dram_gslots[i] >= 0 && e->h_dram_pool != nullptr) {
                dram_hslots.push_back(reqs[i].hbm_slot);
                const size_t prev_sz = dram_raw.size();
                dram_raw.resize(prev_sz + MFLASH_U_FP8_BLOCK_BYTES);
                memcpy(dram_raw.data() + prev_sz,
                       e->h_dram_pool + static_cast<size_t>(dram_gslots[i]) * MFLASH_U_FP8_BLOCK_BYTES,
                       MFLASH_U_FP8_BLOCK_BYTES);
            } else {
                ssd_reqs.push_back(reqs[i]);
            }
        }
        if (!dram_hslots.empty()) {
            upload_hbm_from_host_raw(dram_hslots, dram_raw.data());
        }
        if (!ssd_reqs.empty()) {
            const uint32_t n_ssd = static_cast<uint32_t>(ssd_reqs.size());
            std::sort(ssd_reqs.begin(), ssd_reqs.end(),
                      [](const MissReq &a, const MissReq &b) { return a.lba < b.lba; });
            const uint32_t chunk_lim = std::min<uint32_t>(static_cast<uint32_t>(MFLASH_U_MAX_MISS_PER_LAYER), 16384U);
            uint32_t off = 0U;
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
                const int prep_rc = parallel_uring_read_spans(e, e->spans_tmp.data(), static_cast<uint32_t>(e->spans_tmp.size()), e->h_staging, 0U, true);
                if (prep_rc != 0) {
                    fprintf(stderr, "mflash_u_prepare_decode io_uring read err=%d q_idx=%d\n", prep_rc, q_idx);
                    prep_io_err = true;
                    if (e->h_timeout_flag) __atomic_store_n(e->h_timeout_flag, 1U, __ATOMIC_RELEASE);
                    int32_t *pt_q = &e->h_page_table[static_cast<size_t>(q_idx) * static_cast<size_t>(e->max_logical_blks)];
                    for (uint32_t i = 0; i < cur; ++i) {
                        const int32_t rl = ssd_reqs[off + i].logical_idx;
                        const uint32_t hs = ssd_reqs[off + i].hbm_slot;
                        if (rl >= 0 && static_cast<uint32_t>(rl) < e->max_logical_blks) pt_q[rl] = -1;
                        if (hs < e->hbm_slots_total) e->hbm_meta[hs] = HbmSlotMeta{};
                    }
                    off += cur;
                    continue;
                }
                shslots.resize(cur);
                sraw.resize(static_cast<size_t>(cur) * MFLASH_U_FP8_BLOCK_BYTES);
                for (uint32_t i = 0; i < cur; ++i) {
                    shslots[i] = ssd_reqs[off + i].hbm_slot;
                    const uint8_t *src = e->h_staging + static_cast<size_t>(sec_offs[i]) * MFLASH_U_SECTOR_BYTES;
                    memcpy(sraw.data() + static_cast<size_t>(i) * MFLASH_U_FP8_BLOCK_BYTES, src, MFLASH_U_FP8_BLOCK_BYTES);
                }
                upload_hbm_from_host_raw(shslots, sraw.data());
                off += cur;
            }
        }
    };

    check_cuda(cudaMemset(e->d_decode_free_pool, 0xFF, static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_DECODE_FREE * sizeof(uint32_t)), "d_decode_free_pool");

    if (fits_l1) {
        std::vector<uint32_t> free_slots_tmp(MFLASH_U_MAX_DECODE_FREE, 0xFFFFFFFFU);
        for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
            int32_t *pt_layer = &e->h_page_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
            const uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
            sync_gpu_decode_allocs(e, static_cast<int>(q), e->host_pin_seq);
            if (e->hbm_decode_pool_cnt[q] > 0U) {
                if (e->hbm_free_cursor[q] == e->hbm_decode_pool_start[q] + e->hbm_decode_pool_cnt[q]) {
                    e->hbm_free_cursor[q] = e->hbm_decode_pool_start[q] + e->host_decode_free_synced[q];
                }
                e->hbm_decode_pool_cnt[q] = 0U;
            }
            if (e->hbm_free_cursor[q] > spl) e->hbm_free_cursor[q] = spl;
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
                        const uint32_t gslot = (e->hbm_free_cursor[q] < spl)
                            ? (q * spl + (e->hbm_free_cursor[q]++))
                            : hbm_clock_alloc_slot(e, static_cast<int>(q), lidx, e->host_pin_seq, 2U, static_cast<uint8_t>((bid < 16) ? 1U : 0U), false);
                        if (gslot == 0xFFFFFFFFU) continue;
                        e->hbm_meta[gslot] = {lidx, 0U, 2U, static_cast<uint8_t>((bid < 16) ? 1U : 0U), {}};
                        pt_layer[lidx] = static_cast<int32_t>(gslot);
                        e->miss_reqs_tmp.push_back({lba_layer[lidx], gslot, lidx, 0U, 0U});
                        dram_gslots.push_back(dg);
                    }
                }
            }
            load_missing_hbm_blocks(static_cast<int>(q), e->miss_reqs_tmp, dram_gslots);

            const uint32_t rem = (spl > e->hbm_free_cursor[q]) ? (spl - e->hbm_free_cursor[q]) : 0U;
            const uint32_t cnt = std::min<uint32_t>(rem, e->decode_free_per_layer);
            e->hbm_decode_pool_start[q] = e->hbm_free_cursor[q];
            e->hbm_decode_pool_cnt[q] = cnt;
            for (uint32_t k = 0; k < cnt; ++k) free_slots_tmp[k] = q * spl + e->hbm_free_cursor[q] + k;
            e->hbm_free_cursor[q] += cnt;
            check_cuda(cudaMemcpy(e->d_decode_free_pool + static_cast<size_t>(q) * MFLASH_U_MAX_DECODE_FREE,
                                  free_slots_tmp.data(), cnt * sizeof(uint32_t), cudaMemcpyHostToDevice), "d_decode_free_pool_l1");
        }
        check_cuda(cudaMemcpy(e->d_page_table, e->h_page_table.data(),
                              static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t), cudaMemcpyHostToDevice), "d_page_table_l1");
        if (prep_io_err || (e->h_timeout_flag && __atomic_load_n(e->h_timeout_flag, __ATOMIC_ACQUIRE) != 0U)) {
            e->prepared_tier = CACHE_IDLE;
            mflash_u_set_idle(handle, 1);
            return CACHE_IDLE;
        }
        if (e->h_decode_free_head) memset(e->h_decode_free_head, 0, static_cast<size_t>(e->num_qsa_layers) * sizeof(uint32_t));
        if (e->h_decode_allocs) memset(e->h_decode_allocs, 0xFF, static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_DECODE_FREE * sizeof(PtDelta));
        for (uint32_t q = 0; q < e->num_qsa_layers; ++q) e->host_decode_free_synced[q] = 0U;
        e->prepared_tier = CACHE_RESIDENT_L1;
        mflash_u_set_idle(handle, 0);
        return CACHE_RESIDENT_L1;
    }

    // Balanced Per-Request Hot-Zone HBM Population + Exclusive Tier-2 DRAM Repack
    const uint32_t eff_spl = can_resident_l1_l2 ? (spl - dec_res) : spl;
    const uint32_t usable_spl = can_resident_l1_l2
        ? eff_spl
        : ((e->dram_slots_per_layer > 0U) ? ((spl > 512U) ? (spl - 512U) : spl) : ((spl > 64U) ? (spl - 64U) : spl));

    std::vector<uint32_t> m5_free_tmp(dec_res);
    std::vector<int32_t> keep_bids;
    std::vector<MissReq> dram_fill_reqs;

    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        int32_t *pt_layer = &e->h_page_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
        uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
        uint8_t *ac_layer = &e->h_access_cnt[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
        const uint32_t *hot_layer = &e->h_prefill_hotness[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];

        // Sync and persist any un-flushed GPU-direct decode blocks BEFORE clearing non-DRAM pt_layer entries
        sync_gpu_decode_allocs(e, static_cast<int>(q), e->host_pin_seq);
        if (e->host_decode_free_synced[q] > 0U && e->h_decode_allocs != nullptr) {
            alignas(4096) uint8_t dec_fp8[MFLASH_U_FP8_BLOCK_BYTES];
            const size_t base_off = static_cast<size_t>(q) * MFLASH_U_MAX_DECODE_FREE;
            for (uint32_t di = 0U; di < e->host_decode_free_synced[q]; ++di) {
                const PtDelta a = e->h_decode_allocs[base_off + di];
                if (a.lidx < 0 || static_cast<uint32_t>(a.lidx) >= e->max_logical_blks || a.new_pte < 0) continue;
                if (lba_layer[a.lidx] != 0xFFFFFFFFU) continue;
                const uint32_t gslot = static_cast<uint32_t>(a.new_pte);
                if (gslot >= e->hbm_slots_total) continue;
                if (cudaMemcpy(dec_fp8, e->d_hbm_pool + static_cast<size_t>(gslot) * MFLASH_U_FP8_BLOCK_BYTES,
                               MFLASH_U_FP8_BLOCK_BYTES, cudaMemcpyDeviceToHost) != cudaSuccess) continue;
                const uint32_t lba = contiguous_or_alloc_lba(e, static_cast<int>(q), a.lidx);
                enqueue_async_flush(e, lba, dec_fp8);
                lba_layer[a.lidx] = lba;
            }
            drain_flush_ring_only(e);
        }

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
        for (uint32_t k = 0; k < spl; ++k) e->hbm_meta[static_cast<size_t>(q) * spl + k] = HbmSlotMeta{};
        e->hbm_free_cursor[q] = 0U;
        e->hbm_clock_hand[q] = 0U;
        e->hbm_decode_pool_start[q] = 0U;
        e->hbm_decode_pool_cnt[q] = 0U;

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
                e->hbm_meta[gslot] = {lidx, 0U, freq, pin, {}};
                pt_layer[lidx] = static_cast<int32_t>(gslot);
                ac_layer[lidx] = 2U;
                e->miss_reqs_tmp.push_back({lba_layer[lidx], gslot, lidx, 0U, 0U});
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

        // Backfill freed Tier-2 DRAM slots sequentially from SSD so HBM U DRAM maximizes coverage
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
                        dram_fill_reqs.push_back({lba_layer[lidx], 0U, lidx, 0U, 0U});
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
                    const int dram_rc = parallel_uring_read_spans(e, e->spans_tmp.data(), static_cast<uint32_t>(e->spans_tmp.size()), e->h_staging, 0U, true);
                    if (dram_rc != 0) {
                        fprintf(stderr, "mflash_u_prepare_decode dram backfill err=%d q=%u\n", dram_rc, q);
                        prep_io_err = true;
                        if (e->h_timeout_flag) __atomic_store_n(e->h_timeout_flag, 1U, __ATOMIC_RELEASE);
                        off += cur;
                        continue;
                    }
                    for (uint32_t i = 0; i < cur; ++i) {
                        const int32_t lidx = dram_fill_reqs[off + i].logical_idx;
                        if (pt_layer[lidx] < 0) {
                            const int32_t gslot = e->dram_policies[q].alloc_and_insert(lidx, keep_pin, 1U, pt_layer, nullptr);
                            if (gslot >= 0) {
                                const uint8_t *src = e->h_staging + static_cast<size_t>(sec_offs[i]) * MFLASH_U_SECTOR_BYTES;
                                memcpy(e->h_dram_pool + static_cast<size_t>(gslot) * MFLASH_U_FP8_BLOCK_BYTES, src, MFLASH_U_FP8_BLOCK_BYTES);
                            }
                        }
                    }
                    off += cur;
                }
            }
        }

        if (can_resident_l1_l2 && dec_res > 0U) {
            for (uint32_t k = 0; k < dec_res; ++k) m5_free_tmp[k] = q * spl + eff_spl + k;
            check_cuda(cudaMemcpy(e->d_decode_free_pool + static_cast<size_t>(q) * MFLASH_U_MAX_DECODE_FREE,
                                  m5_free_tmp.data(), dec_res * sizeof(uint32_t), cudaMemcpyHostToDevice), "d_decode_free_pool_l1_l2");
        }
    }

    bool actually_resident_l1_l2 = can_resident_l1_l2;
    if (actually_resident_l1_l2) {
        for (uint32_t q = 0; q < e->num_qsa_layers && actually_resident_l1_l2; ++q) {
            const int32_t *pt_layer = &e->h_page_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
            for (int r = 0; r < num_reqs && actually_resident_l1_l2; ++r) {
                const int32_t rs = active_req_slots[r];
                if (rs <= 0 || static_cast<uint32_t>(rs) >= e->max_bs) continue;
                const int32_t nblks = e->req_prefill_blks[rs];
                const int32_t base = e->req_base_blk[rs];
                for (int32_t bid = 0; bid < nblks; ++bid) {
                    if (pt_layer[base + bid] < 0) {
                        actually_resident_l1_l2 = false;
                        break;
                    }
                }
            }
        }
    }

    check_cuda(cudaMemcpy(e->d_page_table, e->h_page_table.data(),
                          static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(int32_t), cudaMemcpyHostToDevice), "d_page_table_main");
    if (prep_io_err || (e->h_timeout_flag && __atomic_load_n(e->h_timeout_flag, __ATOMIC_ACQUIRE) != 0U)) {
        e->prepared_tier = CACHE_IDLE;
        mflash_u_set_idle(handle, 1);
        return CACHE_IDLE;
    }
    if (actually_resident_l1_l2) {
        if (e->h_decode_free_head) memset(e->h_decode_free_head, 0, static_cast<size_t>(e->num_qsa_layers) * sizeof(uint32_t));
        if (e->h_decode_allocs) memset(e->h_decode_allocs, 0xFF, static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_DECODE_FREE * sizeof(PtDelta));
        for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
            e->host_decode_free_synced[q] = 0U;
            if (dec_res > 0U) {
                e->hbm_decode_pool_start[q] = eff_spl;
                e->hbm_decode_pool_cnt[q] = dec_res;
                e->hbm_free_cursor[q] = spl;
            }
        }
        e->prepared_tier = CACHE_RESIDENT_L1_L2;
        mflash_u_set_idle(handle, 0);
        return CACHE_RESIDENT_L1_L2;
    }

    e->prepared_tier = CACHE_SPILL_NVME;
    mflash_u_set_idle(handle, 0);
    return CACHE_SPILL_NVME;
}

void mflash_u_apply_residency_bias(
    void *handle,
    int q_idx,
    int bs,
    int num_cands,
    uint64_t d_scores_ptr,
    uint64_t d_cand_bids_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t d_seq_lens_ptr,
    uint64_t stream_ptr
) {
    if (!handle || bs <= 0 || num_cands <= 0 || d_scores_ptr == 0ULL) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= e->num_qsa_layers) return;
    if (bs > static_cast<int>(e->max_bs)) {
        fprintf(stderr, "mflash_u_apply_residency_bias bs=%d > max_bs=%u\n", bs, e->max_bs);
        return;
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
            bs, num_cands, n_chunks,
            e->d_residency_bias, d_req_slots, e->d_req_base_blk, d_seq_lens, d_cand_bids,
            d_scores, e->d_bias_partial_sum, e->d_bias_partial_cnt
        );
        unified_residency_bias_apply_kernel<<<grid, 256, 0, st>>>(
            q_idx, bs, num_cands, n_chunks, e->max_logical_blks,
            e->d_residency_bias, e->d_page_table, e->d_req_base_blk, d_req_slots, d_seq_lens, d_cand_bids,
            e->d_bias_partial_sum, e->d_bias_partial_cnt, d_scores
        );
    } else {
        unified_add_residency_bias_kernel<<<static_cast<unsigned>(bs), 256, 0, st>>>(
            q_idx, bs, num_cands, e->max_logical_blks,
            e->d_residency_bias, e->d_page_table, e->d_req_base_blk,
            d_req_slots, d_seq_lens, d_cand_bids, d_scores
        );
    }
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
    if (bs > static_cast<int>(e->max_bs)) {
        fprintf(stderr, "mflash_u_post_layer bs=%d > max_bs=%u\n", bs, e->max_bs);
        return;
    }
    if (k_stride <= 0 || k_stride > static_cast<int>(MFLASH_U_TOPK_BLKS)) {
        fprintf(stderr, "mflash_u_post_layer invalid k_stride=%d (max=%d)\n", k_stride, MFLASH_U_TOPK_BLKS);
        return;
    }
    (void)s_uva_ptr;

    cudaStream_t s_main = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s_main_ptr));
    const int32_t *d_bids = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_blk_ids_ptr));
    const int32_t *d_reqs = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_req_slots_ptr));
    const int32_t *d_seqs = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_seq_lens_ptr));

    unified_reset_layer_work_kernel<<<1, 1, 0, s_main>>>(
        q_idx, e->d_dram_work_count, e->d_nvme_miss_count,
        e->d_tmp_hbm_cnt, e->d_tmp_dram_cnt, e->d_compact
    );

    unified_classify_and_route_kernel<<<static_cast<unsigned>(bs), 256, 0, s_main>>>(
        q_idx, bs, k_stride, e->max_logical_blks,
        e->dram_slots_per_layer, e->hbm_slots_per_layer,
        e->d_mode, d_bids, d_reqs, d_seqs, e->d_req_base_blk, e->d_page_table,
        e->d_layer_blk_ids, e->d_dram_touched_bits, e->d_hbm_touched_bits, e->d_cur_valid_counts,
        e->d_cur_resolved_slots, e->d_cur_resolved_lidxs,
        e->d_dram_worklist, e->d_dram_work_count, e->d_nvme_miss_count,
        e->d_tmp_hbm_cnt, e->d_tmp_dram_cnt, e->d_compact
    );

    uint32_t *d_tbits_l = (e->d_dram_touched_bits != nullptr && e->touched_words > 0U)
        ? (e->d_dram_touched_bits + static_cast<size_t>(q_idx) * e->touched_words)
        : nullptr;
    uint32_t *h_tbits_l = (e->d_host_dram_touched_bits != nullptr && e->touched_words > 0U)
        ? (e->d_host_dram_touched_bits + static_cast<size_t>(q_idx) * e->touched_words)
        : nullptr;
    uint32_t *d_hbits_l = (e->d_hbm_touched_bits != nullptr && e->hbm_touched_words > 0U)
        ? (e->d_hbm_touched_bits + static_cast<size_t>(q_idx) * e->hbm_touched_words)
        : nullptr;
    uint32_t *h_hbits_l = (e->d_host_hbm_touched_bits != nullptr && e->hbm_touched_words > 0U)
        ? (e->d_host_hbm_touched_bits + static_cast<size_t>(q_idx) * e->hbm_touched_words)
        : nullptr;

    unified_ring_doorbell_and_flush_bitmap_kernel<<<1, 256, 0, s_main>>>(
        q_idx, bs, e->dram_slots_per_layer,
        e->touched_words, e->hbm_touched_words,
        e->d_mode, e->d_nvme_miss_count, e->d_flush_pending,
        d_tbits_l, h_tbits_l, d_hbits_l, h_hbits_l, e->d_layer_blk_ids, d_reqs, d_seqs,
        e->d_layer_seq, e->d_doorbells, e->d_layer_bypass, e->d_layer_was_dirty,
        e->d_tmp_hbm_cnt, e->d_tmp_dram_cnt,
        e->d_stat_hbm_hits, e->d_stat_dram_hits, e->d_stat_gpu_bypass_steps,
        e->d_compact
    );
}

void mflash_u_finish_and_pack(
    void *handle,
    int q_idx,
    int bs,
    int stride,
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
    if (bs > static_cast<int>(e->max_bs)) {
        fprintf(stderr, "mflash_u_finish_and_pack bs=%d > max_bs=%u\n", bs, e->max_bs);
        return;
    }

    sync_lut_if_needed(e);
    cudaStream_t s_main = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s_main_ptr));
    cudaStream_t s_uva = (s_uva_ptr != 0ULL) ? reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s_uva_ptr)) : e->s_uva;

    const bool use_p2_uva = (e->dram_slots_per_layer > 0U && e->d_dram_pool != nullptr);
    const int bank = q_idx & 1;
    const uint8_t *d_st_bank = e->d_staging + static_cast<size_t>(bank) * MFLASH_U_MAX_MISS_PER_LAYER * MFLASH_U_SECTOR_BYTES;
    uint16_t *packed_k = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d_packed_k_ptr));
    uint16_t *packed_v = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d_packed_v_ptr));
    const int32_t *d_reqs = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_req_slots_ptr));
    const int32_t *d_seqs = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_seq_lens_ptr));

    // Fork 256-CTA Direct-UVA Gather asynchronously on s_uva (only when Tier-2 DRAM is active)
    if (use_p2_uva) {
        cudaEventRecord(e->ev_p2_uva_start[q_idx], s_main);
        cudaStreamWaitEvent(s_uva, e->ev_p2_uva_start[q_idx], 0);
        unified_filter_uva_work_if_dirty_kernel<<<1, 1, 0, s_uva>>>(q_idx, e->d_layer_was_dirty, e->d_dram_work_count);
        unified_uva_gather_kernel<<<e->uva_ctas, 256, 0, s_uva>>>(
            e->d_fp8_lut,
            e->d_dram_work_count, e->d_dram_worklist, e->d_dram_pool,
            nullptr, packed_k, packed_v, stride
        );
        cudaEventRecord(e->ev_p2_uva_done[q_idx], s_uva);
    }

    // Parallel on s_main: wait CPU ready (if not bypassed) + patch PtDelta + scatter HBM + pack HBM/Staging/Tail
    unified_wait_and_patch_pt_kernel<<<static_cast<unsigned>(bs), 256, 0, s_main>>>(
        q_idx, bs, e->max_logical_blks, e->d_mode, e->d_layer_bypass, e->d_layer_seq, e->d_doorbells,
        e->d_wait_ns, e->d_steps, e->d_timeout_flag,
        e->d_cur_miss_count, e->d_cur_valid_counts,
        e->d_cur_miss_dst, e->d_cur_miss_src, e->d_cur_resolved_slots,
        e->d_page_table, e->d_flush_pending, e->d_compact
    );

    unified_scatter_to_hbm_kernel<<<1024, 256, 0, s_main>>>(
        e->d_mode, e->d_timeout_flag, e->d_cur_miss_count, e->d_cur_miss_dst, e->d_cur_miss_src,
        reinterpret_cast<const uint4 *>(d_st_bank),
        reinterpret_cast<const uint4 *>(e->d_dram_pool),
        reinterpret_cast<uint4 *>(e->d_hbm_pool)
    );

    const dim3 grid(static_cast<unsigned>(bs), static_cast<unsigned>(MFLASH_U_TOPK_BLKS + 1), 1U);
    unified_pack_and_tail_kernel<<<grid, 256, 0, s_main>>>(
        q_idx, stride, e->max_logical_blks, e->decode_free_per_layer,
        e->d_mode, e->d_fp8_lut, e->d_layer_was_dirty, e->d_doorbells,
        e->d_cur_valid_counts, e->d_cur_resolved_slots,
        e->d_hbm_pool, e->d_dram_pool, d_st_bank, e->d_tail_kv,
        e->d_page_table, e->d_req_base_blk, e->d_decode_free_head, e->d_decode_free_pool, e->d_decode_allocs,
        reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d_k_new_ptr)),
        reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d_v_new_ptr)),
        d_reqs, d_seqs, packed_k, packed_v,
        reinterpret_cast<int32_t *>(static_cast<uintptr_t>(d_valid_counts_ptr)),
        e->d_flush_pending
    );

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
    drain_flush_ring_only(e);
}

int mflash_u_save_session(void *handle, int32_t req_slot, const char *meta_path) {
    if (!handle || !meta_path) return -EINVAL;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (req_slot <= 0 || static_cast<uint32_t>(req_slot) >= e->max_bs) return -EINVAL;

    mflash_u_drain_flushes(handle);

    const int32_t base = e->req_base_blk[req_slot];
    if (base < 0) return -EINVAL;
    const int32_t pf_blks = e->req_prefill_blks[req_slot];
    int32_t nblks = std::max(pf_blks, e->req_saved_blks[req_slot]);

    // Persist any GPU-direct decode blocks written into d_decode_free_pool (CACHE_RESIDENT_L1 / CACHE_RESIDENT_L1_L2)
    if (static_cast<uint32_t>(base + pf_blks) < e->max_logical_blks) {
        uint32_t next_base = e->max_logical_blks;
        for (uint32_t rs = 0U; rs < e->max_bs; ++rs) {
            if (static_cast<int32_t>(rs) == req_slot) continue;
            const int32_t ob = e->req_base_blk[rs];
            if (ob > base && static_cast<uint32_t>(ob) < next_base) {
                next_base = static_cast<uint32_t>(ob);
            }
        }
        const uint32_t max_rem = (next_base > static_cast<uint32_t>(base)) ? (next_base - static_cast<uint32_t>(base)) : 0U;
        const uint32_t scan_lim = std::min<uint32_t>(max_rem, static_cast<uint32_t>(nblks) + MFLASH_U_MAX_DECODE_FREE);
        if (scan_lim > static_cast<uint32_t>(pf_blks)) {
            const uint32_t span = scan_lim - static_cast<uint32_t>(pf_blks);
            std::vector<int32_t> d_pt_tail(span);
            alignas(4096) uint8_t fp8_4k[MFLASH_U_FP8_BLOCK_BYTES];
            for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
                uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
                const int32_t *d_pt_src = e->d_page_table + static_cast<size_t>(q) * e->max_logical_blks + static_cast<size_t>(base + pf_blks);
                cudaMemcpy(d_pt_tail.data(), d_pt_src, span * sizeof(int32_t), cudaMemcpyDeviceToHost);
                for (uint32_t off = 0; off < span; ++off) {
                    const int32_t pte = d_pt_tail[off];
                    const int32_t bid = pf_blks + static_cast<int32_t>(off);
                    const int32_t lidx = base + bid;
                    if (pte < 0 || (pte & MFLASH_U_PTE_TIER_DRAM_BIT) != 0 || lba_layer[lidx] != 0xFFFFFFFFU) continue;
                    const uint32_t hslot = static_cast<uint32_t>(pte);
                    cudaMemcpy(fp8_4k, e->d_hbm_pool + static_cast<size_t>(hslot) * MFLASH_U_FP8_BLOCK_BYTES,
                               MFLASH_U_FP8_BLOCK_BYTES, cudaMemcpyDeviceToHost);
                    const uint32_t lba = contiguous_or_alloc_lba(e, static_cast<int>(q), lidx);
                    if (e->ssd_fd >= 0) {
                        const ssize_t w = pwrite(e->ssd_fd, fp8_4k, MFLASH_U_SECTOR_BYTES,
                                                 static_cast<off_t>(lba) * static_cast<off_t>(MFLASH_U_SECTOR_BYTES));
                        if (w != static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES)) return (w < 0) ? -errno : -EIO;
                    }
                    lba_layer[lidx] = lba;
                    if (bid + 1 > e->req_saved_blks[req_slot]) e->req_saved_blks[req_slot] = bid + 1;
                }
            }
            nblks = std::max(nblks, e->req_saved_blks[req_slot]);
        }
    }
    if (e->ssd_fd >= 0) fsync(e->ssd_fd);

    FILE *fp = fopen(meta_path, "wb");
    if (!fp) return -errno;
    const uint32_t magic = 0x4D465532U; // "MFU2"
    fwrite(&magic, sizeof(uint32_t), 1, fp);
    fwrite(&e->num_qsa_layers, sizeof(uint32_t), 1, fp);
    fwrite(&nblks, sizeof(int32_t), 1, fp);
    fwrite(&e->ssd_cursor, sizeof(uint64_t), 1, fp);

    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        const uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
        if (nblks > 0) fwrite(lba_layer + base, sizeof(uint32_t), static_cast<size_t>(nblks), fp);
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
    int32_t nblks = 0;
    uint64_t ssd_cursor = 0ULL;
    if (fread(&magic, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&num_layers, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&nblks, sizeof(int32_t), 1, fp) != 1 ||
        fread(&ssd_cursor, sizeof(uint64_t), 1, fp) != 1 ||
        magic != 0x4D465532U || num_layers != e->num_qsa_layers || nblks < 0) {
        fclose(fp);
        return -EINVAL;
    }

    const int32_t needed_tokens = std::max<int32_t>(expected_max_tokens, nblks * 4 + 512);
    const int base = mflash_u_register_request(handle, req_slot, static_cast<uint32_t>(needed_tokens), -1);
    if (base < 0 || static_cast<uint32_t>(base + nblks) > e->max_logical_blks) {
        fclose(fp);
        return -ENOMEM;
    }

    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        uint32_t *lba_layer = &e->h_lba_table[static_cast<size_t>(q) * static_cast<size_t>(e->max_logical_blks)];
        if (nblks > 0 && fread(lba_layer + base, sizeof(uint32_t), static_cast<size_t>(nblks), fp) != static_cast<size_t>(nblks)) {
            fclose(fp);
            return -EIO;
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
    cudaMemset(e->d_stat_gpu_bypass_steps, 0, e->num_qsa_layers * sizeof(uint64_t));
    if (e->h_timeout_flag) __atomic_store_n(e->h_timeout_flag, 0U, __ATOMIC_RELEASE);
    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        e->h_doorbells[q].timeout_flag = 0U;
        e->dram_policies[q].stat_evictions = 0ULL;
    }
    e->stat_cpu_hbm_hits.store(0ULL);
    e->stat_cpu_dram_hits.store(0ULL);
    e->stat_ssd_misses.store(0ULL);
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
    uint64_t h_bp[MFLASH_U_NUM_QSA_LAYERS]{};
    uint32_t to_flag = 0U;

    cudaMemcpy(h_wn, e->d_wait_ns, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_un, e->d_uva_wait_ns, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_st, e->d_steps, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_hh, e->d_stat_hbm_hits, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dh, e->d_stat_dram_hits, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bp, e->d_stat_gpu_bypass_steps, e->num_qsa_layers * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (e->h_timeout_flag) to_flag = __atomic_load_n(e->h_timeout_flag, __ATOMIC_ACQUIRE);

    uint64_t sum_wn = 0ULL, sum_un = 0ULL, sum_st = 0ULL;
    uint64_t sum_hh = 0ULL, sum_dh = 0ULL, sum_bp = 0ULL;
    uint64_t dram_evicts = 0ULL;

    for (uint32_t q = 0; q < e->num_qsa_layers; ++q) {
        sum_wn += h_wn[q];
        sum_un += h_un[q];
        sum_st += h_st[q];
        sum_hh += h_hh[q];
        sum_dh += h_dh[q];
        sum_bp += h_bp[q];
        to_flag |= e->h_doorbells[q].timeout_flag;
        dram_evicts += e->dram_policies[q].stat_evictions;
    }

    out_stats->decode_steps = sum_st;
    out_stats->hbm_hits = sum_hh + e->stat_cpu_hbm_hits.load();
    out_stats->dram_hits = sum_dh + e->stat_cpu_dram_hits.load();
    out_stats->nvme_misses = e->stat_ssd_misses.load();
    out_stats->io_spans = e->stat_spans.load();
    out_stats->gpu_bypass_steps = sum_bp;
    out_stats->evictions = dram_evicts + e->stat_hbm_evictions.load();
    out_stats->flush_enqueued = e->flush_seq_issued.load();
    out_stats->flush_completed = e->flush_seq_done.load();
    out_stats->timeout_flag = static_cast<uint64_t>(to_flag);
    out_stats->active_tier = static_cast<int32_t>(e->active_tier);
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

int mflash_u_ngram_attach(
    void *handle,
    const char *ngram_ssd_path,
    uint64_t num_rows,
    uint64_t cache_bytes,
    int32_t *out_attached
) {
    if (out_attached) *out_attached = 0;
    if (!handle || !ngram_ssd_path || ngram_ssd_path[0] == '\0' || num_rows == 0ULL ||
        num_rows >= static_cast<uint64_t>(MFLASH_U_NGRAM_EMPTY_TAG)) {
        return -EINVAL;
    }
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (e->ngram.attached.load(std::memory_order_acquire)) {
        if (out_attached) *out_attached = 1;
        return 0;
    }

    const int fd = open(ngram_ssd_path, O_RDONLY | O_DIRECT);
    if (fd < 0) {
        fprintf(stderr, "mflash_u_ngram_attach open(%s) failed: %s\n", ngram_ssd_path, strerror(errno));
        return -errno;
    }
    struct stat st{};
    const uint64_t min_bytes = num_rows * static_cast<uint64_t>(MFLASH_U_NGRAM_ROW_BYTES);
    if (fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) < min_bytes) {
        const int err = (errno != 0) ? -errno : -EINVAL;
        fprintf(stderr, "mflash_u_ngram_attach file(%s) size=%llu < need=%llu\n",
                ngram_ssd_path, static_cast<unsigned long long>(st.st_size),
                static_cast<unsigned long long>(min_bytes));
        close(fd);
        return err;
    }

    e->ngram.cache.init(num_rows, cache_bytes);
    const uint32_t total_slots = e->ngram.cache.total_slots();
    if (total_slots == 0U) {
        close(fd);
        return -EINVAL;
    }

    const int stg_cpu = compute_numa1_cpu(0);
    const int stg_numa = ((stg_cpu >= 32 && stg_cpu < 64) || stg_cpu >= 96) ? 1 : 0;

    e->ngram.fd = fd;
    e->ngram.num_rows = num_rows;
    e->ngram.file_bytes = static_cast<uint64_t>(st.st_size);
    e->ngram.cache_mmap_bytes = static_cast<size_t>(total_slots) * MFLASH_U_NGRAM_ROW_BYTES;

    void *cp = mmap(nullptr, e->ngram.cache_mmap_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (cp == MAP_FAILED) {
        e->ngram.destroy();
        return -ENOMEM;
    }
    madvise(cp, e->ngram.cache_mmap_bytes, MADV_HUGEPAGE);
    first_touch_on_cpu(cp, e->ngram.cache_mmap_bytes, stg_cpu, stg_numa);
    e->ngram.h_cache = static_cast<uint8_t *>(cp);
    if (cudaHostRegister(e->ngram.h_cache, e->ngram.cache_mmap_bytes, cudaHostRegisterMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->ngram.d_cache), e->ngram.h_cache, 0) != cudaSuccess) {
        e->ngram.destroy();
        return -EFAULT;
    }

    if (posix_memalign(reinterpret_cast<void **>(&e->ngram.h_staging), 4096, MFLASH_U_NGRAM_STAGING_BYTES) != 0) {
        e->ngram.destroy();
        return -ENOMEM;
    }
    first_touch_on_cpu(e->ngram.h_staging, MFLASH_U_NGRAM_STAGING_BYTES, stg_cpu, stg_numa);

    if (posix_memalign(reinterpret_cast<void **>(&e->ngram.h_db), 4096, sizeof(NgramDoorbell)) != 0) {
        e->ngram.destroy();
        return -ENOMEM;
    }
    first_touch_on_cpu(e->ngram.h_db, sizeof(NgramDoorbell), stg_cpu, stg_numa);
    memset(e->ngram.h_db, 0, sizeof(NgramDoorbell));
    if (cudaHostRegister(e->ngram.h_db, sizeof(NgramDoorbell), cudaHostRegisterMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->ngram.d_db), e->ngram.h_db, 0) != cudaSuccess) {
        e->ngram.destroy();
        return -EFAULT;
    }

    if (cudaMalloc(reinterpret_cast<void **>(&e->ngram.d_tags), static_cast<size_t>(total_slots) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(e->ngram.d_tags, 0xFF, static_cast<size_t>(total_slots) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&e->ngram.d_seq), sizeof(uint64_t)) != cudaSuccess ||
        cudaMemset(e->ngram.d_seq, 0, sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&e->ngram.d_timeout_flag), sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(e->ngram.d_timeout_flag, 0, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&e->ngram.d_stat_gathers), sizeof(uint64_t)) != cudaSuccess ||
        cudaMemset(e->ngram.d_stat_gathers, 0, sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&e->ngram.d_stat_cache_hits), sizeof(uint64_t)) != cudaSuccess ||
        cudaMemset(e->ngram.d_stat_cache_hits, 0, sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&e->ngram.d_stat_decode_gathers), sizeof(uint64_t)) != cudaSuccess ||
        cudaMemset(e->ngram.d_stat_decode_gathers, 0, sizeof(uint64_t)) != cudaSuccess) {
        e->ngram.destroy();
        return -ENOMEM;
    }

    // Re-register io_uring fixed buffers & files inside poller_thread (quiescent)
    if (e->poller_started) {
        e->ngram.reg_ack.store(false, std::memory_order_release);
        e->ngram.reg_req.store(true, std::memory_order_release);
        while (!e->ngram.reg_ack.load(std::memory_order_acquire)) {
            usleep(100);
        }
        if (e->ngram.reg_rc.load(std::memory_order_acquire) != 0) {
            fprintf(stderr, "mflash_u_ngram_attach warn: io_uring reregister rc=%d (falling back to non-fixed)\n",
                    e->ngram.reg_rc.load(std::memory_order_acquire));
        }
    }

    e->ngram.last_posted_seq = 0ULL;
    e->ngram.attached.store(true, std::memory_order_release);
    if (out_attached) *out_attached = 1;
    return 0;
}

int mflash_u_ngram_gather_async(
    void *handle,
    const int64_t *d_row_ids,
    void *d_out_bf16,
    uint32_t n_rows,
    int32_t is_prefill,
    uintptr_t stream_ptr
) {
    if (!handle || !d_row_ids || !d_out_bf16) return -EINVAL;
    if (n_rows == 0U) return 0;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (!e->ngram.attached.load(std::memory_order_acquire)) return -ENODEV;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    uint16_t *out_bf16 = static_cast<uint16_t *>(d_out_bf16);
    const bool use_prefill = (is_prefill != 0) || (n_rows > MFLASH_U_NGRAM_MAX_DECODE_ROWS);

    if (!use_prefill) {
        const uint32_t grid = (n_rows + 7U) >> 3;
        ngram_decode_prep_kernel<<<1, 1, 0, st>>>(n_rows, e->ngram.d_db);
        ngram_decode_lookup_kernel<<<grid, 256, 0, st>>>(
            n_rows, e->ngram.num_rows, e->ngram.cache.set_mask(),
            d_row_ids, e->ngram.d_tags, e->ngram.d_cache, e->ngram.d_db, out_bf16
        );
        ngram_ring_doorbell_kernel<<<1, 1, 0, st>>>(
            e->ngram.d_seq, e->ngram.d_db,
            e->ngram.d_stat_gathers, e->ngram.d_stat_cache_hits, e->ngram.d_stat_decode_gathers
        );
        ngram_wait_and_patch_kernel<<<1, 256, 0, st>>>(
            e->ngram.d_seq, e->ngram.d_db, e->ngram.d_tags, e->ngram.d_timeout_flag
        );
        ngram_scatter_misses_kernel<<<grid, 256, 0, st>>>(
            e->ngram.d_db, e->ngram.d_timeout_flag, out_bf16
        );
        return 0;
    }

    // Prefill path: host-coordinated D2H + deduplicated 8-ring io_uring read + H2D FP8->BF16
    cudaStreamSynchronize(st);
    if (static_cast<size_t>(n_rows) > e->ngram.pf_row_cap) {
        if (e->ngram.h_pf_ids) cudaFreeHost(e->ngram.h_pf_ids);
        if (e->ngram.h_pf_fp8) cudaFreeHost(e->ngram.h_pf_fp8);
        if (e->ngram.h_pf_deltas) cudaFreeHost(e->ngram.h_pf_deltas);
        if (e->ngram.d_pf_fp8) cudaFree(e->ngram.d_pf_fp8);
        if (e->ngram.d_pf_deltas) cudaFree(e->ngram.d_pf_deltas);
        e->ngram.h_pf_ids = nullptr;
        e->ngram.h_pf_fp8 = nullptr;
        e->ngram.h_pf_deltas = nullptr;
        e->ngram.d_pf_fp8 = nullptr;
        e->ngram.d_pf_deltas = nullptr;
        e->ngram.pf_row_cap = 0ULL;
        e->ngram.pf_delta_cap = 0ULL;

        const size_t new_cap = std::max<size_t>(static_cast<size_t>(n_rows), 65536ULL);
        const size_t d_cap = std::min<size_t>(new_cap, static_cast<size_t>(e->ngram.cache.total_slots()));
        if (cudaHostAlloc(reinterpret_cast<void **>(&e->ngram.h_pf_ids), new_cap * sizeof(int64_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void **>(&e->ngram.h_pf_fp8), new_cap * MFLASH_U_NGRAM_ROW_BYTES, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void **>(&e->ngram.h_pf_deltas), std::max<size_t>(d_cap, 1ULL) * sizeof(NgramTagDelta), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&e->ngram.d_pf_fp8), new_cap * MFLASH_U_NGRAM_ROW_BYTES) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&e->ngram.d_pf_deltas), std::max<size_t>(d_cap, 1ULL) * sizeof(NgramTagDelta)) != cudaSuccess) {
            return -ENOMEM;
        }
        e->ngram.pf_row_cap = new_cap;
        e->ngram.pf_delta_cap = std::max<size_t>(d_cap, 1ULL);
    }

    if (cudaMemcpyAsync(e->ngram.h_pf_ids, d_row_ids, static_cast<size_t>(n_rows) * sizeof(int64_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        return -EFAULT;
    }

    e->ngram.prefill_n_rows = n_rows;
    e->ngram.prefill_n_deltas = 0U;
    e->ngram.prefill_rc = 0;
    e->ngram.prefill_ack.store(false, std::memory_order_release);
    e->ngram.prefill_req.store(true, std::memory_order_release);
    while (!e->ngram.prefill_ack.load(std::memory_order_acquire)) {
        CPU_PAUSE();
    }

    const uint32_t nd = e->ngram.prefill_n_deltas;
    if (nd > 0U) {
        cudaMemcpyAsync(e->ngram.d_pf_deltas, e->ngram.h_pf_deltas,
                        static_cast<size_t>(nd) * sizeof(NgramTagDelta), cudaMemcpyHostToDevice, st);
        ngram_patch_tags_kernel<<<(nd + 255U) >> 8, 256, 0, st>>>(nd, e->ngram.d_pf_deltas, e->ngram.d_tags);
    }
    if (e->ngram.prefill_rc != 0) {
        cudaStreamSynchronize(st);
        return e->ngram.prefill_rc;
    }
    cudaMemcpyAsync(e->ngram.d_pf_fp8, e->ngram.h_pf_fp8,
                    static_cast<size_t>(n_rows) * MFLASH_U_NGRAM_ROW_BYTES, cudaMemcpyHostToDevice, st);
    const uint32_t total_quads = n_rows * 32U;
    ngram_cast_fp8_to_bf16_kernel<<<(total_quads + 255U) >> 8, 256, 0, st>>>(n_rows, e->ngram.d_pf_fp8, out_bf16);
    cudaStreamSynchronize(st);
    return 0;
}

void mflash_u_ngram_reset_stats(void *handle) {
    if (!handle) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (!e->ngram.attached.load(std::memory_order_acquire)) return;
    cudaDeviceSynchronize();
    if (e->ngram.d_stat_gathers) cudaMemset(e->ngram.d_stat_gathers, 0, sizeof(uint64_t));
    if (e->ngram.d_stat_cache_hits) cudaMemset(e->ngram.d_stat_cache_hits, 0, sizeof(uint64_t));
    if (e->ngram.d_stat_decode_gathers) cudaMemset(e->ngram.d_stat_decode_gathers, 0, sizeof(uint64_t));
    if (e->ngram.d_timeout_flag) cudaMemset(e->ngram.d_timeout_flag, 0, sizeof(uint32_t));
    if (e->ngram.h_db) e->ngram.h_db->timeout_flag = 0U;
    e->ngram.stat_cpu_hits.store(0ULL, std::memory_order_relaxed);
    e->ngram.stat_cpu_misses.store(0ULL, std::memory_order_relaxed);
    e->ngram.stat_unique_sectors.store(0ULL, std::memory_order_relaxed);
    e->ngram.stat_io_spans.store(0ULL, std::memory_order_relaxed);
    e->ngram.stat_evictions.store(0ULL, std::memory_order_relaxed);
    e->ngram.stat_prefill_gathers.store(0ULL, std::memory_order_relaxed);
    e->ngram.stat_io_wait_us.store(0.0, std::memory_order_relaxed);
}

void mflash_u_ngram_get_stats(void *handle, UnifiedNgramStats *out) {
    if (!handle || !out) return;
    memset(out, 0, sizeof(UnifiedNgramStats));
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    const bool is_att = e->ngram.attached.load(std::memory_order_acquire);
    out->attached = is_att ? 1 : 0;
    if (!is_att) return;
    cudaDeviceSynchronize();

    uint64_t gpu_gathers = 0ULL, gpu_hits = 0ULL, gpu_dec = 0ULL;
    uint32_t gpu_to = 0U;
    if (e->ngram.d_stat_gathers) cudaMemcpy(&gpu_gathers, e->ngram.d_stat_gathers, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (e->ngram.d_stat_cache_hits) cudaMemcpy(&gpu_hits, e->ngram.d_stat_cache_hits, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (e->ngram.d_stat_decode_gathers) cudaMemcpy(&gpu_dec, e->ngram.d_stat_decode_gathers, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (e->ngram.d_timeout_flag) cudaMemcpy(&gpu_to, e->ngram.d_timeout_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost);

    const uint64_t cpu_hits = e->ngram.stat_cpu_hits.load(std::memory_order_relaxed);
    const uint64_t cpu_misses = e->ngram.stat_cpu_misses.load(std::memory_order_relaxed);
    const uint64_t pf_cnt = e->ngram.stat_prefill_gathers.load(std::memory_order_relaxed);

    // Note: gpu_gathers tracks decode rows; cpu_hits + cpu_misses includes prefill rows + decode miss-step rows.
    // Total hits = gpu_hits (bypass steps) + cpu_hits (miss steps + prefill); total gathers = hits + misses.
    out->cache_hits = gpu_hits + cpu_hits;
    out->cache_misses = cpu_misses;
    out->gathers = out->cache_hits + out->cache_misses;
    out->unique_sectors_read = e->ngram.stat_unique_sectors.load(std::memory_order_relaxed);
    out->io_spans = e->ngram.stat_io_spans.load(std::memory_order_relaxed);
    out->evictions = e->ngram.stat_evictions.load(std::memory_order_relaxed);
    out->prefill_gathers = pf_cnt;
    out->decode_gathers = gpu_dec;
    out->timeout_flag = static_cast<uint64_t>(gpu_to | (e->ngram.h_db ? e->ngram.h_db->timeout_flag : 0U));
    out->cache_slots = static_cast<uint64_t>(e->ngram.cache.total_slots());
    out->num_rows = e->ngram.num_rows;
    const double calls = static_cast<double>(std::max<uint64_t>(1ULL, gpu_dec + pf_cnt));
    out->io_wait_ms_avg = (e->ngram.stat_io_wait_us.load(std::memory_order_relaxed) / 1e3) / calls;
}

int mflash_u_verify_init(void *handle, uint32_t max_verify_rows, uint32_t verify_dram_hbm_slots) {
    if (!handle) return -EINVAL;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);

    if (max_verify_rows == 0U) max_verify_rows = MFLASH_U_MAX_VERIFY_ROWS;
    if (verify_dram_hbm_slots == 0U) verify_dram_hbm_slots = MFLASH_U_DEFAULT_VERIFY_SCRATCH_SLOTS;
    if (verify_dram_hbm_slots > MFLASH_U_MAX_VERIFY_DEDUP) verify_dram_hbm_slots = MFLASH_U_MAX_VERIFY_DEDUP;

    if (e->verify_initialized.load(std::memory_order_acquire) &&
        e->verify_max_rows >= max_verify_rows &&
        e->verify_dram_hbm_slots >= verify_dram_hbm_slots) {
        return 0;
    }

    if (e->verify_initialized.load(std::memory_order_acquire)) {
        cudaDeviceSynchronize();
        e->verify_initialized.store(false, std::memory_order_release);
        if (e->d_verify_kv) { cudaFree(e->d_verify_kv); e->d_verify_kv = nullptr; }
        if (e->d_verify_dedup_slot) { cudaFree(e->d_verify_dedup_slot); e->d_verify_dedup_slot = nullptr; }
        if (e->d_verify_dedup_lidxs) { cudaFree(e->d_verify_dedup_lidxs); e->d_verify_dedup_lidxs = nullptr; }
        if (e->d_verify_dedup_cnt) { cudaFree(e->d_verify_dedup_cnt); e->d_verify_dedup_cnt = nullptr; }
        if (e->d_verify_dram_cnt) { cudaFree(e->d_verify_dram_cnt); e->d_verify_dram_cnt = nullptr; }
        if (e->d_verify_miss_cnt) { cudaFree(e->d_verify_miss_cnt); e->d_verify_miss_cnt = nullptr; }
        if (e->d_verify_aborted) { cudaFree(e->d_verify_aborted); e->d_verify_aborted = nullptr; }
        if (e->d_verify_force_cpu) { cudaFree(e->d_verify_force_cpu); e->d_verify_force_cpu = nullptr; }
        if (e->d_verify_need_cpu) { cudaFree(e->d_verify_need_cpu); e->d_verify_need_cpu = nullptr; }
        if (e->d_verify_dram_worklist) { cudaFree(e->d_verify_dram_worklist); e->d_verify_dram_worklist = nullptr; }
        if (e->d_verify_dram_hbm) { cudaFree(e->d_verify_dram_hbm); e->d_verify_dram_hbm = nullptr; }
        if (e->d_verify_row_bids) { cudaFree(e->d_verify_row_bids); e->d_verify_row_bids = nullptr; }
        if (e->d_verify_row_valid_counts) { cudaFree(e->d_verify_row_valid_counts); e->d_verify_row_valid_counts = nullptr; }
        if (e->d_verify_layer_seq) { cudaFree(e->d_verify_layer_seq); e->d_verify_layer_seq = nullptr; }
        if (e->d_verify_flush_head) { cudaFree(e->d_verify_flush_head); e->d_verify_flush_head = nullptr; }
        if (e->d_verify_flush_touched) { cudaFree(e->d_verify_flush_touched); e->d_verify_flush_touched = nullptr; }
        if (e->h_verify_miss_db) { cudaHostUnregister(e->h_verify_miss_db); free(e->h_verify_miss_db); e->h_verify_miss_db = nullptr; e->d_verify_miss_db = nullptr; }
        if (e->h_verify_flush_rings) { cudaHostUnregister(e->h_verify_flush_rings); free(e->h_verify_flush_rings); e->h_verify_flush_rings = nullptr; e->d_verify_flush_rings = nullptr; }
    }

    e->verify_max_rows = max_verify_rows;
    e->verify_max_k = MFLASH_U_MAX_VERIFY_K;
    e->verify_dram_hbm_slots = verify_dram_hbm_slots;

    const size_t vkv_bytes = static_cast<size_t>(MFLASH_U_MAX_BS) * e->num_qsa_layers * e->verify_max_k * 1024ULL;
    const size_t dedup_slot_bytes = static_cast<size_t>(e->num_qsa_layers) * e->max_logical_blks * sizeof(uint32_t);
    const size_t dedup_lidx_bytes = static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_VERIFY_DEDUP * sizeof(int32_t);
    const size_t wl_bytes = static_cast<size_t>(e->num_qsa_layers) * MFLASH_U_MAX_VERIFY_DEDUP * sizeof(UnifiedDramWorkItem);
    const size_t vhbm_bytes = static_cast<size_t>(verify_dram_hbm_slots) * MFLASH_U_FP8_BLOCK_BYTES;
    const size_t rbid_bytes = static_cast<size_t>(max_verify_rows) * MFLASH_U_TOPK_BLKS * sizeof(int32_t);
    const size_t rcnt_bytes = static_cast<size_t>(max_verify_rows) * sizeof(uint32_t);
    const size_t l_u32_bytes = static_cast<size_t>(e->num_qsa_layers) * sizeof(uint32_t);
    const size_t l_u64_bytes = static_cast<size_t>(e->num_qsa_layers) * sizeof(uint64_t);

    auto fail_init = [&]() -> int {
        if (e->d_verify_kv) { cudaFree(e->d_verify_kv); e->d_verify_kv = nullptr; }
        if (e->d_verify_dedup_slot) { cudaFree(e->d_verify_dedup_slot); e->d_verify_dedup_slot = nullptr; }
        if (e->d_verify_dedup_lidxs) { cudaFree(e->d_verify_dedup_lidxs); e->d_verify_dedup_lidxs = nullptr; }
        if (e->d_verify_dedup_cnt) { cudaFree(e->d_verify_dedup_cnt); e->d_verify_dedup_cnt = nullptr; }
        if (e->d_verify_dram_cnt) { cudaFree(e->d_verify_dram_cnt); e->d_verify_dram_cnt = nullptr; }
        if (e->d_verify_miss_cnt) { cudaFree(e->d_verify_miss_cnt); e->d_verify_miss_cnt = nullptr; }
        if (e->d_verify_aborted) { cudaFree(e->d_verify_aborted); e->d_verify_aborted = nullptr; }
        if (e->d_verify_force_cpu) { cudaFree(e->d_verify_force_cpu); e->d_verify_force_cpu = nullptr; }
        if (e->d_verify_need_cpu) { cudaFree(e->d_verify_need_cpu); e->d_verify_need_cpu = nullptr; }
        if (e->d_verify_dram_worklist) { cudaFree(e->d_verify_dram_worklist); e->d_verify_dram_worklist = nullptr; }
        if (e->d_verify_dram_hbm) { cudaFree(e->d_verify_dram_hbm); e->d_verify_dram_hbm = nullptr; }
        if (e->d_verify_row_bids) { cudaFree(e->d_verify_row_bids); e->d_verify_row_bids = nullptr; }
        if (e->d_verify_row_valid_counts) { cudaFree(e->d_verify_row_valid_counts); e->d_verify_row_valid_counts = nullptr; }
        if (e->d_verify_layer_seq) { cudaFree(e->d_verify_layer_seq); e->d_verify_layer_seq = nullptr; }
        if (e->d_verify_flush_head) { cudaFree(e->d_verify_flush_head); e->d_verify_flush_head = nullptr; }
        if (e->d_verify_flush_touched) { cudaFree(e->d_verify_flush_touched); e->d_verify_flush_touched = nullptr; }
        if (e->h_verify_miss_db) { cudaHostUnregister(e->h_verify_miss_db); free(e->h_verify_miss_db); e->h_verify_miss_db = nullptr; e->d_verify_miss_db = nullptr; }
        if (e->h_verify_flush_rings) { cudaHostUnregister(e->h_verify_flush_rings); free(e->h_verify_flush_rings); e->h_verify_flush_rings = nullptr; e->d_verify_flush_rings = nullptr; }
        return -ENOMEM;
    };

    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_kv), vkv_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_dedup_slot), dedup_slot_bytes) != cudaSuccess) return fail_init();
    if (cudaMemset(e->d_verify_dedup_slot, 0xFF, dedup_slot_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_dedup_lidxs), dedup_lidx_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_dedup_cnt), l_u32_bytes) != cudaSuccess) return fail_init();
    if (cudaMemset(e->d_verify_dedup_cnt, 0, l_u32_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_dram_cnt), l_u32_bytes) != cudaSuccess) return fail_init();
    if (cudaMemset(e->d_verify_dram_cnt, 0, l_u32_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_miss_cnt), l_u32_bytes) != cudaSuccess) return fail_init();
    if (cudaMemset(e->d_verify_miss_cnt, 0, l_u32_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_aborted), l_u32_bytes) != cudaSuccess) return fail_init();
    if (cudaMemset(e->d_verify_aborted, 0, l_u32_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_force_cpu), l_u32_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_need_cpu), l_u32_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_dram_worklist), wl_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_dram_hbm), vhbm_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_row_bids), rbid_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_row_valid_counts), rcnt_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_layer_seq), l_u64_bytes) != cudaSuccess) return fail_init();
    if (cudaMemset(e->d_verify_layer_seq, 0, l_u64_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_flush_head), l_u64_bytes) != cudaSuccess) return fail_init();
    if (cudaMemset(e->d_verify_flush_head, 0, l_u64_bytes) != cudaSuccess) return fail_init();
    if (cudaMalloc(reinterpret_cast<void **>(&e->d_verify_flush_touched), l_u32_bytes) != cudaSuccess) return fail_init();
    if (cudaMemset(e->d_verify_flush_touched, 0, l_u32_bytes) != cudaSuccess) return fail_init();

    const size_t miss_db_bytes = static_cast<size_t>(e->num_qsa_layers) * sizeof(VerifyMissDoorbell);
    if (posix_memalign(reinterpret_cast<void **>(&e->h_verify_miss_db), 4096, miss_db_bytes) != 0) return fail_init();
    memset(e->h_verify_miss_db, 0, miss_db_bytes);
    if (cudaHostRegister(e->h_verify_miss_db, miss_db_bytes, cudaHostRegisterMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_verify_miss_db), e->h_verify_miss_db, 0) != cudaSuccess) {
        free(e->h_verify_miss_db);
        e->h_verify_miss_db = nullptr;
        return fail_init();
    }

    const size_t ring_bytes = static_cast<size_t>(e->num_qsa_layers) * sizeof(VerifyFlushLayerRing);
    if (posix_memalign(reinterpret_cast<void **>(&e->h_verify_flush_rings), 4096, ring_bytes) != 0) return fail_init();
    memset(e->h_verify_flush_rings, 0, ring_bytes);
    if (cudaHostRegister(e->h_verify_flush_rings, ring_bytes, cudaHostRegisterMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void **>(&e->d_verify_flush_rings), e->h_verify_flush_rings, 0) != cudaSuccess) {
        free(e->h_verify_flush_rings);
        e->h_verify_flush_rings = nullptr;
        return fail_init();
    }

    for (uint32_t q = 0U; q < e->num_qsa_layers; ++q) {
        e->last_verify_posted_seq[q] = 0ULL;
        e->last_verify_flush_seq[q] = 0ULL;
    }
    cudaDeviceSynchronize();
    e->verify_initialized.store(true, std::memory_order_release);
    return 0;
}

void mflash_u_verify_post_and_pack(
    void *handle,
    int q_idx,
    int bs,
    int K,
    int k_stride,
    int stride,
    uint64_t d_topk_bids_ptr,
    uint64_t d_k_new_fp8_ptr,
    uint64_t d_v_new_fp8_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t d_row_seq_lens_ptr,
    uint64_t d_packed_k_ptr,
    uint64_t d_packed_v_ptr,
    uint64_t d_valid_counts_ptr,
    uint64_t s_main_ptr,
    uint64_t s_uva_ptr
) {
    if (!handle || bs <= 0 || K <= 0) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= e->num_qsa_layers) return;
    if (!e->verify_initialized.load(std::memory_order_acquire)) return;
    const uint32_t total_rows = static_cast<uint32_t>(bs) * static_cast<uint32_t>(K);
    if (total_rows > e->verify_max_rows || static_cast<uint32_t>(K) > e->verify_max_k) {
        fprintf(stderr, "mflash_u_verify_post_and_pack bounds exceeded rows=%u/%u K=%d/%u\n",
                total_rows, e->verify_max_rows, K, e->verify_max_k);
        return;
    }

    sync_lut_if_needed(e);
    cudaStream_t s_main = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s_main_ptr));
    cudaStream_t s_uva = (s_uva_ptr != 0ULL) ? reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s_uva_ptr)) : e->s_uva;

    const int32_t *d_topk_bids = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_topk_bids_ptr));
    const uint8_t *d_kn = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d_k_new_fp8_ptr));
    const uint8_t *d_vn = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d_v_new_fp8_ptr));
    const int32_t *d_reqs = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_req_slots_ptr));
    const int32_t *d_rseqs = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_row_seq_lens_ptr));
    uint16_t *packed_k = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d_packed_k_ptr));
    uint16_t *packed_v = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d_packed_v_ptr));
    int32_t *valid_counts = reinterpret_cast<int32_t *>(static_cast<uintptr_t>(d_valid_counts_ptr));

    unified_verify_save_kv_kernel<<<total_rows, 256, 0, s_main>>>(
        q_idx, K, e->num_qsa_layers, e->verify_max_k, e->d_mode,
        d_reqs, d_kn, d_vn, e->d_verify_kv
    );

    unified_verify_clear_dedup_kernel<<<1, 256, 0, s_main>>>(
        q_idx, e->max_logical_blks, e->d_mode, e->d_doorbells,
        e->d_verify_miss_db, e->d_verify_dedup_slot, e->d_verify_dedup_lidxs,
        e->d_verify_dedup_cnt, e->d_verify_dram_cnt, e->d_verify_miss_cnt,
        e->d_verify_aborted, e->d_verify_force_cpu,
        e->d_tmp_hbm_cnt, e->d_tmp_dram_cnt
    );

    unified_verify_classify_kernel<<<total_rows, 256, 0, s_main>>>(
        q_idx, K, k_stride, e->max_logical_blks, e->d_mode,
        d_topk_bids, d_reqs, d_rseqs, e->d_req_base_blk, e->d_page_table,
        e->d_verify_dedup_slot, e->d_verify_dedup_lidxs, e->d_verify_dedup_cnt,
        e->d_verify_row_bids, e->d_verify_row_valid_counts, e->d_tmp_hbm_cnt
    );

    unified_verify_route_uniq_kernel<<<8, 256, 0, s_main>>>(
        q_idx, e->max_logical_blks, e->dram_slots_per_layer, e->verify_dram_hbm_slots,
        e->d_mode, e->d_verify_force_cpu, e->d_page_table,
        e->d_verify_dedup_slot, e->d_verify_dedup_lidxs, e->d_verify_dedup_cnt,
        e->d_verify_dram_worklist, e->d_verify_dram_cnt, e->d_verify_miss_cnt,
        e->d_verify_miss_db, e->d_tmp_dram_cnt
    );

    unified_verify_ring_doorbell_and_clamp_kernel<<<1, 1, 0, s_main>>>(
        q_idx, e->verify_dram_hbm_slots, e->d_mode, e->d_flush_pending,
        e->d_verify_dram_cnt, e->d_verify_miss_cnt, e->d_verify_need_cpu,
        e->d_verify_layer_seq, e->d_verify_miss_db
    );

    const bool use_verify_uva = (e->dram_slots_per_layer > 0U && e->d_dram_pool != nullptr &&
                                 e->d_verify_dram_hbm != nullptr && e->verify_dram_hbm_slots > 0U);
    if (use_verify_uva) {
        cudaEventRecord(e->ev_p2_uva_start[q_idx], s_main);
        cudaStreamWaitEvent(s_uva, e->ev_p2_uva_start[q_idx], 0);
        unified_uva_gather_kernel<<<e->uva_ctas, 256, 0, s_uva>>>(
            e->d_fp8_lut,
            e->d_verify_dram_cnt + q_idx,
            e->d_verify_dram_worklist + static_cast<size_t>(q_idx) * MFLASH_U_MAX_VERIFY_DEDUP,
            e->d_dram_pool, e->d_verify_dram_hbm, nullptr, nullptr, 0
        );
        cudaEventRecord(e->ev_p2_uva_done[q_idx], s_uva);
    }

    unified_verify_wait_kernel<<<1, 1, 0, s_main>>>(
        q_idx, e->d_mode, e->d_verify_need_cpu, e->d_verify_layer_seq,
        e->d_verify_miss_db, e->d_flush_pending, e->d_verify_aborted, e->d_timeout_flag,
        e->d_tmp_hbm_cnt, e->d_tmp_dram_cnt, e->d_stat_hbm_hits, e->d_stat_dram_hits, e->d_steps
    );

    if (use_verify_uva) {
        cudaStreamWaitEvent(s_main, e->ev_p2_uva_done[q_idx], 0);
    }

    const int bank = q_idx & 1;
    const uint8_t *d_st_bank = e->d_staging + static_cast<size_t>(bank) * MFLASH_U_MAX_MISS_PER_LAYER * MFLASH_U_SECTOR_BYTES;
    const dim3 pack_grid(total_rows, static_cast<unsigned>(MFLASH_U_TOPK_BLKS + 1), 1U);
    unified_verify_pack_kernel<<<pack_grid, 256, 0, s_main>>>(
        q_idx, K, stride, e->max_logical_blks, e->d_mode, e->d_fp8_lut, e->d_verify_aborted,
        e->d_verify_miss_db, e->d_verify_dedup_slot, e->d_verify_row_bids, e->d_verify_row_valid_counts,
        e->d_page_table, e->d_req_base_blk, e->d_hbm_pool, e->d_dram_pool, e->d_verify_dram_hbm,
        d_st_bank, e->d_tail_kv, d_kn, d_vn, d_reqs, d_rseqs,
        packed_k, packed_v, valid_counts
    );
}

void mflash_u_commit_verify_tokens(
    void *handle,
    int bs,
    int K,
    uint64_t d_req_slots_ptr,
    uint64_t d_prefix_lens_ptr,
    uint64_t d_commit_lens_ptr,
    uint64_t stream_ptr
) {
    (void)K;
    if (!handle || bs <= 0) return;
    MFlashUnifiedEngine *e = static_cast<MFlashUnifiedEngine *>(handle);
    if (bs > static_cast<int>(e->max_bs)) {
        fprintf(stderr, "mflash_u_commit_verify_tokens bs=%d > max_bs=%u\n", bs, e->max_bs);
        return;
    }
    if (!e->verify_initialized.load(std::memory_order_acquire)) return;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const dim3 cgrid(static_cast<unsigned>(bs), static_cast<unsigned>(e->num_qsa_layers), 1U);
    unified_commit_verify_kernel<<<cgrid, 256, 0, st>>>(
        e->num_qsa_layers, e->max_logical_blks, e->decode_free_per_layer, e->verify_max_k,
        e->d_mode,
        reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_req_slots_ptr)),
        reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_prefix_lens_ptr)),
        reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d_commit_lens_ptr)),
        e->d_req_base_blk, e->d_verify_kv, e->d_tail_kv, e->d_hbm_pool, e->d_page_table,
        e->d_decode_free_head, e->d_decode_free_pool, e->d_decode_allocs,
        e->d_verify_flush_head, e->d_verify_flush_rings, e->d_verify_flush_touched
    );
    unified_commit_mark_flush_pending_kernel<<<1, 32, 0, st>>>(
        e->num_qsa_layers, e->d_mode, e->d_verify_flush_touched, e->d_flush_pending
    );
}

} // extern "C"
