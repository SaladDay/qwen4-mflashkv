#include <cuda.h>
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
#include <sys/uio.h>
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

#ifndef RWF_DSYNC
#define RWF_DSYNC 0x00000002
#endif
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
#ifndef IORING_OP_READ_FIXED
#define IORING_OP_READ_FIXED 4
#endif
#ifndef IORING_OP_READ
#define IORING_OP_READ 22
#endif
#ifndef IORING_OP_WRITE
#define IORING_OP_WRITE 23
#endif
#ifndef IORING_OP_WRITE_FIXED
#define IORING_OP_WRITE_FIXED 5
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

constexpr uint32_t BLOCK_BYTES = 4096U;
constexpr uint32_t POOL_SLOTS = 16384U; // 64 MiB
constexpr uint32_t MAX_TEST_N = 4096U;

static void first_touch_on_cpu(void *ptr, size_t bytes, int cpu_id, int numa_node) {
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
    for (size_t off = 0; off < bytes; off += 4096ULL) p[off] = 0;
    if (have_prev) sched_setaffinity(0, sizeof(cpu_set_t), &prev_set);
}

static void pin_self_cpu(int cpu_id) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu_id, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}

static double median_of(std::vector<double> &v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1U) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ======================= Part A: CUDA Kernels (TMA vs uint4) =======================
// Exact replica of MiniMax-AI/MFlashKV src/cuda/local.cuh lines 53-112 (1 CTA x 512 threads, 16 warps, TMA -> SMEM -> HBM)
constexpr unsigned kLocalReadWarps = 16;
constexpr unsigned kFinishThreads = 32 * kLocalReadWarps;

struct LocalReadScratch {
    alignas(128) uint8_t pages[kLocalReadWarps][BLOCK_BYTES];
    uint64_t barriers[kLocalReadWarps];
};

__device__ __forceinline__ void copy_page_uint4(uint32_t lane, uint8_t *dst, const uint8_t *src) {
    for (uint32_t i = lane; i < BLOCK_BYTES / sizeof(uint4); i += 32U) {
        reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(src)[i];
    }
}

__global__ void __launch_bounds__(kFinishThreads) kernel_minimax_tma_1cta(
    const uint8_t *__restrict__ pool_base,
    const uint32_t *__restrict__ slot_ids,
    uint32_t n_blocks,
    uint32_t repeats,
    uint8_t *__restrict__ hbm_dst
) {
    extern __shared__ LocalReadScratch scratch_arr[];
    LocalReadScratch &scratch = scratch_arr[0];
    if (threadIdx.x < kLocalReadWarps) {
        const uint32_t barrier = __cvta_generic_to_shared(&scratch.barriers[threadIdx.x]);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.proxy.async.shared::cta;"
                     :: "r"(barrier) : "memory");
    }
    __syncthreads();

    const unsigned warp = threadIdx.x / 32;
    const unsigned lane = threadIdx.x & 31;
    const uint32_t page = __cvta_generic_to_shared(scratch.pages[warp]);
    const uint32_t barrier = __cvta_generic_to_shared(&scratch.barriers[warp]);

    for (uint32_t rep = 0; rep < repeats; ++rep) {
        for (unsigned i = warp; i < n_blocks; i += kLocalReadWarps) {
            const uint8_t *src_ptr = pool_base + (size_t)slot_ids[i] * BLOCK_BYTES;
            if (!lane) {
                uint64_t token;
                asm volatile("fence.proxy.async;\n\t"
                             "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n\t"
                             "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                             "[%3], [%4], %2, [%1];"
                             : "=&l"(token)
                             : "r"(barrier), "r"(BLOCK_BYTES), "r"(page), "l"(src_ptr)
                             : "memory");
                uint32_t done;
                do {
                    asm volatile("{ .reg .pred p; mbarrier.try_wait.shared::cta.b64 p, [%1], %2; "
                                 "selp.u32 %0, 1, 0, p; }"
                                 : "=r"(done) : "r"(barrier), "l"(token) : "memory");
                } while (!done);
            }
            __syncwarp();
            copy_page_uint4(lane, hbm_dst + (size_t)i * BLOCK_BYTES, scratch.pages[warp]);
            __syncwarp();
        }
    }
}

// Multi-CTA TMA: grid=N CTAs x 256 threads, lane 0 triggers TMA into 4 KiB SMEM, 256 threads write uint4 to HBM
__global__ void __launch_bounds__(256) kernel_multi_cta_tma_256(
    const uint8_t *__restrict__ pool_base,
    const uint32_t *__restrict__ slot_ids,
    uint32_t n_blocks,
    uint8_t *__restrict__ hbm_dst
) {
    struct alignas(128) BlkSmem {
        alignas(128) uint8_t page[BLOCK_BYTES];
        uint64_t barrier;
    };
    __shared__ BlkSmem sm;
    int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t b = __cvta_generic_to_shared(&sm.barrier);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.proxy.async.shared::cta;"
                     :: "r"(b) : "memory");
    }
    __syncthreads();

    for (uint32_t blk = blockIdx.x; blk < n_blocks; blk += gridDim.x) {
        const uint8_t *src_ptr = pool_base + (size_t)slot_ids[blk] * BLOCK_BYTES;
        if (tid == 0) {
            const uint32_t b = __cvta_generic_to_shared(&sm.barrier);
            const uint32_t p = __cvta_generic_to_shared(sm.page);
            uint64_t token;
            asm volatile("fence.proxy.async;\n\t"
                         "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n\t"
                         "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%3], [%4], %2, [%1];"
                         : "=&l"(token)
                         : "r"(b), "r"(BLOCK_BYTES), "r"(p), "l"(src_ptr)
                         : "memory");
            uint32_t done;
            do {
                asm volatile("{ .reg .pred p; mbarrier.try_wait.shared::cta.b64 p, [%1], %2; "
                             "selp.u32 %0, 1, 0, p; }"
                             : "=r"(done) : "r"(b), "l"(token) : "memory");
            } while (!done);
        }
        __syncthreads();
        ((uint4 *)(hbm_dst + (size_t)blk * BLOCK_BYTES))[tid] = ((const uint4 *)sm.page)[tid];
        __syncthreads();
    }
}

// Multi-CTA TMA warp-per-CTA: grid=min(N,128) CTAs x 32 threads
__global__ void __launch_bounds__(32) kernel_multi_cta_tma_warp(
    const uint8_t *__restrict__ pool_base,
    const uint32_t *__restrict__ slot_ids,
    uint32_t n_blocks,
    uint8_t *__restrict__ hbm_dst
) {
    struct alignas(128) BlkSmem {
        alignas(128) uint8_t page[BLOCK_BYTES];
        uint64_t barrier;
    };
    __shared__ BlkSmem sm;
    uint32_t lane = threadIdx.x & 31U;
    if (lane == 0) {
        const uint32_t b = __cvta_generic_to_shared(&sm.barrier);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.proxy.async.shared::cta;"
                     :: "r"(b) : "memory");
    }
    __syncwarp();

    for (uint32_t blk = blockIdx.x; blk < n_blocks; blk += gridDim.x) {
        const uint8_t *src_ptr = pool_base + (size_t)slot_ids[blk] * BLOCK_BYTES;
        if (lane == 0) {
            const uint32_t b = __cvta_generic_to_shared(&sm.barrier);
            const uint32_t p = __cvta_generic_to_shared(sm.page);
            uint64_t token;
            asm volatile("fence.proxy.async;\n\t"
                         "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n\t"
                         "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%3], [%4], %2, [%1];"
                         : "=&l"(token)
                         : "r"(b), "r"(BLOCK_BYTES), "r"(p), "l"(src_ptr)
                         : "memory");
            uint32_t done;
            do {
                asm volatile("{ .reg .pred p; mbarrier.try_wait.shared::cta.b64 p, [%1], %2; "
                             "selp.u32 %0, 1, 0, p; }"
                             : "=r"(done) : "r"(b), "l"(token) : "memory");
            } while (!done);
        }
        __syncwarp();
        copy_page_uint4(lane, hbm_dst + (size_t)blk * BLOCK_BYTES, sm.page);
        __syncwarp();
    }
}

// Our v8/v9 256-thread Direct-UVA SMEM-bounce scatter: N CTAs x 256 threads
__global__ void __launch_bounds__(256) kernel_ours_uint4_smem_256(
    const uint8_t *__restrict__ pool_base,
    const uint32_t *__restrict__ slot_ids,
    uint32_t n_blocks,
    uint8_t *__restrict__ hbm_dst
) {
    __shared__ uint8_t s_blk[BLOCK_BYTES];
    int tid = threadIdx.x;
    for (uint32_t blk = blockIdx.x; blk < n_blocks; blk += gridDim.x) {
        const uint4 *src = (const uint4 *)(pool_base + (size_t)slot_ids[blk] * BLOCK_BYTES);
        ((uint4 *)s_blk)[tid] = src[tid];
        __syncthreads();
        ((uint4 *)(hbm_dst + (size_t)blk * BLOCK_BYTES))[tid] = ((const uint4 *)s_blk)[tid];
        __syncthreads();
    }
}

// Direct uint4 without SMEM bounce (matches mflash_scatter_mapped_4k_kernel)
__global__ void __launch_bounds__(256) kernel_ours_uint4_direct_256(
    const uint8_t *__restrict__ pool_base,
    const uint32_t *__restrict__ slot_ids,
    uint32_t n_blocks,
    uint8_t *__restrict__ hbm_dst
) {
    int tid = threadIdx.x;
    for (uint32_t blk = blockIdx.x; blk < n_blocks; blk += gridDim.x) {
        const uint4 *src = (const uint4 *)(pool_base + (size_t)slot_ids[blk] * BLOCK_BYTES);
        ((uint4 *)(hbm_dst + (size_t)blk * BLOCK_BYTES))[tid] = src[tid];
    }
}

// Doorbell latency kernel
struct alignas(64) PingPongDb {
    volatile uint64_t posted_seq;
    volatile uint64_t ready_seq;
    volatile uint32_t stop;
};

__device__ __forceinline__ uint64_t ld_vol_u64(const volatile uint64_t *p) {
    uint64_t v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_vol_u64(volatile uint64_t *p, uint64_t v) {
    asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t rd_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void kernel_doorbell_pingpong(PingPongDb *db, uint32_t iters, double *out_ns) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t sum_ns = 0;
    for (uint32_t i = 1; i <= iters; ++i) {
        uint64_t t0 = rd_globaltimer();
        st_vol_u64(&db->posted_seq, (uint64_t)i);
        __threadfence_system();
        while (ld_vol_u64(&db->ready_seq) < (uint64_t)i) {}
        uint64_t t1 = rd_globaltimer();
        if (i > 20) sum_ns += (t1 - t0);
    }
    out_ns[0] = (double)sum_ns / (double)(iters - 20);
}

static void *cpu_doorbell_poller(void *arg) {
    pin_self_cpu(32);
    PingPongDb *db = (PingPongDb *)arg;
    uint64_t seen = 0;
    while (!__atomic_load_n(&db->stop, __ATOMIC_ACQUIRE)) {
        uint64_t p = __atomic_load_n(&db->posted_seq, __ATOMIC_ACQUIRE);
        if (p > seen) {
            seen = p;
            __atomic_store_n(&db->ready_seq, seen, __ATOMIC_RELEASE);
        } else {
            CPU_PAUSE();
        }
    }
    return nullptr;
}

// ======================= Part B: Multi-Ring io_uring =======================
struct IoSpan {
    uint32_t lba0;
    uint32_t buf_blk;
    uint32_t n_blks;
};

struct UringRing {
    int ring_fd = -1;
    uint8_t *sq_ptr = nullptr, *cq_ptr = nullptr;
    size_t sq_sz = 0, cq_sz = 0, sqes_sz = 0;
    struct io_uring_sqe *sqes = nullptr;
    uint32_t *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_flags = nullptr, *sq_array = nullptr;
    uint32_t *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    struct io_uring_cqe *cqes = nullptr;
    uint32_t sq_entries = 0;
    bool fixed_buf = false, fixed_file = false, sqpoll = false;

    int init(unsigned entries, const struct iovec *iovs, unsigned nr_iovs, int fd, int sq_cpu) {
        struct io_uring_params p{};
        p.flags = IORING_SETUP_SQPOLL | IORING_SETUP_SQ_AFF;
        p.sq_thread_cpu = (uint32_t)sq_cpu;
        p.sq_thread_idle = 2000;
        ring_fd = sys_io_uring_setup(entries, &p);
        if (ring_fd >= 0) {
            sqpoll = true;
        } else {
            memset(&p, 0, sizeof(p));
            p.flags = IORING_SETUP_SQPOLL;
            p.sq_thread_idle = 2000;
            ring_fd = sys_io_uring_setup(entries, &p);
            if (ring_fd >= 0) sqpoll = true;
            else {
                memset(&p, 0, sizeof(p));
                ring_fd = sys_io_uring_setup(entries, &p);
            }
        }
        if (ring_fd < 0) return -errno;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if ((p.features & IORING_FEAT_SINGLE_MMAP) && cq_sz > sq_sz) sq_sz = cq_sz;
        sq_ptr = (uint8_t *)mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) return -errno;
        cq_ptr = (p.features & IORING_FEAT_SINGLE_MMAP) ? sq_ptr
                 : (uint8_t *)mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) return -errno;
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = (struct io_uring_sqe *)mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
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
        if (iovs && nr_iovs > 0) fixed_buf = (sys_io_uring_register(ring_fd, IORING_REGISTER_BUFFERS, iovs, nr_iovs) == 0);
        if (fd >= 0) fixed_file = (sys_io_uring_register(ring_fd, IORING_REGISTER_FILES, &fd, 1) == 0);
        return 0;
    }

    int submit_reap(int fd, const IoSpan *spans, uint32_t n_spans, uint8_t *buf_base, bool is_write, uint32_t rw_flags) {
        if (n_spans == 0) return 0;
        const uint32_t qd = std::min(sq_entries, 256U);
        uint32_t sub = 0, done = 0, inflight = 0;
        uint32_t mask = *sq_mask, cmask = *cq_mask;
        while (done < n_spans) {
            uint32_t tail = *sq_tail, added = 0;
            while (inflight < qd && sub < n_spans) {
                const IoSpan &sp = spans[sub++];
                uint32_t idx = tail & mask;
                struct io_uring_sqe *sqe = &sqes[idx];
                memset(sqe, 0, sizeof(*sqe));
                if (is_write) sqe->opcode = fixed_buf ? IORING_OP_WRITE_FIXED : IORING_OP_WRITE;
                else sqe->opcode = fixed_buf ? IORING_OP_READ_FIXED : IORING_OP_READ;
                if (fixed_file) { sqe->flags = IOSQE_FIXED_FILE; sqe->fd = 0; }
                else sqe->fd = fd;
                sqe->off = (uint64_t)sp.lba0 * BLOCK_BYTES;
                sqe->addr = (uint64_t)(buf_base + (size_t)sp.buf_blk * BLOCK_BYTES);
                sqe->len = sp.n_blks * BLOCK_BYTES;
                sqe->buf_index = 0;
                sqe->rw_flags = rw_flags;
                sqe->user_data = sp.n_blks * BLOCK_BYTES;
                sq_array[idx] = idx;
                ++tail; ++inflight; ++added;
            }
            if (sqpoll) {
                if (added > 0) __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
                if (__atomic_load_n(sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP)
                    sys_io_uring_enter(ring_fd, 0, 0, IORING_ENTER_SQ_WAKEUP);
                uint32_t head = *cq_head;
                uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                while (head == ctail) {
                    if (__atomic_load_n(sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP)
                        sys_io_uring_enter(ring_fd, 0, 0, IORING_ENTER_SQ_WAKEUP);
                    CPU_PAUSE();
                    ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                }
                while (head != ctail) {
                    struct io_uring_cqe *cqe = &cqes[head & cmask];
                    if (cqe->res <= 0 || (uint64_t)cqe->res != cqe->user_data) return -EIO;
                    ++head; ++done; --inflight;
                }
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            } else {
                if (added > 0) __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
                int rc = sys_io_uring_enter(ring_fd, added, std::min(inflight, 64U), 1 /*IORING_ENTER_GETEVENTS*/);
                if (rc < 0 && errno != EINTR) return -errno;
                uint32_t head = *cq_head, ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                while (head != ctail) {
                    struct io_uring_cqe *cqe = &cqes[head & cmask];
                    if (cqe->res <= 0 || (uint64_t)cqe->res != cqe->user_data) return -EIO;
                    ++head; ++done; --inflight;
                }
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            }
        }
        return 0;
    }

    void destroy() {
        if (sqes && sqes != MAP_FAILED) munmap(sqes, sqes_sz);
        if (cq_ptr && cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) munmap(cq_ptr, cq_sz);
        if (sq_ptr && sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
        if (ring_fd >= 0) close(ring_fd);
        ring_fd = -1;
    }
};

struct WorkerPool {
    static constexpr int NW = 8;
    UringRing rings[NW];
    pthread_t threads[NW - 1];
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> epoch{0};
    std::atomic<uint32_t> done{0};
    std::atomic<int> err{0};
    int active_n = 1;
    int ssd_fd = -1;
    const IoSpan *spans = nullptr;
    uint32_t n_spans = 0;
    uint8_t *buf_base = nullptr;
    bool is_write = false;
    uint32_t rw_flags = 0;

    struct WArg { WorkerPool *p; int wid; };
    static void *loop(void *arg) {
        WArg *wa = (WArg *)arg;
        WorkerPool *p = wa->p;
        int wid = wa->wid;
        delete wa;
        pin_self_cpu(32 + wid);
        uint64_t seen = 0;
        while (!p->stop.load(std::memory_order_acquire)) {
            uint64_t ep = p->epoch.load(std::memory_order_acquire);
            if (ep > seen) {
                seen = ep;
                if (wid < p->active_n) {
                    uint32_t s = (uint32_t)(((uint64_t)p->n_spans * wid) / p->active_n);
                    uint32_t e = (uint32_t)(((uint64_t)p->n_spans * (wid + 1)) / p->active_n);
                    if (e > s) {
                        int rc = p->rings[wid].submit_reap(p->ssd_fd, p->spans + s, e - s, p->buf_base, p->is_write, p->rw_flags);
                        if (rc != 0) p->err.store(rc, std::memory_order_release);
                    }
                    p->done.fetch_add(1U, std::memory_order_acq_rel);
                }
            } else {
                CPU_PAUSE();
            }
        }
        return nullptr;
    }

    int init(int fd, uint8_t *buf, size_t buf_bytes) {
        ssd_fd = fd;
        struct iovec iov{buf, buf_bytes};
        for (int i = 0; i < NW; ++i) {
            int rc = rings[i].init(1024, &iov, 1, fd, 48 + i);
            if (rc != 0) return rc;
        }
        for (int w = 1; w < NW; ++w) {
            pthread_create(&threads[w - 1], nullptr, loop, new WArg{this, w});
        }
        return 0;
    }

    int run(int n_rings, const IoSpan *sp, uint32_t nsp, uint8_t *buf, bool wr, uint32_t flags) {
        if (n_rings <= 1) {
            return rings[0].submit_reap(ssd_fd, sp, nsp, buf, wr, flags);
        }
        active_n = n_rings;
        spans = sp; n_spans = nsp; buf_base = buf; is_write = wr; rw_flags = flags;
        done.store(0, std::memory_order_release);
        err.store(0, std::memory_order_release);
        epoch.fetch_add(1ULL, std::memory_order_acq_rel);
        uint32_t e0 = (uint32_t)((uint64_t)nsp / n_rings);
        if (e0 > 0) {
            int rc0 = rings[0].submit_reap(ssd_fd, sp, e0, buf, wr, flags);
            if (rc0 != 0) err.store(rc0, std::memory_order_release);
        }
        while (done.load(std::memory_order_acquire) < (uint32_t)(n_rings - 1)) CPU_PAUSE();
        return err.load(std::memory_order_acquire);
    }

    void destroy() {
        stop.store(true, std::memory_order_release);
        for (int w = 1; w < NW; ++w) pthread_join(threads[w - 1], nullptr);
        for (int i = 0; i < NW; ++i) rings[i].destroy();
    }
};

struct BenchScatterRec {
    int n;
    int numa;
    const char *variant;
    bool ok;
    bool verify_ok;
    const char *err_str;
    double median_us;
    double bw_gbs;
};

int main(int argc, char **argv) {
    const char *ssd_path = "/nvme_tmp/micro_cmp.bin";
    const char *out_json = "/work/results/official_local_cmp.json";
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--ssd-path") == 0) ssd_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0) out_json = argv[++i];
    }

    // ---------------- Step 1: Hardware Capabilities Probe ----------------
    cudaSetDevice(0);
    cuInit(0);
    CUdevice cu_dev;
    cuDeviceGet(&cu_dev, 0);
    CUcontext cu_ctx;
    cuDevicePrimaryCtxRetain(&cu_ctx, cu_dev);
    cuCtxSetCurrent(cu_ctx);

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    int dma_buf_supported = 0;
    cuDeviceGetAttribute(&dma_buf_supported, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, cu_dev);

    CUdeviceptr test_buf = 0;
    const size_t test_bytes = 2ULL * 1024ULL * 1024ULL;
    CUresult alloc_rc = cuMemAlloc(&test_buf, test_bytes);
    unsigned int sync_val = 1;
    CUresult sync_memops_rc = (alloc_rc == CUDA_SUCCESS)
        ? cuPointerSetAttribute(&sync_val, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, test_buf)
        : alloc_rc;
    CUipcMemHandle ipc_h{};
    CUresult ipc_rc = (alloc_rc == CUDA_SUCCESS) ? cuIpcGetMemHandle(&ipc_h, test_buf) : alloc_rc;

    int dmabuf_fd = -1;
    CUresult dmabuf_pcie_rc = CUDA_ERROR_UNKNOWN;
    CUresult dmabuf_def_rc = CUDA_ERROR_UNKNOWN;
#if CUDA_VERSION >= 12080
    unsigned long long pcie_flags = CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE;
#else
    unsigned long long pcie_flags = 0ULL;
#endif
    if (alloc_rc == CUDA_SUCCESS) {
        dmabuf_pcie_rc = cuMemGetHandleForAddressRange(&dmabuf_fd, test_buf, test_bytes,
                                                       CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, pcie_flags);
        if (dmabuf_fd >= 0) { close(dmabuf_fd); dmabuf_fd = -1; }
        dmabuf_def_rc = cuMemGetHandleForAddressRange(&dmabuf_fd, test_buf, test_bytes,
                                                      CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0ULL);
        if (dmabuf_fd >= 0) { close(dmabuf_fd); dmabuf_fd = -1; }
        cuMemFree(test_buf);
    }
    auto cu_err_name = [](CUresult r) -> const char * {
        const char *s = nullptr;
        if (cuGetErrorName(r, &s) == CUDA_SUCCESS && s) return s;
        return "UNKNOWN";
    };

    printf("HW_PROBE: name=%s cc=%d.%d canMapHost=%d gpuDirectRDMAWritesOrdering=%d managed=%d unified=%d dmaBufAttr=%d syncMemops=%s ipc=%s dmaBufPcie=%s dmaBufDefault=%s\n",
           prop.name, prop.major, prop.minor, prop.canMapHostMemory, (int)prop.gpuDirectRDMAWritesOrdering,
           prop.managedMemory, prop.unifiedAddressing, dma_buf_supported,
           cu_err_name(sync_memops_rc), cu_err_name(ipc_rc), cu_err_name(dmabuf_pcie_rc), cu_err_name(dmabuf_def_rc));

    // ---------------- Step 2 Part A: Host DRAM -> HBM Scatter ----------------
    const size_t pool_bytes = (size_t)POOL_SLOTS * BLOCK_BYTES;
    void *h_pool_n0 = nullptr, *h_pool_n1 = nullptr;
    posix_memalign(&h_pool_n0, BLOCK_BYTES, pool_bytes);
    posix_memalign(&h_pool_n1, BLOCK_BYTES, pool_bytes);
    first_touch_on_cpu(h_pool_n0, pool_bytes, 0, 0);
    first_touch_on_cpu(h_pool_n1, pool_bytes, 32, 1);

    // Deterministic unique contents per slot (checked on HBM dst)
    for (uint32_t s = 0; s < POOL_SLOTS; ++s) {
        uint32_t *p0 = (uint32_t *)((uint8_t *)h_pool_n0 + (size_t)s * BLOCK_BYTES);
        uint32_t *p1 = (uint32_t *)((uint8_t *)h_pool_n1 + (size_t)s * BLOCK_BYTES);
        for (uint32_t k = 0; k < BLOCK_BYTES / 4; ++k) {
            uint32_t val = (s * 1315423911U) ^ (k * 2654435761U) ^ 0xA55A1234U;
            p0[k] = val;
            p1[k] = val ^ 0x11111111U;
        }
    }
    cudaHostRegister(h_pool_n0, pool_bytes, cudaHostRegisterMapped);
    cudaHostRegister(h_pool_n1, pool_bytes, cudaHostRegisterMapped);
    uint8_t *d_pool_n0 = nullptr, *d_pool_n1 = nullptr;
    cudaHostGetDevicePointer(&d_pool_n0, h_pool_n0, 0);
    cudaHostGetDevicePointer(&d_pool_n1, h_pool_n1, 0);

    cudaFuncSetAttribute(kernel_minimax_tma_1cta, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(LocalReadScratch));

    uint8_t *d_hbm_dst = nullptr;
    cudaMalloc(&d_hbm_dst, (size_t)MAX_TEST_N * BLOCK_BYTES);
    uint32_t *d_slots = nullptr;
    cudaMalloc(&d_slots, (size_t)MAX_TEST_N * sizeof(uint32_t));
    std::vector<uint32_t> h_slots(POOL_SLOTS);
    for (uint32_t i = 0; i < POOL_SLOTS; ++i) h_slots[i] = i;
    // Deterministic Fisher-Yates shuffle
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = POOL_SLOTS - 1; i > 0; --i) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint32_t j = (uint32_t)((rng * 0x2545F4914F6CDD1DULL) % (i + 1));
        std::swap(h_slots[i], h_slots[j]);
    }
    cudaMemcpy(d_slots, h_slots.data(), (size_t)MAX_TEST_N * sizeof(uint32_t), cudaMemcpyHostToDevice);
    std::vector<uint8_t> h_verify((size_t)MAX_TEST_N * BLOCK_BYTES);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    std::vector<BenchScatterRec> scatter_recs;
    const int Ns[] = {64, 256, 1024, 4096};
    struct VariantSpec { const char *name; int kind; int repeats; };
    const VariantSpec vspecs[] = {
        {"minimax_tma_1cta_1x", 0, 1},
        {"minimax_tma_1cta_3x", 0, 3},
        {"minimax_tma_1cta_5x", 0, 5},
        {"multi_cta_tma_256", 1, 1},
        {"multi_cta_tma_warp128", 2, 1},
        {"ours_uint4_smem_256", 3, 1},
        {"ours_uint4_direct_256", 4, 1},
    };

    for (int numa = 0; numa <= 1; ++numa) {
        const uint8_t *h_pool = (numa == 0) ? (const uint8_t *)h_pool_n0 : (const uint8_t *)h_pool_n1;
        const uint8_t *d_pool = (numa == 0) ? d_pool_n0 : d_pool_n1;
        for (int n : Ns) {
            for (const auto &vs : vspecs) {
                cudaMemsetAsync(d_hbm_dst, 0, (size_t)n * BLOCK_BYTES, stream);
                cudaStreamSynchronize(stream);

                auto launch = [&]() {
                    if (vs.kind == 0) {
                        kernel_minimax_tma_1cta<<<1, kFinishThreads, sizeof(LocalReadScratch), stream>>>(
                            d_pool, d_slots, (uint32_t)n, (uint32_t)vs.repeats, d_hbm_dst);
                    } else if (vs.kind == 1) {
                        kernel_multi_cta_tma_256<<<n, 256, 0, stream>>>(d_pool, d_slots, (uint32_t)n, d_hbm_dst);
                    } else if (vs.kind == 2) {
                        int g = std::min(n, 128);
                        kernel_multi_cta_tma_warp<<<g, 32, 0, stream>>>(d_pool, d_slots, (uint32_t)n, d_hbm_dst);
                    } else if (vs.kind == 3) {
                        kernel_ours_uint4_smem_256<<<n, 256, 0, stream>>>(d_pool, d_slots, (uint32_t)n, d_hbm_dst);
                    } else {
                        kernel_ours_uint4_direct_256<<<n, 256, 0, stream>>>(d_pool, d_slots, (uint32_t)n, d_hbm_dst);
                    }
                };

                launch();
                cudaError_t ce = cudaGetLastError();
                if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
                if (ce != cudaSuccess) {
                    const char *es = cudaGetErrorString(ce);
                    printf("SCATTER N=%d NUMA=%d %-24s ERROR=%s\n", n, numa, vs.name, es);
                    scatter_recs.push_back({n, numa, vs.name, false, false, es, -1.0, 0.0});
                    (void)cudaGetLastError();
                    continue;
                }

                // Bitwise verify HBM contents
                cudaMemcpy(h_verify.data(), d_hbm_dst, (size_t)n * BLOCK_BYTES, cudaMemcpyDeviceToHost);
                bool vok = true;
                for (int i = 0; i < n; ++i) {
                    const uint8_t *ref = h_pool + (size_t)h_slots[i] * BLOCK_BYTES;
                    if (memcmp(h_verify.data() + (size_t)i * BLOCK_BYTES, ref, BLOCK_BYTES) != 0) {
                        vok = false; break;
                    }
                }

                // Warmup 10 + measure 50
                for (int w = 0; w < 10; ++w) launch();
                cudaStreamSynchronize(stream);
                std::vector<double> times_us;
                times_us.reserve(50);
                for (int it = 0; it < 50; ++it) {
                    cudaEventRecord(ev0, stream);
                    launch();
                    cudaEventRecord(ev1, stream);
                    cudaEventSynchronize(ev1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev0, ev1);
                    times_us.push_back((double)ms * 1000.0);
                }
                double med_us = median_of(times_us);
                double bw = ((double)n * BLOCK_BYTES) / (med_us * 1e-6) / 1e9;
                printf("SCATTER N=%4d NUMA=%d %-24s ok=%d verify=%d med_us=%8.2f bw_gbs=%6.2f\n",
                       n, numa, vs.name, 1, vok ? 1 : 0, med_us, bw);
                scatter_recs.push_back({n, numa, vs.name, true, vok, "none", med_us, bw});
            }
        }
    }

    // ---------------- Doorbell Ping-Pong Latency (NUMA-0 GPU <-> NUMA-1 CPU) ----------------
    void *h_db_raw = nullptr;
    posix_memalign(&h_db_raw, 4096, 4096);
    first_touch_on_cpu(h_db_raw, 4096, 0, 0);
    PingPongDb *h_db = (PingPongDb *)h_db_raw;
    h_db->posted_seq = 0; h_db->ready_seq = 0; h_db->stop = 0;
    cudaHostRegister(h_db_raw, 4096, cudaHostRegisterMapped);
    PingPongDb *d_db = nullptr;
    cudaHostGetDevicePointer(&d_db, h_db_raw, 0);
    double *d_db_out = nullptr;
    cudaMalloc(&d_db_out, sizeof(double));
    pthread_t poller_th;
    pthread_create(&poller_th, nullptr, cpu_doorbell_poller, h_db_raw);
    kernel_doorbell_pingpong<<<1, 1, 0, stream>>>(d_db, 1020, d_db_out);
    cudaStreamSynchronize(stream);
    __atomic_store_n(&h_db->stop, 1U, __ATOMIC_RELEASE);
    pthread_join(poller_th, nullptr);
    double doorbell_rtt_ns = 0.0;
    cudaMemcpy(&doorbell_rtt_ns, d_db_out, sizeof(double), cudaMemcpyDeviceToHost);
    printf("DOORBELL_RTT_US=%.3f (1000 iters NUMA0-GPU <-> NUMA1-CPU)\n", doorbell_rtt_ns / 1000.0);

    // ---------------- Step 2 Part B: Intel D5-P5530 io_uring & Write Patterns ----------------
    pin_self_cpu(32);
    const uint32_t FILE_BLKS = 524288U; // 2 GiB
    int fd = open(ssd_path, O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (fd < 0) {
        fprintf(stderr, "Failed to open %s: %s\n", ssd_path, strerror(errno));
        return 1;
    }
    const size_t io_buf_bytes = 2048ULL * BLOCK_BYTES; // 8 MiB
    void *io_buf_raw = nullptr;
    posix_memalign(&io_buf_raw, BLOCK_BYTES, io_buf_bytes);
    first_touch_on_cpu(io_buf_raw, io_buf_bytes, 32, 1);
    uint8_t *io_buf = (uint8_t *)io_buf_raw;
    for (size_t i = 0; i < io_buf_bytes; i += 4) *(uint32_t *)(io_buf + i) = 0xCAFEBABEU ^ (uint32_t)i;
    for (uint32_t off_blk = 0; off_blk < FILE_BLKS; off_blk += 2048U) {
        ssize_t w = pwrite(fd, io_buf, io_buf_bytes, (off_t)off_blk * BLOCK_BYTES);
        if (w != (ssize_t)io_buf_bytes) {
            fprintf(stderr, "File fill error at blk=%u: %ld errno=%d\n", off_blk, w, errno);
            return 1;
        }
    }
    fsync(fd);

    WorkerPool pool;
    int prc = pool.init(fd, io_buf, io_buf_bytes);
    if (prc != 0) {
        fprintf(stderr, "WorkerPool init failed: %d\n", prc);
        return 1;
    }
    printf("URING_CAPS: sqpoll=%d fixed_buf=%d fixed_file=%d\n",
           pool.rings[0].sqpoll ? 1 : 0, pool.rings[0].fixed_buf ? 1 : 0, pool.rings[0].fixed_file ? 1 : 0);

    struct IoRec { const char *name; double med_us; double mbs; double kiops; };
    std::vector<IoRec> io_recs;

    const uint32_t BATCH_BLKS = 2048U; // 8 MiB per batch
    auto next_rng = [&]() -> uint32_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return (uint32_t)(rng * 0x2545F4914F6CDD1DULL);
    };

    // Reads: 1-ring 4K, 8-ring 4K, 8-ring run{2,4,8,16}
    const int runs[] = {1, 2, 4, 8, 16};
    for (int n_rings : {1, 8}) {
        for (int run_len : runs) {
            if (n_rings == 1 && run_len > 1) continue;
            uint32_t n_spans = BATCH_BLKS / (uint32_t)run_len;
            std::vector<IoSpan> spans(n_spans);
            auto fill_spans = [&]() {
                uint32_t max_lba = FILE_BLKS - (uint32_t)run_len;
                for (uint32_t i = 0; i < n_spans; ++i) {
                    spans[i] = {next_rng() % max_lba, i * (uint32_t)run_len, (uint32_t)run_len};
                }
            };
            for (int w = 0; w < 3; ++w) {
                fill_spans();
                pool.run(n_rings, spans.data(), n_spans, io_buf, false, 0U);
            }
            std::vector<double> tus;
            for (int it = 0; it < 20; ++it) {
                fill_spans();
                auto t0 = std::chrono::steady_clock::now();
                int rc = pool.run(n_rings, spans.data(), n_spans, io_buf, false, 0U);
                auto t1 = std::chrono::steady_clock::now();
                if (rc != 0) fprintf(stderr, "read err %d\n", rc);
                tus.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            double mu = median_of(tus);
            double mbs = ((double)BATCH_BLKS * BLOCK_BYTES) / (mu * 1e-6) / 1e6;
            double kiops = (double)n_spans / (mu * 1e-6) / 1e3;
            char nm[64];
            snprintf(nm, sizeof(nm), "read_%dring_%dK", n_rings, run_len * 4);
            printf("NVME_READ %-22s med_us=%8.1f bw_MBs=%7.1f span_kIOPS=%6.1f\n", nm, mu, mbs, kiops);
            io_recs.push_back({strdup(nm), mu, mbs, kiops});
        }
    }

    // Writes: 256 blocks = 1 MiB per iter, 10 iters after 2 warmup
    const uint32_t WBLKS = 256U;
    // 1. 4K random FUA (RWF_DSYNC) via pwritev2 (serial, matching single-thread queue/FUA pain) + 8-ring 4K FUA
    struct WriteCase { const char *name; int mode; };
    // mode 0: 8-ring 4K FUA (RWF_DSYNC), mode 1: 8-ring 4K non-FUA, mode 2: single-thread pwrite 4K FUA, mode 3: single-thread pwrite 4K non-FUA, mode 4: single-thread coalesced 512K (2x512K) pwrite non-FUA (our flush_writer_loop)
    WriteCase wcases[] = {
        {"write_8ring_4K_fua", 0},
        {"write_8ring_4K_nofua", 1},
        {"write_1thr_4K_fua", 2},
        {"write_1thr_4K_nofua", 3},
        {"write_1thr_512K_nofua", 4},
    };
    for (const auto &wc : wcases) {
        std::vector<double> tus;
        for (int it = -2; it < 10; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            if (wc.mode == 0 || wc.mode == 1) {
                std::vector<IoSpan> ws(WBLKS);
                for (uint32_t i = 0; i < WBLKS; ++i) ws[i] = {next_rng() % (FILE_BLKS - 1), i, 1U};
                int rc = pool.run(8, ws.data(), WBLKS, io_buf, true, (wc.mode == 0) ? (uint32_t)RWF_DSYNC : 0U);
                if (rc != 0) fprintf(stderr, "w err %d (%s)\n", rc, wc.name);
            } else if (wc.mode == 2 || wc.mode == 3) {
                for (uint32_t i = 0; i < WBLKS; ++i) {
                    off_t off = (off_t)(next_rng() % (FILE_BLKS - 1)) * BLOCK_BYTES;
                    if (wc.mode == 2) {
                        struct iovec iv{io_buf + (size_t)i * BLOCK_BYTES, BLOCK_BYTES};
                        pwritev2(fd, &iv, 1, off, RWF_DSYNC);
                    } else {
                        pwrite(fd, io_buf + (size_t)i * BLOCK_BYTES, BLOCK_BYTES, off);
                    }
                }
            } else {
                // 2 x 512 KiB coalesced writes = 256 blocks
                for (int c = 0; c < 2; ++c) {
                    off_t off = (off_t)(next_rng() % (FILE_BLKS - 128U)) * BLOCK_BYTES;
                    pwrite(fd, io_buf + (size_t)c * 128U * BLOCK_BYTES, 128ULL * BLOCK_BYTES, off);
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            if (it >= 0) tus.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        double mu = median_of(tus);
        double mbs = ((double)WBLKS * BLOCK_BYTES) / (mu * 1e-6) / 1e6;
        double kiops = ((wc.mode == 4) ? 2.0 : (double)WBLKS) / (mu * 1e-6) / 1e3;
        printf("NVME_WRITE %-22s med_us=%8.1f bw_MBs=%7.1f op_kIOPS=%6.2f\n", wc.name, mu, mbs, kiops);
        io_recs.push_back({wc.name, mu, mbs, kiops});
    }

    // Write JSON summary
    FILE *jf = fopen(out_json, "w");
    if (jf) {
        fprintf(jf, "{\n  \"hw_probe\": {\n");
        fprintf(jf, "    \"gpu_name\": \"%s\", \"cc\": \"%d.%d\",\n", prop.name, prop.major, prop.minor);
        fprintf(jf, "    \"canMapHostMemory\": %d, \"gpuDirectRDMAWritesOrdering\": %d,\n", prop.canMapHostMemory, (int)prop.gpuDirectRDMAWritesOrdering);
        fprintf(jf, "    \"managedMemory\": %d, \"unifiedAddressing\": %d, \"dma_buf_supported\": %d,\n", prop.managedMemory, prop.unifiedAddressing, dma_buf_supported);
        fprintf(jf, "    \"sync_memops\": \"%s\", \"cuIpcGetMemHandle\": \"%s\",\n", cu_err_name(sync_memops_rc), cu_err_name(ipc_rc));
        fprintf(jf, "    \"dmabuf_pcie_export\": \"%s\", \"dmabuf_default_export\": \"%s\"\n  },\n", cu_err_name(dmabuf_pcie_rc), cu_err_name(dmabuf_def_rc));
        fprintf(jf, "  \"doorbell_rtt_us\": %.3f,\n", doorbell_rtt_ns / 1000.0);
        fprintf(jf, "  \"uring_caps\": {\"sqpoll\": %d, \"fixed_buf\": %d, \"fixed_file\": %d},\n",
                pool.rings[0].sqpoll ? 1 : 0, pool.rings[0].fixed_buf ? 1 : 0, pool.rings[0].fixed_file ? 1 : 0);
        fprintf(jf, "  \"scatter_host_to_hbm\": [\n");
        for (size_t i = 0; i < scatter_recs.size(); ++i) {
            const auto &r = scatter_recs[i];
            fprintf(jf, "    {\"n\": %d, \"numa\": %d, \"variant\": \"%s\", \"ok\": %s, \"verify_ok\": %s, \"err\": \"%s\", \"median_us\": %.3f, \"bw_gbs\": %.3f}%s\n",
                    r.n, r.numa, r.variant, r.ok ? "true" : "false", r.verify_ok ? "true" : "false",
                    r.err_str, r.median_us, r.bw_gbs, (i + 1 < scatter_recs.size()) ? "," : "");
        }
        fprintf(jf, "  ],\n  \"nvme_io\": [\n");
        for (size_t i = 0; i < io_recs.size(); ++i) {
            const auto &r = io_recs[i];
            fprintf(jf, "    {\"name\": \"%s\", \"median_us\": %.3f, \"bw_MBs\": %.2f, \"kiops\": %.2f}%s\n",
                    r.name, r.med_us, r.mbs, r.kiops, (i + 1 < io_recs.size()) ? "," : "");
        }
        fprintf(jf, "  ]\n}\n");
        fclose(jf);
        printf("WROTE %s\n", out_json);
    }

    pool.destroy();
    close(fd);
    unlink(ssd_path);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    cudaFree(d_hbm_dst);
    cudaFree(d_slots);
    cudaFree(d_db_out);
    cudaHostUnregister(h_db_raw);
    free(h_db_raw);
    cudaHostUnregister(h_pool_n0);
    cudaHostUnregister(h_pool_n1);
    free(h_pool_n0);
    free(h_pool_n1);
    free(io_buf_raw);
    cuDevicePrimaryCtxRelease(cu_dev);
    return 0;
}
