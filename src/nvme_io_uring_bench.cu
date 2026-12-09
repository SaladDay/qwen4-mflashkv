#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <random>
#include <vector>

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}
static int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete,
                              unsigned flags, sigset_t *sig) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags,
                        sig, _NSIG / 8);
}
static int sys_io_uring_register(int fd, unsigned opcode, void *arg,
                                 unsigned nr_args) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

struct UringCtx {
    int ring_fd = -1;
    uint8_t *sq_ptr = nullptr;
    uint8_t *cq_ptr = nullptr;
    size_t sq_sz = 0;
    size_t cq_sz = 0;
    struct io_uring_sqe *sqes = nullptr;
    size_t sqes_sz = 0;

    uint32_t *sq_head = nullptr;
    uint32_t *sq_tail = nullptr;
    uint32_t *sq_mask = nullptr;
    uint32_t *sq_array = nullptr;

    uint32_t *cq_head = nullptr;
    uint32_t *cq_tail = nullptr;
    uint32_t *cq_mask = nullptr;
    struct io_uring_cqe *cqes = nullptr;

    uint32_t sq_entries = 0;
    bool fixed_buf = false;

    int init(unsigned entries, void *reg_buf, size_t reg_bytes) {
        struct io_uring_params p{};
        ring_fd = sys_io_uring_setup(entries, &p);
        if (ring_fd < 0) {
            perror("io_uring_setup");
            return -errno;
        }
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz > sq_sz) sq_sz = cq_sz;
            cq_sz = sq_sz;
        }
        sq_ptr = (uint8_t *)mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE,
                                 MAP_SHARED | MAP_POPULATE, ring_fd,
                                 IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            perror("mmap sq");
            return -errno;
        }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = (uint8_t *)mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE,
                                     MAP_SHARED | MAP_POPULATE, ring_fd,
                                     IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                perror("mmap cq");
                return -errno;
            }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = (struct io_uring_sqe *)mmap(nullptr, sqes_sz,
                                           PROT_READ | PROT_WRITE,
                                           MAP_SHARED | MAP_POPULATE, ring_fd,
                                           IORING_OFF_SQES);
        if (sqes == MAP_FAILED) {
            perror("mmap sqes");
            return -errno;
        }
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
            int rc = sys_io_uring_register(ring_fd, IORING_REGISTER_BUFFERS,
                                           &iov, 1);
            if (rc < 0) {
                fprintf(stderr, "warn: IORING_REGISTER_BUFFERS failed: %s\n",
                        strerror(errno));
                fixed_buf = false;
            } else {
                fixed_buf = true;
            }
        }
        return 0;
    }

    int submit_reads(int fd, const uint64_t *block_ids, uint8_t *buf_base,
                     uint32_t count) {
        uint32_t tail = *sq_tail;
        uint32_t mask = *sq_mask;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t idx = tail & mask;
            struct io_uring_sqe *sqe = &sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = fixed_buf ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe->fd = fd;
            sqe->off = block_ids[i] * 4096ULL;
            sqe->addr = (uint64_t)(buf_base + (size_t)i * 4096ULL);
            sqe->len = 4096U;
            sqe->buf_index = 0;
            sqe->user_data = block_ids[i];
            sq_array[idx] = idx;
            tail++;
        }
        __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
        int ret = sys_io_uring_enter(ring_fd, count, 0, 0, nullptr);
        if (ret < 0) {
            perror("io_uring_enter submit");
            return -errno;
        }
        return ret;
    }

    int finish_reads(uint32_t count, int *bad_res) {
        uint32_t done = 0;
        *bad_res = 0;
        while (done < count) {
            uint32_t head = *cq_head;
            uint32_t tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            uint32_t avail = tail - head;
            if (avail == 0) {
                int ret = sys_io_uring_enter(ring_fd, 0, count - done,
                                             IORING_ENTER_GETEVENTS, nullptr);
                if (ret < 0 && errno != EINTR) {
                    perror("io_uring_enter getevents");
                    return -errno;
                }
                continue;
            }
            uint32_t mask = *cq_mask;
            while (head != tail) {
                struct io_uring_cqe *cqe = &cqes[head & mask];
                if (cqe->res != 4096) {
                    (*bad_res)++;
                }
                head++;
                done++;
            }
            __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
        }
        return 0;
    }
};

__global__ void scatter_4k_blocks_kernel(const uint64_t *__restrict__ src,
                                         uint64_t *__restrict__ hbm_pool,
                                         const uint32_t *__restrict__ dst_slots,
                                         uint32_t count) {
    uint32_t blk = blockIdx.x;
    if (blk >= count) return;
    uint32_t slot = dst_slots[blk];
    const uint64_t *s = src + (size_t)blk * 512ULL;
    uint64_t *d = hbm_pool + (size_t)slot * 512ULL;
    for (uint32_t tid = threadIdx.x; tid < 512; tid += blockDim.x) {
        d[tid] = s[tid];
    }
}

__global__ void busy_compute_kernel(float *buf, uint32_t n, uint64_t target_cycles) {
    uint64_t start = clock64();
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (idx < n) ? buf[idx] : 1.0f;
    while (clock64() - start < target_cycles) {
        v = v * 1.00001f + 0.0001f;
    }
    if (idx < n && v > 1e30f) buf[idx] = v;
}

__global__ void verify_blocks_kernel(const uint64_t *__restrict__ hbm_pool,
                                     const uint32_t *__restrict__ dst_slots,
                                     const uint64_t *__restrict__ block_ids,
                                     uint32_t count,
                                     uint32_t *__restrict__ err_cnt) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t slot = dst_slots[i];
    uint64_t expected = block_ids[i] ^ 0x9e3779b97f4a7c15ULL;
    uint64_t v0 = hbm_pool[(size_t)slot * 512ULL];
    uint64_t v511 = hbm_pool[(size_t)slot * 512ULL + 511ULL];
    if (v0 != expected || v511 != expected) {
        atomicAdd(err_cnt, 1U);
    }
}

static void print_percentiles(const char *label, std::vector<double> &us,
                              uint32_t batch) {
    std::sort(us.begin(), us.end());
    auto pct = [&](double p) {
        size_t idx = (size_t)(p * (us.size() - 1));
        return us[idx];
    };
    double p50 = pct(0.50);
    double p90 = pct(0.90);
    double p99 = pct(0.99);
    double kiops = (batch / (p50 / 1e6)) / 1e3;
    double gbps = (batch * 4096.0 / (p50 / 1e6)) / 1e9;
    printf("%-22s B=%4u | P50=%8.1f us P90=%8.1f us P99=%8.1f us | %7.1f kIOPS (%5.2f GB/s)\n",
           label, batch, p50, p90, p99, kiops, gbps);
}

int main(int argc, char **argv) {
    const char *path = getenv("MFLASHKV_NVME_TEST_FILE");
    if (!path || !path[0]) path = "/tmp/qwen4_mflashkv_nvme_bench.bin";
    size_t file_gib = 8;
    if (argc > 1) path = argv[1];
    if (argc > 2) file_gib = (size_t)atoi(argv[2]);

    uint64_t num_blocks = (file_gib * 1024ULL * 1024ULL * 1024ULL) / 4096ULL;
    printf("NVMe file: %s (%zu GiB = %llu blocks of 4 KiB)\n",
           path, file_gib, (unsigned long long)num_blocks);

    struct stat st{};
    bool need_init = (stat(path, &st) != 0) ||
                     ((uint64_t)st.st_size < num_blocks * 4096ULL);
    if (need_init) {
        printf("Initializing backing file (%zu GiB) via O_DIRECT...\n", file_gib);
        int wfd = open(path, O_WRONLY | O_CREAT | O_DIRECT | O_TRUNC, 0644);
        if (wfd < 0) {
            perror("open write O_DIRECT");
            return 1;
        }
        const uint32_t chunk_blocks = 1024;
        uint64_t *wbuf = nullptr;
        if (posix_memalign((void **)&wbuf, 4096, chunk_blocks * 4096ULL) != 0) {
            perror("posix_memalign wbuf");
            return 1;
        }
        for (uint64_t b = 0; b < num_blocks; b += chunk_blocks) {
            uint32_t n = (uint32_t)std::min<uint64_t>(chunk_blocks, num_blocks - b);
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t val = (b + i) ^ 0x9e3779b97f4a7c15ULL;
                wbuf[(size_t)i * 512ULL] = val;
                wbuf[(size_t)i * 512ULL + 511ULL] = val;
            }
            ssize_t wr = write(wfd, wbuf, (size_t)n * 4096ULL);
            if (wr != (ssize_t)(n * 4096ULL)) {
                perror("write O_DIRECT");
                return 1;
            }
        }
        fsync(wfd);
        close(wfd);
        free(wbuf);
        printf("Initialization done.\n");
    }

    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) {
        perror("open read O_DIRECT");
        return 1;
    }

    const uint32_t max_batch = 1024;
    uint8_t *h_staging = nullptr;
    if (posix_memalign((void **)&h_staging, 4096, max_batch * 4096ULL) != 0) {
        perror("posix_memalign h_staging");
        return 1;
    }
    memset(h_staging, 0, max_batch * 4096ULL);

    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, clockRate=%d kHz)\n",
           prop.name, prop.major, prop.minor, prop.clockRate);

    CHECK_CUDA(cudaHostRegister(h_staging, max_batch * 4096ULL,
                                cudaHostRegisterDefault));

    const uint32_t hbm_slots = 262144;
    uint64_t *d_hbm_pool = nullptr;
    uint64_t *d_staging = nullptr;
    uint32_t *d_dst_slots = nullptr;
    uint64_t *d_blk_ids = nullptr;
    uint32_t *d_err = nullptr;
    float *d_compute = nullptr;
    CHECK_CUDA(cudaMalloc(&d_hbm_pool, (size_t)hbm_slots * 4096ULL));
    CHECK_CUDA(cudaMalloc(&d_staging, (size_t)max_batch * 4096ULL));
    CHECK_CUDA(cudaMalloc(&d_dst_slots, max_batch * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_blk_ids, max_batch * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_err, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_compute, 1024 * 256 * sizeof(float)));

    cudaStream_t compute_stream, copy_stream;
    CHECK_CUDA(cudaStreamCreate(&compute_stream));
    CHECK_CUDA(cudaStreamCreate(&copy_stream));

    UringCtx ring;
    if (ring.init(2048, h_staging, max_batch * 4096ULL) < 0) {
        return 1;
    }
    printf("io_uring ready (sq_entries=%u, fixed_buf=%d)\n\n",
           ring.sq_entries, (int)ring.fixed_buf);

    std::mt19937_64 rng(42);
    std::vector<uint64_t> req_blocks(max_batch);
    std::vector<uint32_t> dst_slots(max_batch);

    uint32_t batches[] = {1, 8, 16, 32, 64, 128, 256, 512, 1024};
    printf("=== Part 1: Raw io_uring O_DIRECT 4 KiB Random Reads ===\n");
    for (uint32_t B : batches) {
        int iters = (B <= 64) ? 400 : 200;
        std::vector<double> lat_us;
        lat_us.reserve(iters);
        for (int it = -20; it < iters; ++it) {
            for (uint32_t i = 0; i < B; ++i) {
                req_blocks[i] = rng() % num_blocks;
            }
            uint64_t t0 = now_ns();
            int rc = ring.submit_reads(fd, req_blocks.data(), h_staging, B);
            if (rc != (int)B) {
                fprintf(stderr, "submit rc=%d != %u\n", rc, B);
                return 1;
            }
            int bad = 0;
            ring.finish_reads(B, &bad);
            uint64_t t1 = now_ns();
            if (bad) {
                fprintf(stderr, "bad CQE count=%d\n", bad);
                return 1;
            }
            if (it >= 0) lat_us.push_back((t1 - t0) / 1000.0);
        }
        print_percentiles("io_uring O_DIRECT", lat_us, B);
    }

    printf("\n=== Part 2: Overlapped Split Submit + Compute Window + Finish + H2D ===\n");
    uint64_t gpu_hz = (uint64_t)prop.clockRate * 1000ULL;
    // Warm up CUDA context/PTX before calibrating busy loop cycles
    busy_compute_kernel<<<32, 256, 0, compute_stream>>>(d_compute, 8192, 100000ULL);
    CHECK_CUDA(cudaStreamSynchronize(compute_stream));

    uint64_t calib_cycles = gpu_hz / 1000ULL; // ~1 ms nominal
    uint64_t t_c0 = now_ns();
    for (int r = 0; r < 5; ++r) {
        busy_compute_kernel<<<32, 256, 0, compute_stream>>>(d_compute, 8192, calib_cycles);
    }
    CHECK_CUDA(cudaStreamSynchronize(compute_stream));
    uint64_t t_c1 = now_ns();
    double ms_per_calib = (t_c1 - t_c0) / 5e6;
    printf("Compute calibration (warm): calib_cycles took %.3f ms\n", ms_per_calib);

    uint32_t ov_batches[] = {16, 64, 128, 256};
    uint32_t win_us_list[] = {0, 200, 500, 1000, 1500};
    for (uint32_t B : ov_batches) {
        for (uint32_t win_us : win_us_list) {
            int iters = 100;
            std::vector<double> submit_us, finish_h2d_us, total_exposed_us, total_step_us;
            uint64_t cycles = (uint64_t)((win_us / 1000.0) * calib_cycles /
                                         std::max(0.05, ms_per_calib));
            for (int it = -10; it < iters; ++it) {
                for (uint32_t i = 0; i < B; ++i) {
                    req_blocks[i] = rng() % num_blocks;
                    dst_slots[i] = (uint32_t)(rng() % hbm_slots);
                }
                CHECK_CUDA(cudaMemcpyAsync(d_dst_slots, dst_slots.data(),
                                           B * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, copy_stream));
                CHECK_CUDA(cudaMemcpyAsync(d_blk_ids, req_blocks.data(),
                                           B * sizeof(uint64_t),
                                           cudaMemcpyHostToDevice, copy_stream));
                CHECK_CUDA(cudaStreamSynchronize(copy_stream));

                uint64_t ts0 = now_ns();
                if (win_us > 0) {
                    busy_compute_kernel<<<32, 256, 0, compute_stream>>>(
                        d_compute, 8192, cycles);
                }
                uint64_t ts1 = now_ns();
                ring.submit_reads(fd, req_blocks.data(), h_staging, B);
                uint64_t ts2 = now_ns();

                if (win_us > 0) {
                    CHECK_CUDA(cudaStreamSynchronize(compute_stream));
                }
                uint64_t tf0 = now_ns();
                int bad = 0;
                ring.finish_reads(B, &bad);
                CHECK_CUDA(cudaMemcpyAsync(d_staging, h_staging,
                                           (size_t)B * 4096ULL,
                                           cudaMemcpyHostToDevice, copy_stream));
                scatter_4k_blocks_kernel<<<B, 256, 0, copy_stream>>>(
                    d_staging, d_hbm_pool, d_dst_slots, B);
                CHECK_CUDA(cudaStreamSynchronize(copy_stream));
                uint64_t tf1 = now_ns();

                if (it == 0) {
                    CHECK_CUDA(cudaMemset(d_err, 0, sizeof(uint32_t)));
                    verify_blocks_kernel<<<(B + 255) / 256, 256, 0, copy_stream>>>(
                        d_hbm_pool, d_dst_slots, d_blk_ids, B, d_err);
                    uint32_t err = 0;
                    CHECK_CUDA(cudaMemcpy(&err, d_err, sizeof(uint32_t),
                                          cudaMemcpyDeviceToHost));
                    if (err != 0) {
                        fprintf(stderr, "DATA CORRUPTION! err=%u\n", err);
                        return 1;
                    }
                }
                if (it >= 0) {
                    submit_us.push_back((ts2 - ts1) / 1000.0);
                    finish_h2d_us.push_back((tf1 - tf0) / 1000.0);
                    total_exposed_us.push_back(((ts2 - ts1) + (tf1 - tf0)) / 1000.0);
                    total_step_us.push_back((tf1 - ts0) / 1000.0);
                }
            }
            std::sort(submit_us.begin(), submit_us.end());
            std::sort(finish_h2d_us.begin(), finish_h2d_us.end());
            std::sort(total_exposed_us.begin(), total_exposed_us.end());
            std::sort(total_step_us.begin(), total_step_us.end());
            printf("B=%3u win=%4u us | step_P50=%6.1f us | submit_P50=%5.1f us | finish+H2D_P50=%6.1f us P99=%6.1f us | exposed_P50=%6.1f us\n",
                   B, win_us,
                   total_step_us[total_step_us.size() / 2],
                   submit_us[submit_us.size() / 2],
                   finish_h2d_us[finish_h2d_us.size() / 2],
                   finish_h2d_us[(size_t)(0.99 * (finish_h2d_us.size() - 1))],
                   total_exposed_us[total_exposed_us.size() / 2]);
        }
    }

    CHECK_CUDA(cudaHostUnregister(h_staging));
    free(h_staging);
    close(fd);
    return 0;
}
