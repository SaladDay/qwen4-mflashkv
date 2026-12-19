// Alternative implementation of the single-batch QSA CUDA Graph ABI.
#include "qwen_pack.cuh"
#include "qwen_pure_lru.cuh"
#include <mflashkv/cuda.hpp>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <math_constants.h>
#include <memory>
#include <vector>

namespace qwen_local {
namespace io = mflashkv::cuda;
using mflashkv::Operation;
using qplan::check;
constexpr int kPages = NUM_QSA_LAYERS * MAX_LOGICAL_BLKS;
constexpr int kChunk = 1024;
constexpr int kNgramWidth = 128, kRowsPerPage = BLOCK_BYTES / kNgramWidth;
static_assert(qplan::kLayers == NUM_QSA_LAYERS && qplan::kKeys == MAX_LOGICAL_BLKS &&
              qplan::kRows == MAX_BS && qplan::kTop == TOPK_BLKS && BLOCK_BYTES == mflashkv::kBlockBytes);

// Each QSA layer joins its writeback before the next layer reuses the batch.
struct Device {
    int mode, error, bases[MAX_BS];
    QwenBonus bonus;
    qplan::Counters stats;
    uint32_t valid[MAX_BS], resolved[MAX_BS * TOPK_BLKS], tails[MAX_BS];
    mflashkv::IoBatch batch;
    uint32_t count;
    mflashkv::IoRequest requests[qplan::kCapacity];
    mflashkv::IoStatus results[qplan::kCapacity];
    int ids[qplan::kCapacity];
    uint8_t bounce[kChunk * BLOCK_BYTES];
    float price[NUM_QSA_LAYERS];
};

// The next proposal pays for this one's excess reads. One unit is the
// mean QSA score of a row. Count only prefetch misses, before writeback.
__global__ void update_price(Device* d, int q, int bs) {
    if (d->mode != 2) return;
    const int budget = min(16 * bs, MFLASHKV_IO_DEPTH - 1);
    const float excess = (int(d->count) - budget) / float(TOPK_BLKS * bs);
    d->price[q] = fmaxf(0.0f, d->price[q] + excess);
}

__global__ void prepare_io(Device* d, int base, const int* ids, int n, uint8_t* data, int limit = INT_MAX) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i) d->count = n;
    if (i < n) {
        int id = ids ? ids[i] : i;
        if (unsigned(id) >= unsigned(limit)) {
            // This can only be a gather. Keep even failed reads within the request.
            atomicExch(&d->error, -EINVAL);
            id = 0;
        }
        d->requests[i] = {uint64_t(base + id), data + size_t(i) * BLOCK_BYTES, 0};
    }
}

// A failed fill invalidates the session's residency map. Stop the graph from
// consuming its data, and report the error when the caller synchronizes.
__global__ void complete(Device* d) {
    for (int i = threadIdx.x; i < d->count; i += blockDim.x) {
        if (d->results[i].code != mflashkv::IoCode::Success)
            atomicExch(&d->error, -EIO);
    }
    __syncthreads();
    if (!threadIdx.x) {
        d->count = 0;
        if (d->error) d->mode = 0;
    }
}

// The PLE stream borrows the same batch and 4 MiB bounce space as KV prefill.
__global__ void prepare_ngram(Device* d, const int64_t* ids, int n, int64_t rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i) d->count = n;
    if (i >= n) return;
    int64_t row = ids[i];
    if (row < 0 || row >= rows) {
        atomicExch(&d->error, -EINVAL);
        row = 0;
    }
    d->requests[i] = {uint64_t(kPages + row / kRowsPerPage), d->bounce + i * BLOCK_BYTES, 0};
}

__global__ void unpack_ngram(Device* d, const int64_t* ids, uint16_t* out) {
    __shared__ uint16_t lut[256];
    lut[threadIdx.x] = c_fp8_to_bf16_lut[threadIdx.x];
    __syncthreads();
    int i = blockIdx.x, j = threadIdx.x;
    int offset = (uint64_t(ids[i]) % kRowsPerPage) * kNgramWidth;
    if (j < kNgramWidth)
        out[i * kNgramWidth + j] = d->error ? 0 : lut[d->bounce[i * BLOCK_BYTES + offset + j]];
}

struct WriteTail {
    Device* d;
    __device__ void operator()(int q, int mode, int b, int t, int rs, int pos,
                               const uint8_t* src, uint8_t* pool) const {
        uint8_t* dst = pool + size_t(d->tails[b]) * BLOCK_BYTES;
        reinterpret_cast<uint4*>(dst)[t] = reinterpret_cast<const uint4*>(src)[t];
        if (!t && mode != 3) {
            uint64_t id = q * MAX_LOGICAL_BLKS + d->bases[rs] + pos / 4;
            d->requests[atomicAdd(&d->count, 1u)] = {id, dst, 0};
        }
    }
};

// The planner has already reserved the incoming pages. Scoring the directory
// does not touch their payloads and can run while those reads are in flight.
__global__ void mask_cold(io::LruView view, const int* bases, const int* rows,
                          const int* lengths, int stride, float* logits) {
    const int b = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= stride || j >= lengths[b] || lengths[b] <= TOPK_BLKS) return;
    const int row = rows[b];
    if (row <= 0 || row >= MAX_BS) return;
    const int base = bases[row];
    if (base < 0 || j >= MAX_LOGICAL_BLKS - base || view[base + j] < 0)
        logits[size_t(b) * stride + j] = -CUDART_INF_F;
}

// Rescore 16 logical KV pages per warp. Consult the already updated directory
// before touching compressed keys. A pending DMA transfer only writes payload KV.
__global__ void score_resident(io::LruView view,
        const int* bases, const int* rows, const int* lengths, int stride,
        const unsigned* __restrict__ q, const unsigned* __restrict__ index,
        const int* __restrict__ table, int table_width, int page_size, int pages,
        float* logits) {
    const int b = blockIdx.y, len = min(lengths[b], stride), row = rows[b];
    const int lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    int start = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 16;
    if (start >= len || len <= TOPK_BLKS) return;
    int base = row > 0 && row < MAX_BS ? bases[row] : -1;
    auto resident = [&](int j) {
        return j < len && base >= 0 && j < MAX_LOGICAL_BLKS - base && view[base + j] >= 0;
    };
    auto key = [&](int j) {
        int id = table[b * table_width + j / page_size];
        return unsigned(id) < unsigned(pages) ? id * page_size + j % page_size : -1;
    };
    int i = start + g, j = i + 8;
    bool a = resident(i), c = resident(j);
    float s0 = -CUDART_INF_F, s1 = -CUDART_INF_F;
    if (__any_sync(0xffffffff, a || c)) {
        int u = a ? key(i) : -1, v = c ? key(j) : -1;
        const unsigned* first = index + (u >= 0 ? u * 32 : 0) + t;
        const unsigned* second = index + (v >= 0 ? v * 32 : 0) + t;
        // MMA maps two rows and two adjacent query heads to each lane.
        // Qwen4 uses four real heads. The four padded heads do not enter the sum.
        const unsigned* h = q + (b * 8 + g) * 32 + t;
        float r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        #pragma unroll
        for (int part = 0; part < 32; part += 8) {
            unsigned x = u >= 0 ? first[part] : 0, y = u >= 0 ? first[part+4] : 0;
            unsigned z = v >= 0 ? second[part] : 0, w = v >= 0 ? second[part+4] : 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(r0), "+f"(r1), "+f"(r2), "+f"(r3)
                : "r"(x), "r"(z), "r"(y), "r"(w), "r"(h[part]), "r"(h[part+4]));
        }
        auto combine = [](float x, float y) {
            float partial = fmaxf(x, 0.f) + fmaxf(y, 0.f);
            return __fdividef(partial + __shfl_xor_sync(0xffffffff, partial, 1), sqrtf(128.f));
        };
        float p0 = combine(r0, r1), p1 = combine(r2, r3);
        if (u >= 0) s0 = p0;
        if (v >= 0) s1 = p1;
    }
    if (t == 0 && i < len) logits[b * stride + i] = s0;
    if (t == 0 && j < len) logits[b * stride + j] = s1;
}

__global__ void qsa_tail_and_pages(int q, int tail_base, Device* d, io::LruView view,
        int offset, const int* selected, uint8_t* pool, uint8_t* tails,
        const uint8_t* k, const uint8_t* v, const int* rows, const int* seq,
        int* pages, int* indices) {
    constexpr int width = 4 * (TOPK_BLKS + 1);
    const int b = blockIdx.x, t = threadIdx.x;
    const int row = rows[b], len = seq[b];
    const bool live = d->mode && row > 0 && row < MAX_BS && len > 0;
    const int count = live ? min(len / 4, TOPK_BLKS) : 0;
    const int tail = live ? (len - 1) % 4 + 1 : 0;
    // The fourth token completes a scored page. Only a partial page is appended.
    const int tokens = live ? count * 4 + len % 4 : 0;
    // The last column gives the length. Padding in the last tile also needs a mask.
    indices += b * (width + 1);
    for (int i = t; i < width; i += 256) indices[i] = i < tokens ? i : -1;
    if (!t) indices[width] = tokens;
    if (!live) return;
    // In the QSA view each 4-token tail is another page after the LRU pool.
    const int tail_id = row * NUM_QSA_LAYERS + q;
    pages += b * (TOPK_BLKS + 1);
    const int base = d->bases[row];
    for (int i = t; i < count; i += 256) {
        const int id = selected[b * TOPK_BLKS + i];
        const int slot = (base >= 0 && id >= 0 && id < len / 4 && id < MAX_LOGICAL_BLKS - base)
                         ? view[base + id] : -1;
        if (slot < 0) atomicExch(&d->error, -ENOENT);
        // A failed batch must never fall back to another request's slot.
        pages[i] = slot < 0 ? tail_base + tail_id : offset + slot;
    }
    if (!t) pages[count] = tail_base + tail_id;
    uint4* block = reinterpret_cast<uint4*>(tails + size_t(tail_id) * BLOCK_BYTES);
    if (t < 64) {
        auto* src = reinterpret_cast<const uint4*>((t & 32) ? v : k);
        block[(tail - 1) * 64 + t] = src[32 * b + (t & 31)];
    }
    if (tail == 4) {
        __syncthreads();
        WriteTail{d}(q, d->mode, b, t, row, len - 1, reinterpret_cast<uint8_t*>(block), pool);
    }
}

void check_io(int rc) {
    if (rc) throw rc;
}

struct Engine {
    io::IoLink link;
    qplan::Planner planner;
    cudaStream_t prefetch = nullptr;
    cudaEvent_t requests_ready = nullptr, io_done = nullptr;
    Device* d = nullptr;
    uint8_t *pool, *tail;
    bool shared_reads = false;
    int mode = 0, spill, error = 0, next = 0;
    int bases[MAX_BS], reserved[MAX_BS], lengths[MAX_BS];
    uint32_t ngram_pages = 0, loaded = 0;

    ~Engine() {
        cudaDeviceSynchronize();
        if (link.resources) {
            int rc = io::close_link(&link);
            if (rc) fprintf(stderr, "MFlashKV close_link failed: %d\n", rc);
        }
        if (prefetch) cudaStreamDestroy(prefetch);
        if (requests_ready) cudaEventDestroy(requests_ready);
        if (io_done) cudaEventDestroy(io_done);
        planner.destroy();
        cudaFree(d);
    }

    template <typename F> int run(F f) {
        if (error) return error;
        try {
            f();
            return 0;
        } catch (int rc) {
            fprintf(stderr, "MFlashKV local I/O: %d\n", rc);
            return error = rc;
        } catch (const std::exception& ex) {
            fprintf(stderr, "MFlashKV local: %s\n", ex.what());
            return error = -EIO;
        }
    }

    void init(int slots) {
        io::LocalLinkOptions opts;
        check(cudaGetDevice(&opts.gpu));
        opts.block_count = kPages + ngram_pages;
        check_io(io::open_local_link(opts, &link));
        if (link.remote.memory.buffer_kind != MFLASHKV_BUFFER_SHARED)
            throw std::runtime_error("requires a dedicated MFlashKV Shared partition");
        if (spill == 2) {
            check(cudaStreamCreateWithFlags(&prefetch, cudaStreamNonBlocking));
            check(cudaEventCreateWithFlags(&requests_ready, cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&io_done, cudaEventDisableTiming));
        }
        planner.init(slots);
        check(cudaMalloc(&d, sizeof(Device)));
        check(cudaMemset(d, 0, sizeof(Device)));
        mflashkv::IoBatch batch{link.device, {d->requests, &d->count, qplan::kCapacity}, d->results};
        check(cudaMemcpy(&d->batch, &batch, sizeof(batch), cudaMemcpyHostToDevice));
        reset();
    }

    void reset() {
        next = 0;
        std::fill_n(bases, MAX_BS, -1);
        std::fill_n(lengths, MAX_BS, 0);
        check(cudaMemset(&d->stats, 0, sizeof(d->stats)));
        check(cudaMemset(d->price, 0, sizeof(d->price)));
    }

    void set_mode(int value) {
        mode = value;
        check(cudaMemcpy(&d->mode, &mode, sizeof(mode), cudaMemcpyHostToDevice));
    }

    void submit(Operation op, cudaStream_t stream) {
        check_io(io::submit_batches(&d->batch, 1, stream, op));
    }

    void finish(cudaStream_t stream) {
        check_io(io::finish_batches(&d->batch, 1, stream, io::ReadPolicy::Pipelined));
        complete<<<1, 512, 0, stream>>>(d);
        check(cudaGetLastError());
    }

    void post(Operation op, cudaStream_t producer) {
        if (!prefetch) return submit(op, producer);
        check(cudaEventRecord(requests_ready, producer));
        check(cudaStreamWaitEvent(prefetch, requests_ready));
        submit(op, prefetch);
        finish(prefetch);
        check(cudaEventRecord(io_done, prefetch));
    }

    void wait(cudaStream_t consumer) {
        if (prefetch) check(cudaStreamWaitEvent(consumer, io_done));
        else finish(consumer);
    }

    void sync() {
        int rc;
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(&rc, &d->error, sizeof(rc), cudaMemcpyDeviceToHost));
        check_io(rc);
    }

    // Contiguous or gathered transfers outside decode. GPU prefill and cache
    // seeding use their final GPU addresses. Only host reads need a bounce.
    void transfer(Operation op, int base, const int* ids, int n, uint8_t* gpu, uint8_t* host) {
        for (int i = 0; i < n; ) {
            int count = std::min(n - i, gpu ? qplan::kCapacity : kChunk);
            size_t bytes = size_t(count) * BLOCK_BYTES, offset = size_t(i) * BLOCK_BYTES;
            auto* data = gpu ? gpu + offset : d->bounce;
            if (ids) check(cudaMemcpy(d->ids, ids + i, count * sizeof(int), cudaMemcpyHostToDevice));
            if (!gpu && op == Operation::Write)
                check(cudaMemcpy(data, host + offset, bytes, cudaMemcpyHostToDevice));
            prepare_io<<<(count + 255) / 256, 256>>>(d, base + (ids ? 0 : i), ids ? d->ids : nullptr,
                                                   count, data);
            submit(op, nullptr);
            finish(nullptr);
            if (!gpu && op == Operation::Read)
                check(cudaMemcpy(host + offset, data, bytes, cudaMemcpyDeviceToHost));
            i += count;
        }
        sync();
    }

    int address(int rs, int q, uint32_t start, uint32_t count, const int* ids = nullptr) {
        if (rs <= 0 || rs >= MAX_BS || bases[rs] < 0 || q < 0 || q >= NUM_QSA_LAYERS)
            throw -EINVAL;
        if (uint64_t(start) + count > unsigned(reserved[rs]) && !ids) throw -ENOSPC;
        if (ids) for (uint32_t i = 0; i < count; ++i)
            if (unsigned(ids[i]) >= unsigned(reserved[rs])) throw -EINVAL;
        return q * MAX_LOGICAL_BLKS + bases[rs] + start;
    }

    void load_pages(int q, const std::vector<int>& keys) {
        planner.seed(q, keys.data(), keys.size());
        transfer(Operation::Read, q * MAX_LOGICAL_BLKS, keys.data(), keys.size(),
                 pool + size_t(q) * planner.slots * BLOCK_BYTES, nullptr);
    }

    void prepare(const int* rows, int bs, int reserve, bool force) {
        int total = 0;
        for (int b = 0; b < bs; ++b) {
            address(rows[b], 0, 0, 0);
            total += lengths[rows[b]];
        }
        const int slots = planner.slots;
        const bool fits = !force && total + bs * reserve <= slots;
        std::vector<int> keys;
        // Same initial sink / recent / strided sample as CLOCK. Every slot
        // becomes ordinary LRU storage immediately after initialization.
        for (int b = 0; b < bs; ++b) {
            int rs = rows[b], n = lengths[rs], base = bases[rs];
            int quota = fits ? n : std::min(n, (slots - 64) / bs);
            int front = std::min(quota, std::clamp(quota / 8, 16, 64));
            int recent = std::min((quota - front) * 3 / 5, bs == 1 ? 16384 : 4096);
            int middle = quota - front - recent;
            for (int i = 0; i < front; ++i) keys.push_back(base + i);
            for (int i = n - recent; i < n; ++i) keys.push_back(base + i);
            for (int i = 0; i < middle; ++i)
                keys.push_back(base + front + int(int64_t(i) * (n - recent - front) / middle));
        }
        check(cudaMemcpy(d->bases, bases, sizeof(bases), cudaMemcpyHostToDevice));
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) load_pages(q, keys);
        set_mode(fits ? 3 : spill);
    }

    void load_warm(const int* rows, int bs, int quota, const int* bids) {
        if (!rows || !bids || bs <= 0 || bs > LOCAL_MAX_BATCH || quota <= 0 || quota > planner.slots / bs)
            throw -EINVAL;
        for (int b = 0; b < bs; ++b) address(rows[b], 0, 0, 0);
        const int count = bs * quota;
        std::vector<int> keys;
        keys.reserve(count);
        check(cudaMemcpy(d->bases, bases, sizeof(bases), cudaMemcpyHostToDevice));
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            // Compact empty ranks without changing the interleaved LRU order.
            keys.clear();
            for (int i = 0; i < count; ++i) {
                int bid = bids[size_t(q) * count + i], rs = rows[i % bs];
                if (bid == -1) continue;
                if (unsigned(bid) >= unsigned(lengths[rs])) throw -EINVAL;
                keys.push_back(bases[rs] + bid);
            }
            load_pages(q, keys);
        }
        set_mode(spill);
    }
};

template <class Consume>
void consume_read(Engine* e, cudaStream_t st, Consume consume) {
    e->run([&] {
        e->wait(st);
        consume(e->d);
        e->post(Operation::Write, st);
        if (!e->prefetch) e->wait(st);
    });
}

} // namespace qwen_local

using namespace qwen_local;

extern "C" {
int mflash_cg_uses_local() { return 1; }
int mflash_cg_local_blocks() { return kPages; }
int mflash_cg_local_max_batch() { return LOCAL_MAX_BATCH; }

int mflash_cg_set_fp8_lut(const uint16_t* lut) {
    return cudaMemcpyToSymbol(c_fp8_to_bf16_lut, lut, 256 * sizeof(uint16_t));
}

Engine* mflash_cg_create(const char*, uint64_t blocks, uint8_t* pool, uint32_t slots,
                         uint8_t* tail, int lookahead) {
    if (blocks < kPages || blocks > INT32_MAX || slots / NUM_QSA_LAYERS < 64) return nullptr;
    auto e = std::make_unique<Engine>();
    e->ngram_pages = blocks - kPages;
    e->pool = pool;
    e->tail = tail;
    e->spill = lookahead ? 2 : 1;
    if (e->run([&] { e->init(slots / NUM_QSA_LAYERS); })) return nullptr;
    return e.release();
}

void mflash_cg_destroy(Engine* e) { delete e; }
int mflash_cg_error(Engine* e) { return e->run([&] { e->sync(); }); }
void mflash_cg_drain_flushes(Engine* e) { mflash_cg_error(e); }
void mflash_cg_set_mode(Engine* e, int mode) { e->run([&] { e->set_mode(mode); }); }
void mflash_cg_enable_shared_reads(Engine* e) { e->shared_reads = true; }
void mflash_cg_set_residency_bonus(Engine* e, float bonus) {
    e->run([&] { check(cudaMemcpy(&e->d->bonus.scale, &bonus, sizeof(bonus), cudaMemcpyHostToDevice)); });
}
void mflash_cg_reset_all(Engine* e) { e->run([&] { e->sync(); e->reset(); }); }
void mflash_cg_reset_stats(Engine* e) {
    e->run([&] { check(cudaMemset(&e->d->stats, 0, sizeof(qplan::Counters))); });
}

void mflash_cg_get_stats(Engine* e, uint64_t* out, double* bg) {
    qplan::Counters s{};
    e->run([&] {
        e->sync();
        check(cudaMemcpy(&s, &e->d->stats, sizeof(s), cudaMemcpyDeviceToHost));
    });
    out[0] = s.lookups; out[1] = s.hits; out[2] = s.misses;
    out[3] = s.evictions; out[4] = e->mode == 3 ? 0 : s.flushes;
    out[5] = 0; // no CPU ready-flag wait
    out[6] = uint64_t(e->error != 0) << 32;
    out[7] = (uint64_t(e->mode) << 32) | uint32_t(s.misses);
    std::fill_n(bg, 3, 0.0);
}

void mflash_cg_register_request(Engine* e, int rs, uint32_t, int tokens) {
    e->run([&] {
        if (rs <= 0 || rs >= MAX_BS || tokens < 0) throw -EINVAL;
        int reserve = (int64_t(tokens) + 3) / 4 + 64;
        if (e->next + reserve > MAX_LOGICAL_BLKS) throw -ENOSPC;
        e->bases[rs] = e->next;
        e->reserved[rs] = reserve;
        e->lengths[rs] = 0;
        e->next += reserve;
    });
}

int mflash_cg_write_prefill_blocks(Engine* e, int rs, uint32_t, int q, uint32_t start,
                                   uint32_t count, uint8_t* host, uint8_t* gpu) {
    return e->run([&] {
        int base = e->address(rs, q, start, count);
        e->transfer(Operation::Write, base, nullptr, count, gpu, host);
        e->lengths[rs] = std::max(e->lengths[rs], int(start + count));
    });
}

int mflash_cg_read_selected_prefill_blocks(Engine* e, int rs, int q, const int* ids,
                                           uint32_t count, uint8_t* host) {
    return e->run([&] {
        int base = e->address(rs, q, 0, count, ids);
        e->transfer(Operation::Read, base, ids, count, nullptr, host);
    });
}

int mflash_cg_read_prefill_blocks(Engine* e, int rs, int q, uint32_t count, uint8_t* host) {
    return mflash_cg_read_selected_prefill_blocks(e, rs, q, nullptr, count, host);
}

int mflash_cg_read_prefill_to_gpu(Engine* e, int rs, int q, const int* ids,
                                 uint32_t count, uint8_t* dst) {
    return e->run([&] {
        if (!dst || !ids) throw -EINVAL;
        int base = e->address(rs, q, 0, count, ids);
        e->transfer(Operation::Read, base, ids, count, dst, nullptr);
    });
}

// One serialized stream owns the link until the last prefill write completes.
// Page IDs stay on the GPU. Contiguous writes and gathered reads use the same batch.
int mflash_cg_post_prefill(Engine* e, int rs, int q, int start, int n, const int* ids,
                           uint8_t* data, cudaStream_t stream) {
    return e->run([&] {
        if (!data || !stream || n <= 0 || start < 0) throw -EINVAL;
        int base = e->address(rs, q, start, n);
        int limit = e->lengths[rs];
        if (ids && (start || n > limit)) throw -EINVAL;
        for (int i = 0; i < n; i += qplan::kCapacity) {
            int count = std::min(n - i, qplan::kCapacity);
            prepare_io<<<(count + 255) / 256, 256, 0, stream>>>(
                e->d, base + (ids ? 0 : i), ids ? ids + i : nullptr, count,
                data + size_t(i) * BLOCK_BYTES, ids ? limit : count);
            check(cudaGetLastError());
            e->submit(ids ? Operation::Read : Operation::Write, stream);
            e->finish(stream);
        }
        if (!ids) e->lengths[rs] = std::max(limit, start + n);
    });
}

int mflash_cg_write_ngram(Engine* e, uint8_t* data, uint32_t pages) {
    return e->run([&] {
        if (!data || pages > e->ngram_pages - e->loaded) throw -EINVAL;
        e->transfer(Operation::Write, kPages + e->loaded, nullptr, pages, nullptr, data);
        e->loaded += pages;
    });
}

int mflash_cg_read_ngram(Engine* e, const int64_t* ids, uint16_t* out, uint32_t count, cudaStream_t st) {
    return e->run([&] {
        if (!ids || !out || !e->ngram_pages || e->loaded != e->ngram_pages) throw -EINVAL;
        while (count) {
            unsigned n = std::min(count, unsigned(kChunk));
            prepare_ngram<<<(n + 255) / 256, 256, 0, st>>>(e->d, ids, n, int64_t(e->loaded) * kRowsPerPage);
            check(cudaGetLastError());
            e->submit(Operation::Read, st);
            e->finish(st);
            unpack_ngram<<<n, 256, 0, st>>>(e->d, ids, out);
            check(cudaGetLastError());
            count -= n;
            ids += n;
            out += n * kNgramWidth;
        }
    });
}

int mflash_cg_prepare_decode(Engine* e, const int* rows, int bs, int reserve, int force) {
    int rc = e->run([&] { e->prepare(rows, bs, reserve, force); });
    return rc ? rc : e->mode;
}

int mflash_cg_load_warm(Engine* e, const int* rows, int bs, int quota, const int* bids) {
    int rc = e->run([&] { e->load_warm(rows, bs, quota, bids); });
    return rc ? rc : e->mode;
}

void mflash_cg_apply_residency_bonus(Engine* e, int q, int bs, int stride, float* logits,
                                     const int* lengths, const int* rows, float, cudaStream_t st) {
    apply_residency(q, bs, stride, &e->d->bonus, &e->d->mode,
        io::lru_view(e->planner.layers[q]), e->d->bases, rows, lengths, logits, st,
        e->shared_reads ? e->d->price : nullptr);
}

void mflash_cg_post_prefetch(Engine* e, int q, int required_mode, int bs, int stride,
                             const int* ids, const int* rows, const int* seq, cudaStream_t st) {
    if (required_mode != e->spill) return;
    e->run([&] {
        auto* d = e->d;
        e->planner.plan(q, bs, stride, ids, rows, seq, &d->mode, d->bases, e->pool, d->requests,
                        &d->count, d->valid, d->resolved, d->tails, &d->stats, st);
        if (e->shared_reads) update_price<<<1, 1, 0, st>>>(d, q, bs);
        e->post(Operation::Read, st);
    });
}

void mflash_cg_wait_writeback(Engine* e, cudaStream_t st) {
    if (e->prefetch) e->run([&] { e->wait(st); });
}

void mflash_cg_finish_and_pack(Engine* e, int q, int bs, int stride, const uint8_t* k, const uint8_t* v,
                               const int* rows, const int* seq, uint16_t* pk, uint16_t* pv, int* valid,
                               cudaStream_t st) {
    consume_read(e, st, [&](Device* d) {
        mflash_pack_trtllm_kv_kernel<<<dim3(bs, TOPK_BLKS + 1), 256, 0, st>>>(
            q, stride, &d->mode, WriteTail{d}, d->valid, d->resolved, e->pool, e->tail,
            k, v, rows, seq, pk, pv, valid);
    });
    // The standalone BF16 entry point captures one layer without a model hook.
    mflash_cg_wait_writeback(e, st);
}

void mflash_cg_score_resident(Engine* e, int layer, int batch, int stride,
        const unsigned* q, const unsigned* index, const int* table, int table_width,
        int page_size, int pages, const int* lengths, const int* rows, float* logits, cudaStream_t stream) {
    score_resident<<<dim3((stride + 63) / 64, batch), 128, 0, stream>>>(
        io::lru_view(e->planner.layers[layer]), e->d->bases, rows, lengths, stride,
        q, index, table, table_width, page_size, pages, logits);
}

void mflash_cg_mask_cold(Engine* e, int q, int bs, int stride, float* logits,
                         const int* lengths, const int* rows, cudaStream_t st) {
    mask_cold<<<dim3((stride + 255) / 256, bs), 256, 0, st>>>(
        io::lru_view(e->planner.layers[q]), e->d->bases, rows, lengths, stride, logits);
}

void mflash_cg_finish_selected_qsa(Engine* e, int q, int bs, int slots, const uint8_t* k, const uint8_t* v,
        const int* rows, const int* seq, const int* selected, int* pages, int* indices, cudaStream_t st) {
    consume_read(e, st, [&](Device* d) {
        qsa_tail_and_pages<<<bs, 256, 0, st>>>(
            q, slots, d, io::lru_view(e->planner.layers[q]), q * e->planner.slots, selected, e->pool, e->tail,
            k, v, rows, seq, pages, indices);
    });
}
} // extern "C"
