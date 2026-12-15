#pragma once

#include "qwen_pack.cuh"
#include <mflashkv/batch.hpp>
#include <mflashkv/lru/cuda.hpp>

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace qplan {
namespace lru = mflashkv::cuda;

constexpr int kLayers = 10, kKeys = MAX_LOGICAL_BLKS, kRows = MAX_BS, kTop = 512;
constexpr int kCapacity = kRows * (kTop + 1);
constexpr unsigned kFullWarp = 0xffffffffu;

struct Counters {
    unsigned long long lookups, hits, misses, evictions, flushes;
};

// One plan at a time on the local link. All keys are relative to their layer.
struct Work {
    int count, row_size[kRows];
    int keys[kCapacity], slots[kCapacity], evicted[kCapacity];
    bool miss[kCapacity];
    int refs[kRows][kTop];
};

inline void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

// A request owns a disjoint logical range. Within a row repeated TopK IDs
// share one LRU access, but retain every reference in the packer's output.
__global__ void resolve(Work* w, int stride, const int* bids, const int* req, const int* seq,
                        const int* mode, const int* bases, uint32_t* read_count,
                        uint32_t* valid, uint32_t* tail_slots) {
    __shared__ int hash[2 * kTop], first[2 * kTop];
    __shared__ unsigned prefix[kTop / 32];
    const int row = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r = *mode ? req[row] : 0;
    const int len = r > 0 && r < kRows ? seq[row] : 0;
    const bool tail = len > 0 && len % 4 == 0;
    const int base = len > 0 ? bases[r] : 0;
    const int bid = len > 4 && t < stride ? bids[row * stride + t] : -1;
    const bool live = bid >= 0 && bid < (len - 1) / 4;
    hash[t] = hash[kTop + t] = -1;
    first[t] = first[kTop + t] = kTop;
    __syncthreads();
    int cell = (unsigned(bid) * 2654435769u) >> 22;
    if (live) {
        for (;;) {
            int old = atomicCAS(&hash[cell], -1, bid);
            if (old == -1 || old == bid) break;
            cell = (cell + 1) & (2 * kTop - 1);
        }
        atomicMin(&first[cell], t);
    }
    __syncthreads();
    const bool unique = live && first[cell] == t;
    // Scan the output references and unique keys together, one 16-bit count each.
    unsigned refs = __ballot_sync(kFullWarp, live), keys = __ballot_sync(kFullWarp, unique);
    if (!lane) prefix[warp] = (__popc(refs) << 16) + __popc(keys);
    __syncthreads();
    if (!warp) {
        unsigned x = lane < kTop / 32 ? prefix[lane] : 0;
        for (int step = 1; step < kTop / 32; step *= 2) {
            unsigned v = __shfl_up_sync(kFullWarp, x, step);
            if (lane >= step) x += v;
        }
        if (lane < kTop / 32) prefix[lane] = x;
    }
    __syncthreads();
    const unsigned below = (1u << lane) - 1;
    const unsigned offset = warp ? prefix[warp - 1] : 0;
    const int key_rank = (offset & 65535) + __popc(keys & below);
    const int ref_rank = (offset >> 16) + __popc(refs & below);
    const int nk = prefix[kTop / 32 - 1] & 65535;
    if (unique) first[cell] = key_rank;
    if (!t) {
        if (!row) *read_count = 0;
        valid[row] = prefix[kTop / 32 - 1] >> 16;
        w->row_size[row] = nk + tail;
    }
    cooperative_groups::this_grid().sync();
    int start = 0;
    for (int i = lane; i < row; i += 32) start += w->row_size[i];
    start = __reduce_add_sync(kFullWarp, start);
    if (unique) w->keys[start + key_rank] = base + bid;
    if (live) {
        int index = start + first[cell];
        w->refs[row][ref_rank] = unique ? index : ~index;
    }
    if (!t) {
        if (tail) w->keys[start + nk] = base + len / 4 - 1;
        tail_slots[row] = tail ? start + nk : UINT32_MAX;
        if (row + 1 == gridDim.x) w->count = start + nk + tail;
    }
}

__global__ void emit(Work* w, int q, int slots_per_layer, uint8_t* pool,
                     mflashkv::IoRequest* reads, uint32_t* read_count, const uint32_t* valid,
                     uint32_t* resolved, uint32_t* tail_slots, Counters* counters) {
    const int row = blockIdx.x, t = threadIdx.x, lane = t & 31;
    const int n = valid[row], layer_base = q * slots_per_layer;
    const int ref = t < n ? w->refs[row][t] : -1;
    if (t < n) resolved[row * kTop + t] = layer_base + w->slots[ref >= 0 ? ref : ~ref];
    const bool read = ref >= 0 && w->miss[ref];
    const unsigned mask = __ballot_sync(kFullWarp, read);
    if (mask) {
        unsigned off = lane ? 0 : atomicAdd(read_count, __popc(mask));
        off = __shfl_sync(kFullWarp, off, 0) + __popc(mask & ((1u << lane) - 1));
        if (read) {
            uint64_t id = uint64_t(q) * kKeys + w->keys[ref];
            reads[off] = {id, pool + size_t(layer_base + w->slots[ref]) * mflashkv::kBlockBytes, 0};
        }
    }
    int misses = __syncthreads_count(read);
    int evictions = __syncthreads_count(ref >= 0 && w->evicted[ref] >= 0);
    if (!t) {
        // The packer writes this newly completed block. It has no SSD source.
        uint32_t tail = tail_slots[row];
        if (tail != UINT32_MAX) {
            tail_slots[row] = layer_base + w->slots[tail];
            evictions += w->evicted[tail] >= 0;
            atomicAdd(&counters->flushes, 1ULL);
        }
        atomicAdd(&counters->lookups, (unsigned long long)n);
        atomicAdd(&counters->hits, (unsigned long long)(n - misses));
        atomicAdd(&counters->misses, (unsigned long long)misses);
        atomicAdd(&counters->evictions, (unsigned long long)evictions);
    }
}

struct Planner {
    lru::PureLRU* layers[kLayers]{};
    Work* work = nullptr;
    int slots = 0;

    void init(int slots_per_layer) {
        slots = slots_per_layer;
        check(cudaMalloc(&work, sizeof(Work)));
        for (auto& layer : layers) check(lru::create_lru(&layer, kKeys, slots));
    }

    void seed(int q, const int* host_keys, int n, const int* host_order = nullptr) {
        check(lru::seed_lru(layers[q], host_keys, n, host_order));
    }

    void destroy() {
        for (auto* layer : layers) (void)lru::destroy_lru(layer);
        cudaFree(work);
        *this = {};
    }

    void plan(int q, int bs, int stride, const int* bids, const int* req, const int* seq,
              const int* mode, const int* bases, uint8_t* pool, mflashkv::IoRequest* reads,
              uint32_t* read_count, uint32_t* valid, uint32_t* resolved, uint32_t* tail_slots,
              Counters* counters, cudaStream_t stream) {
        void* inputs[] = {&work, &stride, &bids, &req, &seq, &mode, &bases, &read_count, &valid, &tail_slots};
        check(cudaLaunchCooperativeKernel(resolve, bs, kTop, inputs, 0, stream));
        check(lru::access_lru(layers[q], work->keys, &work->count, bs * (kTop + 1),
                              work->slots, work->miss, work->evicted, stream));
        emit<<<bs, kTop, 0, stream>>>(work, q, slots, pool, reads, read_count, valid, resolved, tail_slots, counters);
        check(cudaGetLastError());
    }
};
}  // namespace qplan
