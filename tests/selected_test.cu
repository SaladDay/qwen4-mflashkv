// GPU-only unit test for the page table. Does not create an NVMe link.
#include "mflashkv_qwen4_local.cu"
#include <cassert>
#include <cmath>

using namespace qwen_local;
template<class T>
T* managed(size_t n) {
    T* data = nullptr;
    check(cudaMallocManaged(&data, n * sizeof(T)));
    check(cudaMemset(data, 0, n * sizeof(T)));
    check(cudaDeviceSynchronize());
    return data;
}

int main() {
    constexpr int k = TOPK_BLKS, stride = k + 128, width = 4 * (k + 1);
    constexpr int off = 7, tail_base = off + stride;
    auto* d = managed<Device>(1);
    auto* dir = managed<int2>(stride + 17);
    auto* ids = managed<int>(k);
    auto* row = managed<int>(1);
    auto* len = managed<int>(1);
    auto* used = managed<int>(1);
    auto* logits = managed<float>(stride);
    auto* pages = managed<int>(k + 1);
    auto* indices = managed<int>(width + 1);
    auto* pool = managed<uint8_t>(tail_base * BLOCK_BYTES);
    auto* tails = managed<uint8_t>(NUM_QSA_LAYERS * 4 * BLOCK_BYTES);
    auto* token = managed<uint8_t>(1024);
    std::fill(token, token + 512, 11);
    std::fill(token + 512, token + 1024, 19);
    *row = 3;
    d->bases[*row] = 17;
    d->mode = 2;
    io::LruView view{dir};
    // A sparse layer pays only for the last read batch, never for tail writes.
    auto feedback = [&](int bs, unsigned reads) {
        d->count = reads;
        update_price<<<1,1>>>(d, 1, bs);
        check(cudaDeviceSynchronize());
        assert(d->price[0] == 0 && d->count == reads);
        return d->price[1];
    };
    assert(feedback(8, 256) == 1.0f / 32);
    assert(feedback(8, 128) == 1.0f / 32);
    d->mode = 3;
    assert(feedback(8, 4096) == 1.0f / 32);
    d->mode = 2;
    assert(feedback(8, 0) == 0 && feedback(8, 0) == 0);
    assert(feedback(128, MFLASHKV_IO_DEPTH) == 1.0f / 65536);
    assert(feedback(128, 0) == 0);
    int cases = 0;
    auto launch = [&] {
        qsa_tail_and_pages<<<1,256>>>(0, tail_base, d, view, off, ids, pool, tails,
                                       token, token+512, row, len, pages, indices);
        check(cudaDeviceSynchronize());
    };
    for (int n : {1,2,3,4,5,8,2045,2047,2048,2049,2050,2051,2052,2055,2056,2224}) {
        *len = n;
        *used = n / 4;
        const int count = std::min(*used, k);
        // Reverse the physical order. Leave only the most recent 512 pages hot.
        for (int i = 0; i < stride; ++i) {
            dir[i+17].y = i >= *used - count && i < *used ? stride - 1 - i : -1;
            logits[i] = float(i);
        }
        for (int i = 0; i < count; ++i) ids[i] = *used - 1 - i;
        d->tails[0] = off + stride - *used;
        d->count = 0;
        mask_cold<<<dim3((stride+255)/256,1),256>>>(view,d->bases,row,used,stride,logits);
        launch();
        assert(d->error == 0 && d->count == (n % 4 == 0));
        for (int j = 0; j < stride; ++j)
            assert(j < *used-count ? logits[j] == -INFINITY : logits[j] == j);
        for (int j = 0; j < count; ++j) assert(pages[j] == off + stride - 1 - ids[j]);
        assert(pages[count] == tail_base + 30);
        int end = 4 * count + n % 4;
        assert(indices[width] == end);
        for (int j = 0; j < width; ++j) assert(indices[j] == (j < end ? j : -1));
        if (n % 4 == 0) {
            auto* last = pool + pages[0] * BLOCK_BYTES + 3072;
            assert(last[0] == 11 && last[512] == 19);
        }
        ++cases;
    }
    // An absent or out-of-range ID must fail, even if another row has that key.
    for (int bad : {-1,0,*used}) {
        d->error = 0;
        ids[0] = bad;
        launch();
        assert(d->error == -ENOENT);
        assert(pages[0] == tail_base + 30);
    }
    *row = 0;
    d->error = 0;
    launch();
    assert(!d->error && indices[width] == 0);
    printf("{\"lengths\": %d, \"rejected_ids\": 3, \"padding\": true}\n",cases);
}
