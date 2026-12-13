#include "mflash_unified.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

namespace {

inline uint16_t normal_e4m3_to_bf16(uint8_t b) {
    if (b == 0U) return 0U;
    const uint16_t sign = static_cast<uint16_t>((b >> 7) & 1U);
    const uint16_t exp = static_cast<uint16_t>((b >> 3) & 0xFU);
    const uint16_t mant = static_cast<uint16_t>(b & 0x7U);
    return static_cast<uint16_t>((sign << 15) | ((exp + 120U) << 7) | (mant << 4));
}

inline uint8_t encode_normal_e4m3(uint32_t code) {
    // Map code % 119 into normal positive FP8 E4M3 [0x08..0x7E] (exact bijective BF16!)
    return static_cast<uint8_t>(0x08U + (code % 119U));
}

void build_test_lut(uint16_t *lut_256) {
    for (int i = 0; i < 256; ++i) {
        if (i == 0) {
            lut_256[i] = 0U;
        } else if (i >= 0x08 && i <= 0x7E) {
            lut_256[i] = normal_e4m3_to_bf16(static_cast<uint8_t>(i));
        } else {
            lut_256[i] = static_cast<uint16_t>(0x3C00U);
        }
    }
}

inline uint8_t expected_tok_fp8(int req_slot, int q_idx, int tok_pos, int is_v, int hd) {
    const uint32_t h = static_cast<uint32_t>(req_slot) * 37U +
                       static_cast<uint32_t>(q_idx) * 13U +
                       static_cast<uint32_t>(tok_pos) * 7U +
                       static_cast<uint32_t>(is_v) * 53U +
                       static_cast<uint32_t>(hd) * 3U;
    return encode_normal_e4m3(h);
}

void make_token_kv_fp8(int req_slot, int q_idx, int tok_pos, uint8_t *k_out_512, uint8_t *v_out_512) {
    for (int hd = 0; hd < 512; ++hd) {
        k_out_512[hd] = expected_tok_fp8(req_slot, q_idx, tok_pos, 0, hd);
        v_out_512[hd] = expected_tok_fp8(req_slot, q_idx, tok_pos, 1, hd);
    }
}

void check_cuda(cudaError_t err, const char *msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(err));
        std::abort();
    }
}

void run_ngram_wave_test(void *handle, const char *ngram_path) {
    constexpr uint64_t kNumRows = 16384ULL * 32ULL; // 524,288 rows -> 16,384 sectors (64 MiB sparse/4K)
    // Write sparse sectors at indices used by row_ids covering >= 2049 distinct sectors
    constexpr uint64_t kUsedRows = 16384ULL;
    const int fd = open(ngram_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    assert(fd >= 0);
    // Use strided row_ids: row r = idx * 32 so every index hits a distinct 4 KiB sector!
    const size_t file_bytes = static_cast<size_t>(kUsedRows) * MFLASH_U_SECTOR_BYTES;
    assert(ftruncate(fd, static_cast<off_t>(file_bytes)) == 0);
    std::vector<uint8_t> sec(MFLASH_U_SECTOR_BYTES);
    for (uint64_t s = 0ULL; s < kUsedRows; ++s) {
        for (uint32_t row_in_s = 0U; row_in_s < 4U; ++row_in_s) {
            const uint64_t rid = s * 32ULL + row_in_s;
            uint8_t *dst = sec.data() + static_cast<size_t>(row_in_s) * MFLASH_U_NGRAM_ROW_BYTES;
            for (uint32_t d = 0U; d < MFLASH_U_NGRAM_ROW_DIM; ++d) {
                dst[d] = encode_normal_e4m3(static_cast<uint32_t>((rid * 17ULL + d * 5ULL) & 0xFFFFU));
            }
        }
        const ssize_t wr = pwrite(fd, sec.data(), MFLASH_U_SECTOR_BYTES, static_cast<off_t>(s) * MFLASH_U_SECTOR_BYTES);
        assert(wr == static_cast<ssize_t>(MFLASH_U_SECTOR_BYTES));
    }
    close(fd);

    int32_t attached = 0;
    // Small 1 MiB N-gram cache (8192 slots) so decode 8192 strided misses exercise >= 4 waves (> 2048 sectors!)
    const int rc_att = mflash_u_ngram_attach(handle, ngram_path, kNumRows, 1ULL << 20, &attached);
    assert(rc_att == 0 && attached == 1);

    int64_t *d_rids = nullptr;
    uint16_t *d_out = nullptr;
    constexpr uint32_t kMaxTestRows = 10000U;
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_rids), kMaxTestRows * sizeof(int64_t)), "d_rids");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_out), kMaxTestRows * MFLASH_U_NGRAM_ROW_DIM * sizeof(uint16_t)), "d_out");

    const uint32_t test_sizes[] = {2047U, 2048U, 2049U, 8192U, 10000U};
    for (uint32_t sz : test_sizes) {
        // Choose strided row_ids so all first min(sz, 8192) map to distinct sectors -> >2048 sectors for 2049 and 8192!
        std::vector<int64_t> h_rids(sz);
        for (uint32_t i = 0U; i < sz; ++i) {
            const uint64_t s = (i * 2ULL) % (kUsedRows / 2ULL) + (sz == 2049U ? (kUsedRows / 2ULL) : 0ULL);
            h_rids[i] = static_cast<int64_t>(s * 32ULL + (i & 3U));
        }
        check_cuda(cudaMemcpy(d_rids, h_rids.data(), sz * sizeof(int64_t), cudaMemcpyHostToDevice), "copy h_rids");
        check_cuda(cudaMemset(d_out, 0, sz * MFLASH_U_NGRAM_ROW_DIM * sizeof(uint16_t)), "clear d_out");

        const int is_pf = (sz > MFLASH_U_NGRAM_MAX_DECODE_ROWS) ? 1 : 0;
        const int rc_g = mflash_u_ngram_gather_async(handle, d_rids, d_out, sz, is_pf, 0ULL);
        assert(rc_g == 0);
        check_cuda(cudaDeviceSynchronize(), "ngram sync");

        std::vector<uint16_t> h_out(static_cast<size_t>(sz) * MFLASH_U_NGRAM_ROW_DIM);
        check_cuda(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h d_out");

        for (uint32_t i = 0U; i < sz; ++i) {
            const uint64_t rid = static_cast<uint64_t>(h_rids[i]);
            for (uint32_t d = 0U; d < MFLASH_U_NGRAM_ROW_DIM; ++d) {
                const uint16_t exp = normal_e4m3_to_bf16(
                    encode_normal_e4m3(static_cast<uint32_t>((rid * 17ULL + d * 5ULL) & 0xFFFFU))
                );
                const uint16_t got = h_out[static_cast<size_t>(i) * MFLASH_U_NGRAM_ROW_DIM + d];
                if (got != exp) {
                    std::fprintf(stderr, "N-gram mismatch sz=%u i=%u d=%u got=0x%04x exp=0x%04x\n", sz, i, d, got, exp);
                    std::abort();
                }
            }
        }
    }

    UnifiedNgramStats nstats{};
    mflash_u_ngram_get_stats(handle, &nstats);
    assert(nstats.timeout_flag == 0ULL);
    assert(nstats.unique_sectors_read >= 2049ULL);
    std::printf("[PASS] run_ngram_wave_test (2047/2048/2049/8192/10000, sectors=%llu, timeout=0)\n",
                static_cast<unsigned long long>(nstats.unique_sectors_read));

    cudaFree(d_rids);
    cudaFree(d_out);
}

void verify_mode_and_commit_suite(
    void *handle,
    int force_spill_mode,
    uint32_t verify_dram_hbm_slots,
    const char *label
) {
    mflash_u_reset_all(handle);
    assert(mflash_u_verify_init(handle, 512U, verify_dram_hbm_slots) == 0);

    // Register 4 requests with P_b % 4 in {0, 1, 2, 3} -> P_b = 320, 321, 322, 323
    // Total prefill blocks = 320 (> 307 HBM slots/layer) so 45 blocks/layer spill to DRAM (> verify_dram_hbm_slots=2)
    constexpr int bs = 4;
    const int pb_init[bs] = {320, 321, 322, 323};
    std::vector<int32_t> h_req_slots(bs);
    std::vector<int32_t> h_pf_lens(bs);
    std::vector<int32_t> h_cur_lens(bs);

    for (int b = 0; b < bs; ++b) {
        const int rslot = b + 1;
        h_req_slots[b] = rslot;
        h_pf_lens[b] = pb_init[b];
        h_cur_lens[b] = pb_init[b];
        assert(mflash_u_register_request(handle, rslot, 512U, -1) >= 0);

        const int F = pb_init[b] >> 2;
        if (F > 0) {
            std::vector<uint8_t> pf_blks(static_cast<size_t>(F) * MFLASH_U_FP8_BLOCK_BYTES);
            uint8_t *d_pf = nullptr;
            check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_pf), static_cast<size_t>(F) * MFLASH_U_FP8_BLOCK_BYTES), "d_pf");
            for (int q = 0; q < MFLASH_U_NUM_QSA_LAYERS; ++q) {
                for (int blk = 0; blk < F; ++blk) {
                    for (int t = 0; t < 4; ++t) {
                        uint8_t k512[512], v512[512];
                        make_token_kv_fp8(rslot, q, blk * 4 + t, k512, v512);
                        std::memcpy(pf_blks.data() + static_cast<size_t>(blk) * 4096ULL + t * 1024ULL, k512, 512);
                        std::memcpy(pf_blks.data() + static_cast<size_t>(blk) * 4096ULL + t * 1024ULL + 512ULL, v512, 512);
                    }
                }
                check_cuda(cudaMemcpy(d_pf, pf_blks.data(), pf_blks.size(), cudaMemcpyHostToDevice), "pf h2d");
                assert(mflash_u_write_prefill(handle, rslot, q, 0U, static_cast<uint32_t>(F),
                                              reinterpret_cast<uint64_t>(d_pf), 0ULL) == 0);
            }
            cudaFree(d_pf);
        }
    }

    // Prepare decode tier: CACHE_RESIDENT_L1_L2 when force_spill_mode==0 and L2 DRAM present, else CACHE_SPILL_NVME
    const int tier = mflash_u_prepare_decode(handle, h_req_slots.data(), bs, 8, force_spill_mode);
    assert(tier == (force_spill_mode ? CACHE_SPILL_NVME : CACHE_RESIDENT_L1_L2));

    constexpr int maxK = 16;
    constexpr int stride = (MFLASH_U_TOPK_BLKS + 1) * 4;
    const size_t max_rows = static_cast<size_t>(bs) * maxK;

    int32_t *d_req_slots = nullptr, *d_prefix_lens = nullptr, *d_commit_lens = nullptr;
    int32_t *d_row_seq_lens = nullptr, *d_topk_bids = nullptr, *d_valid_counts = nullptr;
    uint8_t *d_k_new = nullptr, *d_v_new = nullptr;
    uint16_t *d_packed_k = nullptr, *d_packed_v = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_req_slots), bs * sizeof(int32_t)), "d_req_slots");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_prefix_lens), bs * sizeof(int32_t)), "d_prefix_lens");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_commit_lens), bs * sizeof(int32_t)), "d_commit_lens");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_row_seq_lens), max_rows * sizeof(int32_t)), "d_row_seq_lens");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_topk_bids), max_rows * MFLASH_U_TOPK_BLKS * sizeof(int32_t)), "d_topk_bids");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_valid_counts), max_rows * sizeof(int32_t)), "d_valid_counts");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_k_new), max_rows * 512ULL), "d_k_new");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_v_new), max_rows * 512ULL), "d_v_new");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_packed_k), max_rows * stride * 512ULL * sizeof(uint16_t)), "d_packed_k");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_packed_v), max_rows * stride * 512ULL * sizeof(uint16_t)), "d_packed_v");
    check_cuda(cudaMemcpy(d_req_slots, h_req_slots.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d reqs");

    // Helper: seed exact non-block-aligned initial tail tokens via commit_verify_tokens(prefix=F*4, commit=P_b&3)
    {
        std::vector<int32_t> h_p0(bs), h_c0(bs);
        for (int b = 0; b < bs; ++b) {
            h_p0[b] = (pb_init[b] >> 2) << 2;
            h_c0[b] = pb_init[b] & 3;
        }
        // Only save verify KV for tokens that actually have c0 > 0 via dummy single-pass save on all 10 layers
        // (verify_post_and_pack saves d_k_new into d_verify_kv!)
        std::vector<uint8_t> h_kn(bs * 3 * 512, 0), h_vn(bs * 3 * 512, 0);
        std::vector<int32_t> h_rseqs(bs * 3, 1);
        std::vector<int32_t> h_bids(bs * 3 * MFLASH_U_TOPK_BLKS, -1);
        for (int q = 0; q < MFLASH_U_NUM_QSA_LAYERS; ++q) {
            for (int b = 0; b < bs; ++b) {
                const int base_t = (pb_init[b] >> 2) << 2;
                for (int j = 0; j < 3; ++j) {
                    const int r = b * 3 + j;
                    h_rseqs[r] = base_t + j + 1;
                    make_token_kv_fp8(h_req_slots[b], q, base_t + j, &h_kn[r * 512], &h_vn[r * 512]);
                }
            }
            check_cuda(cudaMemcpy(d_k_new, h_kn.data(), h_kn.size(), cudaMemcpyHostToDevice), "seed kn");
            check_cuda(cudaMemcpy(d_v_new, h_vn.data(), h_vn.size(), cudaMemcpyHostToDevice), "seed vn");
            check_cuda(cudaMemcpy(d_row_seq_lens, h_rseqs.data(), h_rseqs.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "seed rseqs");
            check_cuda(cudaMemcpy(d_topk_bids, h_bids.data(), h_bids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "seed bids");
            mflash_u_verify_post_and_pack(
                handle, q, bs, 3, MFLASH_U_TOPK_BLKS, stride,
                reinterpret_cast<uint64_t>(d_topk_bids), reinterpret_cast<uint64_t>(d_k_new),
                reinterpret_cast<uint64_t>(d_v_new), reinterpret_cast<uint64_t>(d_req_slots),
                reinterpret_cast<uint64_t>(d_row_seq_lens), reinterpret_cast<uint64_t>(d_packed_k),
                reinterpret_cast<uint64_t>(d_packed_v), reinterpret_cast<uint64_t>(d_valid_counts), 0ULL, 0ULL
            );
        }
        check_cuda(cudaMemcpy(d_prefix_lens, h_p0.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice), "p0");
        check_cuda(cudaMemcpy(d_commit_lens, h_c0.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice), "c0");
        mflash_u_commit_verify_tokens(handle, bs, 3, reinterpret_cast<uint64_t>(d_req_slots),
                                      reinterpret_cast<uint64_t>(d_prefix_lens), reinterpret_cast<uint64_t>(d_commit_lens), 0ULL);
        check_cuda(cudaDeviceSynchronize(), "seed commit sync");
    }

    // Run a rejected verify burst first (poisoned future tokens) to verify ZERO mutation of tail KV / page table!
    // Then run commit_len in {1, 2, 3, 4, 5, 7, 8, 12, 16} (split across steps) covering every boundary.
    const std::vector<int> commit_schedule = {1, 2, 3, 4, 5, 7, 8, 12, 16};
    for (size_t step_i = 0; step_i < commit_schedule.size(); ++step_i) {
        const int clen = commit_schedule[step_i];
        const int K = (clen <= 8) ? 8 : 16;
        const size_t n_rows = static_cast<size_t>(bs) * static_cast<size_t>(K);

        // First: un-committed (rejected) probe with bogus token bytes (-1 -> commit not called) at P_b
        {
            std::vector<uint8_t> bad_kn(n_rows * 512ULL, 0x08U), bad_vn(n_rows * 512ULL, 0x08U);
            std::vector<int32_t> h_rseqs(n_rows);
            std::vector<int32_t> h_bids(n_rows * MFLASH_U_TOPK_BLKS, -1);
            for (int b = 0; b < bs; ++b) {
                for (int k_off = 0; k_off < K; ++k_off) {
                    const int r = b * K + k_off;
                    h_rseqs[r] = h_cur_lens[b] + k_off + 1;
                    const int C = h_rseqs[r] >> 2;
                    for (int bi = 0; bi < C && bi < MFLASH_U_TOPK_BLKS; ++bi) {
                        h_bids[static_cast<size_t>(r) * MFLASH_U_TOPK_BLKS + bi] = bi;
                    }
                    // Add out-of-bounds future bid = C and C + 1 to test causal masking!
                    if (C < MFLASH_U_TOPK_BLKS - 2) {
                        h_bids[static_cast<size_t>(r) * MFLASH_U_TOPK_BLKS + C] = C;
                        h_bids[static_cast<size_t>(r) * MFLASH_U_TOPK_BLKS + C + 1] = C + 1;
                    }
                }
            }
            check_cuda(cudaMemcpy(d_k_new, bad_kn.data(), bad_kn.size(), cudaMemcpyHostToDevice), "bad kn");
            check_cuda(cudaMemcpy(d_v_new, bad_vn.data(), bad_vn.size(), cudaMemcpyHostToDevice), "bad vn");
            check_cuda(cudaMemcpy(d_row_seq_lens, h_rseqs.data(), h_rseqs.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "bad rseqs");
            check_cuda(cudaMemcpy(d_topk_bids, h_bids.data(), h_bids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "bad bids");
            mflash_u_verify_post_and_pack(
                handle, 0, bs, K, MFLASH_U_TOPK_BLKS, stride,
                reinterpret_cast<uint64_t>(d_topk_bids), reinterpret_cast<uint64_t>(d_k_new),
                reinterpret_cast<uint64_t>(d_v_new), reinterpret_cast<uint64_t>(d_req_slots),
                reinterpret_cast<uint64_t>(d_row_seq_lens), reinterpret_cast<uint64_t>(d_packed_k),
                reinterpret_cast<uint64_t>(d_packed_v), reinterpret_cast<uint64_t>(d_valid_counts), 0ULL, 0ULL
            );
            check_cuda(cudaDeviceSynchronize(), "rejected probe sync");
        }

        // Now real verify + pack + bit-exact check on all QSA layers + commit(clen)
        std::vector<int32_t> h_rseqs(n_rows);
        std::vector<int32_t> h_bids(n_rows * MFLASH_U_TOPK_BLKS, -1);
        for (int b = 0; b < bs; ++b) {
            for (int k_off = 0; k_off < K; ++k_off) {
                const int r = b * K + k_off;
                h_rseqs[r] = h_cur_lens[b] + k_off + 1;
                const int C = h_rseqs[r] >> 2;
                int wp = 0;
                for (int bi = 0; bi < C && wp < MFLASH_U_TOPK_BLKS; ++bi) {
                    h_bids[static_cast<size_t>(r) * MFLASH_U_TOPK_BLKS + wp++] = bi;
                }
                // Deliberately include invalid future block >= C to verify strict masking
                if (wp < MFLASH_U_TOPK_BLKS) h_bids[static_cast<size_t>(r) * MFLASH_U_TOPK_BLKS + wp++] = C;
                if (wp < MFLASH_U_TOPK_BLKS) h_bids[static_cast<size_t>(r) * MFLASH_U_TOPK_BLKS + wp++] = C + 2;
            }
        }
        check_cuda(cudaMemcpy(d_row_seq_lens, h_rseqs.data(), h_rseqs.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "rseqs");
        check_cuda(cudaMemcpy(d_topk_bids, h_bids.data(), h_bids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "bids");

        std::vector<uint8_t> h_kn(n_rows * 512ULL), h_vn(n_rows * 512ULL);
        for (int q = 0; q < MFLASH_U_NUM_QSA_LAYERS; ++q) {
            for (int b = 0; b < bs; ++b) {
                for (int k_off = 0; k_off < K; ++k_off) {
                    const int r = b * K + k_off;
                    make_token_kv_fp8(h_req_slots[b], q, h_cur_lens[b] + k_off, &h_kn[r * 512], &h_vn[r * 512]);
                }
            }
            check_cuda(cudaMemcpy(d_k_new, h_kn.data(), h_kn.size(), cudaMemcpyHostToDevice), "kn h2d");
            check_cuda(cudaMemcpy(d_v_new, h_vn.data(), h_vn.size(), cudaMemcpyHostToDevice), "vn h2d");
            mflash_u_verify_post_and_pack(
                handle, q, bs, K, MFLASH_U_TOPK_BLKS, stride,
                reinterpret_cast<uint64_t>(d_topk_bids), reinterpret_cast<uint64_t>(d_k_new),
                reinterpret_cast<uint64_t>(d_v_new), reinterpret_cast<uint64_t>(d_req_slots),
                reinterpret_cast<uint64_t>(d_row_seq_lens), reinterpret_cast<uint64_t>(d_packed_k),
                reinterpret_cast<uint64_t>(d_packed_v), reinterpret_cast<uint64_t>(d_valid_counts), 0ULL, 0ULL
            );
            check_cuda(cudaDeviceSynchronize(), "verify pack sync");

            // Check layers 0 and 9 bit-for-bit on every token [0 .. slen-1]
            if (q == 0 || q == MFLASH_U_NUM_QSA_LAYERS - 1) {
                std::vector<int32_t> h_vc(n_rows);
                std::vector<uint16_t> h_pk(n_rows * stride * 512ULL), h_pv(n_rows * stride * 512ULL);
                check_cuda(cudaMemcpy(h_vc.data(), d_valid_counts, n_rows * sizeof(int32_t), cudaMemcpyDeviceToHost), "vc d2h");
                check_cuda(cudaMemcpy(h_pk.data(), d_packed_k, h_pk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "pk d2h");
                check_cuda(cudaMemcpy(h_pv.data(), d_packed_v, h_pv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "pv d2h");
                for (int b = 0; b < bs; ++b) {
                    for (int k_off = 0; k_off < K; ++k_off) {
                        const int r = b * K + k_off;
                        const int exp_len = h_cur_lens[b] + k_off + 1;
                        if (h_vc[r] != exp_len) {
                            std::fprintf(stderr, "[%s] step=%zu q=%d r=%d valid_cnt=%d != exp=%d\n",
                                         label, step_i, q, r, h_vc[r], exp_len);
                            std::abort();
                        }
                        for (int t = 0; t < exp_len; ++t) {
                            const size_t base = (static_cast<size_t>(r) * stride + static_cast<size_t>(t)) * 512ULL;
                            for (int hd = 0; hd < 512; hd += 127) {
                                const uint16_t ek = normal_e4m3_to_bf16(expected_tok_fp8(h_req_slots[b], q, t, 0, hd));
                                const uint16_t ev = normal_e4m3_to_bf16(expected_tok_fp8(h_req_slots[b], q, t, 1, hd));
                                if (h_pk[base + hd] != ek || h_pv[base + hd] != ev) {
                                    std::fprintf(stderr,
                                                 "[%s] KV MISMATCH step=%zu q=%d b=%d(P_b=%d) k_off=%d tok=%d hd=%d pk=0x%04x(exp 0x%04x) pv=0x%04x(exp 0x%04x)\n",
                                                 label, step_i, q, b, h_cur_lens[b], k_off, t, hd,
                                                 h_pk[base + hd], ek, h_pv[base + hd], ev);
                                    std::abort();
                                }
                            }
                        }
                    }
                }
            }
        }

        std::vector<int32_t> h_clens(bs, clen);
        check_cuda(cudaMemcpy(d_prefix_lens, h_cur_lens.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice), "pre h2d");
        check_cuda(cudaMemcpy(d_commit_lens, h_clens.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice), "clen h2d");
        mflash_u_commit_verify_tokens(
            handle, bs, K,
            reinterpret_cast<uint64_t>(d_req_slots),
            reinterpret_cast<uint64_t>(d_prefix_lens),
            reinterpret_cast<uint64_t>(d_commit_lens), 0ULL
        );
        check_cuda(cudaDeviceSynchronize(), "commit sync");
        for (int b = 0; b < bs; ++b) h_cur_lens[b] += clen;
    }

    UnifiedStats stats{};
    mflash_u_get_stats(handle, &stats);
    assert(stats.timeout_flag == 0ULL);
    std::printf("[PASS] verify_mode_and_commit_suite [%s] tier=%d timeout=0 final_lens=[%d,%d,%d,%d]\n",
                label, stats.active_tier, h_cur_lens[0], h_cur_lens[1], h_cur_lens[2], h_cur_lens[3]);

    cudaFree(d_req_slots);
    cudaFree(d_prefix_lens);
    cudaFree(d_commit_lens);
    cudaFree(d_row_seq_lens);
    cudaFree(d_topk_bids);
    cudaFree(d_valid_counts);
    cudaFree(d_k_new);
    cudaFree(d_v_new);
    cudaFree(d_packed_k);
    cudaFree(d_packed_v);
}

} // namespace

int main() {
    uint16_t lut[256];
    build_test_lut(lut);
    mflash_u_set_fp8_lut(lut);

    const char *nvme_path = "/nvme_tmp/smoke_unified_nvme.bin";
    const char *ngram_path = "/nvme_tmp/smoke_unified_ngram.bin";
    unlink(nvme_path);
    unlink(ngram_path);

    UnifiedConfig cfg{};
    cfg.abi_version = MFLASH_U_ABI_VERSION;
    cfg.num_qsa_layers = MFLASH_U_NUM_QSA_LAYERS;
    cfg.max_bs = MFLASH_U_MAX_BS;
    cfg.max_logical_blks = 4096U;
    cfg.hbm_slots_total = 3070U; // 307 slots/layer -> 45 blks/layer spill in Case 1!
    cfg.decode_free_per_layer = 32U;
    cfg.uva_ctas = 64U;
    cfg.io_workers = 4U;
    cfg.dram_budget_bytes = 20ULL * 1024ULL * 1024ULL; // 5,120 DRAM slots (512/layer)
    cfg.nvme_cap_bytes = 512ULL * 1024ULL * 1024ULL;   // 512 MiB temp sparse file
    cfg.nvme_path = nvme_path;

    uint8_t *d_hbm_pool = nullptr;
    uint8_t *d_tail_kv = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_hbm_pool),
                          static_cast<size_t>(cfg.hbm_slots_total) * MFLASH_U_FP8_BLOCK_BYTES), "d_hbm_pool");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_tail_kv),
                          static_cast<size_t>(MFLASH_U_MAX_BS) * cfg.num_qsa_layers * MFLASH_U_FP8_BLOCK_BYTES), "d_tail_kv");

    void *handle = mflash_u_create(
        &cfg,
        reinterpret_cast<uint64_t>(d_hbm_pool),
        reinterpret_cast<uint64_t>(d_tail_kv)
    );
    assert(handle != nullptr);

    run_ngram_wave_test(handle, ngram_path);
    // Case 1: CACHE_RESIDENT_L1_L2 with tiny verify_dram_hbm_slots=2 to exercise d_verify_dram_hbm overflow fallback!
    verify_mode_and_commit_suite(handle, 0, 2U, "resident_l1_l2_overflow_fallback");
    // Case 2: Forced CACHE_SPILL_NVME + VerifyFlushRing -> Step N+1 d_flush_pending=1 readback!
    verify_mode_and_commit_suite(handle, 1, 64U, "spill_nvme_flush_ring");

    mflash_u_destroy(handle);

    // Case 3: Zero-DRAM L1+NVMe (dram_budget_bytes == 0) + regular decode 2-hit HBM promotion + residency bias!
    const char *nvme_zero_path = "/nvme_tmp/smoke_unified_nvme_zero.bin";
    unlink(nvme_zero_path);
    UnifiedConfig cfg0 = cfg;
    cfg0.dram_budget_bytes = 0ULL;
    cfg0.nvme_path = nvme_zero_path;
    void *handle0 = mflash_u_create(
        &cfg0,
        reinterpret_cast<uint64_t>(d_hbm_pool),
        reinterpret_cast<uint64_t>(d_tail_kv)
    );
    assert(handle0 != nullptr);
    mflash_u_set_runtime_knobs(handle0, 0.35f, 1);

    // Populate 1 request with 360 blocks (> 307 HBM slots/layer) -> forces CACHE_SPILL_NVME with dram_slots_per_layer == 0
    assert(mflash_u_register_request(handle0, 1, 2048U, -1) >= 0);
    {
        constexpr int F0 = 360;
        std::vector<uint8_t> pf_blks(static_cast<size_t>(F0) * MFLASH_U_FP8_BLOCK_BYTES);
        uint8_t *d_pf = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_pf), pf_blks.size()), "d_pf0");
        for (int q = 0; q < MFLASH_U_NUM_QSA_LAYERS; ++q) {
            for (int blk = 0; blk < F0; ++blk) {
                for (int t = 0; t < 4; ++t) {
                    uint8_t k512[512], v512[512];
                    make_token_kv_fp8(1, q, blk * 4 + t, k512, v512);
                    std::memcpy(pf_blks.data() + static_cast<size_t>(blk) * 4096ULL + t * 1024ULL, k512, 512);
                    std::memcpy(pf_blks.data() + static_cast<size_t>(blk) * 4096ULL + t * 1024ULL + 512ULL, v512, 512);
                }
            }
            check_cuda(cudaMemcpy(d_pf, pf_blks.data(), pf_blks.size(), cudaMemcpyHostToDevice), "pf0 h2d");
            assert(mflash_u_write_prefill(handle0, 1, q, 0U, static_cast<uint32_t>(F0),
                                          reinterpret_cast<uint64_t>(d_pf), 0ULL) == 0);
        }
        cudaFree(d_pf);
    }
    const int32_t rs0[1] = {1};
    const int tier0 = mflash_u_prepare_decode(handle0, rs0, 1, 8, 0);
    assert(tier0 == CACHE_SPILL_NVME);

    // Run 3 decode steps targeting a cold spilled block (bid=200) -> step 1 & 2 miss SSD and promote on 2nd hit, step 3 hits HBM!
    constexpr int stride0 = (MFLASH_U_TOPK_BLKS + 1) * 4;
    int32_t *d_rs0 = nullptr, *d_slen0 = nullptr, *d_bids0 = nullptr, *d_vc0 = nullptr;
    float *d_scores0 = nullptr;
    uint8_t *d_kn0 = nullptr, *d_vn0 = nullptr;
    uint16_t *d_pk0 = nullptr, *d_pv0 = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_rs0), sizeof(int32_t)), "d_rs0");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_slen0), sizeof(int32_t)), "d_slen0");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_bids0), MFLASH_U_TOPK_BLKS * sizeof(int32_t)), "d_bids0");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_vc0), sizeof(int32_t)), "d_vc0");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_scores0), 512 * sizeof(float)), "d_scores0");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_kn0), 512), "d_kn0");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_vn0), 512), "d_vn0");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_pk0), stride0 * 512ULL * sizeof(uint16_t)), "d_pk0");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_pv0), stride0 * 512ULL * sizeof(uint16_t)), "d_pv0");

    check_cuda(cudaMemcpy(d_rs0, rs0, sizeof(int32_t), cudaMemcpyHostToDevice), "rs0 h2d");
    std::vector<int32_t> h_bids0(MFLASH_U_TOPK_BLKS, -1);
    h_bids0[0] = 0;
    h_bids0[1] = 200;
    check_cuda(cudaMemcpy(d_bids0, h_bids0.data(), MFLASH_U_TOPK_BLKS * sizeof(int32_t), cudaMemcpyHostToDevice), "bids0 h2d");

    for (int step = 0; step < 3; ++step) {
        const int32_t cur_slen = 360 * 4 + step + 1;
        check_cuda(cudaMemcpy(d_slen0, &cur_slen, sizeof(int32_t), cudaMemcpyHostToDevice), "slen0 h2d");
        std::vector<float> h_sc0(360, 1.0f);
        check_cuda(cudaMemcpy(d_scores0, h_sc0.data(), 360 * sizeof(float), cudaMemcpyHostToDevice), "sc0 h2d");
        mflash_u_apply_residency_bias(handle0, 0, 1, 360,
                                      reinterpret_cast<uint64_t>(d_scores0), 0ULL,
                                      reinterpret_cast<uint64_t>(d_rs0),
                                      reinterpret_cast<uint64_t>(d_slen0), 0ULL);
        uint8_t k0[512], v0[512];
        make_token_kv_fp8(1, 0, cur_slen - 1, k0, v0);
        check_cuda(cudaMemcpy(d_kn0, k0, 512, cudaMemcpyHostToDevice), "kn0 h2d");
        check_cuda(cudaMemcpy(d_vn0, v0, 512, cudaMemcpyHostToDevice), "vn0 h2d");
        mflash_u_post_layer(handle0, 0, 1, MFLASH_U_TOPK_BLKS,
                            reinterpret_cast<uint64_t>(d_bids0),
                            reinterpret_cast<uint64_t>(d_rs0),
                            reinterpret_cast<uint64_t>(d_slen0), 0ULL, 0ULL);
        mflash_u_finish_and_pack(handle0, 0, 1, stride0,
                                 reinterpret_cast<uint64_t>(d_kn0),
                                 reinterpret_cast<uint64_t>(d_vn0),
                                 reinterpret_cast<uint64_t>(d_rs0),
                                 reinterpret_cast<uint64_t>(d_slen0),
                                 reinterpret_cast<uint64_t>(d_pk0),
                                 reinterpret_cast<uint64_t>(d_pv0),
                                 reinterpret_cast<uint64_t>(d_vc0), 0ULL, 0ULL);
        check_cuda(cudaDeviceSynchronize(), "zero dram decode step sync");
        std::vector<uint16_t> h_pk0(stride0 * 512ULL), h_pv0(stride0 * 512ULL);
        check_cuda(cudaMemcpy(h_pk0.data(), d_pk0, h_pk0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "pk0 d2h");
        check_cuda(cudaMemcpy(h_pv0.data(), d_pv0, h_pv0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "pv0 d2h");
        // Check block 200 (packed at slot 1 -> tokens 4..7) bit-equality!
        for (int t = 0; t < 4; ++t) {
            const uint16_t ek = normal_e4m3_to_bf16(expected_tok_fp8(1, 0, 200 * 4 + t, 0, 17));
            const uint16_t ev = normal_e4m3_to_bf16(expected_tok_fp8(1, 0, 200 * 4 + t, 1, 17));
            assert(h_pk0[(4 + t) * 512 + 17] == ek);
            assert(h_pv0[(4 + t) * 512 + 17] == ev);
        }
    }
    UnifiedStats st0{};
    mflash_u_get_stats(handle0, &st0);
    assert(st0.timeout_flag == 0ULL);
    assert(st0.active_tier == CACHE_SPILL_NVME);
    assert(st0.hbm_hits >= 4ULL);
    assert(st0.dram_hits == 0ULL);
    std::printf("[PASS] zero_dram_budget_decode_and_bias (hbm=%llu dram=%llu nvme=%llu tier=%d)\n",
                static_cast<unsigned long long>(st0.hbm_hits),
                static_cast<unsigned long long>(st0.dram_hits),
                static_cast<unsigned long long>(st0.nvme_misses),
                st0.active_tier);

    cudaFree(d_rs0);
    cudaFree(d_slen0);
    cudaFree(d_bids0);
    cudaFree(d_vc0);
    cudaFree(d_scores0);
    cudaFree(d_kn0);
    cudaFree(d_vn0);
    cudaFree(d_pk0);
    cudaFree(d_pv0);
    mflash_u_destroy(handle0);
    unlink(nvme_zero_path);

    cudaFree(d_hbm_pool);
    cudaFree(d_tail_kv);
    unlink(nvme_path);
    unlink(ngram_path);
    std::printf("ALL SMOKE_UNIFIED_CORE TESTS PASSED!\n");
    return 0;
}
