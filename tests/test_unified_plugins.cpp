#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

#include "mflash_unified.h"
#include "unified/dram_eviction_policy.hpp"
#include "unified/int4_sector_pairer.hpp"
#include "unified/pt_delta_builder.hpp"
#include "unified/uva_kernels.cuh"

using namespace mflash_unified;

static void test_pt_delta_dedup() {
    constexpr uint32_t kMaxBlks = 1024U;
    std::vector<int32_t> pt(kMaxBlks, -1);
    UnifiedLayerDoorbell db{};
    LayerPtDeltaBuilder delta;
    delta.init(kMaxBlks);

    // Simulate evict -> reinsert -> overwrite on same lidx=42, plus independent lidx=7
    pt[42] = -1;
    delta.mark_dirty(42);
    pt[42] = MFLASH_U_PTE_TIER_DRAM_BIT | 10;
    delta.mark_dirty(42);
    pt[42] = 5; // promoted to HBM
    delta.mark_dirty(42);

    pt[7] = MFLASH_U_PTE_TIER_DRAM_BIT | 3;
    delta.mark_dirty(7);
    delta.mark_dirty(7);

    const uint32_t cnt = delta.flush_to_doorbell(pt.data(), &db);
    assert(cnt == 2U);
    assert(db.pt_delta_count == 2U);
    assert(delta.pending_count() == 0U);

    std::set<int32_t> seen;
    for (uint32_t i = 0U; i < cnt; ++i) {
        assert(seen.insert(db.pt_deltas[i].lidx).second);
        if (db.pt_deltas[i].lidx == 42) assert(db.pt_deltas[i].new_pte == 5);
        if (db.pt_deltas[i].lidx == 7) assert(db.pt_deltas[i].new_pte == (MFLASH_U_PTE_TIER_DRAM_BIT | 3));
    }

    // Subsequent mark after flush works cleanly
    delta.mark_dirty(42);
    delta.reset();
    assert(delta.pending_count() == 0U);
    std::printf("[PASS] test_pt_delta_dedup\n");
}

static void run_exclusive_and_bitmap_for_policy(EvictionPolicy pol) {
    constexpr uint32_t kSlots = 8U;
    constexpr uint32_t kMaxBlks = 256U;
    std::vector<int32_t> pt(kMaxBlks, -1);
    LayerPtDeltaBuilder delta;
    delta.init(kMaxBlks);

    LayerDramPolicy dram;
    dram.init(2, kSlots, kMaxBlks, pol); // q_idx = 2, layer_base = 16

    // Fill 8 slots
    for (int32_t l = 0; l < 8; ++l) {
        int32_t ev = -1;
        int32_t gslot = dram.alloc_and_insert(l, 1U, 0U, pt.data(), &delta, &ev);
        assert(ev == -1);
        assert(gslot >= 16 && gslot < 24);
        assert(pt[l] == (MFLASH_U_PTE_TIER_DRAM_BIT | gslot));
    }

    // Strict HBM <-> DRAM exclusion: promote lidx=3 out of DRAM
    dram.remove_logical(3, pt.data(), &delta);
    assert(pt[3] == -1);
    pt[3] = 99; // now in Tier-0 HBM
    assert(dram.has_free_slot());

    // Simulate touch bitmap hitting local_vslot 0, 2, 5 during step pin_seq = 10
    uint32_t touched_bits[1] = {(1U << 0) | (1U << 2) | (1U << 5)};
    dram.ingest_touch_bitmap(touched_bits, 1U, 10U);
    assert(dram.stat_touched_ingests == 3ULL);

    // Next insertion reuses freed slot before evicting anything
    int32_t ev = -1;
    int32_t gslot_new = dram.alloc_and_insert(20, 10U, 1U, pt.data(), &delta, &ev);
    assert(ev == -1 && gslot_new >= 16);

    // Advance step past 70,000 (> uint16_t 65,535) and force evictions with pin_seq = 10 active:
    // touched slots (0, 2, 5) pinned at pin_seq=10 must survive first eviction!
    for (int i = 0; i < 70005; ++i) dram.advance_step();
    assert(dram.step_seq() > 70000ULL);
    int32_t ev2 = -1;
    dram.alloc_and_insert(21, 10U, 1U, pt.data(), &delta, &ev2);
    assert(ev2 >= 0);
    assert(ev2 != 0 && ev2 != 2 && ev2 != 5); // pinned by touch bitmap
    assert((pt[ev2] == -1));
    assert(dram.stat_evictions == 1ULL);
}

static void test_policy_exclusive_and_bitmap() {
    run_exclusive_and_bitmap_for_policy(EVICT_2BIT_CLOCK);
    run_exclusive_and_bitmap_for_policy(EVICT_EXACT_LRU);
    run_exclusive_and_bitmap_for_policy(EVICT_S3_FIFO_LRU);
    std::printf("[PASS] test_policy_exclusive_and_bitmap\n");
}

static void test_q1_neighbor_zero_evict() {
    constexpr uint32_t kSlots = 8U;
    constexpr uint32_t kMaxBlks = 128U;

    // 1. CLOCK policy: admits while free slots exist, discards under full cache
    {
        std::vector<int32_t> pt(kMaxBlks, -1);
        LayerDramPolicy dram;
        dram.init(0, kSlots, kMaxBlks, EVICT_2BIT_CLOCK);
        for (int32_t l = 0; l < 6; ++l) dram.alloc_and_insert(l * 2, 1U, 2U, pt.data(), nullptr);
        assert(dram.has_free_slot());

        int32_t ev = -1;
        int32_t nb_ok = dram.try_admit_neighbor_zero_evict(1, 1U, pt.data(), nullptr, &ev);
        assert(nb_ok >= 0 && ev == -1);
        assert(pt[1] == (MFLASH_U_PTE_TIER_DRAM_BIT | nb_ok));

        // Fill remaining 1 slot so cache is full
        dram.alloc_and_insert(30, 1U, 2U, pt.data(), nullptr);
        assert(!dram.has_free_slot());

        // Under hot full cache, neighbor admission must discard and cause 0 evictions
        const uint64_t ev_before = dram.stat_evictions;
        int32_t nb_drop = dram.try_admit_neighbor_zero_evict(3, 2U, pt.data(), nullptr, &ev);
        assert(nb_drop == -1 && pt[3] == -1);
        assert(dram.stat_evictions == ev_before);
        assert(dram.stat_neighbor_discards == 1ULL);
    }

    // 2. S3-FIFO-LRU: admits if cold Probation slot (freq==0) exists, discards if Probation is hot
    {
        std::vector<int32_t> pt(kMaxBlks, -1);
        LayerDramPolicy dram;
        dram.init(0, 10U, kMaxBlks, EVICT_S3_FIFO_LRU); // small_cap=1, main_cap=9
        for (int32_t l = 0; l < 10; ++l) {
            dram.alloc_and_insert(l * 2, 1U, 0U, pt.data(), nullptr);
        }
        assert(!dram.has_free_slot());
        int32_t ev = -1;
        // Probation holds lidx=18 with freq=0 -> neighbor replaces cold Probation item only
        int32_t nb_s3 = dram.try_admit_neighbor_zero_evict(19, 2U, pt.data(), nullptr, &ev);
        assert(nb_s3 >= 0 && ev == 18 && pt[18] == -1 && pt[19] >= 0);

        // Now mark Probation slot (local_vslot nb_s3) hot via touch bitmap -> future neighbor must discard!
        uint32_t bits[1] = {1U << static_cast<uint32_t>(nb_s3)};
        dram.ingest_touch_bitmap(bits, 1U, 3U);
        const uint64_t ev_before = dram.stat_evictions;
        int32_t nb_drop = dram.try_admit_neighbor_zero_evict(21, 3U, pt.data(), nullptr, &ev);
        assert(nb_drop == -1 && dram.stat_evictions == ev_before);
    }
    std::printf("[PASS] test_q1_neighbor_zero_evict\n");
}

static void test_dangling_even_4step_pin() {
    constexpr uint32_t kSlots = 4U;
    constexpr uint32_t kMaxBlks = 128U;
    std::vector<int32_t> pt(kMaxBlks, -1);
    LayerDramPolicy dram;
    dram.init(0, kSlots, kMaxBlks, EVICT_2BIT_CLOCK);

    dram.alloc_and_insert(100, 1U, 0U, pt.data(), nullptr); // dangling even half
    const uint64_t cur = dram.step_seq();
    dram.pin_logical_until(100, cur + 4ULL, pt.data());
    dram.alloc_and_insert(102, 1U, 0U, pt.data(), nullptr);
    dram.alloc_and_insert(104, 1U, 0U, pt.data(), nullptr);
    dram.alloc_and_insert(106, 1U, 0U, pt.data(), nullptr);

    // 3 steps under heavy eviction pressure: lidx=100 must remain pinned in DRAM!
    for (int s = 0; s < 3; ++s) {
        dram.advance_step();
        for (int k = 0; k < 4; ++k) {
            dram.alloc_and_insert(20 + s * 4 + k, 10U + static_cast<uint32_t>(s), 0U, pt.data(),
                                  nullptr);
        }
        assert(pt[100] >= 0);
    }

    // Advance past pin expiry & unpin -> lidx=100 can now be cleanly evicted
    dram.advance_step();
    dram.unpin_logical(100, pt.data());
    for (int k = 0; k < 8; ++k) {
        dram.alloc_and_insert(50 + k, 99U, 1U, pt.data(), nullptr);
    }
    assert(pt[100] == -1);
    std::printf("[PASS] test_dangling_even_4step_pin\n");
}

static void test_s3_fifo_scan_resistance() {
    constexpr uint32_t kSlots = 48U;
    constexpr uint32_t kMaxBlks = 4096U;
    constexpr int32_t kHotCount = 24;

    auto run_workload = [&](EvictionPolicy pol) -> uint64_t {
        std::vector<int32_t> pt(kMaxBlks, -1);
        LayerDramPolicy dram;
        dram.init(0, kSlots, kMaxBlks, pol);
        uint32_t pin = 1U;

        // Warm up 24 hot core blocks with repeated bitmap hits
        for (int r = 0; r < 4; ++r) {
            ++pin;
            for (int32_t b = 0; b < kHotCount; ++b) {
                int32_t gs = dram.alloc_and_insert(b, pin, 1U, pt.data(), nullptr);
                uint32_t w[2] = {0U, 0U};
                w[static_cast<uint32_t>(gs) >> 5] |= (1U << (static_cast<uint32_t>(gs) & 31U));
                dram.ingest_touch_bitmap(w, 2U, pin);
            }
        }

        // Fill remaining capacity with lukewarm blocks so MAIN reaches capacity before scan
        ++pin;
        for (int32_t b = kHotCount; b < static_cast<int32_t>(kSlots); ++b) {
            dram.alloc_and_insert(b, pin, 0U, pt.data(), nullptr);
        }

        // Multi-step sequential scan of 8 * 6 = 48 cold blocks (== kSlots) before reusing hot core:
        // Each step's 6 cold blocks fit inside S3-FIFO's SMALL ring (cap 7) and evict prior unpinned
        // cold blocks, whereas Exact-LRU pushes all 24 hot blocks out of its 48-slot tail.
        int32_t cold_cursor = 200;
        for (int step = 0; step < 8; ++step) {
            dram.advance_step();
            ++pin;
            for (int c = 0; c < 6; ++c) {
                dram.alloc_and_insert(cold_cursor++, pin, 0U, pt.data(), nullptr);
            }
        }
        uint64_t hot_misses = 0ULL;
        dram.advance_step();
        ++pin;
        for (int32_t b = 0; b < kHotCount; ++b) {
            if (pt[b] < 0) {
                ++hot_misses;
                dram.alloc_and_insert(b, pin, 1U, pt.data(), nullptr);
            }
        }
        return hot_misses;
    };

    const uint64_t misses_s3 = run_workload(EVICT_S3_FIFO_LRU);
    const uint64_t misses_lru = run_workload(EVICT_EXACT_LRU);
    assert(misses_s3 == 0ULL);
    assert(misses_s3 < misses_lru);
    std::printf("[PASS] test_s3_fifo_scan_resistance (s3_hot_misses=%llu, lru_hot_misses=%llu)\n",
                static_cast<unsigned long long>(misses_s3),
                static_cast<unsigned long long>(misses_lru));
}

static void test_int4_sector_pairer() {
    static_assert(mflash_u_align_logical_blks(FMT_SYM_INT4_2K, 393215U) == 393216U, "align up");
    static_assert(mflash_u_align_logical_blks(FMT_FP8_4K, 393215U) == 393215U, "fp8 exact");

    Int4SectorPairer pairer;
    pairer.init(4U, 10U, 393215U);
    assert(pairer.aligned_max_logical_blks() == 393216U);

    uint8_t even_blk[2048];
    uint8_t odd_blk[2048];
    uint8_t sector_4k[4096];
    std::memset(even_blk, 0xA5, sizeof(even_blk));
    std::memset(odd_blk, 0x5A, sizeof(odd_blk));

    // Seed prefill ending on even block 100, then submit decode odd block 101
    pairer.seed_prefill_trailing_even(1, 3, 100, even_blk);
    assert(pairer.has_dangling_even(1, 3));

    uint32_t lba = 0U;
    int32_t completed_even = -1;
    const bool ready =
        pairer.submit_decode_2k(1, 3, 101, odd_blk, sector_4k, &lba, &completed_even);
    assert(ready);
    assert(completed_even == 100);
    assert(!pairer.has_dangling_even(1, 3));

    int32_t q_back = -1, lidx_even_back = -1;
    mflash_u_lba_to_logical_base(FMT_SYM_INT4_2K, pairer.aligned_max_logical_blks(), lba, &q_back,
                                 &lidx_even_back);
    assert(q_back == 3 && lidx_even_back == 100);
    assert(std::memcmp(sector_4k, even_blk, 2048) == 0);
    assert(std::memcmp(sector_4k + 2048, odd_blk, 2048) == 0);

    // Now submit an even decode block 102 and drain dangling half on save_session
    const bool ready2 =
        pairer.submit_decode_2k(2, 7, 102, even_blk, sector_4k, &lba, &completed_even);
    assert(!ready2);
    assert(pairer.has_dangling_even(2, 7));

    int drained_cnt = 0;
    uint8_t zeros[2048] = {0};
    pairer.drain_dangling_halves([&](int32_t req_slot, int32_t q_idx, int32_t ev_lidx,
                                     uint32_t d_lba, const uint8_t *sec) {
        assert(req_slot == 2 && q_idx == 7 && ev_lidx == 102);
        int32_t dq = -1, dl = -1;
        mflash_u_lba_to_logical_base(FMT_SYM_INT4_2K, pairer.aligned_max_logical_blks(), d_lba,
                                     &dq, &dl);
        assert(dq == 7 && dl == 102);
        assert(std::memcmp(sec, even_blk, 2048) == 0);
        assert(std::memcmp(sec + 2048, zeros, 2048) == 0);
        ++drained_cnt;
    });
    assert(drained_cnt == 1);
    assert(!pairer.has_dangling_even(2, 7));
    std::printf("[PASS] test_int4_sector_pairer\n");
}

static void test_uva_header_host_compat() {
    static_assert(sizeof(UnifiedDramWorkItem) == 16, "UnifiedDramWorkItem must be 16 bytes");
    UnifiedDramWorkItem item{};
    item.b = 3;
    item.out_pos = 12;
    item.global_vslot = 42;
    item.lidx = 1001;
    item.dst_spec_slot = 0xFFFFFFFFU;
    assert(item.dst_spec_slot == 0xFFFFFFFFU);
    std::printf("[PASS] test_uva_header_host_compat\n");
}

int main() {
    test_pt_delta_dedup();
    test_policy_exclusive_and_bitmap();
    test_q1_neighbor_zero_evict();
    test_dangling_even_4step_pin();
    test_s3_fifo_scan_resistance();
    test_int4_sector_pairer();
    test_uva_header_host_compat();
    std::printf("ALL 7 UNIFIED PLUGIN UNIT TESTS PASSED!\n");
    return 0;
}
