#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

#include "mflash_unified.h"
#include "unified/dram_eviction_policy.hpp"
#include "unified/ngram_ssd_engine.cuh"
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

static void test_policy_exclusive_and_bitmap() {
    constexpr uint32_t kSlots = 8U;
    constexpr uint32_t kMaxBlks = 256U;
    std::vector<int32_t> pt(kMaxBlks, -1);
    LayerPtDeltaBuilder delta;
    delta.init(kMaxBlks);

    // Verify 0-slot (dram_budget_bytes == 0) safety cleanly
    {
        LayerDramPolicy z;
        z.init(0, 0U, kMaxBlks);
        assert(!z.has_free_slot());
        assert(z.slots_per_layer() == 0U);
        assert(z.slot_owner_lidx(0) == -1);
        assert(z.alloc_and_insert(5, 1U, 1U, pt.data(), &delta) == -1);
        z.remove_logical(5, pt.data(), &delta);
        uint32_t dummy_bits[1] = {0xFFFFFFFFU};
        z.ingest_touch_bitmap(dummy_bits, 1U, 1U);
        assert(pt[5] == -1);
    }

    LayerDramPolicy dram;
    dram.init(2, kSlots, kMaxBlks); // q_idx = 2, layer_base = 16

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
    pt[3] = 99; // now in Tier-1 HBM
    assert(dram.has_free_slot());

    // Simulate touch bitmap hitting local_vslot 0, 2, 5 during step pin_seq = 10
    uint32_t touched_bits[1] = {(1U << 0) | (1U << 2) | (1U << 5)};
    dram.ingest_touch_bitmap(touched_bits, 1U, 10U);
    assert(dram.stat_touched_ingests == 3ULL);

    // Next insertion reuses freed slot before evicting anything
    int32_t ev = -1;
    int32_t gslot_new = dram.alloc_and_insert(20, 10U, 1U, pt.data(), &delta, &ev);
    assert(ev == -1 && gslot_new >= 16);

    // Force eviction with pin_seq = 10 active: touched slots (0, 2, 5) pinned at pin_seq=10 survive!
    int32_t ev2 = -1;
    dram.alloc_and_insert(21, 10U, 1U, pt.data(), &delta, &ev2);
    assert(ev2 >= 0);
    assert(ev2 != 0 && ev2 != 2 && ev2 != 5);
    assert(pt[ev2] == -1);
    assert(dram.stat_evictions == 1ULL);
    std::printf("[PASS] test_policy_exclusive_and_bitmap\n");
}

static void test_uva_header_host_compat() {
    static_assert(MFLASH_U_ABI_VERSION == 2U, "ABI v2");
    static_assert(sizeof(UnifiedConfig) == 56, "UnifiedConfig must be 56 bytes");
    static_assert(sizeof(UnifiedStats) == 120, "UnifiedStats must be 120 bytes");
    static_assert(sizeof(UnifiedDramWorkItem) == 16, "UnifiedDramWorkItem must be 16 bytes");
    UnifiedDramWorkItem item{};
    item.b = 3;
    item.out_pos = 12;
    item.global_vslot = 42;
    item.lidx = 1001;
    item.dst_scratch_slot = 0xFFFFFFFFU;
    assert(item.dst_scratch_slot == 0xFFFFFFFFU);
    std::printf("[PASS] test_uva_header_host_compat\n");
}

static void test_ngram_4way_cache_and_step_pin() {
    // Verify mix32 determinism & non-trivial distribution across sets
    std::set<uint32_t> buckets;
    for (uint64_t r = 0ULL; r < 64ULL; ++r) {
        buckets.insert(ngram_mix32(r) & 15U);
    }
    assert(buckets.size() >= 10U);

    // 1 set (4 ways) = 512 bytes cache -> tests all-4-pinned saturation & 2-bit CLOCK eviction cleanly
    NgramSetCache cache;
    cache.init(100000ULL, 4ULL * MFLASH_U_NGRAM_ROW_BYTES);
    assert(cache.num_sets() == 1U);
    assert(cache.total_slots() == 4U);

    cache.advance_step();
    std::vector<NgramTagDelta> deltas;
    for (uint64_t r = 10ULL; r < 14ULL; ++r) {
        bool ins = false, ev = false;
        const int32_t s = cache.insert_or_pin(r, &ins, &ev);
        assert(s >= 0 && ins && !ev);
    }
    assert(cache.flush_deltas(deltas) == 4U);

    // 5th distinct key in the same step when all 4 ways are step-pinned must NOT evict any pinned way!
    {
        bool ins = false, ev = false;
        const int32_t s = cache.insert_or_pin(14ULL, &ins, &ev);
        assert(s == -1 && !ins && !ev);
        assert(cache.flush_deltas(deltas) == 0U);
    }

    // Advance step: boost row 10 & 11 clock bits (pin + clock_bits=2), leave 12 & 13 unpinned (clock_bits=1)
    cache.advance_step();
    assert(cache.lookup_and_pin(10ULL) >= 0);
    assert(cache.lookup_and_pin(11ULL) >= 0);

    // Advance step again: insert row 20 -> must evict unpinned row 12/13 (NOT recently pinned 10/11)
    cache.advance_step();
    bool ins20 = false, ev20 = false;
    const int32_t s20 = cache.insert_or_pin(20ULL, &ins20, &ev20);
    assert(s20 >= 0 && ins20 && ev20);
    assert(cache.lookup_and_pin(10ULL) >= 0);
    assert(cache.lookup_and_pin(11ULL) >= 0);

    // Duplicate insert in same step returns existing slot with ins=false and emits 0 extra deltas
    cache.flush_deltas(deltas);
    bool ins_dup = true, ev_dup = true;
    const int32_t s20_dup = cache.insert_or_pin(20ULL, &ins_dup, &ev_dup);
    assert(s20_dup == s20 && !ins_dup && !ev_dup);
    assert(cache.flush_deltas(deltas) == 0U);

    // Multi-wave >2048 decode budget check: ABI allows up to 8192 decode rows in one gather
    static_assert(MFLASH_U_NGRAM_MAX_DECODE_ROWS == 8192U, "DFlash2 decode N-gram budget must be 8192");
    NgramSetCache large_cache;
    large_cache.init(100000ULL, 1024U * 1024U); // 8192 slots = 2048 sets
    large_cache.advance_step();
    std::vector<NgramTagDelta> wave_deltas;
    for (uint64_t r = 1000ULL; r < 5097ULL; ++r) { // 4097 distinct rows > 2048
        bool ins = false, ev = false;
        large_cache.insert_or_pin(r, &ins, &ev);
    }
    const uint32_t flushed = large_cache.flush_deltas(wave_deltas);
    assert(flushed > 2048U && flushed <= MFLASH_U_NGRAM_MAX_DECODE_ROWS);

    std::printf("[PASS] test_ngram_4way_cache_and_step_pin\n");
}

int main() {
    test_pt_delta_dedup();
    test_policy_exclusive_and_bitmap();
    test_uva_header_host_compat();
    test_ngram_4way_cache_and_step_pin();
    std::printf("ALL 4 UNIFIED PLUGIN UNIT TESTS PASSED!\n");
    return 0;
}
