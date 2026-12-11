#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define MFLASH_U_HD __host__ __device__ __forceinline__
#else
#define MFLASH_U_HD inline
#endif

// ======================== ABI & Architectural Constants ========================

constexpr uint32_t MFLASH_U_ABI_VERSION = 1U;
constexpr int MFLASH_U_NUM_QSA_LAYERS = 10;
constexpr int MFLASH_U_MAX_BS = 104;
constexpr int MFLASH_U_TOPK_BLKS = 512;
constexpr int MFLASH_U_STAGING_BANKS = 2;
constexpr int MFLASH_U_MAX_MISS_PER_LAYER = MFLASH_U_MAX_BS * (MFLASH_U_TOPK_BLKS + 2); // 53,456
constexpr int MFLASH_U_MAX_PT_DELTAS = 2 * MFLASH_U_MAX_MISS_PER_LAYER;                // 106,912
constexpr int MFLASH_U_DEFAULT_SPEC_HBM_SLOTS = 16384;
constexpr uint32_t MFLASH_U_DEFAULT_MAX_LOGICAL_BLKS = 393216U;  // 1.57M tokens
constexpr uint32_t MFLASH_U_MAX_LOGICAL_BLKS_8M = 2097152U;      // 8.39M tokens
constexpr uint32_t MFLASH_U_MAX_DECODE_FREE = 16384U;

constexpr uint32_t MFLASH_U_FP8_BLOCK_BYTES = 4096U;
constexpr uint32_t MFLASH_U_INT4_BLOCK_BYTES = 2048U;
constexpr uint32_t MFLASH_U_INT4_SCALES_PER_BLK = 16U;
constexpr uint32_t MFLASH_U_SECTOR_BYTES = 4096U;

// Tag & Page Table Encodings (aligned with mflash_cg_v3_exact v10)
constexpr uint32_t MFLASH_U_TAIL_COMPLETED_SLOT = 0xFFFFFFFEU;
constexpr uint32_t MFLASH_U_SRC_TAG_DRAM_BIT = 0x80000000U;
constexpr uint32_t MFLASH_U_SRC_TAG_SPEC_HBM_BIT = 0x40000000U;
constexpr uint32_t MFLASH_U_SRC_TAG_STAGING_BIT = 0x20000000U;
constexpr uint32_t MFLASH_U_SRC_TAG_MASK = 0x1FFFFFFFU;

constexpr int32_t MFLASH_U_SPEC_BID_SSD_OK_BIT = 0x40000000;
constexpr int32_t MFLASH_U_SPEC_BID_MASK = 0x3FFFFFFF;
constexpr int32_t MFLASH_U_PTE_TIER_DRAM_BIT = 0x40000000;
constexpr int32_t MFLASH_U_PTE_SLOT_MASK = 0x3FFFFFFF;

// io_uring capability flags (UnifiedStats::uring_caps)
constexpr uint32_t MFLASH_U_URING_CAP_SQPOLL = 1U << 0;
constexpr uint32_t MFLASH_U_URING_CAP_FIXED_BUF = 1U << 1;
constexpr uint32_t MFLASH_U_URING_CAP_FIXED_FILE = 1U << 2;

// ======================== Core Enums ========================

enum UnifiedProfile : int32_t {
    PROFILE_EXACT = 0,       // SEL_EXACT_TWOPASS + FMT_FP8_4K + IDX_FP8_320B
    PROFILE_APPROX_FP8 = 1,  // SEL_LOOKAHEAD_SINGLE + FMT_FP8_4K + IDX_FP8_320B
    PROFILE_APPROX_INT4 = 2  // SEL_LOOKAHEAD_SINGLE + FMT_SYM_INT4_2K (+ optional Pool-4x)
};

enum SelectionMode : int32_t {
    SEL_EXACT_TWOPASS = 0,
    SEL_LOOKAHEAD_SINGLE = 1
};

// Immutable after mflash_u_create (governs DRAM slot stride and LBA sector packing)
enum PayloadFmt : int32_t {
    FMT_FP8_4K = 0,     // 4096 B/blk in DRAM, 1:1 4 KiB LBA
    FMT_SYM_INT4_2K = 1 // 2048 B/blk in DRAM, 2:1 4 KiB Pair-to-Sector LBA + 32 B scales
};

enum IndexFmt : int32_t {
    IDX_FP8_320B = 0,
    IDX_POOL4_FP4_45B = 1
};

enum EvictionPolicy : int32_t {
    EVICT_2BIT_CLOCK = 0, // 8 B/slot metadata, minimal CPU overhead
    EVICT_EXACT_LRU = 1,
    EVICT_S3_FIFO_LRU = 2 // 15% Probation + 85% Protected + Ghost re-entry
};

enum RouteTier : int32_t {
    ROUTE_IDLE = 0,          // Idle/Prefill pause (suspends 8 io_uring workers)
    ROUTE_HBM_ONLY = 1,
    ROUTE_DIRECT_UVA = 2,
    ROUTE_TRITIER_SPILL = 3
};

// ======================== Aligned Structs & Doorbell ========================

// Deduplicated page-table patch entry (dirty_mark[lidx] guarantees <= 1 entry per lidx per step)
// new_pte == -1 indicates eviction from HBM/DRAM; new_pte >= 0 sets HBM slot or PTE_TIER_DRAM_BIT | slot.
struct alignas(8) PtDelta {
    int32_t lidx;
    int32_t new_pte;
};

struct alignas(8) UnifiedConfig {
    uint32_t abi_version;               // must equal MFLASH_U_ABI_VERSION
    int32_t profile;                    // UnifiedProfile
    int32_t payload_fmt;                // PayloadFmt (fixed at mflash_u_create)
    int32_t index_fmt;                  // IndexFmt
    int32_t dram_policy;                // EvictionPolicy
    uint32_t num_qsa_layers;            // default MFLASH_U_NUM_QSA_LAYERS (10)
    uint32_t max_bs;                    // default <= MFLASH_U_MAX_BS (104)
    uint32_t max_logical_blks;          // 393216 (1.57M) .. 2097152 (8.39M)
    uint32_t hbm_slots_total;           // 4 KiB FP8 slots across all QSA layers
    uint32_t spec_hbm_slots_per_bank;   // 0 disables Phase-1 HBM double buffer
    uint32_t decode_free_per_layer;     // up to MFLASH_U_MAX_DECODE_FREE (16384)
    uint32_t uva_ctas;                  // default 256
    uint32_t io_workers;                // default 8
    uint64_t dram_budget_bytes;         // Pinned NUMA-0 pool size (0 .. 48+ GiB)
    uint64_t nvme_cap_bytes;            // Contiguous backing file size
    uint8_t scales_on_hbm;              // 1 when active pool <= 1.5M, 0 for >4M on DRAM
    uint8_t pad[7];
    const char *nvme_path;
};

struct alignas(8) UnifiedStats {
    uint64_t decode_steps;
    uint64_t hbm_hits;
    uint64_t dram_hits;
    uint64_t spec_hits;
    uint64_t nvme_misses;
    uint64_t spec_ssd_misses;
    uint64_t delta_ssd_misses;
    uint64_t io_spans;
    uint64_t gpu_bypass_steps;
    uint64_t evictions;
    uint64_t ghost_hits;
    uint64_t flush_enqueued;
    uint64_t flush_completed;
    uint64_t timeout_flag;
    int32_t active_route;               // RouteTier
    uint32_t uring_caps;                // bitmask of MFLASH_U_URING_CAP_*
    double uva_wait_ms_avg;
    double io_wait_ms_avg;
    double flush_drain_ms_avg;
    double bg_lru_ms_avg;
};

// Fixed-address pinned mailbox per QSA layer (Touch Bitmap is dynamically allocated outside Doorbell)
struct alignas(4096) UnifiedLayerDoorbell {
    // Phase 2 / Exact control header
    volatile uint64_t posted_seq;
    volatile uint64_t ready_seq;
    uint32_t batch_size;
    volatile uint32_t miss_count;
    volatile uint32_t pt_delta_count;
    volatile uint32_t host_pt_dirty;
    volatile uint32_t touched_dirty_flag;
    uint32_t touched_words;             // bitmap word count in external d_dram_touched_bits[q]
    uint32_t cur_step_pin_id;
    volatile uint32_t timeout_flag;

    // Phase 2 / Exact & Common miss payload
    alignas(16) int32_t req_slots[MFLASH_U_MAX_BS];
    alignas(16) int32_t seq_lens[MFLASH_U_MAX_BS];
    alignas(16) int32_t blk_ids[MFLASH_U_MAX_BS * MFLASH_U_TOPK_BLKS];
    alignas(16) uint32_t miss_dst_slots[MFLASH_U_MAX_MISS_PER_LAYER];
    alignas(16) uint32_t miss_src_tags[MFLASH_U_MAX_MISS_PER_LAYER];
    alignas(16) uint32_t resolved_slots[MFLASH_U_MAX_BS * MFLASH_U_TOPK_BLKS];
    alignas(16) uint32_t valid_blk_counts[MFLASH_U_MAX_BS];
    alignas(16) PtDelta pt_deltas[MFLASH_U_MAX_PT_DELTAS];

    // Phase 1 speculative prefetch fields (SEL_EXACT_TWOPASS, strictly disjoint from Phase 2)
    volatile uint64_t spec_posted_seq;
    volatile uint64_t spec_ready_seq;
    uint32_t spec_batch_size;
    uint32_t spec_k_pre;
    volatile uint32_t spec_miss_count;
    uint32_t spec_pad[3];
    alignas(16) int32_t spec_req_slots[MFLASH_U_MAX_BS];
    alignas(16) int32_t spec_seq_lens[MFLASH_U_MAX_BS];
    alignas(16) int32_t spec_blk_ids[MFLASH_U_MAX_BS * MFLASH_U_TOPK_BLKS];
    alignas(16) uint32_t spec_miss_src[MFLASH_U_DEFAULT_SPEC_HBM_SLOTS];

    // Decode newly generated 4-token block flush ring
    volatile uint64_t slot_flush_seq[MFLASH_U_MAX_BS];
    int32_t flush_req_slots[MFLASH_U_MAX_BS];
    int32_t flush_blk_idx[MFLASH_U_MAX_BS];
    alignas(4096) uint8_t flush_data[MFLASH_U_MAX_BS][MFLASH_U_FP8_BLOCK_BYTES];
};

static_assert(sizeof(PtDelta) == 8, "PtDelta must be 8 bytes");
static_assert(sizeof(UnifiedLayerDoorbell) % 4096 == 0, "UnifiedLayerDoorbell must be 4K aligned");
static_assert(offsetof(UnifiedLayerDoorbell, miss_dst_slots) % 16 == 0, "miss_dst_slots 16B aligned");
static_assert(offsetof(UnifiedLayerDoorbell, resolved_slots) % 16 == 0, "resolved_slots 16B aligned");
static_assert(offsetof(UnifiedLayerDoorbell, pt_deltas) % 16 == 0, "pt_deltas 16B aligned");
static_assert(offsetof(UnifiedLayerDoorbell, spec_blk_ids) % 16 == 0, "spec_blk_ids 16B aligned");
static_assert(offsetof(UnifiedLayerDoorbell, spec_miss_src) % 16 == 0, "spec_miss_src 16B aligned");
static_assert(offsetof(UnifiedLayerDoorbell, flush_data) % 4096 == 0, "flush_data 4K aligned");

// ======================== Contiguous LBA Mapping Helpers ========================

MFLASH_U_HD uint32_t mflash_u_lba_stride(int32_t fmt, uint32_t max_logical_blks) {
    return (fmt == FMT_SYM_INT4_2K) ? (max_logical_blks >> 1) : max_logical_blks;
}

MFLASH_U_HD uint32_t mflash_u_logical_to_lba(
    int32_t fmt,
    uint32_t max_logical_blks,
    int32_t q_idx,
    int32_t lidx,
    uint32_t *out_sub = nullptr
) {
    uint32_t stride = mflash_u_lba_stride(fmt, max_logical_blks);
    if (fmt == FMT_SYM_INT4_2K) {
        if (out_sub) *out_sub = static_cast<uint32_t>(lidx) & 1U;
        return static_cast<uint32_t>(q_idx) * stride + (static_cast<uint32_t>(lidx) >> 1);
    }
    if (out_sub) *out_sub = 0U;
    return static_cast<uint32_t>(q_idx) * stride + static_cast<uint32_t>(lidx);
}

MFLASH_U_HD void mflash_u_lba_to_logical_base(
    int32_t fmt,
    uint32_t max_logical_blks,
    uint32_t lba,
    int32_t *out_q_idx,
    int32_t *out_lidx_even
) {
    uint32_t stride = mflash_u_lba_stride(fmt, max_logical_blks);
    uint32_t q = lba / stride;
    uint32_t rem = lba % stride;
    *out_q_idx = static_cast<int32_t>(q);
    *out_lidx_even = static_cast<int32_t>((fmt == FMT_SYM_INT4_2K) ? (rem << 1) : rem);
}

// ======================== Unified C ABI ========================

#ifdef __cplusplus
extern "C" {
#endif

void mflash_u_set_fp8_lut(const uint16_t *h_lut_256);
void *mflash_u_create(const UnifiedConfig *cfg, uint64_t d_hbm_pool_ptr, uint64_t d_tail_kv_ptr);
void mflash_u_destroy(void *handle);
void mflash_u_reset_all(void *handle);
void mflash_u_set_idle(void *handle, int idle);

// Note: PayloadFmt is fixed at mflash_u_create; changing SelectionMode/EvictionPolicy requires prior reset_all.
int mflash_u_set_profile(void *handle, UnifiedProfile profile, IndexFmt idx_fmt, EvictionPolicy policy);
void mflash_u_set_runtime_knobs(
    void *handle,
    float residency_bias,
    float spec_bonus_scale,
    int32_t k_pre,
    uint32_t max_spec_ssd_blks,
    int32_t max_gap_p1,
    int32_t max_gap_p2
);

// Request Lifecycle & Prefill I/O (internally uses 4K aligned pinned bounce buffer & syncs stream_ptr before O_DIRECT)
int mflash_u_register_request(void *handle, int32_t req_slot, uint32_t expected_tokens, int32_t base_override);
int mflash_u_write_prefill(
    void *handle,
    int32_t req_slot,
    int q_idx,
    uint32_t start_blk,
    uint32_t n_blks,
    uint64_t d_fp8_blks_ptr,
    uint64_t stream_ptr
);
void mflash_u_add_prefill_hotness(
    void *handle,
    int32_t req_slot,
    int q_idx,
    const uint32_t *h_blk_counts,
    uint32_t n_blks,
    uint32_t weight
);
int mflash_u_read_selected_prefill(
    void *handle,
    int32_t req_slot,
    int q_idx,
    const int32_t *h_bids,
    uint32_t n_bids,
    uint64_t d_out_bf16_ptr,
    uint64_t stream_ptr
);

// Decode Route Setup (returns active RouteTier) & Full CUDA Graph Hooks
int mflash_u_prepare_decode(
    void *handle,
    const int32_t *active_req_slots,
    int num_reqs,
    int reserve_decode_blks_per_req,
    int force_spill_mode
);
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
);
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
);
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
);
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
);

// Session Persistence & Telemetry
int mflash_u_save_session(void *handle, int32_t req_slot, const char *meta_path);
int mflash_u_load_session(
    void *handle,
    int32_t req_slot,
    const char *meta_path,
    int32_t expected_max_tokens
);
void mflash_u_drain_flushes(void *handle);
void mflash_u_reset_stats(void *handle);
void mflash_u_get_stats(void *handle, UnifiedStats *out_stats);

#ifdef __cplusplus
}
#endif
