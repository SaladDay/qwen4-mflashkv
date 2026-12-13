#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define MFLASH_U_HD __host__ __device__ __forceinline__
#else
#define MFLASH_U_HD inline
#endif

// ======================== ABI & Architectural Constants ========================

constexpr uint32_t MFLASH_U_ABI_VERSION = 2U;
constexpr int MFLASH_U_NUM_QSA_LAYERS = 10;
constexpr int MFLASH_U_MAX_BS = 104;
constexpr int MFLASH_U_TOPK_BLKS = 512;
constexpr int MFLASH_U_STAGING_BANKS = 2;
constexpr int MFLASH_U_MAX_MISS_PER_LAYER = MFLASH_U_MAX_BS * (MFLASH_U_TOPK_BLKS + 2); // 53,456
constexpr int MFLASH_U_MAX_PT_DELTAS = 2 * MFLASH_U_MAX_MISS_PER_LAYER;                // 106,912
constexpr uint32_t MFLASH_U_DEFAULT_MAX_LOGICAL_BLKS = 393216U;  // 1.57M tokens
constexpr uint32_t MFLASH_U_MAX_LOGICAL_BLKS_8M = 2097152U;      // 8.39M tokens
constexpr uint32_t MFLASH_U_MAX_DECODE_FREE = 16384U;

constexpr uint32_t MFLASH_U_FP8_BLOCK_BYTES = 4096U;
constexpr uint32_t MFLASH_U_SECTOR_BYTES = 4096U;

// Tag & Page Table Encodings (Unified 4 KiB FP8 3-Tier Exclusive L1/L2/NVMe Cache)
constexpr uint32_t MFLASH_U_TAIL_COMPLETED_SLOT = 0xFFFFFFFEU;
constexpr uint32_t MFLASH_U_SRC_TAG_DRAM_BIT = 0x80000000U;
constexpr uint32_t MFLASH_U_SRC_TAG_STAGING_BIT = 0x20000000U;
constexpr uint32_t MFLASH_U_SRC_TAG_MASK = 0x1FFFFFFFU;

constexpr int32_t MFLASH_U_PTE_TIER_DRAM_BIT = 0x40000000;
constexpr int32_t MFLASH_U_PTE_SLOT_MASK = 0x3FFFFFFF;

// io_uring capability flags (UnifiedStats::uring_caps)
constexpr uint32_t MFLASH_U_URING_CAP_SQPOLL = 1U << 0;
constexpr uint32_t MFLASH_U_URING_CAP_FIXED_BUF = 1U << 1;
constexpr uint32_t MFLASH_U_URING_CAP_FIXED_FILE = 1U << 2;

// ======================== Internal Telemetry Tier State ========================

enum CacheTierState : int32_t {
    CACHE_IDLE = 0,           // Idle/Prefill pause (suspends 8 io_uring workers)
    CACHE_RESIDENT_L1 = 1,    // Active working set fits in L1 GPU HBM
    CACHE_RESIDENT_L1_L2 = 2, // Active working set fits in L1 HBM U L2 DRAM (Direct-UVA)
    CACHE_SPILL_NVME = 3      // Full L1 HBM -> L2 DRAM -> NVMe SSD tiering
};

// ======================== Aligned Structs & Doorbell ========================

// Deduplicated page-table patch entry (dirty_mark[lidx] guarantees <= 1 entry per lidx per step)
// new_pte == -1 indicates eviction from L1/L2; new_pte >= 0 sets L1 HBM slot or PTE_TIER_DRAM_BIT | L2 slot.
struct alignas(8) PtDelta {
    int32_t lidx;
    int32_t new_pte;
};

struct alignas(8) UnifiedConfig {
    uint32_t abi_version;               // must equal MFLASH_U_ABI_VERSION (2U)
    uint32_t num_qsa_layers;            // default MFLASH_U_NUM_QSA_LAYERS (10)
    uint32_t max_bs;                    // default <= MFLASH_U_MAX_BS (104)
    uint32_t max_logical_blks;          // 393216 (1.57M) .. 2097152 (8.39M)
    uint32_t hbm_slots_total;           // 4 KiB FP8 L1 HBM slots across all QSA layers
    uint32_t decode_free_per_layer;     // up to MFLASH_U_MAX_DECODE_FREE (16384)
    uint32_t uva_ctas;                  // default 256
    uint32_t io_workers;                // default 8
    uint64_t dram_budget_bytes;         // Pinned NUMA-0 L2 DRAM KV pool size (0 .. 48+ GiB)
    uint64_t nvme_cap_bytes;            // Contiguous backing NVMe file size
    const char *nvme_path;
};

struct alignas(8) UnifiedStats {
    uint64_t decode_steps;
    uint64_t hbm_hits;
    uint64_t dram_hits;
    uint64_t nvme_misses;
    uint64_t io_spans;
    uint64_t gpu_bypass_steps;
    uint64_t evictions;
    uint64_t flush_enqueued;
    uint64_t flush_completed;
    uint64_t timeout_flag;
    int32_t active_tier;                // CacheTierState
    uint32_t uring_caps;                // bitmask of MFLASH_U_URING_CAP_*
    double uva_wait_ms_avg;
    double io_wait_ms_avg;
    double flush_drain_ms_avg;
    double bg_lru_ms_avg;
};

// ======================== Unified N-gram SSD Cache ABI ========================

constexpr uint32_t MFLASH_U_NGRAM_ROW_DIM = 128U;
constexpr uint32_t MFLASH_U_NGRAM_ROW_BYTES = 128U;
constexpr uint32_t MFLASH_U_NGRAM_WAYS = 4U;
constexpr uint32_t MFLASH_U_NGRAM_MAX_DECODE_ROWS = 8192U;
constexpr uint32_t MFLASH_U_NGRAM_STAGING_BYTES = 8U * 1024U * 1024U; // 8 MiB io_uring fixed buffer
constexpr uint32_t MFLASH_U_NGRAM_ROWS_PER_SECTOR = MFLASH_U_SECTOR_BYTES / MFLASH_U_NGRAM_ROW_BYTES; // 32

struct alignas(8) UnifiedNgramStats {
    uint64_t gathers;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t unique_sectors_read;
    uint64_t io_spans;
    uint64_t evictions;
    uint64_t prefill_gathers;
    uint64_t decode_gathers;
    uint64_t timeout_flag;
    uint64_t cache_slots;
    uint64_t num_rows;
    int32_t attached;
    uint32_t pad;
    double io_wait_ms_avg;
};

// Fixed-address pinned mailbox per QSA layer (Touch Bitmap is dynamically allocated outside Doorbell)
struct alignas(4096) UnifiedLayerDoorbell {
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

    alignas(16) int32_t req_slots[MFLASH_U_MAX_BS];
    alignas(16) int32_t seq_lens[MFLASH_U_MAX_BS];
    alignas(16) int32_t blk_ids[MFLASH_U_MAX_BS * MFLASH_U_TOPK_BLKS];
    alignas(16) uint32_t miss_dst_slots[MFLASH_U_MAX_MISS_PER_LAYER];
    alignas(16) uint32_t miss_src_tags[MFLASH_U_MAX_MISS_PER_LAYER];
    alignas(16) uint32_t resolved_slots[MFLASH_U_MAX_BS * MFLASH_U_TOPK_BLKS];
    alignas(16) uint32_t valid_blk_counts[MFLASH_U_MAX_BS];
    alignas(16) PtDelta pt_deltas[MFLASH_U_MAX_PT_DELTAS];

    // Decode newly generated 4-token block flush ring
    volatile uint64_t slot_flush_seq[MFLASH_U_MAX_BS];
    int32_t flush_req_slots[MFLASH_U_MAX_BS];
    int32_t flush_blk_idx[MFLASH_U_MAX_BS];
    alignas(4096) uint8_t flush_data[MFLASH_U_MAX_BS][MFLASH_U_FP8_BLOCK_BYTES];
};

static_assert(sizeof(PtDelta) == 8, "PtDelta must be 8 bytes");
static_assert(sizeof(UnifiedConfig) == 56, "UnifiedConfig must be 56 bytes");
static_assert(sizeof(UnifiedStats) == 120, "UnifiedStats must be 120 bytes");
static_assert(sizeof(UnifiedNgramStats) == 104, "UnifiedNgramStats must be 104 bytes");
static_assert(sizeof(UnifiedLayerDoorbell) % 4096 == 0, "UnifiedLayerDoorbell must be 4K aligned");
static_assert(offsetof(UnifiedLayerDoorbell, miss_dst_slots) % 16 == 0, "miss_dst_slots 16B aligned");
static_assert(offsetof(UnifiedLayerDoorbell, resolved_slots) % 16 == 0, "resolved_slots 16B aligned");
static_assert(offsetof(UnifiedLayerDoorbell, pt_deltas) % 16 == 0, "pt_deltas 16B aligned");
static_assert(offsetof(UnifiedLayerDoorbell, flush_data) % 4096 == 0, "flush_data 4K aligned");

// ======================== Contiguous LBA Mapping Helpers ========================

MFLASH_U_HD uint32_t mflash_u_lba_stride(uint32_t max_logical_blks) {
    return max_logical_blks;
}

MFLASH_U_HD uint32_t mflash_u_logical_to_lba(uint32_t max_logical_blks, int32_t q_idx, int32_t lidx) {
    return static_cast<uint32_t>(q_idx) * max_logical_blks + static_cast<uint32_t>(lidx);
}

MFLASH_U_HD void mflash_u_lba_to_logical_base(
    uint32_t max_logical_blks,
    uint32_t lba,
    int32_t *out_q_idx,
    int32_t *out_lidx
) {
    *out_q_idx = static_cast<int32_t>(lba / max_logical_blks);
    *out_lidx = static_cast<int32_t>(lba % max_logical_blks);
}

// ======================== Unified C ABI (v2) ========================

#ifdef __cplusplus
extern "C" {
#endif

void mflash_u_set_fp8_lut(const uint16_t *h_lut_256);
void *mflash_u_create(const UnifiedConfig *cfg, uint64_t d_hbm_pool_ptr, uint64_t d_tail_kv_ptr);
void mflash_u_destroy(void *handle);
void mflash_u_reset_all(void *handle);
void mflash_u_set_idle(void *handle, int idle);

void mflash_u_set_runtime_knobs(void *handle, float residency_bias, int32_t max_gap);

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

// Decode Cache Setup (returns internal CacheTierState) & Full CUDA Graph Hooks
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
    uint64_t d_scores_ptr,
    uint64_t d_cand_bids_ptr,
    uint64_t d_req_slots_ptr,
    uint64_t d_seq_lens_ptr,
    uint64_t stream_ptr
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

// Unified 4-Way N-gram SSD Cache
int mflash_u_ngram_attach(
    void *handle,
    const char *ngram_ssd_path,
    uint64_t num_rows,
    uint64_t cache_bytes,
    int32_t *out_attached
);
int mflash_u_ngram_gather_async(
    void *handle,
    const int64_t *d_row_ids,
    void *d_out_bf16,
    uint32_t n_rows,
    int32_t is_prefill,
    uintptr_t stream_ptr
);
void mflash_u_ngram_reset_stats(void *handle);
void mflash_u_ngram_get_stats(void *handle, UnifiedNgramStats *out);

// Speculative Verification & Commit
int mflash_u_verify_init(void *handle, uint32_t max_verify_rows, uint32_t verify_dram_hbm_slots);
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
);
void mflash_u_commit_verify_tokens(
    void *handle,
    int bs,
    int K,
    uint64_t d_req_slots_ptr,
    uint64_t d_prefix_lens_ptr,
    uint64_t d_commit_lens_ptr,
    uint64_t stream_ptr
);

#ifdef __cplusplus
}
#endif
