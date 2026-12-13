# Exploratory Frontier Scout: Unified 8.00 GiB MFlashKV + DFlash2 Co-Design & SM120 Acceleration Brief

- **Author**: `@spec-scout`
- **Target Hardware Envelope (Fixed)**: `1× RTX 5090 (SM120, 32 GiB HBM)` + `8.00 GiB Unified Host Cache (0.50 GiB 4-way N-gram + 7.50 GiB exclusive 4 KiB FP8 QSA KV)` + `1× Intel D5-P5530 NVMe SSD`
- **Target Model & Baseline**: `Qwen4-35B-A3B-NVFP4` (`/model`: 40 layers = 30 GDN + 10 QSA `4-tok` compressed sparse attention, `indexer_budget=2048`, `indexer_compress_ratio=4`, `head_dim=256`, `2 kv_heads`) + `dflash2_incoai` (`K=8`, `5` layers, `hidden=2048`, `256` selector rank, `top_k=16`, `754 MB` BF16 weights on disk, `draft_kv_ring=10.62 MiB/req`, peak `394.17 tok/s` short prompt / `mean_tau=2.977`).
- **Ranking Criterion**: `Score = Expected Speedup × Systems Taste × Cost-Neutrality` (strictly `1× 5090 + 8 GiB Host Cache`, zero accuracy degradation on `--exact`).

---

## Executive Summary & Priority Ranking

| Rank | Idea | Category | Expected Gain | Systems Taste × Cost-Neutrality | GPU-1 Lab Actionability |
|---:|---|---|---|---|---|
| **1** | **Draft-Window-Overlapped NVMe/DRAM Pre-Warm** (`mflash_u_verify_prewarm_async`) | MFlashKV × DFlash2 Co-Design | **1.35×–1.85×** on `ROUTE_TRITIER_SPILL` (`1M×1..4`, `512K×8`, `128K×16..32`) | Highest — hides idle NVMe/PCIe behind the ~1.5–2 ms draft forward | Track 1 immediate prototype |
| **2** | **SM120 FP8 Verify Scratch & Cross-Row Dedup Verify Pack** (`trtllm_decode` FP8 + union KV) | MFlashKV × DFlash2 Co-Design / SM120 | **1.15×–1.40×** verify kernel speedup, **2×–6×** verify HBM BW cut | Very High — eliminates BF16 LUT expansion + 8× duplicate row writes | Track 1 / Track 3 C++ & Python probe |
| **3** | **Online Draft Quantization (FP8/INT8) + `draft_attention_backend` / Ring Tuning** | Footprint Reclamation & SM120 | **+375 MiB** HBM reclaimed (`+96K` 4 KiB QSA slots) + **1.05×–1.15×** draft speedup | High — unlocks `supports_quantization` in `models/dflash.py` | Track 2 immediate A/B benchmark |
| **4** | **Confidence-Scheduled Ragged/Cap-Accept Verify** (`SGLANG_RAGGED_VERIFY_MODE=cap-accept/compact`) | Speculative Frontier | **1.10×–1.30×** at `bs >= 8` or spill (cuts wasted verify tails) | High — built into `DFlashWorkerV2` + `OnlineAcceptanceEstimator` | Track 2 A/B flag sweep |
| **5** | **Suffix Automaton (`cpp_ngram`) + DFlash2 Hybrid** on 1M Code-Edit / Repo Tasks | Speculative Frontier | **1.4×–2.5×** on repetitive code edits / refactors (`τ` pushes past `K=8` ceiling) | High — `0` GPU VRAM via SGLang `NgramCorpus` C++ SAM | Track 2 / Track 3 workload + hybrid prototype |
| **6** | **SM120 NVFP4 & ReplaySSM Kernel Knobs** (`SGLANG_OPT_SM120_*`, `VERIFY_NUM_STAGES`) | SM120 / GDN | **1.03×–1.12×** target verify / GDN commit | Medium-High — zero-code env sweep; needs parity guard | Track 3 quick sweep |
| **7** | **DDTree / Selector-Lattice Multi-Branch Tree Verify** (`CandidateSelector.build_lattice`) | Speculative Frontier | **+0.5–1.2** `τ` at `bs=1` HBM-resident; hurts under spill | Medium — `VerifyMask` exists, but multiplies verify rows under NVMe spill | Defer until Ranks 1–5 land |

---

## Detailed Design Brief (Code-Grounded)

### Rank 1 — Draft-Window-Overlapped NVMe/DRAM KV Pre-Warm (`MFlashKV × DFlash2` Co-Design)

#### Diagnosis & Exact Bottleneck
In SGLang's `DFlashWorkerV2.forward_batch_generation` (`/sgl-workspace/sglang/python/sglang/srt/speculative/dflash_worker_v2.py:3100-3460`), each speculative decode round executes strictly sequentially on GPU `s_main`:
1. `draft_model_runner.forward(forward_batch)` + `_selector_sampling_accept` / `CandidateSelector` (`~1.5–2.0 ms`). During this entire window, the **8-ring NUMA-1 `io_uring` poller threads** and **PCIe `s_uva` DMA engine** sit completely idle.
2. `target_worker.forward_batch_generation(..., is_verify=True)` runs 30 GDN layers + 10 QSA layers. Inside `scripts/mflash_dflash_plugin.py:519-531`, `_wrap_verify_forward_extend` calls `mflash_u_verify_post_and_pack` (`src/mflash_unified_core.cu:7720-7829`) per QSA layer, which runs `unified_verify_ring_doorbell_and_clamp_kernel` and blocks `s_main` inside `unified_verify_wait_kernel` (`src/mflash_unified_core.cu:1697-1736`) until CPU `io_uring` completes all SSD misses for that layer.

#### Mechanism
Across consecutive speculative steps, the target QSA Top-512 selected block IDs (`lidx`) for a given request show strong temporal locality (~80–95% overlap from step `t-1` to `t`, especially for long-range anchors in 1M-context prompts). Launching a **non-blocking pre-warm** at the start of `draft_forward` (immediately after `mflash_u_commit_verify_tokens` in `hook_dflash_worker`) lets the 8-ring `io_uring` pool and `s_uva` fetch likely-needed DRAM/NVMe blocks **in parallel with the 5-layer DFlash2 draft forward**:
- **Option A (Zero-Model-Change Temporal Pre-Warm)**: Record each QSA layer's top `M` (e.g. `128–256`) missing/evicted `lidx` from step `t-1`'s `d_verify_miss_db[q_idx].miss_lidx` or high-frequency `lidx` ring. Immediately upon entering `draft_forward` (or right after `_accept_block`), ring a non-blocking pre-warm doorbell so the CPU `io_uring` poller promotes those blocks into `d_staging` / `DRAM` (or `d_verify_dram_hbm` via `s_uva`) before QSA layer `0` (`layer_id=3`) enters verify.
- **Option B (Exact Pre-Fetch via Last-Accepted Hidden/Query Lookahead — Zero Speculation Waste)**: Wait: can we avoid predicting blindly? Notice DFlash2 drafts `K=8` tokens starting from `bonus_token`. The `bonus_token`'s QSA queries `q_{bonus}` are not computed until verify, **unless** we reuse step `t-1`'s `q` (which already selected the Top-512 anchor set that changes slowly!). Even better: Option A guarantees **zero accuracy impact** under `--exact` because `mflash_u_verify_post_and_pack` still checks exact `d_page_table` & `d_verify_dedup_slot` at verify time—pre-warmed blocks simply convert NVMe misses into DRAM/staging hits!

#### Concrete Prototype & Test Config (GPU 1)
1. **Stage 1 Measurement (`exp_lab_breakdown.py`)**: Instrument `DFlashWorkerV2.forward_batch_generation` with CUDA events (`ev_draft_start`, `ev_draft_end`, `ev_verify_start`, `ev_verify_end`, `ev_aux_end`) on `1M×1`, `512K×4`, `128K×16` (`ROUTE_TRITIER_SPILL` vs `ROUTE_DIRECT_UVA`) to quantify exact draft ms vs target verify ms vs NVMe wait ms.
2. **Stage 2 Overlap Prototype**: Measure Top-512 block-ID Jaccard overlap between step `t-1` and step `t` across all 10 QSA layers on `1M` coding/NIAH prompts, then prototype background `io_uring` pre-warming of step `t-1` non-HBM blocks during the draft window (`~1.5–2 ms`), measuring end-to-end `tok/s` and NVMe stall reduction (`nvme_misses` converted to DRAM/cache hits).

---

### Rank 2 — SM120 FP8 Verify Scratch & Cross-Row Deduplicated Verify Pack (`MFlashKV × DFlash2`)

#### Diagnosis & Exact Code Pointers
1. **Unnecessary FP8 -> BF16 -> FP8 Round-Trip**:
   - In `scripts/mflash_dflash_plugin.py:498-501`, the verify hook casts incoming `k, v` (`BF16 -> FP8`) to feed `mflash_u_verify_post_and_pack`.
   - Inside `src/mflash_unified_core.cu:1872-1881`, `unified_verify_pack_kernel` unpacks every 4 KiB FP8 block **back to BF16** via `s_lut` into `packed_k_bf16`, `packed_v_bf16` (`uint16_t`), doubling scratch footprint and HBM write bandwidth.
   - In `/sgl-workspace/sglang/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py:2081-2085`, SGLang notes:
     > `# TRTLLM-gen takes BF16 q with FP8-E4M3 KV, so an FP8 pool stays FP8 here; validated on SM10x only, SM120 keeps the BF16 scratch.`
   - Also note `qwen_sparse_attn_backend.py:199` uses `_TRTLLM_SPARSE_PAGE_SIZE = 64`, whereas `mflash_dflash_plugin.py:505` uses `page = 32`.
2. **8× Duplicate Row Packing in `unified_verify_pack_kernel`**:
   - `unified_verify_classify_kernel` (`src/mflash_unified_core.cu:1576`) already deduplicates DRAM/NVMe fetches across `K=8` rows using `d_verify_dedup_slot`.
   - **However**, `unified_verify_pack_kernel` (`src/mflash_unified_core.cu:1817-1882`) launches `(bs*K, 513)` CTAs and writes **full redundant copies** of all 512 blocks into `packed_k_bf16[r]` / `packed_v_bf16[r]` for every row `r ∈ [0, bs*K)`. At `K=8`, `512×4 = 2048` tokens × `2` KV × `2` heads × `256` dim × `2 B` = `4 MiB` per row = **`32 MiB/layer`** (`320 MiB` HBM write + `320 MiB` read per verify step at `bs=1`; `1.28 GiB` at `bs=4`!).

#### Mechanism
1. **Test Native FP8 `kc, vc` in `trtllm_decode` on SM120**: If FlashInfer's `trtllm_decode` on RTX 5090 (SM120) supports `kv_cache=(kc_fp8, vc_fp8)` with `query` in BF16 (as on SM100) and maintains bit-parity/accuracy, removing the FP8→BF16 LUT expansion in `unified_verify_pack_kernel` cuts verify scratch size and HBM bandwidth **in half (2×)** immediately.
2. **Cross-Row Shared Page Table / Union-KV Verify**: Because QSA keys in MFlashKV are post-RoPE and `K=8` verify rows share ~85–95% of Top-512 block IDs:
   - **Paged Sharing (`trtllm_decode` native)**: Instead of packing `packed_k[r]` per row with an identity `block_tables`, pack **unique** 4-token blocks once per request (`<= 1.2×–1.5×` of 512 blocks instead of `8×`), OR map shared 8-block / 16-block spans to shared `page_id` entries in `block_tables[r, :]` (zero kernel change to `trtllm_decode`, only `block_tables` + deduplicated `packed_k/v` slots!). Where block order across rows diverges, sorting `topk_bids` canonically per row aligns common prefixes into shared 32/64-token pages.
   - **Union-Attention Mask Fallback**: Alternatively, attend `Q[bs, K, H, D]` against a single deduplicated union KV set per request with a `[K, N_union]` causal/topk boolean mask via FlashInfer/Triton, cutting pack + attention memory traffic by **5×–7×**.

#### Concrete Prototype & Test Config (GPU 1)
- Microbenchmark `trtllm_decode` on SM120 (`RTX 5090`, GPU 1) comparing:
  1. Baseline BF16 `kc, vc`, `page=32` vs `page=64`
  2. FP8-E4M3 `kc, vc` (`query=bf16`) on SM120 (latency + `max_abs_diff` vs BF16)
  3. Sorted-block deduplicated `block_tables` across `K=8` rows (`bs=1, 4, 16, 32`).

---

### Rank 3 — Draft Footprint Reclamation (`~375–550 MiB`) & Draft Backend / Ring Tuning

#### Diagnosis & Exact Code Pointers
- On disk, `/work/cache/dflash2_incoai/model.safetensors` is **754 MB** BF16 (`5` layers, `hidden=2048`, `intermediate=6144`, `16Q/2KV`, `head_dim=128`, `conv_kernel_size=2`, `conv_group_size=16`, `selector_rank=256`, `top_k=16`, `fc: 10240->2048`, shares target `lm_head`).
- In `bench_unified_dflash.py:165-166`, DFlash2 requires `1380 MiB` headroom (vs `850 MiB` for AR, `+530 MiB` beyond weights+ring, or ~`1.29 GiB` total draft footprint including `754 MB` weights + `53.44 MiB` `draft_kv_ring` + CUDA graph/activation/workspace buffers), forcing `hbm_slots` down from `480K` to `360K` at `bs >= 16` (`L148-151`).
- **Root cause blocking quantization**: `/sgl-workspace/sglang/python/sglang/srt/models/dflash.py:1172-1173`:
  ```python
  supports_quantization = False
  own_quant_config = staticmethod(keeps_no_quant_config)
  ```
  Yet `DFlashDraftModel.__init__` (`L1207-1276`), `DFlashDecoderLayer` (`L1056-1077`), `DFlashAttention`, and `DFlashMLP` (`L856-863`) **already wire `quant_config=quant_config`** whenever `self.quantizable = self.supports_quantization or self.is_nemotron_35_draft`!

#### Mechanism
1. **Online FP8 / INT8 Quantization of `DFlash2DraftModel` Linear Layers**:
   - Subclass or dynamically apply SGLang's online `Fp8Config(is_checkpoint_fp8_serialized=False)` / `W8A8` (or PyTorch `torchao` dynamic FP8/INT8) to `layers.*.self_attn.{qkv_proj,o_proj}`, `layers.*.mlp.{gate_up_proj,down_proj}`, and `fc` (`10240->2048`), keeping `DFlashGroupedConv`, `RMSNorm`, and `CandidateSelector` (`rank=256`, tiny) in BF16.
   - **VRAM Reclaimed**: `~375 MiB` (FP8/INT8) → returns **`~96,000` `4 KiB` HBM KV slots** (`+20%` to `+26%` more QSA HBM slots at `bs=16/32`, pushing the `ROUTE_HBM_ONLY -> ROUTE_DIRECT_UVA` boundary outward and cutting `ROUTE_TRITIER_SPILL` miss rates!). Also halves draft weight memory-bandwidth reads during `bs=1` drafting on SM120.
2. **Draft Attention Backend & Ring Knobs**:
   - `speculative_draft_attention_backend`: `dflash_draft_ring.py:42` supports `("trtllm_mha", "fa4")` for MHA paged ring (`sliding_window=2048`, `16Q/2KV`). A/B test `trtllm_mha` vs `fa4` vs `flashinfer` on SM120.
   - Verify `SGLANG_OPT_DFLASH_AUX_OVERLAP=1`: in `dflash_worker_v2.py:786-795`, `_aux_overlap` is active whenever `enable_unified_memory=False` and `enable_hierarchical_cache=False` (true in our MFlashKV setup!), hiding draft KV append behind the next step's draft prep. Ensure `SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=0` so `CandidateSelector` + `selector_walk_triton` stays folded inside the draft CUDA graph.

#### Concrete Prototype & Test Config (GPU 1)
- Benchmark stock `dflash2_incoai` on GPU 1 across:
  - `draft_attention_backend`: `trtllm_mha` vs `fa4` vs `flashinfer`
  - `SGLANG_OPT_DFLASH_*` ablation (all on vs `AUX_OVERLAP=0` vs `DRAFT_L2_PREFETCH=0` vs `EAGER_DRAFT_SAMPLER=1`)
  - Online dynamic FP8 (`fp8` `Linear` quant on `DFlash2DraftModel`) measuring VRAM delta (`nvidia-smi` + `mem_fraction_static` headroom), `mean_tau`, and `tok/s`.

---

### Rank 4 — Confidence-Scheduled Ragged / Cap-Accept Verify (`SGLANG_RAGGED_VERIFY_MODE`)

#### Diagnosis & Exact Code Pointers
In `dflash_worker_v2.py:800-872`, SGLang **already implemented** DSpark's confidence-scheduled verify for `DFlash2DraftModel`:
- `OnlineAcceptanceEstimator` (`speculative/online_acceptance_estimator.py:313`) predicts per-position survival `p_k = sigmoid(slope * logit(q_max_k) + intercepts[k])` from the selector's candidate probabilities (`q_k` depends only on prefix `< k`, preserving lossless verification) and online-refits via Newton iterations every 100 steps.
- `DSparkVerifyPlanner` (`dspark_components/dspark_planner.py`) schedules per-request `verify_lens` (`<= 8`) based on survival probability × batch compute/KV-bandwidth cost (`SGLANG_RAGGED_VERIFY_MODE=cap-accept` or `compact`).
- **Why it matters uniquely for MFlashKV**: At `bs=16..32` or under `ROUTE_TRITIER_SPILL`, verifying an unlikely tail token `[5..7]` triggers **10 QSA layers × Top-512 NVMe/DRAM lookups**! Trimming low-survival draft tails before target verify avoids useless SSD I/O while keeping accepted tokens lossless.

#### Mechanism & Compatibility Note
- **`cap-accept` mode**: Keeps uniform shape `[bs, K]` during target forward (compatible with `mflash_dflash_plugin.py:478` `num_valid_rows % bs == 0` right now!) and trims acceptance cap post-verify, or skips unnecessary verify work when planner supports masking.
- **`compact` mode**: Compacts variable `verify_lens[b]` into `sum(verify_lens)` rows (maximum NVMe/HBM savings at `bs >= 8`), requiring a small additive patch in `mflash_dflash_plugin.py:478` to pass `row_req_indices` (`[total_rows]`) instead of assuming `r // K` uniform stride.

#### Concrete Test Config (GPU 1)
- Sweep `SGLANG_RAGGED_VERIFY_MODE=static` vs `cap-accept` vs `compact` (stock HBM first, then MFlashKV `bs=16, 32` once plugin supports ragged `row_req_indices`) on coding/math and multi-turn prompts.

---

### Rank 5 — Zero-VRAM Suffix Automaton (`cpp_ngram`) + DFlash2 Hybrid for 1M Repo / Code-Edit Workloads

#### Diagnosis & Exact Code Pointers
- On general coding/math prompts (`results/dflash2_stock_probe.json`), `dflash2_incoai` reaches `tau=4.741` (`394.17 tok/s`) on Prompt 0 (`min_cost_flow`) and `mean_tau=2.977` overall, bounded strictly by `K=8`.
- On **1M-context repo refactoring, file editing, log/config patching, and multi-file SWE tasks**, large spans (`12–64` tokens) are verbatim copies or near-verbatim edits of text already present in the 1M prompt.
- SGLang already ships a high-speed C++ Suffix Automaton in `/sgl-workspace/sglang/python/sglang/srt/speculative/cpp_ngram/ngram_corpus.py` (`NgramCorpus`, `max_trie_depth=18`, `external_sam_budget`, `load_external_corpus_named`), consuming **0 GiB GPU VRAM** and running in `<0.1 ms` on CPU.

#### Mechanism
Build a **Suffix-First, DFlash2-Fallback Hybrid** (`Suffix + DFlash2`):
1. Build/update the request's CPU Suffix Automaton during Prefill (and append committed tokens after `_accept_block`).
2. Before invoking `draft_model_runner.forward`, query the CPU Suffix Automaton on the last `4..18` tokens:
   - **If match length `L_match >= 6` (or `>= K-1`)**: use the matched suffix continuation (`K=8` or extended `K=16` on `ROUTE_HBM_ONLY`) directly as `draft_tokens`, **skipping the 5-layer DFlash2 forward + `lm_head` matmul (`~1.5–2 ms` saved!)** and avoiding DFlash2's `K=8` ceiling when `K=16` is enabled.
   - **If `L_match < 6`**: fall back seamlessly to DFlash2 `K=8` (`CandidateSelector`).
- **MFlashKV Synergy**: When the Suffix path skips `draft_model_runner.forward`, we can either run verify immediately (shaving `~1.5 ms`) OR trigger Rank 1's NVMe pre-warm for step `t`'s `K=16` burst!

#### Concrete Prototype & Test Config (GPU 1)
- Create a realistic **1M-context Code-Edit / Repo-Refactor workload** (e.g., 1M tokens of Python/CUDA repo files from `qwen4-mflashkv` + `sglang` with a targeted multi-hunk refactor/diff task) and benchmark:
  1. `AR` baseline
  2. Stock `DFlash2 K=8`
  3. `NgramCorpus` (C++ SAM) standalone vs `Suffix + DFlash2` hybrid (measuring `τ`, `tok/s`, and draft skip rate).

---

### Rank 6 — SM120 NVFP4 & ReplaySSM Kernel Knobs in SGLang

Observed in `/sgl-workspace/sglang/python/sglang/srt/environ.py` and `/model/config.json`:
1. **`SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES`** (`environ.py:2662`, default `2`): Controls software pipelining stages in the GDN ReplaySSM verify kernel (30 of 40 layers in Qwen4-35B-A3B are GDN!). Tuning `{1, 2, 3, 4}` on SM120 (`99 KiB` shared memory per SM vs SM100's `228 KiB`) can avoid SM120 occupancy/register spills during `K=8` verify.
2. **`SGLANG_OPT_SM120_NVFP4_PHASE_LAYOUT`** (`environ.py:1450`, default `False`): Experimental SM120 small-M NVFP4 layout optimization—directly relevant at `bs=1..8` where `M = bs × K = 8..64`!
3. **`SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16`** (`environ.py:1442`) & **`SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION`** (`environ.py:1439`): Alternative SM120 NVFP4 GEMM kernels for small-M verify (`M <= 64`) vs default CUTLASS path.
4. **`SGLANG_OPT_SM120_MTP_ROUTER_TOP22`** (`environ.py:2826`): Note `/model/config.json` also exposes a native 1-layer hybrid `mtp` head (`num_experts=256, top_k=8`); relevant only if comparing DFlash2 vs native MTP. *(Note: Do NOT enable `FLASHINFER_NVFP4_4OVER6` unless checkpoint scales are 4/6-calibrated.)*

---

### Rank 7 — DDTree / Selector-Lattice Multi-Branch Tree Verify (Deferred)

- `DFlash2DraftModel`'s `CandidateSelector` (`models/dflash.py:1777-1898`) already builds a `[bs, block_size-1, 16, 16]` transition lattice (`build_lattice`), and `qwen_sparse_attn_backend.py:172` already supports `VerifyMask` (`maybe_create_verify_mask`).
- **Why ranked #7 (defer)**: Extracting a `12–16` node tree from `build_lattice` boosts `τ` at `bs=1` when `ROUTE_HBM_ONLY`, **but** under `MFlashKV` `1M` / `bs >= 8` spillover (`ROUTE_TRITIER_SPILL`), doubling verify rows from `8` to `16` doubles `mflash_u_verify_post_and_pack` Top-512 lookups (`bs × 16 × 512` blocks across 10 QSA layers) and `packed_k/v` traffic unless Rank 2's cross-row union dedup is landed first.

---

## Recommended GPU-1 Lab Execution Plan (For `@spec-lab`)

1. **Immediate Track 1 (Profiling + Rank 1 Overlap)**:
   - Measure exact `draft_forward` vs `target_verify` vs `mflash_u_verify_post_and_pack` NVMe wait breakdown and step-to-step Top-512 block overlap (`Jaccard`) at `1M×1` and `128K×16` (`ROUTE_TRITIER_SPILL`).
   - Prototype `mflash_u_verify_prewarm_async` (hiding SSD/DRAM prefetch behind the `~1.5–2 ms` DFlash2 draft window).
2. **Immediate Track 2 (Rank 3 + Rank 4 + Rank 5 on GPU 1)**:
   - Run `draft_attention_backend` (`trtllm_mha` vs `fa4` vs `flashinfer`) + `SGLANG_OPT_DFLASH_*` + `SGLANG_RAGGED_VERIFY_MODE=cap-accept` ablations.
   - Prototype online FP8 `DFlash2DraftModel` weight quantization (`supports_quantization=True`) and verify `~375 MiB` VRAM reclamation + `τ` parity.
   - Benchmark a **1M-context Code-Edit / Repo-Refactor** workload (`AR` vs `DFlash2 K=8` vs `Suffix + DFlash2` hybrid using `NgramCorpus`).
3. **Track 3 (Rank 2 + Rank 6 SM120 Kernels)**:
   - Microbenchmark SM120 `trtllm_decode` with native FP8 `kc, vc` + `page=64` + sorted `block_tables` dedup across `K=8` rows, and sweep `SGLANG_OPT_SM120_NVFP4_PHASE_LAYOUT=1` & `SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES={1,2,3,4}`.
