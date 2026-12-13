# Exploratory Lab Report: MFlashKV × DFlash2 Co-Design & SM120 Acceleration

- **Lab Engineer**: `@spec-lab`
- **Hardware**: `1× NVIDIA GeForce RTX 5090 (SM120, 32 GiB HBM)` (single GPU), `dflash2_incoai` (`K=8`)
- **Raw Data**: [exploratory_lab_results.json](../results/exploratory_lab_results.json)

---

## Summary of Verified Findings

| Track | Experiment | Key Measured Outcome | Verdict |
|---|---|---|---|
| **Track 3 (Rank 2)** | SM120 `trtllm_decode` FP8 + `page=64` + 90%-shared Dedup | `bs=16`: `324.69 us -> 72.91 us` (**4.45× speedup**), scratch `5120 MiB -> 530 MiB` (**9.66× reduction**); FP8 `ident` `cosine_sim=0.99961–0.99964` (`dedup` `cosine_sim` unmeasured/`null`) | **Keep for next-gen `--approx` / verify pack**; keep mainline `--exact` on BF16 for strict parity |
| **Track 2 (Rank 3)** | `SGLANG_OPT_DFLASH_*` + `MEGA_RUNTIME` + `draft_attention_backend` | `baseline_trtllm_5opt`: **`168.38 tok/s`** (`tau=3.391`, `+11.7%` vs `no_opt` `150.70 tok/s`). `draft_fwd=1.28 ms` (`14.8%`), `verify=7.22–7.38 ms` | **Keep `trtllm_mha` + 5 `OPT_DFLASH_*` flags** |
| **Track 2 (Rank 3)** | Genuine Online FP8 Draft (`Fp8Config` on `DFlash2DraftModel`) | `26/36` linear modules quantized (`draft_weight_mib`: `1265.71 -> 1021.07 MiB`, `-244.6 MiB`), but `draft_fwd_p50_ms` slowed `1.278 -> 1.734 ms` (`+35.7%`) at `bs=1` | **Reject** for `bs=1` SM120; keep `DFlash2DraftModel` in BF16 |
| **Track 2 (Rank 3)** | `fa4` vs `trtllm_mha` vs `flashinfer` Draft Backend | `flashinfer` fails with `DFLASH_DRAFT_KV_RING=1`; `fa4` cuts `draft_fwd` (`1.278 -> 1.205 ms`) but drops `tau` (`3.391 -> 2.768`) | **Keep `trtllm_mha`** |
| **Track 2 (Rank 5)** | 32K Code-Edit Refactor (`AR` vs `DFlash2` vs `Suffix+DFlash2`) | Pure decode: `AR` `176.23 tok/s` vs `DFlash2` **`578.16 tok/s`** (**`3.28×`**, `tau=5.447`, `mismatches_vs_ar=256` from token-0 tie-break; `suffix_dflash2_hybrid` `501.63 tok/s`, `mismatches_vs_ar=0`) | **DFlash2 shines on code edits**; `>=6-gram` suffix check adds Python overhead unless verbatim copy rate is high |
| **Track 3 (Rank 4/6)** | `bs=16` Pure-HBM `cap-accept` & `REPLAYSSM_VERIFY_NUM_STAGES` | `cap-accept` rejected with ReplaySSM (`requires triton/nv_cutedsl verify kernel`); `VERIFY_NUM_STAGES=4` cuts `target_verify_p50_ms` `8.144 -> 7.289 ms` | **Documented constraint**; `STAGES=4` promising under warm cache |
| **Track 1 (Rank 1)** | `1M×1` Spillover (`7.5 GiB` KV, `force_spill=1`) & Draft-Window Pre-Warm | Top-512 recall **`40.8%–43.7%`** (`Jaccard 0.272–0.291`); pre-warm cuts `nvme_misses` **`-18.3%`** (`44,759 -> 36,547`), boosts `hbm_hits` **`+95.8%`**, & lowers `target_verify_p50_ms` **`16.585 -> 15.153 ms`** (`-8.6%`), while sync `finish_and_pack` CPU wait adds `+2.307 ms` (`round_p50` `18.842 -> 19.993 ms`, E2E `103.54 -> 99.57 tok/s`, `-3.8%`) | **Diagnostic signal**: hypothesis for net E2E win is an async promote-only worker (`d_seqs=0`, no stream-sync unpack) |

---

## Detailed Measurements

### 1. Track 3 — SM120 `trtllm_decode` Native FP8 KV & Cross-Row Dedup (`exp_lab_track3_sm120.py`)

Measured on RTX 5090 (SM120, 170 SMs) matching Qwen4-35B-A3B QSA geometry (`16Q / 2KV`, `head_dim=256`, `K=8` rows, `2048` Top-K tokens/row, `90%` shared blocks across `K=8` rows for dedup variants):

| Batch (`bs`, rows) | Variant | Page | KV Dtype | Pool (`10` layers, MiB) | `p50_us` | Speedup vs `bf16_p32_ident` | `cosine_sim` / `max_abs_diff` |
|---:|---|---:|---|---:|---:|---:|---|
| `1` (`8`) | `bf16_p32_ident` | 32 | BF16 | 320.0 | 33.86 | 1.00× | `1.000000 / 0.0` |
| `1` (`8`) | `fp8_p64_ident` | 64 | FP8-E4M3 | 160.0 | 32.70 | 1.04× | `0.999611 / 0.00058` |
| `1` (`8`) | `fp8_p64_dedup` | 64 | FP8-E4M3 | **33.12** | **32.53** | 1.04× | — |
| `4` (`32`) | `bf16_p32_ident` | 32 | BF16 | 1,280.0 | 85.66 | 1.00× | `1.000000 / 0.0` |
| `4` (`32`) | `fp8_p64_ident` | 64 | FP8-E4M3 | 640.0 | 33.89 | **2.53×** | `0.999642 / 0.00061` |
| `4` (`32`) | `fp8_p64_dedup` | 64 | FP8-E4M3 | **132.5** | **33.89** | **2.53×** | — |
| `16` (`128`) | `bf16_p32_ident` | 32 | BF16 | 5,120.0 | 324.69 | 1.00× | `1.000000 / 0.0` |
| `16` (`128`) | `bf16_p64_dedup` | 64 | BF16 | 1,060.0 | 103.58 | 3.13× | — |
| `16` (`128`) | `fp8_p64_ident` | 64 | FP8-E4M3 | 2,560.0 | 165.01 | 1.97× | `0.999642 / 0.00067` |
| `16` (`128`) | `fp8_p64_dedup` | 64 | FP8-E4M3 | **530.0** | **72.91** | **4.45×** | — |

Key finding: Contrary to SGLang's `qwen_sparse_attn_backend.py:2081` comment restricting FP8 KV scratch to SM10x, FlashInfer `trtllm_decode` executes native FP8-E4M3 `(kc, vc)` cleanly on RTX 5090 (SM120), with `cosine_sim = 0.99961–0.99964` (`max_abs_diff <= 0.00073`) verified on identical-layout (`ident`) runs (`dedup` rows benchmark shared-page layout speed/memory only, `cosine_sim = null`).

### 2. Track 2 — Stock DFlash2 Ablations, Stage Breakdown & Online FP8 Draft (`exp_lab_track2_stock.py`, `exp_lab_hbm_pack.py`)

Measured across 4 coding/math/CUDA/refactor prompts (`bs=1`, `K=8`, `128` new tokens):

| Config | Backend | `mean_tok_s` | `mean_tau` | `round_p50_ms` | `draft_fwd_p50_ms` | `target_verify_p50_ms` | Draft Weights (`MiB`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `no_opt_trtllm` | `trtllm_mha` | 150.70 | 2.893 | — | — | — | 1,265.71 |
| `baseline_trtllm_5opt` | `trtllm_mha` | **168.38** | **3.391** | **8.70–8.87** | **1.278** | **7.22–7.38** | 1,265.71 |
| `mega_opt_trtllm` | `trtllm_mha` | 162.94 | 3.141 | 8.72–8.93 | 1.278 | 7.24–7.44 | 1,265.71 |
| `ragged_cap_accept` | `trtllm_mha` | 148.94 | 2.876 | — | — | — | 1,265.71 |
| `genuine_online_fp8_draft` (`26/36` FP8) | `trtllm_mha` | 156.53 | 3.141 | 9.32–9.55 | 1.734 | 7.19–7.41 | **1,021.07** |
| `fa4_draft_backend` | `fa4` | 152.12 | 2.768 | **8.59–8.79** | **1.205** | 7.21–7.40 | 1,265.71 |
| `flashinfer_5opt` | `flashinfer` | ERROR (`draft_kv_ring` unsupported) | — | — | — | — | — |

### 3. Track 2 — 32K Pure-HBM Code-Edit Refactor (`exp_lab_1m_code_edit.py`)

Measured on a 32K-token repo refactor task (`256` output tokens, pure decode timing excluding `~4.4s` prefill):

- `ar_code_edit`: `decode_s = 1.4470s`, **`176.23 tok/s`**
- `dflash2_code_edit`: `decode_s = 0.4411s`, **`578.16 tok/s`** (`3.28×` vs AR, `mean_tau = 5.447`, `47` verify steps, `mismatches_vs_ar = 256` in `exploratory_lab_results.json` due to token-0 tie-break `import threading` vs AR `class TieredBlockRouter`)
- `suffix_dflash2_hybrid` (`>=6-gram` exact check): `decode_s = 0.5083s`, `501.63 tok/s` (`mean_tau = 5.447`, `suffix_hit_rate = 4.26%`, `2/47` steps matched 6-grams, `mismatches_vs_ar = 0`; Python dict overhead outweighed the 2 skipped draft steps)

### 4. Track 1 — `1M×1` Spillover Breakdown & Draft-Window-Overlapped Pre-Warm (`exp_lab_track1_overlap.py`)

Measured on `1× RTX 5090` (`ctx_len=1,048,064`, `bs=1`, `K=8`, `64` new tokens, `ROUTE_TRITIER_SPILL` with `force_spill=1`, `dram_gib=7.5`, `hbm_slots=240,000`, `/var/tmp/exp_lab_t1_*.bin` on NVMe `/dev/nvme0n1p3`, cleaned after run; note `mflash_u_verify_post_and_pack` runs inside the verify CUDA graph so `qsa_10layer_total_p50_ms` / `mflash_verify_post_pack_10layer_p50_ms` are fused into `target_verify_p50_ms`):

| Variant | `tok/s` | `mean_tau` | `round_p50_ms` | `draft_fwd_p50_ms` | `d1->v0` (`draft_sample_p50_ms`) | `target_verify_p50_ms` | `hbm_hit_rate` (`hbm_hits`) | `nvme_misses` (`MB/step`) | Top-512 Recall / Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1m_exact_no_prewarm` | **103.54** | 2.065 | **18.842** | 1.528 | 0.019 | 16.585 | 88.30% (`96,812`) | 44,759 (`5.914`) | `0.4084` / `0.2724` |
| `1m_exact_draft_prewarm` (`prewarm=True`, `280` calls) | 99.57 | **2.207** | 19.993 | 1.530 | **2.326** | **15.153** (`-1.432 ms`) | **92.54%** (`189,562`, **+95.8%**) | **36,547** (**-18.3%**, `5.162`) | `0.4372` / `0.2905` |

Key findings (`7.5 GiB` KV cache, `force_spill=1`):
1. **Strong cross-step Top-512 locality (`40.8%–43.7%` recall)**: Nearly half of step `t`'s 512 sparse-attention blocks were already in step `t-1`'s Top-512, explaining why speculative pre-warming cuts `nvme_misses` (`44,759 -> 36,547`, **-18.3%**), cuts `mb_per_step` (`5.914 -> 5.162`, **-12.7%**), boosts `hbm_hits` (`96,812 -> 189,562`, **+95.8%**), and reduces target-verify latency (`target_verify_p50_ms`: `16.585 -> 15.153 ms`, **-1.432 ms / -8.6%**).
2. **Why E2E `tok/s` (`103.54 -> 99.57`, `-3.8%`) and `round_p50_ms` (`18.842 -> 19.993 ms`, `+1.151 ms`) regressed in this prototype**: `exp_lab_track1_overlap.py` invoked `mflash_u_post_layer` + `mflash_u_finish_and_pack` on `s_prewarm` across all 10 layers right after launching `draft_model_runner.forward`. Because `mflash_u_finish_and_pack` calls `cudaStreamSynchronize` + synchronous CPU `process_phase2` (`pread` + `PtDelta` H2D) and BF16 unpacking per layer, the 10-layer pre-warm took `~3.8 ms` total—exceeding the `1.53 ms` draft window and stalling `d1 -> v0` (`0.019 -> 2.326 ms`). **Design hypothesis**: replacing this synchronous path with a non-blocking, promote-only background worker (batched `mflash_u_post_layer` + async `pread`/H2D without BF16 unpacking) is expected to eliminate the `+2.307 ms` CPU sync stall so the `-1.432 ms` target-verify savings carry through to E2E `round_p50_ms`. *(Note: `exact_parity_mismatches=63` occurred across the two random-corpus `sgl.Engine` processes under SM120 NVFP4 `FusedMoE` jitter, matching Gate 2 `#313`.)*
