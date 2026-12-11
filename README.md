# qwen4-mflashkv

Porting MiniMax's **MFlashKV** async NVMe KV offload and **3-layer Lookahead** prefetch onto frozen **Qwen4-35B-A3B** in **SGLang** (`Full Decode CUDA Graph`) on a single **32 GB RTX 5090**.

![32K Concurrency and Single-Request 1M Scaling on 1x RTX 5090](figures/fig2_mflashkv_frontier_hero.png)

## Highlights

- **4.19M Live KV Tokens (42.9 GB) on 1× 32 GB GPU**: Expands single-card active KV capacity **16.9×** past the 2.54 GB pure-HBM wall (`248K` runtime cap) using one local PCIe 4.0 NVMe SSD, zero Host DRAM cache, and unmodified native FP8 weights + 8-bit KV.
- **Higher Per-GPU Throughput than 2× 5090 TP = 2 Pure HBM**: Delivers **108.5 vs 74.3 tok/s/GPU** (**1.46×**) at **1M** single-stream context and **1,246 vs 925 tok/s/GPU** (**1.35×**) at `32K × 16`; scales to **1,245 / 1,150 / 936 tok/s** at `32K×48 / 64K×32 / 128K×16` and unlocks `256K×16` (**792 tok/s**), `512K×8` (**462 tok/s**), and `1M×4` (**189 tok/s**).
- **308× Faster 1M Session Reload**: Persists 1M NVMe KV blocks alongside compact HBM index + Mamba state (`361 MiB` total metadata); cold-reloads into a fresh process with **4.45 s** TTFT (`110.3 tok/s` decode vs `1,373.2 s` cold prefill).
- **Near-Lossless Attention & Coding Agent Parity**: A **45 MiB** (`m = 3`) sidecar distilled in **45 s** retains **96.7%** of Top-512 Softmax mass (**98.5%** hit rate on the Top-32 core blocks); on `SWE-bench Verified` (`mini-swe-agent v2.4.6`, 20 concurrent workers peaking at **781K** live single-GPU KV tokens and **99.48%** HBM cache hit rate), submitted-patch pass rate reaches **87.5%** vs **85.0%** on `2× 5090 TP = 2 Pure HBM`.

## Benchmark Summary

Measured end-to-end inside SGLang on `1× RTX 5090 (32 GB)` + `1× Intel D5-P5530 PCIe 4.0 NVMe` (`results/fullcard_1m_sglang.json`, `results/fulloom_cells.json`, `results/tp2_5090_pure_hbm.json`, `results/persist_1m_reload.json`, `results/frontier_swebench_verified_100.json`):

| Workload | Pure HBM Baseline | MFlashKV + Lookahead (`1× 5090`) | Gain |
| :--- | :--- | :--- | :--- |
| <= 248K (In-VRAM `bs=1`) | Baseline (`1× 5090`) | 97%–104% parity (`0.0 ms` SSD stall) | Zero regression |
| 32K Concurrency | 806 tok/s (max `bs=7`) | **1,245 tok/s @ `bs=48`** *(peak 1,246 @ `bs=16`)* | **6.86× batch / +54.5% tok/s** |
| 64K Concurrency | 368 tok/s (max `bs=3`) | **1,150 tok/s @ `bs=32`** | **10.67× batch / 3.12× tok/s** |
| 128K Concurrency | 158 tok/s (max `bs=1`) | **936 tok/s @ `bs=16`** | **16.0× batch / 5.92× tok/s** |
| 256K×16 / 512K×8 / 1M×4 | OOM | **792 / 462 / 189 tok/s** *(42.9 GB KV)* | **Unlocked (4.19M live KV)** |
| 1M Single Stream | OOM on 1× / **74.3 tok/s/GPU** (`2× TP=2`) | **108.5 tok/s** *(28.9 GiB VRAM, 4.45 s reload)* | **1.46× per-GPU / 308× reload** |
| SWE-bench Verified (`Submitted`) | 85.0% (`2× 5090 TP=2`) | **87.5%** *(20 concurrent workers on 1× 5090)* | **781K live KV (99.48% hit)** |

## Per-GPU Efficiency & Near-Lossless Verification

![Per-GPU Throughput Comparison Against 2x 5090 TP=2 Pure HBM](figures/fig_tp2_per_gpu_efficiency.png)

![Tiered Attention Weight Retention and Layer-19 2D Sparse Map](figures/fig_near_lossless_1_attn.png)

<p align="center">
  <img src="figures/fig_frontier_quality_eval.png" width="64%" alt="SWE-bench Verified Submitted Patch Quality vs 2x 5090 TP=2 Pure HBM">
</p>

- **Attention Core Retention (`results/attention_profile_m3.json`)**: Across 960 decode evaluations over all 10 QSA layers, the Top-32 blocks concentrate **69.6%** of Top-512 Softmax mass (**98.5%** hit rate with distilled `m = 3`), whereas the tail tier (`Rank 385–512`) contributes only **1.6%** total mass.
- **Coding Agent Parity (`results/frontier_swebench_verified_100.json`)**: Across `2,844` multi-turn `mini-swe-agent v2.4.6` calls (`0` server errors, `11.03B` block lookups at **99.48%** HBM hit rate), `1× 5090 + NVMe` reaches **87.5%** submitted-patch pass rate vs **85.0%** for `2× 5090 TP = 2` (`85.7% vs 84.6%` on `django`, `90.0% vs 86.4%` on `sympy`, `97.0% vs 98.0%` format compliance).

## How It Works

![Qwen4 Hybrid Architecture with MFlashKV Sidecar](figures/fig_arch_qwen4_mflashkv.png)

- **HBM Block Index + 4 KiB Sector Match**: Keeps only Qwen4's `320 B/tok` block index (`1/32` of full KV) and a `2.44 GiB` block cache in HBM; each 4-token FP8 block is **4,096 B (4 KiB)**, mapping 1:1 to a single NVMe flash sector via `O_DIRECT`.
- **3-Layer Lookahead Overlap**: `LookaheadQueryAdapter` predicts Top-512 block IDs 3 layers early (`L - 3`), hiding 8-queue `io_uring` SSD reads behind `~2.87 ms` of `3× GDN + MoE` compute (**70%–90%** less GPU wait without breaking `Full Decode CUDA Graph`).
- **Residency-Aware Tie-Breaking (`δ* = 0.35`)**: Absorbs Qwen4's split-KV block traffic by favoring HBM-resident near-ties near the Top-512 cutoff, lifting `32K×32` cache hit rate from 84.6% to **97.3%** and throughput **3.25×** (`359 → 1,166 tok/s`).

<p align="center">
  <img src="figures/fig_post3_ablation_clean.png" width="96%" alt="Lookahead Prefetch Stall Reduction and Residency-Aware Tail Tie-Breaking Ablation">
</p>

<p align="center">
  <img src="figures/fig_post2_context_concurrency_matrix.png" width="48%" alt="28-Cell Context x Concurrency Throughput Matrix">
  <img src="figures/fig_post1_bs1_1m_vram.png" width="48%" alt="Single-Request Decode Speed and Constant VRAM to 1M">
</p>

> [!NOTE]
> Benchmarks isolate near-lossless FP8 KV offload by disabling orthogonal speculative drafting (`MTP` / `DFlash`) and 4-bit weight quantization. Cold 1M single-stream prefill takes ~22.9 min (`1,373 s`, vs **4.45 s** NVMe reload), and extreme small-context concurrency (`16K×64`, `874 tok/s`) saturates a single PCIe 4.0 ×4 NVMe drive (`2.65 GB/s`). Strict bit-exact (`--exact`, Layer-L exact fill) mode is under active optimization for the next release.

## Quick Start

```bash
# 1. Build CUDA + io_uring engines (single-batch & continuous-batching SGLang server)
make NVCC_ARCH=-arch=sm_120
make test

# 2. Fetch pre-distilled m=3 adapter weights (or distill in ~45s via scripts/train_lookahead_adapter.py)
mkdir -p cache
curl -L -o cache/lookahead_adapters_m3.pt \
  https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.1.0/lookahead_adapters_m3.pt

# 3. Run single-batch SGLang benchmark & regenerate all figures
export QWEN4_MODEL_PATH=/path/to/Qwen4-35B-A3B
export MFLASHKV_NVME_DIR=/path/to/local_nvme_mount
python3 scripts/bench_fullcard_sglang.py --mode hbm
python3 scripts/bench_fullcard_sglang.py --mode offload_m3_v2 --hbm-slots 624640 --residency-bonus 0.35
make plots

# 4. SGLang continuous-batching server plugin entry point
#    Import src/sglang_mflashkv_plugin.py and set MFLASHKV_LIB_PATH=build/libmflashkv_qwen4_server.so
```
