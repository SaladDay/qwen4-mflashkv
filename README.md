# qwen4-mflashkv

Porting MiniMax's **MFlashKV** async NVMe KV offload and **3-layer Lookahead** prefetch onto frozen **Qwen4-35B-A3B** in **SGLang** (`Full Decode CUDA Graph`) on a single **32 GB RTX 5090**.

![32K Concurrency and Single-Request 1M Scaling on 1x RTX 5090](figures/fig2_mflashkv_frontier_hero.png)

## Highlights

- **4× Active KV Capacity on 1× 32 GB GPU**: Expands active context from **248K → 1M tokens** (10.74 GB KV, ~4× the KV headroom of a single 5090 in pure HBM) using one local PCIe 4.0 NVMe SSD and zero Host DRAM cache.
- **1.55×–3.77× Higher Concurrent Throughput**: Scales 32K / 64K / 128K concurrency from 7 / 3 / 1 → **32 / 16 / 8** requests (**1,166 / 824 / 597 tok/s**; 32K peak **1,246 tok/s**), and sustains **108.5 tok/s** at **1M** single-stream context in flat **28.9 GiB** VRAM.
- **Near-Lossless Agent Serving (`SWE-bench Verified N=100`)**: Unmodified native FP8 weights and 8-bit KV (**10/10** Passkey to 1M, **63/100** vs **68/100** TP=2 Pure HBM on `mini-swe-agent v2.4.6`, McNemar *p* = 0.38) while sustaining **781K** live concurrent single-GPU KV tokens (**99.48%** cache hit rate over 11.03B lookups) via a **45 MiB** sidecar distilled in **45 s**.

## Benchmark Summary

Measured end-to-end inside SGLang on 1× RTX 5090 (32 GB) + 1× Intel D5-P5530 PCIe 4.0 NVMe with a fixed 2,440 MiB HBM block cache pool (`results/fullcard_1m_sglang.json` contains all 28 operating points and ablations):

| Workload | Pure HBM (32 GB) | MFlashKV + Lookahead | Gain |
| :--- | :--- | :--- | :--- |
| <= 248K (In-VRAM) | Baseline | 97%–106.5% parity (0.0 ms wait) | Zero overhead |
| 32K Concurrency | 806 tok/s (max bs=7) | **1,166 tok/s @ bs=32** *(peak 1,246 @ bs=16)* | **4.57× batch / +54.5% peak** |
| 64K Concurrency | 368 tok/s (max bs=3) | **824 tok/s @ bs=16** | **5.33× batch / 2.24× tok/s** |
| 128K Concurrency | 158 tok/s (max bs=1) | **597 tok/s @ bs=8** | **8.0× batch / 3.77× tok/s** |
| 256K×4 / 512K×2 | OOM | **410 / 204 tok/s** *(>102 tok/s/req)* | **Unlocked (1M+ pool)** |
| 1M Single Stream | OOM (>229K) | **108.5 tok/s** *(28.9 GiB flat VRAM)* | **4.4× context (10/10 Passkey)** |
| SWE-bench Verified (`N=100`) | 68/100 *(2× 5090 TP=2)* | **63/100** *(20 workers on 1× 5090)* | **781K live KV (99.48% hit)** |

## Near-Lossless Coding Agent Verification

![SWE-bench Verified N=100 End-to-End Parity and Agent Pattern Consistency](figures/fig_frontier_quality_eval.png)

- **Continuous-Batching SGLang Serving (`results/frontier_swebench_verified_100.json`)**: Official `mini-swe-agent v2.4.6` across 20 concurrent workers peaks at **781,224** live active tokens (**3.15×** the 248K single-GPU limit) with **90.9%** identical modified files and **0.898** median git diff similarity on the 55 co-resolved tasks (`0` server errors).

## How It Works

![Qwen4 Hybrid Architecture with MFlashKV Sidecar](figures/fig_arch_qwen4_mflashkv.png)

- **HBM Block Index + 4 KiB Sector Match**: Keeps only Qwen4's 320 B/tok block index (1/32 of full KV) and a 2.44 GiB block cache in HBM; each 4-token FP8 block is **4,096 B (4 KiB)**, mapping 1:1 to a single NVMe flash sector via `O_DIRECT`.
- **3-Layer Lookahead Overlap**: `Lookahead Adapter` predicts Top-512 block IDs 3 layers early, hiding 8-queue `io_uring` SSD fetches (2.65 GB/s) behind 2.87 ms of `3× GDN + MoE` compute (**70%–90%** less GPU wait).
- **Residency-Aware Tie-Breaking (`δ* = 0.35`)**: Absorbs Qwen4's 4× wider split-KV block traffic by favoring HBM-resident near-ties, lifting 32K×32 hit rate from 84.6% → **97.3%** and throughput **3.25×** (359 → **1,166 tok/s**).

<p align="center">
  <img src="figures/fig_post3_ablation_clean.png" width="96%" alt="Lookahead Prefetch Stall Reduction and Residency-Aware Tail Tie-Breaking Ablation">
</p>

<p align="center">
  <img src="figures/fig_post2_context_concurrency_matrix.png" width="48%" alt="28-Cell Context x Concurrency Throughput Matrix">
  <img src="figures/fig_post1_bs1_1m_vram.png" width="48%" alt="Single-Request Decode Speed and Constant O(1) VRAM to 1M">
</p>

> [!NOTE]
> Benchmarks intentionally leave out orthogonal speculative drafting (`MTP` / `DFlash`) and 4-bit weight quantization to isolate lossless KV offload. Single-stream 1M prefill takes ~24.5 min, and extreme small-context concurrency (`16K×64`, 874 tok/s) saturates a single PCIe 4.0 ×4 NVMe drive (2.65 GB/s).

## Quick Start

```bash
# 1. Build CUDA + io_uring engine & run 64-step BF16 bit-exact CUDA Graph check
make NVCC_ARCH=-arch=sm_120
make test

# 2. Fetch pre-distilled m=3 adapter weights (or distill in ~45s via scripts/train_lookahead_adapter.py)
mkdir -p cache
curl -L -o cache/lookahead_adapters_m3.pt \
  https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.1.0/lookahead_adapters_m3.pt

# 3. Run full-card SGLang benchmark & regenerate figures
export QWEN4_MODEL_PATH=/path/to/Qwen4-35B-A3B
export MFLASHKV_NVME_DIR=/path/to/local_nvme_mount
python3 scripts/bench_fullcard_sglang.py --mode hbm
python3 scripts/bench_fullcard_sglang.py --mode offload_m3_v2 --hbm-slots 624640 --residency-bonus 0.35
make plots
```
