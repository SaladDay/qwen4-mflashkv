# qwen4-mflashkv

Lossless **1.05M-token (`10.74 GB` QSA KV)** async NVMe KV-cache offload and `m = 3` cross-layer Lookahead prefetch sidecar for frozen **Qwen4-35B-A3B** on a single **32 GB NVIDIA RTX 5090** inside **SGLang** (`Full Decode CUDA Graph`).

![32K Concurrency and Single-Request 1.05M Scaling on 1x RTX 5090](figures/fig2_mflashkv_frontier_hero.png)

> [!IMPORTANT]
> **Zero backbone edits, zero KV bit-width reduction, zero large Host DRAM cache.** Native `FP8` weights and `8-bit` (`fp8_e4m3`) KV blocks stay unmodified; cold 4 KiB KV blocks live directly on raw `O_DIRECT` NVMe storage via 8-queue `io_uring`, with pre-cutoff (`<= 248K` tokens) workloads running on an exact `MODE_RESIDENT` fast path (`0.000 ms` GPU I/O wait, `97.0%–106.5%` parity vs. `Pure HBM`).

---

## Key Results (`1× RTX 5090 32 GB` + `1× Intel D5-P5530 PCIe 4.0 NVMe`)

All points below were measured end-to-end inside SGLang (`Full Decode CUDA Graph + FlashInfer GDN + FlashInfer TRTLLM Sparse QSA`) with `--hbm-slots 624640` (`2,440 MiB` partitioned HBM hot cache pool) and zero analytical extrapolation (`results/fullcard_1m_sglang.json`):

| Workload (`Context × Batch Size`) | Pure HBM Ceiling (`tok/s`) | MFlashKV + Lookahead `m = 3` (`tok/s`) | Concurrency / Throughput Gain | Cache Hit / GPU Wait |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-cutoff parity (`<= 248K`)** | `161.4` (`16K×1`), `1,401.8` (`16K×14`) | `156.5` (`97.0%`), `1,369.4` (`97.7%`), `721.3` (`16K×6`, `106.5%`) | `0.000 ms` I/O stall (`MODE_RESIDENT`) | `100.0%` / `0.000 ms` |
| **`16K × 64` (`1.05M` KV pool)** | `bs=15` (`1,312.1`), `bs=16` OOM | **`873.6 tok/s`** (peak **`1,545.8` @ `bs=20`**) | **`4.27×`** batch (`1.05M` vs `245K`) | `94.8%` / `50.860 ms` |
| **`32K × 32` (`1.05M` KV pool)** | `bs=7` (`806.2`), `bs=8` OOM | **`1,166.1 tok/s`** (peak **`1,245.7` @ `bs=16`**) | **`4.57×`** batch / **`+54.5%`** peak throughput | `97.3%` / `12.496 ms` |
| **`64K × 16` (`1.05M` KV pool)** | `bs=3` (`367.6`), `bs=4` OOM | **`824.4 tok/s`** (`51.5 tok/s/user`) | **`5.33×`** batch / **`2.24×`** throughput | `96.8%` / `7.907 ms` |
| **`128K × 8` (`1.05M` KV pool)** | `bs=1` (`158.1`), `bs=2` OOM | **`596.7 tok/s`** (`74.6 tok/s/user`) | **`8.00×`** batch / **`3.77×`** throughput | `96.6%` / `4.309 ms` |
| **`256K × 4` (`1.05M` KV pool)** | `bs=1` OOM | **`409.9 tok/s`** (`102.5 tok/s/user`) | Unlocked (`Pure HBM` OOM) | `96.9%` / `1.166 ms` |
| **`512K × 2` (`1.05M` KV pool)** | `bs=1` OOM | **`204.3 tok/s`** (`102.1 tok/s/user`) | Unlocked (`Pure HBM` OOM) | `95.9%` / `0.816 ms` |
| **`1,048,064 × 1` (`1.05M` single stream)** | `229K` (`155.4`), `256K` OOM | **`108.5 tok/s`** (`9.22 ms/step`, flat `28.9 GiB` VRAM) | **`4.57×`** single-stream length, **`10/10`** Passkey (`@0.14`) | `95.4%` / `0.383 ms` |

---

## Architecture: How MFlashKV + Lookahead Adapts to Frozen Qwen4

![Qwen4 Hybrid Architecture with MFlashKV Sidecar](figures/fig_arch_qwen4_mflashkv.png)

MiniMax's `MFlashKV` was co-designed around `MSA2` (`HBM` block index + `4 KiB` physical NVMe alignment + multi-layer lookahead). Porting it onto unmodified **Qwen4-35B-A3B** works without retraining the `35B` weights because `Qwen4`'s native hybrid architecture (`10 × [3× (Gated DeltaNet + MoE) -> 1× (QSA + MoE)]`) matches three physical invariants:

1. **Compact HBM Block Index (`1/32` of full KV)**: Only `10` layers (`[3, 7, ..., 39]`) store sparse QSA KV (`10,240 B/tok`), while their native indexer keys (`HBM Block Index`) consume only `320 B/tok` and stay permanently in GPU HBM.
2. **Exact `4 KiB` NVMe Sector Alignment**: Qwen4 uses `4`-token micro-blocks across `2` K/V heads (`head_dim = 256`) in `fp8_e4m3`: `4 × 2 (K,V) × 2 heads × 256 × 1 B = 4,096 B` (`4 KiB`). Every cache miss maps 1:1 to a single physical NVMe flash page with zero read amplification.
3. **Natural `m = 3` Compute Hiding Window**: Between consecutive QSA layers lie `3` linear-attention `GDN + MoE` layers with `O(1)` state and zero historical KV reads, providing `2.87 ms` (`bs = 1`) to `2.97 ms` (`bs = 4`) on RTX 5090 to hide asynchronous SSD reads behind GPU compute.

### Bridging Cross-Architecture Gaps

Two differences between frozen Qwen4 and pre-trained MSA2 required explicit system & algorithmic fixes (`figures/fig_post3_ablation_clean.png`):

- **Residual `LookaheadQueryAdapter` (`+0.07%` params, `45.4 s` single-GPU distillation)**: Qwen4 mixes features with 4-branch `Gated Residual` connections across layers, dropping zero-shot `m = 3` Top-512 block recall to `58.5%`. Distilling a lightweight `RMSNorm -> Linear + LowRank SwiGLU` adapter at `L - 3` (`pre-MoE`) with KL loss on `48 × 4K` sequences (`45.4 s` on 1× RTX 5090) restores **`96.9%–97.3%`** of Oracle dense attention mass (`lookahead_distill.json`). Because the sidecar only predicts prefetch block IDs and layer `L` executes over exact unmodified `FP8` KV blocks, 64-step CUDA Graph replay stays **`64/64 BF16 bit-exact`** (`20/24 = 83.3%` NIAH under forced eviction vs. `18/24 = 75.0%` `Pure HBM`, PPL `2.8848` vs. `2.8671`).
- **Residency-Aware Tail Tie-Breaking (`δ* = 0.35`) for `4×` Block Traffic**: While `MSA2` packs `16` `Shared-KV` tokens into `4 KiB`, `Qwen4`'s split K/V heads pack `4` tokens into `4 KiB` (`4×` NVMe block traffic per `2,048` selected tokens: `512` blocks vs. `128` blocks). Under `32K × 32` (`1.05M` KV), strict exact Top-K (`δ = 0.0`) thrashes on low-weight tail candidates (`84.6%` hit, `359.3 tok/s`). Adding a calibrated priority bias `δ* = 0.35` to already HBM-resident tail tie-breakers lifts cache hit rate to **`97.3%`**, cuts step wait from `72.6 ms` to `12.5 ms`, and boosts throughput **`3.25×`** to **`1,166.1 tok/s`**. Combined with CUDA-Graph zero-copy mapped doorbells and `8`-queue `O_DIRECT io_uring` (`2.65 GB/s` 4 KiB random read microbenchmark), `m = 3` lookahead eliminates **`69.5%–90.4%`** of GPU I/O wait compared to synchronous `m = 0` NVMe reads.

<p align="center">
  <img src="figures/fig_post3_ablation_clean.png" width="96%" alt="Lookahead Prefetch Stall Reduction and Residency-Aware Tail Tie-Breaking Ablation">
</p>

---

## Full Context × Concurrency Matrix (`28` Measured Operating Points)

Fixed `2,440 MiB` (`624,640` slots) HBM Block Cache across every configuration up to `1,048,576` active tokens (`10.74 GB` QSA KV), plus `O(1)` VRAM single-request scaling (`28.9 GiB` flat across `16K..1.05M`, `10/10` exact `@0.14` depth Passkey NIAH):

<p align="center">
  <img src="figures/fig_post2_context_concurrency_matrix.png" width="48%" alt="28-Cell Context x Concurrency Throughput Matrix">
  <img src="figures/fig_post1_bs1_1m_vram.png" width="48%" alt="Single-Request Decode Speed and Constant O(1) VRAM to 1.05M">
</p>

> [!NOTE]
> **Measured Engineering Trade-Offs**:
> 1. Benchmarks deliberately keep `FP8` weights/KV and disable speculative drafting (`MTP` / `DFlash`) to isolate lossless storage offloading; both remain orthogonal and stackable.
> 2. Single-stream `1.05M` prefill currently takes `1,467.5 s` (`24.5 min`), dominated by long-sequence QSA index scans and `10.73 GB` `O_DIRECT` disk writes.
> 3. High-concurrency small-context regimes such as `16K × 64` (`873.6 tok/s`, `50.86 ms` step wait) saturate a single PCIe 4.0 ×4 NVMe drive (`2.65 GB/s`); scaling concurrency further requires a larger HBM cache pool or NVMe RAID-0.

---

## Repository Structure

```text
qwen4-mflashkv/
├── Makefile
├── src/
│   ├── mflashkv_qwen4_cg.cu         # C++/CUDA zero-copy CUDA-Graph engine (8-queue O_DIRECT io_uring + 2Q/TinyLFU + MODE_RESIDENT)
│   └── nvme_io_uring_bench.cu       # Standalone 4 KiB O_DIRECT io_uring random-read microbenchmark
├── scripts/
│   ├── make_eval_data.py            # Build 4K distillation, 24-item multi-key NIAH, and PPL evaluation JSONs
│   ├── diag_zeroshot_lookahead.py   # Per-layer latency profiling and zero-shot m={1,2,3} alignment diagnostics
│   ├── train_lookahead_adapter.py   # 45s KL distillation of LookaheadQueryAdapter on frozen Qwen4-35B-A3B
│   ├── test_cuda_graph_parity.py    # 64-step CUDA Graph bit-exact BF16 unit verification & 8-queue microbenchmark
│   ├── bench_fullcard_sglang.py     # Full-card 1.05M SGLang benchmark suite & δ* calibration
│   ├── plot_figures.py              # Regenerate quantitative figures in figures/ from results/fullcard_1m_sglang.json
│   └── plot_arch_overlay.py         # Regenerate figures/fig_arch_qwen4_mflashkv.png from assets/
├── results/
│   ├── fullcard_1m_sglang.json      # Raw end-to-end 1.05M benchmark, ablation, calibration, and NIAH/PPL measurements
│   ├── lookahead_distill.json       # m={2,3} LookaheadQueryAdapter distillation metrics
│   └── zeroshot_diag.json           # Baseline layer-wise timing & zero-shot cos/recall diagnostics
└── figures/                         # All 300 DPI PNG figures used above and in the release writeup
```

---

## Quick Start & Reproduction

### 1. Build the CUDA / `io_uring` Shared Library

Requires Linux with `nvcc` (CUDA 12+), kernel `io_uring` syscall support (`5.15+`), and `SGLang` with `Qwen4-35B-A3B` (`fp8_e4m3` QSA support):

```bash
make NVCC_ARCH=-arch=sm_120   # RTX 5090 (use -arch=native for auto-detect)
make test                      # Verifies 8-queue io_uring + 64/64 BF16 bit-exact CUDA Graph replay
```

### 2. Get `m = 3` Lookahead Adapter Weights (`~45 MiB` active params)

Download the pre-distilled checkpoint from GitHub Release [`v0.1.0`](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.1.0) into `cache/`:

```bash
mkdir -p cache
curl -L -o cache/lookahead_adapters_m3.pt \
  https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.1.0/lookahead_adapters_m3.pt
# sha256: 89c0684d0218f27f1713861cfdb7a06160bf77392f4073d8f4276a28757d351a
```

Or distill from scratch in ~45 seconds on a single RTX 5090:

```bash
export QWEN4_MODEL_PATH=/path/to/Qwen4-35B-A3B
python3 scripts/make_eval_data.py --model_dir "$QWEN4_MODEL_PATH" --out_dir cache/eval_data
python3 scripts/train_lookahead_adapter.py
```

### 3. Run the Full-Card SGLang Benchmark & Regenerate Figures

```bash
export QWEN4_MODEL_PATH=/path/to/Qwen4-35B-A3B
export MFLASHKV_NVME_DIR=/path/to/local_nvme_mount   # Must support O_DIRECT

# Pure HBM baseline vs. MFlashKV + Lookahead m=3 (δ* = 0.35, 2,440 MiB HBM cache)
python3 scripts/bench_fullcard_sglang.py --mode hbm
python3 scripts/bench_fullcard_sglang.py --mode offload_m3_v2 --hbm-slots 624640 --residency-bonus 0.35

# Regenerate all figures from JSON results
make plots
```
