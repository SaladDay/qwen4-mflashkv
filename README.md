# qwen4-mflashkv

We adapted [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) to Qwen4-35B-A3B in SGLang. A single **32 GB RTX 5090** decoded **32 × 256K at 1,032 tok/s** or **8 × 1M at 615 tok/s**. Each batch had about **80 GiB of active FP8 KV** and a 2.375 GiB GPU cache for historical pages.

![Aggregate decode on one RTX 5090. At 32 × 128K, MFlashKV reached 1,384 tok/s versus 552 with GPU-only KV. At 32 × 256K, it reached 1,032 versus 252. At 8 × 1M it reached 615, while one 1M prompt exceeded the GPU-only KV budget.](figures/previous-query/decode.png)

**Previous-query prefetch.** The previous token's query decides which pages to fetch three layers early. The current query decides which cached and incoming pages to attend to. This needs no trained predictor or second round of reads. On GovReport continuations, perplexity rose **0.12% at 128K** and **0.13% at 256K** versus GPU-only KV. We did not measure 1M perplexity.

**What improved?** At 32 × 256K, one concurrent batch delivered **4.10× the aggregate decode throughput** of the same inputs in 16 GPU-only batches of two. With just 256 output tokens per request, serial prefill dominated total time. The full workload took 526 s with MFlashKV and 506 s with GPU-only KV.

[Benchmark report and data](results/previous-query/README.md) · [Read overlap](results/previous-query/README.md#read-overlap) · [Perplexity](results/previous-query/README.md#perplexity)

---

## Released engine

The results above come from a separate experimental build. The [Quick Start](#quick-start) and benchmarks below use the earlier engine with a trained Lookahead adapter and a host KV cache.

![Single RTX 5090 + 8 GiB Host Cache + Local NVMe SSD vs Stock SGLang](figures/feishu_00_hero.png)

## Unified `HBM L1 → DRAM L2 → NVMe SSD` Architecture

On consumer GPUs without GPUDirect P2P (`dma_buf_supported = 0`), every SSD read already passes through host pinned memory over PCIe. Instead of separating execution modes or spending 20.48 GB+ on resident host tables, every request shares a single unified native-FP8 hierarchy (`src/mflash_unified.h`, `src/mflash_unified_core.cu`):

- **L1 (GPU HBM Hot KV, up to 2.60 GiB) + Compact Index (`320 B/tok`)**: Retains newly generated 4-token blocks and hottest historical blocks on device alongside Qwen4's compact FP8 block index.
- **L2 (Pinned Host DRAM, fixed 8.00 GiB budget)**: Allocates **7.50 GiB** for warm KV blocks (`2-bit CLOCK` + 2nd-hit admission) and **0.50 GiB** for Qwen4's 20.48 GB N-gram embedding table hot rows (**58% less pinned host RAM** than stock SGLang keeping the N-gram table alone in DRAM). GPU pulls L2 hits directly over PCIe Direct-UVA without CPU involvement.
- **NVMe SSD (Full Persistent KV + 20.48 GB N-gram Table)**: Stores every 4-token FP8 block directly on 4 KiB flash sectors (`8-ring io_uring`, sector-sorted coalesced reads, 512 KiB deferred writes). `L - 3` Lookahead (`45 MiB` distilled adapter + `δ = 0.35` residency tie-breaking) overlaps SSD reads with Qwen4's `3× GDN + MoE` compute window inside a single CUDA Graph. When active KV fits in `L1` or `L1 + L2`, `CACHE_RESIDENT_L1` / `CACHE_RESIDENT_L1_L2` fast paths skip Lookahead and SSD handshakes automatically with `0.00 MB/step` disk reads.

![Unified L1/L2/NVMe Cache Architecture Overview](figures/fig_unified_arch_overview.png)

## Highlights

- **8.39M Live KV Tokens (`85.9 GB`) on 1× 32 GB GPU**: Expands single-card active KV capacity **33.8×** past the `2.54 GB` pure-HBM wall (`248K` runtime cap) up to `256K × 32`, `512K × 16`, and `1M × 8` (`43 / 55` matrix grid points runnable without 4-bit KV quantization).
- **Higher Per-GPU Throughput than `2× 5090 TP = 2` Pure HBM**: Delivers **1,859 vs 1,472 tok/s/GPU** at `32K × 32` (`806 tok/s` max `bs = 7` on pure `1× 5090`), scales up to `32K × 80` (**869 tok/s**, while `TP = 2` OOMs), and reaches **137.8 vs 74.3 tok/s/GPU** (**1.85×**) at **1M** single-stream decode.
- **308× Faster 1M Session Reload**: Cold-reloads `10.73 GB` persisted 1M KV metadata (`361 MiB` HBM index + GDN state) into a fresh process in **0.50 s**, yielding **4.45 s** TTFT on follow-up turns vs **1,373 s** cold prefill.
- **Near-Lossless Attention & Coding Agent Parity**: Across `960` decode evaluations, distilled `m = 3` captures **~97%** of Top-512 Softmax mass (**98.5%** hit rate on Top-32 core blocks); on `SWE-bench Verified` (`mini-swe-agent v2.4.6`, 20 concurrent workers peaking at **781K** live single-GPU KV tokens), submitted-patch pass rate is **87.5%** vs **85.0%** on `2× 5090 TP = 2` (`97.0% vs 98.0%` format compliance).

## Benchmark Summary

Measured end-to-end inside SGLang on `1× RTX 5090 (32 GB)` + `8.00 GiB` pinned host cache + `1× Intel D5-P5530 PCIe 4.0 NVMe`:

| Workload | Baseline (`1×` / `2× TP=2` Pure HBM) | Unified MFlashKV (`1× 5090`) | Notes |
| :--- | :--- | :--- | :--- |
| `<= 248K` Single Stream | Baseline | **154.5 tok/s** (`16K`), **152.6 tok/s** (`256K`) | Fits in `L1 + L2` (`0.00 MB/step` SSD read) |
| `32K × 32` (`10.74 GB` KV) | OOM (`1×`) / **1,472 tok/s/GPU** (`2× TP=2`) | **1,859 tok/s** (`L1 + L2` resident) | **6.86×** max batch vs `32K × 7` (`806 tok/s`) |
| `32K × 64` / `32K × 80` | **2,179 tok/s/GPU** @ `bs=72` (`TP=2`, OOM @ `80`) | **1,075 / 869 tok/s** | Single-drive NVMe spill (`21.5–26.8 GB` KV) |
| `16K × 64` / `128K × 32` | OOM (`1×`) | **1,479 / 680 tok/s** | `128K × 32` serves `42.9 GB` live KV |
| `256K × 32` / `512K × 16` / `1M × 8` | OOM (`1×`) | **484 / 354 / 308 tok/s** | **85.9 GB** live KV (`8.39M` tokens) |
| `1M × 1` Single Stream | OOM (`1×`) / **74.3 tok/s/GPU** (`2× TP=2`) | **137.8 tok/s** (**1.85×** per-GPU) | `4.45 s` cross-process reload (`308×`) |
| `SWE-bench Verified` (`Submitted`) | **85.0%** (`2× 5090 TP=2`) | **87.5%** (`97.0%` valid format) | `20` workers (`781K` live KV, `99.48%` hit) |

![Context x Concurrency Throughput Matrix](figures/feishu_11_matrix_single.png)

![Per-GPU Throughput Efficiency vs 2x RTX 5090 TP=2](figures/feishu_12_tp2_single.png)

## DRAM Cache Budget Ablation (`0–8 GiB` L2)

Sweeping L2 DRAM KV budget across `0, 1, 2, 4, 8 GiB` (`512 MiB` N-gram cache, `δ = 0.35`, `results/dram_budget_ablation.json`, `20 / 20 OK`, zero timeouts) isolates the role of each layer: **SSD provides capacity (`0 GiB` works without OOM), DRAM sets read traffic and throughput, and Lookahead hides SSD latency below disk saturation**:

![DRAM L2 Cache Budget Ablation](figures/feishu_dram_ablation.png)

| Workload | Metric | `0 GiB` | `1 GiB` | `2 GiB` | `4 GiB` | `8 GiB` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `32K × 32` (`10.74 GB`) | `m = 3` (`tok/s` / `MB/step`) | `1,110.1` / `13.17` | `1,271.5` / `9.86` | `1,333.2` / `7.79` | `1,510.7` / `3.77` | `1,842.6` / `0.00` |
| `32K × 32` (`10.74 GB`) | `m = 0` (`tok/s` / `MB/step`) | `1,065.8` / `7.93` | `1,133.8` / `6.18` | `1,168.9` / `5.05` | `1,263.0` / `2.66` | `1,856.3` / `0.00` |
| `32K × 64` (`21.47 GB`) | `m = 3` (`tok/s` / `MB/step`) | `453.5` / `136.78` | `626.3` / `91.59` | `860.1` / `47.96` | `999.5` / `35.26` | `1,148.4` / `21.67` |
| `32K × 64` (`21.47 GB`) | `m = 0` (`tok/s` / `MB/step`) | `593.7` / `83.28` | `789.3` / `49.44` | `949.5` / `30.50` | `1,012.8` / `23.75` | `1,112.6` / `14.19` |

## Near-Lossless Attention & Coding Agent Verification

![Tiered Attention Weight Retention and Layer-19 2D Sparse Map](figures/fig_near_lossless_1_attn.png)

<p align="center">
  <img src="figures/fig_frontier_quality_eval.png" width="64%" alt="SWE-bench Verified Submitted Patch Quality vs 2x 5090 TP=2 Pure HBM">
</p>

- **Attention Mass Concentration (`results/attention_profile_m3.json`)**: Across `960` decode evaluations over all `10` QSA layers, the Top-32 blocks carry **69.6%** of Top-512 Softmax mass (**98.5%** hit rate with distilled `m = 3`), whereas the tail tier (`Rank 385–512`) contributes only **1.6%** total mass.
- **Coding Agent Parity (`results/frontier_swebench_verified_100.json`)**: Across `2,844` multi-turn `mini-swe-agent v2.4.6` steps (`0` server errors, `11.03B` block lookups at **99.48%** HBM hit rate), `1× 5090 + NVMe` achieves **87.5%** submitted-patch pass rate vs **85.0%** on `2× 5090 TP = 2` (`85.7% vs 84.6%` on `django`, `90.0% vs 86.4%` on `sympy`, `97.0% vs 98.0%` valid format).

## Exploratory Co-Design: DFlash2 Speculative Decoding Insights

Combining MFlashKV with a 5-layer (`1.27 GiB`, `K = 8`) `DFlash2` draft model (`results/dflash2_parity_gate.json`, `results/exploratory_lab_results.json`, `docs/EXPLORATORY_LAB_REPORT.md`) reaches **558–578 tok/s** in single-stream HBM-resident regimes (`328.1 tok/s` at `32K` code edit with `0` mismatches vs AR and `8 / 8` on `256K`/`1M` NIAH under `Direct-UVA` fast path), while exposing three bottlenecks at higher concurrency or NVMe spill:

1. **Early compute saturation (`4K × 4`)**: Verifying `4 × 8 = 32` candidate tokens pushes throughput below AR (**441.7 vs 495.1 tok/s**).
2. **`30×` GDN rollback state bloat (`ReplaySSM`)**: Fallback state recomputation breaks fused GDN kernels, dropping `4K × 4` from **441.7 → 142.1 tok/s** (`-67.8%`).
3. **Verify scratch vs KV cache pressure**: Unshared BF16 verify scratch (`5,120 MiB` at `bs = 16`) steals HBM from KV caching, whereas native **SM120 FP8 verify + shared cross-row page table deduplication** shrinks `bs = 16` verify scratch **9.66×** (`5,120 → 530 MiB`) and speeds up the verify kernel **4.45×** (`324.69 → 72.91 μs`).

![DFlash2 Single-Stream Acceleration vs Concurrency Bottlenecks](figures/feishu_14_dflash2_decode.png)

![SM120 FP8 + Shared Page-Table Verify Co-Design](figures/feishu_15_dflash2_verify.png)

## Pre-trained Lookahead Predictor (`m = 3`)

The fine-tuned `m = 3` (`L - 3` pre-MoE) `LookaheadQueryAdapter` checkpoint is tracked directly in this repository at [`cache/lookahead_adapters_m3.pt`](cache/lookahead_adapters_m3.pt):

- **Path**: [`cache/lookahead_adapters_m3.pt`](cache/lookahead_adapters_m3.pt) (`90.09 MiB` FP32 checkpoint / `~45 MiB` BF16 in VRAM)
- **SHA-256**: `89c0684d0218f27f1713861cfdb7a06160bf77392f4073d8f4276a28757d351a`
- **Format**: PyTorch `dict[int, state_dict]` keyed by all 10 QSA layer IDs `L ∈ {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}` (`LookaheadQueryAdapter(hidden_size=2048, q_dim=512, rank=512)`, distilled from layer `L - 3` pre-MoE hidden states; can also be re-distilled in ~45 s via `scripts/train_lookahead_adapter.py`).

Standalone loading example:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LookaheadQueryAdapter(nn.Module):
    def __init__(self, hidden_size=2048, q_dim=512, rank=512):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.lin = nn.Linear(hidden_size, q_dim, bias=False)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, q_dim, bias=False)

    def forward(self, h_la: torch.Tensor, q_base: torch.Tensor) -> torch.Tensor:
        hn = F.rms_norm(h_la, (h_la.shape[-1],), self.norm.weight, 1e-6)
        return q_base + F.linear(hn, self.lin.weight) + F.linear(F.silu(F.linear(hn, self.down.weight)), self.up.weight)

ckpt = torch.load("cache/lookahead_adapters_m3.pt", map_location="cuda")
adapters = {}
for layer_id, sd in ckpt.items():
    m = LookaheadQueryAdapter().cuda()
    m.load_state_dict(sd)
    adapters[int(layer_id)] = m.to(torch.bfloat16).eval()
```

## Quick Start

```bash
# 1. Build unified ABI v2 CUDA + io_uring library and host unit tests
make NVCC_ARCH=-arch=sm_120 build/libmflash_unified.so build/test_unified_plugins
./build/test_unified_plugins

# 2. Extract 20.48 GB N-gram table to NVMe (`cache/lookahead_adapters_m3.pt` is included in the repo)
export QWEN4_MODEL_PATH=/path/to/Qwen4-35B-A3B
python3 scripts/extract_qwen4_ngram_ssd.py --model-path "$QWEN4_MODEL_PATH" --out /path/to/nvme/qwen4_ngram_fp8.bin

# 3. Run unified L1/L2/NVMe benchmark (reads QWEN4_MODEL_PATH from env)
python3 scripts/bench_unified_engine.py \
  --adapters-path cache/lookahead_adapters_m3.pt \
  --ssd-path /path/to/nvme/unified_bench.bin \
  --ngram-ssd-path /path/to/nvme/qwen4_ngram_fp8.bin \
  --dram-gib 7.5 --ctx 32768 --bs 32

# 4. Regenerate paper/article figures from results/*.json
python3 scripts/plot_feishu_hero_and_dflash2.py
```
