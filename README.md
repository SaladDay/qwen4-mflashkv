# MFlashKV for Qwen4

A single **RTX 5090** can decode **48 requests at 256K tokens each** with Qwen4-35B-A3B. That is **120 GiB of active KV** on a 32 GB GPU. The GPU holds a compressed index and a small working set. It reads missing KV pages from an NVMe SSD while the model runs.

![Aggregate decode rates for the same requests on one RTX 5090.](figures/lookahead/throughput.png)

| Input batch | Active KV | GPU-only decode | MFlashKV decode | Per request | Batch time with MFlashKV |
|---|---:|---:|---:|---:|---:|
| 32 × 256K | 80.00 GiB | 318 tok/s in 11 batches | **1,235 tok/s** | 38.6 tok/s | 486 s |
| 48 × 256K | 120.00 GiB | 326 tok/s in 16 batches | **867 tok/s** | 18.1 tok/s | 785 s |
| 8 × 1M | 79.96 GiB | Exceeds capacity | 527 tok/s | 65.9 tok/s | 1,178 s |
| 12 × 1M | 119.94 GiB | Exceeds capacity | 588 tok/s | 49.0 tok/s | 2,796 s |

At 32 × 256K, keeping all 32 requests active raised aggregate decode throughput **3.89×**. Prefill still dominates these 256-token generations. The smaller GPU-only batches finished the full workload in 462 seconds. At 1M even a single input exceeds this setup’s GPU-only budget.

On forced continuations, perplexity rose **0.66% at 32 × 256K** and **1.53% at 8 × 1M** relative to on-demand storage with full access to the original sparse selection. The [technical report](results/lookahead/README.md) includes attention retention, paired generation scores, overlap traces, predictor scaling and cases where a simpler strategy was faster.

## Adapting MFlashKV to Qwen4

In [MiniMax M4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf) the sparse indexer already knows which blocks attention will use two layers ahead (Eq. 6, Fig. 11). Qwen4 computes its index query at the attention layer itself. Our adaptation separates **which pages to fetch** from **which pages to attend to**.

![Three layers before QSA, average the predicted and previous queries, rank pages and start reading misses. At QSA, use the current query to select from resident and incoming pages.](figures/lookahead/prefetch.png)

Each of Qwen4’s ten sparse attention layers packs four tokens of FP8 KV into one 4 KiB page. At 256K tokens a request holds **2.5 GiB** of KV, yet each layer normally looks up only **512 historical pages** for the next token. We keep the compressed index on the GPU and put the full page history on NVMe.

1. **Predict at L−3.** A [trained head](scripts/lookahead.py) estimates the current token's index query three layers early. Average that estimate with the previous token's actual query, then rank the history once. Adjacent tokens often need the same pages.
2. **Read while the model computes.** The GPU [reserves slots](src/qwen_pure_lru.cuh) and [issues reads](src/mflashkv_qwen4_local.cu) for misses on a separate stream. The next layers execute concurrently. The Shared NVMe target uses host DMA buffers. It needs no host KV cache.
3. **Select again at L.** The [SGLang integration](scripts/bench_fullcard_sglang.py) ranks cached and incoming pages with the real query. Attention waits for the outstanding reads. There is no second round of I/O. A page that neither the cache nor the prediction supplied remains unavailable, so this step is approximate.

During serial prefill each request can use the [entire GPU page pool](scripts/page_window.py). At decode the requests share the pool. The GPU retains the index and live state throughout.

## Run it

Start with the [runtime setup](runtime/README.md) and [GPU-only example](benchmarks/README.md#first-run). This is a fixed-batch, text-only research runner for one GPU. You can also [run your own document](benchmarks/README.md#use-your-own-document). The supplied environment uses NVFP4 experts with Marlin, 71 FP8 projections and greedy decoding.

> [!WARNING]
> Local SSD runs overwrite raw blocks on an exclusive scratch partition. Read the [storage requirements](runtime/README.md#attach-one-disposable-partition) first. Training, GPU-only inference and offline analysis need no access to a raw device.

| Resource | What is included |
|---|---|
| [Checkpoint](cache/qwen4-l3.safetensors) | Ten BF16 heads, 45 MiB, [SHA256 and epochs](results/lookahead/training/checkpoint.json) |
| [Training](training/README.md) | Eight data sources, filtering, teacher capture, training and held-out evaluation |
| [Runtime](runtime/README.md) | SM120 overrides, FP8 projection export and the pinned [MFlashKV Shared target](https://github.com/MiniMax-AI/MFlashKV/pull/27) |
| [Experiments](benchmarks/README.md) | Input construction, GPU-only controls, storage runs, quality checks and Nsight Systems replay |
| [Results](results/lookahead/README.md) | Per-step timings, attention measurements, token losses and generation scores |

The implementation builds on [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV), [SGLang](https://github.com/sgl-project/sglang) and [FlashInfer](runtime/NOTICE). Earlier work remains available in the [previous-query report](results/previous-query/README.md) and the [host-cache guide](docs/host-cache.md). The numbers in those reports refer to their own configurations.
