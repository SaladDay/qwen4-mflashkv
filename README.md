# MFlashKV for Qwen4

[Weights](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.2.0) · [Run locally](runtime/README.md) · [Technical report](results/joint/ONLINE.md) · [Benchmarks](benchmarks/JOINT.md) · [Training](training/joint/README.md)

On **one 32 GB RTX 5090**, Qwen4-35B-A3B served **56 × 256K** in a single batch with **140 GiB of active KV** on NVMe. At **32 × 256K** it decoded **1,221 tok/s**, up from 570 with on-demand reads. At **12 × 1M** it decoded **570 tok/s**. The highest rate we measured on short prompts was **5,375 tok/s at 128 × 4K**.

Qwen4 normally decides which KV pages it needs when it reaches attention. We run the **same indexer three layers early** to start an NVMe read. At attention the current query selects again from the available pages. Both decisions use Qwen4’s own weights. The architecture adds **zero parameters**.

**Distill** is our jointly trained model. We trained the attention input mixers and the index queries on long answers that Qwen4 generated with the early selector. During training the student can attend only to resident pages and those chosen for the single early read. It learns from an original Qwen4 teacher that can search the full history.

![Aggregate decode on one RTX 5090, with separate answer and natural stopping checks at 1M](figures/joint/systems.png)

In the chart, QA counts exact answers to 64 questions. EOS counts natural stops on eight separate 1M briefings, each with a 4,096-token budget. We also [read the drafts and checked for recurring lists](results/joint/ONLINE.md#did-the-model-finish). A stop alone cannot establish that an answer is useful.

## Performance on one 32 GB RTX 5090

| Batch | Active KV, GiB | GPU KV pool, GiB | Decode tok/s | Per request | Batch time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 4K | 0.04 | 3.5 | **124** | 124.5 | 3.6 s |
| 96 × 4K | 3.75 | 3.5 | **4,743** | 49.4 | 35.1 s |
| 128 × 4K | 5.00 | 3.5 | **4,620** | 36.1 | 46.5 s |
| 128 × 4K | 5.00 | 4.5 | **5,375** | 42.0 | 46.0 s |
| 32 × 16K | 5.00 | 3.5 | **2,302** | 71.9 | 32.4 s |
| 32 × 256K | 80.00 | 3.5 | **1,221** | 38.1 | 485.7 s |
| 48 × 256K | 120.00 | 1.75 | **785** | 16.4 | 785.2 s |
| 56 × 256K | 140.00 | 1.25 | **581** | 10.4 | 1,201.8 s |
| 8 × 1M | 79.96 | 2.375 | **538** | 67.3 | 1,174.1 s |
| 12 × 1M | 119.94 | 1.25 | **570** | 47.5 | 2,788.6 s |

These are aggregate rates for **Distill, +0.15**. The [GPU-only run](results/lookahead/decode/basewaves.json) allocated 796,288 token slots. That fits three 256K prompts at a time. A single 1M prompt exceeds this budget. The GPU-only run processed the same 32 inputs in 11 batches at 318 tok/s. With on-demand SSD reads the original model ran all 32 at 570 tok/s. Using the trained model and early reads reached **2.14×** that rate. Unmodified Qwen4 with the same early reads reached 1,220 tok/s.

Decode counts tokens delivered before EOS over 245 synchronized steps. For 256 generated tokens per request, prefill dominates. The 32 × 256K batch took 486 s including prefill and setup, versus 462 s across the GPU-only batches. The **3.84×** decode ratio does not measure end-to-end latency.

In a separate [free-generation test](results/joint/ONLINE.md#what-happens-when-one-answer-is-much-longer), the 8 × 1M batch delivered about 328 tok/s after prefill. Shorter answers left idle slots until the longest request finished.

Active KV counts all FP8 history at the start of decode, at 10 KiB per token. The GPU KV pool excludes the model, compressed index and workspaces. K denotes 1,024. The 1M timing inputs contain 1,048,064 tokens. [Per-run data](results/native/decode.csv) · [Timing method](benchmarks/README.md#what-counts-as-throughput)

## What changed in the model?

![The target indexer starts a read at L−3 and selects again at L](figures/joint/shared-index.png)

1. **At L−3**, the target layer’s mixer and index projection read an earlier residual state. We average that estimate with the previous token’s query and search the compressed index.
2. **While the model computes**, the GPU reserves slots and issues NVMe reads. Each 4 KiB page holds four tokens at one attention layer. The [driver](https://github.com/MiniMax-AI/MFlashKV/pull/27) uses a 4 MiB host DMA buffer for transfers. There is no persistent host KV cache.
3. **At L**, the current query ranks resident and incoming pages. Long histories use 512 pages. Attention waits for outstanding reads, with no second trip to the SSD. A page missed by both the cache and the forecast is unavailable for that step.

We took the early read idea from [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) and [MiniMax M4](https://github.com/MiniMax-AI/MiniMax-M4). The [joint training runs](results/joint/ONLINE.md#joint-training-on-generated-answers) update the attention input mixer and index query in each of the ten sparse attention layers. With only the pages that an early read can make available, the decoder learns to predict the next token. The indexer learns which pages to fetch. We retain the original key rows and weight layout.

## What did training change?

LongBench v2 uses the full 503-question set. The 132 exact-match questions come from two 1M inputs. Both tests use mapped host pages. The last column counts separate 4,096-token briefings on physical NVMe.

| System | LongBench v2 | 1M QA exact | 1M natural stops |
| --- | ---: | ---: | ---: |
| Original, on demand | 268/503 | 92/132 | 8/8 |
| Native, no bonus | 265/503 | 98/132 | 8/8 |
| Native, +0.15 | 266/503 | 95/132 | 8/8 |
| Online, +0.15 | 272/503 | 58/132 | 6/8 |
| Response, +0.15 | 265/503 | 90/132 | 7/8 |
| Recovery, +0.15 | 261/503 | 96/132 | 6/8 |
| Distill, +0.15 | 261/503 | 100/132 | 8/8 |
| Replay, +0.15 | 263/503 | 97/132 | 7/8 |

The closest control is **Native +0.15**. It uses the same early reads and the unmodified weights. Both finished all eight physical briefings. Distill answered five more questions exactly on two other 1M prompts and five fewer on LongBench v2. The two QA prompts are too few to establish a general gain. IFEval strict fell from 436 to 433 out of 541.

Online and Recovery are historical controls. Their [training replay had a writeback error](results/joint/ONLINE.md#joint-training-on-the-deployed-decoder). Distill trained independently.

The [long-answer study](results/joint/ONLINE.md#did-the-model-finish) explains why we chose Distill. Online had the highest LongBench score in this comparison, yet looped for over 7,000 tokens in one answer. Distill finished all eight separate 8,192-token tests. It still overran word counts and produced a 100-item outline before one physical briefing. We saw no persistent cycles in these 16 outputs. This is a limited test, and errors of fact remain.

At **32 × 256K** with a 4,096-token limit, Distill finished 29/32 answers, Native finished 31/32 and Original finished 32/32. The four incomplete drafts continued covering new reports. [Review of the capped answers](results/joint/ONLINE.md#did-the-selected-model-finish-at-higher-concurrency)

In [multi-turn agent tests](results/agents/README.md), Distill passed **63/100** coding issues against **69/100** for Original with the same selected tests. Requiring an explicit submission gives 32 vs 36. Distill repeated long passages while reasoning on two issues. It recovered on one. On BFCL long context the pair scored **131 vs 132 out of 200**. Both studies used mapped pages.

We also [replayed one model call from each of 64 coding sessions](results/agents/README.md#one-model-call-per-coding-session-on-physical-nvme) in a single batch on NVMe. On the same 1.63 million input tokens, Distill delivered **2,163 tok/s** during decode versus **1,025** on demand. Prefill took about 91 seconds in both runs. This timing excludes tool execution.

## Run it

Start with the [verified base and GPU-only setup](runtime/README.md#start-without-a-storage-target). Then [download and verify Distill](runtime/README.md#install-the-jointly-trained-model). Its 65 MiB file contains all 20 replacement tensors. Choose one way to load it.

- **Use the base and update together.** The [benchmark commands](benchmarks/JOINT.md#run-distill-on-long-prompts) load the file directly and set the measured +0.15 prefetch bonus.
- **Build a complete Qwen4 directory.** The [export command](runtime/README.md#write-a-complete-checkpoint) produces 11 standalone shards. It needs 46 GiB of disk space. Use the exported directory with `ADAPTER=native:residual` and omit `--adaptation`.

Both paths use the [SGLang runtime](runtime/README.md) with NVFP4 experts via Marlin and 71 FP8 projections. The [local worker](runtime/SERVE.md) accepts variable-length requests at batch boundaries. It serves one trusted user with greedy text generation and has no uptime guarantee.

> [!CAUTION]
> SSD tests overwrite raw blocks on a dedicated scratch partition. Read [the device requirements](runtime/README.md#attach-one-disposable-partition) before attaching it. Training and GPU-only tests need no raw device.

## Further experiments

[Independent predictor](cache/qwen4-l3.safetensors) · [Predictor scaling](results/lookahead/README.md#lookahead-predictor-scaling) · [One-layer lead](results/native/README.md) · [NVFP4, FP8 and speculative decoding](results/lookahead/README.md#what-stayed-in-the-engine) · [Previous-query baseline](results/previous-query/README.md) · [Host cache](docs/host-cache.md)

This project builds on [MFlashKV](https://github.com/MiniMax-AI/MFlashKV), [SGLang](https://github.com/sgl-project/sglang) and [FlashInfer](runtime/NOTICE). Each study reports its own runtime configuration.
