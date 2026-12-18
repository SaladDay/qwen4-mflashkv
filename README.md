# MFlashKV for Qwen4

[Download Index](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.3.0) · [Run locally](runtime/README.md) · [Technical report](results/adaptation/README.md) · [Benchmarks](benchmarks/JOINT.md) · [Training](training/joint/ADAPTATION.md)

**Index** is a post-trained Qwen4-35B-A3B for GPU-managed NVMe inference. On **one 32 GB RTX 5090** it decoded **56 × 256K** at **545 tok/s** with **140 GiB of active KV** in one batch. It delivered **1,139 tok/s at 32 × 256K**, **531 tok/s at 8 × 1M** and **5,375 tok/s at 128 × 4K**.

We adapted [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) to Qwen4 by running each sparse layer’s own indexer three layers early. The GPU starts one read while the model computes. At attention, the same indexer chooses again from the pages that are available. **We trained the query weights for both decisions.** This adds no parameters and keeps the original weight layout.

![Rates, exact QA answers and natural stops on the same RTX 5090 at two batch sizes](figures/joint/index-baseline.png)

Each column is a separate test. QA counts exact answers. EOS counts briefings that ended naturally within 4,096 tokens. The GPU-only decode and [QA runs](results/lookahead/qa/qahbm256.scores.json) split 32 requests into 11 batches. Its KV budget cannot hold one 1M request.

## What does the SSD make possible?

Our [GPU-only configuration](results/lookahead/decode/basewaves.json) fits three 256K prompts at once. Serving the same 32 inputs in waves delivered **318 tok/s**. Moving the history to NVMe let the original model serve all 32 at **570 tok/s** with on-demand reads. Index ran the batch at **1,139 tok/s**. Native reached **1,220 tok/s** with the original weights. Its policy changes which pages are selected, favors resident pages and starts reads early. Together these changes cut reads from 112.92 to 44.44 MiB per step. A [separate timing experiment](results/joint/ONLINE.md#how-much-time-does-issuing-reads-early-save) measures the effect of early submission alone.

| Requests × context | Active KV (GiB) | GPU KV pool (GiB) | Decode tok/s | tok/s per request | Prefill + setup (s) | Batch time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1 × 4K](results/native/decode/indexroom4.json) | 0.04 | 4.5 | 125 | 124.9 | 1.5 | 3.6 |
| [4 × 4K](results/native/decode/indexroom4.json) | 0.16 | 4.5 | 448 | 112.0 | 1.2 | 3.6 |
| [32 × 4K](results/native/decode/indexroom4.json) | 1.25 | 4.5 | 2,302 | 71.9 | 9.9 | 13.4 |
| [96 × 4K](results/native/decode/indexroom4.json) | 3.75 | 4.5 | 4,806 | 50.1 | 29.7 | 34.8 |
| [128 × 4K](results/native/decode/indexroom4.json) | 5.00 | 4.5 | 5,375 | 42.0 | 39.7 | 45.8 |
| [1 × 16K](results/native/decode/indexshort16.json) | 0.16 | 3.5 | 124 | 124.3 | 2.1 | 4.2 |
| [4 × 16K](results/native/decode/indexshort16.json) | 0.62 | 3.5 | 445 | 111.2 | 3.6 | 6.0 |
| [32 × 16K](results/native/decode/indexshort16.json) | 5.00 | 3.5 | 2,288 | 71.5 | 28.9 | 32.5 |
| [8 × 64K](results/native/decode/indexshort16.json) | 5.00 | 3.5 | 795 | 99.4 | 29.1 | 31.7 |
| [32 × 256K](results/native/decode/index256.json) | 80.00 | 3.5 | 1,139 | 35.6 | 479.9 | 487.1 |
| [48 × 256K](results/native/decode/indexwide48.json) | 120.00 | 1.75 | 739 | 15.4 | 770.2 | 786.6 |
| [56 × 256K](results/native/decode/indexpeak56.json) | 140.00 | 1.25 | 545 | 9.7 | 1,181.9 | 1,208.0 |
| [8 × 1M](results/native/decode/index1m.json) | 79.96 | 2.375 | 531 | 66.4 | 1,177.0 | 1,181.0 |
| [12 × 1M](results/native/decode/indexwide12.json) | 119.94 | 1.25 | 570 | 47.5 | 2,799.5 | 2,805.0 |

The table shows **Index** with a +0.15 cache residency bonus. Active KV counts all FP8 history at the start of decode, at 10 KiB per token. The GPU pool excludes the model, compressed index and workspaces. K means 1,024 and the 1M timing prompts contain 1,048,064 tokens.

We count tokens delivered before EOS over 245 synchronized steps. For these 256-token runs, prefill dominates. At 32 × 256K the full batch took **487 seconds** against 462 seconds across the GPU-only batches. Longer answers also leave idle slots when requests end at different times. In [free generation](results/adaptation/README.md) Index delivered about **367 tok/s** after prefill at 8 × 1M. [Timing method](benchmarks/README.md#what-counts-as-throughput) · [All runs](results/native/decode.csv)

## What did training change?

[Native](results/adaptation/PROTOCOL.md) uses the original weights with the same early reads as Index. We use this comparison to estimate the effect of the weight update. Distill and Index + Mixer also change the backbone’s attention input mixers.

| Model | SWE tests / 100 | Submitted and passed / 100 | BFCL / 200 | LongBench v2 / 503 | Briefings ended / 40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, on demand | 69 | 36 | 132 | 268 | 40 |
| Native | 70 | 32 | 129 | 266 | 39 |
| Distill | 63 | 32 | 131 | 261 | 37 |
| **Index** | **73** | **34** | **130** | **266** | **40** |
| Index + Mixer | 69 | 26 | 130 | 259 | 37 |

On a [100-issue SWE-bench Verified subset](results/agents/README.md), Index passed the selected tests on seven issues that Native missed. Native passed four that Index missed. Counting only explicit submissions narrows the difference. These are local test results with one attempt per issue. The sample is too small to establish a general capability gain. Index repeated long passages in two BFCL episodes and recovered in one.

The task suites use mapped host pages. The 40 long briefings ran on NVMe. All 40 Index answers stopped naturally with no detected cycles. Two of the eight 1M answers began with outlines of 84 and 100 items, well beyond the requested 500-word format. At 8 × 1M, [perplexity](results/adaptation/README.md#five-models-on-the-same-nvme-path) changed by −0.07% relative to Native and exact answers fell from 37 to 35 out of 64.

We also [replayed 64 coding calls on NVMe](results/agents/README.md#one-model-call-per-coding-session-on-physical-nvme). On the same 1.63 million input tokens, Index delivered **2,046 tok/s** during decode versus **1,025** on demand. This excludes tool execution and grading.

## How it works

![A single early read at L−3 and a final selection at L](figures/joint/shared-index.png)

1. **At L−3**, the target layer’s input mixer and index query read the earlier residual. We average the estimate with the previous token’s query and search the compressed index.
2. **During compute**, the GPU submits and polls NVMe requests. Each 4 KiB page holds four tokens at one layer. The [Shared driver](https://github.com/MiniMax-AI/MFlashKV/pull/27) stages transfers through a 4 MiB host DMA buffer. This path uses no host KV cache. The separate 20.48 GB N-gram table and the input embeddings stay in host memory.
3. **At L**, the current query ranks resident and incoming pages. Long histories use 512 pages. A page outside both the forecast and the cache is unavailable for this step. Attention waits only for the outstanding reads.

[Post-training](training/joint/ADAPTATION.md) simulates that restriction. A frozen teacher scores the union of its own choices and the student’s proposals. The student learns to select pages early and rank the available pages at attention. We updated the ten existing index queries over 998 windows and 651,383 continuation positions. Keys, mixers and all other weights stay fixed.

## Run Index

Start with [GPU-only setup](runtime/README.md#start-without-a-storage-target), then [download and verify the weights](runtime/README.md#index-checkpoints). The 65 MiB file contains the complete replacement tensors relative to the pinned base.

- [Run with the base and update together](benchmarks/JOINT.md#run-index-on-long-prompts) to reproduce the measured configuration.
- [Export 11 standalone shards](runtime/README.md#write-a-complete-checkpoint) with 46 GiB of free disk. Use the exported model with `ADAPTER=native:residual` and omit `--adaptation`.

Both use [SGLang](runtime/README.md) with NVFP4 experts via Marlin and 71 FP8 projections. The [local worker](runtime/SERVE.md) accepts variable-length requests at batch boundaries for one trusted user.

> [!CAUTION]
> SSD tests overwrite raw blocks on a dedicated scratch partition. Read [the device requirements](runtime/README.md#attach-one-disposable-partition) before attaching it. Training and GPU-only tests need no raw device.

## Further experiments

[Distill v0.2.0](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.2.0) · [Earlier training runs](results/joint/ONLINE.md) · [Predictor scaling](results/lookahead/README.md#lookahead-predictor-scaling) · [Independent predictor](cache/qwen4-l3.safetensors) · [One-layer lead](results/native/README.md) · [NVFP4, FP8 and speculative decoding](results/lookahead/README.md#what-stayed-in-the-engine) · [Previous-query baseline](results/previous-query/README.md) · [Host cache](docs/host-cache.md)

This project builds on [MiniMax M4](https://github.com/MiniMax-AI/MiniMax-M4), [MFlashKV](https://github.com/MiniMax-AI/MFlashKV), [SGLang](https://github.com/sgl-project/sglang) and [FlashInfer](runtime/NOTICE). Each study reports its own runtime configuration.
