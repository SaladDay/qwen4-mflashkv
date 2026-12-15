# Qwen4 on one RTX 5090 with 80 GiB of active KV

**32 concurrent 256K prompts, 1,032 decode tok/s.** A single 32 GB RTX 5090 held 2.375 GiB of historical KV pages on the GPU. [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) fetched missing pages from one PCIe 4.0 ×4 NVMe SSD. No host KV cache or trained predictor was needed.

These measurements come from an experimental SGLang build. See the [current release](../../README.md) for the trained predictor and the [earlier guide](../../docs/host-cache.md#quick-start) for the host-cache engine.

## Capacity and throughput

| Requests × input | Prompt KV | GPU page cache | Aggregate decode | Per request | Time including prefill |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 × 4K | 5 GiB | 3.39 GiB | 4,198 tok/s | 32.80 tok/s | 46.9 s |
| 32 × 128K | 40 GiB | 3.39 GiB | 1,384 tok/s | 43.24 tok/s | 266 s |
| **32 × 256K** | **80 GiB** | **2.375 GiB** | **1,032 tok/s** | **32.25 tok/s** | **526 s** |
| **8 × 1M** | **79.96 GiB** | **2.375 GiB** | **615 tok/s** | **76.88 tok/s** | **1,549 s** |

We compared the same prompts in the same order. GPU-only KV required seven sequential batches at 128K and sixteen at 256K. Each measurement used one card.

| Workload | GPU-only batches | GPU-only decode | Aggregate decode gain | GPU-only time including prefill |
| --- | ---: | ---: | ---: | ---: |
| 32 × 128K | 6 × 5 and 1 × 2 | 552 tok/s | 2.51× | 253 s |
| 32 × 256K | 16 × 2 | 252 tok/s | **4.10×** | 506 s |
| 8 × 1M | One prompt exceeded the token budget | — | — | — |

At 256K, batching 32 requests increased aggregate throughput while reducing the rate per active request from about 126 to 32.25 tok/s. With 256 output tokens per request, serial prefill took most of the time. The GPU-only batches finished the full workload 20 seconds sooner.

## How prefetch works

Each of Qwen4's ten sparse attention layers packs four tokens of FP8 KV into one 4 KiB page. The compressed index stays on the GPU. Adjacent tokens often attend to the same pages.

![The previous query schedules reads. The current query selects pages for attention and prepares the next step.](../../figures/previous-query/prefetch.png)

1. **At layer L − 3**, reserve slots for the 512 pages chosen by the previous token at layer L. Request only missing pages. The last prefill query seeds the first prediction.
2. **At layer L**, score the full index once. Save the top 512 page IDs for the next step, giving pages that already have slots a bonus of `0.15 × max(mean score, 0.1)`.
3. **For attention**, reuse those scores to select the best 512 pages among cached pages and planned arrivals. Wait for the outstanding reads. A desired page outside that set is skipped, so selection is approximate.

## Read overlap

We replayed the same 32 × 256K token history and changed only when the GPU submitted the reads. Nsight Systems captured steps 51–90, covering 400 read windows per run.

![Read submission three layers early overlapped 48.2% of read time with compute. Submission at the attention layer overlapped 0%.](../../figures/previous-query/overlap.png)

| Read submission | Pages requested | Read per step | Mean decode step |
| --- | ---: | ---: | ---: |
| At attention | 518,401 | 50.63 MiB | 33.94 ms |
| Three layers early | 519,074 | 50.69 MiB | **24.51 ms** |

Mean step time fell **27.8%** with a 0.13% difference in read volume. Overlap measures how much of the GPU issue-to-completion interval coincided with other compute kernels. It excludes the read and write kernels themselves. Page counts come from the engine counters for the same interval. The separate unprofiled throughput run averaged 71.43 MiB per step across 245 steps.

### When the KV fits on the GPU

Each row below uses 5 GiB of prompt KV. We ran each configuration once on the same card with identical prompts and greedy generation. Native and paged attention use different kernels and selection rules.

| Input | GPU-only KV | Three layers early | At attention | Prefetch vs. GPU-only |
| --- | ---: | ---: | ---: | ---: |
| 32 × 16K | 2,479 tok/s | 2,632 tok/s | 1,947 tok/s | +6.2% |
| 1 × 512K | 141.5 tok/s | 129.5 tok/s | — | −8.5% |

## Perplexity

| Input | GPU-only PPL | MFlashKV PPL | Relative change | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 32 × 128K | 5.17722 | 5.18336 | +0.119% | −0.404% to +0.622% |
| 32 × 256K | 5.19256 | 5.19953 | +0.134% | −0.393% to +0.634% |

Each length used 32 GovReport continuations with 255 teacher-forced decode predictions per request, or 8,160 scored positions. Both engines saw the same history and used matching prefill chunk sizes. We resampled paired requests 10,000 times. The two lengths share targets, so we report them separately. These results cover this corpus at 128K and 256K. We did not measure 1M perplexity.

## Prefill

Each request temporarily uses the entire GPU page pool during serial prefill. Once all requests finish prefill, we load the initial decode pages for the batch.

| Input | Configuration | Chunk | KV read during prefill and setup | Prefill and setup | Decode |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 × 256K | Earlier M3 | 2K | 885.4 GiB | 1,001 s | 1,141 tok/s |
| 32 × 256K | Previous query | 8K | 3.75 GiB | 518 s | 1,032 tok/s |
| 8 × 1M | Earlier M3 | 2K | 4.24 TiB | 41.2 min | 451 tok/s |
| 8 × 1M | M3 with full pool | 2K | 3.08 TiB | 33.4 min | 445 tok/s |
| 8 × 1M | Previous query | 4K | 2.18 TiB | 25.8 min | 615 tok/s |

Full-pool reuse alone cut prefill and setup time by 19% at 1M. The final configuration also changed chunk size and selection. An 8K chunk exhausted GPU memory at 1M. At 256K, the new configuration traded 9.6% lower decode throughput for 48.2% less time in prefill and setup.

## Why keep equal cache sizes?

In an offline replay, we fit a fixed layer allocation on two 128K traces and tested it on two other requests at both lengths. Holding the total page budget constant reduced simulated decode reads by **14.92% at 128K** and **3.74% at 256K**. At 256K, layers 3 and 7 saved 11,885 reads, but the other eight layers added 8,550. Even fitting each test group directly saved only 17.15% and 5.20% on the sampled grid. We kept equal layer budgets for all end-to-end runs.

## Measurement notes and data

- **Setup.** Qwen4-35B-A3B with RadixArk NVFP4 experts, Marlin, FP8 KV and CUDA Graph decode. The GPU manages the NVMe queue. The host provides a 4 MiB DMA buffer and holds the input embedding and 19.07 GiB N-gram table. The GPU page-cache sizes exclude weights, index, recurrent state and workspace.
- **Inputs.** Independent [GovReport test](https://huggingface.co/datasets/ccdv/govreport-summarization/tree/4e21184e01ae8017e2c036e180fe5e541fef60a0/document) excerpts or groups of reports, fixed batches, no shared prefix cache or speculative decoding. K means 1,024 tokens. The 1M prompt is 1,048,064 tokens. The tested GPU-only allocator admitted 702,144 tokens at batch one.
- **[Decode records](decode.csv).** Divide total measured output tokens by total decode seconds across matching rows. We time the final 245 steps of 256 outputs and count tokens before the first stop. Batch time includes serial prefill, cache setup, generation and cleanup. It excludes loading, tokenization and HTTP. Long GPU-only comparisons used separate RTX 5090s and the same chunk sizes as the corresponding MFlashKV runs.
- **[Read windows](overlap.csv).** Each row sums ten layers for one step. Divide total overlapped nanoseconds by total read-window nanoseconds. KV volume counts requested pages, excluding writes and internal drive amplification.
- **[Paired losses](perplexity.csv).** Exponentiate mean negative log likelihood for each length and engine. Use the same request indices for both sides of each bootstrap sample.
- **[Layer budgets](layer-budget.csv).** Two requests shared each layer's cache. We used fixed totals of 55,520 and 38,910 pages, scaled from the two 32-request budgets. Replay used native query scores, skipped the first 63 steps and counted 192 steps. These traces cannot establish PPL or serving performance for a different allocation.
