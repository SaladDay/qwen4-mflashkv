# Learning to prefetch Qwen4 KV three layers early

[Implementation and checkpoint](../../README.md) · [Reproduction](../../benchmarks/README.md) · [Training](../../training/README.md)

The [MFlashKV design](https://arxiv.org/html/2612.09588v1#S5.SS5) gives storage time to fetch the pages a future attention layer needs. In Qwen4 the index query arrives at the layer that consumes it. Can a small predictor move those reads earlier without changing the backbone?

We train ten heads on frozen Qwen4 states and average the prediction with the previous query. At layer L the original query selects from the pages that are already present or arriving. This preserves a second chance to recover a valuable page and limits the model to one read round. Missing pages can still affect the answer.

![Prefetch at L−3, then use the current query to select from the available pages.](../../figures/lookahead/prefetch.png)

**What matters most is concurrency.** At 32 × 256K, one RTX 5090 holds 3.5 GiB of an 80 GiB history and decodes the batch at 1,235 tok/s. The same card with all KV on the GPU serves up to three of these prompts at once. For 256 output tokens, higher decode throughput does not compensate for the extra prefill time.

## Evaluation protocol

The [decode inputs](../../benchmarks/packets.py) ask for a briefing on distinct GovReport excerpts. No two requests in a batch share a source report. A 256K request has 262,144 input tokens. A 1M request has 1,048,064, leaving room for output and allocator padding. Each runs for 256 output tokens with greedy decoding. The model, prompt order and power limit are fixed. Throughput runs use one otherwise idle RTX 5090 and one dedicated NVMe partition. Training and teacher capture use additional cards.

- **Active KV** counts four-token pages across all ten sparse attention layers at the end of prefill, once per logical page. It excludes the index, weights, recurrent state and decode reserve. The GPU pool caches a subset of that history.
- **Decode tok/s** divides the number of scheduled tokens by the sum of 245 synchronized step times after the first 11 output tokens. The [per-run table](decode.csv) also counts useful tokens before the first stop token. Each timing is one batch or one complete sequence of GPU-only batches.
- **Batch time** starts after input preparation and model initialization. It includes serial prefill, cache preparation and all 256 output tokens. Short outputs make this workload prefill-bound.
- **Read MiB/step** counts missing 4 KiB pages across the entire batch. It excludes writes, index traffic, prefill and the initial cache fill. The reported size is logical KV payload.

We use two controls. **GPU only** keeps all QSA KV on the card and splits work into batches where needed. **At attention** keeps the same large batch and SSD path as the predictor, but reads the complete native page selection only once the actual query is available. It is the closest quality reference. All primary controls use identical FP8 projections and NVFP4 experts.

### Storage correctness

[CUDA graph replay](checks/graph.log) matched the expected packed BF16 data on all 290 steps across five tests, including eviction, partial tails and repeated references. [Address checks](checks/cap125.json) verified 480 page lookups on the 125 GiB build and rejected an out-of-range request. The [paged attention test](checks/selected.json) covers 16 sequence lengths, padding and invalid page IDs. These checks verify transport and layout. The model can still lose accuracy when the predictor misses a relevant page.

## Capacity and decode

| Requests × input | Active KV | GPU pool | Decode tok/s | Per request | Read MiB/step | Prefill + setup | Batch time |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 × 256K | 80.00 GiB | 3.50 GiB | **1,235** | 38.59 | 42.44 | 479 s | 486 s |
| 48 × 256K | **120.00 GiB** | 1.75 GiB | 867 | 18.06 | 120.14 | 770 s | 785 s |
| 8 × 1M | 79.96 GiB | 2.375 GiB | 527 | 65.93 | 11.64 | 1,174 s | 1,178 s |
| 12 × 1M | **119.94 GiB** | 1.25 GiB | 588 | 49.04 | 23.72 | 2,790 s | 2,796 s |

Every request generated 256 tokens with no early stop. This table reports the trained L−3 predictor averaged with the previous query. See [decode.csv](decode.csv) for full precision and the [raw records](decode/) for every step.

**Prefill is still expensive.** At 32 × 256K, each request's 2.5 GiB history fits inside the 3.5 GiB pool during serial prefill. The only reads before generation are 3.50 GiB to seed the decode cache. At 48 × 256K the smaller pool required 128.90 GiB of reads including setup. At 8 × 1M and 12 × 1M those totals were 1.47 TiB and 4.55 TiB. Historical pages can be read many times across chunks. The 12-request run also uses a smaller 4K chunk to stay within memory.

The largest configurations run close to the memory limit. PyTorch retried some allocations at 48 × 256K and both 1M sizes. All completed on the specified 32 GB card. Even small differences in workspace or available VRAM may require reducing the GPU pool or chunk size.

### The same requests with all KV on the GPU

The [single-request allocator](decode/baselimit.json) admitted up to 821,632 total tokens, below the 1,048,064 needed for one 1M input. With 32 request slots the [budget](decode/baselimit32.json) fell to 730,880. These are measured SGLang limits for this configuration, including its model and workspace. We reject oversize batches before writing KV.

At 256K we reduced concurrency to three, which raised the GPU-only budget to 796,288 tokens. We kept prompt hashes, order, precision, output length and the 8K prefill chunk fixed. Each rate divides total generated tokens in the timed intervals by their combined duration.

| Workload | GPU-only batches | GPU-only tok/s | MFlashKV tok/s | Decode ratio | GPU-only batch time | MFlashKV batch time |
|---|---|---:|---:|---:|---:|---:|
| 32 × 256K | 10 × 3 + 1 × 2 | 318 | **1,235** | **3.89×** | 462 s | 486 s |
| 48 × 256K | 16 × 3 | 326 | **867** | **2.66×** | 683 s | 785 s |

The gain comes from letting more requests decode together. Throughput per active request decreases. With these long inputs and only 256 generated tokens, the GPU-only batches finished sooner overall.

### When the input fits in GPU memory

| Requests × input | GPU only, tok/s | L−3 + previous, tok/s | Read MiB/step |
|---|---:|---:|---:|
| 1 × 4K | 126 | 126 | 0 |
| 4 × 4K | 451 | 452 | 0 |
| 32 × 4K | 2,166 | 2,331 | 0 |
| 96 × 4K | 3,911 | 4,783 | 2.84 |
| 32 × 16K | 2,186 | 2,310 | 3.76 |
| 8 × 64K | 821 | 808 | 1.99 |
| 1 × 256K | 122 | 121 | 0 |
| 1 × 512K | 118 | 115 | 0.78 |

These [matched runs](decode.csv) compare two complete attention implementations. When all pages fit in the 3.5 GiB pool, no KV reads are needed during decode. The remaining throughput difference includes the paged attention kernel and fused gate. Even when the pool spills, throughput parity alone cannot establish how much storage latency is hidden.

With 128 requests at 4K the GPU-only allocation exceeds its budget. The storage run reached **4,890 tok/s** with 29.58 MiB of reads per step. All numbers count regular autoregressive tokens.

## Where does the speedup come from?

We ran four policies on the same ordered prompts. The shared GPU pool is 3.5 GiB at 256K and 2.375 GiB at 1M. Both lengths have approximately 80 GiB of active KV. All predictive policies use the same 0.15 residency bonus and the current query for the final page selection.

- **At attention** reads the full native selection on demand. No residency bonus influences selection.
- **Previous** prefetches the block IDs saved at the preceding step, with no prediction head.
- **L−3** uses the trained estimate alone.
- **L−3 + previous** averages the estimated query and the previous real query before one predictive scan.

| Policy | 32 × 256K tok/s | MiB/step | 8 × 1M tok/s | MiB/step |
|---|---:|---:|---:|---:|
| At attention | 570 | 112.92 | 331 | 30.79 |
| Previous | 1,198 | 58.09 | 581 | 16.04 |
| L−3 | 912 | 69.51 | 454 | 20.92 |
| L−3 + previous | 1,235 | 42.44 | 527 | 11.64 |

At 32 × 256K the fused predictor cut reads by **26.9%** versus previous selection, with a **3.1%** increase in aggregate decode throughput. At 8 × 1M it cut reads by **27.5%** but decreased throughput by **9.2%**. Saving a few MiB per step did not offset the work of predicting and scanning the long index. The previous-selection path scans it only at the target layer. The experiment compares complete policies and does not isolate the cost of each kernel.

Against waiting for the native selection at L, early prediction and reselection together gave **2.17×** the decode rate at 256K and **1.60×** at 1M. This comparison changes both the amount of I/O and its timing. The submission experiment below isolates timing.

## How much I/O overlaps computation?

The GPU owns the request plan. For every QSA layer the [planner](../../src/qwen_pure_lru.cuh) maps request-local page IDs to distinct logical ranges, reserves LRU slots and emits one operation per miss. The [Local backend](../../src/mflashkv_qwen4_local.cu) submits the reads on a separate CUDA stream. The model can score the new directory while the page data is still arriving. It must wait before attention consumes those pages.

The [MFlashKV Shared target](https://github.com/MiniMax-AI/MFlashKV/pull/27) leaves the Linux NVMe driver in place and reserves a poll queue. GPU kernels handle submission and completion during decode. The device transfers data through 1,024 host DMA slots of 4 KiB each. This 4 MiB staging area holds in-flight data. It does not cache KV between steps. The path works without PCIe peer DMA into GPU memory.

We replayed the same prompts and forced tokens twice. In the [late-read control](../../benchmarks/late-read.patch), prediction and slot reservation still occur at L−3. Only the submission of the reads moves to the point where attention needs the pages. Both runs use the same code for choosing pages. Their predicted-token hashes differ and miss counts vary slightly across runs, so we compare timing at matched input and report the actual traffic.

| 32 × 256K | Profiled MiB/step | Window covered | Exposed ms/step | Timed MiB/step | Timed ms/step |
|---|---:|---:|---:|---:|---:|
| Submit at L | 17.60 | 0.0% | 7.64 | 17.40 | 26.36 |
| **Submit at L−3** | **17.55** | **82.0%** | **1.41** | **17.38** | **19.99** |

Moving the reads forward shortened a forced decode step by **6.37 ms**. In this test the traffic differed by less than 0.3%. The free-generation workload follows a different sequence of tokens and reads more data.

At **8 × 32K**, we deliberately limited the page pool to 0.75 GiB so that the GPU still needed the SSD. [Two early runs](overlap.csv) covered 95.18% and 95.21% of read windows at 10.59 ms per step. Late submission covered 0% at 12.99 ms. All three runs read about 2 MiB/step during profiling. The two early runs also differed in their predicted-token hashes.

![GPU work and NVMe read windows on the same scale for one replayed step.](../../figures/lookahead/timeline.png)

Nsight Systems captured steps 51–90. Each row summarizes **400 read windows** from issue through GPU completion. We measure the intersection with the union of non-storage CUDA graph kernels, weighted by window duration. The figure shows step 70. Graph tracing can change scheduling, so the step time comes from a separate interval, steps 101–255, after trace collection stopped. The timing change need not equal the overlap percentage. The legacy `gpu_wait_ms` field is unused by this backend.

## What did training buy?

Each predictor sees the current token **before the feed-forward network at L−3**, three layers before the target indexer. We trained one head for each of the ten QSA layers. The backbone stayed frozen. The [5,220 training packets](training/manifest.jsonl) contain 257.9 million input tokens and 3,301,804 supervised positions per layer. Only the 348 validation packets informed checkpoint selection. The 308 test packets were scored once the heads were frozen.

![History attention mass in eight token-position bins, before cache recovery. The trained head exceeds the original L−3 and previous-query controls in every bin.](../../figures/lookahead/prediction.png)

The [standalone test](prediction/test.csv) gives each method 512 historical pages, with no cache bonus or access to already resident pages. History mass is the fraction of native sparse QSA attention probability on eligible historical pages that the proposal recovers. Core recall counts how many of the 32 highest-mass historical pages it proposes. Each sampled query and layer has equal weight.

| Token positions | Positions × layers | Method | History mass | Core recall |
|---|---:|---|---:|---:|
| All | 116,060 × 10 | Original L−3 | 73.65% | 80.31% |
| | | Previous selection | 86.11% | 92.03% |
| | | **Trained L−3** | **91.39%** | **96.86%** |
| ≥262,144 | 16,924 × 10 | Original L−3 | 40.83% | 45.98% |
| | | Previous selection | 74.45% | 83.79% |
| | | **Trained L−3** | **78.35%** | **88.67%** |
| ≥900,000 | 4,510 × 10 | Original L−3 | 37.91% | 41.50% |
| | | Previous selection | 73.12% | 81.91% |
| | | **Trained L−3** | **75.88%** | **85.40%** |

The two long-position subsets overlap. The last one covers ten packets across books, reports, Chinese articles and multi-document QA. It contains no million-token coding trace. Replaying the native query against the saved index gives 99.86% history mass in this bin. Rounding and top-k ties affect replay.

**Prefill labels versus decode.** Most labels come from prefill. We checked the label source on 25 [held-out decode windows](prediction/paired.csv). At positions ≥900,000, only 79 distinct token positions were available in this check. On those real decode states the original head retained 36.56% of history mass, the previous selection 72.23% and the trained head 77.05%. The larger test above and this small check agree on the ranking. The live experiments below measure what the model actually attends to.

### Why average two queries?

A stronger predictor can still generate more I/O. Two adjacent steps can both find important pages yet disagree on a long list of low-weight pages. That disagreement costs a 4 KiB read per miss.

On [16 validation windows](calibration/rows.jsonl) we compared the prediction, the previous query and their equal-weight average. The simulation estimates the per-step traffic of equal request quotas. Coverage counts native history in the GPU pool after the predicted reads.

| Simulated workload | Query | Read MiB/step | History covered | Core covered |
|---|---|---:|---:|---:|
| 32 × 256K | Previous | 58.66 | 88.81% | 93.91% |
| | Prediction | 82.01 | 88.70% | 94.47% |
| | **Mean** | **42.03** | **89.41%** | **95.11%** |
| 8 × 1M | Previous | 12.96 | **86.13%** | 90.88% |
| | Prediction | 17.65 | 85.30% | 90.85% |
| | **Mean** | **8.85** | 85.54% | **91.07%** |

The mean reduced simulated traffic by roughly half versus prediction alone. At 1M it also gave up 0.59 percentage points of historical coverage relative to the previous query. We chose the same 50:50 mix at every layer and length before running the live comparisons. See the [full sweep](calibration/sweep.jsonl) and [replay procedure](../../training/README.md#select-a-prefetch-policy).

## Lookahead predictor scaling

A wider head can rank pages better in isolation. Does that translate into fewer SSD reads once the previous query and GPU cache are available?

We varied only the hidden width of the SiLU branch. Every run used the same 5,220 training packets, teacher states, ridge sample, optimizer, 12 epochs and checkpoint rule. All standalone scores below come from the **same 41,380 layer queries at positions ≥900,000 on validation**. Test packets were excluded from the width comparison.

| Width | Parameters | BF16 | History mass | Core recall | Ten heads at B=32 | 32 × 256K reads | 8 × 1M reads |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 13.76M | 26.25 MiB | 74.46% | 83.85% | 122 µs | 42.45 | 8.94 |
| **512** | **23.59M** | **45 MiB** | **76.18%** | **85.72%** | **127 µs** | **42.02** | **8.85** |
| 2,048 | 62.91M | 120 MiB | 77.47% | 86.95% | 451 µs | 42.19 | 8.85 |
| 4,096 | 115.34M | 220 MiB | 77.79% | 87.16% | 1,088 µs | 42.78 | 8.95 |

Projection times are medians from CUDA graph replay and exclude ranking and storage. Reads are **simulated MiB/step**, using 50:50 fusion on the 16 calibration windows. The total budget for the ten predictors and GPU page pool stays constant. Each extra 4 KiB of weights removes one cache slot. [Full measurements](scaling/width.csv) also include fixed-pool and prediction-only comparisons.

At equal total memory, widening from 512 to 4,096 improved standalone history mass by **1.60 percentage points**. Fused history coverage changed from 89.41% to 89.38% at 256K and from 85.54% to 85.56% at 1M. With the same KV pool and no charge for the extra weights, simulated 256K traffic fell just 1.0%, from 42.02 to 41.61 MiB/step.

**Can a larger head replace fusion?** At 1M the 4,096-wide head alone covered 85.98% of history, slightly above 85.54% for the 512-wide blend. It needed 17.68 MiB/step, almost twice the 8.85 MiB/step for the blend. At 256K it covered 89.24% versus 89.41%, at 82.31 versus 42.02 MiB/step. No standalone width matched both coverage and traffic.

The largest predictor crossed our one-point threshold for both standalone metrics, so we replayed it on the real SSD with 872,704 cache slots. It reached **1,204 tok/s** at 42.20 MiB/step, compared with 1,235 tok/s at 42.44 MiB/step for width 512. The wider head saved 0.24 MiB per step and ran 2.5% slower in this comparison. We retained width 512. The [training instructions](../../training/README.md#predictor-scaling) and [checkpoint hashes](scaling/hashes.json) cover all four widths.

## Accuracy on the running model

### Forced continuations

The model sees unmodified GovReport text and the first token of a held-out continuation. It predicts the next 255 tokens under teacher forcing. We match both the context and target hashes before computing a difference. Every run uses native sparse QSA as the reference selection rule. Our same-batch control makes the entire history available on NVMe and issues reads after selection.

We report the relative change in perplexity, `100 × (exp(mean paired NLL difference) − 1)`. The 95% intervals resample complete requests in pairs 10,000 times. They capture variation across these prompts. They do not include other datasets, retraining or run-to-run variance. For 8 × 1M there are just eight independent prompts.

| Requests × input | Page selection | PPL | Δ PPL [95% interval] |
|---|---|---:|---:|
| 32 × 256K | Native | 5.1876 | — |
|  | Previous | 5.2087 | +0.41% [−0.06, +0.87] |
|  | L−3 | 5.2090 | +0.41% [−0.02, +0.83] |
|  | L−3 + previous | 5.2217 | +0.66% [+0.07, +1.24] |
| 8 × 1M | Native | 5.7077 | — |
|  | Previous | 5.7578 | +0.88% [−0.31, +2.36] |
|  | L−3 | 5.7264 | +0.33% [−0.98, +1.51] |
|  | L−3 + previous | 5.7948 | +1.53% [+0.32, +2.86] |
| 48 × 256K | Native | 4.8080 | — |
|  | L−3 + previous | 4.8224 | +0.30% [−0.18, +0.80] |

**Reference choice matters.** With 32 × 256K the same fused run scores +0.66% versus the native selector on SSD. It scores +0.09% versus GPU-only inference in smaller batches with the same FP8 projections, and +0.56% versus GPU-only BF16 projections. These are different controls. [Paired losses and intervals](quality.csv) include all three.

### Attention after reselection

On 16 steps per request and all ten QSA layers, we save the actual attention query and two choices of pages. Both start at the **same hidden state**. One can select from the full history, the other from the GPU pool including incoming pages. We reconstruct native sparse attention from the stored FP8 keys. This measures a local selection error. PPL also reflects how errors propagate through the model.

- **Core recall** counts retained pages among the 32 historical pages with the most attention probability.
- **History mass** measures retained probability on previous pages only. **Total mass** includes the current page or partial tail. A high total can hide mistakes on older evidence.
- We average across requests, layers and probe steps with equal weight. These are comparisons against Qwen4's native sparse attention. The model does not compute dense probabilities across the entire context.

| Requests × input | Prefetch | Core recall | History mass | Total mass |
|---|---|---:|---:|---:|
| 32 × 256K | Previous | 98.17% | 95.33% | 95.74% |
|  | L−3 | 97.80% | 93.36% | 93.91% |
|  | L−3 + previous | 98.41% | 95.24% | 95.66% |
| 8 × 1M | Previous | 96.35% | 92.86% | 93.47% |
|  | L−3 | 96.29% | 92.04% | 92.70% |
|  | L−3 + previous | 96.80% | 92.98% | 93.59% |
| 48 × 256K | L−3 + previous | 96.69% | 89.94% | 90.62% |

At 1M, fusion has the highest measured core recall and total mass of these three policies but also the largest perplexity increase. A local attention score alone cannot certify generation quality.

### Generation with distant evidence

We embedded eight [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) validation questions per prompt in shuffled source articles and distractors. The questions come after the articles. Each source article supporting an answer appears in full. The model must generate eight numbered short answers with reasoning disabled. We score a missing or duplicate line as zero. The first 64 questions are common to both lengths.

This is an in-context generation check with a custom prompt and packing scheme. It does not estimate official HotpotQA or agent performance. Paired intervals resample complete prompts, keeping their eight questions together.

| Workload | Questions | Same-batch selection | Exact answers | Token F1 | Δ F1, points [95% interval] |
|---|---:|---|---:|---:|---:|
| 32 × 256K | 256 | Native | 116 | 67.04 | — |
| | | L−3 + previous | 115 | 66.44 | −0.60 [−3.14, +1.69] |
| 8 × 1M | 64 | Native | 38 | 72.61 | — |
| | | L−3 + previous | 36 | 72.25 | −0.36 [−2.67, +2.93] |

Every line parsed. Across both tests the point estimates were slightly lower with prefetch. Both F1 intervals include zero and also allow losses of several points. The [GPU-only control](qa.csv) at 256K had 119 exact answers and 67.67 token F1 in smaller batches.

## Optional N-gram offload

Qwen4 also looks up a few rows of an FP8 N-gram embedding table at each step. Keeping all 160,003,584 rows in pinned host memory costs **20,480,458,752 bytes**. With `--ssd-ngram` we place that table after the reserved KV region on the same SSD and read 4 KiB pages as needed. This saves host memory independently of the GPU page cache.

| Table location | Active pinned memory | Process RSS | Prefill + setup | Decode tok/s |
|---|---:|---:|---:|---:|
| [Host](decode/memhost.memory.jsonl) | 20.07 GiB | 24.36 GiB | 15.61 s | 810 |
| [SSD](decode/memssd.memory.jsonl) | **1.00 GiB** | **5.21 GiB** | 20.16 s | 801 |

These [8 × 32K runs](decode.csv) used a 0.75 GiB GPU pool. Memory is measured after the batch. Active pinned memory counts live PyTorch host allocations. Process RSS also includes mapped and pageable memory. The difference in pinned bytes exactly matches the table size. The SSD run took longer to prefill, so host placement remains the default. Model load and the initial table write are outside the benchmark timer.

The [lookup test](checks/embcheck.json) compared 206,259 row lookups spanning all 128 weight shards against the source weights. The free-generation runs used identical inputs and produced different output hashes. This placement comparison measures memory and timing.

## What stayed in the engine?

- **FP8 projections.** A [separate previous-query experiment](controls/linear.csv) isolated the effect at 32 × 256K. With a 2.375 GiB pool, converting 71 projections changed decode from 1,032 to 1,039 tok/s. Expanding the pool to 3.5 GiB using the freed memory raised it to 1,214 tok/s. Most of that gain came from caching more pages. [Earlier PPL controls](controls/linear-ppl.csv) use their own reference runs.
- **Prefill.** Serial prefill lends the full GPU pool to each request in turn. A [previous 8 × 1M comparison](../previous-query/README.md) held the 2K chunk size and original M3 head fixed. Full-pool reuse reduced prefill and setup reads from 4.24 to 3.08 TiB and time from 41.2 to 33.4 minutes. The current recipe also changes chunk size and projection precision.
- **Experts and drafting.** In the [earlier compute screen](controls/compute.csv), NVFP4 weights with Marlin reached 3,920 tok/s at 96 × 3K, compared with 3,723 for CUTLASS. For 48 requests at concurrency 16 and 4K input, serving throughput with Marlin was 704 tok/s, 752 with MTP and 623 with DFlash2. This release uses Marlin and standard autoregressive decoding. We have no equivalent long-context verification path for the draft models. The NInfer results in that file include prefill and use different concurrency. They do not establish a ranking against this decode benchmark.

## Checks and data

The [runtime instructions](../../runtime/README.md) pin the external driver, model and SGLang environment. The [benchmark guide](../../benchmarks/README.md) lists inputs, commands and timing boundaries.

| Evidence | Contents |
|---|---|
| [Training](training/) | Audited source IDs, packet and position hashes, rejected candidates, per-epoch validation, selected epochs |
| [Prediction](prediction/) | Per-layer, per-packet scores by position on development, test and forced decoding |
| [Scaling](scaling/) | Validation scores, head timings, simulated traffic and width-specific checkpoint hashes |
| [Decode](decode/) | Token hashes, stop positions, per-step timings and cache counters |
| [Quality](quality/) | Per-token negative log likelihoods and sampled attention scores by request, layer and step |
| [QA](qa/) | Prompt and output hashes, question IDs, parse success, exact match and F1 |
| [Overlap](overlap/) | Anonymized kernel intervals, matched prompt and target hashes and step times |
| [Checks](checks/) | GPU page packing, CUDA graph parity, high-address round trips and N-gram lookups |

The released artifacts omit source text, teacher tensors, generated token IDs and full system traces. Reconstruct the inputs from the pinned public sources. The timing tables can be regenerated on a CPU with Python 3.11 or newer.

```bash
python3 benchmarks/summarize.py results/lookahead /path/to/new-table-directory
python3 training/report.py --split test \
  --manifest results/lookahead/training/manifest.jsonl \
  --folder results/lookahead/prediction/test --out /path/to/new-test.csv
```
