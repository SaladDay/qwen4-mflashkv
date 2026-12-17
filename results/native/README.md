# Can Qwen4 select its final pages one layer early?

[Run the model](../../benchmarks/README.md#single-card-run) · [Train the update](../../training/native/README.md) · [Reproduce the measurements](../../benchmarks/README.md#early-page-selection)

On a single 32 GB RTX 5090, the original Qwen4-35B-A3B runtime fits three 256K requests at a time. One 1M request exceeds its memory budget. Moving KV to an NVMe drive solves the capacity problem, but reading the selected pages at every attention layer can stall the GPU.

We moved Qwen4's own index to the preceding layer. It commits to the pages that attention will use and starts fetching them while the model computes. We also changed how prefill uses the GPU pool and trained a small set of existing weights through all 40 layers. The comparisons below measure those changes separately.

## Why we kept the longer lead

We compared two ways of deciding which pages to prefetch. The L−1 index can make a single, final decision. It has less time to hide SSD reads. On 32 requests of 256K tokens, **L−1 decoded 26.9% more slowly than the L−3 predictor**. The [joint model](../joint/README.md) keeps the three-layer lead and teaches Qwen4 to work with the available pages.

### Fixed output

All policies see the same 32 GovReport prompts and produce 256 tokens per request. Throughput counts delivered tokens during 245 timed decode steps. All SSD runs use 80 GiB active KV, one 3.5 GiB GPU pool and the same 71 FP8 projections. GPU-only processes three requests at a time. No fixed-output request reached EOS during the timed interval. [Measurements](decode.csv)

| Selector | Batches | Decode tok/s | MiB/step | Prefill + setup | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU only | 11 | 317.7 | — | 435.2 s | 462.3 s |
| On demand | 1 | 569.9 | 112.92 | 478.8 s | 493.1 s |
| L−3 predictor | 1 | 1,234.9 | 42.44 | 478.8 s | 485.6 s |
| L−1 index | 1 | 903.2 | 54.07 | 419.3 s | 428.3 s |

The L−1 run used the new streaming prefill implementation. The first L−3 study used the earlier implementation. The elapsed times combine both effects. The longer-lead result here uses the frozen backbone.

### Complete responses

A separate run used the same new prefill implementation in both SSD paths, ended each answer at EOS or 2,048 tokens, and kept each completed slot idle until its batch finished. The prompts were identical across runs. Different output lengths affect wall time. [Per-request records](completion/) · [Summary](completion.csv)

| Selector | Batches | EOS | Output tokens | Prefill + setup | Elapsed | Overall tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU only | 11 | 23/32 | 48,417 | 431.8 s | 632.1 s | 76.6 |
| L−3 predictor | 1 | 20/32 | 49,904 | 478.2 s | 527.2 s | 94.7 |
| L−1 index | 1 | 24/32 | 48,411 | 419.2 s | 487.3 s | 99.3 |

L−1 completed this workload 22.9% sooner than GPU-only. Its advantage over the earlier L−3 variant came from prefill. L−3 offered the higher concurrent decode rate, our primary metric.

## One decision per layer

In Qwen4-35B-A3B, ten of the 40 decoder layers use sparse attention. Each of these layers compresses four tokens into one index key and stores their FP8 attention KV in a 4 KiB page. A 256K request occupies 2.5 GiB across the ten layers. Even at 1M the index selects only 512 complete pages per layer, plus a possible partial tail. Storage traffic depends on **which** pages are missing.

Our [earlier L−3 design](../lookahead/README.md) predicted a query, blended it with the previous query and ranked the history. At attention, the current query ranked the available pages again. That gave the predictor room to make mistakes, at the cost of scanning a long index twice.

In [MFlashKV §5.5](https://arxiv.org/html/2612.09588v1#S5.SS5) and [MSA2 §3.3](https://arxiv.org/html/2612.07395v1#S3.SS3), the target index reads the detached residual two layers early. The main branch supplies the attention probability targets for index training. We tested this approach on Qwen4's four residual streams. We retained Qwen4's four-token mean for compressed keys and measured how far we could move the index.

![The previous MoE and the target index branch run in parallel. The final page list feeds attention.](../../figures/native/early-index.png)

1. **Before the MoE at L−1**, use layer L's mixer to read the four streams. Run the original index Q and K projections here. The key for each group still uses the mean of four tokens, followed by normalization, rotary encoding and an FP8 cast.
2. **Rank once.** The selected IDs are final. The GPU reserves slots, submits reads for missing pages and runs the MoE. The current partial page stays local. If this token completes a page, that page competes in the ranking.
3. **At L**, compute the main Q, K and V in their usual place. Attention waits for the selected pages. It never scans the index again or requests a correction.

Moving the index changes its inputs and the stored index keys. Every chosen historical page is available to attention, but that choice can differ from the original model's. During decode we add 0.15 times the mean score of the row to each resident page before taking the top 512. We floor the mean at 0.1. This [residency bonus](../../src/qwen_pack.cuh) trades some attention mass for fewer reads. Prefill uses the unadjusted ranking.

### Why one layer early?

We replayed the candidates on the same frozen teacher states from 308 held-out examples. These are **standalone** decisions before the residency bonus, gain updates or error propagation. At token positions ≥900,000, 4,510 sampled positions across ten layers yield 45,100 observations. History mass is the fraction of historical sparse attention probability retained. Core recall counts hits among the 32 most heavily weighted historical pages.

![Frozen selection quality across token ranges.](../../figures/native/selection.png)

| Index input and weights | History mass | Core recall |
|---|---:|---:|
| L−3, trained standalone head | 75.88% | 85.40% |
| L−2, original projections | 74.08% | 81.54% |
| L−2, distilled query | 81.83% | 90.75% |
| **L−1, original projections** | **93.90%** | **98.18%** |
| L−1, distilled query | 94.36% | 98.63% |

The unmodified L−1 index retained 12.06 percentage points more history mass than the trained L−2 index. Refitting the L−1 query recovered only another 0.46 points and did not improve development perplexity. We kept Qwen4's projections. The [standalone L−3 scores](../lookahead/prediction/test.csv) measure a forecast with native historical keys. The [L−1 and L−2 scores](index/test.csv) move the entire index, including its keys. They compare deployable designs with different lead times and training data.

The average hides a sharp difference across layers. At positions ≥262,144, layer 7 retained **34.51%** of historical mass at L−2 with the original projections and **56.55%** after query distillation. At L−1 it retained **93.82%** without a refit. Layer 31 was much less sensitive, at 96.34% and 97.61% with the original L−2 and L−1 projections. A single L−1 schedule worked across all ten layers.

### What did training change?

Our [projection study](../../training/native/README.md#compare-earlier-index-positions) used 67.1M training tokens from a stratified quarter of the audited training split. We tried attention-weighted KL, a score-matching term on hard alternatives and least squares on both Q and K.

The projection fits gave little benefit at L−1. For the deployed model we trained through all 40 layers with L−1 decisions in the forward pass. Gradients stop at the discrete page choice. The teacher used the original index. We optimized next-token KL and a 0.25-weighted language-model loss. Only **655,360 existing normalization gains** in the residual mixers were trainable. The resulting [1.25 MiB of BF16 weights](../../cache/qwen4-early.safetensors) replace the original values. They add no parameters to the serving model.

| GPU-only placement | Weights | 128K development PPL |
|---|---|---:|
| L | Original | 5.1991 |
| L−2 | Original | 5.2512 |
| L−1 | Original | 5.2210 |
| L−1 | Refit Q and K | 5.2301 |
| L−1 | Distilled Q | 5.2282 |
| L | Trained gains | 5.1357 |
| L−1 | Trained gains | 5.1310 |

The same 16 continuations ran in batches of four. Most of the improvement survived when selection returned to L. **The gain update explains the lower development PPL. Selecting early buys time for I/O.** On SSD with a 0.75 GiB pool, the existing residency bonus cut reads from 9.27 to 3.69 MiB per batch step. PPL changed from 5.1356 to 5.1443. We fixed the checkpoint and bonus before the long-context tests. [All development comparisons](development.csv)

The [training recipe](../../training/native/README.md) used 140 unbroken 8K prefixes across seven tasks. Both the original run and a full replay reduced validation text loss while increasing KL to the teacher. The long-context results below measure whether that change matters in use.

**Independent repeat.** The first projection study recorded part of the L−1 training input in a separate forward pass. The [recomputed queries](index/keycheck.json) were close but differed numerically. We repeated all 40 fits with both early states and keys from one pass. At positions ≥900,000, [history mass](index/replay-test.csv) was 93.91% for the original L−1 projections, 94.47% after refitting and 81.87% for the refitted L−2 projections. Neither projection fit supplies weights to the released model. [Checkpoint hashes](index/replay-checkpoints.json)

## What the GPU and SSD do

We use the [MFlashKV Shared target](https://github.com/MiniMax-AI/MFlashKV/pull/27) on a dedicated 4 KiB-sector partition. Linux keeps the controller attached. The GPU builds the request batch, submits it to a reserved NVMe queue and observes completion. The transport has **4 MiB of host DMA slots**. The GPU holds the only KV cache. The measured path uses DRAM staging, so these results do not require peer DMA into GPU memory.

- **Prefill.** Each request temporarily owns the whole GPU cache. The [streaming window](../../scripts/page_window.py) maps the resident prefix directly when it fits. For longer histories it gathers the union of selected pages for each chunk and reads only missing pages. One ordered stream handles those reads and asynchronous writes. Historical pages missed in several chunks can still be read repeatedly.
- **Decode.** A GPU [LRU directory](../../src/qwen_pure_lru.cuh) assigns each logical page to a slot or a pending fill. The [Local backend](../../src/mflashkv_qwen4_local.cu) posts reads and writes from CUDA Graphs. We leave one SM available in two compute launch policies. Ten nonoverlapping index branches share one side stream. The model waits for the read before consuming KV and joins writeback before reusing the queue.

## Does the choice change the answer?

### Forced continuations

For each request, both models receive the same GovReport input and continuation tokens. We score 255 next tokens. The same-batch reference uses Qwen4's unmodified index and reads every selected page on demand. It also records the original page IDs and attention probabilities. There are 8,160 scored tokens at 256K and 2,040 at 1M. Confidence intervals resample paired requests 10,000 times. They reflect variation across these prompts only.

| Input | Selector | PPL | Δ PPL [95% interval] | MiB/step |
| --- | --- | ---: | ---: | ---: |
| 32 × 256K | Original | 5.2159 | — | 67.79 |
|  | Trained gains, index at L | 5.1904 | −0.49% [−0.93, −0.02] | 23.43 |
|  | Index at L−1, no bonus | 5.1785 | −0.72% [−1.19, −0.21] | 64.73 |
|  | Index at L−1, original weights | 5.2218 | +0.11% [−0.41, +0.66] | 22.08 |
|  | Index at L−1, bonus | 5.2206 | +0.09% [−0.33, +0.57] | 22.05 |
| 8 × 1M | Original | 5.7355 | — | 17.46 |
|  | Index at L−1, bonus | 5.7114 | −0.42% [−1.17, +0.35] | 4.62 |

At 256K, the residency bonus reduced reads by **65.9%** relative to the same L−1 model without it. PPL rose from 5.1785 to 5.2206, a paired change of **+0.81%** [0.33, 1.27]. The smaller difference against the original model combines two effects. The model with trained gains performed better on these texts, and preferentially using resident pages cost some of that improvement. With the same residency bonus and index schedule, the trained weights changed PPL by only **−0.02%** [−0.48, +0.42] compared with the original weights. That comparison gives little reason to credit the short fine-tune for the 256K result.

We also compared against the earlier on-demand runs and smaller GPU-only batches. At 256K the original selector scored 5.1876 in the earlier run, 5.2159 with page recording and 5.2171 on the GPU alone. Relative to those three references, the same 5.2206 result is **+0.64%, +0.09% and +0.07%**, respectively. Small differences are sensitive to the reference. [Paired losses and intervals](quality.csv)

### Attention on two model trajectories

We compared actual page IDs at 16 decode steps in each of ten layers. The unmodified model supplies the weights, reconstructed from its main query and stored FP8 keys. The candidate supplies only its own selected IDs. These measurements include changes propagated through earlier layers as well as the effects of training and the residency bonus. The reference distribution is Qwen4's sparse attention.

| Input | Selector | Core recall | History mass | Total mass |
| --- | --- | ---: | ---: | ---: |
| 32 × 256K | Trained gains, index at L | 98.91% | 95.95% | 96.27% |
| 32 × 256K | Index at L−1, no bonus | 99.07% | 95.71% | 96.04% |
| 32 × 256K | Index at L−1, original weights | 98.77% | 94.78% | 95.20% |
| 32 × 256K | Index at L−1, bonus | 98.70% | 94.68% | 95.11% |
| 8 × 1M | Index at L−1, bonus | 97.49% | 91.95% | 92.57% |

Total mass includes the current page or tail. History mass excludes it. The [L−3 local replay](../lookahead/README.md#attention-after-reselection) compares two choices at an identical hidden state. Its mass scores answer a different question. [Per-step records](quality/) · [Recompute](../../benchmarks/README.md#compare-decisions-across-models)

### Generated answers

Each request includes eight [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) validation questions with their evidence among distractors. Each 256K prompt contains 1,883–1,987 article excerpts and each 1M prompt contains 7,633–7,762. Questions, articles and ordering match across methods. A missing or duplicate answer receives zero. We score normalized exact match and token F1. The 1M set shares its 64 questions with the larger set. This is a custom test of multi-document QA.

| Input | Model | Exact | Token F1 | Δ F1 [95% interval] |
| --- | --- | ---: | ---: | ---: |
| 32 × 256K | Original | 116/256 | 67.04 | — |
|  | L−3 + previous | 115/256 | 66.44 | −0.60 [−3.14, +1.69] |
|  | Index at L−1 | 129/256 | 69.96 | +2.92 [−0.45, +6.13] |
| 8 × 1M | Original | 38/64 | 72.61 | — |
|  | L−3 + previous | 36/64 | 72.25 | −0.36 [−2.67, +2.93] |
|  | Index at L−1 | 36/64 | 72.40 | −0.21 [−4.77, +4.25] |

At 256K, 23 answers became exact and 10 lost an exact match. At 1M, 0 answers became exact and 2 lost an exact match. The eight questions in a prompt share context, so intervals resample entire prompts. At 1M there are only eight independent prompts. [Question-level scores](qa/) · [Paired F1](qa.csv)

## What ships

The [L−1 control recipe](../../benchmarks/README.md#single-card-run) uses a 1.25 MiB [weight update](../../cache/qwen4-early.safetensors), Qwen4's existing projections and the GPU-controlled NVMe path. The [training guide](../../training/native/README.md) reconstructs the gains from public inputs. The [projection experiments](index/) are separate from the released weights. The [first version](../lookahead/README.md) includes the L−3 heads, predictor scaling, N-gram placement and comparisons with earlier compute backends.

We tested fixed, equal-length batches. This runner does not replace finished requests or measure queueing under continuous traffic. Each timing point covers one full workload. It cannot establish a speed ranking across engines or machines.

The [storage tests](../lookahead/README.md#storage-correctness) verify addressing, graph replay, page layout and eviction. The [streaming test](checks/streaming.json) adds ordered writes and shuffled reads across two request ranges, GPU ring wraparound and rejection of an out-of-range page. See the [driver and hardware requirements](../../runtime/README.md) before attaching any device.

Use [these commands](../../benchmarks/README.md#recompute-the-published-tables) to recompute the tables on a CPU. The repository includes timing samples, cache counters, page IDs, sparse probabilities, token losses and question scores. It omits source text, generated token IDs, raw teacher states and full system traces.
