# Can Qwen4 share its indexer with MFlashKV?

[Follow-up with live training](ONLINE.md) · [Use the weights](../../runtime/README.md#install-the-jointly-trained-model) · [Run the experiments](../../benchmarks/JOINT.md) · [Training study](TRAINING.md) · [Per-model files](models.json)

The same ten index query projections can start NVMe reads three layers early and choose the pages that enter attention. We fine-tuned existing Qwen4 weights and ran **120 GiB of active KV** on one 32 GB RTX 5090. This study’s primary model, Aligned with no residency bonus, scored **263/503** on LongBench v2 against **264/503** for the original model. In a separate 1M briefing test it repeated a short passage through the output limit on one of eight requests. We therefore treat it as a research model.

![At L−3, the target attention mixer and its index projection decide what to fetch. At L, the same weights decide which available pages to use.](../../figures/joint/shared-index.png)

Qwen4 uses the same index query weights twice during decode. At L−3 the target layer reads an earlier residual state and estimates what to fetch. At L it uses its current input to choose among resident and incoming pages. Only the second pass writes new index keys. The current query cannot request an additional page during this step.

All trained variants in this first study update existing attention and MoE residual mixers in **all 40 layers**. The independent variants also tune 23.6M separate predictor parameters. The shared variant tunes the query rows of Qwen4’s ten indexers instead. It adds no parameters, although it does run each index query projection and its input mixer twice. The experts, embeddings and main attention projections stay frozen.

| Name | Weights | Page policy |
| --- | --- | --- |
| Original | Original Qwen4 | Fetch at attention with the full sparse index |
| Frozen | Original Qwen4 and pretrained L−3 heads | Prefetch and rerank |
| Independent | Mixers and L−3 heads trained jointly | Prefetch and rerank |
| Relative | Mixers and L−3 heads trained with separate gradients and a relative score objective | Prefetch and rerank |
| Shared | Mixers and native index queries trained jointly, including a penalty for cold reads | Prefetch and rerank |
| Aligned | The same native index with a relative score objective and separate gradients | Prefetch and rerank, no bonus |

We froze three checkpoints on [development data](TRAINING.md) before scoring any of their task outputs. Shared received a second pass on new data with longer training windows. We kept their original settings for every comparison. We later trained Aligned after seeing repetitions in long responses. We chose its zero-bonus policy from the host-backed briefing results before scoring its LongBench, concurrent QA or PPL tests. [Generation study](READS.md) The paired intervals below describe the observed workloads. They do not establish statistical equivalence or generalization to all tasks.

## Throughput on one RTX 5090

With **32 concurrent 256K requests**, Aligned delivered **771 tok/s**. The GPU-only control needed 11 batches to process the same inputs, at 318 tok/s across those batches. The ratio of **2.43×** combines more active requests with changes to the model and runtime. At equal concurrency, Aligned delivered **1.35×** the on-demand rate at 256K and **1.29×** at 1M. With [identical Aligned weights](../native/decode/ademand1m.json) and on-demand reads, throughput at 1M was 336 tok/s. The early policy changed that by **+27.0%**.

Relative to the jointly trained Independent predictor, Shared changed throughput by **+1.8% at 256K** and **−1.0% at 1M**. Both cases use the same number of GPU page slots and the same kernels. Shared also received further training. That speed came with [failures in long answers](READS.md#did-the-model-finish-the-briefings). See the [development measurements](TRAINING.md) for the matched first pass.

| Model | 32 × 256K tok/s | MiB/step | 8 × 1M tok/s | MiB/step |
| --- | ---: | ---: | ---: | ---: |
| Original, on demand | 570 | 112.92 | 331 | 30.79 |
| Frozen, dense scoring | 1,235 | 42.44 | 527 | 11.64 |
| Frozen, resident scoring | 1,267 | 41.19 | 548 | 11.36 |
| Independent | 1,990 | 8.74 | 643 | 1.92 |
| Relative | 1,248 | 42.01 | 536 | 12.22 |
| Shared | 2,026 | 4.79 | 637 | 0.39 |
| Aligned, no bonus | 771 | 90.23 | 427 | 26.27 |

The 32-way runs share 3.5 GiB of GPU KV slots. Eight 1M inputs share 2.375 GiB. Each step generates a token per active request. Read volumes sum across all ten attention layers and all rows. The timings use 245 synchronized decode steps after warmup. We count delivered tokens before EOS and exclude prefill from decode throughput. [All rates](../native/decode.csv) · [Timing protocol](../../benchmarks/README.md#what-counts-as-throughput)

### Scoring the pages that can arrive

The first pass still searches the full compressed index. At L a [CUDA kernel](../../src/mflashkv_qwen4_local.cu) checks the page directory before loading each compressed key. The directory includes reservations for outstanding reads. The kernel can rank those pages before their KV bytes arrive.

On Frozen, the resident scoring build delivered **+2.6% at 256K** and **+3.8% at 1M** relative to the earlier [dense scoring build](../lookahead/decode/). Both used the same L−3 weights, input IDs, page budgets and chunk sizes. These are whole-run comparisons across builds. Changes in generated tokens and other runtime changes can affect the rates. All jointly trained variants use the resident kernel.

The [kernel check](../native/checks/resident.json) compared 139,025,059 available scores on 16K and 64K inputs. All matched. Across 109,560 selections, 5 sets differed at ties, versus 2 when repeating the reference. No row missed a strictly higher score or used a duplicate ID. Page order can differ.

## Active KV and concurrency

Here we use **Aligned without a residency bonus** throughout. The largest successful batch held **120.00 GiB** of active KV. It started at 12,582,912 tokens across 48 requests. A 256K request needs 2.5 GiB of KV, so the GPU-only control ran three at a time. A single 1M request needs about 10 GiB of KV, exceeding the GPU-only budget with these weights.

| Input batch | Active KV, GiB | GPU pool, GiB | MiB/step | Decode tok/s | Per request | Prefill + setup | Batch time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 256K | 80.00 | 3.50 | 90.23 | **771** | 24.1 | 479 s | 489 s |
| 48 × 256K | 120.00 | 1.75 | 245.03 | **493** | 10.3 | 768 s | 793 s |
| 8 × 1M | 79.96 | 2.38 | 26.27 | **427** | 53.4 | 1,157 s | 1,161 s |
| 12 × 1M | 119.94 | 1.25 | 53.72 | **408** | 34.0 | 2,659 s | 2,666 s |

Active KV counts the complete FP8 history at the start of decode. Each four-token block is 4 KiB at one of ten sparse layers, or 10 KiB per input token in total. The model, compressed keys, recurrent states and workspaces also need GPU memory. K denotes 1,024. The 1M runs leave room for generation and start at 1,048,064 tokens.

For the 256-token generations at 32 × 256K, full batch time was **489 s** with Aligned and **462 s** across the GPU-only batches. Prefill and setup alone took 479 s and 435 s, respectively. The capacity tests above change concurrency, GPU pool size and sometimes prefill chunk size. We measured task quality separately, at up to 80 GiB.

### Smaller inputs and batches

| Batch | Active GiB | GPU only | Frozen | Shared | Aligned | Aligned vs GPU only | Aligned MiB/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 4K | 0.039 | 126 | 126 | 125 | 123 | −2.3% | 0.000 |
| 4 × 4K | 0.156 | 451 | 452 | 446 | 444 | −1.7% | 0.000 |
| 32 × 4K | 1.250 | 2,166 | 2,331 | 2,294 | 2,286 | +5.5% | 0.000 |
| 96 × 4K | 3.750 | 3,911 | 4,783 | 4,734 | 4,744 | +21.3% | 10.717 |
| 128 × 4K | 5.000 | — | 4,890 | 5,368 | 2,387 | — | 110.409 |
| 1 × 16K | 0.156 | 126 | 125 | 122 | 124 | −1.3% | 0.000 |
| 4 × 16K | 0.625 | 450 | 450 | 444 | 443 | −1.4% | 0.000 |
| 32 × 16K | 5.000 | 2,186 | 2,310 | 2,290 | 2,240 | +2.5% | 8.942 |
| 8 × 64K | 5.000 | 821 | 808 | 805 | 789 | −3.9% | 3.579 |

The rates are aggregate decode tokens/s. Frozen and Shared use the +0.15 bonus. Aligned runs with it disabled. Each batch shape uses a common prompt set. Empty GPU-only cells have no measured single-batch rate. A small read count means most requests hit the GPU pool. It says little about overlap when the working set exceeds that pool.

### Time to finish the answers

We also generated to EOS or 2,048 tokens on the same 32 × 256K prompts. Finished requests remain in their slots. Each system can produce a different number of output tokens. These rates include prefill, setup and generation. [Completion records](../native/completion/) · [Measured wall times](../native/completion.csv)

| System | Batches | EOS | Tokens | Elapsed | Tokens/s incl. prefill |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU only | 11 | 23/32 | 48,417 | 632.1 s | 76.6 |
| Frozen | 1 | 20/32 | 49,904 | 527.2 s | 94.7 |
| Aligned, no bonus | 1 | 20/32 | 51,442 | 555.6 s | 92.6 |

In the [Aligned run](../native/completion/finishazero.json), 20 of 32 requests reached EOS and 12 used all 2,048 tokens. The original GPU-only model reached EOS 23 times. Across the Aligned outputs, 407 of 51,218 eight-token windows repeated (0.79%) and none contained a short exact cycle. The EOS count alone says little about instruction following.

## Do the answers change?

### LongBench v2

We scored only complete runs on the same 503 questions. Each gets one greedy answer with thinking disabled and a cap of 128 generated tokens. Every system uses the same NVFP4 experts, FP8 projections, GPU pool and input IDs. We ran Original and Aligned on physical NVMe for all 503 inputs. Original can fetch every page selected by its own index. The three remaining full runs used mapped host pages for some or all inputs. We stopped the separate Frozen run after the first 60 questions and exclude it from the LongBench scores. A parsing failure counts as an incorrect answer. [Paired records](longbench/) · [Prompts and scoring](../../benchmarks/JOINT.md#longbench-v2)

| LongBench v2 | Correct | Gained | Lost | Δ in points [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Original | 264/503 (52.5%) | — | — | — |
| Independent | 275/503 (54.7%) | 28 | 17 | +2.19 [−0.40, +4.77] |
| Relative | 257/503 (51.1%) | 22 | 29 | −1.39 [−4.17, +1.39] |
| Shared | 261/503 (51.9%) | 35 | 38 | −0.60 [−3.98, +2.78] |
| Aligned, no bonus | 263/503 (52.3%) | 20 | 21 | −0.20 [−2.78, +2.19] |

Aligned gained 20 correct answers and lost 21. The aggregate difference was −0.20 percentage points [−2.78, +2.19]. We counted 48 unparsed responses for Original and 42 for Aligned. The paired intervals measure variation across questions. They exclude variation across fresh generations.

**Where pages lived.** We kept the physical run of Original as the common reference above. We completed the remaining 361 Shared questions using mapped host memory after a server interruption. All 73 Shared inputs that exceeded the GPU pool ran on NVMe. We used matched host-backed workers for Independent and Relative. No host-backed run contributes to reported speed. [Partitions and decode reads](longbench/transport.csv)

| Candidate | NVMe | Mapped host | Over pool on NVMe |
| --- | ---: | ---: | ---: |
| Shared, mixed | 142 | 361 | 73 |
| Aligned, no bonus | 503 | 0 | 73 |
| Independent | 0 | 503 | 0 |
| Relative | 0 | 503 | 0 |

**Same storage comparison.** We ran Original again with the mapped store, keeping the input IDs, maximum context, GPU pool and scoring fixed. This gives Independent and Relative a reference using the same backing store.

| LongBench v2 | All | Δ pp [95% CI] | Over pool | Δ pp [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Original, host | 268/503 | — | 38/73 | — |
| Original, NVMe | 264/503 | −0.80 [−3.38, +1.79] | 41/73 | +4.11 [−1.37, +10.96] |
| Independent | 275/503 | +1.39 [−1.39, +4.17] | 36/73 | −2.74 [−10.96, +4.11] |
| Relative | 257/503 | −2.19 [−4.97, +0.60] | 42/73 | +5.48 [−1.37, +13.70] |

The two runs of Original agreed on 431 choices. 274 output digests matched exactly. The table above uses the [mapped run](longbench/mapped-original.csv) of Original as its reference and includes each fully host-backed candidate. [Paired changes](longbench/mapped-comparisons.csv)

Of the 72 differences in parsed choices, **62 occurred among the 430 inputs with no backing-store reads during decode** in either run. The remaining ten occurred among the 73 larger inputs. A difference between runs cannot be attributed to decode reads alone. Independent scored highest overall, but answered only 36 of the 73 larger questions correctly.

| Slice | Questions | Original | Independent | Relative | Shared | Aligned, no bonus |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All prompts | 503 | 52.5% | 54.7% | 51.1% | 51.9% | 52.3% |
| Under 256K | 403 | 50.9% | 55.1% | 49.6% | 50.9% | 51.6% |
| 256K and above | 100 | 59.0% | 53.0% | 57.0% | 56.0% | 55.0% |
| Over the GPU pool | 73 | 56.2% | 49.3% | 57.5% | 52.1% | 52.1% |
| Truncated | 33 | 60.6% | 51.5% | 60.6% | 57.6% | 54.5% |
| Untruncated | 470 | 51.9% | 54.9% | 50.4% | 51.5% | 52.1% |
| Excluding two question matches | 501 | 52.7% | 54.7% | 51.3% | 51.9% | 52.3% |

The slices overlap. Truncation retains the front and back of 33 prompts. Our training audit found two matching question strings in one packet used by the frozen heads. Neither joint training pass used that packet. All 503 questions count in the main comparison. [Audit and limitations](../../training/joint/README.md#check-for-reused-evaluation-prompts)

#### Where the KV pool is too small

Only **73 of 503** inputs exceed this run's GPU KV pool. The other 430 still exercise the trained weights, but their full histories fit. We identify the 73 from input lengths before comparing answers. Each attention layer has 91,750 slots. The input uses one page per four tokens and we reserve 32 pages for the answer. All 73 require NVMe reads during original decode. Of these, 40 fit the model’s input limit and 33 are truncated. [Paired results by capacity and truncation](longbench/capacity.csv)

| Model | Original | Candidate | Gained | Lost | Δ in points [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared | 41/73 | 38/73 | 6 | 9 | −4.11 [−13.70, +6.85] |
| Independent | 41/73 | 36/73 | 2 | 7 | −6.85 [−15.07, +1.37] |
| Relative | 41/73 | 42/73 | 4 | 3 | +1.37 [−5.48, +8.22] |
| Aligned, no bonus | 41/73 | 38/73 | 1 | 4 | −4.11 [−10.96, +1.37] |

On the 73 prompts that need storage, Aligned gained one answer and lost four. It scored 20/40 on untrimmed prompts against 21/40 for Original, and 18/33 on the truncated ones against 20/33. The remaining 430 prompts account for a two-answer gain. These effects partly cancel in the total. The estimate on the 73 prompts is imprecise, with a lower confidence bound of −10.96 points.

### Instruction following

We ran all 541 IFEval prompts in GPU memory. The strict prompt metric requires all instructions in a prompt to pass. The FP8 control isolates the 71 ordinary projections used throughout the other experiments. The BF16 control uses the unmodified NVFP4 checkpoint. [Checks per response](instructions/) · [Recipe](../../benchmarks/JOINT.md#ifeval)

| IFEval | Strict | Loose | Strict by instruction | At cap | Δ vs BF16 [95% CI] | Δ vs FP8 [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, BF16 linear | 425/541 (78.6%) | 84.3% | 85.4% | 10 | — | −2.03 [−5.18, +1.11] |
| Original, FP8 linear | 436/541 (80.6%) | 85.0% | 86.6% | 8 | +2.03 [−1.11, +5.18] | — |
| Independent | 438/541 (81.0%) | 84.5% | 86.5% | 12 | +2.40 [−0.92, +5.73] | +0.37 [−2.59, +3.51] |
| Relative | 432/541 (79.9%) | 83.5% | 85.6% | 11 | +1.29 [−2.03, +4.81] | −0.74 [−3.51, +2.03] |
| Shared | 430/541 (79.5%) | 83.4% | 85.4% | 13 | +0.92 [−2.22, +4.07] | −1.11 [−3.88, +1.66] |
| Aligned | 441/541 (81.5%) | 83.7% | 86.7% | 11 | +2.96 [+0.00, +6.10] | +0.92 [−1.66, +3.51] |

Aligned passed 441 of 541 prompts. That is 16 more than Original with BF16 projections and five more than the matched FP8 control. The latter difference is +0.92 points [−1.66, +3.51].

### Questions under concurrent load

This controlled [HotpotQA task](../../benchmarks/README.md#accuracy) puts eight questions in each document. It runs the entire 32 × 256K or 8 × 1M batch concurrently. We score the first 256 generated tokens, with an identical output format for every run. The questions share a context, so the bootstrap resamples documents. The 64 questions at 1M also appear in the larger 256K set. [Per-question scores](../native/qa/) · [Aggregate](../native/qa.csv)

| Batch | Model | Parsed | Exact match | F1 | Δ F1 in points [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 × 256K | Original | 100.0% | 45.3% | 67.04 | — |
|  | Frozen, dense scoring | 100.0% | 44.9% | 66.44 | −0.60 [−3.14, +1.69] |
|  | Frozen | 100.0% | 44.9% | 67.61 | +0.57 [−2.54, +3.38] |
|  | Independent | 100.0% | 48.4% | 68.51 | +1.47 [−2.01, +4.81] |
|  | Relative | 100.0% | 47.7% | 68.51 | +1.47 [−2.24, +4.97] |
|  | Shared | 100.0% | 49.2% | 68.89 | +1.85 [−0.58, +4.53] |
|  | Aligned, no bonus | 100.0% | 48.8% | 68.55 | +1.51 [−1.74, +4.55] |
| 8 × 1M | Original | 100.0% | 59.4% | 72.61 | — |
|  | Frozen, dense scoring | 100.0% | 56.2% | 72.25 | −0.36 [−2.67, +2.93] |
|  | Frozen | 100.0% | 59.4% | 73.68 | +1.07 [−0.93, +3.82] |
|  | Independent | 100.0% | 53.1% | 69.04 | −3.57 [−8.75, +2.06] |
|  | Relative | 100.0% | 50.0% | 70.57 | −2.04 [−9.23, +3.71] |
|  | Shared | 98.4% | 56.2% | 69.77 | −2.84 [−7.30, +2.04] |
|  | Aligned, no bonus | 100.0% | 59.4% | 73.57 | +0.96 [−2.29, +5.04] |

Aligned with no bonus answered **125/256** questions exactly at 256K, up from 116. It gained 17 answers and lost eight. At 1M, Original and Aligned both scored **38/64**. Two questions improved and two regressed. The estimated F1 changes were +1.51 and +0.96 points, respectively. Both intervals include zero.

At 256K, Shared answered 126 of 256 questions exactly, compared with 116 for Original. It gained 20 exact answers and lost 10. At 1M it gained two and lost four, finishing at 36/64 versus 38/64. One answer failed parsing and received zero. Neither F1 interval rules out a regression.

**Follow-up at 1M.** After seeing the lower F1, we repeated the same eight prompts with [unrestricted, on-demand access](../native/qa/qafree1m.json) and the exact Shared weights. That model scored 37/64 and 72.55 F1, close to Original at 72.61. Early prefetch scored 69.77, a paired change of −2.78 points [−8.00, +1.88] against the same weights. In this sample, most of the observed F1 gap appeared when we restricted reads. With eight documents and one generation per system, the size of that effect remains uncertain.

### How often does generation repeat?

At 8 × 1M the earlier Shared model ended two of eight 256-token responses in a short loop. Aligned without a bonus ended none that way. When we let it continue for up to 4,096 tokens on slightly shorter inputs, **one of eight answers entered a cycle** and two did not finish before the cap. Original reached EOS in all eight. The cycle started after 2,181 tokens. Short throughput tests cannot establish long-answer stability.

When we fixed the failed answer through its first 1,800 generated tokens, **none** of the three continuations entered that cycle. After 2,200 fixed tokens, both Aligned configurations repeated the phrase for the remainder of the answer. Original escaped the exact cycle but produced a repetitive list. Prefetch alone cannot explain why the loop persisted. [Fixed histories on NVMe](READS.md#what-if-the-model-receives-the-same-history)

[What changes when the residency bonus is zero?](READS.md) also reports the cost of moving the full N-gram table from the host to the same SSD.

## Language modeling

We evaluated each model from the first token of the same inputs. Each document supplies 255 next-token losses after the original prompt. PPL changes are paired by document against the original on-demand model. At 1M the comparison has only eight independent prompts. [PPL and attention](../native/quality.csv)

![Paired perplexity differences against the unmodified on-demand model and SSD read volume per decode step.](../../figures/joint/efficiency.png)

| Batch | Model | PPL | Δ [95% CI] | MiB/step | History mass | Top 32 recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32 × 256K | Original | 5.216 | — | 67.79 | — | — |
|  | Frozen, dense scoring | 5.209 | −0.14% [−0.62, +0.36] | 17.73 | 94.2% | 97.9% |
|  | Frozen | 5.222 | +0.13% [−0.42, +0.67] | 17.75 | 94.2% | 98.0% |
|  | Independent | 5.119 | −1.86% [−2.41, −1.34] | 3.06 | 89.6% | 94.4% |
|  | Relative | 5.124 | −1.77% [−2.32, −1.28] | 19.57 | 94.2% | 98.0% |
|  | Shared | 5.071 | −2.78% [−3.78, −1.82] | 0.94 | 78.6% | 86.3% |
|  | Aligned, no bonus | 5.117 | −1.89% [−2.33, −1.44] | 59.19 | 94.7% | 98.5% |
| 8 × 1M | Original | 5.736 | — | 17.46 | — | — |
|  | Frozen, dense scoring | 5.734 | −0.03% [−0.47, +0.42] | 3.69 | 91.4% | 96.2% |
|  | Frozen | 5.730 | −0.10% [−0.96, +0.93] | 3.70 | 91.5% | 96.4% |
|  | Independent | 5.658 | −1.35% [−2.68, +0.02] | 0.72 | 87.0% | 92.3% |
|  | Relative | 5.651 | −1.47% [−2.06, −0.77] | 4.10 | 91.6% | 96.4% |
|  | Shared | 5.624 | −1.95% [−3.53, +0.05] | 0.08 | 71.4% | 80.6% |
|  | Aligned, no bonus | 5.705 | −0.53% [−1.76, +0.77] | 14.68 | 92.1% | 97.3% |

Aligned without a bonus lowered PPL by **1.89% at 256K** and **0.53% at 1M**. Loss fell on 28 of 32 and six of eight documents, respectively. At 1M the interval includes a possible increase. The higher retention of the original attention comes at a cost of 59.19 and 14.68 MiB per step in these two forced replays.

On these forced continuations, Shared reduced reads by **94.7% at 256K** and **97.9% at 1M** relative to Frozen with dense scoring. It had the lowest measured PPL among the three original entrants at both lengths. At 1M the interval includes zero. Six of the eight prompts improved.

At 1M, Relative retained 91.6% of the original historical attention mass. Shared retained 71.4%. The difference in attention alone would give the opposite ordering from the point estimates for PPL. It does not tell us how either system answers questions.

For the last two columns we replay the pages actually selected on each model’s own trajectory against the original model’s attention at the same positions. History mass is the fraction of original attention on historical pages that remains available. Top 32 recall measures coverage of the original model’s highest-mass historical pages. Each batch samples 16 positions per prompt in each of ten layers. These are diagnostic measurements. They use the sparse attention selected by the original model as the reference.

### What does the storage constraint cost?

We also let the original three entrants select from their complete indexes. The 256K control stores all KV on the GPU in two-request batches, so the comparison includes a change of batch size. For the original model both columns use unrestricted selection. At 1M both columns use the SSD, eight requests and the same shared weights. Only the deployed column limits reads to one early round. [Same-weight comparisons](storage/pairs.csv)

| Context | Weights | Full index PPL | Deployed PPL | Δ [95% CI] |
| --- | --- | ---: | ---: | ---: |
| 256K | Original | 5.208 | 5.216 | +0.15% [−0.26, +0.54] |
| 256K | Independent | 5.107 | 5.119 | +0.22% [−0.19, +0.65] |
| 256K | Relative | 5.127 | 5.124 | −0.07% [−0.59, +0.44] |
| 256K | Shared | 5.075 | 5.071 | −0.09% [−0.54, +0.35] |
| 1M | Shared | 5.625 | 5.624 | −0.03% [−1.23, +1.24] |

In the **8 × 1M same-weight comparison**, on-demand reads fetched 574,399 pages in 255 steps. Early reads fetched 5,082. This brought the volume per step from **8.80 to 0.078 MiB** (99.1% fewer bytes), with a PPL change of **−0.03% [−1.23, +1.24]**. These are forced continuations. The free-generation throughput runs use different prompts.

This comparison isolates the read policy more closely than comparing Shared to Original, which changes the weights as well. On the separate [128K development set](TRAINING.md) the same model paid a larger penalty of 3.05% for the early constraint.

### Shared versus independent predictors

Each cell compares the two models on identical prompts. The independent controls received the same first training pass, without the longer continuation. Task deltas use percentage points. For PPL we report relative change, where a negative number means lower loss. We used 10,000 paired bootstrap samples with replacement, resampling questions for LongBench, prompts for IFEval and whole documents for concurrent QA and PPL. [Estimates and sample counts](comparisons.csv)

| Shared minus control | Independent [95% CI] | Relative [95% CI] |
| --- | ---: | ---: |
| LongBench v2, pp | −2.78 [−5.77, +0.20] | +0.80 [−2.39, +3.98] |
| IFEval strict, pp | −1.48 [−4.62, +1.66] | −0.37 [−3.33, +2.59] |
| 256K F1, pp | +0.38 [−2.88, +3.50] | +0.38 [−3.58, +4.44] |
| 1M F1, pp | +0.73 [−3.74, +6.17] | −0.80 [−4.48, +3.77] |
| 256K PPL, % | −0.94 [−1.65, −0.24] | −1.03 [−1.87, −0.23] |
| 1M PPL, % | −0.61 [−2.32, +1.28] | −0.49 [−1.97, +1.17] |

| Aligned minus control | Independent [95% CI] | Relative [95% CI] |
| --- | ---: | ---: |
| LongBench v2, pp | −2.39 [−4.77, +0.00] | +1.19 [−1.39, +3.98] |
| IFEval strict, pp | +0.55 [−2.40, +3.33] | +1.66 [−1.11, +4.44] |
| 256K F1, pp | +0.04 [−2.28, +2.53] | +0.04 [−2.97, +3.28] |
| 1M F1, pp | +4.54 [+0.41, +8.63] | +3.00 [−2.07, +10.77] |
| 256K PPL, % | −0.03 [−0.50, +0.42] | −0.13 [−0.59, +0.36] |
| 1M PPL, % | +0.82 [+0.17, +1.55] | +0.95 [+0.19, +1.74] |

## How much of the read can we hide?

The GPU submits and polls the NVMe queue on a separate CUDA stream. The [MFlashKV Shared target](../../runtime/README.md#attach-one-disposable-partition) uses 1,024 host DMA slots, **4 MiB total**, for data in flight. The host keeps no persistent KV cache. This setup requires a host staging buffer and does not demonstrate direct peer DMA into VRAM.

We replayed 32 × 256K forced continuations twice with the Shared weights and a +0.15 bonus. In the [control](../../benchmarks/late-read.patch) the GPU still plans at L−3 but issues the reads at L. The profiler records the exposed part of the read interval, including device polling. We report the timed step separately with profiling disabled. [Traces](../native/overlap.csv)

| Read submission | Profiled MiB | Read ms | Overlap | Exposed ms | Timed MiB | Step ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| At L−3 | 0.99 | 1.66 | 96.0% | 0.07 | 0.90 | 17.43 |
| At L | 0.99 | 1.59 | 0.0% | 1.59 | 0.90 | 19.11 |

Moving submission from L to L−3 reduced exposed reads by **1.52 ms**. Without profiling, the mean step fell from **19.11 to 17.43 ms**. The two 40-step windows read 10,130 and 10,091 pages respectively. Inputs and teacher tokens were identical. Small differences in page counts remained between replays. The **96.0% overlap** applies to this Shared run at 32 × 256K. At 8 × 1M, Aligned without a bonus had substantially more exposed waiting.

At 8 × 1M we profiled the graph and GPU memory traffic directly. See [Where does a decode step go?](PROFILE.md) for the breakdown by operator and the cost of exposed reads.

## Model export

We built an independent model directory from the pinned base and the [shared update](models.json). We compared all **124,267 tensors across 11 shards** byte by byte with either the base or the supplied replacement. Names, shapes, dtypes and index key rows matched. The tensor payload is 43.64 GiB. The download is 671.3 MiB because unchanged weights can be reused from the exact base.

The worker loaded this directory without a separate tensor update. We ran both forms twice from fresh processes on the same 16 × 128K development prompts with GPU-only KV. Each comparison covers 4,080 next-token losses.

| First start | Second start | First PPL | Second PPL | Δ | Mean absolute Δ NLL |
| --- | --- | ---: | ---: | ---: | ---: |
| Base + update 1 | Base + update 2 | 4.912 | 4.898 | −0.28% | 0.113 |
| Standalone 1 | Standalone 2 | 4.925 | 4.893 | −0.66% | 0.114 |
| Base + update 1 | Standalone 1 | 4.912 | 4.925 | +0.27% | 0.115 |
| Base + update 2 | Standalone 2 | 4.898 | 4.893 | −0.11% | 0.111 |

Weights matched exactly. Inference varied across starts even with an unchanged loader. The change in aggregate PPL between loaders was smaller than the largest difference between repeated starts. [All six pairings](export/starts.csv) · [Verification](export/widen.json) · [Build a complete directory](../../runtime/README.md#write-a-complete-checkpoint)

We repeated the export and tensor check with [Aligned](export/align.json). All 124,267 tensors matched their sources. On the same 16 inputs, PPL was **5.04001** with runtime replacements and **5.03992** with the standalone model. Only six of the 4,080 individual losses matched exactly. Both runs used the same card with different host CPU placement. The near-equality concerns aggregate loss.

## Serving

A [single local worker](../../runtime/SERVE.md) keeps the model, CUDA graphs and storage queue alive. We varied the batch size from one to four with different request lengths and token limits. Clients arrived while earlier batches were running. New rows joined at batch boundaries. We checked malformed inputs, queue overflow, a client disconnect and clean shutdown.

| Worker | Weights | Replies | Batches | Longest input | Decode pages read | Code copied |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [GPU only](serving/basesvsoak.json) | residual | 101 | 44 | 65,519 | 0 | 90/90 |
| [GPU + NVMe](serving/livesvc.json) | residual | 101 | 44 | 65,519 | 985 | 90/90 |
| [Standalone, +0.15](serving/livepack.json) | widen | 101 | 46 | 65,519 | 413 | 90/90 |
| [Standalone, no bonus](serving/livezero.json) | widen | 101 | 46 | 65,519 | 3,786 | 90/90 |
| [Original, on demand](serving/liveexact.json) | original | 101 | 44 | 65,519 | 14,414 | 90/90 |
| [N-gram on SSD, no bonus](serving/livengram.json) | widen | 101 | 43 | 65,519 | 5,893 | 90/90 |
| [N-gram on SSD, unique rows](serving/livededup.json) | widen | 101 | 44 | 65,519 | 5,855 | 90/90 |
| [Standalone Aligned, no bonus](serving/livealigned.json) | align | 101 | 42 | 65,519 | 15,771 | 90/90 |

The copy check appends a short number to the request and checks replies with enough output budget. It tests request isolation. It is separate from the capability benchmarks above. The first request was repeated after a longer context and after the queue test. All 8 configurations returned the same 101 response digests. The standalone workers load complete model directories. Batch counts can differ because clients arrive asynchronously. The read counts cover KV misses only. These short runs do not measure long-term uptime or establish latency targets.

[Reproduce the results](../../benchmarks/JOINT.md) · [Training and ablations](TRAINING.md) · [One-layer advance](../native/README.md) · [Frozen predictor and scaling](../lookahead/README.md)
