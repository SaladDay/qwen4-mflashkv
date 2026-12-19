# What changes in the answers?

[System study](README.md) · [Training](../adaptation/README.md) · [Agent tasks](TASKS.md) · [Reproduction](../../benchmarks/PERFORMANCE.md#compare-access-policies)

## Matched tests on NVMe

These tests use one RTX 5090 and one physical NVMe queue. The model, selector and scheduling policy can each affect outputs. To measure how the read policy affects answers, compare **Index · fixed** with **Index · feedback**. To isolate post-training in that runtime, compare **Native** and **Index** with feedback.

| Batch | Model | PPL | Historical mass | Core 32 | QA exact | QA F1 | EOS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Original · on demand | 5.216 | — | — | 116/256 | 67.0 | 32/32 |
| 32 | Native v0.3 | 5.202 | 94.2% | 98.0% | 120/256 | 67.5 | 31/32 |
| 32 | Distill | 5.203 | 94.2% | 98.0% | 110/256 | 66.4 | 29/32 |
| 32 | Index v0.3 | 5.218 | 94.6% | 98.2% | 117/256 | 67.4 | 32/32 |
| 32 | Index · fixed | 5.196 | 94.5% | 98.1% | 116/256 | 67.5 | 29/32 |
| 32 | Native · feedback | 5.235 | 93.7% | 97.6% | 113/256 | 65.7 | 31/32 |
| 32 | Index · feedback | 5.222 | 94.0% | 97.9% | 119/256 | 67.0 | 30/32 |
| 8 | Original · on demand | 5.736 | — | — | 38/64 | 72.6 | 8/8 |
| 8 | Native v0.3 | 5.773 | 91.1% | 96.0% | 37/64 | 71.8 | 8/8 |
| 8 | Distill | 5.777 | 91.1% | 96.2% | 36/64 | 72.2 | 8/8 |
| 8 | Index v0.3 | 5.769 | 91.7% | 96.6% | 35/64 | 71.7 | 8/8 |
| 8 | Index · fixed | 5.789 | 91.7% | 96.6% | 35/64 | 73.8 | 6/8 |
| 8 | Native · feedback | 5.771 | 90.8% | 95.7% | 32/64 | 69.2 | 8/8 |
| 8 | Index · feedback | 5.779 | 91.3% | 96.3% | 35/64 | 71.6 | 7/8 |

Each row combines **three independent tests**. The 32-request tests use 256K tokens per prompt. At batch eight we use 1,048,064 tokens for forced histories and question answering, and 1,044,480 tokens for free generation. The earlier Original, Distill and v0.3 results use their original dispatch and prefill implementation. The new fixed and feedback runs all use the new dispatch and prefill, preserving the +0.15 initial cache preference.

1. **Teacher continuation.** Each prompt contributes 255 scored tokens. The original model chooses pages on demand. Historical mass is the share of its attention on past pages retained by the candidate. Core 32 is recall of the 32 highest-weight reference pages. We sample 16 steps in each of ten layers per prompt, starting at step 17 and ending at step 242 in increments of 15. PPL uses all scored tokens.
2. **Question answering.** Each prompt contains eight questions and their supporting evidence. We measure exact match and token F1 under a shared 256-token output cap. These are custom packed HotpotQA validation prompts. The 1M sample is small and reuses questions from the 256K test. We never pool their scores.
3. **Report writing.** Greedy generation continues to EOS or 4,096 tokens. EOS only means the answer stopped on its own. We also inspect the text and measure repetition. No part of this test certifies that the model read every source or followed every instruction.

[Scores](accuracy.csv) · [Paired differences](accuracy-pairs.csv) · [Forced histories](quality/) · [Question scores](qa/) · [Free responses, counts and hashes](generation/)

The paired intervals resample complete prompts 10,000 times with replacement. PPL change uses the exponential of the mean paired log loss difference. The other deltas are in percentage points. The tests share a physical batch and a storage queue. Resampling measures variation across these prompts, without accounting for a change in batch composition.

Against the original model, Index with feedback changed PPL by **+0.12%** at 256K (95% interval −0.41 to +0.62) and **+0.76%** at 1M (−0.15 to +1.62). All 256 and 64 answers parsed. Index answered three more questions at 256K and three fewer at 1M. The F1 differences were +0.01 and −1.00 percentage points.

**Same Index weights, different read policy.** At 256K the change to feedback raised PPL by 0.51%. Exact matches rose from 116 to 119 and F1 fell 0.46 points. At 1M, PPL fell 0.18% and F1 fell 2.19 points, with 35 correct answers in each run. Across the 40 reports, 37 reached EOS with feedback and 35 did so with a fixed bonus.

**Same runtime, different model weights.** Compared with untrained Native under feedback, Index gained six exact answers at 256K and three at 1M. F1 rose 1.39 points (95% interval −2.31 to +4.85) and 2.39 points (−0.71 to +5.88). PPL changed by −0.24% and +0.14%. The intervals for all four changes include zero. Index retained slightly more historical mass and more of the top 32 pages at both lengths. On the separate [agent tasks](TASKS.md) it gained 11 BFCL episodes and lost five coding passes. The strongest evidence is that the trained model runs at nearly the same speed. The quality differences depend on the task.

## What is the rate when requests end?

| Batch | Model and policy | EOS | Tokens after first | Useful tok/s | Occupied slots | Wall (s) | Cycle flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 256K | Original · on demand | 32/32 | 52,275 | 433 | 50.0% | 599.7 | 0 |
| 32 × 256K | Index v0.3 | 32/32 | 57,141 | 752 | 49.0% | 555.4 | 0 |
| 32 × 256K | Index · fixed | 29/32 | 63,471 | 824 | 48.4% | 488.1 | 0 |
| 32 × 256K | Native · feedback | 31/32 | 48,535 | 851 | 37.0% | 468.4 | 0 |
| 32 × 256K | Index · feedback | 30/32 | 60,200 | 997 | 45.9% | 471.6 | 0 |
| 8 × 1M | Original · on demand | 8/8 | 14,617 | 225 | 53.3% | 1,214.5 | 0 |
| 8 × 1M | Index v0.3 | 8/8 | 17,696 | 367 | 63.3% | 1,217.0 | 0 |
| 8 × 1M | Index · fixed | 6/8 | 21,902 | 425 | 66.9% | 606.5 | 0 |
| 8 × 1M | Native · feedback | 8/8 | 14,319 | 387 | 53.6% | 592.2 | 0 |
| 8 × 1M | Index · feedback | 7/8 | 16,732 | 365 | 51.1% | 601.3 | 0 |
| 128 × 32K | [Index · fixed](natural/crowd128.json) | 128/128 | 125,789 | 780 | 38.9% | 462.0 | 0 |
| 128 × 32K | [Index · feedback](natural/crowddual128.json) | 128/128 | 118,072 | 2,296 | 45.9% | 352.6 | 0 |
| 56 × 256K | [Index · feedback](natural/longdual56.json) | 56/56 | 81,918 | 900 | 36.3% | 1,012.8 | 0 |
| 56 × 256K | [Index · feedback, larger pool](natural/longextra56.json) | 54/56 | 90,245 | 999 | 39.4% | 1,011.6 | 0 |
| 12 × 1M | [Index · feedback](natural/enddual12.json) | 7/12 | 34,189 | 586 | 69.6% | 983.4 | 0 |
| 16 × 1M | [Original · on demand](natural/endorig16.json) | 11/16 | 42,943 | 281 | 65.5% | 1,378.9 | 1 |
| 16 × 1M | [Index · feedback](natural/enddual16.json) | 12/16 | 40,913 | 582 | 62.4% | 1,297.5 | 1 |
| 16 × 1M | [Index · feedback, repeat](natural/endagain16.json) | 12/16 | 37,350 | 536 | 57.0% | 1,298.0 | 0 |
| 16 × 1M | [Index · feedback, larger pool](natural/endextra16.json) | 12/16 | 40,650 | 590 | 62.0% | 1,297.1 | 0 |

The [paired runs](free.csv) and [higher concurrency runs](extended-free.csv) count tokens after the first one, excluding EOS. Occupancy divides these useful tokens by all slots available until the last decode step. The cycle column counts responses with an exact token or character cycle. A finished request keeps its slot, and the batch continues until the last answer ends or hits the cap. For runs before v0.4, the decoder time is the remaining wall time after subtracting prefill and setup. New runs time the interval directly.

**128 × 32K provides a direct check on the fixed-window number.** We used the same ordered prompt hashes and let every request continue for up to 4,096 tokens. Both policies finished 128 of 128 replies and we found no exact cycle. The fixed bonus delivered 125,789 tokens after the first in 161.2 seconds. Feedback delivered 118,072 in 51.4 seconds. That is **780 → 2,296 useful tok/s**. Total time including prefill fell from 462 to 353 seconds. The 2.94× increase in useful decode rate includes the effects of different outputs and fewer empty slots. Occupancy rose from 38.9% to 45.9%. The median answer shrank from 616.5 to 573 words. Of the 128 answers, 54 and 69 fell within 20% of the 500-word instruction. The [separate prefill comparison](README.md#one-pass-at-128--32k) keeps feedback on and tests two more input configurations on those same prompts.

At 32 × 256K, the new Index configuration delivered **997 useful tok/s** over all 32 replies, compared with 752 in v0.3 and 433 for the original on demand. At 8 × 1M, it delivered **365**, compared with 367 and 225. It spent less time decoding than v0.3 at 1M but generated fewer tokens. The steady-state gain on a fully occupied batch did not carry over to useful tok/s on those eight replies.

With feedback enabled for both models, Native reached EOS in **39 of 40** cases, compared with **37 of 40** for Index. None of the 80 replies triggered an exact cycle check. Native delivered 851 useful tok/s at 32 × 256K and 387 at 8 × 1M. Different response lengths move these rates in opposite directions. Index took slightly longer to finish each full batch.

## What happens under memory pressure?

At 128 × 32K we set aside 1,024 questions with disjoint source titles. At 56 × 256K we used the same 256 questions as the 32-request test and added 24 distinct report prompts. Those extra requests compete for the GPU pool and the SSD, but contribute no additional graded questions. Both tests ran on physical NVMe. We compare each pair at a fixed pool size and chunk length.

| Batch | Model and policy | GPU pool (GiB) | Parsed | Exact | F1 | Δ F1 vs fixed (95% CI, pp) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | [Original · on demand](fresh/qa/qaorig32.json) | 3 | 1024 | 611/1,024 | 78.01 | -0.68 [-1.72, +0.27] |
| 128 | [Index · fixed](fresh/qa/qafree32.json) | 3 | 1024 | 625/1,024 | 78.69 | — |
| 128 | [Index · queue limit](fresh/qa/qabound32.json) | 3 | 1024 | 610/1,024 | 78.10 | -0.60 [-1.96, +0.69] |
| 128 | [Index · feedback](fresh/qa/qadual32.json) | 3 | 1024 | 621/1,024 | 78.06 | -0.63 [-1.79, +0.46] |
| 56 | [Index · fixed](mixed/qa/qagroup56.json) | 1.25 | 256 | 124/256 | 68.47 | — |
| 56 | [Index · feedback](mixed/qa/qafeedback56.json) | 1.25 | 256 | 114/256 | 66.86 | -1.61 [-4.66, +1.22] |
| 56 | [Index · feedback, larger pool](mixed/qa/qaextra56.json) | 1.75 | 256 | 114/256 | 67.50 | -0.97 [-4.00, +1.74] |

[128-request scores](fresh/paired.csv) · [56-request scores](mixed/paired.csv)

Before these tests we chose a practical limit. A repeatable fall of more than three percentage points in exact match or F1, or a clear pattern of failed generations, rules out recommending a configuration on the strength of its speed alone. Small point differences do not establish equivalence.

At 128 requests, feedback changed exact match by −0.39 points and F1 by −0.63 points. All 1,024 answers parsed. At 56 requests the first run lost ten exact matches against the fixed bonus, a drop of 3.91 points. F1 fell by 1.61 points. Against the 32-way feedback run with the same graded questions it lost five exact matches and 0.19 F1 points. The 56-way result triggered a fresh comparison before making a recommendation.

We reloaded the model and reversed the order of the three 56-way runs. Each row below covers the same 256 questions twice. We averaged the paired differences within each prompt before resampling the 32 graded prompts.

| Policy | Pool (GiB) | Exact, first | Exact, repeat | F1, first | F1, repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 1.25 | 124 | 125 | 68.47 | 68.84 |
| Feedback | 1.25 | 114 | 119 | 66.86 | 68.81 |
| Feedback | 1.75 | 114 | 113 | 67.50 | 66.26 |

At 1.25 GiB the exact-match drop narrowed to **2.34 points** on the repeat. It exceeded three points on only the first attempt. The average difference was **−3.125 points** (95% interval −6.45 to 0.00). For F1 it was **−0.82 points** (−3.00 to +1.30). We treat **56 × 256K as a stress test**. The two observations leave room for a material loss in exact answers. The larger pool also failed to restore the original count. That comparison changes both memory and the read policy.

[Individual attempts](mixed/attempts.csv) · [Paired differences](mixed/two-attempts.csv)

### How many useful pages leave the selection?

We repeated the fixed-history tests with a mapped page store to separate the quality check from the SSD timing runs. For each shape, compare Index with a fixed cache bonus to Index with feedback. Each pair receives the same tokens, projection kernels, GPU pool and prefill schedule. The comparison for 16 requests uses 1,047,552 tokens per prompt. The arrows show percentages of historical attention mass and core pages that remain available. The reference is the original model's on-demand selection.

| Requests × context | History mass | Core 32 | PPL change (95% interval) | Prompts with lower mass |
| --- | ---: | ---: | ---: | ---: |
| 128 × 32K | 92.45 → 86.95% | 97.74 → 94.32% | +0.16% (-0.09, +0.41) | 128/128 |
| 56 × 256K | 88.29 → 82.20% | 96.19 → 92.33% | +0.59% (+0.19, +0.99) | 56/56 |
| 16 × 1M | 90.67 → 88.46% | 96.76 → 95.20% | -0.09% (-0.90, +0.68) | 16/16 |

The effect on the selected pages is consistent. All 200 prompts lost some historical mass. The effect on the probability of the next token was much smaller, with the clearest increase in PPL at 56 requests. The model can change what it attends to without much change in mean log loss. Neither number settles how a long, unconstrained answer will end.

The [pressure comparisons](holdout-pressure.csv) use whole prompts as the resampling unit. [All mapped tests](holdout.csv) include earlier schedules and allocation experiments. The [page archive](holdout-sources.csv) contains numeric selections and reference weights. We never use mapped memory copy times to estimate NVMe throughput.

### What does another 512 MiB buy?

The prefill scheduler holds the input of one prompt at a time. In an isolated experiment we sized its temporary buffers for a single forward pass and returned 512 MiB to the GPU page pool. The model, persistent history capacity, read policy and prompts stayed the same.

| Requests × input | Pool (GiB) | History mass | Core 32 | Relative PPL change (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| 56 × 256K | 1.25 → 1.75 | 82.20 → 85.05% | 92.33 → 93.76% | −0.45% [−0.88, −0.03] |
| 16 × 1M | 1.00 → 1.50 | 88.46 → 90.28% | 95.20 → 96.07% | −0.10% [−0.78, +0.58] |

These [paired effects](memory/effect.csv) use a fixed on-demand teacher. The 56-way test recovered 47% of the gap in historical mass and lowered PPL from 5.308 to 5.284. We repeated the [teacher run with the larger pool](memory/wide-reference-56.json). Against that teacher the same forced histories retained [84.97% of historical mass and 93.67% of core pages](memory/extra-56.csv). PPL for the larger-pool reference was 5.275. The 16-way result gives little evidence of a change in mean loss.

On physical NVMe at 56 × 256K, the larger pool left steady decode almost unchanged, at [2,044 tok/s](decode/largedual56.json) compared with [2,051](decode/tightdual56.json). It changed reads from 36.9 to 36.6 MiB per step. We saw 54 natural endings out of 56 with the larger pool and 56 with the smaller pool. The two capped answers were still discussing separate programs. No exact repetition flag fired in either group.

At 16 × 1M on the second card, increasing the pool from 1 to 1.5 GiB changed [10 natural endings](mapped/safedual16.json) to [13](mapped/safeextra16.json). **The larger pool still produced a loop.** Answer three repeated a 340-character list, with 95.9% duplicate eight-token spans. A 24-token sequence appeared 52 times. More GPU memory improved page coverage but did not reliably prevent repetition.

On the primary card the same 512 MiB increase changed **16 × 1M** throughput from [903](decode/dualcap16.json) to [905 tok/s](decode/largedual16.json). The standard pool [repeated at 901](decode/dualcap16repeat.json). Average reads fell from 10.25 to 10.21 MiB per step. [The larger pool](natural/endextra16.json) produced 12 natural endings, the same as both standard-pool runs. All four capped answers were still discussing reports. One reused a heading 27 times for different findings. No exact cycle fired. We found little reason to spend another 512 MiB on the decode pool.

The standard runtime keeps the original buffer sizes. We include the smaller temporary buffer for serial prefill in `replay.tar.gz`. At [128 × 32K](README.md#one-pass-at-128--32k) we used the same memory saving for larger input chunks while keeping the decode pool fixed.

## Reading the long answers

An end token does not guarantee a useful answer. A repeated phrase does not necessarily indicate a loop. We saved the generated IDs privately, verified the answer digests and reviewed both endings and suspicious spans. The [offline check](../../benchmarks/inspect_answers.py) produces [row counts](language.csv) that include earlier runs of Original, Native, Distill and Index on the same 40 prompts.

The token test searches for periods up to 32 tokens repeated over at least 48 tokens and four periods. A second test looks for exact periods of at least 64 characters repeated over three periods and 384 characters or more. A changing list can pass both. To find those, we also counted repeated spans of eight and 24 tokens, normalized six-word phrases and common three-word line openings. After an [alternative selector](COMPUTE.md#does-it-improve-a-real-nvme-run) produced an extended list, we also recorded the longest run of nonblank lines starting with the same word (`line_run`). Word comparisons ignore case and punctuation. We used these counts for inspection only. The model never receives a stop rule or repetition penalty from this analysis.

On the physical NVMe path at 32 × 256K and 8 × 1M, 37 of the 40 Index replies with feedback ended naturally. Two 256K replies stopped at the cap while reporting figures for federal contracting and electricity consumption. The 1M reply at the cap was discussing possible additions to the national rivers system. The flagged line openings introduced different reports or repeated the same recommendations heading. The longest repeated token span was 20 tokens at 256K and 12 at 1M. We found no obvious loop on these 40 inputs.

We requested 500 words with reasoning disabled. We count the whole generated reply, including any planning or draft text. Only five of the 32 Index answers at 256K and none of the eight at 1M were within 20% of that target. The original model on demand had the same two counts. Median lengths were 1,112 and 1,069 words with Index, compared with 940 and 1,260 on demand. Ending naturally and following a length instruction are separate results.

In the 12-way mapped run one answer repeated the same six-word introduction 20 times. It gave different evidence from different reports. We retained it as a long, truncated answer. In a 16-way trial of the explicit queue limit, one reply repeated a list of institutions with small changes before returning to the topic. Another used the same missing-information template across agencies and reached the generation limit. We report examples because there is no reliable binary fluency score here.

### Capacity stress

At [12 × 1M](natural/enddual12.json) on physical NVMe, seven replies ended naturally and five ran into the limit. We found no exact cycle. One reply asked the user to narrow the scope of the request.

At [16 × 1M](natural/enddual16.json), 12 replies ended naturally. **One of the four capped replies looped.** Answer 14 repeated a 419-character block about defense programs 27 times, continuing to the output limit. Repeated eight-token spans accounted for 69.8% of its spans. The most frequent 24-token sequence appeared 27 times. The short-token cycle test missed this case. Three capped replies, including this one, began by discussing how to approach the task. The first token comes from prefill, before the decode read policy takes effect.

The [original model on demand](natural/endorig16.json) finished 11/16 on those same inputs. Answer 12 repeated a 452-character list of Navy programs ten times in succession. A different answer used the same agency abbreviation on 463 consecutive lines. Of those, 94 began with the same three words and went on to different topics. We count that as repetitive even though the exact cycle checks missed it.

After [reloading Index](natural/endagain16.json), 12/16 again reached EOS. None triggered a cycle check. Answer 14 still hit the limit but was listing distinct recommendations. Another reply questioned whether it had received the documents and ended by asking the user to narrow the scope. A loop in the base model does not exclude additional risk from training or prefetch.

The sixteen 1,043,456-token prompts contain distinct collections of reports. In the mapped-page test with feedback, 10 of 16 replies stopped within 4,096 tokens. All six remaining replies continued discussing reports or began a section at the limit. Repeated headings led to different subjects. We found no exact cycle. The third reply put evidence about veterans' hospital inspections under a Coast Guard transition heading. A fluent answer can still mix sources. This test does not establish factual accuracy.

The comparison without feedback had a different failure. The third reply produced a long repetitive list, with 195 lines beginning with the same three words. The unmodified on-demand model also broke into repetitive templates in two responses. Reducing the batch size changes both free memory per request and floating-point calculations. The samples do not isolate one cause.

At the smaller wave size, the unrestricted Index run had 10/16 natural endings. Reply 11 repeated a real-property heading with small variations on 139 lines. The long character check caught it. The short-token check did not. The corresponding 16-way feedback reply ended after 1,957 tokens. This is a comparison of observed failures across configurations. We did not isolate a causal effect of the number of slots.

### Replaying the failure at 16 × 1M

We recorded all 16 answers on NVMe and fixed the first 1,024 tokens of answer 14. This prefix had no repeated 24-token span. The other 15 requests followed their recorded histories, with EOS padding after completion. We rebuilt the state on a second RTX 5090 with a mapped page store. All six controls used the same prompt and token hashes, model precision, 4,096-token chunks and a 3,072-token continuation budget.

| Model and read policy | Matched prefix predictions | New tokens | EOS | Detected character period | Most frequent 24-token span |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original · on demand](locked/orig.json) | 915/1,023 | 3,072 | No | — | 2× |
| [Index · on demand](locked/demand.json) | 926/1,023 | 3,072 | No | — | 2× |
| [Native · feedback](locked/native.json) | 941/1,023 | 1,993 | Yes | — | 2× |
| [Index · fixed](locked/fixed.json) | 924/1,023 | 3,072 | No | — | 3× |
| [Index · feedback](locked/primary.json) | 955/1,023 | 3,072 | No | 274 | 3× |
| [Index · feedback, 1.5 GiB](locked/wider.json) | 946/1,023 | 3,072 | No | — | 2× |

**Only Native reached EOS.** It ended with a summary and an offer to narrow the scope. Original and Index on demand were still discussing the structure of the briefing at the limit. The fixed-bonus Index response entered a draft and stopped during a section on financial enforcement. With the larger GPU pool, Index drafted sections but continued discussing the answer to the limit.

The 1 GiB Index replay with feedback matched 955 of 1,023 prefix predictions, the most of the six. It also repeated a 274-character list three times, moved on to distinct sections and hit the limit. It shared only the next nine tokens with the recorded continuation. The original 419-character loop did not recur verbatim.

This is one selected failure. Repetition can change across runs even with the same prefix. The two on-demand results show that full access to history did not guarantee a timely ending. The [locked comparisons](locked-history.csv) also leave open a contribution from the trained query and the prefetch policy. Matching more prefix tokens did not predict which version would finish.

### Sampling and instruction position

We ran two separate checks after observing the long-answer failures. Both use all 16 report packets. Neither changes the main results. The 400–600 word band is a rough check of the 500-word instruction. We count whitespace-separated words. It does not tell us if the facts are right.

**Sampling on NVMe.** We kept the original prompts. The pinned model's generation file specifies temperature 1, top-k 20 and top-p 0.95. We used SGLang's per-request sampler with two sets of seeds and no repetition penalty. Each row adds its zero-based position to the first seed. We reversed the order of the models on the second pass. A second pass over the same documents gives a second observation of each prompt.

| Model | First seed | EOS | Cycle flags | Median words | 400–600 words |
| --- | --- | ---: | ---: | ---: | ---: |
| [Original · on demand](natural/draworig5090.json) | 5090 | 15/16 | 0 | 1,132.0 | 3/16 |
| [Index · feedback](natural/drawindex5090.json) | 5090 | 14/16 | 0 | 1,244.0 | 3/16 |
| [Original · on demand](natural/draworig6090.json) | 6090 | 15/16 | 0 | 1,666.5 | 0/16 |
| [Index · feedback](natural/drawindex6090.json) | 6090 | 14/16 | 0 | 1,181.5 | 0/16 |

Neither sample triggered an exact cycle check. Each time the original model reached EOS 15 times and Index 14 times. **At least four sampled Index replies ended without delivering the briefing.** In the first draw, answers 4 and 11 asked the user to select a smaller set of reports. In the second, answers 6 and 7 asked the user to specify or resend the material. We counted those as failures on inspection.

The original also asked for documents it had already received (first draw, answer 2). In the second draw it treated answer 9 as a question about a particular farm bill. The prompt asked for a briefing across reports. Both models often discussed the task before answering. These are examples of instruction failures on the same 16 inputs. They do not provide an estimate of the failure rate on other tasks.

**Where the question appears.** In the original greedy NVMe run all 16 responses exceeded 600 words. The median was 1,679. We tested a specific explanation on a separate card with a mapped store. Would it help to give the assignment *after* the report excerpts? The second layout moves the same 47 task tokens from the beginning of the user turn to the end. The same blank line separates the two parts. Document order, length, chat tokens and every word remain unchanged. We used greedy decoding and fresh processes for all four runs.

| Model | Task | EOS | Cycle flags | Median words | 400–600 words |
| --- | --- | ---: | ---: | ---: | ---: |
| [Original · on demand](mapped/frontorig16.json) | First | 10/16 | 0 | 1,640.0 | 0/16 |
| [Original · on demand](mapped/lastorig16.json) | Last | 16/16 | 0 | 440.0 | 14/16 |
| [Index · feedback](mapped/frontindex16.json) | First | 13/16 | 0 | 1,329.5 | 0/16 |
| [Index · feedback](mapped/lastindex16.json) | Last | 16/16 | 0 | 445.5 | 14/16 |

Both models followed the length request more often when it came last. Each reached EOS on **16/16** prompts and stayed within the requested range on **14/16**, up from zero. No exact cycle fired in any of the four runs. Inspection of the task-first responses still found a list with 92 variations on a real-property heading in one Index answer. Moving the instruction helped the original model as well, so these results do not establish a training gain. They also do not measure whether a short summary covered all the reports.

**Physical NVMe follow-up.** After seeing the mapped results we repeated the change of order on the primary card. Both task-first Index observations are shown. The second was already scheduled to check repeatability. The task-last inputs contain the same report excerpts and the original assignment without rewording or duplication.

| Model | Task | EOS | Cycle flags | Median words | 400–600 words |
| --- | --- | ---: | ---: | ---: | ---: |
| [Original · on demand](natural/endorig16.json) | First | 11/16 | 1 | 1,585.0 | 0/16 |
| [Original · on demand](natural/ssdlastorig16.json) | Last | 16/16 | 0 | 458.5 | 15/16 |
| [Index · feedback](natural/enddual16.json) | First | 12/16 | 1 | 1,679.0 | 0/16 |
| [Index · feedback](natural/endagain16.json) | First, repeat | 12/16 | 0 | 1,233.0 | 0/16 |
| [Index · feedback](natural/ssdlastindex16.json) | Last | 15/16 | 0 | 455.5 | 12/16 |

On the primary card, **15 of 16 Index replies ended naturally** with the assignment last. They were recognizable briefings. Answer 13 repeated the same 24-token statement about an aircraft program’s cost six times while checking its draft. It moved on to other checks and ran out of tokens before finishing a clean answer. We count this as a failure despite the zero cycle count.

The median was 455.5 words for Index and 458.5 for Original, compared with over 1,200 for each task-first run. One long reply still held the Index batch open for 4,095 decode steps. The original batch needed 824. Shorter median answers do not guarantee faster completion. On these inputs we would put the question after the source material. Both models benefited. The earlier failures remain part of the results.

The [sampling](draw-control.csv), [mapped position](order-control.csv) and [NVMe position](order-nvme-control.csv) comparisons share a 1 GiB GPU pool, 4,096-token chunks and a 4,096-token output limit. Reproduction code is in [the replay archive](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.4.0/replay.tar.gz).

### The same answer history

In the eight-way feedback run, answer five listed versions of a Smithsonian office title 70 times. The final 1,296 tokens contained no repeated 24-token span. The normalized six-word prefix appeared 74 times. This counts as a failure even though neither exact cycle test fired.

We locked the [first 2,800 generated tokens](../../benchmarks/PERFORMANCE.md#replay-a-long-answer-from-a-fixed-prefix) and all seven other requests, rebuilt the recurrent state and page directory, then released this row alone for greedy decoding. The model had already started a broad list of organizations. None of the 70 occurrences were present before the cut. This probes the tendency to continue that list from one particular history. It cannot estimate how often a model enters that state on its own.

We repeated the comparison from token 75, the end of the opening paragraph. It precedes the list, which the original trajectory began in its next section. This is a test of a single selected failure. The short history still comes from the failing model. The first 75 tokens and all other rows stay fixed.

| Model and read policy | Cut | New tokens | EOS | Lines | Most frequent six-word phrase |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original · on demand](continuation/orig.json) | 2,800 | 1,296 | No | 1 | 68× |
| [Index · on demand](continuation/demand.json) | 2,800 | 477 | Yes | 1 | 1× |
| [Native · feedback](continuation/native.json) | 2,800 | 1,296 | No | 1 | 26× |
| [Index · fixed](continuation/fixed.json) | 2,800 | 1,296 | No | 1 | 2× |
| [Index · feedback](continuation/primary.json) | 2,800 | 1,296 | No | 1 | 1× |
| [Index · feedback, 8K chunks](continuation/standard.json) | 2,800 | 1,296 | No | 27 | 6× |
| [Index · feedback, recording GPU](continuation/exact.json) | 2,800 | 1,296 | No | 37 | 6× |
| [Original · on demand](onset/orig.json) | 75 | 3,240 | Yes | 162 | 4× |
| [Index · on demand](onset/demand.json) | 75 | 1,773 | Yes | 63 | 2× |
| [Native · feedback](onset/native.json) | 75 | 2,903 | Yes | 133 | 2× |
| [Index · fixed](onset/fixed.json) | 75 | 2,273 | Yes | 117 | 7× |
| [Index · feedback](onset/primary.json) | 75 | 2,423 | Yes | 124 | 2× |

We use 4,096-token chunks unless stated otherwise. The experiment labelled “recording GPU” uses the same physical GPU and the same 160 GiB test store as the first recording. The other comparisons use a second card of the same model and an 85 GiB test store. All store the same active history and use 622,592 GPU slots. The extra store capacity never supplies new pages to attention.

The first 2,800 tokens already contained 387 commas and one long enumeration. Original on demand, untrained Native and both Index policies continued with a single long line until the cap. The replay on the recording GPU switched to a section on main findings after another 604 tokens. It ran out of space while explaining differences between reports. Even this repeat diverged from the recorded continuation after 19 matching tokens. We cannot treat greedy decoding as bitwise reproducible across reloads.

Index with on-demand reads emitted an end token after 477 new tokens, in the middle of a word. That counts as an EOS in the table and a failed ending on inspection. The Index run with 8K chunks returned to distinct sections but hit the output cap.

**Starting from the 75-token introduction changed the result.** All five versions ended with complete sentences after 1,773–3,240 new tokens. They produced 63–162 lines and none repeated the office title. The most common six-word phrase in the fixed-bonus run occurred seven times across its discussion of weaknesses in different programs. Index with feedback completed this time in 2,423 tokens.

The later prefix makes it difficult for several models to leave the list, including the original model with access to all pages. The earlier prefix permits normal endings from all five. This does not identify what caused the first run to enter the list. In particular, it cannot rule out an effect of training or of missing pages on that initial transition.

The [continuation audit](prefix-cuts.csv) shows each cut, prefix agreement and continuation length. The raw histories stay private. A new recording that differs in its prefix or neighboring requests tests a different case.

See [coding and tool use](TASKS.md) for the independent multi-turn evaluation.
