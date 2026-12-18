# Adapting the Qwen4 index to an early read

[Model files](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.3.0) · [Rebuild the model](../../runtime/README.md#index-checkpoints) · [Training](../../training/joint/ADAPTATION.md) · [Evaluation](../../benchmarks/JOINT.md) · [Previous release](../joint/ONLINE.md)

**Index is the recommended post-trained model.** It changes only the query rows of ten native index projections. The model starts an NVMe read three layers early, then uses the current query to select among pages already present or in flight. It can miss a useful page. We therefore measured how the policy affects complete answers and tool use as well as attention coverage.

The strongest reason to choose Index among the trained variants is completion. With a 4,096-token budget it finished **40 of 40** long briefings on NVMe. Distill finished 37 and Index + Mixer stopped on 37, including one request for clarification. Index also left more test-passing patches on 100 coding issues. Some of its drafts were too long and two of its 200 BFCL episodes contained long repeated passages.

**How the choice was made.** Our [original decision rule](PROTOCOL.md) allowed the untrained Native control to be the final model. After the agent runs, briefing tests and first long-context timings were available, the release requirement changed to a post-trained checkpoint. We chose Index then, before completing the capacity sweep. We kept the original rule, all five comparisons and the final training step of each fit. We did not change the weights after seeing test results.

The data support a narrower claim than a general improvement over Native. Index passed three more coding issues, tied on LongBench v2 and lost 7–8% of fixed-step throughput at 32 × 256K. The paired task differences are uncertain. The gain over on-demand reads reflects the combined page selection, cache preference, early submission and final ranking.

## What the query learns

The same projection has two jobs. At L−3 it sees an earlier activation and must predict which pages will be worth reading. At L it sees the true query, but only pages available after the first decision can contribute. A page outside the original indexer's top 512 can still be useful. On four development histories near 1M, pages unique to the early proposal received **9.4%** of the measured historical attention after we rescored the union.

We trained the query at both points. A frozen teacher scores the union of its own choices and the student's proposals. The early loss covers pages already complete before this token. The late loss also includes the page that just closed, if any. Both losses can teach the student about pages it missed. For the actual attention calculation, the student replays cache fills and evictions and can use only the pages that survive that replay, plus the partial tail. Index + Mixer adds a separate next-token distillation objective for the attention input mixers.

Both fits made one pass over [998 windows](training/train.jsonl) with **144.0 million prefix tokens** and **651,383 scored continuation positions**. Fifty prefixes reached 900K. The prefix states were frozen. Training simulates each request's share of the GPU pool, while concurrent inference lets requests compete for the same pool. We evaluate on the deployed selector because those two cache states can diverge.

## What the training changed

We trained two variants from the pinned base, in parallel, with identical data and no additional inference parameters. Both use the same CUDA path as Native. The two runs had the same query gradient norm on the first example. All 24 development measurements matched exactly before the updates.

| Variant | Values eligible for change | Changed query values | Changed mixer values | Changed key values |
| --- | ---: | ---: | ---: | ---: |
| Index | 10,485,760 | 9,546,991 | 0 | 0 |
| Index + Mixer | 31,457,280 | 9,548,209 | 5,450,229 | 0 |

The [training procedure](../../training/joint/ADAPTATION.md) and [weights audit](training/updates.json) distinguish optimizer tensor size from values that actually changed after BF16 rounding. The two fits shared three teacher GPUs and used six GPUs each. The full run took 2 h 11 min including initialization, teacher capture and final validation. The development prefixes and training text were prepared separately.

### Frozen-prefix replay

| Four development windows near 1M | PPL | KL, nats/token | Historical mass | Top-32 recall | Cold pages |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 4.0599 | 0.02544 | 85.87% | 92.03% | 29.47 |
| Index | 4.0547 | 0.02292 | 87.41% | 93.60% | 35.18 |
| Index + Mixer | 4.0452 | 0.02408 | 87.39% | 93.57% | 35.14 |

The new objective raised historical attention coverage by about 1.5 points at the cost of about 19% more simulated cold pages per token, layer and request. KL uses an unrestricted teacher in the same training backend. Coverage and recall use SGLang's recorded selections. The real disk tests below measure cold reads and the task suite measures completion.

Across all 24 development windows the PPL changes were −0.10% for Index and −0.16% for Index + Mixer. Both paired 95% intervals include zero. Near 1M, Index improved one of four windows and Index + Mixer improved three. A single Chinese example accounts for much of the aggregate improvement. We use the [paired estimates](training/development.csv) as a diagnostic.

[Pre-training decisions](PROTOCOL.md) · [Index log](training/index-measurements.jsonl) · [Index + Mixer log](training/mixer-measurements.jsonl) · [Training plan](training/train.jsonl) · [Prefix hashes](training/teacher.jsonl)

## Five models on the same NVMe path

One RTX 5090 served the entire batch. All five configurations use NVFP4 experts with Marlin, the same 71 FP8 projections, an FP8 KV store and the same compressed index format. The 32-request pool holds 3.5 GiB of KV and the eight-request pool holds 2.375 GiB. **Original** selects on demand. The other four use a three-layer lead, the previous query and a +0.15 residency bonus at the early decision.

The columns come from **three separate experiments**. Decode and reads use the same 245 timed steps on report prompts. PPL uses 255 fixed target positions per document. Packed QA uses eight questions per request on different text. We checked prompt hashes, target hashes, page budgets and model identities within each comparison.

| Batch | Model | Decode tok/s | MiB/step | PPL | Exact | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32 × 256K | Original | 570 | 112.92 | 5.2159 | 116/256 | 67.04 |
| 32 × 256K | Native | 1,220 | 44.44 | 5.2017 | 120/256 | 67.53 |
| 32 × 256K | Distill | 1,221 | 44.44 | 5.2034 | 110/256 | 66.38 |
| 32 × 256K | Index | 1,139 | 49.99 | 5.2179 | 117/256 | 67.42 |
| 32 × 256K | Index + Mixer | 1,094 | 52.68 | 5.1940 | 112/256 | 67.65 |
| 8 × 1M | Original | 331 | 30.79 | 5.7355 | 38/64 | 72.61 |
| 8 × 1M | Native | 525 | 12.87 | 5.7729 | 37/64 | 71.76 |
| 8 × 1M | Distill | 538 | 11.57 | 5.7769 | 36/64 | 72.17 |
| 8 × 1M | Index | 531 | 12.50 | 5.7690 | 35/64 | 71.74 |
| 8 × 1M | Index + Mixer | 524 | 13.33 | 5.7659 | 34/64 | 72.43 |

Against Native, Index changed perplexity by **+0.31%** at 256K (paired 95% interval −0.18 to +0.80%) and **−0.07%** at 1M (−1.40 to +1.16%). It answered three fewer questions exactly at 256K and two fewer at 1M. F1 changed by less than 0.12 points at both lengths. These intervals reflect variation across 32 or eight documents. They do not measure variation across model reloads or training seeds.

[Decode](../native/decode.csv) · [Likelihood](../native/quality.csv) · [Question answering](../native/qa.csv) · [Reproduce the comparisons](../../benchmarks/JOINT.md#long-context-quality)

### Did the model retrieve the same evidence?

At 16 positions per document (steps 17, 32, …, 242) and all ten sparse layers, we measured how much of Original's attention fell on historical pages the other model actually selected. Core recall counts the top 32 pages by original attention. Both use matched continuation tokens. Reads here are from these forced continuations. The PPL change and paired 95% interval in this table use **Original** as the reference.

| Batch | Model | Historical mass | Core recall | MiB/step | PPL vs Original [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 × 256K | [Native](../native/quality/pplinitial256.csv) | 94.21% | 98.00% | 17.83 | -0.27% [-0.68, +0.15] |
| 32 × 256K | [Distill](../native/quality/ppldistill256.csv) | 94.22% | 98.04% | 19.54 | -0.24% [-0.72, +0.24] |
| 32 × 256K | [Index](../native/quality/pplindex256.csv) | 94.56% | 98.21% | 23.61 | +0.04% [-0.50, +0.56] |
| 32 × 256K | [Index + Mixer](../native/quality/pplmixer256.csv) | 94.60% | 98.23% | 23.65 | -0.42% [-0.88, +0.07] |
| 8 × 1M | [Native](../native/quality/pplinitial1m.csv) | 91.09% | 96.01% | 3.67 | +0.65% [-0.36, +1.58] |
| 8 × 1M | [Distill](../native/quality/ppldistill1m.csv) | 91.12% | 96.17% | 3.96 | +0.72% [+0.31, +1.22] |
| 8 × 1M | [Index](../native/quality/pplindex1m.csv) | 91.68% | 96.60% | 4.89 | +0.58% [-0.32, +1.50] |
| 8 × 1M | [Index + Mixer](../native/quality/pplmixer1m.csv) | 91.87% | 96.71% | 4.89 | +0.53% [-0.02, +1.02] |

On the fixed histories, Index recovered **0.34 and 0.59 percentage points** more historical attention than Native at 256K and 1M, with 32% and 33% more bytes read. The improvement in coverage is smaller than on the four long development examples. Index + Mixer retained even more attention but finished fewer long answers. For this reason we kept answer completion and actual task results in the model decision.

### How much did the timing change after a reload?

We reran 32 × 256K in fresh processes on the same GPU, measuring Index + Mixer first, then Native, then Index. The order of the two newly trained variants reversed. They exchanged places in throughput. Both read more than Native and ran slower on **both** attempts.

| Model | First tok/s | Repeat tok/s | First MiB/step | Repeat MiB/step | Identical 256-token sequences |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | [1,220](../native/decode/initial256.json) | [1,192](../native/decode/initial256again.json) | 44.44 | 45.98 | 0/32 |
| Index | [1,139](../native/decode/index256.json) | [1,095](../native/decode/index256again.json) | 49.99 | 52.54 | 0/32 |
| Index + Mixer | [1,094](../native/decode/mixer256.json) | [1,132](../native/decode/mixer256again.json) | 52.68 | 50.63 | 0/32 |

The prompts, slot counts, weights and generation settings matched within each pair. No complete response was byte-identical after a restart. In 34 of 96 comparisons the first token already differed. Those 34 differences were all between two Markdown markers, `#` and `**`, at the output of prefill, before the first decode prefetch. We have not isolated the source of this variation. Later read counts depend on what the model generates. The [paired hashes and common prefix lengths](replicates.csv) measure how long each pair stayed on the same generation path.

## Throughput as the batch grows

We compared three checkpoints with the **same** early read rule. Within each row we verified the tokenized inputs, KV budget and prefill chunk size. The timing covers 245 synchronized decode steps after the prefill token, four cold steps and six warm-up steps. We count tokens delivered before EOS. Reads cover the whole batch. Each rate links to the configuration, individual step times, I/O counters and input hashes.

| Batch | GPU pool (GiB) | Native tok/s | Distill tok/s | Index tok/s | Index MiB/step | Index tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 4K | 4.5 | [125](../native/decode/initialroom4.json) | [124](../native/decode/distillroom4.json) | [125](../native/decode/indexroom4.json) | 0.00 | 245 |
| 4 × 4K | 4.5 | [446](../native/decode/initialroom4.json) | [448](../native/decode/distillroom4.json) | [448](../native/decode/indexroom4.json) | 0.00 | 980 |
| 32 × 4K | 4.5 | [2,308](../native/decode/initialroom4.json) | [2,295](../native/decode/distillroom4.json) | [2,302](../native/decode/indexroom4.json) | 0.00 | 7,840 |
| 96 × 4K | 4.5 | [4,776](../native/decode/initialroom4.json) | [4,793](../native/decode/distillroom4.json) | [4,806](../native/decode/indexroom4.json) | 0.00 | 23,520 |
| 128 × 4K | 4.5 | [5,373](../native/decode/initialroom4.json) | [5,375](../native/decode/distillroom4.json) | [5,375](../native/decode/indexroom4.json) | 8.31 | 31,360 |
| 1 × 16K | 3.5 | [124](../native/decode/initialshort16.json) | [124](../native/decode/distillshort16.json) | [124](../native/decode/indexshort16.json) | 0.00 | 245 |
| 4 × 16K | 3.5 | [446](../native/decode/initialshort16.json) | [447](../native/decode/distillshort16.json) | [445](../native/decode/indexshort16.json) | 0.00 | 980 |
| 32 × 16K | 3.5 | [2,298](../native/decode/initialshort16.json) | [2,302](../native/decode/distillshort16.json) | [2,288](../native/decode/indexshort16.json) | 4.88 | 7,840 |
| 8 × 64K | 3.5 | [799](../native/decode/initialshort16.json) | [799](../native/decode/distillshort16.json) | [795](../native/decode/indexshort16.json) | 2.33 | 1,960 |
| 32 × 256K | 3.5 | [1,220](../native/decode/initial256.json) | [1,221](../native/decode/distill256.json) | [1,139](../native/decode/index256.json) | 49.99 | 7,840 |
| 48 × 256K | 1.75 | [817](../native/decode/initialwide48.json) | [785](../native/decode/distillwide48.json) | [739](../native/decode/indexwide48.json) | 148.09 | 11,760 |
| 56 × 256K | 1.25 | [595](../native/decode/initialpeak56.json) | [581](../native/decode/distillpeak56.json) | [545](../native/decode/indexpeak56.json) | 253.09 | 13,720 |
| 8 × 1M | 2.375 | [525](../native/decode/initial1m.json) | [538](../native/decode/distill1m.json) | [531](../native/decode/index1m.json) | 12.50 | 1,960 |
| 12 × 1M | 1.25 | [581](../native/decode/initialwide12.json) | [570](../native/decode/distillwide12.json) | [570](../native/decode/indexwide12.json) | 26.36 | 2,940 |

The 56 × 256K run holds **14,680,064 tokens**, or **140 GiB** of FP8 KV, at the start of decode. The 1.25 GiB GPU page pool holds less than 1% of that history. The compressed index, model, recurrent state and temporary buffers use additional GPU memory. Index delivered all 13,720 timed tokens. The batch took 1,208 seconds including prefill and setup, excluding model loading and graph capture.

At this capacity Index read 253.09 MiB per step across the ten layers, up from 228.12 MiB for Native. Throughput was 8.5% lower. At 128 × 4K the three checkpoints were within 0.1% of one another. The short test alone would miss the long-context cost of the weight update.

These are capacity and timing tests on disjoint report excerpts within each batch. The 1M timings use 1,048,064 input tokens. We also allowed up to 4,096 tokens for each answer at the two 80 GiB settings below. Several large runs required GPU allocator retries. Reproduction on another 32 GB card may require smaller prefill chunks or a smaller GPU pool.

[Batch wall times and input lengths](../native/decode.csv) · [Exact commands](../../benchmarks/JOINT.md#concurrent-decode)

## Do the answers finish on NVMe?

We ran a second test on real storage, with all requests sharing one GPU pool. Each request asks for a 500-word briefing. We used the [same protocol](../../benchmarks/JOINT.md) for every model, with a 4,096-token cap. One 1M batch contains 8 × 1,044,480 input tokens. We classified the two new sets in digest order, with model names and row numbers hidden. We had already seen aggregate lengths. This is a qualitative review by the experimenter.

**Index finished eight drafts.** Two contained 100- and 84-item outlines before the draft. Median length, including the preamble, was 1,250 words. **Index + Mixer finished five drafts.** Two more hit the cap mid-sentence while covering distinct reports, and a third stopped after asking which reports to cover. The two truncated outputs contained substantial draft text. We found no sustained exact cycle in these 16 responses.

[Draft judgments](../joint/storage/briefings-adaptation.csv) · [Numbered lists](../joint/storage/numbered-adaptation.csv) · [Previous judgments](../joint/storage/briefings.csv)

We also counted the tokens delivered to callers during decode. The first token comes from prefill. Stop tokens and empty positions contribute nothing, but their slots stay occupied through the longest answer. The share is delivered tokens divided by batch size times decode steps. We subtract measured prefill and setup from batch wall time. This interval includes host overhead, so its rate is approximate.

| Requests | Model | EOS | Delivered | Share | Time, s | Approx. tok/s | MiB/step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 × 1M | [Original](../joint/storage/briefbase.json) | 8/8 | 14,617 | 53.3% | 64.9 | 225 | 16.30 |
| 8 × 1M | [Native](../joint/storage/briefinitial.json) | 8/8 | 13,362 | 68.0% | 34.1 | 391 | 7.99 |
| 8 × 1M | [Distill](../joint/storage/briefdistill.json) | 8/8 | 15,807 | 53.4% | 48.2 | 328 | 5.13 |
| 8 × 1M | [Index](../joint/storage/briefindex.json) | 8/8 | 17,696 | 63.3% | 48.2 | 367 | 7.53 |
| 8 × 1M | [Index + Mixer](../joint/storage/briefmixer.json) | 6/8 | 15,212 | 46.4% | 53.0 | 287 | 5.22 |
| 32 × 256K | [Original](../joint/storage/finish4base.json) | 32/32 | 52,275 | 50.0% | 120.8 | 433 | 57.48 |
| 32 × 256K | [Native](../joint/storage/finish4initial.json) | 31/32 | 58,297 | 44.5% | 78.5 | 742 | 19.56 |
| 32 × 256K | [Distill](../joint/storage/finish4distill.json) | 29/32 | 59,774 | 45.6% | 79.0 | 757 | 19.77 |
| 32 × 256K | [Index](../joint/storage/finish4index.json) | 32/32 | 57,141 | 49.0% | 76.0 | 752 | 25.17 |
| 32 × 256K | [Index + Mixer](../joint/storage/finish4mixer.json) | 31/32 | 60,264 | 46.0% | 83.8 | 719 | 23.39 |

At 32 × 256K, Index stopped on all 32 requests and needed fewer than 2,048 tokens on 21 of them. Index + Mixer hit the cap once while still adding findings. Across the [64 answers](../joint/storage/finishes.csv) the longest verbatim repeat was 19 tokens. None triggered a short token cycle, repeated paragraph or list of changing numbers with identical entries.

The fastest free-generation rate depends on answer lengths. Native at 1M stopped after 2,457 rounds with 68% of positions delivered, while Index + Mixer ran to the cap and delivered only 46%. Fixed-step throughput isolates a different question.

## What happened in real agent sessions?

One attempt per task. We used the same mini-swe-agent harness on 100 SWE-bench Verified issues and the same 200 long-context BFCL episodes. The SWE column counts a final working tree that passes our local selected tests, even if the agent did not submit it. The next column requires both submission and a pass. These are not official leaderboard scores.

| Model | SWE / 100 | Submitted and passed | Nonempty patches | BFCL / 200 |
| --- | ---: | ---: | ---: | ---: |
| Original | 69 | 36 | 80 | 132 |
| Native | 70 | 32 | 81 | 129 |
| Distill | 63 | 32 | 74 | 131 |
| **Index** | **73** | **34** | **85** | **130** |
| Index + Mixer | 69 | 26 | 81 | 130 |

Index gained seven issues and lost four against Native (paired exact p = 0.549). The net difference was entirely on issues where one model left an empty patch. Under the stricter submission rule Original did best. On BFCL, Index gained ten and lost nine against Native. It hit the output cap during a repeated passage once, recovered from a second repetition and triggered one repeated-tool flag. No long text or tool cycle was detected in its 100 coding sessions. One coding response produced a run of zeros and another issue hit the output cap 12 times.

These sessions ran on mapped host pages. We separately timed [64 real model calls on NVMe](../agents/README.md#one-model-call-per-coding-session-on-physical-nvme). The [full analysis](../agents/README.md) includes tool errors, budget exits, grading controls, paired tests and per-task records.

## When did context length matter?

Only **73 of 503 LongBench v2 prompts** exceeded the GPU page pool. Every system fetched pages while decoding those 73 prompts. None did so on the other 430. Splitting the results shows where a score changed.

| Model | All | No decode reads | Needed reads | Unparsed |
| --- | ---: | ---: | ---: | ---: |
| [Original](../joint/longbench/mapped-original.csv) | 268/503 | 230/430 | 38/73 | 37 |
| [Native](../joint/longbench/initial/paired.csv) | 266/503 | 228/430 | 38/73 | 38 |
| [Distill](../joint/longbench/distill/paired.csv) | 261/503 | 222/430 | 39/73 | 43 |
| [Index](../joint/longbench/index/paired.csv) | 266/503 | 227/430 | 39/73 | 41 |
| [Index + Mixer](../joint/longbench/mixer/paired.csv) | 259/503 | 221/430 | 38/73 | 44 |

The seven-question deficit for Index + Mixer versus Native came entirely from the group with no decode reads. All unparsed answers were in that group. The 128-token limit and single-letter scoring make this test sensitive to how a model formats its answer. The numbers alone cannot attribute the gap to missing KV pages.

Against Native, [Index](../joint/longbench/index/matched.csv) gained and lost 25 questions. [Index + Mixer](../joint/longbench/mixer/matched.csv) gained 19 and lost 26. Paired 95% intervals for the change in accuracy were [−2.78, +2.78] and [−3.98, +1.19] percentage points. The over-pool subset is small. Its intervals are wider.

### Can a long answer finish?

Each model generated up to 8,192 tokens on the same eight independent inputs near 1M tokens, with one request at a time. All five finished all eight. All produced the requested 27 report sections and 99 Chinese entries. We checked the structure of these six answers. Only the other two prompts have reference answers.

| Model | Explicit answers | Exact / 132 | F1 | Longest repeated span, tokens |
| --- | ---: | ---: | ---: | ---: |
| Original | 132 | 92 | 80.89 | 30 |
| Native | 132 | 95 | 80.79 | 32 |
| Distill | 129 | 100 | 85.18 | 31 |
| Index | 130 | 98 | 84.27 | 28 |
| Index + Mixer | 132 | 96 | 82.20 | 17 |

We hid model names and references, recorded answer spans, then scored the frozen spans. Two explicit abstentions from Index count as wrong. The [132 questions](../joint/storage/deep-qa-adaptation.csv) share only **two histories**. None of these 40 answers triggered either the token or long-text cycle detector. The same detectors caught the [earlier Online failure](../joint/ONLINE.md#did-the-model-finish).

[Per-output structure](../joint/storage/deep-coverage.csv) · [Lengths and repeated spans](../joint/storage/deepfluency-adaptation.csv) · [Distill QA](../joint/storage/deep-qa-trajectories.csv) · [Native QA](../joint/storage/deep-qa-paired.csv) · [Original QA](../joint/storage/deep-qa.csv)

LongBench and the long-answer tests use mapped host pages. The physical tests include contention between requests for the same GPU pool.

### What if all pages fit in GPU memory?

[IFEval](../joint/instructions/adaptation.csv) runs in HBM with the ordinary Qwen4 selector, so it checks weight changes independently of prefetch. With the same FP8 projections the unmodified model passed 436/541 strict prompts, Distill 433, Index 440 and Index + Mixer 438. The two new models reached the 2,048-token cap 12 and 10 times respectively, compared with eight for the base. The paired accuracy intervals include zero.

## What changed our minds

The original weights delivered **570 tok/s** on demand and **1,220 tok/s** with the full Native policy at 32 × 256K. During free generation Native read 44.44 MiB per step versus 112.92 MiB on demand. Distill delivered **1,221 tok/s** with the same early policy as Native.

A [separate test with fixed continuation tokens](../joint/ONLINE.md#how-much-time-does-issuing-reads-early-save) held the page selection policy fixed and changed only the submission time. Issuing reads at L−3 reduced the mean step time from **25.19 to 19.59 ms** (−22.2%). The two runs read 17.08 and 17.09 MiB per timed step.

| Approach | What worked | What limited it |
| --- | --- | --- |
| [Frozen predictors and scaling](../lookahead/README.md#lookahead-predictor-scaling) | Ten predictors used 45 MiB in total and started reads three layers early. Width 4,096 raised standalone historical mass by 1.60 points over width 512. | At the same memory budget, fused 1M coverage moved from 85.54% to 85.56%. The larger predictor slowed 32 × 256K from 1,235 to 1,204 tok/s. |
| [Final decision at L−1](../native/README.md) | Qwen4's existing index could commit to pages without another ranking. | A one-layer lead left less overlap. Decode reached 903 tok/s at 32 × 256K. Prefill also changed between runs. |
| [Independent and Relative](../joint/README.md#throughput-on-one-rtx-5090) | Jointly training separate heads and mixers reached 1,990 tok/s at 32 × 256K. Separating gradients and fitting relative scores held the short development PPL closer to the reference. | Relative read 42.01 MiB per step versus 8.74 for Independent. Both still needed separate heads. |
| [Shared](../joint/READS.md#repeated-text-at-1m) | Reusing the native projections and penalizing cold reads achieved 2,026 tok/s at 32 × 256K and 637 at 8 × 1M. | Only 3/8 long briefings contained substantive drafts. Restoring on-demand reads recovered just 4/8. A short speed test missed this failure. |
| [Aligned](../joint/TRAINING.md) | Relative scores and separate gradients improved 128K development likelihood. With no residency bonus, all eight long answers contained drafts. | Six ended under the cap, one cycled, and 8 × 1M fell to 427 tok/s. Training duration and the read policy both changed. |
| [Native](../joint/ONLINE.md) | The unmodified weights with the same early index and +0.15 bonus finished 8/8 at 1M and 31/32 at 256K. | Available history still differs from unrestricted selection. This is the control for the net effect of training. |
| [Online](../joint/ONLINE.md#joint-training-on-the-deployed-decoder) | Live decoding exposed the actual cache to a layer-local training objective. LongBench v2 reached 272/503. | Two of eight long briefings hit the cap. A historical writeback flaw could affect 194/384 training packets. Its effects cannot be isolated from this run. |
| [Response and Recovery](../joint/ONLINE.md#joint-training-on-answer-boundaries) | Both trained the same ten mixers and queries on 448 response boundaries. The base-start and Online-start variants completed the separate eight-prompt long-answer test. | They ended 7/8 and 6/8 physical-drive briefings respectively. Recovery inherited Online's uncertainty. |
| [Distill and Replay](../joint/ONLINE.md#joint-training-on-generated-answers) | Both trained on the same 74,157 next-token positions. Pure distillation finished 8/8 physical-drive briefings. | Adding token cross-entropy finished 7/8. Distill finished 29/32 at 256K. Neither run covered reasoning or tool turns. [Agent evaluation](../agents/README.md) exposed missing patches that perplexity alone could not detect. |

These rows summarize separate studies. They differ in read policy, data or training budget. Only paired comparisons within a study can isolate a change.
