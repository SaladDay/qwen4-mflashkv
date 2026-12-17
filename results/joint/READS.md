# How much does a cache hit matter?

[Live training and Native controls](ONLINE.md) · [Earlier models](README.md) · [Commands](../../benchmarks/JOINT.md#revisit-the-residency-bonus) · [8 × 1M profile](PROFILE.md)

**We did not eliminate repetition.** Aligned without a residency bonus wrote eight drafts in eight concurrent requests on NVMe. Only six reached EOS. One repeated a 19-token passage through the output limit. The matched original reached EOS eight times without a cycle. The [full generation checks](#did-the-model-finish-the-briefings) show how the conclusion changes with the output length and model.

## Let a cold page compete on its own score

When the history exceeds 512 pages, the L−3 scan ranks pages to decide **what to read**. The [residency bonus](../../src/qwen_pack.cuh) adds `0.15 × max(mean score, 0.1)` to each cached page. The mean is over valid scores for one request at one layer. The tables use +0.15 as shorthand for this setting. At zero, every page competes on its predicted score alone.

Both policies issue one round of reads. At L the current query can pick any available page, including earlier cache entries that survived eviction. It cannot fetch a missing page. The on-demand control waits until L to choose and read the pages it needs.

These are follow-up tests on the **same Shared checkpoint**. We left the main comparison unchanged. All three policies use eight requests of 1,048,064 tokens each, 622,592 GPU KV slots and the same quantization. Each column uses the same inputs across policies. The generation, language modeling and QA columns use three different sets of documents.

| Read policy | Briefing tok/s | Briefing MiB | Forced MiB | PPL | QA exact | QA F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L−3, +0.15 | 637 | 0.388 | 0.078 | 5.6236 | 36/64 | 69.77 |
| L−3, no bonus | 628 | 4.873 | 4.097 | 5.6163 | 37/64 | 70.29 |
| On demand | 436 | 11.452 | 8.799 | 5.6251 | 37/64 | 72.55 |

The two MiB columns count reads per decode step summed across all requests. Briefing uses greedy generation for 245 timed steps. The language modeling test uses 255 teacher-forced steps per prompt. QA scores eight questions per document. [Timing](../native/decode.csv) · [Paired language modeling](../native/quality.csv) · [Unrestricted replay](storage/at1m.json) · [QA scores](../native/qa.csv)

Removing the bonus increased read volume by **4.48 MiB per step** on the briefing prompts. Throughput fell by **1.4%**. It remained **44% above** on demand with the same weights. At the same time, QA recovered two exact answers and lost one. The F1 gain was 0.52 points [−1.35, +2.64] and the PPL change was −0.13% [−1.38, +1.12] relative to +0.15. We resampled the eight documents as units.

Original Qwen4 scored **38/64 and 72.61 F1**. Shared with no bonus scored **37/64 and 70.29**. The paired F1 difference against Original was −2.32 points [−7.30, +4.18]. The same trained weights with on-demand reads scored 72.55. On this workload, a low PPL and a large reduction in reads leave open the possibility of worse answers.

The extra reads changed which parts of the prompt the model actually used. We inspected the final selections at 16 positions, 15 tokens apart, on the same forced continuations. We counted distinct four-token **prompt** pages per request and layer, excluding the new continuation. Shared used **2,522 with the bonus and 2,756 without it** (+9.3%). The mean rose on all eight documents and in 75 of 80 document–layer pairs. Original used 3,778. This [sample of selected pages](../../benchmarks/JOINT.md#revisit-the-residency-bonus) measures coverage. A selected page may carry very little attention.

## Repeated text at 1M

The timing prompts request a briefing based on long reports. After noticing a repeated suffix, we checked the output of every matched run. We counted a response if its last 48 or more tokens repeated exactly with a period between 1 and 32 tokens. The suffix must cover at least four periods. We stop the check before EOS. These counts measure a specific failure mode. They do not establish whether the remaining answers are useful.

| Exact periodic suffix | 32 × 256K | 8 × 1M |
| --- | ---: | ---: |
| Original, on demand | 0/32 | 0/8 |
| Frozen, dense scoring | 0/32 | 0/8 |
| Frozen, resident scoring | 0/32 | 0/8 |
| Independent | 0/32 | 1/8 |
| Relative | 0/32 | 0/8 |
| Shared | 0/32 | 2/8 |
| Shared, no bonus | — | 0/8 |
| Shared, on demand | — | 0/8 |
| Aligned, on demand | — | 0/8 |
| Aligned, no bonus | 0/32 | 0/8 |
| Aligned, +0.075 | 0/32 | 0/8 |

In the 8 × 1M run, two Shared answers ended in cycles of **13** and **8** tokens. A third repeated 29 eight-token spans without triggering the suffix test. Across the eight answers, **201 of 1,992** spans repeated. With the same weights and zero bonus, that count fell to **0 of 1,992**. On-demand selection had no periodic suffix either, but repeated 56 spans.

The problem also appeared under greater memory pressure. At 12 × 1M, Shared with the bonus ended one of 12 responses in a cycle. At 48 × 256K we saw no periodic suffix. These tests cover the first 256 generated tokens. The model can continue a repetitive passage after that window.

We made this check after seeing the outputs. No responses were dropped, regenerated or shortened for timing. The [per-response records](storage/repetition.csv) include the period, the output digest and a second diagnostic that counts duplicate eight-token spans after their first occurrence. [Test code](../../benchmarks/JOINT.md#repeated-output-on-the-timing-prompts)

### Fresh generation on held-out instructions

We also generated up to 1,024 tokens on all eight [test packets](../lookahead/training/manifest.jsonl) with a million-token or longer user prompt. These comprise three government report tasks, three Chinese writing tasks and two sets of multi-document questions. Every run starts with the same IDs and ends at EOS or the length limit. No reference response tokens are fed back. The prompts ask for multiple answers and the reference texts are longer than the limit. We use these samples to screen for repetition, not to assign completion scores.

This check uses **one request at a time** with 77,824 slots, one eighth of the pool at 8 × 1M. We used another RTX 5090 and [mapped host memory](../../benchmarks/JOINT.md#check-repetition-on-other-long-prompts) for the backing pages. The same GPU code selects and evicts pages. Requests do not compete for cache slots as they would in a live batch. We exclude these runs from all performance numbers.

The cycle test checks **anywhere** in a response, including repetition that ends before EOS. The duplicate fraction counts eight-token spans after their first occurrence in each response, divided by all eight-token spans. We also show the highest single-response fraction. Overlapping spans count. The same phrase can legitimately occur more than once. [Per-prompt results](storage/fluency.csv)

![Eight prompts, five models or read policies. Shared with the bonus repeats a long passage on the second report prompt and stops early on the first QA prompt.](../../figures/joint/repetition.png)

Each strip spans the answer to a single prompt. Red marks the last token of an eight-token sequence that appeared earlier in that answer. A single mark is widened for visibility. The numbers in the column headers give the bonus scale. [Positions](storage/repeat-positions.csv)

A short-cycle detector alone misses real repetition. On one government report, **256 of 1,017** eight-token spans repeated with +0.15. The longest verbatim repeat was 92 tokens, with the two copies starting 266 tokens apart. On that same document the longest repeat was 11 tokens without the bonus and eight for Original. Another +0.15 answer stopped after 356 tokens in the middle of a QA response. Removing the bonus brought the measured repetition rate close to Original on these eight inputs. This small check cannot establish equal task performance.

On that second report prompt, the original selector missed **1,059 pages per decode step**. Shared missed **6.5** with the bonus and **226** without it. Aligned with the bonus missed **354** and its longest repeat was eight tokens. We counted the requests after prefill, across ten layers, over 1,023 steps for each answer. These counts come from the mapped store. The generated tokens also change, so we cannot tell whether narrowing the selected history caused the repetition or whether repeating tokens led the model back to the same pages.

| Model | Tokens | At cap | Cycle anywhere | Duplicate 8-grams | Worst row |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, on demand | 8,192 | 8/8 | 0/8 | 0.28% | 0.88% |
| Frozen, +0.15 | 8,192 | 8/8 | 0/8 | 0.07% | 0.20% |
| Relative, +0.15 | 8,192 | 8/8 | 0/8 | 0.18% | 1.08% |
| Independent, +0.15 | 8,192 | 8/8 | 0/8 | 0.29% | 1.38% |
| Shared, +0.15 | 7,524 | 7/8 | 0/8 | 3.64% | 25.17% |
| Shared, no bonus | 8,192 | 8/8 | 0/8 | 0.33% | 1.08% |
| Shared, on demand | 8,192 | 8/8 | 0/8 | 0.21% | 0.59% |
| Aligned, +0.15 | 8,192 | 8/8 | 0/8 | 0.23% | 1.08% |
| Aligned, no bonus | 8,192 | 8/8 | 0/8 | 0.34% | 1.18% |

### Did the model finish the briefings?

We repeated the briefing task with the same GPU page planner and an 85 GiB mapped host store. We kept the eight groups of reports, trimmed the end of each group by 3,584 tokens and left room for **4,096 tokens per answer**. The same eight requests run concurrently. The prompt length is 1,044,480 tokens. The check covers the entire answer before EOS or the cap, including any cycle that ends before the final sentence. These runs test generation only. [Reproduce](../../benchmarks/JOINT.md#finish-the-briefings-at-a-million-tokens)

![At 8 × 1M the Shared model often gets stuck, even on demand. Aligned without a bonus finishes seven of eight answers.](../../figures/joint/briefings.png)

The strips show generated length. Each 32-token segment darkens toward red as more tokens end a repeated eight-token sequence. The last segment can be shorter. The summary uses all eight-token spans, weighted by their count in each answer. [Exact positions](storage/mapped-brief-positions.csv)

| Model | Reached EOS | Cycle anywhere | Duplicate 8-grams | Worst row | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, on demand | 8/8 | 0/8 | 4.3% | 16.7% | 16,302 |
| Frozen | 6/8 | 0/8 | 4.5% | 9.3% | 19,836 |
| Shared | 6/8 | 1/8 | 35.4% | 94.6% | 16,641 |
| Shared, on demand | 4/8 | 0/8 | 32.2% | 91.4% | 24,771 |
| Shared, no bonus | 4/8 | 2/8 | 48.3% | 95.5% | 25,182 |
| Aligned | 5/8 | 0/8 | 15.0% | 39.1% | 21,661 |
| Aligned, no bonus | 7/8 | 0/8 | 3.3% | 9.1% | 19,792 |

We also checked the form of each response. The prompt asks for a 500-word briefing. We counted a draft when it summarized findings about at least two distinct issues in connected prose. A plan alone, an inventory without findings or a claim that no reports were supplied did not qualify. We reviewed all 56 outputs in digest order without model or row labels. For long outputs we inspected the beginning, middle and end, opening other passages to resolve ambiguous cases. We counted a draft even if the model later repeated itself or started over. The same evaluator designed the experiment. This is a qualitative check. It does not establish factual accuracy or full coverage. Word counts use whitespace, including any preamble. Longest repeat is the maximum number of consecutive tokens reproduced verbatim within any one answer. A repeated heading or instruction can also increase that count. [Per-answer judgments](storage/mapped-briefings.csv)

| Model | Draft present | Median words | Longest repeat | Other responses |
| --- | ---: | ---: | ---: | ---: |
| Original, on demand | 8/8 | 1311 | 104 | — |
| Frozen | 8/8 | 1545 | 49 | — |
| Shared | 3/8 | 1104.5 | 3836 | no substantive briefing (3), plan only (1), repetition (1) |
| Shared, no bonus | 4/8 | 2246.5 | 3912 | repetition (4) |
| Shared, on demand | 4/8 | 1939 | 3541 | missing material (1), repetition (2), no substantive briefing (1) |
| Aligned | 8/8 | 1577.5 | 1154 | — |
| Aligned, no bonus | 8/8 | 1804.5 | 66 | — |

**The 256-token check gave false reassurance.** Without the bonus, Shared produced four drafts in eight requests. Four other answers degenerated into repetition, including numbered lists whose changing item numbers escaped the short-cycle check. Restoring on-demand access to all pages still gave only four drafts with those weights. The read restriction alone cannot explain these failures.

Aligned uses the same native index and GPU code. We [changed its training](TRAINING.md), including the page-selection objective, gradient routing and training duration. With +0.15 it produced eight drafts but repeated a passage of 1,154 tokens. The short-cycle detector missed it. Removing the bonus reduced the longest repeat to **66 tokens**. Original reached 104. Both produced eight drafts.

Only seven Aligned answers without the bonus reached EOS. One used all 4,096 tokens. Its median response was also longer than Original's, and both exceeded the 500-word request. The sample is too small to rule out regressions. We exclude Shared from the recommended generation settings even where it had the highest throughput.

### Does lower read pressure change the answers?

Here we use the same 85 GiB mapped store for Original and both variants. Each group shares inputs, context length, GPU slot count and target tokens. Misses measure pages absent from the GPU pool during the language-modeling test. They are logical counts. The 95% intervals resample whole prompts. We did not complete every combination at 256K before the NVMe queue became available again. The [physical comparison](README.md#language-modeling) uses a new evaluation of each model on the SSD. [Mapped PPL](storage/mapped/quality.csv) · [Mapped QA](storage/mapped/qa.csv)

| Batch | Mapped pages | PPL | Δ PPL [95% CI] | Misses/step | History | Core 32 | QA exact | QA F1 | Δ F1 [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 256K | Original, on demand | 5.218 | — | 17,293.5 | — | — | 110/256 | 66.14 | — |
| 32 × 256K | Shared, no bonus | 5.060 | −3.04% [−4.03, −2.07] | 5,817.2 | 80.6% | 88.6% | 127/256 | 70.22 | +4.09 [+1.44, +6.96] |
| 32 × 256K | Aligned, +0.15 | 5.129 | −1.71% [−2.26, −1.21] | 5,148.5 | 93.6% | 97.9% | 126/256 | 69.27 | +3.13 [+0.25, +6.06] |
| 8 × 1M | Original, on demand | 5.736 | — | 4,486.7 | — | — | 37/64 | 73.58 | — |
| 8 × 1M | Shared, no bonus | 5.607 | −2.26% [−3.86, −0.53] | 1,045.6 | 72.2% | 81.7% | 36/64 | 69.09 | −4.49 [−12.32, +3.34] |
| 8 × 1M | Aligned, +0.15 | 5.650 | −1.51% [−2.63, −0.29] | 1,032.1 | 90.1% | 95.9% | 35/64 | 72.73 | −0.84 [−6.01, +4.49] |
| 8 × 1M | Aligned, no bonus | 5.658 | −1.36% [−2.43, −0.42] | 3,743.5 | 92.0% | 97.2% | 37/64 | 74.62 | +1.04 [−4.56, +6.94] |

**At 8 × 1M**, Aligned without a bonus matched Original on exact answers (37/64). It gained three and lost three. The F1 difference was +1.04 points [−4.56, +6.94]. The PPL difference was −1.36% [−2.43, −0.42]. Shared without a bonus had the lower PPL of the two trained models but failed four briefings. We give more weight to the generation and task results.

Removing the bonus on Aligned raised misses per step from 1,032 to 3,744 on the fixed continuation and from 2,383 to 5,985 on QA. Original had 4,487 and 7,964. At 1M the model still has to fetch most of the pages that an on-demand run would miss. The potential advantage is **when** the reads start. These page counts cannot establish the speed of that schedule on a physical device.

### Longer answers on the eight held-out instructions

We extended the 1,024-token test to **8,192 tokens or EOS** for four systems. The eight input lengths range from 1,007,878 to 1,023,339 tokens. Each request runs alone with 77,824 GPU slots and a 15 GiB mapped host store. These are separate from the concurrent briefing prompts and the physical NVMe measurements. [Per-prompt results](storage/deepfluency.csv)

| Model | Tokens | At cap | Cycle anywhere | Duplicate 8-grams | Worst row |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, on demand | 32,364 | 0/8 | 0/8 | 0.53% | 1.33% |
| Frozen, +0.15 | 32,330 | 0/8 | 0/8 | 0.50% | 0.97% |
| Shared, no bonus | 37,180 | 1/8 | 0/8 | 4.42% | 31.11% |
| Aligned, no bonus | 32,161 | 0/8 | 0/8 | 0.43% | 0.75% |

No system entered a short exact cycle. Shared still repeated a **469-token passage** in a report answer, and another report answer hit the cap. Original, Frozen and Aligned reached EOS on all eight. The table gives the longest verbatim repeat within a single answer for each domain.

| Longest repeat, tokens | Reports | Chinese writing | Multi-document QA |
| --- | ---: | ---: | ---: |
| Original, on demand | 16 | 30 | 12 |
| Frozen | 14 | 18 | 18 |
| Shared, no bonus | 469 | 29 | 14 |
| Aligned, no bonus | 14 | 13 | 10 |

Two inputs each contained 66 questions. We read the eight responses in digest order with model and reference labels hidden. We recorded one explicit answer span per numbered item before scoring. We included qualifiers, ignored formatting and kept the model's answer even when its evidence disagreed. All 528 items had an identifiable answer. [Offsets and scores](storage/deep-qa.csv) · [Method](../../benchmarks/JOINT.md#check-repetition-on-other-long-prompts)

| Model | Short answers | Exact | F1 | Exact, first | Exact, second |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, on demand | 132/132 | 92/132 | 80.89 | 48/66 | 44/66 |
| Frozen | 132/132 | 93/132 | 81.08 | 49/66 | 44/66 |
| Shared, no bonus | 132/132 | 87/132 | 77.51 | 47/66 | 40/66 |
| Aligned, no bonus | 132/132 | 97/132 | 84.35 | 53/66 | 44/66 |

Aligned answered five more questions exactly than Original. The entire difference came from the first input. These are two assembled documents with shared context within each, so we treat the scores as descriptive. We evaluated answer text only. We did not score the supporting citations.

### Full answers on physical NVMe

We used the same eight 1,044,480-token inputs, 622,592 GPU slots, chunks of 8,192 tokens and greedy decoding. We hid the model names and row IDs for each paired draft review. Within each pair of runs we read the outputs in digest order. The first pair was Original and Aligned without a bonus. The second compared Aligned on demand with Aligned at +0.075. The third compared Frozen at +0.15 with the unmodified native indexer at zero bonus. The fourth compared the initial and final Online checkpoints. The fifth compared Response with Recovery. The sixth compared Distill with Replay. The last three pairs used +0.15. [Per-answer records](storage/briefings.csv) · [Original](storage/briefbase.json) · [Aligned](storage/briefalignedzero.json)

![Repeated eight-token windows across eight long answers on physical NVMe.](../../figures/joint/long-generation.png)

Each strip spans one answer before EOS or the limit. Dark red marks a repeated run of eight-token windows. [Window positions](storage/brief-positions.csv)

| Model | Reached EOS | Cycle anywhere | Duplicate 8-grams | Worst row | Tokens | Wall time, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, on demand | 8/8 | 0/8 | 4.1% | 16.7% | 14,625 | 1,214.5 |
| Frozen | 5/8 | 0/8 | 6.6% | 13.7% | 23,351 | 1,198.3 |
| Native, untrained | 8/8 | 0/8 | 0.8% | 2.2% | 16,770 | 1,201.3 |
| Aligned, on demand | 3/8 | 0/8 | 9.9% | 23.8% | 23,923 | 1,220.7 |
| Aligned, no bonus | 6/8 | 1/8 | 12.2% | 48.0% | 20,483 | 1,205.4 |
| Aligned, +0.075 | 7/8 | 0/8 | 4.6% | 11.5% | 21,407 | 1,192.9 |
| Native, +0.15 | 8/8 | 0/8 | 0.1% | 0.5% | 13,370 | 1,185.8 |
| Online, +0.15 | 6/8 | 0/8 | 2.9% | 18.1% | 18,446 | 1,214.0 |
| Response, +0.15 | 7/8 | 0/8 | 3.1% | 9.7% | 17,146 | 1,225.1 |
| Recovery, +0.15 | 6/8 | 0/8 | 0.7% | 1.7% | 17,675 | 1,226.8 |
| Distill, +0.15 | 8/8 | 0/8 | 1.8% | 5.4% | 15,815 | 1,214.6 |
| Replay, +0.15 | 7/8 | 0/8 | 4.8% | 15.7% | 14,811 | 1,218.2 |

| Model | Draft present | Median words | Longest repeat | Other responses |
| --- | ---: | ---: | ---: | ---: |
| Original, on demand | 8/8 | 1260 | 33 | — |
| Frozen | 6/8 | 1916.5 | 141 | inventory only (1), repetition (1) |
| Native, untrained | 8/8 | 1386 | 17 | — |
| Aligned, no bonus | 8/8 | 1416.5 | 1896 | — |
| Aligned, on demand | 8/8 | 2452.5 | 567 | — |
| Aligned, +0.075 | 8/8 | 1566.5 | 114 | — |
| Native, +0.15 | 8/8 | 1095 | 11 | — |
| Online, +0.15 | 8/8 | 1145.5 | 31 | — |
| Response, +0.15 | 8/8 | 1306 | 75 | — |
| Recovery, +0.15 | 8/8 | 1240.5 | 22 | — |
| Distill, +0.15 | 8/8 | 1310.5 | 28 | — |
| Replay, +0.15 | 8/8 | 984.5 | 57 | — |

All eight Aligned responses without a bonus began a substantive draft, yet only six reached EOS. In the third, a 19-token cycle began at offset **2,181** and continued to the 4,096-token cap. That one answer contains 1,964 of the 2,482 repeated eight-token windows. A second draft ran out of space without a short cycle. Original reached EOS eight times. Both exceeded the requested 500 words on the median response.

[Unrestricted reads at L](storage/briefademand.json) did not reliably finish the task either. Only three of eight Aligned responses stopped before the cap. One kept adding headings with essentially the same disclaimer. Another copied 567 tokens from an earlier draft when writing the final answer. The latter illustrates why a verbatim repeat and a continuous loop are separate measurements.

With the [smaller +0.075 bonus](storage/briefflow.json), seven stopped. There was no short cycle. The capped answer reused a 114-token passage from its earlier draft. The last answer briefly repeated a list of topics and recovered. Even a response with substantial content can miss the requested length, repeat itself or leave a draft unfinished. These are single generations. Variation across fresh runs precludes a causal ranking from the eight prompts alone.

The clearest failure in [Frozen](storage/brieffrozen.json) evaded the short-cycle detector. One answer kept numbering the same eight topics. Items **22 through 428** repeated the same sequence with different ordinals. Another response listed source material without writing the requested briefing. The third capped response contained a draft. Only five of eight reached EOS.

For this check we stripped the increasing ordinals and looked for exact cycles of 1–32 item texts over at least four periods and eight consecutive items. [Per-answer list counts](storage/numbered.csv) complement the token-level checks. A zero in either test is insufficient to establish coherence.

The [untrained native indexer](storage/briefuntuned.json) used the original model twice, at L−3 and L, without a residency bonus. All eight responses contained a draft and stopped naturally. Its longest repeated span was 17 tokens. One response included planning before the draft. This control changes the forecast and the bonus together relative to Frozen. It shows that Qwen4 can make useful early reads with its own weights on these requests. It cannot tell us whether training helps at an identical bonus.

With the same +0.15 bonus, the [unmodified indexer](storage/briefinitial.json) produced eight drafts and eight natural stops. The [trained model](storage/briefonline.json) also produced eight drafts, but only six ended naturally. Neither run triggered the exact cycle test.

We found three problems in the Online answers (prompts numbered from one). Prompt 5 reached the limit at the start of a recommendations table. Prompt 8 listed 100 topics, restarted with 50 more and drafted a memo, then ran out of space near the start of its final answer. Prompt 1 reached EOS but repeatedly presented the same two subjects under different headings. Its duplicate 8-gram rate was 18.1%. We count drafts separately from usable final answers. A single greedy trajectory per prompt cannot establish how often these failures occur.

[Response](storage/briefresponse.json) and [Recovery](storage/briefrecovery.json) each produced eight drafts. Response stopped seven times. On prompt 6 it covered housing, child abuse and military justice in sections 4–6, then returned to the same subjects in sections 13–15 and hit the limit. Recovery stopped six times. Prompt 5 ended mid-sentence after dozens of sections. Prompt 8 made a 100-item list, repeated labels and wrote a draft, then ran out of space while starting a final version. Neither model triggered the exact short-cycle test. We retained both as training controls.

[Distill](storage/briefdistill.json) finished all eight drafts. Its longest response, on prompt 7, used 3,703 tokens for eleven reports and a conclusion. On prompt 8 the model wrote a 100-item outline, much of it speculative, before it produced a briefing. It ended naturally after 2,815 tokens. The draft was coherent, but the extra planning and frequent overshoot of the 500-word request limit its usefulness. The unmodified Native control had fewer repeated 8-grams at the same bonus.

[Replay](storage/briefreplay.json) stopped on seven prompts. On prompt 8 it wrote a draft, repeatedly tried to assign the same two findings to the right agency and ran into the cap during its fact check. That one response repeated 15.7% of its 8-grams. Neither model triggered the short-cycle or numbered-list detector. Those checks miss restatements in changing words.

### What if the model receives the same history?

We chose the third response from the physical Aligned run **because it failed**. That selection matters when interpreting the results. All three configurations receive exactly the same 1,044,480-token prompt, then the same recorded tokens through regular decode. We also replay the other seven requests, including EOS padding, so that every system sees the same background traffic pattern of token IDs. The systems can select different pages as they execute. Only the third response is free to continue. [Protocol](../../benchmarks/JOINT.md#continue-a-fixed-failure-history) · [Per-run evidence](storage/prefix/continuations.csv)

We cut the recording at 1,800 tokens, **381 tokens before the cycle**, and again at 2,200. The second cut includes the first instance of the 19-token unit but no full repeat. We did one fresh NVMe run per condition and reversed the model order at the second cut. We kept the 4,096-token total limit, 622,592 GPU slots and zero bonus. We used no repetition penalty or early stop for loops.

![All three systems avoid the exact cycle after the shorter prefix. Both Aligned runs repeat the 19-token unit 99 times after the longer prefix.](../../figures/joint/matched-history.png)

Each strip begins at token 1,800. Hatching shows the extra 400 fixed tokens in the second test. Color shows what fraction of tokens in each [32-token segment](storage/prefix/windows.csv) end an eight-token sequence already seen in the **free continuation**. The last column counts full new occurrences of the 19-token unit. We reviewed the five distinct continuations in digest order with model labels hidden.

At **1,800**, all three systems matched the next 78 recorded tokens and diverged from the failure at the same offset. Each wrote a different partial draft. All used the remaining 2,296 tokens without reaching EOS. Even the original Aligned configuration did not retrace its first run. The two replays of each system used the same first 1,800 tokens. Within that common history, whether the top prediction matched the recorded token changed at 61 of 1,799 positions for Original, 58 for Aligned on demand and 53 for Aligned L−3. We cannot assume bitwise repeatability.

At **2,200**, every system repeated the phrase at least once. Original broke away after 21 tokens, then fell into a changing list of similarly phrased headings. The two Aligned runs produced **identical continuations for all 1,896 tokens**, including 99 full additional copies. Switching to unrestricted reads did not break this loop. None of the three systems reached EOS at this cut either.

The longer replay also lets us compare predictions **before** the systems can diverge. Each cell reports mean negative log probability in nats followed by the number of top-1 matches to the recorded tokens. The last column measures the first instance of the phrase that later repeated. The source tokens came from Aligned with early reads, so agreement with this one failed trajectory is not a language-quality benchmark. [Scores by interval](storage/prefix/forcing.csv)

| System | 1–1,799 | 1,800–2,180 | 2,181–2,199 |
| --- | ---: | ---: | ---: |
| Original, on demand | 0.175 · 1731/1799 | 0.154 · 371/381 | 0.065 · 19/19 |
| Aligned, on demand | 0.176 · 1723/1799 | 0.147 · 370/381 | 0.043 · 19/19 |
| Aligned, L−3 | 0.170 · 1745/1799 | 0.140 · 375/381 | 0.051 · 19/19 |

All three systems chose every token of the first 19-token unit as their top prediction under the recorded history. **Entering the loop and escaping it are different questions.** On this input, the base model was susceptible, and both Aligned runs stayed in the exact cycle for longer. Early reads were unnecessary for that persistence. These two cuts from one selected failure cannot identify which change first put the answer on that trajectory or how often it happens.

### Reducing the cost of a free page choice

We fixed Aligned at zero bonus for the main evaluation. For the speed follow-up we first replayed the [16 development windows](../lookahead/calibration/rows.jsonl) with Original and the Frozen heads. These are the same four document types, eight examples at each context length, ten layers per example. The replay uses the L−3 estimate and the previous token's query in equal parts. Each request gets an equal share of 622,592 slots at 1M or 917,504 at 256K across ten layers. We initialize the cache from 512 earlier positions and measure the last 245 steps of a 256-step continuation. [Window and layer records](storage/forecast.csv) · [Replay](../../benchmarks/JOINT.md#screen-read-policies-offline)

* **Plain**, **mild** and **bonus** apply residency bonuses of 0, 0.075 and 0.15 to the forecast score.
* **Smooth** averages the new forecast with its previous smoothed value in rotated FP8 query space. The first step uses the unsmoothed forecast. The same three bonuses apply.
* **Read16** and **read32** keep the 16 or 32 best new pages in the top 512 per request and layer. If fewer new pages appear, all remain eligible. Resident pages fill the other places. Ties at the boundary can increase the count.

The table estimates missing pages per request and layer, the corresponding volume for the full batch, and original attention still available after the read. Peak is the largest single count across all rows, layers and measured steps. Worst Δ is the largest drop in historical coverage on any of the eight documents relative to plain. Coverage uses fixed teacher tokens. This screen measures neither answer quality nor real SSD time. In live decoding the cache is shared across requests.

| Preselection | Misses/row/layer | 8 rows, MiB/step | Peak | History % | Core % | Worst Δ history, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plain | 76.5 | 23.91 | 421 | 91.13 | 94.74 | 0.00 |
| mild | 45.5 | 14.23 | 385 | 88.55 | 93.15 | -3.81 |
| bonus | 28.3 | 8.85 | 338 | 85.54 | 91.07 | -8.58 |
| smooth | 42.1 | 13.14 | 299 | 87.20 | 91.49 | -5.74 |
| smooth-mild | 23.9 | 7.46 | 228 | 84.10 | 89.25 | -9.38 |
| smooth-bonus | 14.7 | 4.59 | 188 | 80.97 | 86.72 | -14.39 |
| read16 | 15.8 | 4.94 | 78 | 81.10 | 87.11 | -11.90 |
| read32 | 30.5 | 9.54 | 142 | 85.58 | 90.73 | -7.07 |

| Preselection | Misses/row/layer | 32 rows, MiB/step | Peak | History % | Core % | Worst Δ history, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plain | 81.6 | 102.02 | 408 | 92.77 | 96.83 | 0.00 |
| mild | 51.4 | 64.28 | 403 | 91.27 | 96.13 | -2.75 |
| bonus | 33.6 | 42.02 | 379 | 89.41 | 95.11 | -6.51 |
| smooth | 44.6 | 55.75 | 328 | 89.50 | 94.43 | -7.22 |
| smooth-mild | 27.2 | 34.01 | 283 | 87.61 | 93.28 | -11.07 |
| smooth-bonus | 17.8 | 22.23 | 243 | 85.62 | 91.91 | -15.35 |
| read16 | 15.8 | 19.81 | 28 | 84.17 | 90.90 | -21.20 |
| read32 | 30.1 | 37.58 | 60 | 87.51 | 93.40 | -15.19 |

We advanced **+0.075** to the physical Aligned test. In the Frozen replay, it saved 40.5% of 1M reads and 37.0% at 256K. The cost in historical coverage was 2.58 and 1.50 percentage points respectively. Smoothing alone saved slightly more at 1M, lost 3.93 points and required another query buffer. The 16-page limit reached 4.94 MiB per step but gave up 10.03 points overall at 1M and 21.20 on the worst 256K document.

We kept the Aligned weights, pool sizes, final selection and GPU kernels unchanged. Throughput and reads are measured on the physical SSD in the 245-step briefing benchmark. PPL and the two retention measures use forced continuations. The QA scores use separate HotpotQA prompts. Each pair uses the same inputs.

| Batch | Bonus | Decode tok/s | Δ speed | MiB/step | PPL | History | Core 32 | QA exact | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 256K | 0 | 771 | — | 90.23 | 5.117 | 94.7% | 98.5% | 125/256 | 68.55 |
|  | 0.075 | 979 | +27.0% | 63.48 | 5.123 | 94.2% | 98.3% | 129/256 | 70.21 |
| 8 × 1M | 0 | 427 | — | 26.27 | 5.705 | 92.1% | 97.3% | 38/64 | 73.57 |
|  | 0.075 | 497 | +16.4% | 16.20 | 5.664 | 91.2% | 96.7% | 35/64 | 71.60 |

At **8 × 1M**, the smaller bonus saved 38.4% of decode reads and raised throughput from 427 to **497 tok/s**. PPL improved even as exact QA answers fell from 38 to 35. At **32 × 256K**, reads fell 29.6%, throughput rose from 771 to **979 tok/s**, and exact answers increased from 125 to 129.

We paired the answers and losses against zero bonus by input document. The 1M F1 change was −1.97 points [−5.00, +1.03] and the 256K change was +1.66 [−1.51, +4.85]. The respective PPL changes were −0.72% [−1.23, −0.10] and +0.11% [−0.30, +0.51]. These intervals describe variation across the prompts we have. The disagreement between 1M task accuracy and PPL is one reason to check long generation directly.

The physical 4,096-token briefings above improved from six to seven natural stops. No short cycle appeared at +0.075. One capped answer and the long verbatim spans still matter. We did not search other bonuses on these prompts.

### Can the original model start reading early?

Yes. **Native** uses the unmodified Qwen4 residual mixer and index projection three layers early. It needs no predictor file or trained update. At attention, it uses the same weights to choose among the available pages. It keeps the same merge with the previous query as Aligned. Native uses a zero bonus here. See [how to run the control](../../benchmarks/JOINT.md#concurrent-decode).

On the same eight 1M inputs, Native reached **441 tok/s** against **331** with on-demand reads (+33.4%). Both runs use the original model. The difference includes the early selection, its impact on traffic and how much of the read can overlap with computation. It cannot be attributed to overlap alone. Both stopped naturally on every request in the separate physical briefing check.

### LongBench and 8,192-token controls

We ran Native with no bonus and Aligned at +0.075 with the same 15 GiB mapped host store as the [mapped Original control](longbench/mapped-original.csv). We used a single request and 917,504 GPU slots on LongBench. We counted every answer, including invalid outputs. The second row for each system isolates inputs larger than the GPU pool. The third excludes two question strings found in the larger corpus. These are quality checks. Their timings do not enter the speed results. [Native](longbench/untuned/matched.csv) · [Aligned](longbench/flow/matched.csv)

| Reference | Model | Questions | Reference correct | Model correct | Gained | Lost | Δ pp [95% CI] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Native, untrained | All | 268/503 | 265/503 | 22 | 25 | −0.60 [−3.38, +1.99] |
| Original | Native, untrained | Over pool | 38/73 | 42/73 | 7 | 3 | +5.48 [−2.74, +13.70] |
| Original | Native, untrained | Excluding question matches | 267/501 | 264/501 | 22 | 25 | −0.60 [−3.39, +2.00] |
| Original | Aligned, +0.075 | All | 268/503 | 265/503 | 16 | 19 | −0.60 [−2.98, +1.79] |
| Original | Aligned, +0.075 | Over pool | 38/73 | 37/73 | 2 | 3 | −1.37 [−6.85, +4.11] |
| Original | Aligned, +0.075 | Excluding question matches | 267/501 | 264/501 | 16 | 19 | −0.60 [−2.99, +1.60] |

We repeated the eight held-out prompts with the same 77,824 slots and greedy 8,192-token limit as above. We extracted the 66 answers in each of two QA prompts per model in digest order with references and model labels hidden. [Generation checks](storage/deepfluency-control.csv) · [QA spans](storage/deep-qa-control.csv)

| Model | Tokens | At cap | Cycle anywhere | Duplicate 8-grams | Worst row |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aligned, +0.075 | 33,607 | 0/8 | 0/8 | 0.44% | 0.93% |
| Native, untrained | 32,010 | 0/8 | 0/8 | 0.30% | 0.63% |

| Model | Short answers | Exact | F1 | Exact, first | Exact, second |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aligned, +0.075 | 132/132 | 93/132 | 84.33 | 50/66 | 43/66 |
| Native, untrained | 132/132 | 98/132 | 82.96 | 49/66 | 49/66 |

Both follow-ups answered **265 of 503** LongBench questions correctly. They changed different answers. On the 73 prompts that exceeded the pool, Native gained seven correct answers and lost three relative to Original. Aligned at +0.075 gained two and lost three. The intervals in this subset are wide.

In the 8,192-token check, both models finished all eight responses with all 27 report headings, 99 Chinese entries and 132 short answers present. Native had more exact answers than Aligned. Aligned had higher token F1. We counted the designated short answer even when a later explanation contradicted it. The questions come from only two contexts. This check measures a different kind of generation from the simultaneous physical briefings.

## Can the N-gram table leave host memory?

The full table contains 160,003,584 rows of 128 FP8 values. It occupies **20,480,458,752 bytes (19.07 GiB)**. The optional [lookup path](../../scripts/ssd_embedding.py) streams all 128 shards to the SSD once per process. It leaves only shape metadata for the table on the host. The GPU requests the rows on Qwen4’s existing embedding stream and shares the NVMe queue with KV. No host table cache is required.

For this checkpoint, a token addresses eight bigram rows and eight trigram rows. The [device code](../../src/mflashkv_qwen4_local.cu) submits one 4 KiB request per row during decode. That is 2 KiB of FP8 values and 64 KiB of requested data per token, or **2 MiB per full 32-way step**. These are expected logical requests, assuming no padding. They are separate from KV misses in the timing files. At 32 × 64K, a full prefill at that rate requests 128 GiB just for embeddings.

During prefill, many input tokens reuse the same rows. The released SSD option reads each unique row once per prefill chunk and scatters the values back into the original order. The captured decode graph still reads the full, fixed-size ID array. The plain SSD run shows the cost without prefill deduplication.

| Input batch | Table | Pinned GiB | RSS GiB | Peak RSS GiB | Prefill + setup | Decode tok/s | Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 16K | [Host](../native/decode/nghost.memory.jsonl) | 20.07 | 24.32 | 28.89 | 30.0 s | 2,289 | — |
| 32 × 16K | [SSD](../native/decode/ngssd.memory.jsonl) | 1.00 | 5.25 | 9.81 | 40.6 s | 2,220 | −3.0% |
| 32 × 16K | [SSD, unique rows](../native/decode/ngunique.memory.jsonl) | 1.00 | 5.27 | 9.82 | 36.2 s | 2,227 | −2.7% |
| 32 × 64K | [Host](../native/decode/nghost.memory.jsonl) | 20.07 | 24.39 | 28.89 | 113.6 s | 2,232 | — |
| 32 × 64K | [SSD](../native/decode/ngssd.memory.jsonl) | 1.00 | 5.32 | 9.81 | 154.9 s | 2,168 | −2.8% |
| 32 × 64K | [SSD, unique rows](../native/decode/ngunique.memory.jsonl) | 1.00 | 5.34 | 9.82 | 138.7 s | 2,175 | −2.5% |
| 32 × 256K | [SSD, unique rows](../native/decode/ngu256.memory.jsonl) | 1.00 | 5.64 | 9.83 | 580.9 s | 1,971 | −2.7% |

The placement runs use the original +0.15 bonus, a 3.5 GiB GPU KV pool, the same inputs and the same shared weights. Memory was sampled after each batch. Pinned counts live PyTorch pinned allocations. RSS includes resident mappings, and peak RSS is cumulative from process start. Neither measures the whole machine. Timings exclude loading the model and writing the table initially.

Moving the table freed **19.07 GiB of pinned host memory**. At 32 × 64K, reading unique rows during prefill saved 16.3 seconds compared with reading every row, leaving prefill and setup 25.1 seconds slower than the host table. Decode fell from 2,232 to 2,175 tok/s. At 32 × 16K the same trade saved 4.4 seconds of prefill relative to the plain SSD option, with a 2.7% decode cost relative to the host.

At 32 × 256K the baseline is the [earlier run with the table in host memory](../native/decode/jz256.json) on the same prompts and weights. Prefill and setup rose from 478.2 to 580.9 seconds (+21.5%). Decode went from 2,026 to 1,971 tok/s (−2.7%). We did not collect a pinned-memory sample for the earlier run. We would keep the host table for latency-sensitive workloads and use SSD placement when memory is scarce. Each timing is a single run.

The [row test](storage/ngproof.json) compared 337,331 lookups, including 131,072 IDs with deliberate repeats, against the base weights. All 43,178,368 BF16 values matched bit for bit. The joint updates leave all embedding rows frozen.

We also [checked every lookup inside the model](storage/verified-rows.json) on 32 × 16K and 32 × 64K, including 255 decode steps. All **42,204,160** returned rows were identical to the corresponding table entries. This verifies lookup values. We could not reproduce any complete 256-token response across the separate timing runs, including the repeat with the same host table. The [per-request comparisons](storage/placement.csv) show how long each pair agreed. [Earlier 8 × 32K comparison](../lookahead/README.md#optional-n-gram-offload) · [Run the paired placement test](../../benchmarks/JOINT.md#put-the-n-gram-table-on-the-ssd)
