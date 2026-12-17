# Qwen4 trained with the deployed page selector

[Weights](#use-the-checkpoint) · [Training method](#joint-training-on-generated-answers) · [Reproduce](../../training/joint/README.md#train-on-generated-answers) · [Earlier experiments](README.md)

**We selected Distill.** We trained 31.5 million existing parameters in Qwen4’s attention input mixers and native indexer. The teacher could search the full history. The student had to use the KV pages available after one early read. We used trajectories generated with this constraint, including 30 training prompts over one million tokens. The resulting model needs no extra prediction head.

On one RTX 5090 with about 80 GiB of active KV, decode reached **1,221 tok/s at 32 × 256K** and **538 tok/s at 8 × 1M**. These are **2.14×** and **1.63×** the respective on-demand rates. Unmodified Qwen4 already reached 1,220 and 525 tok/s with the same prefetch policy. Most of the speedup comes from changing when the GPU asks for data.

Distill finished all eight physical 1M briefings and all eight longer tests with mapped pages. It answered 100 of 132 questions on two of those inputs, up from 95 before training under the same policy. It answered five fewer questions on LongBench v2. Training preserved the system’s speed and improved the two-prompt result. The evidence for a wider quality gain is mixed.

There is a remaining length problem. On 32 separate 256K requests, three Distill drafts hit 4,096 tokens. Native hit the limit once and Original finished all 32. We kept the truncated responses in the [completion results](#did-the-selected-model-finish-at-higher-concurrency).

![Two fixed decode workloads on the same RTX 5090. QA and natural stops use separate answers at 1M.](../../figures/joint/systems.png)

**Original** uses on-demand reads. **Native** reuses the same unmodified Qwen4 weights three layers early. **Frozen** adds a separate trained predictor to the original model. **Aligned** is the [previous jointly trained model](TRAINING.md). **Online** updates ten existing attention mixers and ten index projections on live rollouts. **Response** trains those same weights from the original model on annotated answers. **Recovery** does the same starting from Online. **Distill** and **Replay** start from the original model and learn from the answers it generated while using the early selector. A positive bonus favors pages that are already on the GPU during prefetch. The query at attention always ranks available pages without that bonus.

## Did the model finish?

We ran eight simultaneous 1,044,480-token requests on the **physical SSD**. Each request has a 4,096-token budget for a briefing. All arms use greedy decoding, the same input IDs and 622,592 GPU slots. We counted EOS before the cap and reviewed drafts with model and row labels hidden. We asked for about 500 words. For the three final pairs, we screened the beginning, middle and end of long responses and inspected questionable outputs in more detail. Native at +0.15, Online, Response, Recovery, Distill and Replay share one decode policy. Only the weights changed. [Answer-level checks](storage/briefings.csv) · [Failure cases and fixed histories](READS.md#full-answers-on-physical-nvme)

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

With the same +0.15 bonus, the [unmodified indexer](storage/briefinitial.json) produced eight drafts and eight natural stops. The [trained model](storage/briefonline.json) also produced eight drafts, but only six ended naturally. Neither run triggered the exact cycle test.

We found three problems in the Online answers (prompts numbered from one). Prompt 5 reached the limit at the start of a recommendations table. Prompt 8 listed 100 topics, restarted with 50 more and drafted a memo, then ran out of space near the start of its final answer. Prompt 1 reached EOS but repeatedly presented the same two subjects under different headings. Its duplicate 8-gram rate was 18.1%. We count drafts separately from usable final answers. A single greedy trajectory per prompt cannot establish how often these failures occur.

[Response](storage/briefresponse.json) and [Recovery](storage/briefrecovery.json) each produced eight drafts. Response stopped seven times. On prompt 6 it covered housing, child abuse and military justice in sections 4–6, then returned to the same subjects in sections 13–15 and hit the limit. Recovery stopped six times. Prompt 5 ended mid-sentence after dozens of sections. Prompt 8 made a 100-item list, repeated labels and wrote a draft, then ran out of space while starting a final version. Neither model triggered the exact short-cycle test. We retained both as training controls.

[Distill](storage/briefdistill.json) finished all eight drafts. Its longest response, on prompt 7, used 3,703 tokens for eleven reports and a conclusion. On prompt 8 the model wrote a 100-item outline, much of it speculative, before it produced a briefing. It ended naturally after 2,815 tokens. The draft was coherent, but the extra planning and frequent overshoot of the 500-word request limit its usefulness. The unmodified Native control had fewer repeated 8-grams at the same bonus.

[Replay](storage/briefreplay.json) stopped on seven prompts. On prompt 8 it wrote a draft, repeatedly tried to assign the same two findings to the right agency and ran into the cap during its fact check. That one response repeated 15.7% of its 8-grams. Neither model triggered the short-cycle or numbered-list detector. Those checks miss restatements in changing words.

A second test allowed **8,192 tokens** for each of eight different 1M prompts. It used mapped pages, one request per GPU and 77,824 slots. This tests output quality in the absence of competition from other requests. For the report and Chinese prompts we counted consecutive numbered entries, starting at one, with over 20 characters after the heading number. For QA we counted explicit answer spans. These are structural checks. They do not grade the facts in the reports or the Chinese prose. [Per-prompt counts](storage/deep-coverage.csv) · [Repetition, Online](storage/deepfluency-paired.csv) · [Repetition, Response and Recovery](storage/deepfluency-answers.csv) · [Repetition, Distill and Replay](storage/deepfluency-trajectories.csv)

| System | Report headings | Chinese entries | QA spans | EOS | Cycles | Longest repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, on demand | 27/27 | 99/99 | 132/132 | 8/8 | 0/8 | 30 |
| Frozen, +0.15 | 27/27 | 99/99 | 132/132 | 8/8 | 0/8 | 18 |
| Shared, no bonus | 26/27 | 99/99 | 132/132 | 7/8 | 0/8 | 469 |
| Aligned, no bonus | 27/27 | 99/99 | 132/132 | 8/8 | 0/8 | 14 |
| Aligned, +0.075 | 27/27 | 99/99 | 132/132 | 8/8 | 0/8 | 21 |
| Native, untrained | 27/27 | 99/99 | 132/132 | 8/8 | 0/8 | 20 |
| Native, +0.15 | 27/27 | 99/99 | 132/132 | 8/8 | 0/8 | 32 |
| Response, +0.15 | 27/27 | 99/99 | 131/132 | 8/8 | 0/8 | 20 |
| Recovery, +0.15 | 27/27 | 99/99 | 132/132 | 8/8 | 0/8 | 28 |
| Distill, +0.15 | 27/27 | 99/99 | 129/132 | 8/8 | 0/8 | 31 |
| Replay, +0.15 | 27/27 | 99/99 | 130/132 | 8/8 | 0/8 | 14 |
| Online, +0.15 | 27/27 | 99/99 | 78/132 | 7/8 | 1/8 | 7095 |

Two of the prompts each contain 66 questions. We read the outputs in digest order, marked answer spans with references and checkpoint names hidden, then scored the marked text. These are 132 answers from **two** long contexts. [Answer offsets](storage/deep-qa-paired.csv) · [Response and Recovery offsets](storage/deep-qa-answers.csv) · [Distill and Replay offsets](storage/deep-qa-trajectories.csv) · [Earlier results](READS.md#longer-answers-on-the-eight-held-out-instructions)

![Each column is a question. Online loses the rest of the second prompt at question 13.](../../figures/joint/long-qa.png)

| Model | Short answers | Exact | F1 | Exact, first | Exact, second |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, on demand | 132/132 | 92/132 | 80.89 | 48/66 | 44/66 |
| Frozen | 132/132 | 93/132 | 81.08 | 49/66 | 44/66 |
| Shared, no bonus | 132/132 | 87/132 | 77.51 | 47/66 | 40/66 |
| Aligned, no bonus | 132/132 | 97/132 | 84.35 | 53/66 | 44/66 |
| Aligned, +0.075 | 132/132 | 93/132 | 84.33 | 50/66 | 43/66 |
| Native, untrained | 132/132 | 98/132 | 82.96 | 49/66 | 49/66 |
| Native, +0.15 | 132/132 | 95/132 | 80.79 | 49/66 | 46/66 |
| Online, +0.15 | 78/132 | 58/132 | 48.78 | 47/66 | 11/66 |
| Response, +0.15 | 131/132 | 90/132 | 77.45 | 49/66 | 41/66 |
| Recovery, +0.15 | 132/132 | 96/132 | 81.39 | 50/66 | 46/66 |
| Distill, +0.15 | 129/132 | 100/132 | 85.18 | 53/66 | 47/66 |
| Replay, +0.15 | 130/132 | 97/132 | 84.37 | 52/66 | 45/66 |

**Distill answered 100/132 exactly.** Compared with Original, 11 answers changed from wrong to right and three changed in the other direction. Compared with the same L−3 policy before training, Distill gained nine and lost four. Both new models reached question 66 in each prompt. Distill explicitly withheld answers 35, 37 and 65 in the second prompt. Replay withheld 37 and 65. We counted each abstention as missing and incorrect. This differs from losing the rest of a response to a loop.

We also screened beginnings, middles and ends of the longer report and Chinese responses with labels hidden. We saw no continuing cycle in either model. Distill made at least one clear factual error in a Chinese entry, assigning a person to conflicting armies. Completion and factual correctness are separate.

**Online failed the long-answer check.** It gave 12 clear answers in the second QA prompt. On question 13 it started and rejected several answers, then repeated a 15-token phrase from offset 1,082 until the 8,192-token limit. We marked question 13 and the missing 53 entries incorrect. It scored 11/66 on that prompt. Native +0.15 reached 46/66 and finished. Across both prompts, Native +0.15 reached 95/132 and Online reached 58/132. [Output lengths and cycle counts](storage/deepfluency-paired.csv)

This failure would have been invisible in a 256-step decode measurement. Repeated text can also be cheap to retrieve. We exclude this model from deployment regardless of its throughput.

Response and Recovery both stopped on all eight prompts and covered the requested report and Chinese sections. In Response, one QA entry named a player and two teams without stating the requested team of origin. We left the answer blank and counted it as wrong. Recovery produced all 132 answer spans. It gave 96 exact answers, one more than Native at +0.15, despite the two truncated briefings. Both the prompt format and concurrency changed between the two checks. These results alone cannot isolate the effect of the page store or of competing requests.

### Did the selected model finish at higher concurrency?

After choosing the weights, we generated up to 4,096 tokens on **32 simultaneous 256K prompts** on the physical SSD. We used the same input IDs and pool as the timing run. The first two columns count replies that ended before each threshold in this one run. These prompts also appear in [earlier 2,048-token checks](README.md). [Per-answer counts](storage/finishes.csv)

| 32 × 256K | EOS <2,048 | EOS <4,096 | Token cycles | List cycles | Duplicate 8-grams | Longest repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original, on demand](storage/finish4base.json) | 23/32 | 32/32 | 0/32 | 0/32 | 0.9% | 21 |
| [Native, +0.15](storage/finish4initial.json) | 20/32 | 31/32 | 0/32 | 0/32 | 0.8% | 20 |
| [Distill, +0.15](storage/finish4distill.json) | 22/32 | 29/32 | 0/32 | 0/32 | 0.7% | 22 |

**Three Distill drafts hit the cap.** We checked their headings and excerpts before revealing the model labels. Prompts 16, 17 and 31 stopped in sections 18, 15 and 12, respectively. Each section covered a different subject. All three had fewer than 2% repeated 8-grams. On those same prompts, Original stopped after 1,512, 2,006 and 1,841 tokens. Native hit the cap on prompt 32 in section 24. All four answers ran long without an exact cycle. We counted them as incomplete.

### What happens when one answer is much longer?

A finished request holds its batch position until the last answer ends. This matters in long free generation. In a follow-up analysis of the eight concurrent 1M briefings, we counted tokens actually delivered during decode, excluding the first token from prefill, stop tokens and padding. We divided by all batch positions across all decode steps to get the share delivered. Both early policies use +0.15.

| 8 × 1M | Decode steps | Delivered | Share delivered | Time*, s | Approx. tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original](storage/briefbase.json) | 3,430 | 14,617 | 53.3% | 64.9 | 225 |
| [Native](storage/briefinitial.json) | 2,456 | 13,362 | 68.0% | 34.1 | 391 |
| [Distill](storage/briefdistill.json) | 3,703 | 15,807 | 53.4% | 48.2 | 328 |

\* We subtract recorded prefill and page preparation time from each batch’s wall time. The remainder includes reset and stopping checks. The approximate rates describe these particular answer lengths. They can change sharply when a single answer runs longer. The 32-way completion run contributes no speed result. Use the [fixed window](#capacity-speed-and-concurrent-qa) to compare the speed of the inference engine.

## Task accuracy under a matched policy

We compare **Native at +0.15** with the fixed endpoints of **Online**, **Response**, **Recovery**, **Distill** and **Replay**. All six use the native residual mixer at L−3, the previous token’s index query, a +0.15 bonus and one round of reads. We evaluated each model on all 503 LongBench v2 questions with identical input IDs, one request at a time, 917,504 GPU slots and the same mapped page library. Original uses its ordinary index at L, also with mapped pages. Use the [mapped Original records](longbench/mapped-original.csv) for these comparisons. Its scores differ from the physical run in the [earlier table](README.md#longbench-v2).

| Reference | Model | Questions | Reference correct | Model correct | Gained | Lost | Δ pp [95% CI] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Native, +0.15 | All | 268/503 | 266/503 | 23 | 25 | −0.40 [−2.98, +2.39] |
| Original | Native, +0.15 | Over pool | 38/73 | 38/73 | 6 | 6 | +0.00 [−9.59, +9.59] |
| Original | Native, +0.15 | Excluding question matches | 267/501 | 265/501 | 23 | 25 | −0.40 [−3.19, +2.40] |
| Original | Online, +0.15 | All | 268/503 | 272/503 | 25 | 21 | +0.80 [−1.79, +3.58] |
| Original | Online, +0.15 | Over pool | 38/73 | 40/73 | 4 | 2 | +2.74 [−4.11, +9.59] |
| Original | Online, +0.15 | Excluding question matches | 267/501 | 271/501 | 25 | 21 | +0.80 [−1.80, +3.39] |
| Native, +0.15 | Online, +0.15 | All | 266/503 | 272/503 | 24 | 18 | +1.19 [−1.39, +3.78] |
| Native, +0.15 | Online, +0.15 | Over pool | 38/73 | 40/73 | 6 | 4 | +2.74 [−5.48, +10.96] |
| Native, +0.15 | Online, +0.15 | Excluding question matches | 265/501 | 271/501 | 24 | 18 | +1.20 [−1.40, +3.79] |
| Original | Response, +0.15 | All | 268/503 | 265/503 | 19 | 22 | −0.60 [−3.18, +1.99] |
| Original | Response, +0.15 | Over pool | 38/73 | 40/73 | 4 | 2 | +2.74 [−4.11, +9.59] |
| Original | Response, +0.15 | Excluding question matches | 267/501 | 264/501 | 19 | 22 | −0.60 [−3.19, +2.00] |
| Native, +0.15 | Response, +0.15 | All | 266/503 | 265/503 | 22 | 23 | −0.20 [−2.98, +2.39] |
| Native, +0.15 | Response, +0.15 | Over pool | 38/73 | 40/73 | 7 | 5 | +2.74 [−6.85, +12.33] |
| Native, +0.15 | Response, +0.15 | Excluding question matches | 265/501 | 264/501 | 22 | 23 | −0.20 [−2.79, +2.59] |
| Original | Recovery, +0.15 | All | 268/503 | 261/503 | 22 | 29 | −1.39 [−4.17, +1.39] |
| Original | Recovery, +0.15 | Over pool | 38/73 | 42/73 | 7 | 3 | +5.48 [−2.74, +13.70] |
| Original | Recovery, +0.15 | Excluding question matches | 267/501 | 260/501 | 22 | 29 | −1.40 [−4.19, +1.40] |
| Native, +0.15 | Recovery, +0.15 | All | 266/503 | 261/503 | 19 | 24 | −0.99 [−3.58, +1.59] |
| Native, +0.15 | Recovery, +0.15 | Over pool | 38/73 | 42/73 | 5 | 1 | +5.48 [+0.00, +12.33] |
| Native, +0.15 | Recovery, +0.15 | Excluding question matches | 265/501 | 260/501 | 19 | 24 | −1.00 [−3.59, +1.60] |
| Online, +0.15 | Recovery, +0.15 | All | 272/503 | 261/503 | 22 | 33 | −2.19 [−4.97, +0.60] |
| Online, +0.15 | Recovery, +0.15 | Over pool | 40/73 | 42/73 | 4 | 2 | +2.74 [−4.11, +9.59] |
| Online, +0.15 | Recovery, +0.15 | Excluding question matches | 271/501 | 260/501 | 22 | 33 | −2.20 [−5.19, +0.80] |
| Original | Distill, +0.15 | All | 268/503 | 261/503 | 14 | 21 | −1.39 [−3.58, +0.80] |
| Original | Distill, +0.15 | Over pool | 38/73 | 39/73 | 4 | 3 | +1.37 [−5.48, +8.22] |
| Original | Distill, +0.15 | Excluding question matches | 267/501 | 260/501 | 14 | 21 | −1.40 [−3.79, +1.00] |
| Native, +0.15 | Distill, +0.15 | All | 266/503 | 261/503 | 18 | 23 | −0.99 [−3.58, +1.59] |
| Native, +0.15 | Distill, +0.15 | Over pool | 38/73 | 39/73 | 6 | 5 | +1.37 [−8.22, +9.59] |
| Native, +0.15 | Distill, +0.15 | Excluding question matches | 265/501 | 260/501 | 18 | 23 | −1.00 [−3.59, +1.60] |
| Original | Replay, +0.15 | All | 268/503 | 263/503 | 16 | 21 | −0.99 [−3.38, +1.39] |
| Original | Replay, +0.15 | Over pool | 38/73 | 42/73 | 4 | 0 | +5.48 [+1.37, +10.96] |
| Original | Replay, +0.15 | Excluding question matches | 267/501 | 262/501 | 16 | 21 | −1.00 [−3.39, +1.40] |
| Native, +0.15 | Replay, +0.15 | All | 266/503 | 263/503 | 28 | 31 | −0.60 [−3.58, +2.39] |
| Native, +0.15 | Replay, +0.15 | Over pool | 38/73 | 42/73 | 10 | 6 | +5.48 [−5.48, +16.44] |
| Native, +0.15 | Replay, +0.15 | Excluding question matches | 265/501 | 262/501 | 28 | 31 | −0.60 [−3.59, +2.40] |
| Distill, +0.15 | Replay, +0.15 | All | 261/503 | 263/503 | 26 | 24 | +0.40 [−2.39, +3.18] |
| Distill, +0.15 | Replay, +0.15 | Over pool | 39/73 | 42/73 | 6 | 3 | +4.11 [−4.11, +12.33] |
| Distill, +0.15 | Replay, +0.15 | Excluding question matches | 260/501 | 262/501 | 26 | 24 | +0.40 [−2.40, +3.19] |

“Over pool” isolates 73 prompts whose KV history and answer reservation exceed the GPU pool. Thirty-three have truncated inputs. The last slice excludes two question strings found in the larger collection for the original heads. We resample questions in pairs for the 95% intervals. Each comparison has one greedy run per input. [Original vs step 0](longbench/initial/paired.csv) · [Original vs step 384](longbench/online/paired.csv) · [Online contrasts](longbench/online/matched.csv) · [Response](longbench/response/matched.csv) · [Recovery](longbench/recovery/matched.csv) · [Distill](longbench/distill/matched.csv) · [Replay](longbench/replay/matched.csv)

Distill lost seven correct answers against Original (**−1.39 percentage points**) and five against Native with the same prefetch policy (**−0.99 points**). It gained one on the 73 over-pool questions against either model. In the full set, 43 Distill responses and 37 Original responses could not be parsed as choices. All counted as wrong. These intervals leave room for a real decline.

Replay scored two more than Distill overall and three more over the pool. We kept Distill because Replay failed to finish one physical 1M answer. Online scored 272/503 and still looped at 1M. Short multiple-choice evaluations alone would have favored a different model.

### Did short-prompt instruction following change?

[IFEval](../../benchmarks/JOINT.md#ifeval) runs entirely in GPU memory with the ordinary sparse index. It isolates the impact of the new weights on 541 short prompts. We kept prompt order, the 2,048-token limit and the physical GPU fixed. The strict score requires every instruction in a prompt to pass. The last three columns compare strict prompt scores against the original model with the same FP8 projections. [Paired differences](instructions/pairs.csv)

| IFEval | Strict | Loose | At cap | Gained | Lost | Δ strict, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original, BF16 linear](instructions/original.jsonl) | 425/541 | 456/541 | 10 | 31 | 42 | −2.03 [−5.18, +1.11] |
| [Original, FP8 linear](instructions/linear.jsonl) | 436/541 | 460/541 | 8 | 0 | 0 | — |
| [Online](instructions/online.jsonl) | 426/541 | 449/541 | 14 | 26 | 36 | −1.85 [−4.62, +0.92] |
| [Response](instructions/response.jsonl) | 432/541 | 456/541 | 10 | 30 | 34 | −0.74 [−3.70, +2.03] |
| [Recovery](instructions/recovery.jsonl) | 440/541 | 461/541 | 9 | 35 | 31 | +0.74 [−2.22, +3.70] |
| [Distill](instructions/distill.jsonl) | 433/541 | 456/541 | 10 | 33 | 36 | −0.55 [−3.51, +2.40] |
| [Replay](instructions/replay.jsonl) | 428/541 | 452/541 | 9 | 29 | 37 | −1.48 [−4.44, +1.48] |

Against the FP8 control, Distill passed 33 previously failed prompts and lost 36, a net change of **−0.55 percentage points**. Six prompts reached the output limit in both runs. Distill hit the cap on four others and finished two that the control did not. The intervals cover zero for every update. The highest score among these updates came from Recovery, which had already truncated two of its eight physical 1M briefings. We did not use IFEval to choose the checkpoint.

### Can Distill finish multi-turn tasks?

On [100 coding issues and 200 tool-use episodes](../agents/README.md), Distill passed 63 issues and 131 episodes. Original passed 69 and 132. The difference on coding issues came from attempts that ended without a patch. Distill repeated a long passage in two coding sessions and recovered in one. The model generated each action and saw its result before deciding what to do next. These trials used the same CUDA selection code with a mapped page store. We also replayed one real input per coding session for 64 sessions on physical NVMe. That timing covers the model call only. The [reproduction guide](../../benchmarks/AGENT-EVAL.md) describes the test subsets and sandbox.

## Capacity, speed and concurrent QA

We used the same 32 GB RTX 5090 for all physical storage measurements. The expert weights are NVFP4 with Marlin, and 71 ordinary projections use FP8. The 32-way tests start with 262,144 tokens per request and a 3.5 GiB GPU KV pool. The eight-way tests start with 1,048,064 and a 2.375 GiB pool. Both hold about **80 GiB of active KV**. The GPU issues and polls the NVMe queue through MFlashKV. This driver uses a 4 MiB host DMA buffer and no persistent host KV cache.

| Batch | System | Decode tok/s | vs on demand | MiB/step | QA exact | QA F1 | PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 256K | Original | 570 | — | 112.92 | 116/256 | 67.04 | 5.216 |
|  | Frozen | 1,267 | +122.4% | 41.19 | 115/256 | 67.61 | 5.222 |
|  | Native, +0.15 | 1,220 | +114.2% | 44.44 | 120/256 | 67.53 | 5.202 |
|  | Aligned, no bonus | 771 | +35.3% | 90.23 | 125/256 | 68.55 | 5.117 |
|  | Aligned, +0.075 | 979 | +71.8% | 63.48 | 129/256 | 70.21 | 5.123 |
|  | Online, +0.15 | 1,146 | +101.1% | 49.36 | 116/256 | 67.23 | 5.196 |
|  | Distill, +0.15 | 1,221 | +114.2% | 44.44 | 110/256 | 66.38 | 5.203 |
| 8 × 1M | Original | 331 | — | 30.79 | 38/64 | 72.61 | 5.736 |
|  | Frozen | 548 | +65.7% | 11.36 | 38/64 | 73.68 | 5.730 |
|  | Native, +0.15 | 525 | +58.7% | 12.87 | 37/64 | 71.76 | 5.773 |
|  | Aligned, no bonus | 427 | +29.2% | 26.27 | 38/64 | 73.57 | 5.705 |
|  | Aligned, +0.075 | 497 | +50.4% | 16.20 | 35/64 | 71.60 | 5.664 |
|  | Online, +0.15 | 518 | +56.7% | 13.76 | 36/64 | 71.71 | 5.754 |
|  | Distill, +0.15 | 538 | +62.8% | 11.57 | 36/64 | 72.17 | 5.777 |

Decode counts delivered tokens over 245 synchronized steps after warmup. Read volume is the sum across all requests and ten sparse attention layers per step. QA is a separate generation run with eight questions per document and a limit of 256 tokens. PPL uses the same 255 target tokens per document across models. The table combines separate experiments with the same declared policy. [Decode](../native/decode.csv) · [QA](../native/qa.csv) · [Losses and selected pages](../native/quality.csv)

| Batch | System | Δ F1, pp [95% CI] | Δ PPL [95% CI] | History mass | Core 32 |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 × 256K | Original | — | — | — | — |
|  | Frozen | +0.57 [−2.54, +3.38] | +0.13% [−0.42, +0.67] | 94.2% | 98.0% |
|  | Native, +0.15 | +0.50 [−2.80, +3.61] | −0.27% [−0.68, +0.15] | 94.2% | 98.0% |
|  | Aligned, no bonus | +1.51 [−1.74, +4.55] | −1.89% [−2.33, −1.44] | 94.7% | 98.5% |
|  | Aligned, +0.075 | +3.17 [+0.57, +6.04] | −1.78% [−2.29, −1.26] | 94.2% | 98.3% |
|  | Online, +0.15 | +0.20 [−3.27, +3.40] | −0.39% [−0.85, +0.10] | 94.4% | 98.2% |
|  | Distill, +0.15 | −0.66 [−3.21, +1.64] | −0.24% [−0.72, +0.24] | 94.2% | 98.0% |
| 8 × 1M | Original | — | — | — | — |
|  | Frozen | +1.07 [−0.93, +3.82] | −0.10% [−0.96, +0.93] | 91.5% | 96.4% |
|  | Native, +0.15 | −0.85 [−3.59, +2.67] | +0.65% [−0.36, +1.58] | 91.1% | 96.0% |
|  | Aligned, no bonus | +0.96 [−2.29, +5.04] | −0.53% [−1.76, +0.77] | 92.1% | 97.3% |
|  | Aligned, +0.075 | −1.01 [−4.73, +2.76] | −1.25% [−2.15, −0.27] | 91.2% | 96.7% |
|  | Online, +0.15 | −0.90 [−3.48, +2.48] | +0.33% [−0.53, +1.22] | 91.6% | 96.6% |
|  | Distill, +0.15 | −0.44 [−1.70, +0.64] | +0.72% [+0.31, +1.22] | 91.1% | 96.2% |

The intervals use paired resampling by document against Original. There are eight independent prompts at 1M. History mass and top-32 recall use the original model’s attention at matched positions. Our choice gives priority to generated answers and task performance.

### What did the weight updates change?

We fixed the early selection policy at +0.15, prompt IDs, GPU slot count, arithmetic and timing window. Base uses unmodified Qwen4 with the same L−3 selector.

| Batch | Model | Base tok/s | Trained tok/s | Δ speed | Base MiB/step | Trained MiB/step | Δ reads |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 256K | Online | 1,220 | 1,146 | −6.1% | 44.44 | 49.36 | +11.1% |
| 32 × 256K | Distill | 1,220 | 1,221 | +0.0% | 44.44 | 44.44 | +0.0% |
| 8 × 1M | Online | 525 | 518 | −1.3% | 12.87 | 13.76 | +7.0% |
| 8 × 1M | Distill | 525 | 538 | +2.5% | 12.87 | 11.57 | −10.0% |
| 48 × 256K | Online | 817 | 750 | −8.2% | 129.93 | 144.76 | +11.4% |
| 48 × 256K | Distill | 817 | 785 | −3.9% | 129.93 | 136.26 | +4.9% |
| 12 × 1M | Online | 581 | 560 | −3.6% | 25.05 | 27.40 | +9.3% |
| 12 × 1M | Distill | 581 | 570 | −1.9% | 25.05 | 26.42 | +5.5% |

At about 80 GiB of KV, Distill changed throughput by less than 3% relative to unmodified Qwen4 with the same early reads. At 8 × 1M it read **11.57 MiB per step**, down from 12.87. We saw **+2.5%** in decode speed. Smaller transfers help only when their duration affects the next attention operation.

Each cell is one fixed-window measurement. Rates at 120 GiB also depend on how many pages still fit on the GPU. At 48 × 256K, the pool holds 956 pages per request and layer on average, compared with 2,867 at 32 × 256K. The selector requests up to 512 historical pages per layer on each step. The two batch sizes use different report packets, so this comparison cannot isolate the effect of the pool.

### Distill on one GPU

| Input batch | Active KV, GiB | GPU pool, GiB | MiB/step | Decode tok/s | Per request | Prefill + setup | Batch time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 256K | 80.00 | 3.50 | 44.44 | **1,221** | 38.1 | 479 s | 486 s |
| 8 × 1M | 79.96 | 2.38 | 11.57 | **538** | 67.3 | 1,170 s | 1,174 s |
| 56 × 256K | 140.00 | 1.25 | 234.56 | **581** | 10.4 | 1,177 s | 1,202 s |
| 48 × 256K | 120.00 | 1.75 | 136.26 | **785** | 16.4 | 770 s | 785 s |
| 12 × 1M | 119.94 | 1.25 | 26.42 | **570** | 47.5 | 2,783 s | 2,789 s |

Batch times include prefill and page preparation for 256 generated tokens per request. Only the decode columns omit prefill. Active KV counts the full 10 KiB history per input token. The GPU pool excludes model weights, compressed keys and workspaces.

The [56-way run](../../benchmarks/JOINT.md#run-56-requests-at-256k) uses a 1.25 GiB GPU pool, 4,096-token chunks and the [160 GiB build](../native/checks/cap160.json). This is a capacity and decode test. We did not repeat the long-answer evaluation at this batch size.

### Smaller batches

| Batch | Active GiB | GPU only | Aligned | Native +0.15 | MiB/step | Online | MiB/step | Distill | MiB/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 4K | 0.039 | 126 | 123 | 124 | 0.000 | 125 | 0.000 | 124 | 0.000 |
| 4 × 4K | 0.156 | 451 | 444 | 449 | 0.000 | 447 | 0.000 | 449 | 0.000 |
| 32 × 4K | 1.250 | 2,166 | 2,286 | 2,304 | 0.000 | 2,307 | 0.000 | 2,301 | 0.000 |
| 96 × 4K | 3.750 | 3,911 | 4,744 | 4,743 | 3.384 | 4,751 | 3.897 | 4,743 | 3.432 |
| 128 × 4K | 5.000 | — | 2,387 | 4,657 | 35.355 | 4,433 | 39.558 | 4,620 | 35.516 |
| 1 × 16K | 0.156 | 126 | 124 | 124 | 0.000 | 124 | 0.000 | 124 | 0.000 |
| 4 × 16K | 0.625 | 450 | 443 | 446 | 0.000 | 445 | 0.000 | 447 | 0.000 |
| 32 × 16K | 5.000 | 2,186 | 2,240 | 2,298 | 4.217 | 2,291 | 4.658 | 2,302 | 4.263 |
| 8 × 64K | 5.000 | 821 | 789 | 799 | 2.104 | 794 | 2.201 | 799 | 2.054 |

The smaller-batch rates use identical input IDs wherever both runs fit. Each read column belongs to the model immediately to its left. Aligned uses no bonus. Native, Online and the selected model use +0.15. The dash marks a GPU-only capacity cutoff before timing. The [earlier small-batch measurements](README.md#smaller-inputs-and-batches) include Shared and Frozen.

### One more GiB for the GPU pool

We repeated the 4K sweep with a 4.5 GiB GPU KV pool, up from 3.5 GiB. Each run used the same 128 report prompts, in the same order, taking the first N for each batch size. We kept the same prefill chunks, arithmetic, CUDA Graph batch sizes and +0.15 policy. [Reproduce](../../benchmarks/JOINT.md#how-much-does-the-gpu-pool-change-throughput)

| Batch | Pool GiB | Native tok/s | MiB/step | Distill tok/s | MiB/step | Distill prefill + setup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 4K | 3.5 | 124 | 0.000 | 124 | 0.000 | 1.5 s |
|  | 4.5 | 125 | 0.000 | 124 | 0.000 | 1.5 s |
| 4 × 4K | 3.5 | 449 | 0.000 | 449 | 0.000 | 1.2 s |
|  | 4.5 | 446 | 0.000 | 448 | 0.000 | 1.3 s |
| 32 × 4K | 3.5 | 2,304 | 0.000 | 2,301 | 0.000 | 9.9 s |
|  | 4.5 | 2,308 | 0.000 | 2,295 | 0.000 | 9.9 s |
| 96 × 4K | 3.5 | 4,743 | 3.384 | 4,743 | 3.432 | 29.9 s |
|  | 4.5 | 4,776 | 0.000 | 4,793 | 0.000 | 29.9 s |
| 128 × 4K | 3.5 | 4,657 | 35.355 | 4,620 | 35.516 | 39.4 s |
|  | 4.5 | 5,373 | 6.785 | 5,375 | 6.744 | 39.9 s |

At 128 requests the input history alone occupies 5 GiB. The extra GiB changed Distill’s measured decode rate by **+16.3%** and reads per step by −81.0%. The GPU-only 4K run reserved 453,376 token slots with its own 128-request graph set. This batch needed 565,248 including output and padding. The cutoff applies to that configuration.

These are short-input throughput tests. At small batch sizes the whole KV history fits on the GPU. Zero reads in those rows provide no evidence of I/O overlap.

### How much time does issuing reads early save?

We replayed **Native +0.15 at 32 × 256K** on the physical queue. Both builds select pages at L−3. The [late control](../../benchmarks/late-read.patch) delays only submission until L. They use identical input and continuation token IDs. For each run we profiled 40 steps and timed a separate 155 steps after profiling stopped.

| Submission | Read MiB/step | Read time, ms | Overlap | Exposed, ms | Timed MiB/step | Timed step, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| At L | 17.60 | 7.78 | 0.0% | 7.78 | 17.08 | 25.19 |
| At L−3 | 17.60 | 7.96 | 69.9% | 2.40 | 17.09 | 19.59 |

Early submission changed the mean step by **−22.2%**. Timed read volume changed by +0.1%. Overlap measures the fraction of the read interval, including GPU polling, that coincides with other kernels. It measures a single forced-continuation workload. The decode table above measures free generation. [Early trace](../native/overlap/traceinitialearly.csv.gz) · [Late trace](../native/overlap/traceinitiallate.csv.gz) · [Reproduce](../../benchmarks/JOINT.md#kernel-and-io-checks)

## Joint training on the deployed decoder

> [!WARNING]
> **Historical Online training had a replay error.** When an entire request fit in the GPU pool, decoding kept the new KV pages on the GPU. Offline training read those pages from the mapped store, where they could be stale or unwritten. Attention mass, value targets and gradients could therefore be wrong. This affects the interpretation of **Online** and its continuation **Recovery**. **Distill** and **Replay** start separately from the original model and do not use this readback path.
>
> In the [training log](training/online-measurements.jsonl), `prefix // 4 + 64 <= 77824 // 10` holds for 194 of 384 training packets (6,687 sampled positions) and 33 of 72 development records (1,188 positions). This identifies exposure. It does not show which gradients changed. The released [observer](../../benchmarks/quality.py) requires completed pages to be written back. The measurements below describe the original checkpoints, not a retraining with this fix.
>
> We checked the fix on one RTX 5090 with a mapped store and the live training observer. We forced 255 decode steps per synthetic prompt and saved each completed four-token GPU tail before reuse. Without writeback, 630 of 630 page comparisons differed at 4K. With the fix, all 1,890 pages matched across 4K, 8K and 32K prompts (63 pages per layer, ten layers per prompt). These checks cover page contents, not the effect of retraining.

We restarted from the pinned NVFP4 base. We updated two existing matrices in each of Qwen4’s ten sparse attention layers. This variant, **Online**, trains **31,457,280 values** and adds **zero parameters**.

| Parameter | Trainable values | Effect |
| --- | ---: | --- |
| Attention input mixer, up projection | 20,971,520 | Gates the four residual streams going into attention, affecting Q, K, V and the output gate |
| Native index projection, query rows | 10,485,760 | Ranks pages for prefetch and attention |

The mixer and index query run at L−3 and L during decode. The other 30 attention mixers, all MoE mixers, experts, attention projections, index key rows and output weights stay fixed. The 65 MiB file includes the 128 unchanged key rows per layer because Qwen4 packs index queries and keys together.

1. **Generate with the deployed policy.** Prefill the complete prompt in chunks of 8,192 tokens. At L−3 use the target layer’s mixer on the earlier residual, then its index projection. Average that estimate and the previous token’s real query after rotation. Rank pages with a +0.15 residency bonus. The current query at L chooses again from available pages without a second read.
2. **Record the actual state.** Supply 64 recorded tokens and feed back the model’s greedy tokens for the rest of the rollout, stopping at EOS or 255 decode calls. Keep the weights fixed for that continuation. Sample every seventh step starting at step one. Exclude the final four steps so that the last page is complete. Keep the normalized residual streams, mixed inputs, previous and current queries, both page lists and compressed keys.
3. **Learn what the resident pages can deliver.** On that same trajectory, scan the full compressed index at L as a training control. Compare gated attention outputs on the resident selection against the original mixer using the full-index selection. Reconstruct FP8 K and V from the backing store and mask the unfinished tail, subject to the limitation above. This gives the backbone a gradient from the **content retrieved**, in addition to the page-ranking loss.

The [trainer](../../training/joint/online.py) minimizes four terms, averaged over ten layers. The forecast matches the current query’s relative scores across its 512 full-index pages and the 512 pages used in the live step. The lists may overlap. Another score loss anchors the late query to the original projections. Both use [the same centered loss](../../training/train.py) with equal weight for uniform coverage and attention mass. We exclude the page being formed. The other two terms measure mean squared change relative to the teacher’s energy for the late mixed state and gated attention output. The output term carries a weight of 0.1.

Gradients pass through the two uses of the mixer and index projection. They stop at the observed streams, previous query, teacher, KV history, selected page IDs and sampled tokens. This is a local joint update. The [earlier joint runs](TRAINING.md) propagated gradients through all 40 layers on captured windows. Here the entire model runs for each rollout, so changes in earlier layers can affect subsequent states even though their gradient paths are separate.

**Where training still differs from serving.** Each rollout uses one request with 77,824 GPU page slots, one eighth of the 8 × 1M pool. There is no eviction pressure from other requests. The test build maps host memory in place of NVMe. It trains the access policy without reproducing SSD timing. The reference scan and observation buffers are absent from the performance runs.

### Training evidence

We reused 384 distinct packets from the [training split](../lookahead/training/manifest.jsonl). We kept document continuations and assistant content, excluded reasoning targets and skipped final prefill chunks of one to eight tokens. In two windows the first input token is the separator just before the answer. All scored labels are inside the annotated span. The 54,148,992 prefix tokens include 77 prompts of at least 245,760 tokens and 20 of at least 900,000. We used one AdamW update per packet, 16 steps of warmup to 8 × 10⁻⁶ for the index and 4 × 10⁻⁶ for the mixer, cosine decay to one tenth of each rate, zero weight decay and gradient clipping at 1.0. [Checkpoint hashes](training/online-checkpoints.csv) · [Changed values](training/online-updates.json)

The 384 training rollouts took **95,400 decode steps**, including 70,824 steps fed the model’s own tokens. We replayed 13,476 positions across all ten layers, including 720 positions from the 20 longest prompts. The prefixes provide context and carry no gradient. The run took 2 h 3 min on one RTX 5090 including three development sweeps, excluding model startup.

The table omits aggregate reconstruction metrics that include affected requests. The 1M packets exceeded the pool and wrote back completed pages. PPL and miss counts come directly from decoding.

| Update | Dev packets | PPL | History | Core 32 | Misses/step | Forecast loss | Value error | Replay cosine |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | All | 2.5656 | — | — | 89.7 | — | — | 0.999912 |
| 0 | 1M | 4.1084 | 86.4% | 92.4% | 295.7 | 0.12339 | 0.00744 | 0.999909 |
| 192 | All | 2.5688 | — | — | 99.4 | — | — | 0.999913 |
| 192 | 1M | 4.0979 | 87.1% | 93.1% | 327.9 | 0.11649 | 0.00664 | 0.999910 |
| 384 | All | 2.5719 | — | — | 102.0 | — | — | 0.999914 |
| 384 | 1M | 4.1153 | 87.3% | 93.3% | 337.6 | 0.11591 | 0.00676 | 0.999910 |

The 1M development slice has four prompts. From step 0 to 384, the forecast loss fell by 6.1% and the gated output error fell by 9.1%. The selector retained slightly more of the model’s own attention while requesting 14.2% more missing pages. PPL changed by +0.17%. These measurements use the mapped store. See the concurrent [physical measurements](#capacity-speed-and-concurrent-qa) for throughput.

Each development window counts once. PPL uses the exponential of mean token loss. History mass and top-32 recall use the current model’s unrestricted choice on the **same state**. The [physical quality comparison](README.md) instead holds the original reference fixed. Different retrieval scores alone cannot establish a change in task ability.

## Joint training on answer boundaries

The [Online update](#joint-training-on-the-deployed-decoder) improved the local prefetch objective, yet two of the eight 1M briefings hit the limit. Its loss only measured intermediate activations, and the teacher-forced portion started inside a response. It never scored the quality of the next word at a true end of turn.

We trained two models on **the same 448 responses**. **Response** starts from the pinned NVFP4 model. **Recovery** starts from Online. Both train the same 31,457,280 existing values as Online. The ten attention input mixers learn from the model’s next-token loss under restricted page access. The ten shared index projections learn to rank useful pages before the attention layer runs. The deployment graph stays unchanged.

### What receives a gradient?

1. We replay a 256-position continuation of the original teacher’s prefix. At each step a hard L−3 forecast, combined with the previous real query, determines what can enter the cache. A new index query at L ranks the available pages. The student attends to the resulting FP8 history and the causal tail. No gradient passes through page IDs, the prefix or the cached recurrent states.
2. The student minimizes KL from the full-index teacher plus 0.5 times the cross-entropy on annotated answers. Gradients travel back through the intervening decoder layers to the input mixer up projections in the ten sparse attention layers. This lets the model learn how to use what arrived. The other mixer weights, attention projections, embeddings, experts and output head remain frozen.
3. A separate loss trains the shared index query rows. It compares the fused forecast’s relative scores on teacher pages and proposed pages and aligns the early query direction with the teacher. Its weight is 0.1. We stop that gradient at the mixed input. This keeps the objective for the mixer tied to language. Each layer’s 128 index key rows remain byte-identical to the original.

The [training plan](training/response-plan.jsonl) has 224 answer starts and 224 endings. The first group masks up to three prompt positions for page alignment. The second scores the final 255 content tokens and the recorded end-of-turn marker. The total is **114,333 labels** across seven tasks, with 86,322,016 prefix tokens. Of 448 prefixes, 148 reach 245,760 tokens and 27 exceed one million. All 21,001 source IDs come from the audited training split. In Recovery, 77 packets also appeared during Online training at different offsets. The two task questions with text matches elsewhere in the corpus occur in neither training plan.

Both fits use the [same hard cache simulation](../../training/joint/replay.py) and the same teacher captures. Each step updates one packet. We used AdamW without weight decay, gradient clipping at 1, 16 steps of warmup and cosine decay to 10% of the peak rates. The index peak was 8 × 10⁻⁶ and the mixer peak was 4 × 10⁻⁶. We fixed step 448 for both models before task evaluation. The halfway weights are retained for reproducibility.

Each model used six RTX 5090s. Three other cards streamed prefix states from the same frozen teacher. The two fits ran concurrently in 49 minutes, excluding capture of the 24 development prefixes. We checked that both trainers consumed the same 448 packets in the same order before discarding each training snapshot. All 20 tensors changed in each run. After BF16 rounding, 14,000,391 values in Response and 16,801,785 in Recovery differ from the original.

| Model | Step | Slice | PPL | KL | History | Core 32 | Cold pages |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| response | 0 | All | 2.5822 | 0.0206 | 92.9% | 97.2% | 26.31 |
| response | 0 | 1M | 4.0473 | 0.0306 | 86.0% | 92.1% | 29.48 |
| response | 224 | All | 2.5755 | 0.0200 | 93.1% | 97.4% | 27.39 |
| response | 224 | 1M | 4.0470 | 0.0295 | 86.4% | 92.7% | 30.90 |
| response | 448 | All | 2.5693 | 0.0202 | 93.1% | 97.4% | 27.47 |
| response | 448 | 1M | 4.0369 | 0.0294 | 86.4% | 92.8% | 30.95 |
| recovery | 0 | All | 2.5698 | 0.0191 | 93.3% | 97.5% | 29.16 |
| recovery | 0 | 1M | 4.0658 | 0.0294 | 86.9% | 93.0% | 33.63 |
| recovery | 224 | All | 2.5787 | 0.0195 | 93.3% | 97.5% | 28.41 |
| recovery | 224 | 1M | 4.0614 | 0.0293 | 86.7% | 93.0% | 32.20 |
| recovery | 448 | All | 2.5719 | 0.0202 | 93.3% | 97.5% | 28.39 |
| recovery | 448 | 1M | 4.0483 | 0.0274 | 86.7% | 93.0% | 32.20 |

The table uses 24 development windows, including four at 1M. Cold pages count missing proposed pages per sparse layer and position. History and core recall use teacher attention. The simulator divides the GPU pool into equal per-request, per-layer shares. The actual runtime shares one pool and uses different GEMM kernels. These numbers describe the training windows only. We measured speed, quality and stopping separately from token zero.

[Reproduce](../../training/joint/README.md#train-on-answer-boundaries) · [Response log](training/response-measurements.jsonl) · [Recovery log](training/recovery-measurements.jsonl) · [Updated tensors](training/response-updates.json) · [Teacher fingerprints](training/response-teacher.jsonl)

## Joint training on generated answers

The annotated answers show the model what people wrote. They rarely contain the plans, corrections or long enumerations we saw when Qwen4 wrote its own replies. We changed the text on which we train and doubled the continuation window to 512 positions. We kept the L−3 forecast, the cache policy, the trainable tensors and the serving code fixed.

### What the model saw

We selected **160 prompts** from the audited training split, with 19,792 distinct source IDs and 63,818,915 prompt tokens. They ask for multi-report summaries, Chinese reference entries and answers with citations. Thirty-four prompts exceed one million tokens. We discarded the annotated answer and let unmodified Qwen4 generate from the prompt using its own early indexer, the previous query and a +0.15 residency bonus. Each run used mapped pages and 77,824 GPU slots. We capped each greedy completion at 8,192 tokens.

| Prompt tokens | Sampled | Turn end | Kept | Kept tokens | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 60,000–245,759 | 72 | 72 | 61 | 52,533 | 58,928 |
| 245,760–899,999 | 54 | 54 | 54 | 134,141 | 134,141 |
| 900,000–1,048,576 | 34 | 30 | 30 | 126,719 | 159,487 |
| All | 160 | 156 | 145 | 313,393 | 352,556 |

We applied the filters in order. We excluded 4 without the expected turn-ending token, 7 shorter than 512 tokens, 4 with more than 5% duplicate 8-grams. The short-cycle test requires at least four repeats spanning 48 tokens or more with a period up to 32. These checks measure form. The model’s answers may still contain factual errors. [All 160 decisions](training/trajectories.jsonl)

The [final plan](training/trajectory-plan.jsonl) includes 68 report prompts, 44 Chinese prompts and 33 QA prompts. We use one window per answer. In 32 windows the last target is the turn-ending token. We alternate between 57 starts and 56 interior windows when the end does not align to a four-token page. Masking prompt labels leaves **74,157 token targets**. The 59,050,712 prefix tokens receive no gradient.

### Two objectives on the same windows

**Distill** minimizes KL from the original teacher’s next-token distribution. The teacher can search the entire history with the native sparse index. The student has only the pages available after replaying its early fetches. **Replay** adds 0.5 times the cross-entropy on the generated tokens, including the turn ending where present. Both use the same 0.1-weighted prefetch loss and the same optimizer as [Response](#joint-training-on-answer-boundaries). The teacher observes the generated history in both cases.

Both start from the pinned NVFP4 checkpoint. We fixed the final step at one pass through the 145 accepted windows. Two six-GPU trainers shared the snapshots from three teacher GPUs. The concurrent fits took about 30 minutes, excluding trajectory collection and development capture. After BF16 rounding, 10,998,413 values in Distill and 11,116,772 in Replay changed from the original. The index key rows stayed identical.

| Model | Step | Slice | PPL | KL | History | Core 32 | Cold pages |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| distill | 0 | All | 2.5733 | 0.0206 | 92.9% | 97.2% | 26.28 |
| distill | 0 | 1M | 4.0481 | 0.0321 | 85.9% | 92.0% | 29.45 |
| distill | 145 | All | 2.5740 | 0.0209 | 93.0% | 97.3% | 26.85 |
| distill | 145 | 1M | 4.0589 | 0.0289 | 86.3% | 92.6% | 30.79 |
| replay | 0 | All | 2.5733 | 0.0206 | 92.9% | 97.2% | 26.28 |
| replay | 0 | 1M | 4.0481 | 0.0321 | 85.9% | 92.0% | 29.45 |
| replay | 145 | All | 2.5781 | 0.0199 | 93.0% | 97.4% | 26.88 |
| replay | 145 | 1M | 4.0621 | 0.0288 | 86.3% | 92.6% | 30.80 |

We recaptured the same 24 development windows as Response. The step-zero metrics matched exactly across Distill and Replay. Against the earlier Response capture, the largest absolute difference in a window’s initial NLL was 0.0272 nats per token. Compare each endpoint with its own starting point. The training simulator warms each layer from 512 prior page decisions and divides the cache into equal shares. It does not reproduce competition for GPU slots across requests or propagate gradients through a million-token prefix. Free generation on the physical queue tests those effects separately.

[Reproduce](../../training/joint/README.md#train-on-generated-answers) · [Distill log](training/distill-measurements.jsonl) · [Replay log](training/replay-measurements.jsonl) · [Tensor changes](training/trajectory-updates.json) · [Teacher fingerprints](training/trajectory-teacher.jsonl)

## Standalone model check

We reconstructed both complete models and compared all **124,267 tensors** against the unmodified shards or the corresponding update. The models retain the original tensor names, shapes and dtypes. Each of the ten index key slices stayed unchanged. We compared all 20 tensors saved at step 0 with the pinned base, byte for byte. The Native +0.15 control therefore needs no new weights.

For each model, we first compared two fresh loads on the same GPU. One loaded the original with the update and the other loaded the complete export. Distill ran on GPU 2 and Online on GPU 3. Both used the [16 fixed 128K prompts](../../training/native/README.md#recreate-the-development-comparison) in four-request GPU-only batches. The first Online load ran out of memory at a static fraction of 0.94 during prefill. We used 0.92 for the first four successful loads and the repeats and kept the chunk size at 8,192. This change applies only to the export check. We compared 4,080 next-token losses per pair.

To reproduce, use the development command with `--mode hbm --fraction .92` and omit `--early-index`. Load the original base with `--adaptation /work/distill.safetensors`, then load the standalone export without `--adaptation`. Use distinct result files.

| Model | Update PPL | Export PPL | Identical losses | Max absolute Δ NLL, nats |
| --- | ---: | ---: | ---: | ---: |
| [Online](export/online.json) | [5.16663](export/loadonline.json) | [5.23931](export/standonline.json) | 1 | 4.679015 |
| [Distill](export/distill.json) | [5.18688](export/loaddistill.json) | [5.22727](export/standdistill.json) | 1 | 4.661264 |

We repeated both loads on the same prompts and at the same static fraction. Two repeats used the original GPU and two used another RTX 5090. The IDs below give the first and second card for each pair.

| Model | Loader | GPU IDs | First PPL | Repeat PPL | Change | Mean absolute Δ NLL, nats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | Update | 3, 10 | 5.16663 | [5.19329](export/againloadonline.json) | +0.52% | 0.158 |
| Online | Export | 3, 3 | 5.23931 | [5.23364](export/againstandonline.json) | -0.11% | 0.149 |
| Distill | Update | 2, 2 | 5.18688 | [5.22449](export/againloaddistill.json) | +0.73% | 0.140 |
| Distill | Export | 2, 9 | 5.22727 | [5.20949](export/againstanddistill.json) | -0.34% | 0.147 |

For Distill, the first export scored 0.78% higher PPL than the first update. Repeating the update on the same card changed PPL by 0.73%. In the second pair the export scored 0.29% lower. For Online, export PPL was 1.41% and 0.78% higher in the two pairs. In the first comparison the mean absolute per-token difference was 0.145 nats for Distill and 0.149 for Online. Similar variation appears on repeated starts with unchanged weights. The tensor checks establish exact reconstruction. Two starts per loader cannot establish identical outputs or rule out a systematic runtime effect. The main quality and timing experiments used the base with the update.

### Does the exported model work on the SSD?

We ran the [local worker](../../runtime/SERVE.md) with the base directory and again with the standalone export. Both used the same +0.15 prefetch policy and a 256 MiB GPU KV pool on the physical NVMe queue. Each worker served batches of one to four, with inputs up to 65,519 tokens. We set the batch collection window to 80 ms for this check. One extra client disconnected. Each process drained and closed its queue.

| Worker | Batches | Decode pages read | Copy checks | Same output as GPU only |
| --- | ---: | ---: | ---: | ---: |
| [Native](serving/livenative.json) | 45 | 7,299 | 90/90 | 101/101 |
| [Distill, standalone](serving/livedistill.json) | 42 | 6,852 | 90/90 | 101/101 |

The copy check asks for a short number and includes only requests with at least 24 output tokens available. We compared all 101 reply hashes, including requests with shorter limits. This checks request handling on mixed lengths. It cannot establish generation quality or long-term service reliability. [Earlier worker checks](README.md#serving)

## Reproduce the training

For **Distill**, follow the [generated-answer procedure](../../training/joint/README.md#train-on-generated-answers). It starts from the unmodified base. You can skip the earlier training runs.

### Earlier Online model

These commands use corrected writeback. For the archived results use the provided Online weights. See the [historical training limitation](#joint-training-on-the-deployed-decoder).

Use the [pinned NVFP4 model and FP8 projections](../../runtime/README.md) and [rebuild the audited data](../../training/README.md#rebuild-the-corpus). Build a **separate** [test page library](../../benchmarks/JOINT.md#check-repetition-on-other-long-prompts) with this revision. Training runs on a single GPU, uses mapped host memory for backing pages and needs no NVMe target. The script checks for the test build before loading Qwen4. Start in the repository root with a new output directory.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
test -f "$WORK/test-pages.so"
test ! -e "$WORK/online"
bash runtime/run.sh env MFLASHKV_LIB_PATH=/work/test-pages.so \
  python3 -B -u training/joint/online.py \
  --manifest /work/audit/manifest.jsonl --inputs /work/candidates \
  --fp8-linear /work/linear.safetensors --out /work/online
```

Compare your [packet order](training/online-plan.jsonl) and [training measurements](training/online-measurements.jsonl) with this run. Each line records one continuation, including the number of generated steps, misses, cross-entropy, objective terms and replay cosine. This last check takes the minimum of the mean mixer, index query and attention query cosines, then averages over the ten layers. Training NLL covers only the 64 forced steps. Development NLL covers 255 forced steps. The first and last dev sweeps bracket training and a third sweep follows step 192. We fixed the final step before inspecting the task scores. Generated IDs and tie breaks can differ between runs.

The output contains an unchanged `step0.safetensors` for the same-policy control, an intermediate checkpoint at step 192 and the final `step384.safetensors`. Each contains ten mixer matrices and ten BF16 QK tensors. The last 128 key rows in every QK tensor stay fixed. Use the same test library for the [8,192-token check](../../benchmarks/JOINT.md#check-repetition-on-other-long-prompts) and [LongBench v2](../../benchmarks/JOINT.md#longbench-v2). For both checks use `--mode offload_m3_v2 --bonus 0.15` and set `--adaptation` to either `/work/online/step0.safetensors` or `/work/online/step384.safetensors`. Use ranges 0–15, 15–60 and 60–503 in descending length order for LongBench, excluding each upper endpoint. Give each output a new name. None of these host-backed runs supplies a throughput number.

## Use the checkpoint

The [Distill weights](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-distill.safetensors) replace 20 tensors in the pinned base. They add no parameters. The same [release](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.2.0) includes **Online**, **Response**, **Recovery**, **Distill** and **Replay** separately. Use one file per model. Even Recovery contains every change relative to the original. [Train on annotated answers](../../training/joint/README.md#train-on-answer-boundaries) · [Train on generated answers](../../training/joint/README.md#train-on-generated-answers)

```bash
curl --fail --location --output "$WORK/distill.safetensors" \
  https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-distill.safetensors
echo "f909474bc55082389e52db4900c78ee3526ac092cfcda32a333666e0e2b5957f  $WORK/distill.safetensors" | sha256sum -c
unset SHARED_PARTITION LOCAL_LIB ADAPTER
docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
  -v "$PWD:/bench:ro" -v "$MODEL:/base:ro" -v "$WORK:/work" \
  --entrypoint python3 lmsysorg/sglang:v1.0.0-cu130 \
  -B /bench/scripts/materialize_qwen4.py /base /work/distill.safetensors /work/qwen4-distill
```

Start with the unmodified base directory as `MODEL`. Allow 46 GiB of free space outside the base checkpoint. For the [fixed-batch benchmark](../../benchmarks/JOINT.md), either use the base with `--adaptation /work/distill.safetensors`, or load the standalone directory with `ADAPTER=native:residual` and omit the update. Select `--mode offload_m3_v2` with `--residency-bonus 0.15` for timing and `--bonus 0.15` for generation and forced scoring. See the [storage setup](../../runtime/README.md) before using physical NVMe.
