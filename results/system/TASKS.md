# Coding and tool use

[Index results](README.md) · [Protocol](../../benchmarks/AGENT-EVAL.md) · [Run the experiments](../../benchmarks/PERFORMANCE.md#replay-the-agent-checks)

We ran two different experiments. In the first, each agent chose its next action, got a tool result and continued until it stopped or hit a limit. A mapped page store allowed multiple independent GPU workers to use the same selection code without sharing a physical NVMe queue. In the second, a single GPU read the actual SSD while replaying inputs from the coding runs. Only the first experiment measures tasks solved. Only the second measures NVMe throughput.

## Which change affected the result?

All Index runs share the same post-trained tensors. “FP8 tiles” changes the implementation of the 71 existing FP8 projections. “Feedback” also adjusts the next token's preference for cached pages using the last read count. Native runs the same faster path with the original query weights. The columns of interest are the changes between matched rows. All comparisons use greedy decoding and a single attempt per case.

## SWE-bench Verified subset

The local mini-swe-agent harness tests the final diff even after reaching the call limit. We show both the selected-test outcome and the stricter count of explicit submissions that passed. These are local results on a fixed, Django-heavy 100-issue subset. They are not official SWE-bench scores.

| Model and runtime | Pass | Submitted + pass | Patch | Submitted | Call limit | Format exit | Model calls | At cap | Tool cycles | Text flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Index v0.3](../agents/swe.jsonl) | 73 | 34 | 85 | 41 | 55 | 4 | 2,659 | 28 | 0 | 0 |
| [Index · FP8 tiles](swe/dispatch.jsonl) | 71 | 32 | 81 | 34 | 65 | 1 | 2,740 | 26 | 0 | 0 |
| [Native · FP8 tiles + feedback](swe/controlrun.jsonl) | 71 | 31 | 85 | 35 | 63 | 2 | 2,734 | 26 | 0 | 0 |
| [Index · FP8 tiles + feedback](swe/feedback.jsonl) | 66 | 35 | 80 | 41 | 56 | 3 | 2,604 | 35 | 0 | 1 |

**Index v0.4 vs Index v0.3.** Of 11 regressions, ten left an empty diff. Of four gains, three were on issues where the earlier run left an empty diff. When both versions produced patches, each won one issue. The total number of explicit submissions stayed at 41. Of the submitted patches, 35 passed in the fast configuration and 34 in the old one.

**Effect of post-training.** With FP8 tiles and feedback held fixed, Index passed 66 issues and Native passed 71. Index gained nine and lost 14 (*p* = 0.405, two-sided exact paired test). Eleven losses were empty patches. Both models changed files on eight of the disagreements, with five wins for Index. Index made more explicit submissions that passed (35 vs 31). The coding results do not establish a consistent gain from training.

**Separating the two runtime changes.** With the fixed cache bonus, changing only FP8 dispatch moved the selected-test score from 73 to 71. Then enabling feedback moved it to 66, with eight gains and 13 losses (*p* = 0.383). Nine of those losses left no patch. The stricter count improved from 32 to 35. This is the same 100 issues throughout. The differences share a common run and are not independent effects.

On `django__django-14011`, passing patches touched a file replaced by the test patch. We reran the production changes alone in isolated workspaces. [Index with feedback](swe/source-only-feedback.json), [Index with the fixed bonus](swe/source-only-dispatch.json) and [Native with feedback](swe/source-only-controlrun.json) all passed. The same environment controls as in the [earlier study](../agents/README.md#did-the-coding-agent-fix-the-issue) give 99 cases with a failing unmodified baseline and a passing reference patch. We report the complete 100 first.

In `django__django-16032`, the first model call repeated a 3,519-character span in reasoning and hit the limit without issuing a command. The fourth call also hit the limit. After 30 calls the remaining patch failed the tests. No exact repeated tool cycle appeared in that run.

[All 100 outcomes per arm](swe/) · [Paired differences](swe/paired.csv) · [Breakdown by empty patch](swe/outcomes.csv)

## BFCL multi-turn long context

| Model and runtime | Pass | Tool calls | Format errors | Context limit | Step limit | Model calls | At cap | Tool cycles | Text flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Index v0.3](../agents/bfcl.jsonl) | 130 | 1,803 | 8 | 1 | 0 | 2,255 | 5 | 1 | 2 |
| [Index · FP8 tiles](bfcl/dispatch.jsonl) | 125 | 1,767 | 4 | 1 | 0 | 2,251 | 0 | 0 | 0 |
| [Native · FP8 tiles + feedback](bfcl/controlrun.jsonl) | 126 | 1,761 | 5 | 1 | 1 | 2,261 | 2 | 0 | 0 |
| [Index · FP8 tiles + feedback](bfcl/feedback.jsonl) | 137 | 1,809 | 3 | 0 | 0 | 2,266 | 3 | 0 | 1 |

With the same feedback and FP8 dispatch, Index passed 20 cases that Native failed and lost nine that Native passed. The net gain was 11 out of 200. The two-sided exact paired test gives *p* = 0.061. We treat this as an observed difference on the chosen suite. A single attempt per task leaves substantial uncertainty.

The new Index run ended with **137/200** BFCL passes, with 19 gains and seven losses against the same faster FP8 dispatch without feedback. Against the released Index runtime it gained 14 and lost seven. Each is one attempt at every task.

We found no exact tool-call cycle. All three length caps in the 2,266 generated messages occurred in one failed episode, `multi_turn_long_context_61`. The reasoning field repeated long passages in calls 5, 7 and 8. Each reached 6,144 tokens, even though the short-token repetition check stayed clear. The same episode failed without feedback on the faster FP8 path but had no such repetition there. The new peak context was 81,598 tokens. In 45 sessions at least one prompt reached 32K.

A text flag counts an episode with at least one long exact character cycle. Tool cycles count repeated sequences of commands and results. Neither test catches every kind of repetition. See the [score definitions](../../benchmarks/agents/scores.py), [aggregate counts](bfcl/summary.csv) and [paired comparisons](bfcl/paired.csv).

## Replay on physical NVMe

We used the [same 64 captured requests](../agents/README.md#one-model-call-per-coding-session-on-physical-nvme), one per issue. Together they contain 1,634,695 input tokens. The shortest has 5,950 and the longest 51,722. The active prompt KV occupies 15.59 GiB and the GPU page pool occupies 3.5 GiB.

| System | Cap | EOS | Useful tokens | Decode tok/s | Prefill + setup (s) | Wall (s) | Read (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original · on demand](../agents/sweoriginal.json) | 256 | 42 | 10,959 | 1,025 | 91.1 | 101.9 | 15,509.3 |
| [Index v0.3](../agents/sweindex.json) | 256 | 42 | 11,609 | 2,046 | 91.1 | 96.8 | 7,180.3 |
| [Index · FP8 tiles](generation/swetiles.json) | 256 | 37 | 12,319 | 2,303 | 91.3 | 96.6 | 6,992.5 |
| [Index · queue limit](generation/swelimit.json) | 256 | 40 | 11,451 | 1,962 | 91.1 | 96.9 | 5,942.4 |
| [Index · feedback](generation/swedual.json) | 256 | 41 | 11,245 | 2,259 | 91.0 | 96.0 | 5,970.7 |
| [Index · FP8 tiles](natural/callfull.json) | 6,144 | 62 | 45,004 | 540 | 97.9 | 181.3 | 11,357.6 |
| [Index · queue limit](natural/calllimit.json) | 6,144 | 61 | 46,252 | 538 | 97.9 | 183.9 | 9,630.8 |
| [Index · feedback](natural/calldual.json) | 6,144 | 62 | 41,266 | 499 | 98.1 | 180.8 | 9,024.6 |

The first token comes from prefill. Useful decode counts each subsequent token before EOS and charges elapsed time until the batch stops. Finished requests keep their slots. An early EOS reduces useful work, and one long tail can leave many slots idle. We used 8,192-token chunks for the 256-token cap and 4,096-token chunks for 6,144 outputs. Compare within a cap.

Feedback reduced reads in the short replay from 6,992.5 to 5,970.7 MiB against the same FP8 dispatch. Time in decode fell from 5.35 to 4.98 seconds, but the replies were shorter. Useful throughput moved from 2,303 to 2,259 tok/s.

At the longer cap, both configurations finished 62 of 64 replies. The two remaining calls, `sympy__sympy-23413` and `django__django-16661`, exhausted their budgets in reasoning. The typical reply with feedback was 158 tokens long. Those two calls kept the batch running for all 6,144 positions. Only 10.5% of the available token positions contributed to replies. Useful throughput fell to **499 tok/s**, compared with **540** under the fixed bonus. The explicit queue limit produced one additional failure, a repeated passage in `django__django-16139`. With feedback this reply ended but contained two command fences.

A command fence only indicates that the response included a nonempty code block in the agent's format. The [replay data](session-replay.csv) record this for the longer calls. Commands were not executed during the replay.

## Can the GPU stop computing finished rows?

We tested a narrower change on the **mapped** page store. Remove completed rows after each step. Keep KV, recurrent state and the partial page indexed by request ID. Move each live request’s previous query with its row. No new request can enter this batch. We used the same nine graph sizes for each pair and verified that each active decode position produced exactly 5,120 page lookups.

With the fixed bonus this cut decode time from 85.1 to 60.4 seconds, but natural stops fell from 62 to 60. The compact run repeated a passage during reasoning on `django__django-16139`. The same prompt also triggered a cycle in the physical queue-limit run and a separate GPU-only MTP test. The exact periods differed in all three. This example makes cycle detection relevant even when the overall tokens per second look good.

We used the following rule for the final screen with feedback. To qualify for an NVMe trial, removing rows had to reduce elapsed decode time by at least 20%, finish at least 62 responses with a nonempty command and introduce no exact cycle.

With feedback, removing completed rows cut mapped decode time by **35%**, from 106.4 to 68.7 seconds. Both arms had 62 responses ending with a command. The fixed-size batch repeated part of the reasoning on the same issue. The smaller batch reached EOS 63 times and had no cycle flag. On one of those 63 calls it produced no command. Reducing the active batch changes both the floating-point path and the read budget.

### Matched test on NVMe

On the actual SSD, **keeping only live rows raised useful decode throughput from 546 to 884 tok/s**. This is one controlled pair on the same 64 prompts, with the same 6,144-token cap and GPU graph shapes. The live batch delivered almost the same number of tokens in 39% less decode time. Total wall time fell by 18%.

| Compute | Useful tokens | Decode (s) | Useful tok/s | Wall (s) | NVMe reads (MiB) | EOS | EOS + command | Cycle flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [All rows](natural/calldualfixed.json) | 45,495 | 83.37 | 546 | 181.3 | 9,553.9 | 61 | 60 | 1 |
| [Live rows](natural/callduallive.json) | 45,193 | 51.10 | 884 | 149.0 | 7,720.2 | 63 | 63 | 0 |

The first row uses the same shapes as the second. The earlier 499 tok/s replay used fewer graph shapes and produced different answers. In the new pair, `django__django-16139` again produced a long character cycle in the fixed batch. It ended normally with a command in the compact batch. Only `sympy__sympy-23413` hit the cap in both. Different batch sizes can change outputs. One pair cannot tell us that dropping rows makes the model less likely to repeat itself.

### Does this transfer to report writing?

We checked two independent prompt shapes, again on mapped pages. The graph lists were fixed within each pair. The second row of each pair removes finished requests from compute. It still uses the same GPU page pool. The timings below are only for screening.

| Batch | Rows in compute | EOS | Useful tokens | Decode (s) | Useful tok/s | Wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 128 × 32K | [Fixed](mapped/rowsfixed128.json) | 128 | 126,500 | 63.0 | 2,007 | 381.6 |
| 128 × 32K | [Live](mapped/rowslive128.json) | 128 | 122,578 | 55.0 | 2,227 | 407.1 |
| 32 × 256K | [Fixed](mapped/rowsfixed32.json) | 29 | 64,850 | 64.6 | 1,004 | 468.8 |
| 32 × 256K | [Live](mapped/rowslive32.json) | 27 | 77,808 | 66.1 | 1,176 | 474.2 |

The useful rate rose by 11% and 17%, below the 20% target for these independent tests. At 256K the replies were longer, the batch took more time to decode and two more answers reached the cap. Neither shape advanced to another SSD test. The [experimental patch](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.4.0/replay.tar.gz) stays separate from the main runtime.

[Mapped timings](row-release.csv) · [Writing tests](report-compaction.csv) · [Per-request checks](row-responses.csv) · [GPU-only comparisons](COMPUTE.md)
