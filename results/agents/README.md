# Qwen4 as a coding and tool-use agent

[Reproduce](../../benchmarks/AGENT-EVAL.md) · [SWE records](swe.jsonl) · [BFCL records](bfcl.jsonl) · [Tokenizer control](bfcl-tokenizer.jsonl) · [Model and system benchmarks](../adaptation/README.md)

**Index passed 73 of 100 selected coding tasks**, compared with 70 for Native, 69 for Original and Index + Mixer, and 63 for Distill. Requiring a successful explicit submission puts Original first at 36. The five BFCL scores span 129–132 out of 200. Each model had one attempt per episode. These are paired comparisons on specific tasks and runtime versions. They do not establish a general ranking.

**Original** runs unmodified Qwen4 and reads the pages selected by the current index query. **Distill** changes 20 existing tensors, starts one read three layers early and then chooses among available pages. Both use NVFP4 experts, the same FP8 projections and a GPU pool of 26,214 pages per worker. We measure the change in the whole configuration. To isolate training, compare each fitted model with Native below.

In the first study we fixed the Distill checkpoint before running either agent suite. Its [145 training windows](../joint/training/trajectory-plan.jsonl) used 68 GovReport, 44 Chinese Wikipedia and 33 HotpotQA examples. The subsequent [experiment](../adaptation/PROTOCOL.md) used training-only coding and tool traces after observing aggregate failure modes. We did not use evaluation sessions for training. We cannot establish which examples Qwen4 saw during pretraining.

The task runs used a CUDA page store backed by mapped host memory on machines separate from the performance tests. They exercise real model generation, tools and page selection. Only the [session replay](#one-model-call-per-coding-session-on-physical-nvme) measures NVMe.

## Does adapting the native index help?

We added Native, Index and Index + Mixer to the [original comparison](#did-the-coding-agent-fix-the-issue). These three and Distill share a read three layers early, a +0.15 residency bonus and one final selection from the available KV. **Native** uses the original weights. **Index** updates only the ten index queries. **Index + Mixer** also updates ten backbone mixers. The [two new fits](../../training/joint/ADAPTATION.md) saw the same 998 training windows. All five systems used the same selected tasks, prompts, tools, parser, budgets and grading procedure.

### SWE-bench Verified subset

| Model | Pass / 100 | Submitted + passed | Patch | Submitted | Call limit | Format exit | Calls | At cap | Text flags¹ | Tool cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 69 | 36 | 80 | 38 | 58 | 4 | 2,638 | 29 | 0 | 0 |
| Native | 70 | 32 | 81 | 35 | 62 | 3 | 2,684 | 29 | 0 | 0 |
| Distill | 63 | 32 | 74 | 38 | 55 | 7 | 2,615 | 33 | 2 | 0 |
| Index | 73 | 34 | 85 | 41 | 55 | 4 | 2,659 | 28 | 0 | 0 |
| Index + Mixer | 69 | 26 | 81 | 29 | 69 | 2 | 2,753 | 29 | 0 | 0 |

Index passed the most issues under our selected-test protocol. The difference came from **whether the agent left a patch**. On four issues Index passed while Native left an empty diff. The reverse happened once. When both produced patches, each passed three issues the other missed. Against Distill the corresponding counts were 12 to two and three to three. Training data, budget and objective all changed between Distill and Index.

Requiring an explicit submission changes the ranking. Original submitted 36 passing fixes and Index 34. Of the other 39 Index passes, 36 reached the call limit and three ended after repeated format errors. All 43 unsubmitted passes for Index + Mixer reached the call limit. We grade the final working tree even for those sessions. These percentages are specific to our local tests.

We rechecked the passing patches against every file replaced by grading. As in the Distill trial, one Index patch on `django__django-14011` touched a test path. We reran grading with only the production change in `basehttp.py` and it passed. All five models left an empty diff on `sympy__sympy-23413`. Index hit the output limit on 12 of 30 calls there, including the last three. A generation failure can escape every exact-cycle detector.

The two new variants triggered no exact tool or long-text cycles in coding sessions. Native and Index both triggered the short-token check on `django__django-15863` with a run of zero digits in reasoning. Both left passing patches. Native submitted its fix and Index reached the call limit.

### BFCL multi-turn long context

| Model | Pass / 200 | Step limit | Over context | Calls | Tools | Malformed | At cap | Text flags¹ | Tool cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 132 | 0 | 2 | 2,238 | 1,875 | 4 | 3 | 2 | 0 |
| Native | 129 | 0 | 0 | 2,261 | 1,836 | 2 | 2 | 0 | 0 |
| Distill | 131 | 0 | 0 | 2,254 | 1,805 | 2 | 1 | 0 | 0 |
| Index | 130 | 0 | 1 | 2,255 | 1,803 | 8 | 5 | 2 | 1 |
| Index + Mixer | 130 | 0 | 1 | 2,238 | 1,747 | 3 | 1 | 1 | 1 |

Index and Index + Mixer tied on total passes but disagreed on 22 episodes. Both exceeded the input ceiling in episode 118. Index repeated a long passage in episode 187 and hit the output cap. It also repeated a passage in episode 195 and recovered. Index + Mixer exhausted a response with repeated reasoning in episode 9 and failed. The two tool-cycle flags came from three identical actions and results across the first two calls, followed by more actions. Index failed episode 43 and Index + Mixer passed episode 40.

¹ Sessions with at least one long exact text cycle in a model call. We check token and tool cycles separately.

### Paired differences

| Compared with Native | SWE gains / losses | p | BFCL gains / losses | p |
| --- | ---: | ---: | ---: | ---: |
| Original | 6 / 7 | 1.000 | 17 / 14 | 0.720 |
| Distill | 7 / 14 | 0.189 | 9 / 7 | 0.804 |
| Index | 7 / 4 | 0.549 | 10 / 9 | 1.000 |
| Index + Mixer | 7 / 8 | 1.000 | 10 / 9 | 1.000 |

Gains and losses count tasks where only one model passed. The two-sided exact McNemar tests condition on these discordant pairs, without a multiple-comparison correction. One attempt per issue and concentration in a few repositories limit the conclusions.

Recompute any pair with `python3 benchmarks/agents/scores.py results/agents --pair native index`. The [full protocol](../../benchmarks/AGENT-EVAL.md) describes the isolation and scoring rules. The original two-model study follows.

## Did the coding agent fix the issue?

We reran the earlier 100-issue subset of [SWE-bench Verified](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified) with mini-swe-agent 2.4.6. The agent inspected repositories, ran shell commands, edited files and received tool output. We graded the final diff in a new offline environment. The denominator includes every issue, including empty patches and exhausted attempts.

| Measure | Original | Distill |
|---|---:|---:|
| Tasks passed | 69 / 100 | 63 / 100 |
| Submitted and passed | 36 / 100 | 32 / 100 |
| Explicit submissions | 38 | 38 |
| Reached 30 calls without submitting | 58 | 55 |
| Stopped after format errors | 4 | 7 |
| Nonempty patches | 80 | 74 |
| Tool calls | 2,525 | 2,513 |
| Malformed replies / model calls | 113 / 2,638 | 102 / 2,615 |
| Calls at the output cap | 29 / 2,638 | 33 / 2,615 |
| Sessions repeating commands, ignoring results | 0 / 100 | 0 / 100 |
| Sessions with an exact tool cycle | 0 / 100 | 0 / 100 |
| Replies with a short token cycle | 1 / 2,638 | 0 / 2,615 |
| Calls with a longer text cycle | 0 / 2,638 | 5 / 2,615 |
| Sessions with a longer text cycle | 0 / 100 | 2 / 100 |
| Median of peak input lengths | 27,289.5 | 25,928.5 |
| Longest model input | 54,360 | 60,981 |
| Sessions reaching 32K | 33 / 100 | 31 / 100 |
| Sessions with a decode page miss | 100 / 100 | 100 / 100 |

Both passed 55 tasks. Original alone passed 14, Distill alone passed 8, and neither passed 23.

An agent can reach the 30-call limit with a working patch. The second row requires both a passing diff and an explicit submission. The main score preserves the [historical selected-test procedure](../../scripts/preflight_verify_v2.py). It covers failing tests and a subset of regression checks. The official SWE-bench evaluation uses a different harness.

| Repository | Issues | Original | Distill |
|---|---:|---:|---:|
| django/django | 65 | 46 | 41 |
| sympy/sympy | 28 | 18 | 19 |
| pylint-dev/pylint | 5 | 3 | 2 |
| psf/requests | 2 | 2 | 1 |

We checked all 100 environments with an inert patch and the reference patch. All 100 inert controls failed. The reference patch passed on 99. On `django__django-15103` it fixed the target behavior, but a separate HTML regression test failed. Keeping only the 99 environments with both expected outcomes gives 69/99 for Original and 63/99 for Distill.

**The six-task gap comes from empty diffs.** On ten tasks Original passed and Distill left no patch. The reverse happened four times. When both produced a patch, each won four tasks the other missed. A missing patch can reflect time spent exploring, a bad tool response or failure to finish an edit. All 200 Original and Distill coding sessions experienced at least one decode page miss.

We checked the file paths in every passing patch. One Distill patch (`django__django-14011`) also touched a file replaced by the graded tests. We independently verified that the change to `basehttp.py` alone passed.

We checked the repetition flags against the private call records.

- On `django__django-16667`, Original generated 50 identical digits in a numeric test. The command ran successfully but the patch failed.
- On `sympy__sympy-21379`, Distill repeated a 358-character passage while reasoning. Its first call exhausted the token budget with no decode page misses. It resumed work and produced a passing patch, but did not submit it before the 30-call limit.
- On `django__django-16139`, Distill repeated long passages in four calls. Its last three attempts reached 6,144 tokens each without a usable command. The agent stopped with no patch. Original passed this task.

Three consecutive format errors end an attempt. The last three responses also hit the output limit in one such Original session and three Distill sessions. This remains a failure mode even though neither system repeated a cycle of commands.

## Can the agent maintain state over several requests?

We ran the 200 [BFCL v4](https://pypi.org/project/bfcl-eval/2026.3.23/) multi-turn long-context episodes with SGLang's Qwen4 tool parser. Each episode uses simulated services and one or more user turns. The [checker](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/multi_turn_eval/multi_turn_checker.py) compares the resulting state and returned values. This is one split with a custom Qwen4 integration.

| Measure | Original | Distill |
|---|---:|---:|
| Tasks passed | 132 / 200 | 131 / 200 |
| Stopped at the tool step limit | 0 | 0 |
| Input exceeded 131,072 tokens | 2 | 0 |
| Tool calls | 1,875 | 1,805 |
| Malformed replies / model calls | 4 / 2,238 | 2 / 2,254 |
| Calls at the output cap | 3 / 2,238 | 1 / 2,254 |
| Sessions with an exact tool cycle | 0 / 200 | 0 / 200 |
| Replies with a short token cycle | 0 / 2,238 | 0 / 2,254 |
| Calls with a longer text cycle | 2 / 2,238 | 0 / 2,254 |
| Sessions with a longer text cycle | 2 / 200 | 0 / 200 |
| Median of peak input lengths | 11,646.5 | 11,673.5 |
| Longest model input | 103,542 | 92,353 |
| Sessions reaching 32K | 44 / 200 | 44 / 200 |
| Sessions with a decode page miss | 197 / 200 | 199 / 200 |

Both passed 119 tasks. Original alone passed 13, Distill alone passed 12, and neither passed 56.

### Why the tool parser matters

In the first run we used the tokenizer’s ID parser. A Boolean written as `False` could reach a Python simulator as the nonempty string `"False"`. For example, this reversed a lock request in episode 51. We kept those results and reran both arms from the start with SGLang's schema-aware `Qwen4Detector`. The serving parser also handles incomplete tool calls and reasoning boundaries differently. The table groups tasks by the primary environment. Some tasks also include other tools.

| Tool environment | Tokenizer, Original | Tokenizer, Distill | SGLang, Original | SGLang, Distill |
|---|---:|---:|---:|---:|
| File system | 19 / 50 | 20 / 50 | 25 / 50 | 23 / 50 |
| Vehicle | 3 / 50 | 4 / 50 | 40 / 50 | 37 / 50 |
| Trading | 41 / 50 | 39 / 50 | 38 / 50 | 41 / 50 |
| Travel | 5 / 50 | 5 / 50 | 29 / 50 | 30 / 50 |
| All | 68 / 200 | 68 / 200 | 132 / 200 | 131 / 200 |

Episode 51 shows the failure directly. With the tokenizer parser, Original called `lockDoors` four times and Distill five times. Both failed the episode. With the serving parser the argument was a Boolean. Each system used the function once and passed. Other parser behavior changed too, so the table measures the effect of the whole parser change.

The tokenizer-only trial also had six Original and two Distill sessions with a repeated passage. In episode 10, Distill exhausted three responses in succession. This happened in a failed episode and counts against the model. Neither arm repeated an exact action and result sequence three times in that trial.

In the serving-parser trial, Distill still failed episode 10 but no longer exhausted any responses on it. Across the 200 episodes, one Distill response hit the cap (episode 13). The two longer repetition flags on Original were in reasoning and both responses hit the cap. Of the 200 tasks, 130 Distill passes and 129 Original passes had at least one decode page miss. Both the score and these page counts come from the mapped store.

## How often did generation repeat?

The checks distinguish three patterns. A **token** flag requires an exact period of 1–32 tokens for at least four copies and at least 48 consecutive tokens. After observing a longer repeating paragraph, we added a **text** check to both arms. It looks for a period of at least 64 characters repeated at least three times over at least 384 characters. It scans the reasoning and reply fields separately, including any unparsed text in the reply field. A **tool** flag requires the same sequence of one to four commands and results three times in succession. The SWE check includes exit codes. We also count repeated commands on SWE without checking the results. This catches changing timestamps but can include useful retries. The BFCL check stays within a user turn.

These flags can pick up deliberate repetitions such as generated code. They can miss loops that use different wording. A capped response can still recover on the next turn. Counts of capped calls below cover the entire episode.

| Issue | System | Flags | Calls at cap | Passed |
|---|---|---|---:|---|
| sympy__sympy-21379 | Distill | text × 1 | 1 | Yes |
| django__django-16667 | Original | token × 1 | 0 | No |
| django__django-16139 | Distill | text × 4 | 5 | No |

| Episode | System | Flags | Calls at cap | Passed |
|---|---|---|---:|---|
| 61 | Original | text × 1 | 1 | No |
| 162 | Original | text × 1 | 1 | No |

We also checked the longer text periods on the stored long answers. None of Distill's 32 physical 256K briefings, eight physical 1M briefings or eight separate mapped 1M responses triggered that check. The same scan flagged the earlier Online model's known long loop. These are different workloads and sample sizes.

## One model call per coding session on physical NVMe

We replayed **64 concurrent requests** on a single RTX 5090. The inputs contained 1,634,695 tokens in total, or **15.59 GiB of active KV**. The shortest had 5,950 tokens and the longest had 51,722. We used a 3.5 GiB GPU page pool and kept the actual lengths.

| System | Prefill + setup | Counted tokens | Decode time | Decode tok/s | Ended by 256 | Decode reads |
|---|---:|---:|---:|---:|---:|---:|
| [Original](sweoriginal.json) | 91.1 s | 10,959 | 10.694 s | 1,025 | 42 / 64 | 15,509.3 MiB |
| [Native](sweinitial.json) | 91.2 s | 11,860 | 5.332 s | 2,224 | 38 / 64 | 5,892.0 MiB |
| [Distill](swedistill.json) | 91.2 s | 11,429 | 5.284 s | 2,163 | 41 / 64 | 5,730.9 MiB |
| [Index](sweindex.json) | 91.1 s | 11,609 | 5.674 s | 2,046 | 42 / 64 | 7,180.3 MiB |
| [Index + Mixer](swemixer.json) | 91.1 s | 11,155 | 5.530 s | 2,017 | 42 / 64 | 6,649.5 MiB |

Before these episodes started, we fixed the sample to issues 21–84 in the historical order. Each contributes its longest Distill input up to 65,536 tokens. Every arm receives the same inputs. This deliberately emphasizes long histories and includes unsuccessful attempts. We capped each response at 256 tokens, removed the first token supplied by prefill and counted only tokens before EOS. Once a request ends, it contributes no more tokens but keeps its batch slot.

This measures batched generation on the real storage path. It excludes tool execution and grading. It does not measure end-to-end issue resolution time or the number of parallel containers a workstation can host.

## Read the data

Each JSONL row represents one model and task. `generations` stores one array per response with input tokens, output tokens including any EOS, output cap flag, exact short period, duplicate eight-token spans, page lookups and page misses. The peak input is the longest prompt the model actually processed. If a later prompt exceeded the input ceiling, `overflow` records its length. Tool records use episode-local integer aliases for unique commands and results, followed by the exit code for SWE or the user-turn index for BFCL. `text_cycles` records the zero-based call index, field and detected period in characters.

Use `python3 benchmarks/agents/scores.py results/agents` for the primary tables. We omit message bodies, model reasoning, patches and test content from the released logs.
