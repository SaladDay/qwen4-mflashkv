# Compute and speculative decoding

[Storage experiments](README.md) · [Reproduction](../../benchmarks/PERFORMANCE.md) · [Model](../adaptation/README.md)

We tested the **Index** checkpoint throughout. We kept the changes to GPU computation separate from the policy that chooses which pages to read.

## FP8 projections

All 71 ordinary projections in these tests were already FP8. The v0.3.0 profile showed 3.34 ms of active FP8 projection kernels in a 14.50 ms graph at 8 × 1M. At 4K, the same work consumed much of the time for a single request.

We isolated a 2,048 × 4,096 projection on a second RTX 5090. Nsight Compute showed that the default kernel launched only 16 thread blocks at batch one. More, smaller tiles let the GPU use more memory bandwidth. The [three dispatch tables](../../runtime/tiles) select SGLang's existing Triton kernel for small matrices. Larger matrices keep the original dispatch.

| Rows | Kernel | Blocks | DRAM throughput, % of peak | Duration, µs |
| ---: | --- | ---: | ---: | ---: |
| 1 | CUTLASS | 16 | 9.05 | 52.77 |
| 1 | Triton | 128 | 39.14 | 12.22 |
| 32 | CUTLASS | 16 | 9.32 | 52.06 |
| 32 | Triton | 128 | 36.31 | 13.38 |

[Kernel counters](compute/counters.csv) · [Tile search](compute/shapes.csv)

These are isolated kernel measurements. On the primary GPU and real NVMe queue the same change raised 4K decode from **125 to 170 tok/s** at batch one, **2,302 to 2,802** at 32 requests and **5,375 to 5,722** at 128. At 32 × 256K it changed 1,139 to 1,127 tok/s, within the range seen after reloading the baseline. The projection change alone did little for that workload.

### Numerical checks

The [projection test](../../benchmarks/check_fp8.py) used random BF16 inputs at 14 row counts. Across the [42 groups](compute/numerics.csv), 1,298 of 617,111,040 output values differed. The largest group relative L2 error was 0.000024. Both paths use the same quantized weights.

A small arithmetic change can still redirect generation. The GPU-only IFEval comparison used the ordinary Qwen4 selector, greedy decoding and a 2,048-token cap. Strict prompt accuracy moved from [436/541](compute/instructions/ifbase.jsonl) to [437/541](compute/instructions/iftiles.jsonl). The new run gained 32 prompts and lost 31. Eight and nine prompts reached the cap respectively.

### Index score writes

During some CUDA graph captures, TileLang emitted a race warning for SGLang's QSA index scoring kernel. Its example assigned two different lengths to the same immutable row and a negative output index. In the CUDA kernel each block works on distinct groups of 64. The output column is `64 × group + token`, with the token index in [0, 63].

We [checked the affected computation](index-write-check.json) on a second RTX 5090. With integer-valued FP8 inputs and permuted pages we changed the sequence lengths between graph replays, including the 512/513 boundary. Before each replay we filled the output with NaNs. Every one of the 41,465,160 valid scores across those replays matched the PyTorch reference exactly. This check covers the reported write pattern with controlled inputs. We left the compiler check enabled.

## Selecting 512 pages

In the [8 × 1M profile](PROFILE.md#what-limits-decode-at-8--1m), ten early and ten final top-k calls account for 1.52 ms per step. SGLang assigns a thread block to each row. FlashInfer can split a long row across several blocks. With eight rows of 262,144 scores, the [isolated GPU test](selection/graph.json) took **71.8 → 28.6 µs** for dense scores and **64.7 → 20.5 µs** for a sparse mask.

We also checked the scores against a dense FP32 top-k, allowing ties. On [the same real score rows](selection/actual.json) from 195 forced decode steps, the standard kernel returned a lower score in **745 of 15,600** early selections and **2 of 15,600** final selections. FlashInfer matched the reference values in all 31,200 selections. Both kernels returned unique, in-range page IDs.

The standard kernel bins scores using the high byte of the FP16 value. It retains up to 4,096 candidates in the bin containing the cutoff. We added counters and ran fresh processes on both shapes. **Every observed score discrepancy occurred in a bin with more than 4,096 candidates.** On [8 × 1M](selection/bins8.json), 729/15,600 early rows and 3/15,600 final rows had a lower score. On [32 × 256K](selection/bins32.json) the counts were 42/62,400 and zero. The mean fraction lost from the sum of the best 512 proposal scores was small, 0.0047% and 0.000019% respectively. These scores include the cache bonus. Answer quality requires a separate check.

The [fixed-history screen](selection/) with mapped pages changed mean step time from 6.46 to 6.10 ms for one request and 11.79 to 11.45 ms for eight requests. We timed the two operators in separate processes without the dense reference. Some selection work overlaps other kernels.

### Does it improve a real NVMe run?

We loaded the same Index checkpoint with the same 2.375 GiB page pool for each eight-request measurement. The alternative uses FlashInfer's ragged top-k for a captured score width of at least 131,072 columns. Every other part of the read policy and attention path stays fixed. The two rates in the 8 × 1M column come from separate launches on the primary card.

| Selector | 1 × 1M tok/s | 8 × 1M tok/s | PPL | QA exact | QA F1 | EOS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [SGLang](decode/dual1m.json) | 145 | 666 / 657 | 5.779 | 35/64 | 71.61 | 7/8 |
| [FlashInfer](decode/dualrank1m.json) | 154 | 702 / 702 | 5.736 | 34/64 | 70.31 | 6/8 |

Read volume was almost unchanged, 5.06 versus 5.07 MiB per step on the first runs. The separate forced, QA and free-generation tests follow the [80 GiB protocol](ACCURACY.md#matched-tests-on-nvme). All their paired intervals include zero.

In [free generation](selection/stopping.csv), FlashInfer produced 22,596 tokens after the first in 45.2 seconds, compared with 16,732 in 45.9 seconds. **The extra output included an unproductive list.** Answer seven ended at the token limit after 163 consecutive lines starting with the same agency abbreviation. The item names changed, so neither exact cycle test caught it. This sample cannot establish a higher failure rate, but the extra tokens overstate the improvement in useful work.

We kept the standard selector. The 5.3–6.8% increase on the 1M timing runs fell short of our 8% target, and the small quality sample gave mixed results. The [experimental patch](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.4.0/replay.tar.gz) reproduces the faster variant independently.

[Physical timing](selection/physical.csv) · [Accuracy](selection/accuracy.csv) · [Paired differences](selection/pairs.csv) · [Repetition checks](language.csv)

## NVFP4 experts

We kept Marlin. The FlashInfer CUTLASS path uses 4-bit activations as well as 4-bit expert weights. We ran both with the faster projection dispatch and the same 3.5 GiB KV pool on a second card with the mapped-page backend. No page miss occurred in the following rows.

| Requests × 4K | Marlin, tok/s | FlashInfer CUTLASS, tok/s |
| ---: | ---: | ---: |
| 1 | 171 | 152 |
| 8 | 1,016 | 921 |
| 32 | 2,789 | 2,582 |
| 64 | 4,273 | 4,039 |

CUTLASS was slower at all eight tested batch sizes in the [complete screen](compute/mapped.csv). At 96 and 128 requests the GPU pool spilled to mapped host pages. The results depend on the implementation, shapes, quantization and GPU. We did not use these runs as NVMe measurements.


## What can we reuse from other engines?

We considered three different places to reduce work per token.

- [NInfer](https://github.com/Neroued/ninfer/blob/dc60e8e94c3562386389b3ded024223e7000ffd1/docs/performance/qwen4-35b-a3b.md) amortizes target computation over a block of draft tokens. Its [Qwen4 code](https://github.com/Neroued/ninfer/blob/dc60e8e94c3562386389b3ded024223e7000ffd1/src/models/qwen4/session/execution.cpp) reserves growth for the verification round before executing it. We tested the same compressed Qwen4 artifact with and without the Index update. Published saturation results on structured generation have very different draft acceptance rates and output lengths from the requests here.
- [Basalt](https://github.com/jesdga95/basalt/blob/4a51298567e3b079eee8bdacf880de4069c0cc62/docs/models/qwen4-35b-a3b.md#drafting) can limit the draft model’s working history independently of the target and retain extra cells for rollback. That is useful when a second KV cache would displace hot pages. In our implementation even the target alone changes the residency directory on each step.
- [HyperFlare](https://github.com/NVIDIA/hyperflare-inference/blob/b4f58df665118bb638b82d0c0cdda8d9165625d0/docs/runtime-core-design.md) separates the placement of KV planes. Its [Qwen4 recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/5baddad9adf6d5600cd3d4d6cb7c9e0e5230977a/hyperflare_recipes/recipes/qwen38/geometry.py) identifies the model geometry separately from that policy. For our workload a compact index and recurrent state stay on the GPU, while a single shared NVMe queue services the much larger attention history.

A verifier for the NVMe path would have to account for a dependency between consecutive proposals. Token *t + 1* uses the actual query from *t*, the hot pages left by that step and the measured miss count. Rejected drafts cannot silently enter that history. The same issue applies to partially written pages and recurrent state.

We therefore benchmarked speculation on the standard GPU-resident selector as a separate experiment. The timing tables for the external KV engine use one committed token at a time. No speculative multiplier is applied to those results.

## One request at a time

We replayed [the same 64 tool-call prompts](TASKS.md#replay-on-physical-nvme), this time **sequentially**. The primary card ran each engine alone. Its storage target was detached. The target context limit was 65,536, with a maximum of 6,144 new tokens, greedy decoding and prefix reuse disabled. Each run loaded the engine once, processed three warmup batches and then the same test sequence. We used up to three MTP proposals or seven DFlash2 proposals per block.

The pinned SGLang image lacks two pieces needed by DFlash2. It has space for four pending index keys and does not return the intermediate activations needed by the draft. The original eight-position trial and the smaller four-position trial [stopped before timing](memory/gpu-attempts.csv). Only for the DFlash2 comparison, we used the SGLang changes for [larger pending groups](https://github.com/sgl-project/sglang/commit/9ff53d642946075986a492ab225b77ece303582c) and [capturing intermediate states](https://github.com/sgl-project/sglang/commit/0f853ba6428ba9a1788cb0b7afa97e54ce661b4b). The MFlashKV runtime uses neither change.

SGLang ran the Index projections with the FP8 dispatch above. We used NInfer's own row quantizer to apply the Index update to a copy of its v3 artifact. Base keeps that artifact unchanged. A full comparison verified that the only payload changes were the FP8 query rows and their scales in ten indexers. All NInfer runs kept the N-gram table in host memory.

| Engine | Weights | Draft | After first token | Including prefill | All 64 calls (s) | Output tokens | EOS | Command | Cycle flags | Draft acceptance |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SGLang | Index | None | 200.7 | 141.6 | 286.6 | 40,589 | 62 | 62 | 1 | — |
| SGLang | Index | MTP | 404.8 | 205.9 | 184.9 | 38,073 | 62 | 62 | 1 | 71.4% |
| SGLang | Index | DFlash2 | 339.2 | 211.7 | 226.6 | 47,975 | 61 | 61 | 1 | 32.0% |
| NInfer | Index | None | 333.0 | 259.6 | 190.5 | 49,450 | 61 | 60 | 1 | — |
| NInfer | Index | MTP | 564.2 | 357.9 | 117.1 | 41,895 | 62 | 61 | 1 | 72.0% |
| NInfer | Index | DFlash2 | 572.4 | 362.6 | 116.8 | 42,345 | 62 | 61 | 1 | 40.1% |
| NInfer | Base | None | 332.2 | 249.1 | 169.0 | 42,092 | 63 | 62 | 0 | — |
| NInfer | Base | MTP | 548.9 | 339.4 | 112.0 | 38,019 | 62 | 62 | 0 | 69.1% |
| NInfer | Base | DFlash2 | 555.8 | 356.9 | 119.7 | 42,731 | 63 | 60 | 0 | 37.7% |

The first rate divides output tokens after the first by the sum of each request’s latency minus its time to first token. This includes request completion overhead. The second divides all delivered tokens by client wall time, including prefill. Both are in tok/s. We exclude stop tokens. For acceptance, SGLang reports correct drafts divided by proposals. NInfer reports accepted drafts divided by [drafts that reached verification](https://github.com/Neroued/ninfer/blob/dc60e8e94c3562386389b3ded024223e7000ffd1/src/models/common/speculative/controller.cpp#L555-L584). The CSV uses `proposed` for each engine’s denominator. Compare acceptance within each engine. A command means a nonempty command fence appeared. A cycle flag means a short token loop or a long exact character cycle in reasoning or the final answer. The harness runs no tools. For these 64 calls the per-response digest covers the delivered token IDs as little-endian 32-bit integers, without the stop token.

For NInfer Index, enabling MTP cut the total from **190.5 to 117.1 seconds** and DFlash2 brought it to **116.8 seconds**. They were faster than the reference on 57 and 56 of 64 requests. Generated token counts fell 15.3% and 14.4%. Each draft method matched the no-draft token sequence on only one request.

To check how much the long failures mattered, we looked at the 57 requests where all three runs reached a stop, produced exactly one command block and had no detected cycle. On that subset no drafting took 111.5 seconds for 24,689 tokens. DFlash2 took 84.0 seconds for 24,489 tokens. MTP took 75.6 seconds for 20,374 tokens. This subset depends on the outputs. We use the full list for the comparison.

On SGLang, MTP improved the post-first-token rate from **201 to 405 tok/s** and reduced completion time from **286.6 to 184.9 seconds**. It was faster on 57 of 64 requests. DFlash2 generated 26% more tokens than MTP and took 226.6 seconds. Its higher end-to-end token rate coincided with a longer wait for all 64 replies.

**One coding history exposed a failure.** On `django__django-16139` (request 48, zero-based), all **six Index trials on the primary GPU** hit 6,144 tokens in reasoning without emitting a command. The repeated spans ranged from 762 to 2,471 characters. NInfer MTP accepted **4,575 of 4,702 drafts (97.3%)** while the answer stalled. The unmodified NInfer weights reached a stop in all three runs on this input. Two produced a command block. The [physical MFlashKV replay](natural/calldual.json) of the same input stopped after 2,950 tokens with two command blocks. That replay also changed the engine, cache policy and concurrency. The [actual agent run](swe/feedback.jsonl) on that issue hit its step limit but left a patch that passed the local tests.

A separate SGLang trial used a second RTX 5090 and the [agent image](../../benchmarks/agents/image.txt), which supported seven DFlash2 proposals. MTP produced 50,938 output tokens on these calls, compared with 38,641 without drafting. One response repeated a passage and only 61 of 64 ended naturally, down from 63. MTP had the highest post-first-token rate in that trial (311 tok/s), while DFlash2 completed the same input list faster (262 vs 283 seconds). We report both measurements. More generated text can include unwanted repetition.

## Batched generation from 4K prompts

We also measured aggregate tok/s including prefill on 48 held-out briefing prompts. The columns use different prompts and output caps. Compare engines and draft methods **within** a column. Batch one uses eight requests of up to 512 outputs. Batch four uses four groups of four at the same cap. Batch eight uses three groups of eight at a cap of 256.

| Engine | Weights | Draft | One request | Four requests | Eight requests |
| --- | --- | --- | ---: | ---: | ---: |
| SGLang | Index | None | 188.7 | 535.3 | 628.2 |
| SGLang | Index | MTP | 328.1 | 771.6 | 698.7 |
| SGLang | Index | DFlash2 | 267.4 | 635.4 | 515.2 |
| NInfer | Index | None | 319.7 | 765.6 | 930.6 |
| NInfer | Index | MTP | 467.3 | 1,034.0 | 1,141.1 |
| NInfer | Index | DFlash2 | 494.7 | 1,005.0 | 1,091.8 |
| NInfer | Base | None | 318.8 | 762.0 | 922.3 |
| NInfer | Base | MTP | 473.0 | 1,042.1 | 1,132.7 |
| NInfer | Base | DFlash2 | 483.4 | 1,005.3 | 1,089.9 |

MTP was fastest in SGLang for all three batch sizes. At eight requests its benefit was 11%, and DFlash2 fell 18% below ordinary decoding. In NInfer the fastest configuration changed from DFlash2 at one request to MTP at four and eight. Index and Base were within 3% on every matched NInfer column. These brief windows measure speed. All 48 NInfer Index replies stopped at the output cap in each mode.

[Per-request data](compute/speculation.csv) · [All aggregates](compute/speculation_summary.csv) · [Reproduction archive](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.4.0/replay.tar.gz)

`main` denotes the primary GPU. `check` denotes the second GPU used for the preliminary SGLang runs, where we loaded the engine separately for the short prompts and the coding calls. The two engines use different weight packs, KV formats and kernels. A result here applies to the tested engine and draft method. It does not imply the same gain at long context with MFlashKV.

## What does 128 × 4K cost from prompt to completion?

We gave each engine the same 128 distinct 4,096-token report prompts in a single submission. Each request could generate up to 1,024 new tokens. Each row used a fresh process on the primary card with the post-trained Index weights. The models were loaded before the clock started. We measured the first submitted list, including prefill and all work through the last reply. We did not run a separate warmup batch or reuse prefixes.

| Engine | Max active | Draft | EOS | Tokens | Wall (s) | End-to-end tok/s | Cycle flags |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| MFlashKV | 128 | None | 117 | 103,668 | 62.32 | 1,664 | 0 |
| SGLang | 32 | None | 118 | 102,431 | 71.57 | 1,431 | 0 |
| SGLang | 8 | None | 113 | 104,308 | 126.98 | 821 | 0 |
| SGLang | 8 | MTP | 121 | 100,917 | 99.16 | 1,018 | 0 |
| SGLang | 8 | DFlash2 | 117 | 101,069 | 116.87 | 865 | 0 |
| NInfer | 32 | None | 123 | 97,211 | 46.90 | 2,073 | 0 |
| NInfer | 32 | MTP | 123 | 96,940 | 34.47 | 2,812 | 0 |
| NInfer | 32 | DFlash2 | 125 | 95,519 | 37.27 | 2,563 | 0 |

MFlashKV held one 128-request batch, using 2,048-token chunks, 4.5 GiB of GPU KV and the same fixed bonus as the 5,722 tok/s timing window. The GPU-only SGLang and NInfer schedulers used 4,096-token chunks and an initial limit of 32 active requests. They used their own KV formats and could admit a new request when another finished. These are whole-system measurements. Workload and GPU match, while admission, quantization, batching and output lengths differ.

At 32 active requests the SGLang MTP and DFlash2 runs both [failed during memory allocation](memory/gpu-attempts.csv) before generation. The engine reported no room for KV after the model and runtime reservations. This applies to the tested configuration. For a matched comparison we ran all three SGLang modes with an eight-request limit and 65,536 GPU token slots. All 128 requests stayed in the list.

The MFlashKV run spent 39.52 seconds on prefill and setup, then 22.77 seconds decoding. After excluding the first token of each answer, 103,540 tokens occupied 79.1% of the available decode slots. The same workload gives three different rates. The [fully occupied window](decode/tilesroom4.json) ran at **5,722 tok/s**. Decoding until the last request ended or hit its limit gave **4,546 useful tok/s**. Counting all outputs and including input processing gave **1,664 tok/s**.

**NInfer with MTP finished first.** It processed the entire list in 34.47 seconds, less than MFlashKV spent on prefill and setup alone. It delivered 6.5% fewer tokens and six more replies reached EOS. Even without drafting, NInfer finished in 46.90 seconds. On this short workload, the 5,722 tok/s peak does not predict the fastest complete run.

With an eight-request limit on SGLang, MTP cut elapsed time by 22% and DFlash2 by 8% compared with ordinary decoding. Allowing 32 ordinary requests was faster still at 71.57 seconds. The 128-way MFlashKV run finished 13% sooner than that and delivered 1.2% more output tokens.

[Aggregate](short-batch.csv) · [Per-response lengths, hashes and cycle checks](short-replies.csv) · [NVMe batch](natural/finishshort.json)

## Can a faster GPU engine finish the same 80 GiB list sooner?

The [GPU-only comparison](THROUGHPUT.md#how-long-until-the-last-reply) keeps the runtime and checkpoint fixed. We also wanted to know how those times compare with a different engine on the same card. We chose the two long-context completion lists that exceed GPU memory as a batch but fit as individual requests.

Every run uses the same post-trained Index queries, converted for each engine, with the same ordered input tokens, assignment first, greedy generation and a 4,096-token cap. Each row processes one complete list in a new loaded engine with no warmup prompts. The GPU-only NInfer scheduler can run up to three requests at 256K or one at 512K. It can admit new requests as slots become available. MFlashKV admits all requests at once. We measure time from submission to the last reply, including input processing. That lets us compare complete systems with different quantization, prefill kernels, schedulers and page selection.

| List | Engine | Draft | EOS | 400–600 words | Cycle flags | Output tokens | Wall (s) | End-to-end tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 256K | NInfer | None | 31/32 | 3 | 0 | 64,358 | 356.1 | 180.7 |
| 32 × 256K | NInfer | MTP | 28/32 | 1 | 0 | 78,004 | 332.3 | 234.7 |
| 32 × 256K | NInfer | DFlash2 | 26/32 | 2 | 0 | 74,521 | 335.1 | 222.4 |
| 32 × 256K | MFlashKV | None | 30/32 | 5 | 0 | 60,232 | 471.6 | 127.7 |
| 16 × 512K | NInfer | None | 12/16 | 0 | 0 | 40,561 | 423.5 | 95.8 |
| 16 × 512K | NInfer | MTP | 11/16 | 0 | 1 | 49,751 | 392.3 | 126.8 |
| 16 × 512K | NInfer | DFlash2 | 12/16 | 0 | 0 | 47,653 | 382.4 | 124.6 |
| 16 × 512K | MFlashKV | None | 13/16 | 0 | 0 | 47,227 | 512.2 | 92.2 |

**NInfer finished both lists sooner, even with drafting disabled.** At 32 × 256K it finished in 356 seconds without a draft and 332 with MTP. MFlashKV needed 411 seconds for prefill and setup alone. The 4.47× decode gain [within our runtime](THROUGHPUT.md#the-same-ordered-requests-in-gpu-memory) comes from fitting the whole batch on one GPU with NVMe. It does not establish a speed advantage over another engine.

At 512K, all three NInfer configurations and the GPU-only SGLang run served one prompt at a time. MFlashKV kept all sixteen active together until the first EOS.

![Time to process the same sixteen prompts through the last answer on one RTX 5090](../../figures/system/list-wall.png)

The NInfer generation intervals never overlap at this length. We sum the time from first token to completion. For SGLang we use the [batch decode timers](memory/completion.csv). Input and setup cover the remaining wall time, including scheduling. Segment labels round to whole seconds. Decode rates exclude the first token and EOS.

Concurrent decode recovered 80 seconds against NInfer without drafting but input and scheduling cost an extra 168 seconds. At 256K the NInfer scheduler can overlap requests, so summing per-request latencies would double-count time.

The first 512K MTP answer repeated a list until the token limit. A single 24-token span occurred 56 times. The thirteenth restarted the briefing and repeated much of its opening. The last 512K DFlash2 reply reached EOS but reused much of an earlier draft. All four 512K runs missed the length band on all 16 inputs.

We count whitespace-separated words in the full generated reply, including any planning and draft text. The prompt disables reasoning. The length column counts replies within 20% of 500 words. Cycle flags detect exact repetitions and miss some lists and unfinished text. A high rate can include excess output. The [same two failures at 512K](THROUGHPUT.md#how-long-until-the-last-reply) remain in the main NVMe result.

[Totals](memory/list-engines.csv) · [NInfer per-request measurements](memory/list-replies.csv) · [MFlashKV per-request checks](memory/completion-checks.csv) · [Reproduction archive](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.4.0/replay.tar.gz)
