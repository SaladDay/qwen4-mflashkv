# Post-trained Qwen4 Index on one RTX 5090

[Throughput and GPU-only comparisons](THROUGHPUT.md) · [Accuracy and long answers](ACCURACY.md) · [Coding and tool use](TASKS.md) · [Profiles](PROFILE.md) · [Compute](COMPUTE.md) · [Reproduction](../../benchmarks/PERFORMANCE.md)

## What transfers from MiniMax M4 to Qwen4?

[MFlashKV](https://github.com/MiniMax-AI/MFlashKV) lets a GPU start an SSD read before attention needs the result. Qwen4 interleaves recurrent computation with sparse attention. We keep recurrent state and compressed index keys on the GPU. Only the ten sparse attention layers store historical KV on the SSD. Their intervening computations give the drive time to return the next layer’s pages.

![Control and data paths for one sparse layer](../../figures/system/gpu-io.png)

**One page per NVMe command.** Each Qwen4 block holds four tokens × two KV heads × 256 values × two tensors (K and V). At one byte per value this is exactly 4,096 bytes. The [GPU page planner](../../src/qwen_pure_lru.cuh) checks MFlashKV’s LRU directory, picks slots for misses and produces an array of device addresses and page IDs. Each layer has its own directory shared by all active requests.

**One read decision per layer.** The [target indexer](../adaptation/README.md#what-the-query-learns) sees an early residual three layers before use. It combines its estimate with the last query. Qwen4 continues running its recurrent layers and experts. Meanwhile the [I/O stream](../../src/mflashkv_qwen4_local.cu) hands the miss list to MFlashKV. The final query can use cached pages and pages in flight. It cannot issue a second round of reads.

**Room for I/O on SM120.** We [size the Marlin and hidden-state mixing grids](../../runtime/prepare.py) for one fewer streaming multiprocessor. This leaves scheduling room for [MFlashKV’s CUDA code](https://github.com/MiniMax-AI/MFlashKV/blob/752f8fef93dd637f163ed78709604aada715d284/src/cuda/local.cuh) to write the submission queue, ring the doorbell and poll completions. The [Shared driver](https://github.com/MiniMax-AI/MFlashKV/pull/27) reserves the queue while Linux owns the controller. Payloads pass through 1,024 host DMA slots. The GPU copies the completed pages to its cache. No CPU thread needs to submit each command.

At 32 × 256K, [issuing the same kind of reads earlier](PROFILE.md#does-issuing-reads-earlier-help) cut exposed time by 4.83 ms per step. The measured comparison changes the time of submission. We used the same GPU-driven transport in both arms, so this experiment cannot assign a speedup to replacing a CPU driver.

## How much history is active?

In the [largest timing run](decode/dualcap16.json), all 16 requests decoded together. Each prompt had 1,047,552 tokens, giving **16,760,832 tokens** in one batch. Qwen4 stores one 4 KiB FP8 page per four tokens at each of ten sparse layers. That is **159.84 GiB** of prompt KV. The GPU page pool was 1 GiB. The compressed index, recurrent state, model weights and working buffers occupy other GPU memory.

A layer selects 512 complete pages per request plus any partial tail. Over the 245 timed steps the page planner made 20,070,400 lookups. With a fixed bonus it missed 3,169,519 times. With feedback it missed 643,161 times. All 16 requests contributed a token in every measured step. This measures live history and sparse retrieval. Each token attends to a small subset of the 159.84 GiB.

**We treat 16 × 1M as a capacity stress test.** In a [separate run to completion](ACCURACY.md#capacity-stress) one answer repeated a 419-character passage. Across 16 answers the rate fell to 582 non-padding tokens/s as slots emptied. This count includes repeated text.

## What changed?

The [post-training study](../adaptation/README.md) selected **Index**. We trained the query rows of ten existing index projections on 998 windows with 144 million frozen prefix tokens and 651,383 scored continuation positions. Each projection learned from the teacher at two points, when predicting pages three layers early and when selecting pages at attention. The student had access only to KV that survived the simulated cache updates. Other Qwen4 weights stayed frozen. The [training recipe](../../training/joint/ADAPTATION.md) describes the objectives and how training differs from concurrent inference.

This study keeps the [same Index weights](models.json) and changes how the GPU spends its memory and I/O budget.

With 128 requests at 32K, a decode step can ask for **655,360 pages** across the ten sparse layers. Most are already in GPU memory. Even a 14% miss rate would leave over 350 MiB of random reads to serve before attention. These requests share one SSD queue. We use the previous step's miss count to adjust the next priority of resident pages. Each layer needs one FP32 value.

![One GPU and the same Index checkpoint with and without read feedback](../../figures/system/index-throughput.png)

The arrows compare a fixed cache bonus with feedback. We keep weights, input order, prefill schedule, GPU pool and arithmetic settings the same. Each step emits one token per request. All requests remained live for the 245 timed steps. The batch column also includes input processing, setup and warmup.

| Requests × input | GPU pool (GiB) | Read per step (MiB) | Decode step (ms) | Full batch (s) |
| --- | ---: | ---: | ---: | ---: |
| 128 × 16K | 3 | 276.5 → 43.0 | 114.97 → 29.88 | 186.9 → 166.4 |
| 128 × 32K | 3 | 354.7 → 43.9 | 142.41 → 30.89 | 349.7 → 321.1 |
| 32 × 256K | 3.5 | 51.2 → 19.9 | 27.38 → 17.36 | 418.5 → 415.9 |
| 56 × 256K | 1.25 | 250.0 → 36.9 | 101.51 → 27.31 | 988.1 → 966.4 |
| 8 × 1M | 2.375 | 13.4 → 5.1 | 14.57 → 12.00 | 561.8 → 561.5 |
| 16 × 1M | 1 | 50.5 → 10.3 | 30.80 → 17.72 | 1,248.7 → 1,244.6 |

Decode throughput matters most when the batch stays busy. On 128 × 32K, feedback alone cut the time to process the prompts and generate 256 slots from 350 to 321 seconds. At 8 × 1M the two batch times are within a second of each other because preparation dominates.

The workload determines the benefit. At **128 × 32K**, the graph has long waits for reads. Feedback raises throughput from 899 to 4,144 tok/s. At **8 × 1M**, fewer requests compete for the SSD. The same change raises throughput from 549 to 666. At **1 × 4K**, the entire working set is already on the GPU. Smaller projection tiles raise throughput from 125 to 170.

### What if we fetch pages only at attention?

We ran the same Index checkpoint on the **same SSD** with the same input IDs, GPU pool, FP8 projection kernels and layer prefill. On-demand selection uses the current query and waits for all misses. The fixed policy adds L−3 prefetch, a constant cache bonus and final selection over available pages. Feedback adjusts that bonus at each step. Each cell shows **tok/s** followed by **MiB read per step**.

| Active KV | On demand | L−3, fixed | L−3, feedback | Decode vs on demand |
| --- | ---: | ---: | ---: | ---: |
| 32 × 256K · 80 GiB | [611 · 109.2](decode/demand256.json) | [1,169 · 51.2](decode/layer256.json) | [1,844 · 19.9](decode/dual256.json) | 3.02× |
| 8 × 1M · 79.96 GiB | [358 · 31.3](decode/demand1m.json) | [549 · 13.4](decode/layer1m.json) | [666 · 5.1](decode/dual1m.json) | 1.86× |

These gains include a change in page selection. The [fixed-history profile](PROFILE.md) isolates early issue. With only 256 output slots, prefill dominates the end-to-end result. Batch time fell from 424.7 to 415.9 seconds and from 564.0 to 561.5 seconds, respectively.

### What if everything fits in GPU memory?

We used the same Index weights, card, FP8 projection kernels, 8,192-token chunks and ordered requests. Both batches had 5 GiB of prompt history. The [GPU-only run](decode/hbmshort16.json) kept all of it in VRAM. The [NVMe run](decode/tilesshort16.json) kept 3.5 GiB in its GPU pool and used L−3 prefetch with a fixed cache bonus.

| Batch | GPU only (tok/s) | NVMe (tok/s) | NVMe / GPU only | MiB read per step |
| --- | ---: | ---: | ---: | ---: |
| 32 × 16K | 2,626 | 2,768 | 105.4% | 4.95 |
| 8 × 64K | 1,005 | 966 | 96.1% | 2.17 |

The two rates include actual page reads as well as changes in page selection and attention kernels. For the share of read time hidden by computation, see the [matched-traffic comparison](PROFILE.md). The [full table](THROUGHPUT.md#the-same-ordered-requests-in-gpu-memory) includes the separate batch times and GPU memory settings.

### Compared with the previous release

The previous comparison isolated the read policy. Here we compare the two full releases. Each pair uses exactly the same Index tensors, ordered token IDs, page pool and output budget. The newer runtime also changes the FP8 dispatch and prefill schedule. At 48 and 56 requests it uses smaller prefill chunks.

| Batch | Chunk (tokens) | Decode (tok/s) | Decode ratio | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| 32 × 256K | 8,192 | [1,139](../native/decode/index256.json) → [1,844](decode/dual256.json) | 1.62× | 487 → 416 |
| 48 × 256K | 8,192 → 4,096 | [739](../native/decode/indexwide48.json) → [1,953](decode/dualwide48.json) | 2.64× | 787 → 653 |
| 56 × 256K | 4,096 → 2,048 | [545](../native/decode/indexpeak56.json) → [2,051](decode/tightdual56.json) | 3.76× | 1,208 → 966 |
| 8 × 1M | 8,192 | [531](../native/decode/index1m.json) → [666](decode/dual1m.json) | 1.26× | 1,181 → 562 |
| 12 × 1M | 4,096 | [570](../native/decode/indexwide12.json) → [843](decode/dualwide12.json) | 1.48× | 2,805 → 937 |

The largest wall-time gain came at **12 × 1M**. The GPU pool held one sparse layer of one prompt. Reordering prefill cut KV reads during preparation from **4,729 GiB to 1.25 GiB**, including the initial decode pages. The new run still wrote nearly 120 GiB of prompt history. Reusing pages this way is why the batch finished in about a third of the time.

## What does the comparison measure?

| Question | Hold fixed | Change |
| --- | --- | --- |
| [Does post-training help?](ACCURACY.md) | Early reads, feedback, kernels and GPU pool | Native to Index |
| [How much does the read policy buy?](paired-decode.csv) | Index, kernels, prefill, prompts and GPU pool | Fixed cache bonus to feedback |
| [Can we shorten prefill?](#one-pass-at-128--32k) | Index, feedback, prompts, 3 GiB GPU pool and output cap | Page layout during prefill, then chunk size and temporary buffer |
| [Does overlap help?](PROFILE.md) | Same token history and matched read demand | Issue at L−3 or delay until use |
| [What does extra capacity buy?](THROUGHPUT.md) | Index, prompts, precision and GPU | GPU-only batches or one larger NVMe batch |
| [Which engine finishes a list first?](COMPUTE.md#can-a-faster-gpu-engine-finish-the-same-80-gib-list-sooner) | GPU, post-training update, ordered prompts and output caps | Weight format, scheduler, kernels, storage and draft method |
| [What about actual task completion?](TASKS.md) | Agent, tools, initial tasks and limits | Change one model or runtime choice at a time |

Prefetch can hide latency. Feedback can change which pages the model sees. KV offload also allows a larger batch, which amortizes compute. A speed ratio across batch sizes combines these effects.

**Cost of the trained weights.** We repeated the two 80 GiB tests with the untrained Native control and all the same runtime options. At 32 × 256K we measured [1,864](decode/control256.json) tok/s for Native and [1,844](decode/dual256.json) for Index. At 8 × 1M the rates were [669](decode/control1m.json) and [666](decode/dual1m.json). Index retained 98.9% and 99.5% of the respective rates. The large speed gains come from the runtime. We assess the query update on the [quality tests](ACCURACY.md) and [agent tasks](TASKS.md).

### Task outcomes

The [earlier baselines](../agents/README.md) and [current agents](TASKS.md) use the same 100 coding issues and 200 BFCL long-context tool episodes. We ran one greedy attempt per case with no other model as judge. The coding harness tests the final state of the working tree, including patches left at a time limit. The stricter column also requires the model to submit its change.

| Weights | Runtime | Coding tests / 100 | Submitted + passed / 100 | BFCL / 200 |
| --- | --- | ---: | ---: | ---: |
| Original | On demand | 69 | 36 | 132 |
| Native | Earlier fixed bonus | 70 | 32 | 129 |
| Distill | Earlier fixed bonus | 63 | 32 | 131 |
| Index | v0.3 | 73 | 34 | 130 |
| Index | FP8 tiles, fixed bonus | 71 | 32 | 125 |
| Native | FP8 tiles, feedback | 71 | 31 | 126 |
| **Index** | **FP8 tiles, feedback** | **66** | **35** | **137** |

Relative to the original model on demand, the current configuration gained 15 BFCL episodes and lost ten, gained ten coding issues and lost 13. These are system comparisons. Only the last two rows hold the new runtime fixed while changing the weights. That pair gives a mixed result, with 11 more BFCL passes and five fewer coding passes for Index.

### Which results should guide a workload choice?

Start with **128 × 32K** for throughput or **32 × 256K and 8 × 1M** for the 80 GiB operating points. On the latter two batches, Index completed **37/40** long answers before the limit, with no obvious loop on inspection. Relative to the original model on demand, PPL rose 0.12% and 0.76%. Short answers, packed questions and unconstrained generation test different behavior. [All quality results](ACCURACY.md) include the task definitions and per-prompt uncertainty.

We would reserve **56 × 256K and 16 × 1M for stress testing**. At 56 requests, the new read policy lost eight exact answers out of 256 on average across two runs. At 16 × 1M, both the original and Index sometimes slipped into long enumerations or repeated passages. [Giving the assignment last](ACCURACY.md#sampling-and-instruction-position) helped both models finish. At that size one incomplete answer can hold the entire batch open.

## Measurement conditions

We used a single **32 GB GeForce RTX 5090** with a 575 W power limit and a dedicated test partition. The GPU submitted and polled its NVMe requests through the [Shared driver](https://github.com/MiniMax-AI/MFlashKV/pull/27). The SSD used a 4 MiB DMA staging pool in host memory. The host held no second KV cache. The N-gram table and input embeddings used separate host memory.

We measured the GPU work and NVMe traffic on the same card, one benchmark at a time. We used other cards for training, kernel screening and most mapped-store quality checks. The mapped long-answer study and agent tests use the [agent image](../../benchmarks/agents/image.txt). The [128 × 32K prefill follow-up](#one-pass-at-128--32k) uses the primary card and [main image](../../runtime/README.md) for both the mapped checks and the NVMe runs, with the storage target closed during the mapped checks. The two images use different SGLang builds. We keep the build fixed within each comparison. No mapped run contributes to the physical NVMe throughput columns. Raw requests and generated text stay private. The [release assets](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.4.0) include the Index update, numeric attention page records and code for the comparison experiments. [Checksums](SHA256SUMS) cover all six assets.

The fixed window measures a busy batch. For decisions about a specific workload, use the [actual stopping rates](ACCURACY.md#what-is-the-rate-when-requests-end) and [64 replayed coding requests](TASKS.md#replay-on-physical-nvme) as well. A few long answers can leave most of the batch idle.

## One scalar per sparse layer

Index uses the [post-trained queries](../adaptation/README.md) twice. At L−3 the trained indexer combines its early prediction with the last actual query, then ranks all eligible pages. While the GPU computes the intervening layers, the storage queue fetches the missing pages from this forecast. At L the current query selects from all available pages, including those in flight. Attention waits for outstanding reads. A page missed by both the cache and the forecast cannot contribute at this step.

At high concurrency, every request competes for time on the same SSD. A fixed cache bonus does not account for queue pressure.

### Measuring the read budget

The baseline traces give a useful scale. At 8 × 1M, reading 13.38 MiB took 7.04 ms in aggregate across ten layers. The window for useful overlap, from issue to the end of page selection, was 3.94 ms. Linear scaling would allow roughly 24 pages per request and layer. At 32 × 256K, the corresponding estimate was 13. These estimates include fixed costs. They describe one machine.

We chose **16 pages per request per layer** (64 KiB) as a common target. We cap the target at 1,023 pages per layer across the entire batch. One slot of the depth-1,024 queue stays free. This is an average read target. A layer can read more if the current token needs a different part of the history.

### Assigning each cold read explicitly

We first enforced an explicit budget. For each request we compared the highest-scoring cold page against the weakest resident alternative, the second best against the second weakest and so on. Dividing by the sum of the original top-512 scores made the gains comparable across requests. We allocated reads by descending gain. Reads needed to fill the selected set always took priority, even when they exceeded the budget.

Computing the alternatives required a second top-512 selection over the prefix. With up to 1,023 reads across the batch, the 32 × 256K run gained 10%. At 8 × 1M this limit hardly changed traffic, yet throughput fell from 549 to 450 tok/s.

A tighter budget of 16 reads per request improved the 32-way result again. It still paid for an additional scan, including when there was little work to share. Both alternatives are isolated in the reproduction archive.

### Feedback without a second selection

After a layer has planned a read, the GPU knows how many pages missed. Use that count to update the next token’s decision. For batch size *B*, each sparse layer starts with an extra price of zero.

```text
target = min(16 × B, queue_depth − 1)
price  = max(0, price + (misses − target) / (512 × B))
```

One price unit equals the mean score in each request's row, with the existing floor of 0.1. Before selecting the next 512 pages, the GPU adds `(0.15 + price) × max(row_mean, 0.1)` to the scores of resident pages. The 0.15 term is the original Index setting. If actual demand falls below the target, the extra preference decays. The GPU computes the update in the same stream as the read plan, before page writes can change the count.

The state occupies ten FP32 values per batch, **40 bytes**. It resets between batches. Each request can use a different share of the reads. We do not change the current query, the final ranking of available pages, the number of attended pages or the KV representation. The set of available pages can change, so identical model weights can produce different answers.

![Page volume and throughput for two 80 GiB workloads](../../figures/system/read-policy.png)

We used the same **post-trained Index weights**, FP8 dispatch, prefill method, input order and KV pool for all four rows of each comparison. On 32 × 256K, feedback read **19.9 MiB per step**, slightly more than the explicit 16-page policy at **19.4 MiB**. It still delivered **1,844 vs 1,527 tok/s**. At 8 × 1M the corresponding numbers were **666 vs 534 tok/s**. Both the time available for a read and the work spent choosing it matter.

The figure shows the first measurement of each configuration. [All paired changes](paired-decode.csv) · [New process repeats](repeat.csv) · [Decode records](decode/)

## Why prefill time falls

A million-token request holds nearly 10 GiB of FP8 KV across ten sparse layers. The compressed index stays on the GPU. A 2.375 GiB KV pool can hold the full history of two sparse layers of one request, or a much shorter window of all ten.

The usual loop sends a chunk through all 40 layers, then starts the next chunk. Each layer may choose pages from anywhere in the prefix. The same old pages can return from storage hundreds of times.

![Two orders of execution, with read volumes and setup times at 8 × 1M](../../figures/system/prefill-order.png)

We change the order of those loops. Two sparse layers span eight consecutive transformer layers. Run all 128 chunks of a request through this group, then reuse the same two GPU buffers for the next group. Chunks within a group stay in causal order. The next group reads the residual stream saved at the boundary. Each group writes its KVs to NVMe while the GPU continues to work. After five passes the engine loads the initial decode working set.

The grid shows one request. The totals cover all eight. The [chunk-first](decode/tiles1m.json) and [layer-first](decode/layer1m.json) runs both used the new FP8 dispatch and a fixed cache bonus. This isolates the prefill change. With the same compute kernels, KV reads fell from **1,523 to 2.37 GiB** and preparation fell from **1,180 to 558 seconds**. All 2.37 GiB came from loading the initial decode working set. The [v0.3 run](../native/decode/index1m.json) with the previous dispatch took 1,177 seconds to prepare. The run still produced 79.96 GiB of prompt KV. We count payloads from the page planner, excluding controller traffic and SSD-internal amplification.

The tradeoff is a reusable pinned host buffer for 8,192 BF16 values per token. It needs just under **16 GiB** at 1M and **4 GiB** at 256K. Its size depends on the longest request because the benchmark prefills requests serially. This is separate from the host N-gram table and the driver's DMA slots.

When all ten layers of a request fit, the new path needs no residual buffer. At 32 × 256K both paths read 3.50 GiB. Asynchronous writes and the change to the prefill attention path together reduced preparation from 479 to 412 seconds. We did not isolate these two effects.

We checked the implementation on two 65,536-token prompts with a deliberately small pool. At every boundary we checked the shape, dtype and values received by the next group. The recurrent state of the first layer survived the remaining passes in both trials. This tests state transfer. FP8 page packing, chunk size and the order of reductions can still change logits and subsequent text. With the same 16 teacher tokens per prompt, the three ungrouped repeats matched the reference top token at 26, 27 and 26 of 32 positions. The grouped runs each matched at 25 positions. We used a 64 MiB pool in this diagnostic. These [prefill checks](prefill.json) establish that the residuals cross the boundaries intact. We evaluate the generated answers [separately](ACCURACY.md).

### One pass at 128 × 32K

The batch holds **40 GiB** of KV, but a single request needs only **320 MiB**. We prefill requests one at a time, so the 3 GiB decode pool can hold all ten layers of the current prompt. There is no reason to rebuild a compact copy of its selected history at each chunk.

The [ordinary path](../../scripts/page_window.py) gathered FP8 pages into a temporary BF16 buffer and waited for KV writes. With `--layer-prefill`, the same pool serves attention directly. Writes run on the I/O stream. Once a prefix exists, the new chunk’s K and V also pass through FP8 before attention. That can change the model’s answer. We kept Index, read feedback, the GPU page pool, ordered inputs and 4,096-token output cap fixed.

| Prefill on NVMe | Chunk | Input + setup (s) | Decode (s) | Total (s) | Tokens emitted | 400–600 words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Repack](natural/crowddual128.json) | 2,048 | 301.1 | 51.4 | 352.6 | 118,200 | 69/128 |
| [In place](natural/passdual128.json) | 2,048 | 242.9 | 46.5 | 289.4 | 118,046 | 73/128 |
| [In place, smaller input buffer](natural/passwide128.json) | 4,096 | 197.4 | 54.5 | 251.9 | 121,259 | 69/128 |

The same-size comparison saved **19.3% of input and setup time**. It changes the attention inputs and scheduling together. At 4,096 tokens we [ran out of GPU memory](memory/gpu-attempts.csv) during a mapped preflight. We sized SGLang’s temporary input buffer for one prompt at a time. The runner still had 4,726,784 token slots during these full-answer tests. The two changes together saved **34.5%** of preparation time against the first row. The [experimental allocation](../../benchmarks/PERFORMANCE.md#prefill-on-the-128--32k-reporting-workload) assumes serial prefill. We keep it out of the default runtime.

All three runs reached EOS 128 times. No reply repeated a 24-token sequence. Many ran longer than the requested 500 words. The longest in the final run had 1,414 words. The faster prefill shortened the whole run by **28.6%** despite a longer decode. Useful decode rates through the last reply were 2,296, 2,538 and 2,223 tok/s. The [GPU-only comparison](THROUGHPUT.md#how-long-until-the-last-reply) finished in 363.7 seconds over seven batches, with 126,080 output tokens.

**What happens at fixed output length?** We repeated the [original matrix](decode/contextdual.json) with the [4,096-token configuration](decode/passrate4096.json), in the same order. Each run reserved 256 output slots per request and delivered all 31,360 tokens in the 245 measured steps at each length.

| Input | Input + setup (s) | Decode (tok/s) | NVMe batch (s) | GPU-only batches (s) |
| --- | ---: | ---: | ---: | ---: |
| 128 × 16K | 158.6 → 99.7 | 4,284 → 4,264 | 166.4 → 107.6 | [140.0](decode/hbmrelay16.json) |
| 128 × 32K | 313.1 → 196.5 | 4,144 → 4,133 | 321.1 → 204.6 | [259.2](decode/hbmrelay32.json) |

At 32K, both paths read 2.99 GiB to prepare decode. They read 43.91 and 43.80 MiB per decode step. The gain came during prefill. The 4K chunks retained **99.7%** of the fixed-window decode rate. The comparison with GPU-only batches also changes the attention path and concurrency.

**Does the FP8 prefill change quality?** We compared the first and last configurations on two separate sets. For fixed continuations we detached the NVMe target and used mapped pages on the same card and main image. The 128 prompts and all 32,640 scored positions match. PPL changed from [5.2684](prefill-cost/forced/pfcheckloss128.json) to [5.2561](prefill-cost/forced/pfcheckstage128.json), **−0.23%** (95% interval −0.48% to +0.01%).

On physical NVMe, all 1,024 packed answers parsed in both runs. Exact matches changed from [621](fresh/qa/qadual32.scores.json) to [618](fresh/qa/qapasswide.scores.json), a difference of −0.29 percentage points (−1.76 to +1.07). F1 went from 78.06 to 78.19, a change of +0.12 points (−0.96 to +1.12) before rounding. The intervals resample complete prompts. These checks show no clear loss on this set. They do not establish identical behavior.

[Per-run totals](prefill-cost/completions.csv) · [Individual responses by hash](prefill-cost/responses.csv) · [Forced tokens](prefill-cost/forced.csv) · [Paired question scores](prefill-cost/qa.csv) · [Reproduce](../../benchmarks/PERFORMANCE.md#prefill-on-the-128--32k-reporting-workload)
