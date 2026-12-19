# Where does the GPU spend its time?

[Index results](README.md) · [Reproduce the traces](../../benchmarks/PERFORMANCE.md#separate-overlap-from-traffic-reduction) · [GPU timelines](profiles/) · [Layer intervals](layers.csv)

We captured 40 consecutive decode graphs with Nsight Systems. Each graph generates one new token per active request and includes ten sparse layers. After stopping collection we timed another 155 synchronized steps. The traces explain *where* the time goes. The [throughput measurements](THROUGHPUT.md) use separate unprofiled processes.

## Does issuing reads earlier help?

We fixed the continuation tokens in 32 × 256K and changed one operation. The normal runtime submits reads at L−3. The [delayed control](../../benchmarks/late-read.patch) uses the same planning algorithm but submits the reads only when attention needs the result. Both use the Index weights, FP8 dispatch, layer prefill, feedback and a 3.5 GiB GPU pool. The trace contains 400 read intervals per run.

Across the 155 steps after collection, early submission reduced the step time from **21.56 to 16.51 ms** (1.31× the decode rate). Both runs made 25,395,200 lookups. The early run missed 550,762 times and the delayed run missed 553,243 times, or **13.88 and 13.94 MiB per step**. The difference in volume was 0.45%. The input and forced token digests match. The predicted tokens and actual miss counts differ between the two processes. This comparison holds the history and selection algorithm fixed without assuming identical page addresses.

The 40 profiled steps show why. Early reads took 6.87 ms per graph, slightly longer than the 6.71 ms for delayed reads. **4.99 ms overlapped other work.** The exposed interval fell from 6.71 to 1.88 ms and the whole graph shortened by 5.08 ms.

| Submission | MiB per step | Read interval (ms) | Overlap | Exposed (ms) | Graph (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [At attention](profiles/p3delay256/summary.json) | 14.39 | 6.71 | 0% | 6.71 | 19.79 |
| [Three layers early](profiles/p3ahead256/summary.json) | 14.34 | 6.87 | 72.7% | 1.88 | 14.72 |

![Read duration by sparse layer, split into covered and exposed time](../../figures/system/read-overlap.png)

The two colors split each layer’s average read duration. We measure from the start of the issue kernel through the end of completion. An interval is covered wherever a model or page-management kernel runs alongside it. Time when no such kernel is active is exposed. Both figures include GPU queue overhead. SSD service time in isolation is not directly measured.

## What limits decode at 8 × 1M?

**Choosing pages took more GPU time than reading them on the critical path.** With Index and feedback, the GPU spent 4.41 ms per graph on index operations, including 1.88 ms scanning the compressed index and 1.87 ms between finishing that scan and starting the read. Attention on the chosen pages took 0.22 ms. With a million tokens per request, each of the eight rows can have about 262,000 four-token pages to rank.

The SSD read interval was 4.31 ms, of which 2.76 ms overlapped other work. The remaining **1.55 ms** occupied 13.8% of the 11.24 ms graph. Even removing that interval entirely would give only about **1.16×** the graph rate if the rest of the schedule stayed unchanged. On the separate 32 × 256K greedy trace, more rows competed for reads and 4.62 ms of 16.53 ms remained exposed.

The 1M trace averaged 47.7% of peak DRAM read bandwidth, 63.4% SM activity and 6.3% tensor activity. The counters measure the **whole GPU**. The [summarizer](../../benchmarks/profile_decode.py) groups samples by the active compute or page-management kernels. The `exclusive_ms` and per-family counter labels allow concurrent I/O. We keep samples whose previous and next timestamps lie within the same labeled interval.

When the indexer was the only compute family active, DRAM reads averaged **66.9%** of peak across 1,907 samples. Discarding every sample whose interval from the preceding to the following timestamp intersected an `issue`, `finish` or `complete` kernel left **1,432 samples at 88.9%**. The FP8 projection result was unchanged at **95.1%** across 532 samples. This selection favors long kernels. Neither average describes the bandwidth of a kernel running in isolation. The [isolated FP8 projection counters](COMPUTE.md#fp8-projections) identify a specific memory-bandwidth problem that the smaller tiles improved.

The two 1M runs below used the same Index weights, 2.375 GiB page pool and prompts. Both used greedy decoding, so their output histories can diverge. Times are milliseconds per graph.

| Runtime | MoE | FP8 Linear | Other GEMM | Indexer | Sparse attention | Exposed read | Graph |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [v0.3 configuration](profiles/p3trace1m/summary.json) | 2.49 | 3.34 | 2.43 | 4.27 | 0.22 | 3.23 | 14.50 |
| [FP8 tiles, layer prefill, feedback](profiles/p3dualx1m/summary.json) | 2.57 | 1.47 | 2.43 | 4.41 | 0.22 | 1.55 | 11.24 |

Each kernel family contributes the union of its intervals within a graph. The indexer, experts and projections can run at the same time. Adding the columns overcounts that work. The [summary](timeline.csv) also reports the full graph duration, measured reads and GPU counters. The per-trace JSON files count time shared by multiple compute or page-management families in a separate bucket.

## Shorter histories at high concurrency

At **128 × 32K**, the exposed time fell by **117.1 ms**. The whole graph shrank by 117.0 ms. The remainder of each graph, including gaps outside reads, took about 21 ms in both cases. Expert time stayed at 6.65 ms. Almost all the change in graph duration can be accounted for by the reduction in exposed reads.

| Index read policy | MiB read per profiled step | Time in reads (ms) | Covered | Exposed (ms) | Graph (ms) | Timed step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Fixed bonus](profiles/p3fullx32/summary.json) | 367.5 | 134.28 | 6.6% | 125.43 | 146.31 | 144.63 |
| [Queue limit](profiles/p3limitx32/summary.json) | 40.0 | 16.38 | 30.2% | 11.43 | 32.64 | 34.52 |
| [Feedback](profiles/p3dualx32/summary.json) | 41.9 | 17.94 | 53.5% | 8.35 | 29.27 | 29.71 |

The explicit queue limit moves slightly less data. Avoiding a second selection pass lets the GPU issue reads earlier. Summed across ten layers, the time from finishing the early index scan to issuing a read fell from 5.76 to 0.76 ms per step. The time available for overlap before final selection finished grew from 5.07 to 9.87 ms. Although the read intervals are longer, less of that time is exposed. The policies can change the generated tokens. For a direct measure of early issue at fixed input and output history, use the forced comparison above.

## What is left to optimize in prefill?

We profiled the first of the [32 × 256K reports](generation/finish4dual.json) with the Index checkpoint, a 3.5 GiB page pool and layer prefill. We captured chunks 14–17 of 32, counting from zero. Each chunk contains 8,192 tokens. The entire prompt’s ten sparse layers fit in the pool. The GPU still writes **80 MiB** of KV per chunk to NVMe to make room for later requests.

The four chunks span **439.56 ms per chunk** on the GPU timeline. The table shows active time and the portion with no other recorded GPU operation running. Times for concurrent operations overlap.

| Operation | Active (ms) | Alone (ms) |
| --- | ---: | ---: |
| NVMe write issue and completion kernels | 117.41 | 3.38 |
| Marlin expert matrix multiplies | 94.75 | 52.82 |
| BF16 matrix multiplies (`Kernel2`) | 62.21 | 43.88 |
| Page lookup, sparse attention and output gate | 51.28 | 51.16 |
| CUTLASS FP8 matrix multiplies (`device_kernel`) | 41.51 | 25.92 |

**97.1% of the write kernels’ time overlapped other GPU operations.** We recorded 40 launches each of `issue` and `finish`. Their intervals do not overlap each other. Subtracting 3.38 ms from 117.41 ms gives 114.03 ms covered by other work per chunk. This measures concurrency. Overlapping kernels can still compete for hardware. It does not measure SSD service time or the latency of decode reads. The trace also had 44.47 ms per chunk without a running GPU kernel or copy. The trace alone cannot attribute those gaps to host work, synchronization or profiling overhead.

The sparse attention row includes `_resolve_prefill_slots`, `_sparse_gqa_chunk_prefill` and `_fused_sigmoid_mul_kernel`. Even eliminating all three, with the rest of the schedule unchanged, would remove only **11.7%** of this interval. We wanted at least 15% less time for *complete prompt preparation* before replacing that path. We kept the existing attention kernel. This sample excludes the rest of the prompt and the extra layer passes needed for 1M. We instead tested [reusing the existing page layout at 128 × 32K](README.md#one-pass-at-128--32k), where the older path still rebuilt a KV buffer for every chunk.

[Kernel times](prefill-cost/by-name.csv) · [Relative GPU intervals](prefill-cost/kernels.csv.gz) · [Capture digest](prefill-cost/source.sha256) · [Recount on CPU](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.4.0/replay.tar.gz)

## How to inspect the evidence

Each [decode profile](profiles/) contains the checkpoint, prompts by hash, measured step times, page counters, relative kernel intervals, sampled GPU metrics and a digest of the source capture. The [CPU summarizer](../../benchmarks/profile_decode.py) checks graph boundaries and the expected kernel counts. The [read interval calculation](../../benchmarks/overlap.py) pairs the first issue and completion around each sparse attention step. It excludes the later write from the read interval.
