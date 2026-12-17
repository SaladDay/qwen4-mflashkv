# Where does a decode step go at 8 × 1M?

[Model comparison](README.md) · [Profile commands](../../benchmarks/JOINT.md#profile-eight-1m-requests) · [Trace records](profile/) · [Analyzer](../../benchmarks/profile_decode.py)

**Less traffic helps until the GPU stops waiting.** With the same Shared checkpoint and fixed input tokens, early selection cut the number of pages read from 90,141 to 810 in 40 profiled steps. Read volume fell by **a factor of 111**. The separately timed step fell from **17.92 to 13.26 ms** (−26%). Moving to a different model changes the answer. During Aligned generation without a bonus, exposed reads still took **4.88 ms per step**, or **31% of the graph**.

![Elapsed GPU graph time and exposed reads for five physical 8 × 1M replays.](../../figures/joint/exposed-reads.png)

Numbers on the bars are GPU graph times during profiling. Red measures exposed reads. The timed step includes work outside the graph and uses a later window.

## How much data still moves?

On [fixed next-token inputs](storage/pairs.csv), the Shared checkpoint reduced SSD reads from 8.80 to 0.078 MiB per step by moving from unrestricted sparse selection to one early read. Both runs used the same weights. Each step generated scores for all eight rows. This is a reduction in **miss traffic**, measured over 255 steps.

The attention layers still use the selected KV. Across eight requests, 512 historical pages per request and ten layers, those pages represent **160 MiB of KV per step**. Most come from GPU memory. The first scan still covers about **2.50 GiB of compressed keys** per step. Each layer reads one 128-byte FP8 key per four-token block across 1,048,064 tokens in each row. Those are logical volumes. Cache reuse, repeated accesses and intermediate buffers affect physical memory traffic.

The [throughput benchmark](../native/decode.csv) uses **greedy generation**. The earlier frozen-backbone L−3 run read 11.64 MiB per step and took 15.17 ms (527 tok/s). Frozen with the resident scoring kernel reached 548 tok/s at 11.36 MiB per step. Shared read 0.388 MiB and took 12.56 ms (637 tok/s). Compared with the earlier 527 tok/s run, the change in step time was **2.61 ms**. All eight requests delivered every timed token, including [two answers caught in a loop](READS.md#repeated-text-at-1m). Setting the bonus to zero increased traffic to 4.87 MiB per step. Throughput moved from 637 to 628 tok/s (−1.4%). We saw no periodic suffix in that run. The original on-demand system read 30.79 MiB at 331 tok/s. Aligned without a bonus read **26.27 MiB** at **427 tok/s** (18.73 ms per step).

These comparisons change more than the read schedule. They include training, the scoring kernel and differences in generated tokens. The next experiment keeps the model and token inputs fixed to isolate the cost of on-demand access.

## Read overlap

The three greedy replays use the same eight prompts as the throughput measurement. Removing the residency bonus can change the output and subsequent KV requests. The two forced replays use identical inputs and target tokens from the language-modeling test. The first replay uses Aligned with no residency bonus. The other four use the same Shared checkpoint. Each uses the same 2.375 GiB GPU KV pool and one RTX 5090. We profile steps 51–90. Steps 101–255 run after the profiler stops and provide a separate step time. Each amount below is per step, summed across all eight requests and ten sparse layers.

| Replay | Profiled MiB | Read ms | Overlap | Exposed ms | Tail ms | Timed MiB | Timed step ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned, no bonus | 20.360 | 8.909 | 45.2% | 4.879 | 4.755 | 27.578 | 19.93 |
| Greedy, +0.15 | 0.240 | 1.022 | 96.8% | 0.033 | 0.000 | 0.638 | 13.26 |
| Greedy, no bonus | 5.285 | 3.926 | 84.2% | 0.622 | 0.518 | 5.827 | 13.64 |
| Forced, early | 0.079 | 0.686 | 97.4% | 0.018 | 0.000 | 0.079 | 13.26 |
| Forced, on demand | 8.803 | 5.080 | 0.0% | 5.080 | 5.080 | 8.747 | 17.92 |

A read starts with GPU submission and ends when the device finishes polling and records completion. We intersect that interval with the union of the other graph kernels, excluding read and write operations. **Exposed** counts time inside the read window with no overlapping model or cache kernel. **Tail** counts only its final stretch after the last such kernel. Both include queue overhead. Neither measures SSD media latency in isolation.

In the Shared replay with fixed tokens, exposed read time fell by **5.06 ms**. The rest of the graph took 11.47 ms on demand and 11.74 ms with prefetch. The latter includes an early index pass. Around 11 ms of GPU work and scheduling remained even when almost all reads were hidden. This test changes both the pages selected and the time of submission. The [32 × 256K control](README.md#how-much-of-the-read-can-we-hide) changes submission time alone.

For Aligned, **4.76 of the 4.88 exposed milliseconds** came at the ends of read windows. The first two sparse layers accounted for 1.83 ms of exposed time, about 37% of the total. Every sparse layer exposed some read time. The 155 later steps read more data on average. They are a different part of the answer, so we do not subtract profiled kernel times from the later wall times.

## GPU time by operator

Times are milliseconds per decode step. The **active** column measures the union of the intervals for each family. Active columns can overlap across families. The **only** columns assign time to a family when no other non-I/O family is running. We report their shared intervals once under Concurrent. Exposed reads and the remaining gaps complete the graph span. They include polling and scheduling costs. Other gaps also include writeback without concurrent computation.

| Family | Aligned active | Aligned only | Shared +0.15 only | Shared zero only | Forced early only | Forced on demand only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MoE | 2.541 | 0.676 | 0.694 | 0.690 | 0.757 | 1.000 |
| FP8 linear | 3.337 | 2.115 | 2.141 | 2.123 | 2.145 | 2.685 |
| Other GEMM | 2.435 | 0.371 | 0.326 | 0.366 | 0.325 | 0.406 |
| Indexer | 3.917 | 2.028 | 2.132 | 2.042 | 2.136 | 2.398 |
| Sparse attention | 0.220 | 0.203 | 0.209 | 0.207 | 0.209 | 0.172 |
| GDN | 0.306 | 0.206 | 0.217 | 0.204 | 0.215 | 0.301 |
| KV management | 0.235 | 0.035 | 0.030 | 0.035 | 0.030 | 0.198 |
| Other | 2.293 | 1.293 | 1.260 | 1.286 | 1.260 | 1.471 |
| Concurrent | — | 4.007 | 4.255 | 4.049 | 4.409 | 2.396 |
| Read exposed | — | 4.879 | 0.033 | 0.622 | 0.018 | 5.080 |
| Other gaps | — | 0.146 | 0.232 | 0.165 | 0.248 | 0.440 |
| Total | — | 15.958 | 11.531 | 11.789 | 11.753 | 16.548 |

* **MoE** includes the routed Marlin experts, routing, sorting and combination. Separate pointwise operations remain in Other.
* **FP8 linear** covers 71 CUTLASS projections and their activation quantization. Other GEMM includes non-FP8 matrix products and split-K reductions. Small projections for query preparation and routing are counted with matrix products.
* **Indexer** covers query and key preparation, the full compressed-key scan, resident scoring, the residency bonus and top-k selection. KV management includes the page planner, lookup and tail update.
* **Sparse attention** covers the QSA attention and merge kernels and fused Q/K normalization. GDN covers the recurrent kernel, convolution and layer normalization. The remaining operators include embeddings, residual mixing and pointwise kernels.

The graph span runs from its first GPU kernel to its last. It excludes host dispatch, token handling outside the graph and most synchronization. Tracing individual CUDA Graph nodes can change execution time. We use the separately timed runs for throughput.

## Is the GPU waiting on memory?

We sampled [Nsight Systems GPU metrics](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics-sampling) at 50 kHz on an otherwise idle card. The sample counts below refer to greedy decode with Aligned and no bonus. The graph row covers all samples inside graph spans. For each individual family, that family alone must occupy the interval from the preceding sample through the next. This favors longer kernels. Fewer than 100 samples are omitted.

| Interval | Samples | SM active | SM issue | Tensor active | DRAM read | DRAM write |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Graph | 31,904 | 41.7% | 6.6% | 9.0% | 33.0% | 2.2% |
| FP8 linear | 1,250 | 54.6% | 4.6% | 44.8% | 47.6% | 1.0% |
| Indexer | 1,904 | 72.3% | 12.4% | 4.1% | 66.2% | 2.3% |
| Concurrent | 238 | 71.3% | 13.3% | 11.0% | 63.0% | 3.6% |

SM active counts cycles with a warp in flight. Tensor active measures tensor-pipeline activity. The DRAM columns measure the fraction of cycles spent reading and writing on the memory interface. These are device-wide measurements. They include any concurrent I/O and cannot attribute each byte to a single operator. A high SM active percentage alone does not imply saturated arithmetic.

**Aligned still benefits from earlier or fewer reads.** Its indexer is also substantial. Index work ran for 3.92 ms per step, FP8 linear for 3.34 ms and MoE for 2.54 ms. Sparse attention itself took only 0.22 ms. These times overlap. When the indexer ran alone, DRAM reads occupied 66% of cycles and tensor activity was 4%. For isolated FP8 linear work the corresponding figures were 48% and 45%. This points to different constraints in the large key scan and the matrix products. The counters do not establish one device-wide bandwidth or compute ceiling.

For Shared with the bonus, removing the remaining exposed reads could save at most 0.033 ms within this trace if all other intervals stayed fixed. Further reducing traffic there has little value for speed. That configuration also repeated text in long responses. We therefore tested [one read policy on Aligned](READS.md#reducing-the-cost-of-a-free-page-choice) and kept answer quality in the decision.

[Aligned](profile/memaligned/) · [Shared, +0.15](profile/memdecode/) · [Shared, no bonus](profile/memzero/) · [Forced, early](profile/memearly/) · [Forced, on demand](profile/memnative/)
