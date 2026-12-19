# Decode rate at each batch size

[Index](README.md) · [Reproduce](../../benchmarks/PERFORMANCE.md) · [Paired measurements](paired-decode.csv) · [Repeat runs](repeat.csv)

## One NVMe batch

One RTX 5090 runs the post-trained Index model with the faster FP8 dispatch. The 4K runs, 1–32 requests at 16K and 8 requests at 64K use the original read policy. The small cases with zero reads hold the full history on the GPU. Some larger cases still read from storage. The other rows use feedback. For 128 requests at 16K and 32K we kept the ordinary prefill loop. Longer requests with feedback enable layer prefill. The [128 × 32K prefill experiment](README.md#one-pass-at-128--32k) keeps its own measurements so this table stays comparable to the read-policy controls.

| Requests × input | Active KV (GiB) | GPU pool (GiB) | MiB read / step | Decode tok/s | tok/s per request | Prefill + setup (s) | Batch time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1 × 4K](./decode/tilesroom4.json) | 0.04 | 4.5 | 0.00 | 170 | 170.4 | 1.5 | 3.1 |
| [4 × 4K](./decode/tilesroom4.json) | 0.16 | 4.5 | 0.00 | 581 | 145.1 | 1.3 | 3.0 |
| [32 × 4K](./decode/tilesroom4.json) | 1.25 | 4.5 | 0.00 | 2,802 | 87.6 | 9.9 | 12.8 |
| [96 × 4K](./decode/tilesroom4.json) | 3.75 | 4.5 | 0.00 | 5,207 | 54.2 | 29.8 | 34.5 |
| [128 × 4K](./decode/tilesroom4.json) | 5.00 | 4.5 | 8.26 | 5,722 | 44.7 | 40.0 | 45.7 |
| [1 × 16K](./decode/tilesshort16.json) | 0.16 | 3.5 | 0.00 | 169 | 169.1 | 2.1 | 3.7 |
| [4 × 16K](./decode/tilesshort16.json) | 0.62 | 3.5 | 0.00 | 577 | 144.2 | 3.7 | 5.5 |
| [32 × 16K](./decode/tilesshort16.json) | 5.00 | 3.5 | 4.95 | 2,768 | 86.5 | 28.9 | 31.8 |
| [128 × 16K](./decode/contextdual.json) | 20.00 | 3 | 42.96 | 4,284 | 33.5 | 158.6 | 166.4 |
| [128 × 32K](./decode/contextdual.json) | 40.00 | 3 | 43.91 | 4,144 | 32.4 | 313.1 | 321.1 |
| [1 × 64K](./decode/solodual.json) | 0.62 | 3.5 | 0.00 | 168 | 167.8 | 5.9 | 7.6 |
| [8 × 64K](./decode/tilesshort16.json) | 5.00 | 3.5 | 2.17 | 966 | 120.8 | 29.2 | 31.3 |
| [1 × 128K](./decode/solodual.json) | 1.25 | 3.5 | 0.00 | 167 | 166.7 | 6.6 | 8.2 |
| [64 × 128K](./decode/spread64.json) | 80.00 | 2.5 | 41.00 | 2,362 | 36.9 | 405.4 | 412.4 |
| [1 × 256K](./decode/solodual.json) | 2.50 | 3.5 | 0.00 | 163 | 163.4 | 13.8 | 15.4 |
| [32 × 256K](./decode/dual256.json) | 80.00 | 3.5 | 19.94 | 1,844 | 57.6 | 411.4 | 415.9 |
| [48 × 256K](./decode/dualwide48.json) | 120.00 | 1.75 | 31.21 | 1,953 | 40.7 | 646.5 | 652.8 |
| [56 × 256K](./decode/tightdual56.json) | 140.00 | 1.25 | 36.87 | 2,051 | 36.6 | 959.1 | 966.4 |
| [1 × 512K](./decode/solodual.json) | 5.00 | 3.5 | 0.55 | 156 | 156.0 | 31.1 | 32.8 |
| [16 × 512K](./decode/spread16.json) | 80.00 | 3 | 10.05 | 1,169 | 73.1 | 458.2 | 461.8 |
| [1 × 1M](./decode/solodual.json) | 10.00 | 3.5 | 0.60 | 145 | 145.0 | 73.3 | 75.1 |
| [8 × 1M](./decode/dual1m.json) | 79.96 | 2.375 | 5.06 | 666 | 83.3 | 558.3 | 561.5 |
| [12 × 1M](./decode/dualwide12.json) | 119.94 | 1.25 | 7.71 | 843 | 70.2 | 933.6 | 937.5 |
| [16 × 1M](./decode/dualcap16.json) | 159.84 | 1 | 10.25 | 903 | 56.4 | 1,240.1 | 1,244.6 |

**56 × 256K** and **16 × 1M** are stress tests. At 56 requests we observed a [drop in exact answers](ACCURACY.md#what-happens-under-memory-pressure). At 16 × 1M [one long answer looped](ACCURACY.md#capacity-stress).

Rates are total useful tokens per second over a synchronized decode interval. Each row uses 256 generated token slots per request. We exclude the initial token and ten warmup steps, count only tokens before a stop and charge the full 245 timed steps. The per-request column divides this rate by the batch size. The batch wall clock includes prefill and decoding and excludes engine startup. See [timing definitions](../../benchmarks/README.md#what-counts-as-throughput).

KV covers the prompt history of ten sparse layers at 10 KiB per token. The GPU pool is the part reserved for pages. Weights, the compressed index, recurrent state, activations and temporary buffers also need GPU memory. The read column counts missed 4 KiB pages across all ten layers for one batch step. One step can produce one output token per request.

K means 1,024 tokens. Here 1M means 1,048,064 tokens, except at batch 16, which uses 1,047,552. Some quality tests reserve more room to generate. The [full CSV](decode.csv) gives exact lengths and useful token counts.

### Do the rates repeat?

We ran the same requests again after reloading the model. At **128 × 32K**, throughput changed from 4,144 to 4,150 tok/s. At **32 × 256K**, it changed from 1,844 to 1,857. At **8 × 1M**, it changed from 666 to 657. The two capacity stress tests repeated at 2,049 tok/s for 56 × 256K and 901 for 16 × 1M. All five changes were within 1.4%. The [full list](repeat.csv) includes a 6.0% decline at 32 × 256K with the fixed bonus. Two runs show observed variation and do not give a reliable tail latency estimate.

### A single long request

With the same 3.5 GiB page pool, [one request](decode/solodual.json) reached 168 tok/s at 64K and 145 at 1M. At 1M the history was almost 10 GiB. The GPU read 0.60 MiB per decode step and spent 73.3 seconds preparing the prompt. The [fixed-bonus run](decode/sololayer.json) read 1.17 MiB and delivered 140 tok/s. Feedback matters more when many active requests compete for the queue.

### Holding active capacity at 80 GiB

For 64 × 128K, 32 × 256K, 16 × 512K and 8 × 1M the aggregate rates were **2,362**, **1,844**, **1,169** and **666 tok/s**. Per-request rates moved the other way, from 36.9 to 83.3 tok/s. Work is shared across more requests in the first case, and the last has a longer index to scan per request. The page pools differ across these tests.

## The same ordered requests in GPU memory

The GPU-only baseline uses the same weights, arithmetic settings and prompts. Its on-demand attention has all pages available. The NVMe selector can return different tokens. Compare the rows with one GPU batch to gauge small-workload overhead. For the other rows we fit the requests in waves and divide useful tokens by the **sum** of the measured decode times. This measures the benefit of fitting more requests together. It does not measure I/O overlap.

| Requests × input | GPU batches | GPU tok/s | NVMe tok/s | Ratio | GPU wall (s) | NVMe wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1 × 4K](./decode/tilesroom4.json) | [1](decode/hbmroom4.json) | 173 | 170 | 0.98× | 9.2 | 3.1 |
| [4 × 4K](./decode/tilesroom4.json) | [1](decode/hbmroom4.json) | 584 | 581 | 0.99× | 2.8 | 3.0 |
| [32 × 4K](./decode/tilesroom4.json) | [1](decode/hbmroom4.json) | 2,598 | 2,802 | 1.08× | 11.0 | 12.8 |
| [96 × 4K](./decode/tilesroom4.json) | [1](decode/hbmroom4.json) | 4,156 | 5,207 | 1.25× | 29.4 | 34.5 |
| [128 × 4K](./decode/tilesroom4.json) | [2](decode/hbmrelay4.json) | 3,636 | 5,722 | 1.57× | 46.0 | 45.7 |
| [1 × 16K](./decode/tilesshort16.json) | [1](decode/hbmshort16.json) | 172 | 169 | 0.98× | 9.7 | 3.7 |
| [4 × 16K](./decode/tilesshort16.json) | [1](decode/hbmshort16.json) | 586 | 577 | 0.98× | 4.8 | 5.5 |
| [32 × 16K](./decode/tilesshort16.json) | [1](decode/hbmshort16.json) | 2,626 | 2,768 | 1.05× | 27.1 | 31.8 |
| [128 × 16K](./decode/contextdual.json) | [4](decode/hbmrelay16.json) | 2,561 | 4,284 | 1.67× | 140.0 | 166.4 |
| [128 × 32K](./decode/contextdual.json) | [6](decode/hbmrelay32.json) | 2,043 | 4,144 | 2.03× | 259.2 | 321.1 |
| [1 × 64K](./decode/solodual.json) | [1](decode/hbmsolo.json) | 171 | 168 | 0.98× | 13.4 | 7.6 |
| [8 × 64K](./decode/tilesshort16.json) | [1](decode/hbmshort16.json) | 1,005 | 966 | 0.96× | 26.8 | 31.3 |
| [1 × 128K](./decode/solodual.json) | [1](decode/hbmsolo.json) | 169 | 167 | 0.99× | 7.9 | 8.2 |
| [64 × 128K](./decode/spread64.json) | [11](decode/hbmfit64.json) | 778 | 2,362 | 3.04× | 447.5 | 412.4 |
| [1 × 256K](./decode/solodual.json) | [1](decode/hbmsolo.json) | 165 | 163 | 0.99× | 14.8 | 15.4 |
| [32 × 256K](./decode/dual256.json) | [11](decode/hbmwaves.json) | 412 | 1,844 | 4.47× | 452.3 | 415.9 |
| [56 × 256K](./decode/tightdual56.json) | [19](decode/hbmpeak56.json) | 416 | 2,051 | 4.93× | 926.9 | 966.4 |
| [1 × 512K](./decode/solodual.json) | [1](decode/hbmsolo.json) | 158 | 156 | 0.99× | 30.5 | 32.8 |
| [16 × 512K](./decode/spread16.json) | [16](decode/hbmspread16.json) | 160 | 1,169 | 7.31× | 496.9 | 461.8 |

The 1 × 4K row is the first use of each loaded engine. Input processing alone took 7.69 seconds on the GPU-only path and 1.52 seconds on the NVMe path. In the next row, four prompts together took 0.98 and 1.19 seconds respectively. Use the [full-list test](COMPUTE.md#what-does-128--4k-cost-from-prompt-to-completion) for a short workload. We cannot attribute those first-use times to storage.

At 4K, one and four requests achieved 98.3% and 99.4% of GPU-only throughput. Neither needed a decode read. The first four rows of the [4K run](decode/tilesroom4.json) had no misses even when the local engine decoded faster than SGLang. Those differences come from the inference paths. The 128-request row exceeded the 453,376-token GPU-only pool in this configuration and required waves. The capacity guard skipped it before timing.

The [16K and 64K GPU matrix](decode/hbmshort16.json) uses a static memory fraction of 0.92 after 0.94 [left insufficient temporary space](memory/gpu-attempts.csv). This reserved 688,128 token slots. Both 5 GiB workloads fit without splitting. The [same requests on NVMe](decode/tilesshort16.json) use 0.94 with 917,504 slots for four-token KV pages shared across the ten layers. The two engines use different attention kernels. The [reproduction guide](../../benchmarks/PERFORMANCE.md#gpu-only-baseline) lists the batch and memory settings for each run.

At **32 × 256K**, the 11 GPU-only waves decoded at 412 tok/s in aggregate. One NVMe batch reached 1,844 tok/s, a **4.47×** increase. Wall time including prefill improved by 8%, from 452 to 416 seconds. At **128 × 32K**, NVMe decoded 2.03× faster but took 321 seconds overall, compared with 259 seconds for six GPU-only waves. With just 256 output slots, preparing the longer batch cost more than faster decoding saved.

At **512K**, the [single-request GPU-only sweep](decode/hbmsolo.json) ran at 158 tok/s against 156 with NVMe. The [GPU-only pool](decode/hbmspread16.json) held 696,448 tokens, enough for one 512K request. Running the sixteen inputs in sequence gave 160 tok/s in aggregate. [Index with NVMe](decode/spread16.json) served all sixteen at once at **1,169 tok/s**. This **7.31×** ratio measures the effect of batching and the runtime on decode. Individual streams delivered 73.1 tok/s while all were active. Batch time fell from 497 to 462 seconds. At 1M, even one request exceeded the configured GPU-only token pool and was skipped.

The 32 × 256K GPU-only run logged 21 memory allocation warnings. The allocator recovered and all 11 waves completed. Full waves of three ranged from 421 to 428 tok/s. The 56-request test used smaller chunks and completed without those warnings. Its full waves ranged from 419 to 427 tok/s. These are throughput measurements on one machine. The tables show the first completed run of each configuration and the fewest waves that completed among the GPU-only trials.

## How long until the last reply?

We repeated the [full-answer workloads](ACCURACY.md#what-is-the-rate-when-requests-end) on the same GPU with its NVMe target detached. We added the 16 × 512K pair after it showed the largest fixed-window decode ratio. The 16 prompts are unchanged from that timing run. Both paths use the Index weights, tuned FP8 projections, identical input tokens in the same order, greedy decoding and the same stop conditions. Each wave holds completed slots until its last request finishes. New requests can only enter between waves. This is a closed batch comparison. An online scheduler can reuse slots sooner.

| Batch | KV | Waves | EOS | Cycles | Output tokens | Setup + input (s) | Decode (s) | Useful tok/s | Wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 × 4K | [GPU](memory/hbmend4.json) | 2 | 116/128 | 0 | 102,913 | 36.9 | 35.6 | 2,885 | 72.5 |
| 128 × 4K | [NVMe](natural/finishshort.json) | 1 | 117/128 | 0 | 103,668 | 39.5 | 22.8 | 4,546 | 62.3 |
| 128 × 32K | [GPU](memory/hbmend32.json) | 7 | 128/128 | 0 | 126,080 | 243.2 | 120.5 | 1,046 | 363.7 |
| 128 × 32K | [NVMe](natural/crowddual128.json) | 1 | 128/128 | 0 | 118,200 | 301.1 | 51.4 | 2,296 | 352.6 |
| 32 × 256K | [GPU](memory/hbmend256.json) | 11 | 28/32 | 0 | 65,076 | 431.3 | 242.6 | 268 | 674.1 |
| 32 × 256K | [NVMe](generation/finish4dual.json) | 1 | 30/32 | 0 | 60,232 | 411.2 | 60.4 | 997 | 471.6 |
| 16 × 512K | [GPU](memory/hbmend512.json) | 16 | 12/16 | 0 | 45,647 | 469.9 | 284.9 | 160 | 755.0 |
| 16 × 512K | [NVMe](memory/finishwide512.json) | 1 | 13/16 | 0 | 47,227 | 457.8 | 54.3 | 869 | 512.2 |

The 4K test allows up to 1,024 new tokens. The other three allow 4,096. At 32K, reserving room for a full answer reduces the GPU-only wave from 22 requests to 20. Useful tok/s counts tokens after the first, before EOS, divided by total decode time for all waves. Output tokens include the first token in each reply. Wall time includes prefill and setup but excludes starting the engine. A capped or repetitive answer can still add tokens.

**32 × 256K.** NVMe delivered 3.72× the useful decode rate and reduced time to the last reply by **30.0%**, from 674 to 472 seconds. The GPU-only run issued 11 recoverable memory allocation warnings, one per wave. It still completed every wave. Its 431 seconds of input and setup time were close to 432 seconds in the shorter timing experiment. Different outputs matter here. The NVMe run delivered 7.4% fewer tokens and two more answers reached EOS.

**128 × 32K.** Both versions ended all 128 replies. NVMe saved 69 seconds of decoding but added 58 seconds of input processing. The net saving was 11 seconds, or 3.0%. Keeping the same decode configuration, a [separate prefill test](README.md#one-pass-at-128--32k) reduced the NVMe time to 289.4 seconds with the same chunk size and 251.9 with 4,096-token chunks and a smaller temporary input buffer. At 4K, wall time fell by 14.1% and both paths completed about nine tenths of the replies before the output limit.

**16 × 512K.** Index with NVMe decoded at 869 useful tok/s, 5.42× the 160 tok/s of the GPU-only run. It delivered 3.5% more output tokens. From first input to last reply the time fell **32.2%**, from 755 to 512 seconds. The 7.31× fixed-window ratio does not describe end-to-end latency.

We counted **two clear failures among the 13 NVMe replies with EOS**. The first ended halfway through a line about foreign assistance appropriations. Answer three enumerated the same set of subjects over and over, mentioning several of them 14 or 15 times in a single paragraph. The wording changed. Neither exact cycle test fired. On GPU alone the third reply repeated parts of a draft, including a 48-token span, before ending with a briefing. The median lengths were 1,923 and 1,943 words on GPU and NVMe respectively. Only one and zero answers were within 20% of the requested 500 words.

### Does putting the task last also help at 512K?

We repeated both tests after moving the same 47 task tokens and a blank line to the end of the user message. All other input IDs, the output budget and the engine settings stayed fixed. The first two rows below are the original tests. Each report packet is a prefix of a [1M packet](ACCURACY.md#sampling-and-instruction-position) up to its closing chat tokens, so we keep the two lengths separate.

| Storage | Assignment | EOS | 400–600 words | Median words | Exact cycle flags |
| --- | --- | ---: | ---: | ---: | ---: |
| GPU | First | 12/16 | 1 | 1,923 | 0 |
| NVMe | First | 13/16 | 0 | 1,942.5 | 0 |
| GPU | Last | 15/16 | 9 | 438 | 1 |
| NVMe | Last | 16/16 | 13 | 452.5 | 0 |

On the GPU-only path, the first and third replies now delivered briefings of 472 and 489 words. **A different reply failed.** Answer eight repeated a 776-character list and hit the limit without providing the briefing. Answer nine produced an extended plan followed by a briefing. We counted all the text in both cases.

On NVMe all sixteen replies reached EOS. The first now ended with a complete 408-word briefing. The third no longer repeated the same list. It did expose its planning and draft before the final briefing, as did the second reply. Those two generated 2,171 and 1,869 words respectively. The remaining miss was short at 371 words. We found no clear non-answer on this run. We did not grade factual coverage.

The improvement in length compliance came from the placement of the instruction in these packets. The same change helped both systems. For a prompt like this we would put the question last. We keep all speed comparisons on the original layout.

[Position totals](memory/assignment.csv) · [Paired reply checks](memory/assignment-checks.csv) · [Input transformation](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.4.0/replay.tar.gz)

[Totals](memory/completion.csv) · [Prompt hashes and reply checks](memory/completion-checks.csv) · [GPU-only commands](../../benchmarks/PERFORMANCE.md#gpu-only-runs-to-completion)
