# MFlashKV for Qwen4

[Download Index](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.4.0) · [Quick start](runtime/README.md) · [Performance study](results/system/README.md) · [Reproduce](benchmarks/PERFORMANCE.md) · [Post-training](training/joint/ADAPTATION.md)

We brought [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) from [MiniMax M4](https://github.com/MiniMax-AI/MiniMax-M4) to **Qwen4-35B-A3B on a single 32 GB RTX 5090**. The GPU submits NVMe commands and polls for completions while the model computes. We trained Qwen4’s own indexers to choose what to fetch three layers ahead. We call this model **Index**. Its [65 MiB update](runtime/README.md#index-checkpoints) adds no parameters.

With **80 GiB of active KV** we ran **32 × 256K at 1,844 tok/s** and **8 × 1M at 666 tok/s**. At **128 × 32K** we measured **4,144 tok/s**. These are aggregate rates over 245 decode steps on distinct report prompts. A single request reaches 170 tok/s at 4K and 145 at 1M.

![Qwen4 Index on one RTX 5090 with 80 GiB of KV, using GPU-only waves or one NVMe batch](figures/system/active-kv.png)

Active KV counts the full history of all requests decoding together. Each row here holds about 80 GiB of KV. Both paths use SGLang, the same weights and the same ordered inputs. With all KV in GPU memory, the 32 × 256K list takes 11 batches. **MFlashKV serves it in one.** Even one 1M prompt exceeds the [GPU-only token pool](results/system/decode/hbmsolo.json) in this setup.

On **128 × 32K**, [decoding through the last reply](results/system/ACCURACY.md#what-is-the-rate-when-requests-end) gave **2,296 useful decode tok/s** with read feedback, up from 780 with a fixed cache bonus. All 128 requests ended naturally in both runs. Total time fell from 462 to 353 seconds. A [separate prefill change](results/system/README.md#one-pass-at-128--32k) brought it to **289 seconds** with the same chunk size and **252 seconds** with experimental 4K chunks and a smaller temporary buffer. This last run emitted 2.6% more tokens than the 353-second run.

Our [capacity stress test](results/system/ACCURACY.md#capacity-stress) reached **159.84 GiB of active KV at 16 × 1M** and **903 tok/s** with a 1 GiB GPU page pool. In a separate long-answer test at that concurrency, 12 of 16 answers ended naturally and one of the four capped answers looped.

## How does the GPU read from an SSD?

![GPU compute and NVMe commands overlap. Page data travels from the SSD through host DMA slots to GPU memory.](figures/system/gpu-io.png)

**MFlashKV handles I/O.** The [Shared driver](https://github.com/MiniMax-AI/MFlashKV/pull/27) reserves a queue while Linux keeps the controller attached. [MFlashKV’s CUDA kernels](https://github.com/MiniMax-AI/MFlashKV/blob/752f8fef93dd637f163ed78709604aada715d284/src/cuda/local.cuh) submit reads, ring the SSD doorbell and poll for completions. The CPU has no per-page submission work. On this card the SSD writes into **4 MiB of host DMA slots** and the GPU copies completed pages into its cache. This requires neither peer DMA into VRAM nor a second host KV cache.

**Qwen4 decides what to read.** Qwen4 interleaves recurrent layers with ten sparse attention layers. We keep the recurrent state and compressed index on the GPU. Four tokens of FP8 KV in one sparse layer fit exactly in one 4 KiB NVMe page. At L−3, the target layer’s [indexer](results/adaptation/README.md#what-the-query-learns) proposes pages. Our [SGLang integration](src/mflashkv_qwen4_local.cu) fetches the misses on a second CUDA stream. At L, the actual query ranks cached and incoming pages. For long histories it selects 512 full pages plus any partial tail. Attention waits for outstanding transfers. Pages outside both sets are unavailable for this step.

**What does the head start buy?** At 32 × 256K we held the token history fixed and [delayed submission until attention](results/system/PROFILE.md#does-issuing-reads-earlier-help). With early submission, **72.7% of the read interval overlapped GPU work**. Exposed time fell from **6.71 to 1.88 ms** per step. After profiling, step time fell from 21.56 to 16.51 ms at nearly equal traffic (13.94 vs 13.88 MiB). Both runs used the GPU queue.

## What changed in v0.4?

We kept the [v0.3 Index weights](results/adaptation/README.md) unchanged. Each of the ten sparse layers now counts its misses. When a layer exceeds its read target, it gives cached pages a larger bonus at the next step. When demand falls, the bonus shrinks. The ten values occupy **40 bytes** on the GPU. This policy can change which pages reach attention.

Compared with [reading on demand](results/system/README.md#what-if-we-fetch-pages-only-at-attention), early reads with feedback raise Index decode throughput **3.02× at 32 × 256K** and **1.86× at 8 × 1M**. Both comparisons use the same post-trained weights, prompts, GPU pool, compute kernels and prefill schedule.

On two [smaller batches that also fit in GPU memory](results/system/README.md#what-if-everything-fits-in-gpu-memory), the NVMe path delivered 105.4% of GPU-only throughput at 32 × 16K and 96.1% at 8 × 64K. Each NVMe test used a 3.5 GiB GPU pool for 5 GiB of KV.

With early reads already enabled, the new [read policy](results/system/README.md#one-scalar-per-sparse-layer) cuts traffic from **355 to 44 MiB per step** at 128 × 32K. The [GPU profiles](results/system/PROFILE.md) separate traffic reduction from overlap.

## How much fits on one card?

At **512K** one request fits on the GPU and runs at 158 tok/s, against 156 with NVMe. Sixteen such requests hold **80 GiB** of KV. Handling them together raises aggregate decode from **160 to 1,169 tok/s (7.31×)**. Each of the sixteen streams receives 73 tok/s. Including prefill and 256 output slots, batch time falls from 497 to 462 seconds.

For [32 × 256K with real stopping](results/system/THROUGHPUT.md#how-long-until-the-last-reply), time to the last reply fell **30%**, from 674 to 472 seconds. At 128 × 32K the saving over GPU-only batches was 3% with ordinary prefill and 31% with the [experimental 4K chunks](results/system/README.md#one-pass-at-128--32k). The NVMe runs generated fewer tokens than the GPU-only runs. At **16 × 512K**, MFlashKV finished in **512 vs 755 seconds** and generated 3.5% more tokens.

**A faster GPU-only engine can still finish first.** [NInfer without a draft](results/system/COMPUTE.md#can-a-faster-gpu-engine-finish-the-same-80-gib-list-sooner) took **356 seconds at 32 × 256K** and **424 seconds at 16 × 512K**. At 512K it served one request at a time. Our batch averaged **869 decode tok/s** through the last reply, compared with **303** for NInfer. NInfer saved more time preparing inputs than we saved generating answers. The two engines use different weight formats, kernels and schedulers.

![Input and decode time through the last reply for the same sixteen 512K prompts](figures/system/list-wall.png)

### Fixed decode window

The table compares **245 synchronized decode steps** after warmup, excluding tokens at or after EOS. Batch time includes prefill and 256 output slots per request. It reads **SGLang GPU only → SGLang with NVMe**.

| Requests × input | KV (GiB) | GPU batches | GPU tok/s | NVMe tok/s | Ratio | Batch time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1 × 4K](results/system/decode/tilesroom4.json) | 0.04 | [1](results/system/decode/hbmroom4.json) | 173 | **170** | 0.98× | 9.2 → 3.1 |
| [32 × 4K](results/system/decode/tilesroom4.json) | 1.25 | [1](results/system/decode/hbmroom4.json) | 2,598 | **2,802** | 1.08× | 11.0 → 12.8 |
| [128 × 4K](results/system/decode/tilesroom4.json) | 5.00 | [2](results/system/decode/hbmrelay4.json) | 3,636 | **5,722** | 1.57× | 46.0 → 45.7 |
| [128 × 16K](results/system/decode/contextdual.json) | 20.00 | [4](results/system/decode/hbmrelay16.json) | 2,561 | **4,284** | 1.67× | 140.0 → 166.4 |
| [128 × 32K](results/system/decode/contextdual.json) | 40.00 | [6](results/system/decode/hbmrelay32.json) | 2,043 | **4,144** | 2.03× | 259.2 → 321.1 |
| [64 × 128K](results/system/decode/spread64.json) | 80.00 | [11](results/system/decode/hbmfit64.json) | 778 | **2,362** | 3.04× | 447.5 → 412.4 |
| [32 × 256K](results/system/decode/dual256.json) | 80.00 | [11](results/system/decode/hbmwaves.json) | 412 | **1,844** | 4.47× | 452.3 → 415.9 |
| [56 × 256K](results/system/decode/tightdual56.json) | 140.00 | [19](results/system/decode/hbmpeak56.json) | 416 | **2,051** | 4.93× | 926.9 → 966.4 |
| [1 × 512K](results/system/decode/solodual.json) | 5.00 | [1](results/system/decode/hbmsolo.json) | 158 | **156** | 0.99× | 30.5 → 32.8 |
| [16 × 512K](results/system/decode/spread16.json) | 80.00 | [16](results/system/decode/hbmspread16.json) | 160 | **1,169** | 7.31× | 496.9 → 461.8 |
| [1 × 1M](results/system/decode/solodual.json) | 10.00 | — | — | **145** | — | 75.1 |
| [8 × 1M](results/system/decode/dual1m.json) | 79.96 | — | — | **666** | — | 561.5 |
| [12 × 1M](results/system/decode/dualwide12.json) | 119.94 | — | — | **843** | — | 937.5 |
| [16 × 1M](results/system/decode/dualcap16.json) | 159.84 | — | — | **903** | — | 1,244.6 |

Active KV counts all FP8 prompt history at 10 KiB per token. The GPU pool holds only a working set. Weights, recurrent state and the compressed index also use GPU memory. The separate 20.48 GB N-gram table and input embeddings stay in host memory. K means 1,024. The [complete table](results/system/THROUGHPUT.md) gives the exact input lengths and GPU-only baselines. At 128 × 32K the table keeps ordinary prefill for comparison. The separate [4K prefill run](results/system/README.md#one-pass-at-128--32k) took **204.6 seconds** at **4,133 decode tok/s**.

Long prompts can dominate wall time. At 8 × 1M, [reusing the GPU pool](results/system/README.md#why-prefill-time-falls) brings prefill and setup from 1,180 to 558 seconds. At 12 × 1M, wall time fell from 46.8 to 15.6 minutes against v0.3.

**Short prompts.** With [128 × 4K through the last reply](results/system/COMPUTE.md#what-does-128--4k-cost-from-prompt-to-completion), the 5,722 tok/s decode window translated to 1,664 tok/s including prefill. MFlashKV took 62.3 seconds. GPU-only SGLang took 71.6 seconds with 32 active requests. NInfer with MTP took 34.5 seconds using its own weight format and 32 active requests. All three used the Index update.

## Does it still finish the task?

At 128 × 32K the two read policies scored **625/1,024** (fixed) and **621/1,024** (feedback) on a separate [packed question set](results/system/ACCURACY.md#what-happens-under-memory-pressure). The [4K prefill experiment](results/system/README.md#one-pass-at-128--32k) scored **618/1,024** with feedback.

On the [32 × 256K and 8 × 1M tests](results/system/ACCURACY.md), Index with feedback answered **119/256** questions at 256K and **35/64** at 1M. The original model on demand scored 116 and 38. Relative to that model, perplexity rose **0.12% at 256K** and **0.76% at 1M**. Of 40 free-form briefings, 37 ended naturally. The other three were still discussing the material at the 4,096-token limit. We found no clear loop in those 40.

| Agent test | Original, on demand | Native, same runtime | Index, same runtime |
| --- | ---: | ---: | ---: |
| SWE-bench Verified subset, local tests | 69/100 | 71/100 | 66/100 |
| Explicitly submitted and passed | 36/100 | 31/100 | 35/100 |
| BFCL multi-turn long context | 132/200 | 126/200 | 137/200 |

Native is the untrained control. On the same runtime Index gained 11 tool episodes. Five fewer patches passed the local tests, but four more passing patches were explicitly submitted.

The [agent evaluation](results/system/TASKS.md) runs each model through real tool calls on the same test cases. It uses a mapped page store. We measure actual SSD performance separately, including a replay of 64 coding requests on physical NVMe.

**Where quality drops.** At [16 × 512K](results/system/THROUGHPUT.md#how-long-until-the-last-reply), one answer stopped mid-sentence and another repeated a long list of topics. With the [assignment moved after the reports](results/system/THROUGHPUT.md#does-putting-the-task-last-also-help-at-512k), all 16 ended naturally and 13 met the length target. Two included their drafts. At [56 × 256K](results/system/ACCURACY.md#what-happens-under-memory-pressure), feedback lost ten exact answers on the first run and six on the repeat, each out of 256. At [16 × 1M](results/system/ACCURACY.md#capacity-stress), the original model and Index each produced a long loop on different prompts. Moving the same [47 task tokens](results/system/ACCURACY.md#sampling-and-instruction-position) after the source text improved Index from 12 to 15 natural endings out of 16. One answer still stalled while checking a figure. Treat these as capacity results.

## How did we adapt the model?

![The same index query serves both the early proposal and the final selection](figures/joint/shared-index.png)

We adapted the [early index training idea from MSA2 and MFlashKV](training/joint/ADAPTATION.md#teacher-and-student) to Qwen4. We reuse the target layer’s input mixer and index query at L−3. We average that early query with the previous token’s query before scanning the compressed index. At L we run the same projection on the current hidden state.

[Post-training](training/joint/ADAPTATION.md) simulates the restricted KV access. A frozen teacher scores the union of its own choices and the student’s proposals. The student learns both decisions over 998 windows with 144 million prefix tokens and 651,383 scored continuation positions. **Only the query rows of ten existing index projections change.** Training allocates a share of the cache per request. During inference, requests compete for one shared cache.

## Run Index

Start with [GPU-only setup](runtime/README.md#start-without-a-storage-target), then [download and verify the weights](runtime/README.md#index-checkpoints). The 65 MiB file contains the complete replacement tensors relative to the pinned base.

- [Run with the base and update together](benchmarks/PERFORMANCE.md#one-gpu-and-one-shared-nvme-queue) to reproduce the measured configuration.
- [Export 11 standalone shards](runtime/README.md#write-a-complete-checkpoint) with 46 GiB of free disk. Use the exported model with `ADAPTER=native:residual` and omit `--adaptation`.

Both use [SGLang](runtime/README.md) with NVFP4 experts via Marlin and 71 FP8 projections. The [local worker](runtime/SERVE.md) accepts variable-length requests at batch boundaries for one trusted user.

> [!CAUTION]
> SSD tests overwrite raw blocks on a dedicated scratch partition. Read [the device requirements](runtime/README.md#attach-one-disposable-partition) before attaching it. Training and GPU-only tests need no raw device.

## Further experiments

[Index v0.3.0](results/adaptation/README.md) · [Distill v0.2.0](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.2.0) · [Earlier training runs](results/joint/ONLINE.md) · [Predictor scaling](results/lookahead/README.md#lookahead-predictor-scaling) · [Independent predictor](cache/qwen4-l3.safetensors) · [One-layer lead](results/native/README.md) · [NVFP4, FP8 and speculative decoding](results/system/COMPUTE.md) · [Previous-query baseline](results/previous-query/README.md) · [Host cache](docs/host-cache.md)

This project builds on [MiniMax M4](https://github.com/MiniMax-AI/MiniMax-M4), [MFlashKV](https://github.com/MiniMax-AI/MFlashKV), [SGLang](https://github.com/sgl-project/sglang) and [FlashInfer](runtime/NOTICE). Each study reports its own runtime configuration.
