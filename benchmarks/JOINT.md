# Run Qwen4 with the trained index

[Index results](../results/adaptation/README.md) · [Distill results](../results/joint/ONLINE.md) · [Model weights](../runtime/README.md#install-the-jointly-trained-model) · [Training](../training/joint/README.md)

Use Bash from the root of this checkout. Follow the [runtime setup](../runtime/README.md). Keep outputs outside the checkout. Set a new `RESULT` for every run. First prepare [the example](README.md#first-run) and [the remaining data](README.md#prepare-the-remaining-inputs).

[Download and verify Index](../runtime/README.md#index-checkpoints) in `$WORK/index.safetensors`. Use the pinned base in `MODEL`. To reproduce an earlier trial, use the matching [update](../runtime/README.md#available-checkpoints). [Index and Index + Mixer](../runtime/README.md#index-checkpoints), **Distill**, **Replay**, **Response**, **Recovery** and **Online** use `--residency-bonus .15` for the matrix runner, including packed QA, and `--bonus .15` for other scripts. Keep prompt IDs, GPU slots and arithmetic fixed across runs.

For the **Native** control, skip the update download. Use the [original weights](#run-native-on-the-original-weights).

Our **step 0** runs (`initial`) used the [trainer](../training/joint/online.py) output `/work/online/step0.safetensors` and a 0.15 bonus. All 20 tensors [match the base](../results/joint/ONLINE.md#standalone-model-check) byte for byte. The **Native, no bonus** control (`untuned`) uses the same base and early selector with a zero bonus.

**Earlier checkpoints.** The [runtime install](../runtime/README.md#earlier-aligned-checkpoint) saves Aligned (`align`) as `$WORK/joint.safetensors`. The earlier Shared model (`widen`) uses a different training objective. Its original measurements used a bonus of 0.15. Download it separately to reproduce those runs.

```bash
curl --fail --location --output "$WORK/shared.safetensors" \
  https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-long-training.safetensors
echo "c7a0042649eda57ab1350b3e96bc34b1bc60d49f55ff4c9de83c4a8dc250df16  $WORK/shared.safetensors" | sha256sum -c
```

For Aligned, set `--residency-bonus 0` for the matrix runner or `--bonus 0` for the quality and generation scripts. For the Independent (`full`) and Relative (`rel`) controls substitute the corresponding [weight file](../results/joint/models.json) and retain 0.15. Use exactly one update per model.

The GPU-only example below works with no SSD target. It loads the trained queries and selects pages at the attention layer.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
RESULT=joint-hbm.json bash runtime/run.sh python3 -B -u scripts/bench_fullcard_sglang.py \
  --mode hbm --adaptation /work/index.safetensors --matrix 32x8 --max-reqs 8 \
  --prompt-dir /work/normal/8 --host-input --prefill-chunk 8192 \
  --mem-fraction-static .92 --fp8-linear /work/linear.safetensors
```

## Concurrent decode

> [!CAUTION]
> Local storage tests overwrite raw blocks. They require a dedicated, disposable partition. Follow the [attachment and shutdown instructions](../runtime/README.md#attach-one-disposable-partition). Confirm the available space for the chosen build. Run just one storage job at a time.

### Run Index on long prompts

Keep `MODEL` pointed at the unmodified checkpoint. Use the 85 GiB build on the attached partition. The [first run](README.md#first-run) creates the 1M inputs and the [remaining inputs](README.md#prepare-the-remaining-inputs) include the 256K set. Each invocation below uses the model’s own indexer at L−3 and L. The bonus applies only when deciding what to fetch.

```bash
unset ADAPTER
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
model=(--mode offload_m3_v2 --adaptation /work/index.safetensors --host-input --prefill-chunk 8192 --mem-fraction-static .94
        --fp8-linear /work/linear.safetensors --residency-bonus .15)
RESULT=index-256.json bash runtime/run.sh \
  python3 -B -u scripts/bench_fullcard_sglang.py "${model[@]}" \
  --matrix 256x32 --max-reqs 32 --prompt-dir /work/normal/32 --hbm-slots 917504
RESULT=index-1m.json bash runtime/run.sh \
  python3 -B -u scripts/bench_fullcard_sglang.py "${model[@]}" \
  --matrix 1024x8 --max-reqs 8 --prompt-dir /work/normal/8 --hbm-slots 622592
```

For **Distill**, **Index + Mixer** or **Online**, replace `index.safetensors` with `distill.safetensors`, `mixer.safetensors` or `online.safetensors` in the array. Keep the remaining arguments unchanged for throughput, PPL, QA and free generation. Give each result a new name. For the 120 GiB batches, switch to the **125 GiB build**. Use the [wide input directories](README.md#prepare-the-remaining-inputs). We reduced the prefill chunk to 4,096 tokens at 12 × 1M.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_3276800.so"
wide=(python3 -B -u scripts/bench_fullcard_sglang.py --mode offload_m3_v2
      --adaptation /work/index.safetensors --host-input --mem-fraction-static .94
      --fp8-linear /work/linear.safetensors --residency-bonus .15)
RESULT=index-wide48.json bash runtime/run.sh "${wide[@]}" \
  --matrix 256x48 --max-reqs 48 --prompt-dir /work/wide/48 --prefill-chunk 8192 --hbm-slots 458752
RESULT=index-wide12.json bash runtime/run.sh "${wide[@]}" \
  --matrix 1024x12 --max-reqs 12 --prompt-dir /work/wide/12 --prefill-chunk 4096 --hbm-slots 327680
```

### Run Native on the original weights

In either pair of long-context commands above, keep the base directory in `MODEL`, remove `--adaptation /work/index.safetensors` from the array and set `ADAPTER=native:residual` on both invocations. Choose new result names. Keep `.15` for the matched control. For the no-bonus control set the bonus to zero.

### How much does the GPU pool change throughput?

Use the 4K inputs from [packet preparation](README.md#prepare-the-remaining-inputs). Use the [attached scratch device](../runtime/README.md#attach-one-disposable-partition) and the 15 GiB build. Keep the request order and arithmetic fixed. The two pool sizes are 3.5 and 4.5 GiB. The Index table uses 4.5 GiB. The previous Distill study used both sizes. Even the larger pool is smaller than the 5 GiB of active KV at 128 requests. Compare each row with the same batch size. The Native commands reuse the base tensors. They correspond to the byte-identical step 0 weights in the measured runs.

```bash
unset ADAPTER
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local.so"
short=(python3 -B -u scripts/bench_fullcard_sglang.py --mode offload_m3_v2
       --matrix 4x1,4x4,4x32,4x96,4x128 --max-reqs 128 --prompt-dir /work/normal/128
       --host-input --mem-fraction-static .94 --prefill-chunk 2048
       --fp8-linear /work/linear.safetensors --residency-bonus .15)
for slots in 917504 1179648
do
  RESULT="index-4k-$slots.json" bash runtime/run.sh "${short[@]}" \
    --adaptation /work/index.safetensors --hbm-slots "$slots"
  ADAPTER=native:residual RESULT="native-4k-$slots.json" bash runtime/run.sh "${short[@]}" \
    --hbm-slots "$slots"
done
```

### Run 56 requests at 256K

This run requires the **160 GiB build** and at least that much disposable space. Keep N-grams in host memory. Use the same test and validation corpus as the 48-way batch. Prepare the inputs and build the library before [attaching the device](../runtime/README.md#attach-one-disposable-partition).

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
GPU=cpu bash runtime/run.sh python3 -B benchmarks/packets.py /work/wide --batch 56 --sizes 256
make local LOCAL_PAGES=4194304
```

Confirm the attached scratch device, set `SHARED_PARTITION` as in the setup guide and use the original base with the Index update.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_4194304.so"
RESULT=index-56.json bash runtime/run.sh python3 -B -u scripts/bench_fullcard_sglang.py \
  --mode offload_m3_v2 --adaptation /work/index.safetensors --matrix 256x56 --max-reqs 56 \
  --host-input --mem-fraction-static .94 --prompt-dir /work/wide/56 --prefill-chunk 4096 \
  --fp8-linear /work/linear.safetensors --hbm-slots 327680 --residency-bonus .15
```

The input history occupies 140 GiB. The larger address reservation includes spare capacity for output and per-request padding. Follow the [shutdown procedure](../runtime/README.md#attach-one-disposable-partition) after the final run.

The separate [address check](../results/native/checks/cap160.json) is a variant of [the eight-request test](../scripts/test_local_capacity.py). It uses 16 requests per layer with 262,144 pages each including 64 reserved pages. The circular buffer recorded 320 hits and 320 reads. A seventeenth request for four tokens correctly failed at the boundary. This tests the full address range without running a model on 16 prompts.

### Earlier Aligned model

For a quick check, start with the 15 GiB build and the 8 × 32K prompt set. The predictor, previous query blend, cache policy and GPU I/O all run on one device.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local.so"
joint=(--mode offload_m3_v2 --adaptation /work/joint.safetensors)
RESULT=joint-check.json bash runtime/run.sh python3 -B -u scripts/bench_fullcard_sglang.py \
  "${joint[@]}" --matrix 32x8 --max-reqs 8 --prompt-dir /work/normal/8 \
  --host-input --prefill-chunk 8192 --mem-fraction-static .94 \
  --fp8-linear /work/linear.safetensors --hbm-slots 196608 --residency-bonus 0
```

To measure 32 × 256K on the 85 GiB build, keep the Aligned checkpoint and change the input size, concurrency and GPU KV pool.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
RESULT=joint-256.json bash runtime/run.sh python3 -B -u scripts/bench_fullcard_sglang.py \
  "${joint[@]}" --matrix 256x32 --max-reqs 32 --prompt-dir /work/normal/32 \
  --host-input --prefill-chunk 8192 --mem-fraction-static .94 \
  --fp8-linear /work/linear.safetensors --hbm-slots 917504 --residency-bonus 0
```

- **Original, on demand.** Replace `"${joint[@]}"` with `--mode offload_m0_v2` and remove `--residency-bonus`. Each selected page is available before attention.
- **Earlier L−3.** Remove `--adaptation /work/joint.safetensors`. Leave `ADAPTER` unset and use `--residency-bonus .15` for the frozen-backbone runs.
- **GPU only.** Stop the target. Run [the original model in batches](README.md#gpu-only-controls). Compare the same ordered input hashes and the total number of delivered tokens over summed decode time.

For your own text, see [the single-prompt example](README.md#use-your-own-document) and apply the same `joint` arguments. The benchmark is a fixed-batch, single-GPU runner.

### Input shapes

The matrix command spells each entry as **length in Ki tokens × requests**. `1024` is capped at 1,048,064 tokens. The GPU pool is a count of 4 KiB slots **across all ten layers**. `LOCAL_PAGES` is an address limit **per layer**. These are independent quantities. Match the weights and `--residency-bonus` in each row. The two flags `--bonus` (quality) and `--residency-bonus` (matrix) control the same score adjustment.

For `index` and `mixer` use the matching `distill` row with the corresponding replacement file. For example, `index256` uses the `distill256` row. Native uses the original tensors, recorded as `initial`. For `initialpeak56` use the `distillpeak56` row with Native. An `again` suffix indicates a fresh launch of the same command and a different result filename. We reran `mixer256`, `initial256`, then `index256`. To reconstruct [common prefix lengths](../results/adaptation/replicates.csv), compare the two private `output_ids` arrays for each row from position zero until the first mismatch. The release includes their hashes.

| Run | Weights | Bonus | Matrix | Max requests | Chunk | Build | Slots | Inputs |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `azero256` | `align` | 0 | `256x32` | 32 | 8192 | 85 GiB | 917504 | `normal/32` |
| `azero1m` | `align` | 0 | `1024x8` | 8 | 8192 | 85 GiB | 622592 | `normal/8` |
| `azerowide48` | `align` | 0 | `256x48` | 48 | 8192 | 125 GiB | 458752 | `wide/48` |
| `azerowide12` | `align` | 0 | `1024x12` | 12 | 4096 | 125 GiB | 327680 | `wide/12` |
| `azeroshort4` | `align` | 0 | `4x1,4x4,4x32,4x96,4x128` | 128 | 2048 | 15 GiB | 917504 | `normal/128` |
| `azeroshort16` | `align` | 0 | `16x1,16x4,16x32,64x8` | 32 | 8192 | 15 GiB | 917504 | `normal/32` |
| `jz256` | `widen` | 0.15 | `256x32` | 32 | 8192 | 85 GiB | 917504 | `normal/32` |
| `jz1m` | `widen` | 0.15 | `1024x8` | 8 | 8192 | 85 GiB | 622592 | `normal/8` |
| `jzwide48` | `widen` | 0.15 | `256x48` | 48 | 8192 | 125 GiB | 458752 | `wide/48` |
| `jzwide12` | `widen` | 0.15 | `1024x12` | 12 | 4096 | 125 GiB | 327680 | `wide/12` |
| `jzshort4` | `widen` | 0.15 | `4x1,4x4,4x32,4x96,4x128` | 128 | 2048 | 15 GiB | 917504 | `normal/128` |
| `jzshort16` | `widen` | 0.15 | `16x1,16x4,16x32,64x8` | 32 | 8192 | 15 GiB | 917504 | `normal/32` |
| `distill1m` | `distill` | 0.15 | `1024x8` | 8 | 8192 | 85 GiB | 622592 | `normal/8` |
| `distill256` | `distill` | 0.15 | `256x32` | 32 | 8192 | 85 GiB | 917504 | `normal/32` |
| `distillpeak56` | `distill` | 0.15 | `256x56` | 56 | 4096 | 160 GiB | 327680 | `wide/56` |
| `distillroom4` | `distill` | 0.15 | `4x1,4x4,4x32,4x96,4x128` | 128 | 2048 | 15 GiB | 1179648 | `normal/128` |
| `distillshort16` | `distill` | 0.15 | `16x1,16x4,16x32,64x8` | 32 | 8192 | 15 GiB | 917504 | `normal/32` |
| `distillshort4` | `distill` | 0.15 | `4x1,4x4,4x32,4x96,4x128` | 128 | 2048 | 15 GiB | 917504 | `normal/128` |
| `distillwide12` | `distill` | 0.15 | `1024x12` | 12 | 4096 | 125 GiB | 327680 | `wide/12` |
| `distillwide48` | `distill` | 0.15 | `256x48` | 48 | 8192 | 125 GiB | 458752 | `wide/48` |
| `fast1m` | `Frozen` | 0.15 | `1024x8` | 8 | 8192 | 85 GiB | 622592 | `normal/8` |
| `fast256` | `Frozen` | 0.15 | `256x32` | 32 | 8192 | 85 GiB | 917504 | `normal/32` |
| `flow1m` | `align` | 0.075 | `1024x8` | 8 | 8192 | 85 GiB | 622592 | `normal/8` |
| `flow256` | `align` | 0.075 | `256x32` | 32 | 8192 | 85 GiB | 917504 | `normal/32` |
| `initial1m` | `initial` | 0.15 | `1024x8` | 8 | 8192 | 85 GiB | 622592 | `normal/8` |
| `initial256` | `initial` | 0.15 | `256x32` | 32 | 8192 | 85 GiB | 917504 | `normal/32` |
| `initialroom4` | `initial` | 0.15 | `4x1,4x4,4x32,4x96,4x128` | 128 | 2048 | 15 GiB | 1179648 | `normal/128` |
| `initialshort16` | `initial` | 0.15 | `16x1,16x4,16x32,64x8` | 32 | 8192 | 15 GiB | 917504 | `normal/32` |
| `initialshort4` | `initial` | 0.15 | `4x1,4x4,4x32,4x96,4x128` | 128 | 2048 | 15 GiB | 917504 | `normal/128` |
| `initialwide12` | `initial` | 0.15 | `1024x12` | 12 | 4096 | 125 GiB | 327680 | `wide/12` |
| `initialwide48` | `initial` | 0.15 | `256x48` | 48 | 8192 | 125 GiB | 458752 | `wide/48` |
| `online1m` | `online` | 0.15 | `1024x8` | 8 | 8192 | 85 GiB | 622592 | `normal/8` |
| `online256` | `online` | 0.15 | `256x32` | 32 | 8192 | 85 GiB | 917504 | `normal/32` |
| `onlineshort16` | `online` | 0.15 | `16x1,16x4,16x32,64x8` | 32 | 8192 | 15 GiB | 917504 | `normal/32` |
| `onlineshort4` | `online` | 0.15 | `4x1,4x4,4x32,4x96,4x128` | 128 | 2048 | 15 GiB | 917504 | `normal/128` |
| `onlinewide12` | `online` | 0.15 | `1024x12` | 12 | 4096 | 125 GiB | 327680 | `wide/12` |
| `onlinewide48` | `online` | 0.15 | `256x48` | 48 | 8192 | 125 GiB | 458752 | `wide/48` |
| `untuned1m` | `Untrained` | 0 | `1024x8` | 8 | 8192 | 85 GiB | 622592 | `normal/8` |
| `zero1m` | `widen` | 0 | `1024x8` | 8 | 8192 | 85 GiB | 622592 | `normal/8` |

Use the same normal and wide [input directories](README.md#prepare-the-remaining-inputs) as the earlier benchmarks.

For the independent controls use the 32 × 256K and 8 × 1M commands with their own update files and a bonus of 0.15. For the GPU-only controls use `benchmarks/waves.py` with the batch, chunk and wave size shown in the [run records](../results/native/decode/). `info.wave` is the active GPU-only batch limit in these comparisons. Timing includes all batches. The [accounting rules](README.md#what-counts-as-throughput) also apply to the joint model.

### Kernel and I/O checks

Run the [window test](../scripts/test_streaming_prefill.py) and the [selection check](../scripts/test_resident_scores.py) on the 15 GiB build. The latter runs both scoring kernels within the same CUDA Graph. It compares every active score, counts set changes against a repeated reference and verifies that the 512 distinct in-range IDs attain the exact top scores. Ties can change membership at the cutoff. Order is unspecified. Its timings include both implementations and are excluded from the throughput tables.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local.so"
RESULT=window.json bash runtime/run.sh python3 -B -u scripts/test_streaming_prefill.py
RESULT=compare.json bash runtime/run.sh python3 -B -u scripts/test_resident_scores.py \
  --mode offload_m3_v2 --matrix 16x4,16x32,64x8 --max-reqs 32 \
  --host-input --mem-fraction-static .94 --prompt-dir /work/normal/32 \
  --prefill-chunk 8192 --fp8-linear /work/linear.safetensors \
  --hbm-slots 196608 --residency-bonus .15
```

For **Frozen**, use the same L−3 commands, omit `--adaptation`, unset `ADAPTER` to load the bundled heads and set the residency bonus to 0.15. For **Untrained**, omit `--adaptation`, set `ADAPTER=native:residual` for that invocation and use a zero bonus. This reads the unchanged model's own projections early. The `flow` runs use Aligned at +0.075. The benchmark matrix takes `--residency-bonus`. Quality, full-answer and LongBench commands take `--bonus`. Keep the original pool sizes and output limits.

To reproduce the dense scoring control on Frozen, use a separate clean copy with the [dense scoring patch](dense-scoring.patch). Apply it with `git apply benchmarks/dense-scoring.patch`. Run the same 32 × 256K and 8 × 1M L−3 commands in each copy without `--adaptation`. Leave `ADAPTER` unset. Both use the same first index scan, prefill algorithm and GPU pool. The control reads every compressed key at L before masking unavailable scores. The default second scan skips the keys of unavailable pages.

For the Native +0.15 control, use both [read profiles](README.md#isolate-the-prefetch-window) with the unchanged model and `ADAPTER=native:residual`, no `--adaptation`, and `--bonus .15`. We used `--adaptation /work/online/step0.safetensors` to record the hash of the original tensors. Use the same 32 × 256K inputs, batch, GPU pool and forced continuation for both runs. Only the Local library changes.

For the earlier Shared study repeat [the early and late read profiles](README.md#isolate-the-prefetch-window) with `--adaptation /work/shared.safetensors --bonus .15` in both commands. Specify the bonus once. The late library moves read submission only. The profiler measures overlap between GPU operations, including the queue poll. The unprofiled section measures how much earlier submission changes step time.

## Long-context quality

Use [the paired replay](README.md#compare-decisions-across-models) with `"${joint[@]}"` in place of `"${early[@]}"` and change `--bonus .15` to `--bonus 0` for Aligned. The reference is still the unmodified on-demand selector, with the same slots, FP8 projections, prompts, continuation tokens and batch size. Use different filenames for the joint model. `--pages` saves decisions on the actual model trajectory. `paired_pages.py` evaluates them using attention probabilities recorded independently on the original model.

Use the joint decode command with `--prompt-dir /work/qa` to answer the packed HotpotQA questions. Run [the evaluator](README.md#accuracy) on the private JSON output. For the 1M tests, use 8 requests, 622,592 slots and the same 85 GiB build. The QA input length is 1,048,064 tokens per request. No prompt is shared across rows within the batch.

### Same weights, different access to KV

On 256K inputs the unrestricted control runs two rows at a time. The SSD comparison runs 32 rows at once. The original weights have a matched two-row control too. Use the same document IDs and targets for every run. Stop the target before the GPU-only control.

```bash
unset SHARED_PARTITION LOCAL_LIB
RESULT=joint-unrestricted-256.json bash runtime/run.sh python3 -B -u benchmarks/quality.py \
  --mode hbm --adaptation /work/shared.safetensors --inputs /work/normal/holdout-32 \
  --batch 32 --wave 2 --context 262144 --chunk 8192 --fraction .92 \
  --fp8-linear /work/linear.safetensors
```

Repeat with each of the independent checkpoints. Omit `--adaptation` and its argument for the original checkpoint. At 1M use the same eight-way SSD configuration for both models. The on-demand command below gives the trained shared model its own full sparse selection. Reattach [the disposable target](../runtime/README.md#attach-one-disposable-partition) and set `SHARED_PARTITION` before continuing.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
RESULT=joint-unrestricted-1m.json bash runtime/run.sh python3 -B -u benchmarks/quality.py \
  --mode offload_m0_v2 --adaptation /work/shared.safetensors --inputs /work/normal/holdout-8 \
  --batch 8 --context 1048064 --chunk 8192 --hbm-slots 622592 \
  --fp8-linear /work/linear.safetensors
```

For the deployed model use `--mode offload_m3_v2 --bonus .15` instead of `--mode offload_m0_v2`. Keep the same update file, slots and target IDs. Stop the target after the runs.

For the follow-up QA check at 8 × 1M, run the same packed QA matrix with the shared update file, `--mode offload_m0_v2` and `--residency-bonus 0`. Compare with `offload_m3_v2` at bonus 0.15. Use the same GPU pool, prompts and output cap. Score the two files separately. This check was added after seeing the shared model’s 1M QA score.

### Repeated output on the timing prompts

For the follow-up `unlocked1m` run use the `jz1m` matrix with the same shared checkpoint. Change only the mode to `offload_m0_v2` and the residency bonus to zero. Apply the following diagnostic to each row of the raw matrix JSON. It returns the shortest exact period at the end of a response, followed by duplicate and total eight-token spans. A period of zero means the suffix test did not trigger.

```python
def inspect(row):
    ids = row["output_ids"][:row["stop"]]
    n = max(0, len(ids) - 7)
    duplicate = n - len({tuple(ids[i:i + 8]) for i in range(n)})
    for period in range(1, 33):
        window = max(48, 4 * period)
        if len(ids) >= window and ids[-window:-period] == ids[period - window:]:
            return period, duplicate, n
    return 0, duplicate, n
```

The [published rows](../results/joint/storage/repetition.csv) use the same output digests as the timings. Each digest covers all 256 generated token IDs as little-endian signed 32-bit integers. The diagnostic stops before EOS. We added this check after seeing a repeated answer and kept the fixed-length throughput definition unchanged.

### Revisit the residency bonus

Repeat the three 8 × 1M tests with the Shared weights. For the briefing matrix (`zero1m`) and packed QA (`qazero1m`), set `--residency-bonus 0`. For language modeling (`pplzero1m`), set `--bonus 0 --pages` and run the same attention replay. Keep the L−3 policy, 622,592 slots, 8,192-token prefill chunk, 85 GiB build and one read round. For the 32 × 256K comparisons change the matrix to `256x32`, use 917,504 slots and switch to the 32-row input files. The on-demand controls above change the read schedule too.

The number of distinct prompt pages comes from the final selections at steps 17, 32, …, 242 on the same forced continuations. This can be checked offline with NumPy from the checkout root.

```bash
python3 -B - <<'PYTHON'
import json
from pathlib import Path
import numpy as np
root = Path("results/native/quality")
coverage = {}
for run in ("refnat1m", "pplz1m", "pplzero1m"):
    history = json.loads((root / (run + ".json")).read_text())["context"] // 4
    with np.load(root / (run + ".pages.npz"), allow_pickle=False) as data:
        pages = data["pages"].transpose(1, 2, 0, 3)
    coverage[run] = np.array([[np.unique(x[x < history]).size for x in layer] for layer in pages])
    print(run, coverage[run].mean())
change = coverage["pplzero1m"] - coverage["pplz1m"]
print("Increased", (change > 0).sum(), "of", change.size, "pairs")
print("Per request", change.mean(axis=0))
PYTHON
```

### Put the N-gram table on the SSD

Attach the [disposable target](../runtime/README.md#attach-one-disposable-partition) and provide **at least 85 GiB plus 20,480,458,752 bytes**. The table occupies the address range immediately after the KV region. The second command overwrites that region. Both use the same update and FP8 linear weights.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
args=(python3 -B -u benchmarks/memory.py --mode offload_m3_v2 --adaptation /work/shared.safetensors
      --matrix 16x32,64x32 --max-reqs 32 --host-input --mem-fraction-static .94
      --prompt-dir /work/normal/32 --prefill-chunk 8192 --fp8-linear /work/linear.safetensors
      --hbm-slots 917504 --residency-bonus .15)
RESULT=nghost.json bash runtime/run.sh "${args[@]}"
RESULT=ngssd.json bash runtime/run.sh "${args[@]}" --ssd-ngram
```

The two memory records per file correspond to the matrix entries in order. Read `after` in each row to compare active pinned bytes and process RSS. Check `on_ssd`, the table size and the prompt digests. [Measurements](../results/joint/READS.md) include prefill and warm decode separately.

The released `--ssd-ngram` coalesces repeated row IDs during prefill. To reproduce the plain SSD baseline, use a separate copy with only [the original gather](https://github.com/SaladDay/qwen4-mflashkv/blob/fbc699f7a1c4461302ef69d36faa8957485d771a/scripts/ssd_embedding.py). This keeps the current training, weights, GPU pool and scoring kernels. Run the host command twice with two distinct output paths for the same-placement control.

```bash
plain=$(mktemp -d)
git archive HEAD | tar -x -C "$plain"
git show fbc699f7a1c4461302ef69d36faa8957485d771a:scripts/ssd_embedding.py > "$plain/scripts/ssd_embedding.py"
(cd "$plain" && RESULT=ngplain.json bash runtime/run.sh "${args[@]}" --ssd-ngram)
```

To check the BF16 row values directly, first run `scripts/test_ssd_embedding.py` with enough scratch space for the selected build and table. For the in-model check use another clean copy. This test allocates both the pinned and SSD tables. Each call compares the two results on the original model IDs, including during CUDA Graph replay. Only the SSD values feed the model. Timings from this copy are excluded.

```bash
check=$(mktemp -d)
git archive HEAD | tar -x -C "$check"
(cd "$check" && git apply benchmarks/verify-table.patch &&
  RESULT=ngcompare.json bash runtime/run.sh "${args[@]}" --ssd-ngram)
```

Each `MATCH` line gives the input length, number of rows compared, number of rows with any unequal bits and expected row count. Each prompt needs 16 rows per token for prefill and 255 decode calls. The first output token comes from prefill. Stop the target after all runs.

### Screen read policies offline

Use the [same 16 development captures](../training/README.md#select-a-prefetch-policy) as in the calibration study. This command needs one GPU, the Frozen heads and no storage target. It does not load Aligned. Each row identifies a document, layer and policy. Average the page counts across all ten layers and the eight documents at each length. Multiply by ten and the batch size, then divide by 256 for MiB per step.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
bash runtime/run.sh python3 -B benchmarks/calibrate.py --forecast \
  --capture /work/dense --out /work/forecast.jsonl
```

The [release table](../results/joint/storage/forecast.csv) records these results as CSV. Run throughput, long generation, question answering and language modeling separately with the same model update, read policy and slot budget on the physical NVMe path.

### Check repetition on other long prompts

The [fluency test](fluency.py) uses all eight held-out instruction packets with at least one million input tokens. [Rebuild the audited packets](../training/README.md#rebuild-the-corpus) first. The test reads IDs up to the first token of the assistant response. It generates from the exact preceding context without providing the reference answer.

We ran this check on a separate RTX 5090. A [test-only patch](test-pages.patch) replaces NVMe transfers with CUDA access to mapped host pages. It uses the same GPU slot limits, LRU, prefetch schedule, selection and attention as the runtime. **Do not use this build for performance results.** It needs 15 GiB of pinned memory in addition to the host embeddings. It requires no target module or partition. Keep the test build separate from the real backend.

After [building the MFlashKV libraries](../runtime/README.md#build-the-local-backend), use the following commands from the checkout root. The test of ordered writes and shuffled reads includes an intentionally invalid page and must report `invalid_rejected`.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
test -n "$MFLASHKV_ROOT"
diag=$(mktemp -d)
cp -R src Makefile "$diag/"
git apply --check benchmarks/test-pages.patch
patch -d "$diag" -p1 <benchmarks/test-pages.patch
make -C "$diag" local MFLASHKV_ROOT="$MFLASHKV_ROOT"
test ! -e "$WORK/test-pages.so"
cp "$diag/build/libmflashkv_qwen4_local.so" "$WORK/test-pages.so"
check=(env MFLASHKV_LIB_PATH=/work/test-pages.so python3 -B -u)
RESULT=test-pages.json bash runtime/run.sh "${check[@]}" scripts/test_streaming_prefill.py
check+=(benchmarks/fluency.py --inputs /work/candidates --manifest /work/audit/manifest.jsonl
        --fp8-linear /work/linear.safetensors)
RESULT=base.json bash runtime/run.sh "${check[@]}" --mode offload_m0_v2 --bonus 0
RESULT=frozen.json bash runtime/run.sh "${check[@]}" --mode offload_m3_v2 --bonus .15
check+=(--adaptation /work/shared.safetensors)
RESULT=shared.json bash runtime/run.sh "${check[@]}" --mode offload_m3_v2 --bonus .15
RESULT=zero.json bash runtime/run.sh "${check[@]}" --mode offload_m3_v2 --bonus 0
RESULT=free.json bash runtime/run.sh "${check[@]}" --mode offload_m0_v2 --bonus 0
```

For Independent, Relative and Aligned repeat the Shared command at +0.15 with the corresponding file in place of `/work/shared.safetensors`. Set a fresh output name each time. Each file contains eight JSON records, one per line. [Results by document](../results/joint/storage/fluency.csv) include the first cycle and its period in tokens. A positive period indicates an exact repeated span of at least 48 tokens and at least four periods anywhere before EOS or the 1,024-token limit.

For private review, pass `--save-ids` to `fluency.py` or `complete.py`. This adds the full pre-EOS token list as `output_ids`. Keep these files private. All published repetition counts use these IDs before decoding to text.

The `longest_repeat` column measures the longest token sequence found twice in an answer. Overlap is allowed. For each offset from one to the length minus one, align the response with a shifted copy. Count the longest run of matching tokens across offsets. This additional check catches repeated passages farther apart than the short-cycle test can see.

To reproduce the [red marks](../results/joint/storage/repeat-positions.csv) from the token list passed to `repetition`, number the tokens starting at one. Record each index `j` from eight through the final token where `tuple(ids[j-8:j])` appeared at an earlier index. The file groups consecutive end positions into inclusive ranges. Prompts without a repeated window have no entry. The [prompt table](../results/joint/storage/fluency.csv) has all rows and digests.

To check longer outputs, repeat the Original, Frozen, untrained Native (no bonus), Shared (no bonus) and Aligned (no bonus and +0.075) commands with `--max-new 8192` and new result names. All eight prompts fit unchanged. For Aligned use its own update in place of the Shared file. For Native use the Frozen command with `ADAPTER=native:residual`, no adaptation file and `--bonus 0`. For Native at +0.15 use the same command with `--bonus .15`. For Online, Response, Recovery, Distill, Replay, Index and Index + Mixer unset `ADAPTER`, pass the corresponding file to `--adaptation` and use `--bonus .15`. No answer tokens are supplied to the model.

For the two multi-question packets, include `--save-ids`. Decode the answer IDs using the pinned vocabulary before normalizing whitespace. Hide the model names, row identity and gold answers. Read responses in order of the first 12 hex characters of SHA256 over the ASCII bytes of `Q4 held out QA review`, a newline and the generated little-endian int32 IDs. Save the character offsets of each explicit short answer, zero-based with the end excluded. Use the final answer label or a clearly designated numbered answer. Keep all qualifiers. Ignore surrounding Markdown and labels. Omit ambiguous answers, missing answers and explicit abstentions. Count all three as incorrect. Evidence alone is insufficient.

Lock the offsets before reading references. Compare the selected spans with the 66 ordered `Answer: ` entries in the first assistant span using [HotpotQA normalization and F1](hotpot.py). We publish the [offsets and scores](../results/joint/storage/deep-qa.csv) without response text. Replaying an offset requires the exact output digest. For fresh generations, review the spans again.

### Finish the briefings at a million tokens

A 256-token timing window can miss a loop later in the answer. We left enough space for 4,096 new tokens by shortening each timing input from 1,048,064 to 1,044,480 tokens. The document order and instruction are the same. The last excerpt in each input can change. Run [packet preparation](README.md#prepare-the-remaining-inputs) without validation documents for this eight-request batch.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
GPU=cpu bash runtime/run.sh python3 -B benchmarks/packets.py /work/normal --batch 8 --sizes 1020
```

Run the same [mapped page test](#check-repetition-on-other-long-prompts) with a larger address range. The 85 GiB build uses 85 GiB of pinned host memory for the pages plus the embeddings, software and model loader. We started with over 175 GiB available to the job across both NUMA nodes and ran one such job at a time. Keep the working tree, `diag` directory and build settings from the earlier test. The smoke test should report `invalid_rejected` here too.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
make -C "$diag" local LOCAL_PAGES=2228224 MFLASHKV_ROOT="$MFLASHKV_ROOT"
test ! -e "$WORK/test-pages-85.so"
cp "$diag/build/libmflashkv_qwen4_local_2228224.so" "$WORK/test-pages-85.so"
mapped=(env MFLASHKV_LIB_PATH=/work/test-pages-85.so python3 -B -u)
RESULT=test-pages-85.json bash runtime/run.sh "${mapped[@]}" scripts/test_streaming_prefill.py
```

All eight requests run concurrently. After EOS, a row holds its slot and no further tokens from it count. The resulting file contains digests, lengths and repetition counts for the entire response up to the first EOS. Exclude all timing fields from the mapped tests.

```bash
run=("${mapped[@]}" benchmarks/complete.py --inputs /work/normal/8 --batch 8
     --context 1044480 --max-new 4096 --chunk 8192 --hbm-slots 622592
     --fraction .94 --fp8-linear /work/linear.safetensors)
RESULT=briefbase.json bash runtime/run.sh "${run[@]}" --mode offload_m0_v2
RESULT=brieffrozen.json bash runtime/run.sh "${run[@]}" --mode offload_m3_v2 --bonus .15
RESULT=briefshared.json bash runtime/run.sh "${run[@]}" --mode offload_m3_v2 --bonus .15 \
    --adaptation /work/shared.safetensors
```

Use a distinct output path for each additional run. For the no-bonus run use `--bonus 0` with the same Shared weights. For the same-weight on-demand control use `--mode offload_m0_v2 --adaptation /work/shared.safetensors` without a bonus. Use Aligned with both bonuses in the same way. For 32 × 256K, change to `--inputs /work/normal/32 --batch 32 --context 262144 --max-new 2048 --hbm-slots 917504`. The [generation check](../results/joint/READS.md) uses the same cycle and duplicate definitions as the held-out instruction test. Reaching EOS alone does not imply a correct answer.

To replay the 85 GiB [quality checks](#long-context-quality) without a target, use the same `mapped` command prefix in place of `python3 -B -u` for every model in a comparison. Use identical slot limits, weights and bonus values. Compare next-token losses on the same targets and score the same eight questions per document. The [diagnostic page store](test-pages.patch) only changes where read and write requests go. Do not use it to estimate SSD traffic, overlap, hardware requirements or performance. It cannot run `--ssd-ngram`.

The matrix, quality and completion runners detect the test library and mark mapped records with `"transport": "mapped_host"`. Keep them in a separate tree. The summarizer permits these records only for quality and QA tables. Older mapped results without the marker need it added before aggregation. For the published runs, the following CPU commands reproduce the mapped quality and QA tables exactly. The last column of the quality table is a page count per step.

```bash
python3 -B benchmarks/summarize.py results/joint/storage/mapped "$WORK/mapped-summary"
diff -u results/joint/storage/mapped/quality.csv "$WORK/mapped-summary/quality.csv"
diff -u results/joint/storage/mapped/qa.csv "$WORK/mapped-summary/qa.csv"
```

For the physical NVMe check, finish all mapped tests and attach the [dedicated scratch partition](../runtime/README.md#attach-one-disposable-partition). Use the 85 GiB library and keep the same slot budget, token limits, prompts and greedy decoding. The first two commands compare Original on demand with Aligned using early reads. The third gives the same Aligned model unrestricted on-demand access.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
inputs=(python3 -B -u benchmarks/complete.py --inputs /work/normal/8 --batch 8
        --context 1044480 --max-new 4096 --chunk 8192 --hbm-slots 622592
        --fraction .94 --fp8-linear /work/linear.safetensors --save-ids)
RESULT=ssd-original.json bash runtime/run.sh "${inputs[@]}" --mode offload_m0_v2
RESULT=ssd-aligned.json bash runtime/run.sh "${inputs[@]}" --mode offload_m3_v2 --bonus 0 \
  --adaptation /work/joint.safetensors
RESULT=ssd-aligned-ondemand.json bash runtime/run.sh "${inputs[@]}" --mode offload_m0_v2 \
  --adaptation /work/joint.safetensors
RESULT=ssd-aligned-mild.json bash runtime/run.sh "${inputs[@]}" --mode offload_m3_v2 \
  --bonus .075 --adaptation /work/joint.safetensors
RESULT=ssd-frozen.json bash runtime/run.sh "${inputs[@]}" --mode offload_m3_v2 --bonus .15
ADAPTER=native:residual RESULT=ssd-native.json bash runtime/run.sh "${inputs[@]}" \
  --mode offload_m3_v2 --bonus 0
```

For the [joint model comparison](../results/joint/ONLINE.md#did-the-model-finish), keep the same 85 GiB build. Use the pinned base with the update file on disk. Repeat the second command with the other checkpoint filenames to check the other fits at 1M. Use distinct result paths.

```bash
unset ADAPTER
ADAPTER=native:residual RESULT=native-1m-reply.json bash runtime/run.sh "${inputs[@]}" --mode offload_m3_v2 --bonus .15
RESULT=distill-1m-reply.json bash runtime/run.sh "${inputs[@]}" --mode offload_m3_v2 --bonus .15 \
  --adaptation /work/distill.safetensors

more=(python3 -B -u benchmarks/complete.py --inputs /work/normal/32 --batch 32
      --context 262144 --max-new 4096 --chunk 8192 --hbm-slots 917504
      --fraction .94 --fp8-linear /work/linear.safetensors --save-ids)
RESULT=original-256-reply.json bash runtime/run.sh "${more[@]}" --mode offload_m0_v2
ADAPTER=native:residual RESULT=native-256-reply.json bash runtime/run.sh "${more[@]}" --mode offload_m3_v2 --bonus .15
RESULT=distill-256-reply.json bash runtime/run.sh "${more[@]}" --mode offload_m3_v2 --bonus .15 \
  --adaptation /work/distill.safetensors
```

Stop the target after the last job. `--save-ids` keeps private response IDs for the draft and long-repeat checks. The public records omit these IDs.

For the [numbered-list check](../results/joint/storage/numbered.csv), read lines that begin with a decimal ordinal, a period or closing parenthesis, a space and the item text. Remove the ordinal and trim the remaining text. Within consecutively numbered runs, find the longest exact cycle of 1 to 32 item texts that spans at least eight items and four full periods. This complements the token check when the number changes on every line.

### Continue a fixed failure history

Keep the private output of the Aligned NVMe briefing above. Rerun with `--save-ids` and a fresh result name if the file lacks the full response IDs. Use that same file for every replay. Prepare the eight 1,044,480-token inputs, 85 GiB library and disposable NVMe target exactly as in the physical briefing. Do not concatenate the generated prefix with the initial prompt. Each step of the prefix rebuilds the recurrent state and page directory through decode.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
for cut in 1800 2200
do
  order=(base all l3)
  if [[ "$cut" == 2200 ]]; then order=(l3 all base); fi
  for arm in "${order[@]}"
  do
    case "$arm" in
      base) policy=(--mode offload_m0_v2) ;;
      all)  policy=(--mode offload_m0_v2 --adaptation /work/joint.safetensors) ;;
      l3)   policy=(--mode offload_m3_v2 --adaptation /work/joint.safetensors) ;;
    esac
    RESULT="cut$arm$cut.json" bash runtime/run.sh python3 -B -u benchmarks/replay_prefix.py \
      --history /work/ssd-aligned.json --inputs /work/normal/8 --row 2 --cut "$cut" \
      --fp8-linear /work/linear.safetensors "${policy[@]}"
  done
done
```

To repeat the follow-up, use the same recording and the Aligned L−3 command with `--cut 1800 --bonus .075`. Change the result filename. Do not replace the six original replays. Stop the target after the last job. The selected row receives the first `cut` tokens of its recorded answer. Only this row switches to greedy decoding for the remaining steps. All other rows receive their recorded tokens for the entire run, padded with EOS after their own stop. The process exits at the selected row's first EOS or a total of 4,096 tokens, counting the prefix. The optional `--save-ids` flag saves only the free continuation on this run.

[Per-step files](../results/joint/storage/prefix/) use zero-based token offsets. Entry 0 of `nll` and `matched` measures the prediction at offset 1, since prefill has already supplied the first prediction. For each cut, check that the prompt digests, prefix digest and history digest match across all arms. The history digest covers the 4,095 × 8 int32 input array in step-major little-endian order before any generated values are inserted. The unused tail of the selected row contains EOS padding (248044). The public data include hashes and per-step scores. Different greedy runs can produce different source answers. To reproduce an exact trajectory one needs the original private recording.

### Profile eight 1M requests

Use the same 85 GiB library, trained weights and GPU as the timing study. Profile Aligned first, then compare the two residency policies on Shared. A second pair uses identical next-token inputs to compare early and on-demand reads. Use an idle card with GPU metrics enabled for the profiler. The `gb20x` set is specific to this GPU. Do not run a second profiler or model on the same device.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
for tag in memaligned memdecode memzero memearly memnative
do
  weights=shared.safetensors
  case "$tag" in
    memaligned) weights=joint.safetensors; args=(--mode offload_m3_v2 --bonus 0 --inputs /work/normal/8 --trace greedy) ;;
    memdecode) args=(--mode offload_m3_v2 --bonus .15 --inputs /work/normal/8 --trace greedy) ;;
    memzero)   args=(--mode offload_m3_v2 --bonus 0 --inputs /work/normal/8 --trace greedy) ;;
    memearly)  args=(--mode offload_m3_v2 --bonus .15 --inputs /work/normal/holdout-8 --trace forced) ;;
    memnative) args=(--mode offload_m0_v2 --bonus 0 --inputs /work/normal/holdout-8 --trace forced) ;;
  esac
  RESULT="$tag.json" bash runtime/run.sh nsys profile --trace=cuda,nvtx --sample=none \
    --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=stop --kill=none --gpu-metrics-devices=cuda-visible \
    --gpu-metrics-set=gb20x --gpu-metrics-frequency=50000 --output="/work/$tag" \
    python3 -B -u benchmarks/quality.py --adaptation "/work/$weights" \
    --context 1048064 --batch 8 --chunk 8192 --hbm-slots 622592 \
    --fp8-linear /work/linear.safetensors "${args[@]}"
done
```

Stop the target and export with the same version of Nsight Systems that made the recordings. The following script retains relative times, short kernel names and five counters. It measures GPU graph spans separately from the unprofiled step times in the result JSON.

```bash
unset SHARED_PARTITION LOCAL_LIB
for tag in memaligned memdecode memzero memearly memnative
do
  GPU=cpu bash runtime/run.sh nsys export -t sqlite -o "/work/$tag.sqlite" "/work/$tag.nsys-rep"
  python3 benchmarks/profile_decode.py "$WORK/$tag" --sqlite "$WORK/$tag.sqlite" > "$WORK/$tag-stats.json"
done
```

To replay the published analysis on CPU, run `python3 benchmarks/profile_decode.py results/joint/profile/memdecode`. Substitute a different run name to check the other four traces. The [profile report](../results/joint/PROFILE.md) lists operator assignments, overlap and sampling limitations.

## Paired task evaluation

The benchmark scripts save responses in a private work directory. The repository includes only checksums, predictions for the multiple-choice task, correctness indicators and aggregate scores. Run all variants on the same inputs, in the same order, with greedy decoding and reasoning disabled. Each arm runs once.

### LongBench v2

Use the pinned [data](https://huggingface.co/datasets/zai-org/LongBench-v2) and [English zero-shot prompt](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/prompts/0shot.txt) under their original terms. The preparation command verifies both SHA256 hashes. Unset the storage variables for CPU work.

```bash
unset SHARED_PARTITION LOCAL_LIB
mkdir "$WORK/longbench"
curl -fL https://huggingface.co/datasets/zai-org/LongBench-v2/resolve/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json \
  -o "$WORK/longbench/data.json"
curl -fL https://raw.githubusercontent.com/THUDM/LongBench/2e00731f8d0bff23dc4325161044d0ed8af94c1e/prompts/0shot.txt \
  -o "$WORK/longbench/0shot.txt"
GPU=cpu bash runtime/run.sh python3 -B benchmarks/longbench.py --folder /work/longbench --prepare
```

[Attach the disposable target](../runtime/README.md#attach-one-disposable-partition) and use the 15 GiB build. The original model issues on-demand reads for the exact sparse index selection. Both runs use one request, 917,504 GPU slots, 8,192-token prefill chunks, the same FP8 linear weights and a 128-token output cap. The model sees the first and last part of any context exceeding the input limit. We add zero to three newlines before the assistant turn to align input lengths. This is a matched system evaluation with the [official answer format](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/pred.py). The prompt and decoding settings matter for comparisons with other evaluations.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local.so"
for arm in original joint
do
  args=(--mode offload_m0_v2)
  if [[ "$arm" == joint ]]; then
    args=(--mode offload_m3_v2 --bonus 0 --adaptation /work/joint.safetensors)
  fi
  for span in 0:2 2:20 20:60 60:150 150:503
  do
    RESULT="lb-$arm-${span%:*}.jsonl" bash runtime/run.sh python3 -B -u benchmarks/longbench.py \
      --folder /work/longbench --fp8-linear /work/linear.safetensors "${args[@]}" \
      --start "${span%:*}" --stop "${span#*:}"
  done
done
```

Stop the target. The commands compare Original and Aligned with no residency bonus. The scorer requires all 503 questions, checks the candidate policy and counts invalid answers as incorrect.

```bash
unset SHARED_PARTITION LOCAL_LIB
python3 benchmarks/score_longbench.py "$WORK/longbench" "$WORK/lb-results" \
  --original "$WORK"/lb-original-*.jsonl --joint "$WORK"/lb-joint-*.jsonl
```

For another checkpoint or read policy, use a fresh output path for each span and a fresh scoring directory. Keep the same five original files. Use `--bonus 0` for each span in the no-bonus comparison, `--bonus .075` for the mild Aligned policy and `--bonus .15` for the other candidates. For Frozen, omit `--adaptation` and leave `ADAPTER` unset. The output will record the bundled predictor file's SHA256. The scorer checks that all 503 candidate answers use the same update and bonus.

For the capacity slice, select rows where `length // 4 + 32 > slots // 10`. These prompts exceed the per-layer GPU pool with the 128-token output reservation. Use the same paired bootstrap on those rows. Split them by `trim > 0` to distinguish the 33 shortened prompts. The selection depends only on the allocation and prompt length.

#### Page placement during this study

[Recorded ranges](../results/joint/longbench/transport.csv) are zero-based, end-exclusive offsets in descending order of input length. The reference in the main comparison uses the physical queue. For a `Mapped host` range, build the [15 GiB diagnostic library](#check-repetition-on-other-long-prompts) separately and leave the storage device detached. Use the same model arguments, input range and scoring code. For example, for the last 361 Shared prompts use the following command with the Shared update in `shared.safetensors`.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
RESULT=lb-joint-142.jsonl bash runtime/run.sh env MFLASHKV_LIB_PATH=/work/test-pages.so \
  python3 -B -u benchmarks/longbench.py --folder /work/longbench --fp8-linear /work/linear.safetensors \
  --mode offload_m3_v2 --bonus .15 --adaptation /work/shared.safetensors --start 142 --stop 503
```

The [Online comparison](../results/joint/ONLINE.md#task-accuracy-under-a-matched-policy) uses mapped pages for **both** sides. Run the same test library for on-demand Original, step 0, Online, Response, Recovery, Distill and Replay. Use ranges `0:15 15:60 60:503` for the six +0.15 checkpoints and both new updates. For Native **without a bonus** and Aligned +0.075 use `0:33 33:503`. Use the same scorer with the mapped Original outputs in place of the physical references. The number of input files can differ between arms.

Use either the uninterrupted commands or the recorded ranges for each arm. Keep them in separate output directories. Provide the scorer with exactly one answer per question. Sample a fresh arm with its declared access policy even on prompts where every page fits in the GPU pool. Do not compare throughput between transports.

The Aligned +0.075 and untrained Native follow-ups use the 15 GiB mapped library for all 503 prompts. For each of these two candidates use boundaries 0, 33 and 503. For Native set `ADAPTER=native:residual`, omit `--adaptation` and use `--bonus 0`. The scorer labels this control `native:residual` in place of a file digest. The [matched Original run](../results/joint/longbench/mapped-original.csv) uses the ranges in the placement file. Score these together, keeping the physical baseline separate.

### IFEval

This control measures instruction following with no SSD traffic. The first arm uses the original NVFP4 model with its original BF16 projections. The second adds the FP8 projections used in the long-context experiments. The third also applies the trained mixer and index weights. For Distill, Index or Index + Mixer replace `/work/joint.safetensors` with `/work/distill.safetensors`, `/work/index.safetensors` or `/work/mixer.safetensors`. Use a separate output file per model. Use the same GPU, input order and 2,048-token cap for all three runs.

```bash
unset SHARED_PARTITION LOCAL_LIB
ref=e6890f85757dd84e27ca6df2dd30651dafad28e0
mkdir -p "$WORK/google/instruction_following_eval/data"
for name in data/input_data.jsonl evaluation_lib.py instructions.py instructions_registry.py instructions_util.py
do
  curl -fL "https://raw.githubusercontent.com/google-research/google-research/$ref/instruction_following_eval/$name" \
    -o "$WORK/google/instruction_following_eval/$name"
done
for arm in original linear joint
do
  args=()
  if [[ "$arm" != original ]]; then args+=(--fp8-linear /work/linear.safetensors); fi
  if [[ "$arm" == joint ]]; then args+=(--adaptation /work/joint.safetensors); fi
  bash runtime/run.sh python3 -B -u benchmarks/ifeval.py \
    /work/google/instruction_following_eval/data/input_data.jsonl "/work/$arm.jsonl" "${args[@]}"
done
```

Run the [Google verifiers](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval) locally. We use the published strict and loose checks, fixing the language detector seed at zero. Strict prompt accuracy requires every constraint for the prompt to pass.

```bash
python3.12 -m venv "$WORK/ifenv"
py="$WORK/ifenv/bin/python"
"$py" -m pip install langdetect==1.0.9 nltk==3.9.2 immutabledict==4.2.1 absl-py==2.3.1
export NLTK_DATA="$WORK/nltk"
"$py" -m nltk.downloader -d "$NLTK_DATA" punkt_tab
echo "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106  $NLTK_DATA/tokenizers/punkt_tab.zip" | sha256sum -c
for arm in original linear joint
do
  PYTHONPATH="$WORK/google" "$py" benchmarks/ifeval.py \
    "$WORK/google/instruction_following_eval/data/input_data.jsonl" "$WORK/$arm.jsonl" \
    --scores "$WORK/$arm-scores.jsonl"
done
```

### Recompute the published comparisons

These commands need only the repository and Python 3.11 or later. The first checks the ordered inputs, per-step times, token counts, page counters and paired losses. The second compares Shared (`widen`) and Aligned without the bonus (`alignzero`) to the original model and the two independent checkpoints. The GPU-only IFEval suite uses `align` for Aligned because no KV is on SSD. It resamples whole documents when multiple questions share a prompt. It uses the published verifier outcomes, so it can recompute the comparisons without redistributing prompts or generated text.

```bash
out=$(mktemp -d)
python3 benchmarks/summarize.py results/native "$out/runs" --baseline results/lookahead
python3 benchmarks/compare_joint.py results "$out/comparisons.csv"
for table in "$out"/runs/*.csv
do
  diff -u "results/native/$(basename "$table")" "$table"
done
diff -u results/joint/comparisons.csv "$out/comparisons.csv"
```

For the [step 0 vs step 384 comparison](../results/joint/ONLINE.md#task-accuracy-under-a-matched-policy), resample the difference for each question. To compare another update with step 0, replace `rows("online")` with `rows("index")`, `rows("mixer")`, `rows("distill")`, `rows("replay")`, `rows("response")` or `rows("recovery")`. These checkpoints use the same bonus and mapped pages. The last subset drops only the two question strings identified in the earlier corpus audit.

```bash
PYTHONPATH=benchmarks python3 - <<'PY'
import csv
from pathlib import Path
from summarize import paired

def rows(arm):
    with (Path("results/joint/longbench") / arm / "paired.csv").open() as f:
        return list(csv.DictReader(f))

before, after = rows("initial"), rows("online")
assert len(before) == len(after) == 503
pairs = list(zip(before, after))
assert all(a["sha256"] == b["sha256"] and a["slots"] == b["slots"]
           and float(a["bonus"]) == float(b["bonus"]) == .15 for a, b in pairs)
for group in [pairs,
              [(a, b) for a, b in pairs if int(a["length"]) // 4 + 32 > int(a["slots"]) // 10],
              [(a, b) for a, b in pairs if int(a["index"]) not in (8, 352)]]:
    d = [int(b["joint_correct"]) - int(a["joint_correct"]) for a, b in group]
    print(len(d), d.count(1), d.count(-1), paired(d, lambda x: x * 100))
PY
```
