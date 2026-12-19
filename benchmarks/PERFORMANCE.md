# Reproduce the Index performance study

Use one RTX 5090 for each run. Keep the GPU and the test partition exclusive during timing. Use a private work directory for all data and raw outputs.

## Check the weights and the short path

Follow [runtime setup](../runtime/README.md) and [install Index](../runtime/README.md#index-checkpoints). The commands below assume the pinned base in `MODEL`, the released replacement weights at `$WORK/index.safetensors` and the offline FP8 projections at `$WORK/linear.safetensors`. Use Bash from the checkout root. Every output needs a fresh name.

The three [configuration files](../runtime/tiles) dispatch the existing SGLang FP8 kernel by device and matrix shape. Enable them with `MFLASHKV_TUNED_FP8=1`. Omit this variable to reproduce the original dispatch. Use the same setting in the GPU-only and external KV runs. The two scheduling options are independent of that choice. Older trial records may omit the tuning flag because the first experiments mounted the tables directly. The report identifies these runs by name.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
export MFLASHKV_TUNED_FP8=1
bash runtime/run.sh python3 -B benchmarks/check_fp8.py /work/linear.safetensors
```

The check compares each of the 71 projections at 14 batch sizes, including both sides of each dispatch boundary. It reads model weights and makes no storage calls through MFlashKV.

To reproduce the isolated FP8 measurements, use a GPU with performance counters already enabled. Run both kernels on the same weights and activations. Do not attach a storage target. The four profiled launches are the default and tuned kernels for batch one, then the same pair for batch 32.

```bash
metrics=gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed
metrics+=,sm__throughput.avg.pct_of_peak_sustained_elapsed
metrics+=,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
bash runtime/run.sh ncu --profile-from-start off --metrics "$metrics" --csv --page raw \
  python3 -B benchmarks/check_fp8.py /work/linear.safetensors --profile
```

## Inspect the numerical evidence without a GPU

From the source root, use Python 3.11 or later to regenerate four tables directly from per-request records. The comparison includes the archived on-demand references. It checks byte-for-byte equality using the same Python version and math library. On other platforms, inspect any last-digit differences in floating-point results.

```bash
PYTHONPATH=benchmarks python3 -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from summarize import decode, quality, qa, write

r = Path("results")
s = r / "system"
with TemporaryDirectory() as tmp:
    d = Path(tmp)
    write(d / "decode.csv", decode([s / "decode"]))
    write(d / "holdout.csv", quality([s / "holdout"]))
    v = quality([r / "native/quality", s / "quality"])
    write(d / "quality.csv", (x for x in v if x["run"].startswith(("ppldual", "ppllayer", "pplcontrol"))
                              and x["reference"].startswith("refnat")))
    v = qa([r / "lookahead/qa", s / "qa"])
    write(d / "qa.csv", (x for x in v if x["run"].startswith(("qadual", "qalayer", "qacontrol"))))
    for name in ("decode.csv", "holdout.csv", "quality.csv", "qa.csv"):
        assert (d / name).read_bytes() == (s / name).read_bytes(), name
        print(name, "matched")
PY
```

The [v0.4.0 release](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.4.0) includes 26 sets of page selections from the mapped tests. Download `attention-pages-26.tar` and `replay.tar.gz` into a new empty directory and set `ASSETS` to its absolute path. From the v0.4.0 source root on Linux, verify both archives before extracting. The main study code and physical NVMe results are in the source tree.

```bash
set -euo pipefail
grep -E '  (attention-pages-26.tar|replay.tar.gz)$' results/system/SHA256SUMS |
  (cd "$ASSETS" && sha256sum -c)
export PAGES="$ASSETS/pages" REPLAY="$ASSETS/replay"
mkdir "$PAGES"
test ! -e "$REPLAY"
tar -xf "$ASSETS/attention-pages-26.tar" -C "$PAGES"
tar -xzf "$ASSETS/replay.tar.gz" -C "$ASSETS"
(cd "$REPLAY" && sha256sum -c SHA256SUMS)
```

The archive's `README.md` includes the GPU pool comparison, isolated prefill checks, alternative read policies and speculative decoding experiments. See [the page manifest](../results/system/holdout-sources.csv) for sizes and digests. The raw generated answers and private coding histories are excluded.

To check [attention coverage](../results/system/ACCURACY.md#how-many-useful-pages-leave-the-selection), rebuild all 18 main tables from the page IDs and teacher weights. Use a fresh `PAGES` directory populated as above. We checked on CPU with PyTorch 2.10 and NumPy. If a different reduction order or tie break changes a row, compare the underlying values.

```bash
cp results/system/holdout/*.json "$PAGES/"
for table in results/system/holdout/*.csv; do
    run=$(basename "$table" .csv)
    PYTHONPATH=benchmarks:training python3 -B benchmarks/paired_pages.py \
      "$PAGES/original-${run##*-}.json" "$PAGES/$run.json" "$PAGES/$run.csv"
    cmp "$PAGES/$run.csv" "$table"
done
```

The remaining three arrays cover the GPU pool size experiment in `$REPLAY/README.md`.

## Inputs

Build the [standard and wide report packets](README.md#prepare-the-remaining-inputs) first. Keep their token streams and corpus manifests. Add these sizes for the new runs.

```bash
GPU=cpu bash runtime/run.sh bash -euc '
  python3 -B benchmarks/packets.py /work/normal --batch 8 --sizes 1020
  python3 -B benchmarks/packets.py /work/normal --batch 16 --sizes 512
  python3 -B benchmarks/packets.py /work/normal --batch 64 --sizes 128
  python3 -B benchmarks/packets.py /work/normal --batch 128 --sizes 32
  python3 -B benchmarks/packets.py /work/wide --batch 12 --sizes 1019
  python3 -B benchmarks/packets.py /work/wide --batch 16 --sizes 1019 1023
  python3 -B benchmarks/packets.py /work/wide --batch 56 --sizes 256
  python3 -B benchmarks/packets.py /work/wide --batch 128 --sizes 64
  python3 -B benchmarks/holdout.py /work/normal --batch 128 --lengths 32768
  python3 -B benchmarks/holdout.py /work/wide --batch 56 --lengths 262144
  python3 -B benchmarks/holdout.py /work/wide --batch 16 --lengths 1047552
  python3 -B benchmarks/hotpot.py --data /work/data --out-32k /work/qa32
'
```

The 32K QA set has 128 prompts with eight questions each. The sampler skips the previous 256 questions and keeps their supporting titles out of the new evidence. All policies use identical prompts. These packed questions use HotpotQA validation data and a custom short-answer instruction.

## GPU-only baseline

Detach the NVMe target before measuring GPU-only throughput. Keep the same Index weights and FP8 dispatch. The benchmark checks each workload against its allocated token pool. A `CAPACITY_CUTOFF` records an infeasible batch in this configuration. It is not a timed sample.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
export MFLASHKV_TUNED_FP8=1
gpu_only=(python3 -B -u scripts/bench_fullcard_sglang.py --mode hbm
          --adaptation /work/index.safetensors --fp8-linear /work/linear.safetensors --host-input)
RESULT=hbm4.json bash runtime/run.sh "${gpu_only[@]}" \
  --matrix 4x1,4x4,4x32,4x96,4x128 --max-reqs 128 --mem-fraction-static .94 \
  --prefill-chunk 2048 --prompt-dir /work/normal/128
RESULT=hbm16.json bash runtime/run.sh "${gpu_only[@]}" \
  --matrix 16x1,16x4,16x32,64x8 --max-reqs 32 --mem-fraction-static .92 \
  --prefill-chunk 8192 --prompt-dir /work/normal/32
RESULT=hbm-single.json bash runtime/run.sh "${gpu_only[@]}" \
  --matrix 64x1,128x1,256x1,512x1,1024x1 --max-reqs 1 --mem-fraction-static .90 \
  --prefill-chunk 8192 --prompt-dir /work/normal/1
```

The first GPU-only attempt for the 16K and 64K matrix set the static fraction to 0.94. It reserved 750,720 token slots and failed on a 128 MiB allocation before the first decode. At 512K, a single request also ran out of memory with a 0.932 fraction and 8,192-token chunks. We lowered the static fractions for these tests and the single-request sweep to leave more room for temporary tensors. The [unsuccessful attempts](../results/system/memory/gpu-attempts.csv) do not contribute timings.

For larger batches, finish the same ordered requests in waves. For example, 32 requests use ten batches of three followed by one batch of two.

```bash
RESULT=waves32.json bash runtime/run.sh python3 -B -u benchmarks/waves.py \
  --inputs /work/normal/32 --batch 32 --context 262144 --chunk 8192 \
  --wave 3 --fraction .932 --fp8-linear /work/linear.safetensors \
  --adaptation /work/index.safetensors
```

| Requests | Tokens per request | Inputs | Wave | Chunk | Fraction |
| ---: | ---: | --- | ---: | ---: | ---: |
| 128 | 4,096 | `normal/128` | 64 | 2,048 | .94 |
| 128 | 16,384 | `normal/128` | 40 | 2,048 | .94 |
| 128 | 32,768 | `normal/128` | 22 | 2,048 | .94 |
| 64 | 131,072 | `normal/64` | 6 | 4,096 | .94 |
| 32 | 262,144 | `normal/32` | 3 | 8,192 | .932 |
| 56 | 262,144 | `wide/56` | 3 | 2,048 | .932 |
| 16 | 524,288 | `normal/16` | 1 | 8,192 | .90 |

Divide the number of usable decoded tokens by the sum of the timed decode intervals across all waves. Keep prefill, setup and wall time as separate measurements.

### GPU-only runs to completion

Keep the storage target detached. Use a fresh process for each set of prompts. The inputs, scoring and output limits must match the NVMe tests. Each command records token IDs privately for the [offline inspection](#test-actual-stopping).

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
export MFLASHKV_TUNED_FP8=1
reply=(python3 -B -u benchmarks/complete.py --mode hbm --save-ids
       --adaptation /work/index.safetensors --fp8-linear /work/linear.safetensors)
RESULT=gpu-4k.json bash runtime/run.sh "${reply[@]}" --inputs /work/normal/128 \
  --batch 128 --context 4096 --max-new 1024 --wave 64 --fraction .94 --chunk 2048
RESULT=gpu-32k.json bash runtime/run.sh "${reply[@]}" --inputs /work/normal/128 \
  --batch 128 --context 32768 --max-new 4096 --wave 20 --fraction .94 --chunk 2048
RESULT=gpu-256k.json bash runtime/run.sh "${reply[@]}" --inputs /work/normal/32 \
  --batch 32 --context 262144 --max-new 4096 --wave 3 --fraction .934 --chunk 8192
RESULT=gpu-512k.json bash runtime/run.sh "${reply[@]}" --inputs /work/normal/16 \
  --batch 16 --context 524288 --max-new 4096 --wave 1 --fraction .90 --chunk 8192
```

At 256K with up to 4,096 new tokens, a wave of three requires 798,912 token slots including one reserve page per request. We increased the static fraction for this test to fit the larger output reservation. Sum the measured `decode_s` across all waves. Divide the total number of non-padding tokens after the first by that sum. Use the outer `wall_s` for the total batch time.

## One GPU and one shared NVMe queue

> [!CAUTION]
> The following commands overwrite blocks on the attached device. Follow [the setup and safety checks](../runtime/README.md#attach-one-disposable-partition) with a disposable, exclusive partition. Set `SHARED_PARTITION` only for that active target. Verify the [library size](../runtime/README.md#attach-one-disposable-partition) fits the partition. These commands use host N-grams. Stop the target after use.

Build the Local libraries and run the GPU unit test from the current checkout **before** attaching storage. Run each timed command alone. Keep the model, FP8 pack, 575 W power limit, number of captured requests and input order fixed.

```bash
export MFLASHKV_TUNED_FP8=1
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
index=(python3 -B -u scripts/bench_fullcard_sglang.py --mode offload_m3_v2
       --adaptation /work/index.safetensors --fp8-linear /work/linear.safetensors
       --host-input --mem-fraction-static .94 --residency-bonus .15)
schedule=(--layer-prefill --shared-reads)
RESULT=index-1m.json bash runtime/run.sh "${index[@]}" "${schedule[@]}" \
  --matrix 1024x8 --max-reqs 8 --prompt-dir /work/normal/8 \
  --hbm-slots 622592 --prefill-chunk 8192
RESULT=index-256.json bash runtime/run.sh "${index[@]}" "${schedule[@]}" \
  --matrix 256x32 --max-reqs 32 --prompt-dir /work/normal/32 \
  --hbm-slots 917504 --prefill-chunk 8192
```

For the paired control keep the same binary, weights and command. Change `RESULT` and omit `--shared-reads`. To isolate prefill, also omit `--layer-prefill`. The latter option needs equal lengths, enough slots for one sparse layer of one request and a host N-gram table. If all ten layers of one request fit, it keeps the single pass with asynchronous writes.

For Index on demand, keep `--adaptation`, `--layer-prefill` and the same inputs. Use `--mode offload_m0_v2 --residency-bonus 0` in the array and omit `--shared-reads`. This changes selection as well as timing. For the timing-only comparison, see [the delayed submission control](#separate-overlap-from-traffic-reduction).

| Matrix | Request limit | Input folder | GPU slots | Chunk | Library suffix |
| --- | ---: | --- | ---: | ---: | --- |
| `64x1,128x1,256x1,512x1,1024x1` | 1 | `normal/1` | 917504 | 8192 | `2228224` |
| `16x128,32x128` | 128 | `normal/128` | 786432 | 2048 | `2228224` |
| `128x64` | 64 | `normal/64` | 655360 | 4096 | `2228224` |
| `512x16` | 16 | `normal/16` | 786432 | 8192 | `2228224` |
| `256x48` | 48 | `wide/48` | 458752 | 4096 | `3276800` |
| `1024x12` | 12 | `wide/12` | 327680 | 4096 | `3276800` |
| `256x56` | 56 | `wide/56` | 327680 | 2048 | `4194304` |
| `1023x16` | 16 | `wide/16` | 262144 | 4096 | `4194304` |

The combined 16K and 32K run uses ordinary prefill with feedback. The 128 × 64K input packets above were for a memory preflight. The mapped backend ran out of VRAM before decoding at 720,896 slots and 2,048-token chunks. We did not time that shape on NVMe. Use the [short 4K matrix](JOINT.md#concurrent-decode) without either scheduling option, the 1,179,648-slot pool and the default 15 GiB library. Names in the results identify distinct runs. Keep separate files when repeating an experiment.

For the shorter paired inputs, use the default 15 GiB library and the original cache bonus. Omit both scheduling flags. The 32 × 16K and 8 × 64K cases place 5 GiB of KV in a 3.5 GiB GPU page pool with backing storage.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local.so"
RESULT=index-short.json bash runtime/run.sh "${index[@]}" \
  --matrix 16x1,16x4,16x32,64x8 --max-reqs 32 --prompt-dir /work/normal/32 \
  --hbm-slots 917504 --prefill-chunk 8192
```

## Test actual stopping

The fixed timing window measures the rate with all slots occupied. For long replies, let rows finish and count only generated tokens before their stop. Use the same model, inputs and device setup. For example, this run uses the 85 GiB build.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
RESULT=brief-1m.json bash runtime/run.sh python3 -B -u benchmarks/complete.py \
  --mode offload_m3_v2 --adaptation /work/index.safetensors --bonus .15 \
  --fp8-linear /work/linear.safetensors --inputs /work/normal/8 \
  --context 1044480 --batch 8 --chunk 8192 --hbm-slots 622592 \
  --max-new 4096 --save-ids "${schedule[@]}"
```

For the 128-way test use 32,768 tokens, `/work/normal/128`, 786,432 GPU slots, 2,048-token chunks and the 85 GiB library. Omit `--layer-prefill`. Compare with and without `--shared-reads`. For the [16 × 512K completion comparison](../results/system/THROUGHPUT.md#how-long-until-the-last-reply) use 524,288 tokens, `/work/normal/16`, 786,432 slots, 8,192-token chunks, the 85 GiB library and both scheduling flags. For the 32- and 56-request tests use 262,144 tokens. Match the flags, slots, chunks, folders and libraries above. The 12- and 16-way stress tests reserve more space for generation by taking 1,043,456 tokens per prompt. `--save-ids` is for local inspection. Keep these raw answers private.

Run this CPU check on a saved result to reproduce the [long-answer counts](../results/system/language.csv). It reads only the tokenizer files from the model directory. The original GPU run records the short-token cycle flag. The offline pass checks response hashes, longer character cycles, repeated phrases and repeated line openings. The `line_run` column counts consecutive nonblank lines that start with the same normalized word. Inspect suspicious replies in the private recording, including those with an end token.

```bash
PYTHONPATH=benchmarks/agents python3 -B benchmarks/inspect_answers.py "$MODEL" "$WORK/brief-1m.json" answers.csv
```

### Prefill on the 128 × 32K reporting workload

Use the **main image** on the same GPU throughout this comparison. Prefill one prompt at a time, then decode all 128 together with the same 3 GiB GPU page pool. The [original run](../results/system/natural/crowddual128.json) uses 2,048-token chunks and `--shared-reads` alone.

1. Repeat that complete list with `--layer-prefill --shared-reads`, keeping 2,048 tokens per chunk. One prompt's KV fits entirely on the GPU. This uses one pass, with FP8 pages in place and asynchronous writes.
2. For 4,096-token chunks, apply only `serial-prefill.patch` from the [replay archive](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.4.0/replay.tar.gz) in a separate fresh checkout. Follow its **Serial prefill** instructions for the main image. This sizes the temporary input buffer for one prompt while preserving the full decode capacity. The default allocation exhausted GPU memory in our mapped test. Do not apply this change to a server, draft verifier or multi-prompt prefill.

First [close the hardware target](../runtime/README.md#attach-one-disposable-partition) and [build the mapped 85 GiB test library](JOINT.md#finish-the-briefings-at-a-million-tokens). It needs 85 GiB of pinned host memory on top of the model and other buffers. Run these commands from the ordinary v0.4.0 source root. Set `WIDE` to the absolute path to the checkout with the serial patch. Both use the same `WORK` directory.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
test ! -e /dev/mflashkv_target || exit 1
base=$PWD
test -f "${WIDE:?Set the patched source path}/runtime/run.sh" || exit 1
export MFLASHKV_TUNED_FP8=1
common=(--mode offload_m3_v2 --adaptation /work/index.safetensors --bonus .15
        --fp8-linear /work/linear.safetensors --context 32768 --batch 128
        --hbm-slots 786432 --shared-reads --fraction .94)
reports=(benchmarks/complete.py --inputs /work/normal/128 --max-new 4096 --save-ids)
mapped85=(env MFLASHKV_LIB_PATH=/work/test-pages-85.so python3 -B -u)
RESULT=check-2048.json bash "$base/runtime/run.sh" "${mapped85[@]}" "${reports[@]}" \
  "${common[@]}" --layer-prefill --chunk 2048
RESULT=check-4096.json bash "$WIDE/runtime/run.sh" "${mapped85[@]}" "${reports[@]}" \
  "${common[@]}" --layer-prefill --chunk 4096
```

For the forced comparison, use the main image with the same mapped library. In the original checkout the control uses the same `common` array and no layer prefill. Run the second command in the separate checkout with the serial patch. Each run scores 255 next-token targets per request. Keep the arrays and flags identical between runs except for the indicated prefill changes.

```bash
test -z "${SHARED_PARTITION:-}" && test ! -e /dev/mflashkv_target || exit 1
loss=(benchmarks/quality.py --inputs /work/normal/holdout-128 --pages)
RESULT=old-prompt.json bash "$base/runtime/run.sh" "${mapped85[@]}" "${loss[@]}" \
  "${common[@]}" --chunk 2048
RESULT=new-prompt.json bash "$WIDE/runtime/run.sh" "${mapped85[@]}" "${loss[@]}" \
  "${common[@]}" --layer-prefill --chunk 4096
```

Regenerate the published paired interval from the two archived NLL files in an unmodified v0.4.0 checkout.

```bash
PYTHONPATH=benchmarks python3 -B - <<'PY'
from pathlib import Path
from summarize import quality
p = Path("results/system/prefill-cost/forced")
for row in quality([p], controls={"pfcheckloss128"}):
    print(row["run"], row["ppl"], row["delta_pct"], row["low95"], row["high95"])
PY
```

Return to the [dedicated NVMe setup](#one-gpu-and-one-shared-nvme-queue) for timings. Use the unmodified Local **85 GiB** binary for both checkouts. **This overwrites raw blocks on the test partition.** With the same arrays, run each setting alone.

```bash
export LOCAL_LIB="$base/build/libmflashkv_qwen4_local_2228224.so"
test -n "${SHARED_PARTITION:-}" && test -f "$LOCAL_LIB" || exit 1
RESULT=physical-2048.json bash "$base/runtime/run.sh" python3 -B -u "${reports[@]}" \
  "${common[@]}" --layer-prefill --chunk 2048
RESULT=physical-4096.json bash "$WIDE/runtime/run.sh" python3 -B -u "${reports[@]}" \
  "${common[@]}" --layer-prefill --chunk 4096
```

In the separate checkout with the serial patch we also ran the fixed 256-slot timing window and the 1,024-question check. Use a new process for each. The timing command runs 16K first, then 32K, matching the original matrix order. Its 32K prompts are identical to those for the complete replies. The questions use a separate 32K set.

```bash
test -n "$SHARED_PARTITION" && test -n "$LOCAL_LIB" || exit 1
fixed=(scripts/bench_fullcard_sglang.py --mode offload_m3_v2 --adaptation /work/index.safetensors
       --fp8-linear /work/linear.safetensors --residency-bonus .15
       --max-reqs 128 --host-input --mem-fraction-static .94 --hbm-slots 786432
       --prefill-chunk 4096 --shared-reads --layer-prefill)
RESULT=window.json bash "$WIDE/runtime/run.sh" python3 -B -u "${fixed[@]}" --matrix 16x128,32x128 --prompt-dir /work/normal/128
RESULT=qa-window.json bash "$WIDE/runtime/run.sh" python3 -B -u "${fixed[@]}" --matrix 32x128 --prompt-dir /work/qa32
```

[Close the storage target](../runtime/README.md#attach-one-disposable-partition) before scoring `qa-window.json` with [the standard scorer](#answering-questions).

## Compare access policies

### Forced continuation

Use held-out continuations with the same feedback flag and prefill as the corresponding decode run. This example collects page IDs as well as token losses. The reference for page coverage uses the original model's on-demand attention on the same token history. See [paired coverage](JOINT.md#same-weights-different-access-to-kv).

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
RESULT=held-1m.json bash runtime/run.sh python3 -B -u benchmarks/quality.py \
  --mode offload_m3_v2 --adaptation /work/index.safetensors --bonus .15 \
  --fp8-linear /work/linear.safetensors --inputs /work/normal/holdout-8 \
  --context 1048064 --batch 8 --chunk 8192 --hbm-slots 622592 \
  --pages "${schedule[@]}"
```

At 32 × 256K, use `holdout-32`, 262,144 input tokens, 32 requests and 917,504 slots. Re-run both with a fresh output name and only `--layer-prefill` to remove feedback. Keep the new FP8 dispatch in both controls.

### Holdout tests on a second card

These tests use the [mapped page store](JOINT.md#finish-the-briefings-at-a-million-tokens). Keep the storage target detached. The regular test patch limits the host allocation to 85 GiB. The following commands build a separate copy for the 160 GiB tests. **The library pins 160 GiB of host RAM when loaded by the benchmark.** Check the memory available to the process, including NUMA and container limits. We required over 218 GiB free on its assigned NUMA node before each run.

For these mapped controls use the [agent image](AGENT-EVAL.md) from the second machine. It has a different SGLang build from the image on the NVMe host. Compare each arm with a control on the same build. This temporary wrapper changes only the image for these commands. Keep the original `runtime/run.sh` for physical storage and GPU-only baselines.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
test ! -e /dev/mflashkv_target
diag=$(mktemp -d)
cp -R src Makefile "$diag/"
sed 's/kPages > 22282240/kPages > 41943040/' benchmarks/test-pages.patch | patch -d "$diag" -p1
grep -F 'if (ngram_pages || kPages > 41943040)' "$diag/src/mflashkv_qwen4_local.cu"
mapped_run=$(mktemp runtime/mapped.XXXXXX)
sed 's|^image=lmsysorg/sglang:v1.0.0-cu130$|image=$(cat "$root/benchmarks/agents/image.txt")|' runtime/run.sh > "$mapped_run"
grep -Fx 'image=$(cat "$root/benchmarks/agents/image.txt")' "$mapped_run"
make -C "$diag" local LOCAL_PAGES=4194304 MFLASHKV_ROOT="$MFLASHKV_ROOT"
test ! -e "$WORK/test-pages-160.so"
cp "$diag/build/libmflashkv_qwen4_local_4194304.so" "$WORK/test-pages-160.so"
mapped=(env MFLASHKV_LIB_PATH=/work/test-pages-160.so python3 -B -u)
RESULT=forced-56.json bash "$mapped_run" "${mapped[@]}" benchmarks/quality.py \
  --inputs /work/wide/holdout-56 --batch 56 --context 262144 --chunk 2048 \
  --mode offload_m3_v2 --hbm-slots 327680 --fp8-linear /work/linear.safetensors \
  --adaptation /work/index.safetensors --bonus .15 --pages --layer-prefill --shared-reads
```

At 16 requests, use `wide/holdout-16`, 1,047,552 tokens, 4,096-token chunks and 262,144 GPU slots. For the 128-way test use the 85 GiB build, `normal/holdout-128`, 32,768 tokens, 2,048-token chunks and 786,432 slots. Omit layer prefill at 128. Use the same mapped prefix in the free generation commands to check stopping on a second GPU. Mapped timings from the [operator screen](../results/system/COMPUTE.md#selecting-512-pages) stay separate from NVMe throughput.

### Replay a long answer from a fixed prefix

One long answer continued a list with variations of the same name. To test that state, we replayed the first 2,800 generated tokens in the fifth row. The other seven requests followed their original histories, including EOS padding. The main comparisons use the same RTX 5090 model, wave size and prefill settings. Only the fifth continuation is free to change.

First collect a private recording on the mapped page backend. Keep the same 16 report packets in their original order. The first wave has a fresh worker.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
RESULT=history.json bash "$mapped_run" "${mapped[@]}" benchmarks/complete.py \
  --inputs /work/wide/16 --context 1043456 --batch 16 --wave 8 \
  --chunk 4096 --hbm-slots 622592 --fp8-linear /work/linear.safetensors \
  --mode offload_m3_v2 --adaptation /work/index.safetensors --bonus .15 \
  --layer-prefill --shared-reads --max-new 4096 --save-ids
```

An 85 GiB build holds the first wave. Build `test-pages-85.so` as above with `LOCAL_PAGES=2228224`. The smaller test store leaves the GPU page pool unchanged. Use the same recording in every arm and check the history and prefix digests before comparing results. If your greedy recording differs, it tests a different trajectory.

```bash
prefix=(env MFLASHKV_LIB_PATH=/work/test-pages-85.so python3 -B -u benchmarks/replay_prefix.py
        --history /work/history.json --inputs /work/wide/16 --row 4 --cut 2800
        --fp8-linear /work/linear.safetensors --layer-prefill --save-ids)
RESULT=resume.json bash "$mapped_run" "${prefix[@]}" --mode offload_m3_v2 \
  --adaptation /work/index.safetensors --bonus .15 --shared-reads
```

| Arm | Change to the continuation command |
| --- | --- |
| `primary` | None |
| `standard` | Add `--chunk 8192` |
| `fixed` | Remove `--shared-reads` |
| `native` | Set `ADAPTER=native:residual` and remove `--adaptation` and its value |
| `demand` | Use `--mode offload_m0_v2`, omit `--bonus .15 --shared-reads` |
| `orig` | Start from `demand` and also omit `--adaptation` and its value |

Use a new result filename each time. The next-token comparison uses positions 2 through 2,800 inclusive. The first token came from prefill. Only the remaining 1,296 positions can contribute to the free continuation.

For the second comparison, change `--cut 2800` to `--cut 75` in the array. This ends after the introduction, before the original list starts. Repeat the five 4,096-chunk runs with the same smaller test store. For an additional replay of the 2,800-token cut on the recording GPU, use the 160 GiB test library for `primary` as well.

We also replayed one failure from the 16-way NVMe run. Record the long-answer command with 16 requests in one wave, 1,043,456 tokens per request, 262,144 slots and 4,096-token chunks. Close the target before doing any mapped tests. For that recording use the **160 GiB mapped library**, `--row 13 --cut 1024` and the same five arms with 4,096-token chunks. There are 1,023 prefix predictions and room for at most 3,072 continuation tokens. For the sixth arm, follow the serial-prefill instructions in `replay.tar.gz`. Make a copy of your recording, change only the top-level `slots` field to 393216, then use the `primary` command on that copy. Verify the same history and prefix hashes in all six results. Remove the temporary launcher with `rm -- "$mapped_run"` when finished.

### Answering questions

Run the timing command with `--prompt-dir /work/qa` at 8 × 1M and 32 × 256K. Use `/work/qa32` and `--matrix 32x128` at 128 × 32K. Use the same settings as the corresponding timing row. At 128 requests, omit `--layer-prefill` for the read-policy study and enable it for the [separate prefill comparison](#prefill-on-the-128--32k-reporting-workload). For the [Native control](JOINT.md#run-native-on-the-original-weights), set `ADAPTER=native:residual` on the command and omit `--adaptation`, keeping the scheduling options fixed. Our physical logs identify the byte-identical starting weights by the `base_update_sha256` in the [model manifest](../results/adaptation/models.json). To run unmodified Qwen4 on demand, use `--mode offload_m0_v2 --residency-bonus 0` and omit the adaptation and feedback. Score the saved token IDs after closing the target.

```bash
unset SHARED_PARTITION LOCAL_LIB
GPU=cpu bash runtime/run.sh python3 -B benchmarks/hotpot.py --data /work/data \
  --score /work/qa-index-1m.json
```

For the 56-way pressure test, keep the same 32 question packets at 256K. Add the last 24 report prompts from the ordinary 56-request batch. The total remains **256 scored questions**. Build the input before attaching the target.

```bash
GPU=cpu bash runtime/run.sh python3 -B -c '
import json
from pathlib import Path
import numpy as np
from prompt_batch import load_batch

qa, rows = load_batch("/work/qa", 32, 262144)
reports, other = load_batch("/work/wide/56", 56, 262144)
root = Path("/work/mixed56")
root.mkdir()
np.save(root / "262144.npy", np.asarray(qa + reports[32:], dtype="<i4"))
rows.extend(dict(r, questions=[]) for r in other[32:])
(root / "262144.json").write_text(json.dumps(rows))
load_batch(root, 56, 262144)
'
```

Repeat the 56-way run with `--prompt-dir /work/mixed56`. Compare with and without `--shared-reads`. The graded rows have identical prompt hashes across both batch sizes. The GPU pool and prefill chunk also changed between batch sizes. Interpret that comparison as a system-level difference.

At 56 requests we also evaluated the extra 512 MiB pool described in `replay.tar.gz`. Repeat the feedback command with 458,752 slots using its serial-prefill patch. The first 1.25 GiB comparison exceeded the three-point review threshold on exact match. We repeat all three commands once in the opposite order, using fresh processes and filenames. The inputs are unchanged. Pair the two attempts by question, then average both attempts within each of the 32 prompt groups before resampling. Do not count the repeat as 256 new questions.

## Separate overlap from traffic reduction

First compare the two L−3 schedules with identical input tokens. Follow [the Nsight Systems recipe](JOINT.md#profile-eight-1m-requests) using the 85 GiB library. Set `--adaptation /work/index.safetensors --bonus .15 --mode offload_m3_v2`. Set `MFLASHKV_TUNED_FP8=1` for each new run.

| Trace | Inputs | Requests | Context | Chunk | GPU slots | Additional flags |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `p3ahead256` | `normal/holdout-32` | 32 | 262144 | 8192 | 917504 | `--trace forced --layer-prefill --shared-reads` |
| `p3dualx256` | `normal/32` | 32 | 262144 | 8192 | 917504 | `--trace greedy --layer-prefill --shared-reads` |
| `p3dualx1m` | `normal/8` | 8 | 1048064 | 8192 | 622592 | `--trace greedy --layer-prefill --shared-reads` |
| `p3dualx32` | `normal/128` | 128 | 32768 | 2048 | 786432 | `--trace greedy --shared-reads` |

For `p3delay256`, use the forced run with a separate copy of the Local library built with [late-read.patch](late-read.patch). This delays submission to the consumption point while retaining the original page-selection algorithm. Check prompt hashes, target digest and actual page counts before interpreting wait times. The on-demand baseline changes **which pages** the model retrieves and cannot isolate overlap. To time it use the same decode commands with `--mode offload_m0_v2 --residency-bonus 0` and omit `--shared-reads`. Retain the Index weights and `--layer-prefill`.

For `p3fullx32`, start from `p3dualx32` and omit feedback. For `p3trace1m` and `p3trace256`, start from their greedy counterparts and unset the FP8 dispatch override as well as omitting both scheduling flags. The `profiles` directory contains relative kernel intervals, counters and hashes of the private trace sources. Inspect each graph summary directly on CPU.

```bash
python3 benchmarks/profile_decode.py results/system/profiles/p3dualx1m
```

## Replay the agent checks

Use the [agent setup](AGENT-EVAL.md) with **no NVMe target**. Install Index in `WORK`. The baseline uses the same 26,214 GPU slots, one agent per worker and a mapped page store. The new runs change the FP8 dispatch and then the early read policy. The model ID remains `index`, so keep separate output directories.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
export MFLASHKV_TUNED_FP8=1
ag=benchmarks/agents
for variant in dispatch feedback; do
    flags=()
    if [[ "$variant" == feedback ]]; then flags+=(--shared-reads); fi
    python3 "$ag/evaluate.py" swe index "$DATA" "$RUNS/$variant" "${flags[@]}"
    python3 "$ag/evaluate.py" bfcl index "$DATA/bfcl" "$RUNS/$variant" "${flags[@]}"
done
python3 "$ag/evaluate.py" swe native "$DATA" "$RUNS/controlrun" --shared-reads
python3 "$ag/evaluate.py" bfcl native "$DATA/bfcl" "$RUNS/controlrun" --shared-reads
```

We reused the original environment checks on the same sandboxes. Run `--controls` on one SWE arm if the environment has changed. To recompute the published comparisons, relabel the two sets of Index records in memory. The data files omit code, model text, private prompts and tool output.

```bash
PYTHONPATH=benchmarks/agents python3 - <<'PY'
from pathlib import Path
import json
from scores import paired

for suite in ("swe", "bfcl"):
    root = Path("results/system") / suite
    rows = []
    for alias in ("dispatch", "feedback"):
        records = (root / f"{alias}.jsonl").read_text().splitlines()
        rows.extend(dict(json.loads(s), arm=alias) for s in records)
    print(suite, paired(rows, suite, ("dispatch", "feedback")))
PY
```

For decode measurements on the actual SSD, follow [session replay](AGENT-EVAL.md#replay-real-session-inputs-on-nvme) with the same 64 captured prompts and Index weights in both arms. Run with and without `--shared-reads` and keep the faster dispatch for both. For a cap of 256 output tokens use 8,192-token prefill chunks. For 6,144 outputs use 4,096-token chunks. Compare policies within a cap. No tools execute during replay. A code fence or an end token does not count as a solved task.
