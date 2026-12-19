# Replay the experiments

For Index v0.4, see the [single-GPU performance recipe](PERFORMANCE.md). It uses the same model update as v0.3 with a new FP8 kernel dispatch, layer prefill and a feedback policy for NVMe reads. The original commands below retain their earlier settings.

Use the [pinned runtime](../runtime/README.md). Run from the repository root with `MODEL`, `WORK` and `GPU` exported. All paths passed to Python inside the container use `/work` for `$WORK`. Give each run a new `RESULT` filename. The training corpus and teacher tensors are unnecessary for inference.

The [early index guide](#early-page-selection) uses this same environment and input set.

## First run

Start with one GPU and the original GovReport test split. The first run compiles kernels and may take several minutes. The input consists of disjoint report excerpts and an instruction to write a briefing. Reasoning is off.

```bash
unset SHARED_PARTITION LOCAL_LIB
python3 training/fetch.py "$WORK/data" --only gov-test
GPU=cpu bash runtime/run.sh python3 -B benchmarks/packets.py /work/normal \
  --data /work/data/gov-test.parquet --batch 8 --sizes 32 1024

RESULT=hbm-check.json bash runtime/run.sh python3 -B -u scripts/bench_fullcard_sglang.py \
  --mode hbm --matrix 32x8 --max-reqs 8 --prompt-dir /work/normal/8 \
  --host-input --prefill-chunk 8192 --mem-fraction-static .92 \
  --fp8-linear /work/linear.safetensors
```

After [attaching the disposable target](../runtime/README.md#attach-one-disposable-partition), repeat the command with the default 15 GiB build. The small GPU pool below forces storage traffic for this check.

```bash
RESULT=ssd-check.json bash runtime/run.sh python3 -B -u scripts/bench_fullcard_sglang.py \
  --mode offload_m3_v2 --matrix 32x8 --max-reqs 8 --prompt-dir /work/normal/8 \
  --host-input --prefill-chunk 8192 --mem-fraction-static 0.94 \
  --fp8-linear /work/linear.safetensors --hbm-slots 196608 --residency-bonus 0.15
```

Stop the target after use. Keep `SHARED_PARTITION` and `LOCAL_LIB` unset during preparation, training and GPU-only runs.

## Use your own document

For a single prompt, put a UTF-8 document of at least 32K tokens in `$WORK/document.txt`. The example keeps its beginning and the complete instruction. Use a new output directory and keep results private, as they include generated token IDs.

```bash
unset SHARED_PARTITION LOCAL_LIB
GPU=cpu bash runtime/run.sh python3 -B -c '
import json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from packets import chat_frame
from prompt_batch import sha

tok = AutoTokenizer.from_pretrained("/model", trust_remote_code=True)
head, tail = chat_frame(tok, "", "\n\nSummarize the key findings in five bullets.")
text = Path("/work/document.txt").read_text(encoding="utf-8")
ids = tok.encode(text, add_special_tokens=False, allow_special_tokens=False)
n = 32768
size = n - len(head) - len(tail)
if len(ids) < size:
    raise ValueError("Document too short for this context length")
row = np.asarray(head + ids[:size] + tail, dtype="<i4")
out = Path("/work/custom")
out.mkdir()
np.save(out / f"{n}.npy", row[None, :])
meta = [dict(doc_id=0, sha256=sha(row.tobytes()))]
(out / f"{n}.json").write_text(json.dumps(meta))
'
RESULT=answer.json bash runtime/run.sh python3 -B -u scripts/bench_fullcard_sglang.py \
  --mode hbm --matrix 32x1 --max-reqs 1 --prompt-dir /work/custom \
  --host-input --prefill-chunk 8192 --mem-fraction-static .92 \
  --fp8-linear /work/linear.safetensors
GPU=cpu bash runtime/run.sh python3 -B -c '
import json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/model", trust_remote_code=True)
row = json.load(open("/work/answer.json"))["cells"][0]["rows"][0]
print(tok.decode(row["output_ids"][:row["stop"]], skip_special_tokens=True))
'
```

To use the early selector on the GPU, append `--early-index 1 --adaptation /bench/cache/qwen4-early.safetensors` to the Python inference command. For an SSD-backed run, replace `--mode offload_m3_v2` in the storage command above with `--mode offload_native --early-index 1 --adaptation /bench/cache/qwen4-early.safetensors` and use `--matrix 32x1 --max-reqs 1 --prompt-dir /work/custom`. For a million-token document, set `n = 1048064` and use `--matrix 1024x1` with the default 15 GiB build. Use a fresh output path. Detach the target before decoding the output file.

## Prepare the remaining inputs

These commands extend the `normal` directory from the first run. They generate input files without contacting an inference service. For capacity runs over 80 GiB we add the validation split so that the packets still contain distinct material.

```bash
python3 training/fetch.py "$WORK/data" --only gov-test gov-val qa-val
GPU=cpu bash runtime/run.sh bash -ec '
  python3 -B benchmarks/packets.py /work/normal --batch 1 --sizes 64 128 256 512 1024
  python3 -B benchmarks/packets.py /work/normal --batch 32 --sizes 16 64 256
  python3 -B benchmarks/packets.py /work/normal --batch 128 --sizes 4 8 16
  python3 -B benchmarks/holdout.py /work/normal --batch 32 --lengths 131072 262144
  python3 -B benchmarks/holdout.py /work/normal --batch 8 --lengths 32768 1048064
  python3 -B benchmarks/packets.py /work/wide --batch 48 --sizes 256 \
    --data /work/data/gov-test.parquet --validation /work/data/gov-val.parquet
  python3 -B benchmarks/packets.py /work/wide --batch 12 --sizes 1024
  python3 -B benchmarks/holdout.py /work/wide --batch 48 --lengths 262144
  python3 -B benchmarks/holdout.py /work/wide --batch 12 --lengths 1048064
  python3 -B benchmarks/hotpot.py --data /work/data --out /work/qa
'
```

`packets.py` removes duplicate article prefixes, then appends each report to the shortest packet. A smaller batch within a matrix uses the leading rows of the indicated directory. `holdout.py` extracts unmodified tokens with 1,024 or more preceding tokens in the same report, followed by a 256-token continuation. These are separate inputs from the briefing prompts.

## GPU-only controls

`hbm` means the QSA KV stays on the GPU. Host embeddings, expert kernels, FP8 projections, model and prompt order match the storage run. `CAPACITY_CUTOFF` means the paged allocator cannot admit the batch including its decode reserve. We do not deliberately exhaust the device.

```bash
RESULT=basewaves.json bash runtime/run.sh python3 -B -u benchmarks/waves.py \
  --inputs /work/normal/32 --batch 32 --context 262144 --wave 3 \
  --fraction .932 --fp8-linear /work/linear.safetensors
RESULT=ref256.json bash runtime/run.sh python3 -B -u benchmarks/quality.py \
  --mode hbm --inputs /work/normal/holdout-32 --context 262144 --batch 32 \
  --wave 2 --fraction .935 --fp8-linear /work/linear.safetensors
```

The timing control uses ten batches of three and a final batch of two. For the 48-request comparison use `--inputs /work/wide/48 --batch 48` with the same wave size and fraction. The quality control uses batches of two so the same width works with BF16 projections. For `refbf` omit `--fp8-linear`. For the QA control, repeat `waves.py` with `--inputs /work/qa`. For the allocator checks, use the GPU-only command with `--mem-fraction-static .94` and either `--matrix 1024x1 --max-reqs 1 --prompt-dir /work/normal/1` or `--matrix 256x32 --max-reqs 32 --prompt-dir /work/normal/32`.

## Large batches

> [!CAUTION]
> All Local runs overwrite the selected scratch partition. Confirm that [the target](../runtime/README.md#attach-one-disposable-partition) is active, idle and large enough. Run one storage experiment at a time. Use an otherwise idle GPU for timing.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
RESULT=ratelearn256.json bash runtime/run.sh python3 -B -u scripts/bench_fullcard_sglang.py \
  --mode offload_m3_v2 --matrix 256x32 --max-reqs 32 --prompt-dir /work/normal/32 \
  --host-input --prefill-chunk 8192 --mem-fraction-static .94 \
  --fp8-linear /work/linear.safetensors --hbm-slots 917504 --residency-bonus .15
```

Matrix specifications are **input Ki tokens × requests**. The 1M case uses 1,048,064 input tokens to leave output space. The build column gives KV address space. The slots column sets the aggregate number of 4 KiB GPU pages. Paths in the last column are relative to `/work`.

| Run | Matrix | Max requests | Chunk | Build | Slots | Inputs |
|---|---|---:|---:|---:|---:|---|
| `ratelearn256` | `256x32` | 32 | 8192 | 85 GiB | 917504 | `normal/32` |
| `ratelearn1m` | `1024x8` | 8 | 8192 | 85 GiB | 622592 | `normal/8` |
| `wide120` | `256x48` | 48 | 8192 | 125 GiB | 458752 | `wide/48` |
| `wide12` | `1024x12` | 12 | 4096 | 125 GiB | 327680 | `wide/12` |
| `tiny4` | `4x1,4x4,4x32,4x96,4x128` | 128 | 2048 | 15 GiB | 917504 | `normal/128` |
| `tiny16` | `16x1,16x4,16x32,64x8` | 32 | 8192 | 15 GiB | 917504 | `normal/32` |
| `tinyb1` | `64x1,128x1,256x1,512x1` | 1 | 8192 | 15 GiB | 917504 | `normal/1` |
| `tinyone` | `1024x1` | 1 | 8192 | 15 GiB | 917504 | `normal/1` |
| `tinymid` | `8x128,16x128` | 128 | 2048 | 85 GiB | 917504 | `normal/128` |

For the GPU-only matrices replace `offload_m3_v2` with `hbm`, drop the bonus and slot arguments and detach the target. Use `--mem-fraction-static .92` on the GPU-only `tiny16` and `tinyb1` replays to leave room for 8K prefill. For the previous-query control use `offload_prev` with the same bonus and slots. It prefetches the block IDs saved at the preceding step. `offload_m0_v2` with zero bonus waits for the current query, fetching exactly its native selection.

The L−3 predictor averages its rotated FP8 estimate with the previous token's rotated index query before scanning the compressed index. The first step has a zero prior. At the target layer the real query ranks only pages available after the outstanding read. No second fetch is issued. To reproduce prediction alone, apply [prediction-only.patch](prediction-only.patch) in a separate clean copy of the release. This removes the previous-query contribution and keeps the trained weights and current-query reselection. To run the original residual head, set `ADAPTER=/bench/cache/lookahead_adapters_m3.pt` with the standard runner.

### What counts as throughput

Each request generates 256 tokens. The first comes from prefill, four steps measure cold decode and six more warm up the runner. We divide **tokens by the sum of 245 synchronized step times**. For multiple GPU-only batches, sum tokens and elapsed time across all batches before dividing. `aggregate_tps` counts all scheduled tokens. `useful_tps` stops counting at the first end token. Legacy `total_tps` uses the median step and is excluded from these comparisons. Report full batch time separately. It includes serial prefill, cache preparation and generation but excludes model load, graph capture and compilation.

Page reads are logical 4 KiB misses. For prefill plus preparation use `prefill_reads + warm_seed_pages`, accounting for fully resident loads separately. Decode counters exclude prefill. The hot pool is shared by all requests during decode. Serial prefill temporarily reuses the entire pool for one request.

## Accuracy

```bash
RESULT=ppllearn256.json bash runtime/run.sh python3 -B -u benchmarks/quality.py \
  --mode offload_m3_v2 --inputs /work/normal/holdout-32 --context 262144 \
  --batch 32 --chunk 8192 --hbm-slots 917504 --bonus .15 \
  --fp8-linear /work/linear.safetensors
```

For 1M, use `holdout-8`, `--batch 8 --context 1048064 --hbm-slots 622592`. For the same-batch reference change to `--mode offload_m0_v2 --bonus 0`. Each run scores 255 next tokens after feeding the first held-out token. Perplexity is the exponential of the mean negative log probability. Match both prompt and target hashes before comparing. The 1M reference uses the full native QSA selection over storage because even one prompt exceeds our GPU-only budget.

For 120 GiB use the 125 GiB build. Set the inputs to `/work/wide/holdout-48` or `/work/wide/holdout-12` and match the context, batch, chunk and slot counts of `wide120` or `wide12`, respectively. Keep the same settings for the corresponding current-query reference.

For the L−3 and previous-query modes the runner also records the native QSA selector conditioned on the current hidden state. It writes `<result>.attention-0.csv` and reconstructs attention using the stored FP8 keys at steps 17, 32, …, 242, for all ten layers. **History mass** excludes the page containing the current token, **total mass** includes it, and **core recall** measures the 32 historical pages with the most attention probability. These refer to native sparse QSA, not dense attention over every token. Instrumentation runs separately from throughput.

For generation use `/work/qa` as the prompt directory for the large batch or GPU-only command. Score the saved generation after detaching the target. Use the original, untrimmed JSON from the run.

```bash
GPU=cpu bash runtime/run.sh python3 -B benchmarks/hotpot.py \
  --data /work/data --score /work/qale256.json
```

Each request asks eight HotpotQA validation questions. We include their source articles among shuffled distractors, then score normalized exact match and token F1. A missing or duplicate answer line receives zero. The first 64 questions are shared across both lengths. This is a custom long-context test, separate from the official leaderboard.

## Isolate the prefetch window

Build a second library in a temporary directory with the [timing control](late-read.patch). The planner still runs at the chosen early position. Only read submission moves to immediately before consumption.

```bash
late=$(mktemp -d)
cp -R src Makefile "$late/"
patch -d "$late" -p1 < benchmarks/late-read.patch
make -C "$late" local LOCAL_PAGES=2228224
```

Repeat the quality command for each library with `--trace` and Nsight Systems. Use distinct `RESULT` and profile paths. The second run uses `LOCAL_LIB="$late/build/libmflashkv_qwen4_local_2228224.so"`.

```bash
RESULT=early.json bash runtime/run.sh nsys profile --trace=cuda,nvtx --sample=none \
  --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi \
  --capture-range-end=stop --kill=none --output=/work/early \
  python3 -B -u benchmarks/quality.py --mode offload_m3_v2 \
  --inputs /work/normal/holdout-32 --context 262144 --batch 32 --chunk 8192 \
  --hbm-slots 917504 --bonus .15 --fp8-linear /work/linear.safetensors --trace
```

For the short replay use the same 85 GiB libraries with `--inputs /work/normal/holdout-8 --context 32768 --batch 8 --hbm-slots 196608`. The small pool forces reads even though this workload fits on a single GPU.

After detaching the target, export both profiles and run the interval analysis.

```bash
for tag in early late
do
  GPU=cpu bash runtime/run.sh nsys export -t sqlite -o "/work/$tag.sqlite" "/work/$tag.nsys-rep"
  python3 benchmarks/overlap.py "$WORK/$tag.sqlite"
done
```

We measure 400 read windows at steps 51–90, from GPU issue through completion. Coverage is the intersection with the union of all other graph kernels except the storage issue, finish and completion kernels. This measures concurrent GPU work. It does not directly measure device latency or time saved. The separate comparison of step durations uses steps 101–255 after profiling stops.

## Early page selection

Use the same prepared inputs, chunk sizes, GPU pools and builds as in [Large batches](#large-batches). The `offload_native` mode ranks pages once. Set `--early-index 1` for the released L−1 schedule. Set it to `0` for a matched control that selects at attention, or `2` for the earlier architecture experiment. The released gains were trained for L−1 and can also be tested at L. Omit `--adaptation` to use the original weights.

### Single-card run

Use Bash. Attach only a [dedicated scratch target](../runtime/README.md#attach-one-disposable-partition) and set `LOCAL_LIB` to the corresponding build. For the 8 × 32K check above, use the default 15 GiB build. For the run below use the 85 GiB build.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
early=(--mode offload_native --early-index 1 --adaptation /bench/cache/qwen4-early.safetensors)
RESULT=nat256.json bash runtime/run.sh python3 -B -u scripts/bench_fullcard_sglang.py \
  "${early[@]}" --matrix 256x32 --max-reqs 32 --prompt-dir /work/normal/32 \
  --host-input --prefill-chunk 8192 --mem-fraction-static .94 \
  --fp8-linear /work/linear.safetensors --hbm-slots 917504 --residency-bonus .15
```

The rows `nat256`, `nat1m`, `natwide120` and `natwide12` match the settings for `ratelearn256`, `ratelearn1m`, `wide120` and `wide12`. Names beginning with `natshort` use the corresponding `tiny` settings. For the no-bonus ablation, set `--residency-bonus 0`. The bonus affects which pages are selected for decode. It never changes the prefill selector.

For a release smoke test, run the 8 × 32K check with the same `early` arguments. To compare a saved trace with deferred submission, follow [the timing control](#isolate-the-prefetch-window) with `"${early[@]}"` in place of `--mode offload_m3_v2` in **both** runs. The planner and model remain unchanged between the two runs.

### Time complete answers

Use the 85 GiB build. The clock starts with the prepared prompts in memory and ends when all requests complete or reach the 2,048-token limit. It includes prefill, cache setup, generation and stop checks. It excludes tokenization, loading, compilation and CUDA Graph capture. Finished rows retain their slots but contribute no further output tokens. There is no replacement traffic. For the L−3 baseline, use `--mode offload_m3_v2` in place of `"${early[@]}"`.

```bash
RESULT=finishnative.json bash runtime/run.sh python3 -B -u benchmarks/complete.py \
  "${early[@]}" --bonus .15 --inputs /work/normal/32 --context 262144 \
  --batch 32 --fraction .94 --hbm-slots 917504 --fp8-linear /work/linear.safetensors
```

After [stopping the storage target](../runtime/README.md#attach-one-disposable-partition), time the same prompts in the same order on that GPU with the original model.

```bash
unset SHARED_PARTITION LOCAL_LIB
RESULT=finishhbm.json bash runtime/run.sh python3 -B -u benchmarks/complete.py \
  --mode hbm --inputs /work/normal/32 --context 262144 --batch 32 --wave 3 \
  --fraction .932 --fp8-linear /work/linear.safetensors
```

### Compare decisions across models

For the two SSD runs below, reattach the scratch target, select the 85 GiB build and restore the `early` array from the single-card example. The same-batch reference reads Qwen4's original selection on demand. Both models consume identical token histories. For 1M replace the input directory with `/work/normal/holdout-8`, and use `--context 1048064 --batch 8 --hbm-slots 622592`. Use new filenames. The no-bonus control uses `--bonus 0` with the same L−1 weights. To isolate the weight update, keep `--early-index 1 --bonus .15` and omit `--adaptation`.

```bash
probe=(--inputs /work/normal/holdout-32 --context 262144 --batch 32 --chunk 8192
       --hbm-slots 917504 --fp8-linear /work/linear.safetensors --pages)
RESULT=refnat256.json bash runtime/run.sh python3 -B -u benchmarks/quality.py \
  --mode offload_m0_v2 --bonus 0 "${probe[@]}"
RESULT=pplshift256.json bash runtime/run.sh python3 -B -u benchmarks/quality.py \
  "${early[@]}" --bonus .15 "${probe[@]}"
```

Each run saves a JSON result and a `.pages.npz` file with the selected page IDs. Only the original model supplies attention probabilities. Stop the target and compare the two replays. The script checks the prompt and continuation hashes, precision, pool, chunk size and causal page bounds.

```bash
unset SHARED_PARTITION LOCAL_LIB
GPU=cpu bash runtime/run.sh python3 -B benchmarks/paired_pages.py \
  /work/refnat256.json /work/pplshift256.json /work/pplshift256.csv
```

For generated QA, replace the prompt directory in the single-card command with `/work/qa`, keeping the matching matrix, slots and build. Use [the same scoring command](#accuracy) as for the original model. Answer parsing uses the private raw generation before the output token IDs are removed from the published data.

### Recompute the published tables

This step needs only Python 3.11 or newer and a fresh output directory. It reads both reports so the same inputs, references and accounting apply to each system. Run it with an ordinary CPU, without Docker or a storage target.

```bash
python3 benchmarks/summarize.py results/native /path/to/new-tables --baseline results/lookahead
python3 training/report.py --manifest results/lookahead/training/manifest.jsonl \
  --folder results/native/index/test --split test --out /path/to/new-index.csv
```
