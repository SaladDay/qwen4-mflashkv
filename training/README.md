# Learning the L−3 prefetch query

For the released L−1 schedule, see [Training Qwen4 for early page selection](native/README.md). The two experiments share the audited corpus. Only the L−3 heads require the full teacher capture.

Qwen4-35B-A3B has ten sparse attention layers, numbered 3, 7, …, 39 from zero. At each layer L we want to know which 4-token KV pages to read before attention needs them. The input to the predictor is the **current token's pre-FFN state at L−3**. The target is the index query at L. Qwen4 stays frozen.

Each head maps a 2,048-dimensional state to four 128-dimensional query heads. One matrix produces two 512-dimensional vectors from the RMS-normalized input. We add the first vector to a linear projection of the second after SiLU. The serving indexer supplies the original query normalization, RoPE and FP8 conversion. All ten heads together contain 23,592,960 parameters and use 45 MiB in BF16.

[Checkpoint](../cache/qwen4-l3.safetensors) · [Training and evaluation records](../results/lookahead/README.md) · [Runtime setup](../runtime/README.md)

## Data

| Training source | Sequences | Input tokens¹ | Sampled positions per layer |
|---|---:|---:|---:|
| [Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) | 1,072 | 65,175,748 | 1,197,568 |
| [OpenR1-Math](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) | 1,650 | 10,295,980 | 573,091 |
| [OpenSeeker](https://huggingface.co/datasets/PolarSeeker/OpenSeeker-v1-Data) | 417 | 25,070,460 | 456,192 |
| [PG-19](https://huggingface.co/datasets/emozilla/pg19) | 227 | 44,800,512 | 429,568 |
| [GovReport](https://huggingface.co/datasets/ccdv/govreport-summarization) | 613 | 65,184,792 | 332,725 |
| [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | 667 | 1,909,148 | 140,514 |
| [Chinese Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | 375 | 28,904,748 | 92,884 |
| [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | 199 | 16,566,356 | 79,262 |
| **Training** | **5,220** | **257,907,744** | **3,301,804** |
| Validation | 348 | 34,141,752 | 130,285 |
| Test | 308 | 34,161,656 | 116,060 |

¹ The teacher sees the entire sequence, including assistant responses and up to three trailing alignment tokens. Training contains 257,900,317 non-padding tokens. We sample answer or continuation tokens after position 2,303, skipping chunk boundaries to keep the preceding-query control available. Long sequences get more supervision. Short QA answers receive explicit anchors.

**Length coverage.** 166 training sequences reach 262,144 tokens and 54 reach 900,000. Of all training positions, 341,535 are at or above 262,144 and 122,975 are at or above 900,000. The longest contexts come from books, article bundles, multi-report summarization and multi-document QA. The longest software trace is 465,908 tokens. These experiments do not establish million-token agent performance.

**Selection.** We retained resolved software tasks across nine languages and complete, verified math solutions. We checked tool arguments against their schemas and preserved tool responses as context. No tool call in the dataset is executed. For QA we verified that 2,034 selected answers across the three splits match their source labels and that the 4,853 cited sentences are present. This checks alignment only. References can still be wrong.

**Separation.** We split by source, task group or book before sampling. We reserved GovReport test and validation text, PG-19 test text, and HotpotQA validation article titles. The audit checks exact token hashes, source reuse, sampled 32-token overlaps, repeated answers, copied turns and loops. Of 6,447 candidates, 5,876 survived. The overlap checks are heuristic. [The source manifest](datasets.json) pins revisions and SHA256 checksums. Obtain the data from its publishers under their respective terms. We distribute IDs, hashes and measurements without source text or teacher tensors.

## Rebuild the corpus

Run from the repository root after [runtime setup](../runtime/README.md), with `MODEL` and `WORK` exported. Data preparation and training require no raw NVMe target. Leave `SHARED_PARTITION` unset. Allow about 17.4 GiB for sources, 1.5 GiB for prepared inputs and 338 GiB for teacher records, in addition to model files, projections and runtime caches.

```bash
unset SHARED_PARTITION
python3 training/fetch.py "$WORK/data"
GPU=cpu bash runtime/run.sh bash -ec '
  for task in chat reason swe gov zh qa book search
  do
    python3 -B training/prepare.py "$task" --data /work/data --model /model --out /work/candidates
  done
  mkdir /work/audit
  python3 -B training/audit.py --folder /work/candidates --model /model \
    --data /work/data --out /work/audit
  python3 -B training/profile_data.py --inputs /work/candidates \
    --manifest /work/audit/manifest.jsonl --out /work/positions.csv
'
echo "ed04ec2a0eaaaf9972a7257c71945af8350b9f9fae7f465bf97c916d98859465  $WORK/audit/manifest.jsonl" | sha256sum -c
```

The audited manifest and the complete rejection log both matched byte for byte on a fresh reconstruction. The eight preparation commands can run concurrently. Finish all eight before auditing.

## Capture and train

For each selected position we record the L−3 state, the frozen indexer's rotated query, the native 512 selected pages and attention probability summed over each page and averaged across the 16 attention heads. The latter is reconstructed using FP8 keys to approximate decode. Compressed index keys are stored once per sequence. Labels are causal, including the current page only once its fourth token is present. We exclude that page from predictions since it cannot be read at L−3.

Capture uses the same 71 FP8 projections as the long-context deployment. It uses the host for long prefill histories. Keep the 8,192-token chunk size for this recipe. Capture is independent per sequence. For multi-GPU capture, split the audited JSONL into disjoint shards, pass one shard per GPU and share the output directory. Use the **original complete manifest** for training, export and scoring. On the measured machine each layer used a separate GPU. One GPU can also run the commands sequentially.

```bash
mkdir "$WORK/teachers"
bash runtime/run.sh python3 -B -u training/capture.py \
  --manifest /work/audit/manifest.jsonl --inputs /work/candidates \
  --out /work/teachers --fp8-linear /work/linear.safetensors

for layer in $(seq 3 4 39)
do
  bash runtime/run.sh python3 -B -u training/train.py --layer "$layer" \
    --manifest /work/audit/manifest.jsonl --capture /work/teachers \
    --out /work/heads --epochs 12
done
GPU=cpu bash runtime/run.sh python3 -B training/export.py --folder /work/heads \
  --manifest /work/audit/manifest.jsonl --out /work/heads.safetensors
```

The linear branch starts from a ridge fit to the inverse-rotated, gain-corrected query direction. A zero gain at layer 11 masks the corresponding coordinate. The nonlinear output starts at zero. The loss combines cosine error and a smooth L1 penalty on centered index-score errors across teacher pages and the predictor's own top candidates. The page weights mix uniform and attention-weighted terms equally. A straight-through estimator covers FP8 rounding.

We used AdamW, a peak learning rate of 0.0001, a one-cycle schedule, weight decay 0.01, gradient clipping at 1 and up to 256 positions from a single sequence per update. Each layer had 13,668 updates per epoch. We chose the checkpoint maximizing the mean of overall and long-position validation history mass. The long validation term starts at position 245,760 to include continuations near the end of a 256K prompt. The reported **256Ki+** test bin starts at 262,144. Random seeds are fixed per layer. GPU kernel choices and ties can affect a retraining run.

## Score the frozen heads

```bash
for split in dev test
do
  mkdir "$WORK/$split"
  for layer in $(seq 3 4 39)
  do
    bash runtime/run.sh python3 -B training/evaluate.py --split "$split" --layer "$layer" \
      --manifest /work/audit/manifest.jsonl --capture /work/teachers \
      --head /bench/cache/qwen4-l3.safetensors --original /bench/cache/lookahead_adapters_m3.pt \
      --out "/work/$split/$layer.jsonl"
  done
  python3 training/report.py --manifest "$WORK/audit/manifest.jsonl" \
    --folder "$WORK/$split" --split "$split" --out "$WORK/$split.csv"
done
```

Use `/work/heads.safetensors` to score a local fit. The original adapter is a control. All methods use the same frozen teacher states and 512-page budget. Native replay repeats the selector with the true query. Previous-query replay uses the previous token's actual page selection. These comparisons exclude cache hits and reselection. See [the benchmark protocol](../benchmarks/README.md) for the separate live measurements.


## Check teacher labels against decode

Training records come from prefill. To see how well they approximate decoding, we also forced the actual continuation on 25 validation packets. Two groups cover 20 GPU-only windows and five windows with the native selector on the Local target. For each group, run the following command with the audited candidates in `/work/candidates`. Start with no raw device attached.

```bash
bash runtime/run.sh python3 -B training/decode_check.py \
  --manifest /bench/results/lookahead/prediction/pairs8.jsonl \
  --inputs /work/candidates --fp8-linear /work/linear.safetensors \
  --out /work/forced8 --steps 256
GPU=cpu bash runtime/run.sh python3 -B training/parity.py \
  --prefill /work/teachers --decode /work/forced8
```

For the second group, [attach a scratch target](../runtime/README.md#attach-one-disposable-partition), use the default 15 GiB library and add `--nvme` to `decode_check.py`. Replace `pairs8.jsonl` with `pair1m.jsonl` and `forced8` with `pair1m`. These jobs process one request at a time. Disconnect the target before the CPU comparison. To replay the combined evaluation, place each saved packet under `forced8-<name>` or `pair1m-<name>` in a shared directory and update its `record.json` name accordingly. Run the evaluation loop above with that capture directory, `--split dev` and [paired.jsonl](../results/lookahead/prediction/paired.jsonl).

On the four windows with probe positions at 900,000 or later (79 positions per layer in total), prefill page IDs cover **94.43%** of decode history mass. This is one reason to measure selection again on the live model. The standalone predictor has a 512-page proposal budget. The live selector can also recover pages already in the GPU cache.

## Select a prefetch policy

We used 16 **validation windows** from books, Chinese articles, reports and multi-document QA to simulate 256 consecutive steps after 512 warmup positions. Each request has an equal LRU quota in the simulation. The live engine shares its layer pool across requests. The simulation estimates coverage of the native history by cached and incoming pages. Timings and actual reads come from the [storage runs](../results/lookahead/README.md).

```bash
GPU=cpu bash runtime/run.sh python3 -B benchmarks/calibrate.py \
  --inputs /work/candidates --out /work/windows
mkdir "$WORK/dense"
bash runtime/run.sh python3 -B training/capture.py \
  --manifest /bench/results/lookahead/calibration/rows.jsonl \
  --inputs /work/windows --out /work/dense --fp8-linear /work/linear.safetensors
bash runtime/run.sh python3 -B benchmarks/calibrate.py \
  --capture /work/dense --out /work/sweep.jsonl
```

In [sweep.jsonl](../results/lookahead/calibration/sweep.jsonl), `blend` assigns weight α to the previous true query and 1 − α to the prediction. `error` instead adds α times the previous prediction error. `learn` sweeps the cache bonus alone. `lag` is the previous-query control. Each record contains the mean number of misses per request and layer, historical mass and core recall over the last 245 steps. Multiply the mean misses by ten layers and batch size, then divide by 256 for estimated MiB per step. Ties in top-k can shift the exact totals.

We fixed α at 0.5 and the residency bonus at 0.15 before the live comparisons. This keeps one predictive index scan. At the target layer the true query still decides which available pages to use.

## Predictor scaling

Repeat the training loop with `--width 128`, `--width 2048` or `--width 4096` and a fresh output directory for each width. Keep the teacher directory, seeds and 12 epochs fixed. Use `training/evaluate.py` on the dev split and `training/report.py` to reproduce the position bins. Width is inferred from the saved tensors for evaluation, export and inference.

Use the 16 development windows from the previous section to measure traffic and coverage. With no raw device attached, measure the projections on an idle GPU.

```bash
for width in 128 512 2048 4096
do
  bash runtime/run.sh python3 -B benchmarks/scaling.py --heads "/work/heads-$width" \
    --capture /work/dense --out "/work/window-$width.jsonl"
  bash runtime/run.sh python3 -B benchmarks/scaling.py --heads "/work/heads-$width" \
    --time --out "/work/cost-$width.json"
done
```

The simulator reports prediction alone (`alpha=0`) and the equal blend (`alpha=0.5`). At each batch size, compare once at equal KV pool size and once after subtracting the additional BF16 bytes from the pool. The [results table](../results/lookahead/scaling/width.csv) uses the mean of 80 observations per configuration. The 4,096-wide live run uses the [32 × 256K command](../benchmarks/README.md) with 872,704 slots and the exported 4,096-wide checkpoint selected by setting `ADAPTER=/work/heads-4096.safetensors` on the launcher.
