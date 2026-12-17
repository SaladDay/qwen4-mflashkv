# Training Qwen4 for early page selection

The [released weights](../../cache/qwen4-early.safetensors) replace 80 normalization vectors already in Qwen4. They require the [early index path](../../scripts/early_index.py) to reproduce the reported system. Loading the vectors alone keeps Qwen4's original page selection schedule.

## Rebuild the release

Start at the repository root. Follow [runtime setup](../../runtime/README.md#start-without-a-storage-target) and [corpus preparation](../README.md#rebuild-the-corpus). Stop after the audit. This recipe uses the prepared token files directly. No SSD target, captured activations or L−3 checkpoint is needed.

1. Take every fourth training example within each task and power-of-two length bucket, ordered by a seeded hash. Keep all 348 development examples. The [panel](../../results/native/training/panel.jsonl) contains 1,324 training examples and excludes the test split.
2. For each task with long enough records, draw 20 training and three development records without replacement. Seven tasks qualify. Use the first 8,192 tokens and supervise 384 uniformly sampled next-token positions in the last 6,144. This samples ordinary text, including prompt tokens. The 140 updates see 1,146,880 input tokens and 53,760 labels. No million-token sequence goes through backpropagation.
3. Run two forward passes. The frozen teacher selects pages in each of the ten sparse attention layers. The student selects pages from the residual just before the preceding layer's MoE. Both compute full token logits at the sampled positions. The loss is `KL(teacher ‖ student) + 0.25 × cross-entropy(student, next token)`.
4. Backpropagate through all 40 layers with activation checkpointing. Page selection is discrete and detached. Only the two `hc_norm.weight` vectors per layer receive updates. Use FP32 master values, AdamW, no weight decay, a peak learning rate of 0.00025, eight warmup steps, cosine decay and a gradient norm limit of 1. Export the last step in BF16.

Run with Bash. The measured configuration used six 32 GB GPUs, five with eight decoder layers each and one with the frozen n-gram table. These devices work on one example sequentially. All published inference runs use **one** GPU. Replace the example GPU list with six idle devices.

```bash
unset SHARED_PARTITION LOCAL_LIB
python3 training/native/panel.py --manifest "$WORK/audit/manifest.jsonl" --out "$WORK/panel.jsonl"
echo "1d74e54556b6932908484403bd3a56c91da180b68edc1e7561471011df449056  $WORK/panel.jsonl" | sha256sum -c

python3 -m pip download --no-deps --only-binary=:all: fla-core==0.6.1 -d "$WORK"
wheel="$WORK/fla_core-0.6.1-py3-none-any.whl"
echo "e8834fdee5f7886e9bc71923916d0e6c3bb2a3ff8ce4538dcc16d1f4190f2dd7  $wheel" | sha256sum -c
python3 -m zipfile -e "$wheel" "$WORK/fla"

GPU=0,1,2,3,4,5 bash runtime/run.sh env CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=/work/fla \
  python3 -B -u training/native/distill.py \
  --manifest /work/panel.jsonl --inputs /work/candidates --out /work/fit
```

The [training model](backbone.py) uses the image's Qwen4 text modules, Flash Linear Attention for the recurrent layers and grouped BF16 matrix products on dequantized NVFP4 experts. It applies a causal mask in dense attention for the 8K windows. Training and inference have different kernels and precision. Inference uses Marlin, 71 FP8 projections and paged sparse attention. The training loss cannot establish the quality of the deployed model.

The first run exported the unmodified index projections alongside the gains. We verified the projections against the original tensors and removed them. The public code writes only the 80 gains. A complete rerun matched the teacher losses and initial validation scores. Numerical variation during optimization produced different weights. All serving results use the **first** run.

| Run | Dev next-token NLL | Dev KL to teacher |
|---|---:|---:|
| Teacher | 3.6913 | 0 |
| Before training | 3.6826 | 0.2390 |
| [Released, step 140](../../results/native/training/dev.jsonl) | 3.5073 | 0.2779 |
| [Reproduction, step 140](../../results/native/training/replay-dev.jsonl) | 3.5001 | 0.2655 |

Both runs reduce held-out text loss while moving farther from the teacher distribution. See the [independent long-context tests](../../results/native/README.md) for how this trade-off transfers. The [hashes](../../results/native/training/checkpoint.json) identify both outputs. To test a fresh run, set `--adaptation /work/fit/step140.safetensors` in the [inference commands](../../benchmarks/README.md).

## Compare earlier index positions

This separate experiment asks whether to retrain the index itself. Follow the same panel and runtime steps above. Use one GPU at a time or partition the capture by whole records. The training panel contains 67,070,924 input tokens, including long prefixes through 1M. The frozen model records the target layer's input mix at both earlier positions, each compressed key sequence, the teacher's own keys and queries, selected pages and page attention. Only the training split contributes to the ridge regression.

```bash
bash runtime/run.sh python3 -B -u training/native/early.py \
  --manifest /work/panel.jsonl --inputs /work/candidates \
  --out /work/index --fp8-linear /work/linear.safetensors

GPU=cpu bash runtime/run.sh python3 -B training/native/calibration.py \
  --manifest /work/panel.jsonl --base /work/index/panel.safetensors \
  --parts /work/index/panel.moments --out /work/ridge.safetensors
```

For multiple capture GPUs, keep unique manifest filenames and a shared capture directory. Give `calibration.py` all the resulting `.moments` files after `--parts`. Use any one matching base projection file and the original panel manifest for every fit.

**Query distillation.** Train the four existing index-query heads as a single projection at each layer. The KL term targets normalized attention mass on historical teacher pages. The optional anchor matches centered Qwen4 index scores on both the teacher pages and the student's top 512. This penalizes false positives outside the teacher support. Keep each layer's best epoch from zero through six by mean historical mass over all development positions and those at or above 245,760, weighted equally. Use `lead=2` and a new name to repeat at L−2. Omit `--anchor` for the KL-only control.

```bash
lead=1
name=one
for layer in $(seq 3 4 39)
do
  bash runtime/run.sh python3 -B -u training/native/align.py \
    --manifest /work/panel.jsonl --capture /work/index --base /work/index/panel.safetensors \
    --lead "$lead" --anchor --layer "$layer" --out "/work/heads-$name"
done
GPU=cpu bash runtime/run.sh python3 -B training/native/merge_index.py \
  --manifest /work/panel.jsonl --base /work/index/panel.safetensors \
  --heads "/work/heads-$name" --out "/work/$name.safetensors"
```

**Frozen evaluation.** The following scores both unmodified early positions and any supplied projection checkpoints on the original model trajectory. Pass `--checkpoints` with no paths to score just the two unmodified positions. The [published per-layer records](../../results/native/index/test/) also include the corresponding L−2 projection fit.

```bash
python3 - "$WORK/audit/manifest.jsonl" "$WORK/test.jsonl" <<'PY'
import json, sys
with open(sys.argv[2], 'x') as out:
    for line in open(sys.argv[1]):
        if json.loads(line)['split'] == 'test':
            out.write(line)
PY
bash runtime/run.sh python3 -B -u training/native/early.py \
  --manifest /work/test.jsonl --inputs /work/candidates \
  --out /work/score --fp8-linear /work/linear.safetensors \
  --checkpoints /work/one.safetensors
python3 training/report.py --manifest "$WORK/test.jsonl" \
  --folder "$WORK/score" --split test --out "$WORK/score.csv"
```

A shifted key for a page that just became complete can compete in the ranking. Its main KV stays local for that step. The frozen evaluation cannot measure drift in subsequent layers, the residency bonus or the adapted gains. The [paired page test](../../benchmarks/paired_pages.py) measures these effects together on generated-token positions.

## Recreate the development comparison

These 16 examples were fixed before the held-out evaluation. Run after corpus preparation with no storage target.

```bash
GPU=cpu bash runtime/run.sh python3 -B benchmarks/development.py \
  --manifest /bench/results/lookahead/calibration/rows.jsonl \
  --inputs /work/candidates --out /work/dev-continuations
RESULT=dev-early.json bash runtime/run.sh python3 -B benchmarks/quality.py \
  --mode hbm --early-index 1 --adaptation /bench/cache/qwen4-early.safetensors \
  --inputs /work/dev-continuations --context 131072 --batch 16 --wave 4 \
  --fraction .935 --fp8-linear /work/linear.safetensors
```

For the original model omit both index arguments. Keep just `--adaptation` for the gain-only control. To compare index positions with original weights, select `--early-index 1` or `--early-index 2` and omit the adaptation. To evaluate a refit, pass its projection file with the corresponding distance. Development files with `index_sha256` were produced before removing unchanged projections from the gains checkpoint.

For the two SSD comparisons use the [dedicated target and 85 GiB build](../../runtime/README.md#attach-one-disposable-partition). Change to `--mode offload_native --fraction .94 --hbm-slots 196608`. Use the L−1 gains and compare `--bonus 0` and `--bonus .15` in separate runs. Stop the target afterward.
