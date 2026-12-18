# Training Qwen4 for L−3 prefetch

[Index and Index + Mixer](ADAPTATION.md) · [Distill measurements](../../results/joint/ONLINE.md) · [Earlier study](../../results/joint/README.md) · [Original head training](../README.md) · [Runtime](../../runtime/README.md)

The model learns to read a history where most pages live on SSD. At L−3 the model estimates the next index query. It averages that estimate with the last real query and uses one index scan to nominate pages. At L the current query selects from what is available. No extra reads are allowed at L.

## Train on generated answers

[Distill and Replay](../../results/joint/ONLINE.md#joint-training-on-generated-answers) each update 31,457,280 existing values. They share the data, optimizer and initial weights. Only Replay adds a next-token loss on the model’s own completions. Both require the [base setup](../../runtime/README.md#start-without-a-storage-target), [audited packets](../README.md#rebuild-the-corpus), [FLA wheel](#reproduce-a-run) and a separate [mapped test library](../../benchmarks/JOINT.md#check-repetition-on-other-long-prompts). Start in the checkout root. Leave the storage target detached.

### Collect answers

[rollout.py](rollout.py) uses the original Qwen4, the L−3 selector, a +0.15 residency bonus and 77,824 GPU slots. It decodes each prompt separately, stopping at EOS or 8,192 tokens. Keep the raw answers in private scratch space. The public [trajectory records](../../results/joint/training/trajectories.jsonl) contain lengths, hashes and filter decisions.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
test -s "$WORK/test-pages.so"
test ! -e "$WORK/trajectories.jsonl"
RESULT=trajectories.jsonl GPU=0 bash runtime/run.sh env MFLASHKV_LIB_PATH=/work/test-pages.so \
  python3 -B -u training/joint/rollout.py \
  --manifest /work/audit/manifest.jsonl --inputs /work/candidates \
  --fp8-linear /work/linear.safetensors
```

For parallel generation, use separate cards and output filenames. We collected the first 16 prompts with `--stop 16`, then used six shards with `--start` from 16 through 21 and `--stride 6`. Pass all seven paths after `--rollouts` below. [examples.py](examples.py) verifies the packet set and hashes before filtering and shuffling.

### Capture and train

```bash
GPU=cpu bash runtime/run.sh python3 -B training/joint/examples.py \
  --manifest /work/audit/manifest.jsonl --inputs /work/candidates \
  --rollouts /work/trajectories.jsonl --out /work/rollouts
cmp "$WORK/rollouts/dev.jsonl" results/joint/training/dev.jsonl
cat "$WORK/rollouts/"{dev,train}.jsonl > "$WORK/rollout-plan.jsonl"
GPU=0 bash runtime/run.sh python3 -B -u training/joint/prefix.py \
  --plan /work/rollout-plan.jsonl --inputs /work/rollouts \
  --fp8-linear /work/linear.safetensors --out /work/rollout-prefix

fit=(env CUDA_DEVICE_ORDER=PCI_BUS_ID
     PYTHONPATH=/work/fla:/bench/scripts:/bench/training:/bench/training/native
     python3 -B -u training/joint/fit.py --shared residual
     --inputs /work/rollouts --manifest /work/audit/manifest.jsonl
     --capture /work/rollout-prefix)
for objective in distill replay; do
  GPU=0,1,2,3,4,5 bash runtime/run.sh "${fit[@]}" \
    --objective "$objective" --out "/work/$objective"
done
```

The commands above retain all teacher snapshots. Budget about 0.8 TiB of temporary storage, or stream windows as in the [earlier training run](#reproduce-a-run). We used a queue of eight windows. Both trainers consumed the same snapshots. The prefix includes the model’s own generated tokens before each window. Teacher and student see the same tokens, but only the student uses hard prefetch and a bounded cache during the window.

The [training plan](../../results/joint/training/trajectory-plan.jsonl) records each accepted packet, offset, label mask and token digest. Small arithmetic differences can change a free-running answer and whether it passes the filters. Check the number of rows in `rollouts/train.jsonl` for the final step in your run. The [published hashes](../../results/joint/training/trajectory-checkpoints.csv) identify our checkpoints. Use one file with the [original base or export a standalone model](../../runtime/README.md#install-the-jointly-trained-model).

## Train on answer boundaries

[Response and Recovery](../../results/joint/ONLINE.md#joint-training-on-answer-boundaries) train the same ten attention input mixers and ten index projections as Online. They use Qwen4’s final language loss, with one set of base-model teacher snapshots for both runs. Use the [base setup](../../runtime/README.md#start-without-a-storage-target) and [rebuild the audited packets](../README.md#rebuild-the-corpus). Prepare the [FLA wheel](#reproduce-a-run) under `$WORK/fla`. The commands start in the repository root, and no raw device is needed.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
python3 training/joint/examples.py --responses --manifest "$WORK/audit/manifest.jsonl" \
  --out "$WORK/response-plan"
cmp "$WORK/response-plan/train.jsonl" results/joint/training/response-plan.jsonl
cmp "$WORK/response-plan/dev.jsonl" results/joint/training/dev.jsonl
cat "$WORK/response-plan/"{dev,train}.jsonl > "$WORK/response-plan/all.jsonl"

GPU=0 bash runtime/run.sh python3 -B -u training/joint/prefix.py \
  --plan /work/response-plan/all.jsonl --inputs /work/candidates \
  --fp8-linear /work/linear.safetensors --out /work/response-prefix
```

The complete teacher set requires about 1 TiB of scratch space. The experiment used three producers with a shared limit of ten outstanding training windows. Each window was discarded after both trainers consumed it. The commands here keep all snapshots and run the trainers in sequence. Use a new output directory for each fit.

```bash
fit=(env CUDA_DEVICE_ORDER=PCI_BUS_ID
     PYTHONPATH=/work/fla:/bench/scripts:/bench/training:/bench/training/native
     python3 -B -u training/joint/fit.py --objective response
     --inputs /work/candidates --manifest /work/audit/manifest.jsonl
     --capture /work/response-prefix)
GPU=0,1,2,3,4,5 bash runtime/run.sh "${fit[@]}" \
  --shared residual --out /work/response
```

To run **Recovery**, start from [the Online weights](../../results/joint/ONLINE.md#use-the-checkpoint), still using the original `MODEL` and teacher snapshots. The training command loads the previous update into the student. Keep `--refine` off the prefix command.

```bash
GPU=0,1,2,3,4,5 bash runtime/run.sh "${fit[@]}" \
  --refine /work/online.safetensors --out /work/recovery
```

The final files are `response/step448.safetensors` and `recovery/step448.safetensors`. Each contains all changes relative to the pinned base. Use only one file for inference. The [checkpoint hashes](../../results/joint/training/response-checkpoints.csv) also identify the halfway saves. Minor numerical differences can change later page choices and checkpoint bytes.

## Joint training on live rollouts

The original Online training run could replay unwritten KV pages on short requests. Recovery inherited its starting weights. The observer now requires writeback. Use the archived checkpoint for historical comparisons. This issue did not affect the separate Distill training path.

[Online](../../results/joint/ONLINE.md#joint-training-on-the-deployed-decoder) starts from the original NVFP4 checkpoint. It tunes the attention input mixer and the index query in the ten sparse attention layers. Both run at L−3 and again at L. The [trainer](online.py) uses the deployed quantized decoder for the full prefix and continuation, then differentiates locally at each layer. It trains 31,457,280 existing values on one GPU. See [the command and weights](../../results/joint/ONLINE.md#earlier-online-model). This run uses a separate mapped page library and requires no storage target.

## Earlier training through all 40 layers

Each run starts from the same [NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53). A continuation carries gradients through all 40 decoder layers. At the attention and MoE boundaries, training updates the normalization and injection gates. The full mixer update also tunes both input mixing matrices. The embeddings, experts, recurrent operators and main attention projections remain frozen.

| Model | Mixer parameters | Prefetch parameters trained | Total trainable | Added to Qwen4 |
|---|---:|---:|---:|---:|
| Compact, independent heads | 3,276,800 | 23,592,960 | 26,869,760 | 23,592,960 |
| Full mixers, independent heads | 338,821,120 | 23,592,960 | 362,414,080 | 23,592,960 |
| Full mixers, shared indexer | 338,821,120 | 10,485,760 | 349,306,880 | **0** |

The independent runs fine-tune [ten lookahead heads](../../cache/qwen4-l3.safetensors). Their index projections remain fixed. The shared runs use the first 512 rows of the native 640 × 2,048 index projection twice, once for prefetch and once at attention. The 128 key rows are used only at attention and remain byte-identical. The optimizer stores the complete fused tensors, including 2,621,440 frozen entries. This preserves Qwen4's names and shapes.

The trainer reuses the [text backbone](../native/backbone.py). The five model stages each hold eight layers. A sixth GPU holds the n-gram embedding table. Expert weights are dequantized to BF16 during training. Inference uses Marlin NVFP4 and 71 FP8 projections. We measure the discrepancy with the original page choices fixed before starting the optimizer (`BACKEND` rows in the controlled runs).

## Reproduce a run

Follow the [runtime setup](../../runtime/README.md#start-without-a-storage-target) and [rebuild the audited packets](../README.md#rebuild-the-corpus). Use a new work directory for outputs. Run the following from the repository root. The training commands use no raw device.

```bash
unset SHARED_PARTITION LOCAL_LIB
python3 training/joint/examples.py --manifest "$WORK/audit/manifest.jsonl" --out "$WORK/plan"
for split in train dev
do
  cmp "$WORK/plan/$split.jsonl" "results/joint/training/$split.jsonl"
done
cat "$WORK/plan/"{dev,train}.jsonl > "$WORK/plan/all.jsonl"

GPU=0 bash runtime/run.sh python3 -B -u training/joint/prefix.py \
  --plan /work/plan/all.jsonl --inputs /work/candidates \
  --fp8-linear /work/linear.safetensors --out /work/snapshots
```

[examples.py](examples.py) picks one page-aligned prediction window inside an eligible text span. The split and packet hash come from the audited corpus. Each of eight sources contributes 112 training windows and three development windows. This gives 229,376 training targets. The 119,551,928 prefix tokens supply context and receive no gradient.

[prefix.py](prefix.py) runs the original model through each prefix, saves the FP8 history, compressed keys, recurrent states and convolution tails, then captures the next 256 teacher states and page decisions. Keeping all 920 snapshots requires about 1.3 TiB. We used three producers and streamed 20 outstanding training snapshots at a time, preserving the 24 development and first 64 training examples for reuse. The simpler commands here retain everything. `record.json` is written last. `--wait` on the trainer sets a per-packet wait in seconds for a concurrent producer.

Install the same FLA wheel as in [the early-index control](../native/README.md). Skip the extraction if the wheel is already available in `$WORK/fla`.

```bash
python3 -m pip download --no-deps --only-binary=:all: fla-core==0.6.1 -d "$WORK"
wheel="$WORK/fla_core-0.6.1-py3-none-any.whl"
echo "e8834fdee5f7886e9bc71923916d0e6c3bb2a3ff8ce4538dcc16d1f4190f2dd7  $wheel" | sha256sum -c
python3 -m zipfile -e "$wheel" "$WORK/fla"

GPU=0,1,2,3,4,5 bash runtime/run.sh env CUDA_DEVICE_ORDER=PCI_BUS_ID \
  PYTHONPATH=/work/fla:/bench/scripts:/bench/training:/bench/training/native \
  python3 -B -u training/joint/fit.py --full --objective joint \
  --inputs /work/candidates --manifest /work/audit/manifest.jsonl \
  --capture /work/snapshots --heads /bench/cache/qwen4-l3.safetensors \
  --out /work/joint
```

For the shared runs, replace `--heads /bench/cache/qwen4-l3.safetensors` with one of the following options. Keep `--full --objective joint` and use a separate output directory for each run.

| Option | Input to the early index projection |
|---|---|
| `--shared moe` | The input to the L−3 MoE |
| `--shared residual` | The four residual streams just before the L−3 MoE, read by layer L's own attention mixer |

The existing index query rows use a peak learning rate of 8e−6. Gradients from the early estimate update those rows. The discrete late selection is detached. We compare the trained variants to the corresponding unmodified query projections and to the independent-head controls. The [shared checkpoints](../../results/joint/training/shared-checkpoints.csv) include both pilot and full training runs.

For the short pilot set `--steps 64`. Omit `--full` for the smaller update. Use a fresh output directory per run. The optimizer steps once per packet for one pass. It uses FP32 master weights, AdamW without decay, gradient clipping at 1, a 16-step warmup and cosine decay. The peak rates are 2.5e−5 for predictors, 1.25e−4 for normalization, 1.6e−6 for injection and 4e−6 for the input matrices. Snapshots at steps 224, 448, 672 and 896 contain BF16 inference weights. Training is numerically sensitive to the GPU kernels and ordering. The [checkpoint hashes](../../results/joint/training/checkpoints.csv) identify the actual runs.

## How the replay works

1. [model.py](model.py) restores the frozen prefix and computes the continuation with trainable residual mixing. The current group has up to three additional uncompressed tail tokens. Fresh K/V and index queries use straight-through FP8 rounding.
2. [replay.py](replay.py) approximates the GPU cache with an equal per-request share. It starts from the final 512 prefix decisions, blends the prediction and previous true query equally and adds `0.15 × max(mean score, 0.1)` to resident pages during the early scan. The mean covers the eligible history for that request and layer. All training uses this setting, including models later tested without it. A newly completed page is available immediately. Page IDs and eviction decisions have no gradient. The actual runtime shares slots across requests and uses its own GPU LRU.
3. The main loss is full-vocabulary KL from the teacher to the student plus 0.1 times next-token cross-entropy. The auxiliary loss has weight 0.1 and combines a query cosine penalty with the selected prefetch objective.

The published replay applies the 0.1 floor to the raw sum of four rectified dot products. The serving indexer divides scores by √128 before applying the same floor. In raw units the serving floor is about 1.13. Below that mean, replay can favor resident pages less and pick different pages near the cutoff. We did not log how often this happens. Keep the replay scale above to reproduce the training run.

| `--objective` | Prefetch objective | Prefetch loss updates upstream states and mixers |
|---|---|---|
| `joint` | Promote valuable missing pages above the fetch threshold and penalize unnecessary reads | Yes |
| `isolated` | Same | No |
| `relative` | Match relative scores on teacher and proposed pages | No |

The isolated variants detach the input to the early query projection, inspired by [MFlashKV §5.5](https://arxiv.org/html/2612.09588v1#S5.SS5) and [MSA2 §3.3](https://arxiv.org/html/2612.07395v1#S3.SS3). With `--shared residual`, the detach occurs after the target layer mixes the earlier residual streams. The prefetch loss can still update the existing query rows. The language loss updates the mixers throughout Qwen4. All objectives use the same deployed read schedule.

### Train the Aligned follow-up

Use the same 896 first-pass windows and 24 development windows. Replace `--full --objective joint` and the `--heads` option in the command above with **`--full --shared residual --objective relative`**. Start from the original NVFP4 checkpoint. Use a new output directory and stop at step 896. This run receives no second pass. We captured the first 64 training prefixes and 24 development prefixes once and regenerated the other 832 with the same teacher. Limiting the queue to five snapshots reduces temporary space when streaming.

The [aligned training records](../../results/joint/training/aligned-checkpoints.csv) include a four-step setup check. Its weights never enter the full run. We added this experiment after observing [repetition at 1M](../../results/joint/READS.md). Compare it to the **first-pass residual checkpoint** for a matched training budget. Comparing it to the longer-trained Shared checkpoint changes both the training objective and the data.

## Train on longer continuations

The second pass starts from the first joint checkpoint. A frozen copy selects pages with the original Qwen4 algorithm over its own full index and supplies the prefix, target logits and reference pages. The trainable copy starts from the same weights and has to work with the pages available at L. This refreshes the prefix once at the start of the pass. Both copies use the same token history. Generated mistakes do not feed back into training.

We reserve 1,792 additional training packets with new source IDs. The split excludes every first-pass packet and every previously used nonempty group. Whole documents can still have contributed to the earlier frozen-head experiment. The second pass scores annotated answers and book continuations only. Up to 128 prior positions provide context with gradients before the first label. Those positions affect the prefetch objective but have no next-token loss. The 1,116,672 positions contain 1,074,872 supervised targets. Maximum contiguous window length increases from 256 to 1,024. A temporary attention gather still fits 256 positions at a time, and every position can read earlier pages across this boundary.

Use the matching first-pass checkpoint as `/work/initial.safetensors`. Keep the 24 original development snapshots. The new training packets do not share any names with them. The capture command uses the stage-one weights for the training prefixes only. The commands below assume the original snapshots remain under `/work/snapshots`.

```bash
GPU=cpu bash runtime/run.sh python3 training/joint/examples.py \
  --manifest /work/audit/manifest.jsonl --out /work/long-plan \
  --refine /work/initial.safetensors
GPU=0 bash runtime/run.sh python3 -B -u training/joint/prefix.py \
  --plan /work/long-plan/train.jsonl --inputs /work/candidates \
  --fp8-linear /work/linear.safetensors --out /work/long-snapshots \
  --refine /work/initial.safetensors
GPU=cpu bash runtime/run.sh python3 -B -c '
import json
from pathlib import Path
for row in Path("/work/long-plan/dev.jsonl").read_text().splitlines():
    name = json.loads(row)["name"]
    (Path("/work/long-snapshots") / name).symlink_to(Path("../snapshots") / name)
'

GPU=0,1,2,3,4,5 bash runtime/run.sh env CUDA_DEVICE_ORDER=PCI_BUS_ID \
  PYTHONPATH=/work/fla:/bench/scripts:/bench/training:/bench/training/native \
  python3 -B -u training/joint/fit.py --full --refine /work/initial.safetensors \
  --inputs /work/candidates --manifest /work/audit/manifest.jsonl \
  --capture /work/long-snapshots --out /work/refined
```

Use a fresh optimizer with 40% of the first pass's peak rates. The new loss is teacher KL plus 0.30 times target cross-entropy and 0.03 times the prefetch loss. Each packet counts as one optimizer step regardless of its number of targets. We save weights every 448 steps and compare models on freshly computed prefixes in the inference runtime.

### Check for reused evaluation prompts

We searched the entire head-training split (5,220 packets, 257,900,317 unpadded tokens) for each complete IFEval prompt and each LongBench v2 **question**. We tokenized the stripped text with and without a leading space, found candidates by the first four tokens and checked every token for equality. None of the 541 instructions matched. Two of 503 questions had the same generic stem about which statement is correct. Both matched a single reasoning packet outside the joint training set. Neither matched a sampled passage in that packet or elsewhere in the training split.

We also compared each rendered LongBench input against the union of training [32-token fingerprints](../fingerprints.py). We kept fingerprints with zero in their top five bits. The median matched fraction was zero. The largest was 1.12%. This checks sampled text overlap and cannot rule out paraphrases or contamination in Qwen4's original pretraining. All 503 items count towards the score. [Checks](../../results/joint/training/heldout.json) · [Per-input overlap](../../results/joint/training/passage-sketch.csv)
