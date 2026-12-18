# Training the native index and attention mixers

[Protocol](../../results/adaptation/PROTOCOL.md) · [Artifacts](../../results/adaptation/training/) · [Prior recipes](README.md) · [Audited inputs](../README.md)

Both runs start from the same Qwen4-35B-A3B base. They use ten native query projections twice per decoded token. An estimate three layers early and the previous real query jointly decide which pages to fetch. At attention, the current query ranks what is available. Each step can choose 512 complete four-token pages plus a partial tail. The model never issues a second demand read to compensate for a prediction error.

| Run | Index query values | Attention input mixer values | Added inference parameters |
| --- | ---: | ---: | ---: |
| `index` | 10,485,760 | 0 | 0 |
| `mixer` | 10,485,760 | 20,971,520 | 0 |

## Teacher and student

We borrow the idea of adapting an existing index to earlier activations from [MSA2, §3.3](https://arxiv.org/pdf/2612.07395#page=17) and the separation of index and language gradients from [MFlashKV, §5.5](https://arxiv.org/pdf/2612.09588#page=15).

1. SGLang runs the frozen prefix once. It saves the FP8 pages, compressed keys, recent selections, linear-attention states and short convolutions. Prefix tokens receive no gradient.
2. A frozen copy of the base weights processes the continuation in PyTorch. Its late queries can rank every completed page. It still selects only 512. We retain its main attention queries, window KV and final hidden states. We switch the affected tensors with `torch.func.functional_call`, sharing all other weights. The student uses the same arithmetic and prefix states.
3. The student replays every early selection, LRU eviction and late ranking. A +0.15 residency bonus uses the same lower bound as serving. The older recipes retain the original floor. The training replay uses a per-request share of the pool and the last 512 prefill selections to warm it. Serving shares a pool across all requests. The simulation does not reproduce every eviction.
4. For each token, we take the union of the teacher's top 512 pages, the early proposal and the page that just closed, if any. We count each page once. The frozen teacher recomputes its 16 main attention heads over those tokens and the visible tail. We average head probabilities and sum them within each page. This gives proposed pages outside the teacher selection a measured target.
5. The early KL uses the pages in this union that were complete before the current token. The late KL uses the full union, including a newly completed page. Both losses include teacher choices even when the student missed them. Cache residency constrains the student's actual attention. For each KL we normalize the teacher probabilities over the eligible pages and weight the loss by their total attention mass. We skip the first early term if the previous real query is unavailable and average the two losses. Only the query rows receive these gradients.
6. In `mixer` the final teacher and student hidden states also pass through the same vocabulary projection. Forward KL from the teacher trains ten existing attention input mixers through the intervening decoder layers. Hard selection has no gradient. We use no target-token cross-entropy, loss on the number of reads or new inference head.

The prefix is common to both forward passes. This isolates access restrictions within each window. Deployment can also change earlier prefix states. The differentiable decoder uses BF16 operations on dequantized weights. Accuracy and throughput must be measured in the deployed engine.

## Data

The [training plan](../../results/adaptation/training/train.jsonl) contains 998 distinct training groups and 144,047,992 prefix tokens. Of 651,383 scored next-token positions, 660 predict a real end-of-turn marker. The plan includes 599 windows of 512 tokens and 399 of 1,024. In 220 windows the model sees at least 245,760 prefix tokens, including 50 with at least 900,000. We sample the cache share by task and length, from 585 to 7,782 pages per layer. These endpoints approximate a 1.25 GiB pool split across 56 requests and a 2.375 GiB pool split across eight.

| Source | Windows | Scored positions | End-of-turn targets |
| --- | ---: | ---: | ---: |
| Native continuations | 394 | 205,285 | 297 |
| Audited source continuations | 604 | 446,098 | 363 |

We reused 160 long-form Native generations and added one continuation at each of 352 assistant boundaries in training-only coding and search traces. Each new continuation used up to 6,144 tokens with a 26,214-page pool. The prior tool observations were fixed. No new tool or generated command ran during data collection.

We retained 152 long-form and 242 tool continuations. Of the tool attempts, 42 hit the cap, 48 were too short, 19 exceeded the duplicate threshold and one left too few tokens for a prefix convolution. The [decision log](../../results/adaptation/training/generations.jsonl) includes the rejected attempts. This screening checks completion and structure. It does not certify that generated actions were correct. Training positions use the frozen teacher distribution even when the text came from the student policy.

The other windows include verified reasoning, resolved code sessions, multi-turn search, chat, documents and question answering. Across both sources, 321 windows come from coding and 201 from search. We mask prompts, tool observations and trailing alignment tokens. A turn ending between page boundaries is padded after EOS. The masks apply to both losses. One math packet matching two LongBench question strings was excluded. All 1,072 available training code traces had different repositories and issue IDs from the 100 evaluated issues. Exact token matching found no complete match for the 734 BFCL user messages or 541 IFEval prompts in the audited source training packets. These checks cannot rule out paraphrases or overlap in pretraining.

## Reproduction

Use the [pinned environment and source manifest](../README.md), the unmodified model, 71 FP8 projections in `$WORK/linear.safetensors` and the [training dependencies](README.md). Generate `$WORK/trajectories.jsonl` with the [long-form command](README.md#collect-answers) or use the seven corresponding shards. The test-page library must be a mapped build. Keep the raw target detached.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
test -s "$WORK/test-pages.so"
RESULT=tools.jsonl GPU=0 bash runtime/run.sh env MFLASHKV_LIB_PATH=/work/test-pages.so \
  python3 -B -u training/joint/rollout.py --tool-turns \
  --manifest /work/audit/manifest.jsonl --inputs /work/candidates \
  --fp8-linear /work/linear.safetensors

GPU=cpu bash runtime/run.sh python3 -B training/joint/turns.py \
  --manifest /work/audit/manifest.jsonl --inputs /work/candidates \
  --rollouts /work/trajectories.jsonl --tools /work/tools.jsonl --out /work/turns
cmp "$WORK/turns/dev.jsonl" results/joint/training/dev.jsonl
cat "$WORK/turns/"{dev,train}.jsonl > "$WORK/turn-plan.jsonl"
GPU=0 bash runtime/run.sh python3 -B -u training/joint/prefix.py \
  --plan /work/turn-plan.jsonl --inputs /work/turns \
  --fp8-linear /work/linear.safetensors --out /work/turn-prefix
```

For parallel collection, pass `--stride 8` and a different `--start` from 0 to 7. Set a unique `RESULT` per shard. Give all filenames to `--tools`. Plan construction checks that each expected prompt appears once. Greedy generations can differ across kernels and machines. Compare prompt, output and training hashes before interpreting a rerun as identical.

The sequential example retains the snapshots, so allow about 1.6 TiB of scratch storage. Our run used three producers and two groups of six training GPUs. We held 24 development snapshots in memory and streamed six training windows at a time. Both trainers consumed the same snapshot before it was released. [Snapshot fingerprints](../../results/adaptation/training/teacher.jsonl) cover the files in each window.

```bash
config=(env CUDA_DEVICE_ORDER=PCI_BUS_ID
        PYTHONPATH=/work/fla:/bench/scripts:/bench/training:/bench/training/native
        python3 -B -u)
data=(--manifest /work/audit/manifest.jsonl --inputs /work/turns --capture /work/turn-prefix)
GPU=0,1,2,3,4,5 bash runtime/run.sh "${config[@]}" training/joint/check_gradients.py "${data[@]}"
for arm in index mixer; do
  GPU=0,1,2,3,4,5 bash runtime/run.sh "${config[@]}" training/joint/fit.py \
    "${data[@]}" --shared residual --objective "$arm" --out "/work/$arm"
done
```

The optional gradient check runs separately from the trainer. It compares the frozen pass to the unchanged decoder, checks a full-cache control and backpropagates each loss alone. We checked 585 and 7,782 slots at 1M and four additional training shapes, including a 1,024-token coding window. [Preflight results](../../results/adaptation/training/preflight.jsonl) include the peak GiB allocated by PyTorch on each card.

Each arm uses one AdamW update per window, FP32 optimizer states, BF16 model weights, no weight decay, a 16-step warm-up and cosine decay to 10% of peak. Peak rates are 8 × 10⁻⁶ for the query and 4 × 10⁻⁶ for the mixers. Each group is clipped separately to norm 1. We compare the final step. The logs count complete QK tensors passed to AdamW. The last 128 rows of each remain bitwise unchanged. Both exports contain all 20 tensors for the same loader, including the unchanged mixers in `index`. For the [evaluation commands](../../benchmarks/JOINT.md), take `stepN.safetensors` from each output directory. `N` is the line count of `$WORK/turns/train.jsonl`, which was 998 for this release. Rename it to `index.safetensors` or `mixer.safetensors` when copying to `$WORK`.
