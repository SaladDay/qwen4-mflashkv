# Training for a fixed prefetch window

[Results](README.md) · [Training commands](../../training/joint/README.md) · [All training curves](training/curves.csv) · [Development PPL](development/pairs.csv)

We asked whether the model could learn to use the pages that arrive on time. The scheduler stays fixed throughout training and evaluation. It gets one read round, a three-layer lead and no second chance to fetch a missed page.

![Generate the prefix once, replay a differentiable continuation and train against vocabulary and prefetch targets](../../figures/joint/training.png)

Each step starts from an actual Qwen4 prefix. The training forward pass makes discrete page choices, keeps a per-request approximation of the GPU cache and evaluates attention on the resulting set. We backpropagate through the language model and use a separate loss on the early query. This trainable query can change what future tokens bring into memory. Page IDs themselves have no gradient.

We update the residual mixers at both boundaries of every decoder layer. A separate head can learn to issue the reads, or we can use Qwen4's own index query rows. The full independent variant trains 362.4M parameters. The shared version trains 349.3M parameters already present in Qwen4. Both keep expert, main attention and embedding weights fixed. The [training recipe](../../training/joint/README.md) describes quantization, teacher capture and the gradient paths.

The inner loop uses detached prefixes, teacher-forced tokens and equal cache shares. In the real system requests share one pool, KV histories reflect the trained model, and the model can generate its own next token. We check these differences in stages. First verify the training replay, then measure fresh prefill and next-token loss, and finally compare answers and throughput on the running system.

## What the backbone learned

We kept the earlier L−3 model and swapped its two sets of weights independently. Every run started from the first token of the same 16 development prompts at 128K. Four requests shared 196,608 KV slots. The reference used the original model and kept all KV on the GPU. All five runs used the same NVFP4 experts, 71 FP8 linear projections and 255 next-token targets per prompt.

![Changing the predictor cuts SSD traffic. Changing the backbone lowers perplexity.](../../figures/joint/ablation.png)

“Frozen” refers to the original, separately trained L−3 heads. “Trained” uses the specified part of the joint checkpoint at update 896. The bars show total reads across all four requests. The lines show 95% paired bootstrap intervals for relative PPL, resampling prompts. [Individual measurements](development/) · [Pairwise results](development/pairs.csv)

* **The heads reduced reads.** Replacing just the heads cut reads from 2.62 to 0.49 MiB per decode step. PPL rose from 5.254 to 5.347.
* **The backbone improved token prediction.** With the new heads fixed, replacing the original backbone reduced PPL from 5.347 to 5.049 at almost identical read volume. Fourteen of 16 prompts improved.
* **The read savings have a cost.** Keeping the new backbone but reverting to the earlier heads produced 4.972 PPL at 2.73 MiB per step. The new backbone with all KV on the GPU scored 4.978. Much of the language-model improvement is present with unrestricted KV access too.

These are selection measurements. They separate what changed in the checkpoint from what came from SSD, and do not establish task accuracy.

### Size and objective

The compact run updated normalization and injection gates. The expanded run also trained the input mixing matrices. They consumed the same 896 examples in the same order. The expanded model scored 5.049 PPL versus 5.151 at essentially the same read cost. At update 448 it scored 5.042 with 0.623 MiB per step. We kept update 896 for the lower read volume, 0.486 MiB per step.

| Training run | Trainable parameters | Long-window NLL | Cold pages | Core 32 recall |
|---|---:|---:|---:|---:|
| Compact | 26.9M | 1.4263 | 5.51 | 78.2% |
| Expanded | 362.4M | 1.4079 | 5.37 | 78.1% |
| Expanded, stop prefetch gradients at the head | 362.4M | 1.4113 | 5.57 | 78.3% |
| Expanded, detached relative scores | 362.4M | 1.3749 | 28.79 | 93.9% |

These [diagnostics](training/curves.csv) use the seven development prefixes of at least 245,760 tokens. Cold pages are averaged per sparse layer, request and token in the replay. Frozen teacher states provide the prefix. These counts cannot be converted directly to deployment throughput. The final ranking uses fresh, complete prefill.

Within each pair of training runs, both optimizers read the same teacher snapshots. Across pairs the first 64 training snapshots and all 24 development snapshots were reused. We regenerated the other 832 from the same token IDs. The new captures were numerically different. Across those 832 windows the mean teacher NLL moved by 0.00018, with a mean absolute difference of 0.0114. [Snapshot digests](training/recaptured.csv) · [Teacher comparison](training/teacher-effects.csv)

## Does Qwen4 need a separate predictor?

We tried asking each target layer to read its **own** index projection twice. Three layers early, it receives either the MoE input already computed at that point or the residual streams immediately before that MoE. In the second case the target uses its own attention mixer to turn four streams into one query input. Both variants leave the keys at their original layer.

![A target layer reads the residual streams at L−3 and at L](../../figures/joint/shared-index.png)

The earlier call uses only the query rows. We normalize and rotate the estimate at the current position, then average it with the previous token's already rotated index query. We fetch the missing pages among the top 512. At attention, Qwen4 computes its current index query and keys, then ranks the pages it can use. There is one read round. Low early recall can change which pages are available, even after the second ranking.

All variants keep the same three-layer lead. The independent model adds 23,592,960 parameters. The shared models add **zero** parameters and still perform extra computation. They run the target query projection early and the residual variant also runs the target mixer early. There are no extra key writes. The shared update changes 320 existing mixer tensors and the query rows of ten index projection tensors. We checked every key row byte for byte against the base.

### The same weights, two memory systems

We compared Qwen4 after fresh prefill in every arm. Each row uses one trained backbone. In the GPU-only column all pages are available to its index selector. The SSD column uses the L−3 constraint and the same model's actual query to rerank. Four requests share a 768 MiB KV pool. Both columns cover the same 4,080 targets in 16 held-out documents. Results are [paired by document](development/contrasts.csv). The original GPU-only PPL before training is 5.199.

| Model | GPU-only PPL | SSD PPL | Paired change [95% CI] | MiB/step |
| --- | ---: | ---: | ---: | ---: |
| Independent heads | 4.978 | 5.049 | +1.44% [+0.20, +3.14] | 0.486 |
| Independent heads, relative scores | 5.046 | 5.050 | +0.08% [−1.20, +1.14] | 2.817 |
| Native Q on the MoE input | 4.944 | 5.133 | +3.82% [+0.60, +8.10] | 0.265 |
| Native Q on the early residual | 5.037 | 5.082 | +0.89% [−0.66, +2.78] | 0.401 |
| Early residual, longer training | 4.912 | 5.061 | +3.05% [+0.29, +6.39] | 0.138 |
| Aligned, first pass with relative scores | 5.040 | 5.015 | −0.50% [−1.14, +0.04] | 2.765 |

![Development perplexity and SSD reads across training steps](../../figures/joint/shared-curve.png)

The chart covers the first pass only. These are **development** curves. Step zero starts the independent heads at the earlier frozen-backbone checkpoint and both shared models at Qwen4's original weights. The gray line is the original GPU-only model. Each point uses the whole input. Reads count all four requests per decode step.

The MoE input looked promising at 224 updates. By 896 it used the fewest reads, but its PPL went from 4.944 to 5.133 under the storage constraint. The early residual cost 0.136 MiB more per step and narrowed that gap to 0.045 PPL. It used 17.5% less read traffic than the jointly trained independent heads. We continued training from this residual checkpoint.

## Does a longer training window help?

The first pass used 112 packets from each of eight sources. The second pass started with the shared residual model and used disjoint source IDs. We refreshed the stored prefixes and next-token targets with that model’s unrestricted sparse index, increased the maximum differentiable window to 1,024 tokens and put more weight on the observed next token. We kept teacher forcing in both passes.

| Training data | First pass | Continuation |
| --- | ---: | ---: |
| New training packets | 896 | 1,792 |
| Tokens in detached prefixes | 119,551,928 | 89,387,180 |
| Prefixes ≥ 245,760 tokens | 164 | 67 |
| Prefixes ≥ 900,000 tokens | 41 | 13 |
| Positions with gradients | 229,376 | 1,116,672 |
| Supervised next-token targets | 229,376 | 1,074,872 |
| Longest window | 256 | 1,024 |

These counts distinguish **long histories** from **long gradients**. The longest first-pass prefix was 1,045,756 tokens. Gradients never crossed the prefix boundary. In the second pass, 300 windows reached 1,024 positions. The available longer answer spans skewed the mix toward government reports, coding and reasoning. Fewer packets had very long prefixes. This comparison changes the training distribution, loss and teacher together. It cannot isolate the effect of window size.

We used the same seven long development snapshots to track both passes. These use original-model prefixes. The final checkpoint was also tested with its own freshly computed KV.

| Additional updates | Next-token loss | Cold pages | History mass | Top 32 recall |
| --- | ---: | ---: | ---: | ---: |
| First pass | 1.3964 | 6.45 | 68.7% | 76.8% |
| 448 | 1.4114 | 4.50 | 63.1% | 70.5% |
| 896 | 1.4315 | 3.73 | 60.2% | 67.4% |
| 1344 | 1.4429 | 3.44 | 59.2% | 66.3% |
| 1792 | 1.4434 | 3.36 | 58.8% | 65.8% |

After the second pass, the model's 128K development PPL improved from 5.037 to 4.912 with unrestricted GPU KV. On SSD the improvement was smaller, from 5.082 to 5.061. The storage constraint now cost 3.05% relative to the same weights in GPU memory. This is visible even though the deployed PPL remained below the original 5.199.

We advanced the second pass. Its read volume fell another 65.7%, to 0.138 MiB per four-request step. Its PPL was 0.24% above the independent joint run, with a 95% paired interval of −2.64% to +3.87%. We kept both independent entrants for the task comparison. The reduced attention overlap with the original model is a reason to test downstream behavior, and was never a target for selecting the final weights.

[First pass](training/train.jsonl) · [Second pass](training/continuations.jsonl) · [Optimizer steps](training/refreshed-train.jsonl) · [Snapshot digests](training/refreshed-states.csv) · [Training recipe](../../training/joint/README.md#train-on-longer-continuations)

## Can we avoid training the shared index to favor cache hits?

The initial results exposed a failure at 1M. Shared reduced reads and perplexity yet repeated long spans when generating its own tokens. Removing the residency bonus improved some examples. We also ran one new training experiment, **Aligned**. This comparison is exploratory. We kept the three original checkpoints and their task evaluations unchanged.

We reused the 896 first-pass examples, the 256-token window, the early residual and the optimizer. The auxiliary loss now rewards agreement on **relative page scores** instead of directly penalizing unnecessary reads. Its gradient stops at the input to the shared query projection, after residual mixing. The language loss still trains the mixers in every layer. The query rows are shared by both calls. Aligned adds no parameters and requires no new scheduling logic.

We took the final checkpoint at update 896. Aligned and the first-pass residual model use the same training length. Comparing Aligned to Shared also changes the length and amount of training.

We evaluated the four checkpoints on the same 16 development prompts with a separate RTX 5090 and a [mapped host page store](../../benchmarks/JOINT.md#check-repetition-on-other-long-prompts). All four used batches of four, 196,608 GPU slots, +0.15 and the same 255 forced steps per prompt. We report the mean number of missing pages per batch step and give the physical NVMe PPL where available. The paired reference is the original model with unrestricted KV in GPU memory. Each interval resamples the 16 prompts. Different runs can give slightly different losses even with the same inputs.

| 128K development | Mapped PPL | Δ vs Original, % | Aligned vs row, % | Misses/step | NVMe PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared | 5.0557 | −2.76 [−7.65, +2.88] | −1.01 [−5.30, +2.80] | 35.2 | 5.0612 |
| Shared, first pass | 5.1062 | −1.79 [−4.46, +0.90] | −1.99 [−3.82, −0.18] | 102.9 | 5.0817 |
| Relative | 5.0402 | −3.06 [−4.56, −1.66] | −0.70 [−1.69, +0.28] | 721.5 | 5.0501 |
| Aligned | 5.0048 | −3.74 [−5.53, −2.01] | — | 711.0 | 5.0146 |

[Per-prompt losses](storage/mapped-loss.csv) · [Checkpoint comparison](storage/mapped-development.csv)

With physical NVMe on these 16 prompts, PPL changed by **−1.32% [−3.40, +0.52]** against the first-pass residual model and by **−0.70% [−1.43, −0.10]** against the independent Relative model. They all saw the same first pass. Aligned read 2.765 MiB per step, versus 0.401 for the first-pass residual and 2.817 for Relative.

[Training command](../../training/joint/README.md#train-the-aligned-follow-up) · [Development curves](training/aligned-curves.csv) · [Paired estimates](development/contrasts.csv) · [Generation and quality checks](READS.md)
