# Does training help with the same early reads?

We fixed this protocol before the first optimizer update. The experiment starts from [v0.2.0](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.2.0). All arms use the same Qwen4-35B-A3B checkpoint, FP8 projections and quantized KV representation. Only the weights listed below and the timing of the reads can change.

| Arm | Read decision | Trainable tensors in this comparison |
| --- | --- | --- |
| Original | Current layer, on demand | None |
| Native | Three layers early | None |
| Distill | Three layers early | Released 145-window query and mixer updates |
| Index | Three layers early | Ten existing index query projections |
| Index + Mixer | Three layers early | Same queries and ten existing attention input mixers |

The four early arms use the previous real query, the same +0.15 residency bonus and the current layer's final ranking over available pages. No method makes a second read. Compare Native with Original to measure scheduling. Compare the three fitted arms with Native to measure the contribution of training. Index + Mixer versus Index tests the value of adapting the backbone under the new objective.

## Training decision

Both new arms start from the base weights and consume the same shuffled windows once. We use only the final update and do not select checkpoints on test scores. No evaluation trajectory, patch or tool answer is used for learning. Teacher and student start with identical frozen prefix states. Only the student is restricted by the cache. Both run the continuation with the same arithmetic. The auxiliary loss uses the detached main attention of the unrestricted teacher, measured over the union of its selected pages and the early proposal. Index + Mixer also distills the teacher's next-token distribution through all 40 layers. Gradients into the two parameter groups are separate.

Three pre-training reviews with Carbon High changed the design.

1. The first proposal assigned zero probability to pages outside the teacher selection and expected fewer reads. The least weighted 400 of 512 pages still accounted for 30% of conditional prefix attention on the four longest development examples. A reduction in reads is a hypothesis.
2. We tested the unobserved pages directly. On those four examples, pages unique to the forecast took 9.4% of attention after pooling both lists and rescoring eligible history. We therefore measure their probability. With teacher pages held fixed, the serving and training paths still differed by 0.0166 nats per token across all 24 windows. A frozen full-history pass in the training backend gives a better controlled target.
3. The last review separated query and mixer clipping, included the just-completed page for late ranking and masked missing previous queries and post-EOS padding. Before any update we check causal visibility, frozen key rows, gradient separation and a full-history control.

## Decision rule

- Check the held-out million-token answers through natural termination or the published token cap. Inspect repeated spans and non-terminating runs. A new pattern of severe loops rules out promotion. Count isolated truncations separately.
- Compare the same SWE-bench Verified 100 issues and BFCL 200 multi-turn episodes with the released settings. Report the paired gains and losses, missing patches, tool failures and repetitions. An extra solved issue in one run is insufficient evidence of an improvement.
- Use paired long-context likelihood and question answering to check for losses that short prompts miss. Report small denominators and uncertain differences. A better auxiliary loss alone cannot qualify a model.
- Time physical reads with exclusive access to the test SSD and otherwise idle GPUs. Prioritize 32 × 256K and 8 × 1M, then check capacity and short-input throughput on the finalist. Recheck a material regression before accepting it. The host-backed quality runs carry no SSD throughput claims.
- Promote a trained variant only with a useful net improvement over Native, stable generation and comparable capacity and speed. If the two training variants are close, prefer fewer updated weights. If neither makes a convincing case, retain Native and archive the trained variants. No follow-up tuning on the test results.
