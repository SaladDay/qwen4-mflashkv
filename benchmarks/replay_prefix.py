"""Hold the entire briefing batch fixed, then release just one row for greedy continuation."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import bench_fullcard_sglang as bench
from fluency import repetition
from prompt_batch import load_batch, sha
from text_generation import load


def replay_inputs(source, prompts, row, cut):
    """Keep only the chosen prefix. Finished background rows consume EOS padding."""
    cap = source["cap"]
    replay = np.full((cap - 1, len(prompts)), 248044, dtype="<i4")
    for i, (item, prompt) in enumerate(zip(source["rows"], prompts, strict=True)):
        data = np.asarray(item["output_ids"])
        if (item["sha256"] != prompt["sha256"] or data.shape != (item["tokens"],)
                or len(data) > cap or item["stopped"] != (len(data) < cap)
                or (len(data) and (data.dtype.kind not in "iu" or data.min() < 0 or data.max() >= 248320))
                or np.isin(data, [248044, 248046]).any()
                or sha(data.astype("<i4").tobytes()) != item["output_sha256"]):
            raise ValueError(f"Invalid recording for row {i}")
        if i == row and len(data) < cut:
            raise ValueError("The source answer ends before the cut")
        n = cut if i == row else min(len(data), cap - 1)
        replay[:n, i] = data[:n]
    return replay


@torch.inference_mode()
def run(a):
    source = json.loads(a.history.read_text())
    a.batch, a.context, a.max_new = source["wave"], source["context"], source["cap"]
    a.fraction, a.hbm_slots = source["fraction"], source["slots"]
    if a.chunk is None:
        a.chunk = source["chunk"]
    # Only the first wave starts with an empty worker and no prior completions.
    if not 1 <= a.batch <= source["batch"] == len(source["rows"]) or a.max_new > 4096:
        raise ValueError("Invalid briefing batch from complete.py --save-ids")
    source["rows"] = source["rows"][:a.batch]
    if not 0 <= a.row < a.batch or not 1 <= a.cut < a.max_new:
        raise ValueError("Invalid row or cut")
    prompts, rows = load_batch(a.inputs, a.batch, a.context)
    replay = replay_inputs(source, rows, a.row, a.cut)
    output = Path(os.environ["MFLASHKV_OUT_JSON"])
    if output.exists():
        raise FileExistsError(output)
    runner, _, ctrl = load(a, a.batch)
    # Prefill the original prompts only. Rebuild the recurrent state and GPU page
    # directory through the regular decode path, one recorded token at a time.
    _, batch, *_ = bench.prefill_batch(runner, ctrl, prompts, a.batch, a.context, a.chunk, a.max_new)
    feed = torch.tensor(replay, device="cuda", dtype=torch.long)
    losses, matches, continuation = [], [], []
    ctrl.reset_stats()
    for pos in range(1, a.max_new):
        prediction, logits = runner.decode(feed[pos - 1], batch)
        next_id = prediction.reshape(-1)[a.row]
        if pos < a.cut:
            label = feed[pos, a.row]
            losses.append(torch.nn.functional.cross_entropy(logits[a.row].float(), label))
            matches.append(next_id == label)
            continue
        token = next_id.item()
        if token in (248044, 248046):
            break
        continuation.append(token)
        if pos + 1 < a.max_new:
            feed[pos, a.row] = token
    bench.check_engine(ctrl.lib, ctrl.eng)
    backend = bench.page_store_metadata(ctrl)
    ctrl.close()
    result = dict(
        **backend, context=a.context, batch=a.batch, chunk=a.chunk, slots=a.hbm_slots, early_index=a.early_index,
        mode=a.mode, **bench.benchmark_weights(a), bonus=a.bonus,
        row=a.row, cut=a.cut, prompts=[r["sha256"] for r in rows],
        history_sha256=sha(replay.tobytes()), prefix_sha256=sha(replay[:a.cut, a.row].tobytes()),
        nll=torch.stack(losses).tolist() if losses else [], matched=torch.stack(matches).tolist() if matches else [],
        tokens=len(continuation), stopped=len(continuation) < a.max_new - a.cut,
        output_sha256=sha(np.asarray(continuation, dtype="<i4").tobytes()),
        **repetition(continuation, save_ids=a.save_ids),
    )
    with output.open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--row", type=int, default=2)
    p.add_argument("--cut", type=int, default=1800)
    p.add_argument("--mode", choices=("offload_m0_v2", "offload_m3_v2"), required=True)
    bench.add_index_args(p)
    p.add_argument("--chunk", type=int, help="Override the recorded prefill chunk")
    p.add_argument("--fp8-linear", required=True)
    p.add_argument("--save-ids", action="store_true")
    p.add_argument("--bonus", type=float, choices=(0, 0.075, 0.15), default=0.)
    args = p.parse_args()
    bench.check_index_args(p, args)
    if args.mode == "offload_m0_v2" and args.bonus:
        p.error("On-demand replay has no residency bonus")
    run(args)
