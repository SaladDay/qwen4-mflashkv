"""Screen the eight million-token held-out instructions for generation loops."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import bench_fullcard_sglang as bench
from prompt_batch import sha
from text_generation import generate, load


def repetition(ids, *, save_ids=False):
    """Find the first long exact cycle, including cycles that eventually end."""
    spans = [tuple(ids[i:i + 8]) for i in range(len(ids) - 7)]
    result = dict(duplicate=len(spans) - len(set(spans)), spans=len(spans), period=0, start=None)
    if save_ids:
        result["output_ids"] = ids
    for period in range(1, 33):
        run = period
        for i in range(period, len(ids)):
            run = run + 1 if ids[i] == ids[i - period] else period
            if run >= max(48, 4 * period):
                start = i + 1 - run
                if result["start"] is None or start < result["start"]:
                    result.update(start=start, period=period)
                break
    return result


def prompts(manifest, root):
    for item in map(json.loads, manifest.read_text().splitlines()):
        if item["split"] != "test" or item["task"] not in ("gov", "zh", "qa"):
            continue
        (n, end, role), = item["spans"]
        if n < 1_000_000:
            continue
        with np.load(root / (item["name"] + ".npz"), allow_pickle=False) as f:
            ids = f["tokens"]
        if sha(ids.tobytes()) != item["sha256"] or role != "asst/content" or not n < end <= len(ids):
            raise ValueError(item["name"])
        yield item["name"], ids[:n]


def decode(runner, ctrl, prompt, a):
    first, batch, *_ = bench.prefill_batch(runner, ctrl, [prompt.tolist()], 1, len(prompt), a.chunk, a.max_new)
    ctrl.reset_stats()
    tokens = torch.cat(generate(runner, batch, first, a.max_new)).tolist()
    stats = ctrl.get_stats()
    bench.check_engine(ctrl.lib, ctrl.eng)
    return tokens, stats["misses"]


@torch.inference_mode()
def main(a):
    tasks = list(prompts(a.manifest, a.inputs))
    a.context, a.chunk, a.batch = 1048576 - a.max_new, 8192, 1
    a.early_index, a.fraction, a.hbm_slots = None, 0.94, 77824
    if len(tasks) != 8 or any(len(ids) > a.context for _, ids in tasks):
        raise ValueError("Expected all eight test prompts")
    runner, _, ctrl = load(a, 1)
    weights = bench.benchmark_weights(a)
    with Path(os.environ["MFLASHKV_OUT_JSON"]).open("x") as out:
        for name, prompt in tasks:
            tokens, reads = decode(runner, ctrl, prompt, a)
            if tokens[-1] in (248044, 248046):
                tokens.pop()
            row = dict(name=name, length=len(prompt), sha256=sha(prompt.tobytes()), checkpoint=weights["adaptation_sha256"],
                       selector=weights.get("selector"),
                       mode=a.mode, bonus=a.bonus, reads=reads, generated=len(tokens),
                       output_sha256=sha(np.asarray(tokens, dtype="<i4").tobytes()),
                       **repetition(tokens, save_ids=a.save_ids))
            print("CHECK", name, len(prompt), len(tokens), row["period"], row["duplicate"], flush=True)
            print(json.dumps(row), file=out, flush=True)
    ctrl.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--mode", choices=("offload_m0_v2", "offload_m3_v2"), required=True)
    p.add_argument("--fp8-linear", required=True)
    p.add_argument("--adaptation")
    p.add_argument("--max-new", type=int, choices=(1024, 8192), default=1024)
    p.add_argument("--save-ids", action="store_true", help="Keep the generated tokens for private review")
    p.add_argument("--bonus", type=float, choices=(0, .075, .15), required=True)
    args = p.parse_args()
    if args.mode == "offload_m0_v2" and args.bonus:
        p.error("The on-demand control has no residency bonus")
    main(args)
