"""Generate training trajectories with unmodified Qwen4 and the deployed prefetch policy."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import bench_fullcard_sglang as bench
from examples import rollout_prompts, tool_prompts
from fluency import decode, repetition
from prompt_batch import sha
from text_generation import load


@torch.inference_mode()
def run(a):
    if not hasattr(bench.load_mflash_cg_lib(), "mflash_cg_test_pages"):
        raise RuntimeError("Trajectory capture requires the mapped test-page library")
    prompts = tool_prompts if a.tool_turns else rollout_prompts
    rows = prompts(a.manifest)[a.start:a.stop:a.stride]
    if not rows or a.start < 0 or a.stride < 1:
        raise ValueError("Invalid range")
    length, a.max_new, a.hbm_slots = (131072, 6144, 26214) if a.tool_turns else (1048576, 8192, 77824)
    a.chunk, a.batch = 8192, 1
    a.context, a.early_index, a.fraction = length - a.max_new, None, .94
    a.mode, a.bonus, a.adaptation = "offload_m3_v2", .15, None
    os.environ["MFLASHKV_ADAPTER_PATH"] = "native:residual"
    runner, _, ctrl = load(a, 1)
    with Path(os.environ["MFLASHKV_OUT_JSON"]).open("x") as out:
        for item in rows:
            with np.load(a.inputs / (item["name"] + ".npz"), allow_pickle=False) as src:
                tokens = src["tokens"]
            if sha(tokens.tobytes()) != item["sha256"]:
                raise ValueError("Mismatched training input")
            prompt = tokens[:item.get("prompt", item["spans"][0][0])]
            ids, reads = decode(runner, ctrl, prompt, a)
            stop = ids.pop() if ids[-1] in (248044, 248046) else None
            row = dict(name=item["name"], length=len(prompt), sha256=sha(prompt.tobytes()),
                       stop=stop, reads=reads, output_sha256=sha(np.asarray(ids, dtype="<i4").tobytes()),
                       **repetition(ids, save_ids=True))
            print(json.dumps(row), file=out, flush=True)
            print("ROLLOUT", item["name"], len(prompt), len(ids), stop, row["period"], row["duplicate"], flush=True)
    ctrl.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--fp8-linear", required=True)
    p.add_argument("--tool-turns", action="store_true")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--stride", type=int, default=1)
    run(p.parse_args())
