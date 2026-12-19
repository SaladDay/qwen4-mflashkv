"""Run the identical ordered workload in as many GPU-only batches as necessary."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import bench_fullcard_sglang as bench
from prompt_batch import check_output, load_batch, sha


@torch.inference_mode()
def run(args):
    n, bs, width = args.context, args.batch, args.wave
    if not 0 < width <= bs:
        raise ValueError("Invalid batch width")
    prompts, records = load_batch(args.inputs, bs, n)
    args.mode, args.matrix, args.host_input, args.ssd_ngram = "hbm", True, True, False
    sizes = sorted({1, width, (bs-1) % width + 1})
    runner, *_ = bench.load_runner(args, args.fraction, None, width, min(1048576, n+1024), sizes)
    tr = runner.torch_runner
    if set(sizes) - set(tr.decode_cuda_graph_runner.capture_bs) or width * (n+320) > tr.max_total_num_tokens:
        raise ValueError(f"Uncaptured or infeasible batch at {tr.max_total_num_tokens} tokens")
    cells = []
    for start in range(0, bs, width):
        part = prompts[start:start+width]
        torch.cuda.synchronize()
        before = time.perf_counter()
        cell, = bench.merge_and_decode_sweep(runner, None, part, [len(part)], n, args.chunk, "HBM",
                                              max_new=256, warmup=6, steps=245, record=True)
        torch.cuda.synchronize()
        cell["batch_wall_s"] = time.perf_counter() - before
        if cell["status"] != "OK":
            raise RuntimeError(str(cell))
        cell["cold_step_ms"] = cell.pop("cold_6step_ms")
        cell["input_sha256"] = sha(np.asarray(part, dtype="<i4").tobytes())
        cell["chunk_size"] = args.chunk
        check_output(cell, records[start:start+width])
        cells.append(cell)
    info = dict(mode="hbm", max_total_num_tokens=tr.max_total_num_tokens, wave=width,
                fp8_linear=bool(args.fp8_linear), mem_fraction_static=args.fraction,
                **bench.benchmark_weights(args))
    with open(os.environ["MFLASHKV_OUT_JSON"], "x") as f:
        json.dump(dict(cells=cells, info=info, complete=True), f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--wave", type=int, required=True)
    p.add_argument("--fraction", type=float, default=.932)
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--fp8-linear")
    p.add_argument("--adaptation")
    p.set_defaults(early_index=None)
    run(p.parse_args())
