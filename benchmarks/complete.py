"""Finish complete answers for the same ordered requests on one card."""

import argparse
import gzip
import json
import math
import os
import struct
import time
from pathlib import Path

import bench_fullcard_sglang as bench
import torch
from fluency import repetition
from prompt_batch import load_batch, sha
from text_generation import generate, load


def read_trace(path, count, capacity):
    """Read one exact, variable-length model input per session. Keep token IDs private."""
    prompts, rows = [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            ids = item["ids"]
            if (len(ids) != item["input"] or not 0 < len(ids) <= capacity
                    or any(type(t) is not int or not 0 <= t < 248320 for t in ids)):
                raise ValueError("Invalid trace input")
            digest = sha(struct.pack(f"<{len(ids)}I", *ids))
            if digest != item["sha256"]:
                raise ValueError("Trace checksum mismatch")
            prompts.append(ids)
            rows.append(dict(doc_id=item["task"], call=item["call"], input=len(ids), sha256=digest))
    if (len(rows) != count or len({r["doc_id"] for r in rows}) != count
            or len({r["sha256"] for r in rows}) != count):
        raise ValueError("Expected one distinct prompt per session")
    return prompts, rows


@torch.inference_mode()
def run(args):
    n, bs, cap = args.context, args.batch, args.max_new
    width = args.wave or bs
    read = read_trace if args.inputs.is_file() else load_batch
    prompts, rows = read(args.inputs, bs, n)
    output = Path(os.environ["MFLASHKV_OUT_JSON"])
    if output.exists():
        raise FileExistsError(output)

    runner, _, ctrl = load(args, width)
    waves, responses = [], []
    torch.cuda.synchronize()
    started = time.perf_counter()
    for start in range(0, bs, width):
        part = prompts[start : start + width]
        batch_rows = rows[start : start + width]
        before = time.perf_counter()
        ids, batch, prefill, setup = bench.prefill_batch(runner, ctrl, part, len(part), n, args.chunk, cap)
        if ctrl:
            ctrl.reset_stats()
        torch.cuda.synchronize()
        decode_start = time.perf_counter()
        tokens = generate(runner, batch, ids, cap)
        torch.cuda.synchronize()
        after = time.perf_counter()
        outputs = torch.stack(tokens, 1).cpu().numpy().astype("<i4")
        for r, seq in zip(batch_rows, outputs, strict=True):
            end = next((i for i, t in enumerate(seq) if t in (248044, 248046)), len(seq))
            r.update(tokens=end, stopped=end < len(seq), output_sha256=sha(seq[:end].tobytes()))
            responses.append(seq[:end])
        record = dict(
            start=start,
            batch=len(part),
            steps=len(tokens),
            wall_s=after - before,
            decode_s=after - decode_start,
            prefill_s=prefill,
            setup_s=setup,
            stats=ctrl.get_stats() if ctrl else {},
        )
        waves.append(record)
        print("COMPLETED", start, len(part), len(tokens), round(after - before, 3), flush=True)
    wall = time.perf_counter() - started
    if ctrl:
        bench.check_engine(ctrl.lib, ctrl.eng)
        ctrl.close()
    for row, ids in zip(rows, responses, strict=True):
        row.update(repetition(ids.tolist(), save_ids=args.save_ids))
    result = dict(
        mode=args.mode,
        context=n,
        batch=bs,
        wave=width,
        cap=cap,
        chunk=args.chunk,
        fraction=args.fraction,
        early_index=args.early_index,
        **bench.benchmark_weights(args),
        slots=args.hbm_slots if ctrl is not None else 0,
        bonus=args.bonus if ctrl is not None else 0.0,
        allocator=runner.torch_runner.max_total_num_tokens,
        fp8_linear=bool(args.fp8_linear),
        wall_s=wall,
        waves=waves,
        rows=rows,
        **bench.page_store_metadata(ctrl),
    )
    with output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("WALL", wall, "TOKENS", sum(r["tokens"] for r in rows), "STOPPED", sum(r["stopped"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("hbm", "offload_native", "offload_m0_v2", "offload_m3_v2"), required=True)
    p.add_argument("--inputs", type=Path, required=True, help="Prompt directory or a gzipped JSONL session trace")
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--wave", type=int)
    p.add_argument("--fraction", type=float, default=0.94)
    p.add_argument("--fp8-linear", required=True)
    p.add_argument("--max-new", type=int, default=2048)
    p.add_argument("--save-ids", action="store_true", help="Keep the generated tokens for private review")
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--hbm-slots", type=int, default=917504)
    p.add_argument("--bonus", type=float, default=0.0)
    p.add_argument("--early-index", type=int, choices=(0, 1, 2), help="Layers ahead of QSA (0 keeps the index at attention)")
    p.add_argument("--adaptation")
    args = p.parse_args()
    bench.check_index_args(p, args)
    if not math.isfinite(args.bonus) or args.bonus < 0:
        p.error("Expected a finite, nonnegative residency bonus")
    if args.mode == "offload_m0_v2" and args.bonus:
        p.error("The on-demand control has no residency bonus")
    run(args)
