"""Matched greedy LongBench v2 generation on the same single-card storage stack."""

import argparse
import json
import os
from pathlib import Path
import re

import numpy as np
from prompt_batch import chat_frame, sha


def prepare(folder, model):
    from transformers import AutoTokenizer

    raw = (folder / "data.json").read_bytes()
    template = (folder / "0shot.txt").read_bytes()
    if (
        sha(raw) != "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
        or sha(template) != "68a162252bc9ff71d5d7abca3d69bb31aac3c35f832d657a2866f2018b8a6950"
    ):
        raise ValueError("Use the pinned data and prompt")
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    frame, tail = chat_frame(tok, "")
    newline = tok.encode("\n", add_special_tokens=False, allow_special_tokens=False)
    if len(newline) != 1:
        raise ValueError("Expected one separator token")
    rows = json.loads(raw)
    prepared = []
    out = folder / "inputs"
    out.mkdir()
    for i, case in enumerate(rows):
        prompt = (
            template.decode().replace("$DOC$", case["context"].strip()).replace("$Q$", case["question"].strip())
        )
        for c in "ABCD":
            prompt = prompt.replace("$C_" + c + "$", case["choice_" + c].strip())
        body = tok.encode(prompt, add_special_tokens=False, allow_special_tokens=False)
        limit = 1048064 - len(frame) - len(tail)
        trim = max(0, len(body) - limit)
        if trim:
            body = body[: limit // 2] + body[-(limit - limit // 2) :]
        pad = (-(len(frame) + len(body) + len(tail))) % 4
        ids = np.asarray(frame + body + newline * pad + tail, dtype="<i4")
        if not 2048 <= len(ids) <= 1048064 or len(ids) % 4:
            raise ValueError(case["_id"])
        np.save(out / f"{i}.npy", ids, allow_pickle=False)
        digest = sha(ids.tobytes())
        prepared.append(
            dict(
                index=i,
                example=case["_id"],
                domain=case["domain"],
                subset=case["length"],
                length=len(ids),
                trim=trim,
                alignment=pad,
                sha256=digest,
            )
        )
        if i % 25 == 0:
            print("PREPARED", i, len(ids), trim, flush=True)
    (out / "rows.json").write_text(json.dumps(prepared))
    (folder / "label.json").write_text(json.dumps({r["_id"]: r["answer"] for r in rows}))
    print("READY", len(rows), sum(r["length"] for r in prepared), sum(bool(r["trim"]) for r in prepared))


def extract(response):
    match = re.search(r"The correct answer is \(([A-D])\)", response.replace("*", ""))
    if not match:
        match = re.search(r"The correct answer is ([A-D])", response.replace("*", ""))
    return match.group(1) if match else None


def run(a):
    import torch
    import bench_fullcard_sglang as bench
    from text_generation import generate, load

    inp = a.folder / "inputs"
    cases = json.loads((inp / "rows.json").read_text())
    if len(cases) != 503 or len({r["example"] for r in cases}) != 503:
        raise ValueError("Incomplete test set")
    # Put the longest example first so that memory failures surface immediately.
    cases = sorted(cases, key=lambda r: -r["length"])
    limit = max(r["length"] for r in cases)
    path = Path(os.environ["MFLASHKV_OUT_JSON"])
    cap = 128
    # Reserve the same token pool as the 256-token reference run. Stop at 128.
    a.batch, a.context, a.chunk, a.max_new = 1, limit, 8192, 256
    a.early_index, a.fraction = None, 0.94
    runner, tok, ctrl = load(a, 1)
    weights = bench.benchmark_weights(a)
    selector = weights.get("selector")
    # Preserve the scoring format for unmodified Native and Frozen controls.
    native = selector if selector and selector.startswith("native:") else None
    digest = weights["adaptation_sha256"] or (None if native else selector)
    with path.open("x") as f, torch.inference_mode():
        for row in cases[a.start : a.stop]:
            n = row["length"]
            x = np.load(inp / f"{row['index']}.npy", allow_pickle=False)
            if (
                x.dtype != np.dtype("<i4")
                or x.shape != (n,)
                or sha(x.tobytes()) != row["sha256"]
                or n % 4
                or n < 2048
                or n > 1048064
            ):
                raise ValueError(row["example"])
            ids, batch, *_ = bench.prefill_batch(runner, ctrl, [x.tolist()], 1, n, a.chunk, cap)
            ctrl.reset_stats()
            answer = torch.cat(generate(runner, batch, ids, cap)).cpu().numpy().astype("<i4")
            end = next((i for i, t in enumerate(answer) if t in (248044, 248046)), len(answer))
            choice = extract(tok.decode(answer[:end].tolist(), skip_special_tokens=True))
            stats = ctrl.get_stats()
            result = dict(
                **row,
                mode=a.mode,
                bonus=a.bonus,
                adaptation_sha256=digest,
                native=native if not digest else None,
                selector=selector,
                hbm_slots=a.hbm_slots,
                tokens=end,
                stopped=end < len(answer),
                output_sha256=sha(answer[:end].tobytes()),
                prediction=choice,
                reads=stats["misses"],
            )
            print(json.dumps(result, allow_nan=False), file=f, flush=True)
            print("ANSWER", row["index"], n, end, choice is not None, flush=True)
    ctrl.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--model", default="/model")
    p.add_argument("--mode", choices=("offload_m0_v2", "offload_m3_v2"))
    p.add_argument("--fp8-linear")
    p.add_argument("--adaptation")
    p.add_argument("--bonus", type=float, choices=(0, 0.075, 0.15), default=0.0)
    p.add_argument("--hbm-slots", type=int, default=917504)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=503)
    args = p.parse_args()
    if args.prepare:
        prepare(args.folder, args.model)
    else:
        if not args.mode or not args.fp8_linear or not 0 <= args.start < args.stop <= 503:
            p.error("Supply a mode, FP8 projections and a valid test range")
        if args.mode == "offload_m0_v2" and (args.adaptation or args.bonus):
            p.error("The reference uses the unmodified model and unadjusted scores")
        run(args)
