"""Adapt existing mixture gains end-to-end under the hard early page decisions."""

import argparse
import json
import math
import random
import time
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from backbone import TextModel
from torch.nn import functional as F

SEED = 81431


def pick(path, split, count, size):
    by_task = defaultdict(list)
    for r in map(json.loads, path.read_text().splitlines()):
        if r["split"] == split and r["unpadded"] > size:
            by_task[r["task"]].append(r)
    rng = random.Random(SEED)
    rows = []
    for task in sorted(by_task):
        rows += rng.sample(by_task[task], count)
    rng.shuffle(rows)
    return rows


def example(inputs, row, n):
    with np.load(inputs / (row["name"] + ".npz"), allow_pickle=False) as f:
        tokens = f["tokens"]
    if sha256(tokens.tobytes()).hexdigest() != row["sha256"]:
        raise ValueError("Unexpected training input")
    # Use the unbroken beginning of each packet, no padding or fabricated prefix.
    rng = random.Random(SEED + int(row["sha256"][:12], 16))
    pos = torch.tensor(sorted(rng.sample(range(2048, n), 384)))
    ids = torch.tensor(tokens[: n + 1], dtype=torch.long)
    return ids[:n][None], pos, ids[pos + 1]


def losses(teacher, student, y):
    target = y.to(teacher.device)
    kl = F.kl_div(student.log_softmax(1), teacher.softmax(1), reduction="batchmean")
    nll = F.cross_entropy(student, target)
    ref = F.cross_entropy(teacher, target)
    return kl, nll, ref


@torch.no_grad()
def validate(model, inputs, rows, size, step):
    saved = {k: p.data for k, p in model.trainable.items()}
    scores = []
    try:
        for p in model.trainable.values():
            p.data = p.bfloat16()
        for row in rows:
            x, pos, y = example(inputs, row, size)
            ref = model.teacher(x, pos)
            hyp = model(x, pos, early=True)
            kl, nll, baseline = losses(ref, hyp, y)
            stats = dict(packet=row["name"], step=step, kl=float(kl), nll=float(nll), base=float(baseline))
            print("DEV", json.dumps(stats, allow_nan=False))
            scores.append(stats)
    finally:
        for k, p in model.trainable.items():
            p.data = saved[k]
    print(
        "METRICS",
        step,
        json.dumps({k: mean(r[k] for r in scores) for k in ("kl", "nll", "base")}, allow_nan=False),
    )


def run(args):
    torch.set_num_threads(5)
    torch.manual_seed(SEED)
    train = pick(args.manifest, "train", args.per_task, args.size)
    val = pick(args.manifest, "dev", 3, args.size)
    if len(train) != 7 * args.per_task or len(val) != 21:
        raise ValueError("Expected seven tasks with complete 8K training and validation windows")
    args.out.mkdir()
    print("DATA", len(train), len(val), args.size, sha256(args.manifest.read_bytes()).hexdigest())
    model = TextModel(args.model, torch.cuda.device_count() - 1)
    groups = defaultdict(list)
    for p in model.trainable.values():
        groups[p.device].append(p)
    opt = torch.optim.AdamW(
        [{"params": ps} for ps in groups.values()], lr=args.lr, weight_decay=0.0, fused=True
    )
    print("PARAMETERS", sum(p.numel() for p in model.trainable.values()))
    validate(model, args.inputs, val, args.size, 0)
    start = time.monotonic()
    for i, r in enumerate(train, 1):
        opt.zero_grad(set_to_none=True)
        x, pos, y = example(args.inputs, r, args.size)
        teacher = model.teacher(x, pos)
        student = model(x, pos, early=True)
        kl, ce, ref = losses(teacher, student, y)
        (kl + 0.25 * ce).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.trainable.values(), 1.0, error_if_nonfinite=True)
        lr = args.lr * min(i / 8, 1.0) * (0.55 + 0.45 * math.cos(math.pi * i / len(train)))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        rec = dict(
            step=i,
            packet=r["name"],
            lr=lr,
            kl=float(kl.detach()),
            nll=float(ce.detach()),
            base=float(ref),
            grad=float(norm),
            sec=round(time.monotonic() - start, 2),
        )
        print("TRAIN", json.dumps(rec, allow_nan=False))
        del teacher, student, ce, kl, ref
        if i % 35 == 0 or i == len(train):
            model.export(args.out / f"step{i}.safetensors")
    validate(model, args.inputs, val, args.size, len(train))
    print("DISTILLED", len(train))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("/model"))
    for key in ("manifest", "inputs", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--per-task", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.00025)
    p.set_defaults(size=8192)
    args = p.parse_args()
    if args.per_task < 1 or not 0 < args.lr < 1:
        p.error("Expected a positive example count and learning rate below one")
    run(args)
