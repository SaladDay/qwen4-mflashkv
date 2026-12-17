"""Fit one independent prefetch head to a frozen Qwen4 teacher."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from lookahead import Lookahead
from measure import FP8, metrics, query, rotate, select


def load(rows, folder, layer):
    # Memory-map one layer, keeping the compressed keys once per prompt.
    data = []
    for r in rows:
        directory = folder / r["name"]
        if json.loads((directory / "record.json").read_text()) != r:
            raise ValueError(f"Stale capture: {directory}")
        x = load_file(directory / f"{layer}.safetensors")
        if len(x["pos"]) != r["sampled"] or len(x["keys"]) != r["length"] // 4:
            raise ValueError(f"Incomplete capture: {directory}")
        data.append(x)
    return data


def batches(data, batch_size, shuffle):
    order = list(range(len(data)))
    if shuffle:
        random.shuffle(order)
    for i in order:
        d = {k: x.cuda(non_blocking=True) for k, x in data[i].items() if k not in ("base", "lag")}
        keys, gain = d.pop("keys"), d.pop("gain")
        d["pages"] = d["pages"].int()
        n = len(d["pos"])
        ids = torch.randperm(n, device="cuda") if shuffle else torch.arange(n, device="cuda")
        for ix in ids.split(batch_size):
            yield dict(gain=gain, keys=keys, **{k: v.index_select(0, ix) for k, v in d.items()})


@torch.no_grad()
def initialize(head, data):
    # Invert text RoPE and the learned RMS gain. Only the per-head direction
    # is identifiable, so the target has unit RMS before the output norm.
    gram = torch.zeros(2048, 2048, device="cuda")
    cross = torch.zeros(2048, 512, device="cuda")
    count = 0
    gain = data[0]["gain"].cuda()
    # A zero GemmaRMSNorm gain hides that coordinate (layer 11).
    inverse_gain = torch.where(gain != 0, gain.reciprocal(), 0.)
    for d in data:
        take = torch.randperm(len(d["pos"]))[:64]
        x = F.rms_norm(d["h"][take].cuda().float(), (2048,), eps=1e-6)
        target = d["q"][take].cuda().view(FP8).float()
        y = rotate(target, d["rope"][take].cuda(), inverse=True) * inverse_gain
        y = F.rms_norm(y, (128,), eps=1e-6).flatten(1)
        gram.addmm_(x.T, x)
        cross.addmm_(x.T, y)
        count += len(x)
    gram.diagonal().add_(.02 * count)
    head.proj.weight[:512].copy_(torch.linalg.solve(gram, cross).T)
    head.up.weight.zero_()


def objective(q, batch):
    teacher = batch["q"].view(FP8).float()
    keys = batch["keys"]
    lengths = batch["pos"] // 4
    hard = select(q, keys, lengths)
    # Compare each teacher page and the predictor's hard negatives. Exclude
    # the possibly just-completed page, which does not exist yet at L-3.
    pages = torch.cat([batch["pages"], hard], dim=1)
    delta = alignment(q, teacher, keys, pages, lengths, batch["mass"])
    return 1 - F.cosine_similarity(q, teacher, dim=-1).mean() + delta


def alignment(q, teacher, keys, pages, lengths, mass):
    """Match relative scores on teacher pages and the actual predicted candidates."""
    valid = pages < lengths[:, None]
    k = keys[pages.masked_fill(~valid, 0)].view(FP8).float()
    return relative_scores(q, teacher, k, valid, mass)


def relative_scores(q, teacher, k, valid, mass):
    """Compare scores on 512 reference pages and 512 candidates per query."""
    rounded = q + (q.to(FP8).float() - q).detach()
    qs = torch.cat([rounded, teacher], dim=1)
    logits = torch.bmm(qs, k.transpose(1, 2))
    scores = logits.view(len(q), 2, 4, -1).relu().sum(2) / math.sqrt(128)
    delta = scores[:, 0] - scores[:, 1]
    # A per-query shift cannot change a ranking.
    uniform = valid.float() / valid.sum(1, keepdim=True)
    delta = delta - (uniform * delta).sum(1, keepdim=True)
    mass = F.pad(mass.float(), (0, 512)) * valid
    weights = .5 * (uniform + F.normalize(mass, p=1, dim=1))
    rank = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none")
    return .5 * (weights * rank).sum(1).mean()


@torch.no_grad()
def validate(head, data, batch_size):
    aggregates = []
    for d in batches(data, batch_size, False):
        q = query(head(d["h"]), d)
        proposed = select(q, d["keys"], d["pos"] // 4)
        result = metrics(d, proposed)
        aggregates.append(torch.stack([d["pos"], *result.values()], dim=1))
    rows = torch.cat(aggregates)
    late = rows[rows[:, 0] >= 245760]
    if not len(late) or not torch.isfinite(rows).all():
        raise ValueError("Missing long-context or nonfinite validation results")
    return {prefix + key: float(val) for prefix, subset in (("", rows), ("long_", late))
            for key, val in zip(result, subset[:, 1:].mean(0), strict=True)}


def train(args):
    torch.set_num_threads(2)
    seed = args.seed + args.layer
    random.seed(seed)
    torch.manual_seed(seed)
    start = time.monotonic()
    rows = [json.loads(t) for t in args.manifest.read_text().splitlines()]
    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    train_data = load(train_rows, args.capture, args.layer)
    dev_data = load(dev_rows, args.capture, args.layer)
    head = Lookahead()
    if args.width != 512:
        # Keep the ridge sample identical to the original run at every width.
        with torch.random.fork_rng(devices=[]):
            head = Lookahead(args.width)
    head.cuda()
    initialize(head, train_data)
    steps = sum(math.ceil(r["sampled"] / args.batch) for r in train_rows)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps, pct_start=.08,
        div_factor=10, final_div_factor=10, cycle_momentum=False)
    info = dict(layer=args.layer, width=args.width, seed=seed, batch=args.batch, lr=args.lr,
                epochs=args.epochs, train=len(train_data), dev=len(dev_data), steps=steps,
                manifest=sha256(args.manifest.read_bytes()).hexdigest())
    print(json.dumps(info), flush=True)
    path = args.out / f"{args.layer}.safetensors"
    if path.exists():
        raise FileExistsError(path)
    best = -math.inf
    for epoch in range(args.epochs+1):
        losses = []
        if epoch:
            for d in batches(train_data, args.batch, True):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    raw = head(d["h"])
                loss = objective(query(raw, d), d)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
                optimizer.step()
                scheduler.step()
                losses.append(loss.detach())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            score = validate(head, dev_data, args.batch)
        value = .5 * (score["history_mass"] + score["long_history_mass"])
        if value > best:
            best = value
            weights = {k: x.bfloat16().cpu() for k, x in head.state_dict().items()}
            save_file(weights, path, metadata=dict(manifest=info["manifest"], epoch=str(epoch),
                                                  layer=str(args.layer)))
        row = dict(epoch=epoch, seconds=round(time.monotonic()-start, 2),
                   loss=float(torch.stack(losses).mean()) if losses else None,
                   saved=value == best, **score)
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, required=True, choices=range(3, 40, 4))
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=7813)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--width", type=int, default=512)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    train(args)
