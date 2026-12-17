"""Distill the early Qwen4 index projection in place from frozen teacher captures."""

import argparse
import json
import math
import random
import time
from hashlib import sha256
from pathlib import Path

import torch
from measure import FP8, metrics, query, select
from safetensors.torch import load_file, save_file
from torch.nn import functional as F


def read_layer(args, rows):
    key = f"k{args.lead}"
    state = f"h{args.lead}"
    for row in rows:
        folder = args.capture / row["name"]
        if json.loads((folder / "record.json").read_text()) != row:
            raise ValueError(f"Unexpected capture in {folder}")
        x = load_file(folder / f"{args.layer}.safetensors")
        if len(x["pos"]) != row["sampled"] or len(x[key]) != row["length"] // 4:
            raise ValueError(f"Incomplete capture in {folder}")
        d = {k: x[k] for k in ("pos", "rope", "gain", "mass", "pages", "q")}
        yield dict(h=x[state], keys=x[key], ref=x["keys"], **d)


def batches(records, batch, shuffle=False):
    order = list(range(len(records)))
    if shuffle:
        random.shuffle(order)
    for i in order:
        x = records[i]
        keys = x["keys"].cuda(non_blocking=True)
        ref = keys if x["keys"] is x["ref"] else x["ref"].cuda(non_blocking=True)
        gain = x["gain"].cuda(non_blocking=True)
        d = {k: v.cuda(non_blocking=True) for k, v in x.items() if k not in ("keys", "ref", "gain")}
        d["pages"] = d["pages"].int()
        n = len(x["pos"])
        ids = torch.randperm(n, device="cuda") if shuffle else torch.arange(n, device="cuda")
        for ix in ids.split(batch):
            yield dict(keys=keys, ref=ref, gain=gain, **{k: v.index_select(0, ix) for k, v in d.items()})


def logits(q, keys, ids):
    k = keys[ids].view(FP8).float()
    return torch.bmm(q, k.transpose(1, 2)).relu().sum(1) / math.sqrt(128)


def distill(q, d, anchor):
    # Align the scalar scores used by Qwen4's sum-of-ReLU indexer. The
    # probability of each four-token page is measured on the main branch.
    pages, lengths = d["pages"], d["pos"] // 4
    valid = pages < lengths[:, None]
    prob = F.normalize(d["mass"].float() * valid, p=1, dim=1)
    rounded = q + (q.to(FP8).float() - q).detach()
    ids = pages.masked_fill(~valid, 0)
    if anchor:
        hard = select(q, d["keys"], lengths)
        ids = torch.cat((ids, hard), dim=1)
    scores = logits(rounded, d["keys"], ids)
    logp = scores[:, :512].masked_fill(~valid, -1e9).log_softmax(1)
    loss = F.kl_div(logp, prob, reduction="batchmean")
    if anchor:
        # On a sparse teacher support alone KL cannot penalize a competing
        # page from outside that set. Retain the original ranker's margins.
        teacher = logits(d["q"].view(FP8).float(), d["ref"], ids)
        mask = F.normalize(F.pad(valid.float(), (0, 512), value=1.0), p=1, dim=1)
        delta = scores - teacher
        error = delta - (delta * mask).sum(1, keepdim=True)
        loss = (
            loss + (mask * F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")).sum(1).mean()
        )
    return loss


@torch.no_grad()
def validate(model, data, batch):
    scores = []
    for d in batches(data, batch):
        q = query(model(d["h"]), d)
        # A fully shifted branch can score the page completed on this step.
        lengths = (d["pos"] + 1) // 4
        ids = select(q, d["keys"], lengths)
        m = metrics(d, ids, local_current=False)
        scores.append(torch.stack([d["pos"], *m.values()], 1))
    stats = torch.cat(scores)
    if not torch.isfinite(stats).all():
        raise ValueError("Invalid validation result")
    return {
        name + key: float(v)
        for name, floor in [("", 0), ("long_", 245760), ("far_", 900000)]
        for key, v in zip(m, stats[stats[:, 0] >= floor, 1:].mean(0), strict=True)
    }


def train(args):
    torch.set_num_threads(2)
    start = time.monotonic()
    seed = args.seed + args.layer
    random.seed(seed)
    torch.manual_seed(seed)
    rows = list(map(json.loads, args.manifest.read_text().splitlines()))
    data = {
        split: list(read_layer(args, (r for r in rows if r["split"] == split))) for split in ("train", "dev")
    }
    steps = sum(math.ceil(len(r["pos"]) / args.batch) for r in data["train"])
    weight = load_file(args.base)[str(args.layer)]
    model = torch.nn.Linear(2048, 512, bias=False)
    model.requires_grad_(False).weight.copy_(weight[:512])
    model.requires_grad_(True).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * args.epochs, eta_min=args.lr * 0.05)
    path = args.out / f"{args.layer}.safetensors"
    if path.exists():
        raise FileExistsError(path)
    config = dict(
        layer=args.layer,
        lead=args.lead,
        anchor=args.anchor,
        seed=seed,
        lr=args.lr,
        batch=args.batch,
        epochs=args.epochs,
        steps=steps,
        manifest=sha256(args.manifest.read_bytes()).hexdigest(),
    )
    print(json.dumps(config), flush=True)
    best = -math.inf
    for epoch in range(args.epochs + 1):
        losses = []
        if epoch:
            for d in batches(data["train"], args.batch, True):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    raw = model(d["h"])
                loss = distill(query(raw, d), d, args.anchor)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.detach())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            score = validate(model, data["dev"], args.batch)
        value = 0.5 * (score["history_mass"] + score["long_history_mass"])
        saved = value > best
        if saved:
            best = value
            meta = {k: str(v) for k, v in dict(config, epoch=epoch).items()}
            save_file({"q": model.weight.detach().bfloat16().cpu()}, path, metadata=meta)
        rec = dict(
            epoch=epoch,
            seconds=round(time.monotonic() - start, 2),
            saved=saved,
            loss=float(torch.stack(losses).mean()) if losses else None,
            **score,
        )
        print(json.dumps(rec, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, required=True, choices=range(3, 40, 4))
    for k in ("manifest", "capture", "out", "base"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--lead", type=int, choices=(1, 2), required=True)
    p.add_argument("--anchor", action="store_true")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=7813)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=2e-5)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    train(args)
