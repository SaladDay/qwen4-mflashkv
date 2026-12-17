"""Calibrate prefetch on 16 validation windows. This is an LRU simulation, not an I/O trace."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from lookahead import load_heads
from measure import FP8, query

ROWS = Path(__file__).resolve().parents[1] / "results/lookahead/calibration/rows.jsonl"
WEIGHTS = (0., .2, .35, .5, .65, .8, 1.)
MIXES = [("blend", a) for a in WEIGHTS] + [("error", a) for a in WEIGHTS[1:]]
BONUS = (0., .075, .15, .2, .25, .3, .35, .45)
POLICIES = ("plain", "mild", "bonus", "smooth", "smooth-mild", "smooth-bonus", "read16", "read32")


def prepare(rows, inputs, out):
    out.mkdir()
    for row in rows:
        last = row["spans"][-1]
        end = last[1] // 4 * 4
        if 0 < end % 8192 <= 768:
            end -= end % 8192
        pos = np.arange(end - 768, end, dtype="<i4")
        path = row["name"] + ".npz"
        with np.load(inputs / path) as f:
            ids = f["tokens"]
        if (sha256(ids.tobytes()).hexdigest() != row["sha256"] or
                sha256(pos.tobytes()).hexdigest() != row["positions_sha256"]):
            raise ValueError(path)
        np.savez(out / path, tokens=ids, pos=pos)


def simulate(x, head, bs, slots, mixes=MIXES, bonus=BONUS, *, forecast=False):
    from sglang.kernels.ops.attention.fast_topk import fast_topk
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_prefill_relative

    ids = x["pages"].long()
    n = len(x["keys"])
    capacity, seed = slots // 10 // bs, (slots // 10 - 64) // bs
    at = torch.arange(n, device="cuda")
    last = torch.full_like(at, -1)
    recency = torch.arange(512, device="cuda")[:, None].expand(-1, 512)
    last.scatter_reduce_(0, ids[:512].flatten(), recency.flatten(), "amax")
    top = torch.topk(last * n - at, seed)
    cache = torch.where(top.values > -n, top.indices, n)
    cache = torch.nn.functional.pad(cache, (0, capacity - seed), value=n)
    lengths = (x["pos"][512:] // 4).int()
    pred = query(head(x["h"][511:]), {"gain": x["gain"], "rope": x["rope"][511:]}).to(FP8).float()
    prev = x["q"][511:-1].view(FP8).float()
    if forecast:
        mixes = [("blend", .5), ("smooth", .5)]
    scores = []
    for method, a in mixes:
        q = (pred[1:] + a * (prev - (pred[:-1] if method == "error" else pred[1:]))).to(FP8)
        if method == "smooth":
            for t in range(1, len(q)):
                q[t].copy_(torch.lerp(q[t].float(), q[t - 1].float(), .5))
        score = qsa_mqa_prefill_relative(q, x["keys"].view(FP8)[:, None],
                                         torch.zeros_like(lengths), lengths, n)[:, :n].contiguous()
        scores.append(score.masked_fill_(at[None] >= lengths[:, None], 0.))
    scores = torch.stack(scores)
    # Share logits across the bonus sweep. The lag control starts from the last prefill IDs.
    if forecast:
        variants = [0, 0, 0, 1, 1, 1, 0, 0]
        scales = [0., .075, .15] * 2 + [0., 0.]
        ids512 = fast_topk(scores[0], lengths, topk=512, row_starts=None).long()
        top_scores = scores[0].gather(1, ids512)
        ranks = torch.tensor([[15], [31]], device="cuda")
    else:
        variants = list(range(len(mixes))) + [0] * len(bonus) + [mixes.index(("blend", 1.))]
        scales = [.15] * len(mixes) + list(bonus) + [.15]
    scales = torch.tensor(scales, device="cuda")
    which = torch.tensor(variants, device="cuda")
    delta = (scores.sum(2) / lengths[None]).clamp_min(.1)[which] * scales[:, None]
    native = ids[512:]
    mass = x["mass"][512:].float() * (native < lengths[:, None])
    core = mass.topk(32, dim=1).indices
    lens = lengths[:, None].expand(-1, len(variants)).contiguous()
    rank = torch.arange(capacity, device="cuda").int()
    cache = cache.expand(len(variants), -1)
    present = torch.zeros((len(variants), n + 1), device="cuda", dtype=torch.bool)
    results = []
    for t in range(256):
        present.zero_().scatter_(1, cache, True)
        present[:, n] = False
        logits = scores[which, t] + delta[:, t, None] * present[:, :n]
        if forecast:
            # Protect the highest-scoring new proposals. Keep all ties at the cutoff.
            hot = present[-2:]
            cold = top_scores[t].expand(2, -1).masked_fill(hot.gather(1, ids512[t].expand(2, -1)), -torch.inf)
            cutoff = cold.topk(32).values.gather(1, ranks)
            logits[-2:].masked_fill_((scores[0, t] < cutoff) & ~hot[:, :n], -torch.inf)
        chosen = fast_topk(logits, lens[t], topk=512, row_starts=None).long()
        if t == 0 and not forecast:
            chosen[-1].copy_(ids[511])
        direct = (chosen[:, :, None] == native[t][None, None]).any(1)
        misses = (~present.gather(1, chosen)).sum(1)
        if t % 4 == 3:
            chosen = torch.cat((chosen, lengths[t].expand(len(variants), 1)), dim=1)
        # One quota per request. Promote the selected pages in selector order.
        present.scatter_(1, chosen, False)
        old = present.gather(1, cache)
        keep = (old.int() * capacity - rank).topk(capacity - chosen.shape[1], dim=1).indices
        rest = cache.gather(1, keep).masked_fill(~old.gather(1, keep), n)
        cache = torch.cat([chosen, rest], 1)
        present.zero_().scatter_(1, cache, True)
        hits = present[:, native[t]]
        p = mass[t] / mass[t].sum().clamp_min(1e-8)
        results.append(torch.stack([misses, (hits * p).sum(1), hits[:, core[t]].float().mean(1),
                                    (direct * p).sum(1)]))
    timed = torch.stack(results)[11:]
    if forecast:
        mean_misses, history, core32, _ = timed.mean(0)
        peaks = timed[:, 0].amax(0)
        return torch.stack([mean_misses, history, core32, peaks], dim=1).tolist()
    return timed.mean(0).T.tolist()


@torch.inference_mode()
def run(args):
    rows = list(map(json.loads, ROWS.read_text().splitlines()))
    if any(r["split"] != "dev" for r in rows):
        raise ValueError("Expected only validation examples")
    if args.forecast and args.inputs:
        raise ValueError("--forecast needs --capture")
    if args.inputs:
        return prepare(rows, args.inputs, args.out)
    heads = load_heads(str(ROWS.parents[3] / "cache/qwen4-l3.safetensors"), range(3, 40, 4))
    labels = [(k, a, .15) for k, a in MIXES] + [("learn", None, b) for b in BONUS] + [("lag", None, .15)]
    with args.out.open("x") as f:
        for row in rows:
            bs, slots = (8, 622592) if row["length"] > 900000 else (32, 917504)
            name = row["name"]
            for lid, head in heads.items():
                x = load_file(args.capture / name / f"{lid}.safetensors", device="cuda")
                if args.forecast:
                    values = simulate(x, head, bs, slots, forecast=True)
                    for policy, (miss, mass, core, peak) in zip(POLICIES, values, strict=True):
                        print(json.dumps(dict(name=name, layer=lid, bs=bs, policy=policy, miss=miss,
                                              mass=mass, core=core, peak=peak), allow_nan=False), file=f)
                    continue
                for (mode, alpha, bonus), values in zip(labels, simulate(x, head, bs, slots), strict=True):
                    miss, hist, core, pred = values
                    data = dict(name=name, bs=bs, layer=lid, mode=mode, bonus=bonus, miss=miss, hist=hist, core=core)
                    if alpha is not None:
                        data.update(alpha=alpha, pred=pred)
                    print(json.dumps(data), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path)
    source.add_argument("--capture", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--forecast", action="store_true", help="Replay the eight read policies using the frozen L−3 heads")
    run(p.parse_args())
