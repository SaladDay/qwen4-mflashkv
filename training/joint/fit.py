"""Fine-tune the Qwen4 residual mixers together with its ten prefetch predictors."""

import argparse
import json
import math
import time
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import torch
from examples import SEED, plan, continuations, fingerprint, responses, rollout_prompts
from model import Joint
from safetensors import safe_open


def rate(k):
    if k.endswith("indexer.index_qk_proj.weight"):
        return 8e-6
    if k.startswith("heads."):
        return 2.5e-5
    if k.endswith("hc_norm.weight"):
        return 1.25e-4
    if k.endswith("block_inject_weight.weight"):
        return 1.6e-6
    return 4e-6


def budget(row):
    if "slots" in row:
        return row["slots"]
    # Equal shares of the measured 128-, 32- and 8-request layer pools.
    n = row["prefix"]
    if n <= 65536:
        return 917504 // 10 // 128
    if n <= 262144:
        return 917504 // 10 // 32
    return 622592 // 10 // 8


def inspect(output, row, step):
    kl, ce, ref, rank, sim, stats = output
    hist = dict(
        zip(
            ("query_cos", "boundary", "cold", "history_mass", "core32"),
            stats.detach().mean(0).tolist(),
            strict=True,
        )
    )
    return dict(
        packet=row["name"],
        prefix=row["prefix"],
        step=step,
        pages=budget(row),
        kl=float(kl.detach()),
        nll=float(ce.detach()),
        teacher=float(ref),
        aux=float(rank.detach()),
        output_cos=float(sim),
        **hist,
    )


def emit(label, row):
    print(label, json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)


def example(model, args, row):
    folder = args.capture / row["name"]
    deadline = time.monotonic() + args.wait
    while not (folder / "record.json").exists():
        if time.monotonic() > deadline:
            raise FileNotFoundError(folder)
        time.sleep(0.25)
    return model.load_window(folder, args.inputs, row)


def predict(model, data, row, frozen):
    guide = model.unrestricted(data, frozen) if frozen else None
    return model(data, budget(row), guide=guide)


@torch.no_grad()
def validate(model, args, rows, step, frozen):
    results = []
    for row in rows:
        data = example(model, args, row)
        if not step:
            # Keep teacher IDs fixed to expose quantization and backend drift alone.
            kl, nll, teaching, _, cosine, stats = model(data, budget(row), reference=True)
            tap, query, prediction = stats.mean(0).tolist()
            emit(
                "BACKEND",
                dict(
                    packet=row["name"],
                    prefix=row["prefix"],
                    kl=float(kl),
                    nll=float(nll),
                    teacher=float(teaching),
                    output_cos=float(cosine),
                    tap_cos=tap,
                    query_cos=query,
                    prediction_cos=prediction,
                ),
            )
        rec = inspect(predict(model, data, row, frozen), row, step)
        del data
        emit("DEV", rec)
        results.append(rec)
    for cutoff in (0, 245760):
        cases = [r for r in results if r["prefix"] >= cutoff]
        if cases:
            emit(
                "MEAN",
                dict(
                    step=step,
                    minimum=cutoff,
                    count=len(cases),
                    **{
                        k: fmean(r[k] for r in cases)
                        for k in (
                            "kl",
                            "nll",
                            "teacher",
                            "cold",
                            "history_mass",
                            "core32",
                            "query_cos",
                            "output_cos",
                        )
                    },
                ),
            )


def run(a):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    seed_hash = fingerprint(a.refine) if a.refine else None
    rollout = a.objective in ("distill", "replay")
    guided = a.objective in ("index", "mixer")
    response = rollout or guided or a.objective == "response"
    continuation = a.refine is not None and not response
    if guided:
        from turns import training_plan

        train = training_plan(a.manifest, a.inputs)
    elif rollout:
        train = list(map(json.loads, (a.inputs / "train.jsonl").read_text().splitlines()))
        names = [r["name"] for r in train]
        if not names or len(set(names)) != len(names) or not set(names) <= {r["name"] for r in rollout_prompts(a.manifest)}:
            raise ValueError("Expected distinct training trajectories")
    elif response:
        train = responses(a.manifest)
    else:
        train = continuations(a.manifest, seed_hash) if continuation else plan(a.manifest, "train")
    train = train[: a.steps]
    dev = plan(a.manifest, "dev")
    a.out.mkdir()
    if a.refine:
        with safe_open(a.refine, framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("lead") != "3" or meta.get("shared") not in (None, "moe", "residual"):
                raise ValueError("Expected a complete L−3 checkpoint")
            a.shared = meta.get("shared")
    if response and (a.shared != "residual" or a.full):
        raise ValueError("Response training uses only the shared residual indexer and its attention mixer")
    model = Joint(a.model, a.heads or a.refine, a.full, "response" if response else a.objective, a.shared)
    frozen = {k: p.detach().clone() for k, p in model.trainable.items()} if guided else None
    if a.refine:
        model.restore(a.refine)
    groups = defaultdict(list)
    live, masters = [], []
    clip = defaultdict(list)
    for name, x in model.trainable.items():
        index = name.endswith("indexer.index_qk_proj.weight")
        if a.objective == "index" and not index:
            x.requires_grad_(False)
            continue
        live.append(x)
        master = x.detach().float()
        # A spike in one branch must not scale the other branch's update.
        clip["index" if guided and index else "model"].append(master)
        groups[(rate(name), x.device)].append(master)
        masters.append(master)
    opt = torch.optim.AdamW(
        [{"params": params, "peak": lr} for (lr, _), params in groups.items()],
        lr=1.0,
        weight_decay=0.0,
        fused=True,
    )
    emit(
        "START",
        dict(
            train=len(train),
            dev=len(dev),
            tensors=len(live),
            parameters=sum(x.numel() for x in live),
            seed=SEED,
            full=a.full,
            objective=a.objective,
            manifest=fingerprint(a.manifest),
            plan=fingerprint(a.inputs / "train.jsonl") if guided else None,
            shared=a.shared,
            refine=seed_hash,
            heads=sha256(a.heads.read_bytes()).hexdigest() if a.heads else None,
        ),
    )
    language_weight = dict(distill=0.0, replay=0.5, response=0.5).get(a.objective, 0.10)
    validate(model, a, dev, 0, frozen)
    start = time.monotonic()
    for step, row in enumerate(train, 1):
        data = example(model, a, row)
        model.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        out = predict(model, data, row, frozen)
        kl, ce, _, rank, *_ = out
        if guided:
            loss = kl + rank
        elif continuation:
            loss = kl + 0.30 * ce + 0.03 * rank
        else:
            loss = kl + language_weight * ce + 0.1 * rank
        loss.backward()
        del loss
        for master, x in zip(masters, live, strict=True):
            master.grad = x.grad.float()
        norms = {k: float(torch.nn.utils.clip_grad_norm_(v, 1.0, error_if_nonfinite=True))
                 for k, v in clip.items()}
        grad = math.hypot(*norms.values())
        scale = min(step / 16, 1.0) * (0.55 + 0.45 * math.cos(math.pi * step / len(train)))
        for g in opt.param_groups:
            g["lr"] = g["peak"] * scale * (0.4 if continuation else 1.0)
        opt.step()
        with torch.no_grad():
            for master, x in zip(masters, live, strict=True):
                x.copy_(master)
        rec = inspect(out, row, step)
        if guided:
            rec["grad_norms"] = norms
        del out, data, kl, ce, rank
        emit("TRAIN", dict(**rec, scale=scale, grad=grad, seconds=round(time.monotonic() - start, 2)))
        if step == len(train) or (not guided and step % (448 if continuation else 224) == 0):
            model.export(a.out / f"step{step}.safetensors")
            validate(model, a, dev, step, frozen)
    print("COMPLETE", len(train), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("/model"))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--shared", choices=("moe", "residual"))
    source.add_argument("--heads", type=Path)
    source.add_argument("--refine", type=Path)
    for key in ("inputs", "manifest", "capture", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--full", action="store_true")
    p.add_argument("--wait", type=int, default=0)
    p.add_argument(
        "--objective",
        choices=("joint", "isolated", "relative", "response", "distill", "replay", "index", "mixer"),
        default="joint",
        help="Use index or mixer with turns.py, distill or replay with prepared rollouts",
    )
    a = p.parse_args()
    if a.refine and not a.full and a.objective != "response":
        p.error("Refinement updates the full mixer set")
    if a.objective in ("index", "mixer"):
        limit = len((a.inputs / "train.jsonl").read_text().splitlines())
    elif a.objective in ("distill", "replay"):
        limit = len(rollout_prompts(a.manifest))
    else:
        limit = 448 if a.objective == "response" else (1792 if a.refine else 896)
    if a.steps is None:
        a.steps = limit
    if not 1 <= a.steps <= limit:
        p.error("Expected at most one pass through the training packets")
    run(a)
