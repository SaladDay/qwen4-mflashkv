"""Adapt Qwen4 attention mixers and native QSA queries on the deployment graph, without a storage device."""

import argparse
import json
import math
import os
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

import bench_fullcard_sglang as bench
from examples import SEED, plan
from measure import FP8, metrics, query, rotate
from quality import ObservedController
from text_generation import load
from train import relative_scores

STEPS = range(1, 252, 7)


def packets(manifest):
    return [
        r for r in plan(manifest, "train")
        if r["span"] in ("continuation", "asst/content") and not 0 < r["prefix"] % 8192 < 9
    ][:384]


class LiveController(ObservedController):
    """Capture the two actual inputs to each shared projection, and only the scored key rows."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hidden = torch.empty((10, 2, 2048), dtype=torch.bfloat16, device="cuda")
        self.streams = torch.empty((10, 2, 8192), dtype=torch.bfloat16, device="cuda")
        self.prior = torch.empty_like(self.last_query[:, 0])
        self.candidates = torch.empty((10, 1024, 128), dtype=torch.uint8, device="cuda")
        self.invalid = torch.empty(10, dtype=torch.bool, device="cuda")

    def observe_index(self, idx, lid):
        super().observe_index(idx, lid)
        i = bench.QSA_TO_IDX[lid]
        mixer = self.layers[lid].attn_hyper_connection
        mix = mixer.mix
        store = self.adapters[lid].store
        forward = idx._forward_impl

        def capture(*args, **kwargs):
            # The same mixer reads the streams at L-3 and again at L.
            out, state = mix(*args, **kwargs)
            if len(out):
                self.streams[i, 0].copy_(self.streams[i, 1])
                self.streams[i, 1].copy_(state[1][0])
            return out, state

        def forecast(h, indexer, out):
            self.hidden[i, 0].copy_(h[0])
            self.prior[i].copy_(self.last_query[i, 0])
            store(h, indexer, out)

        def read(hidden_states, positions, forward_batch, indexer_metadata, *a, **kw):
            decode = forward_batch.forward_mode.is_decode()
            if decode:
                self.hidden[i, 1].copy_(hidden_states[0])
            result = forward(hidden_states, positions, forward_batch, indexer_metadata, *a, **kw)
            if decode:
                keys, table, *_ = indexer_metadata.get_decode_mqa_inputs(lid)
                pages = torch.cat((self.native[i, 0], self.selected[i, 0])).long()
                # Graph capture also runs on dummy rows. Reject invalid real rows after replay.
                block = pages.clamp_min(0) // keys.shape[1]
                physical = table[0, block.clamp_max(table.shape[1] - 1)].long()
                self.invalid[i] = ((block >= table.shape[1]) | (physical < 0) | (physical >= len(keys))).any()
                self.candidates[i].copy_(
                    keys.view(torch.uint8)[physical.clamp(0, len(keys) - 1), pages % keys.shape[1], 0]
                )
            return result

        mixer.mix = capture
        self.adapters[lid].store = forecast
        idx._forward_impl = read

    def snapshot(self):
        return tuple(x.clone() for x in (
            self.hidden, self.prior.view(torch.uint8), self.last_query[:, 0].view(torch.uint8), self.native[:, 0], self.selected[:, 0],
            self.query[:, 0], self.candidates, self.invalid, self.streams,
        ))


@torch.inference_mode()
def rollout(runner, ctrl, inputs, row, training):
    with np.load(inputs / (row["name"] + ".npz"), allow_pickle=False) as data:
        tokens = data["tokens"]
    n = row["prefix"]
    if sha256(tokens.tobytes()).hexdigest() != row["source_hash"] or n + 256 > len(tokens):
        raise ValueError("Mismatched continuation")
    _, batch, *_ = bench.prefill_batch(runner, ctrl, [tokens[:n].tolist()], 1, n, 8192, 256)
    ctrl.reset_stats()
    truth = torch.tensor(tokens[n : n + 256], dtype=torch.long, device="cuda")
    steps = 0
    states, losses = [], []
    prefix = 64 if training else 255
    for step in range(1, 256):
        if step <= prefix:
            feed = truth[step - 1 : step]
        else:
            if token.item() in (248044, 248046):
                break
            feed = token
        token, logits = runner.decode(feed, batch)
        if step <= prefix:
            losses.append(F.cross_entropy(logits[:1].float(), truth[step : step + 1]))
        if step in STEPS:
            states.append(ctrl.snapshot())
        steps = step
    # Allow the page containing the last probed tail to finish writeback.
    take = [k for k in STEPS if k <= steps - 4]
    stats = ctrl.get_stats()
    if stats["timeout_flag"] or stats["hits"] + stats["misses"] != stats["lookups"]:
        raise RuntimeError("Invalid page counters")
    info = dict(length=steps, misses=stats["misses"], nll=torch.stack(losses).mean().item())
    return int(batch.req_pool_indices[0]), take, states[:len(take)], info


def mix(streams, latent, up):
    gates = F.linear(latent, up).sigmoid()
    return (gates * streams).unflatten(-1, (4, 2048)).mean(-2)


def readout(x, projection, gain, rope, raw, pages, valid):
    """Gated attention with the recorded FP8 pages, including only the causal tail."""
    q, gate = F.linear(x, projection).view(-1, 16, 512).chunk(2, -1)
    q = F.rms_norm(q.float(), (256,), gain, 1e-6)
    q = rotate(q.bfloat16(), rope.bfloat16())
    kv = raw[pages].view(FP8).bfloat16().view(len(x), 2052, 2, 2, 256)
    k, v = kv.transpose(1, 3).unbind(2)
    y = F.scaled_dot_product_attention(q.view(-1, 2, 8, 256), k, v, attn_mask=valid[:, None, None])
    return (y.reshape_as(gate) * gate.sigmoid()).flatten(1), q


def deviation(student, teacher):
    err = (student.float() - teacher.float()).square().mean(-1)
    return (err / teacher.float().square().mean(-1).clamp_min(1e-6)).mean()


def objective(ctrl, request, steps, samples, weights, original, training):
    diagnostics = []
    for i, lid in enumerate(bench.QSA_LAYERS):
        layer = ctrl.layers[lid]
        idx = layer.indexer
        h, prior, target, native, actual, attn, keys, invalid, streams = (
            torch.stack([x[i] for x in column]) for column in zip(*samples, strict=True)
        )
        if invalid.any():
            raise ValueError("Invalid compressed key address")
        with torch.no_grad():
            pos, mass, raw, maps = ctrl.history(request, i, native, actual, attn, steps, include_selected=True)
            rope = idx.rotary_emb.cos_sin_cache[pos]
            batch = dict(pos=pos, pages=native, mass=mass, gain=1 + idx.q_layernorm.weight.float(), rope=rope)
            measures = metrics(batch, actual, local_current=False)
            down = layer.attn_hyper_connection.input_mix_weight_down.weight
            latent = F.silu(F.linear(streams, down) / 4)
            base_q, base_up = original[i]
            base = mix(streams[:, 1], latent[:, 1], base_up)
            reference = query(F.linear(base, base_q), batch)
            valid = torch.cat((native, actual), 1) < (pos // 4)[:, None]
            target = target.view(FP8).float()
            k = keys.view(FP8).float()
            visible = torch.arange(2052, device=pos.device) < 2048 + ((pos[:, None] + 1) % 4)
            projection = layer.qkv_proj.weight[:8192].detach().clone()
            gain = 1 + layer.q_norm.weight.float()
            teacher, _ = readout(base, projection, gain, rope, raw, maps[:, :513], visible)
            available = torch.cat((maps[:, 513:], maps[:, 512:513]), dim=1)

        w, up = weights[i]
        mixed = mix(streams, latent, up.bfloat16())
        early, late = (query(x, batch) for x in F.linear(mixed, w.bfloat16()).unbind(1))
        early = early + (early.to(FP8).float() - early).detach()
        forecast = relative_scores(.5 * (early + prior.view(FP8).float()), target, k, valid, mass)
        anchor = relative_scores(late, reference.to(FP8).float(), k, valid, mass)
        student, q = readout(mixed[:, 1], projection, gain, rope, raw, available, visible)
        value = deviation(student, teacher)
        drift = deviation(mixed[:, 1], base)
        if training:
            ((forecast + anchor + drift + .1 * value) / len(bench.QSA_LAYERS)).backward()
        with torch.no_grad():
            match = torch.stack([
                F.cosine_similarity(a.float(), b.float(), dim=-1).mean()
                for a, b in [(mixed, h), (late.to(FP8), target), (q, attn)]
            ]).min()
            diagnostics.append(torch.stack([forecast, anchor, drift, value, match,
                                            measures["history_mass"].mean(), measures["core32"].mean()]))
    bench.check_engine(ctrl.lib, ctrl.eng)
    values = torch.stack(diagnostics)
    if not torch.isfinite(values).all() or values[:, 4].min() < .99:
        raise ValueError("Differentiable replay disagrees with the graph")
    labels = ("forecast", "anchor", "drift", "value", "replay_cos", "history_mass", "core32")
    return dict(zip(labels, values.mean(0).tolist(), strict=True))


def run(a):
    if not hasattr(bench.load_mflash_cg_lib(), "mflash_cg_test_pages"):
        raise RuntimeError("Online training requires the mapped test-page library")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    train = packets(a.manifest)[:a.steps]
    dev = plan(a.manifest, "dev")
    if not 1 <= a.steps == len(train):
        raise ValueError("Choose a nonempty subset of the training plan")
    a.out.mkdir()
    a.batch, a.context, a.chunk, a.max_new = 1, max(r["prefix"] for r in train + dev), 8192, 256
    a.mode, a.hbm_slots, a.fraction, a.bonus = "offload_m3_v2", 77824, .94, .15
    os.environ["MFLASHKV_ADAPTER_PATH"] = "native:residual"
    a.adaptation = None
    bench.MFlashCGController = LiveController
    runner, _, ctrl = load(a, 1)
    params = [
        (ctrl.layers[i].indexer.index_qk_proj.weight, ctrl.layers[i].attn_hyper_connection.input_mix_weight_up.weight)
        for i in bench.QSA_LAYERS
    ]
    original = [(q[:512].detach().clone(), m.detach().clone()) for q, m in params]
    weights = [(q.float().requires_grad_(), m.float().requires_grad_()) for q, m in original]
    groups = [dict(params=list(group)) for group in zip(*weights, strict=True)]
    optimizer = torch.optim.AdamW(groups, weight_decay=0, fused=True)
    start = time.monotonic()

    def record(kind, row, step):
        training = kind == "train"
        req, steps, samples, info = rollout(runner, ctrl, a.inputs, row, training)
        with torch.set_grad_enabled(training):
            values = objective(ctrl, req, steps, samples, weights, original, training)
        return dict(split=kind, name=row["name"], prefix=row["prefix"], step=step, samples=len(steps),
                    elapsed=round(time.monotonic() - start, 3), **info, **values)

    def emit(out, item):
        print(json.dumps(item, allow_nan=False, separators=(",", ":")), file=out, flush=True)
        print("ONLINE", item["split"], item["step"], item["name"], item["elapsed"], flush=True)

    def evaluate(out, step):
        checkpoint = {}
        for i, (q, m) in zip(bench.QSA_LAYERS, params, strict=True):
            prefix = f"layers.{i}."
            checkpoint[prefix + "self_attn.indexer.index_qk_proj.weight"] = q.detach().cpu().contiguous()
            checkpoint[prefix + "attn_hyper_connection.input_mix_weight_up.weight"] = m.detach().cpu().contiguous()
        save_file(checkpoint, a.out / f"step{step}.safetensors",
                  metadata={"lead": "3", "shared": "residual", "scope": "qsa"})
        for row in dev:
            emit(out, record("dev", row, step))

    try:
        with (a.out / "measurements.jsonl").open("x") as out:
            evaluate(out, 0)
            for step, row in enumerate(train, 1):
                lr = 8e-6 * min(step / 16, 1.) * (.55 + .45 * math.cos(math.pi * step / len(train)))
                optimizer.param_groups[0]["lr"] = lr
                optimizer.param_groups[1]["lr"] = lr / 2
                optimizer.zero_grad(set_to_none=True)
                item = record("train", row, step)
                grad = torch.nn.utils.clip_grad_norm_([p for pair in weights for p in pair], 1., error_if_nonfinite=True)
                optimizer.step()
                with torch.inference_mode():
                    for (q, m), (w, up) in zip(params, weights, strict=True):
                        q[:512].copy_(w)
                        m.copy_(up)
                emit(out, dict(item, lr=lr, gradient=float(grad)))
                if step == len(train) or step % 192 == 0:
                    evaluate(out, step)
    finally:
        ctrl.close()
    print("COMPLETE", len(train), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "manifest", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--fp8-linear", required=True)
    p.add_argument("--steps", type=int, default=384)
    run(p.parse_args())
