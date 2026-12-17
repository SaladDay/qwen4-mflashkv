"""Produce immutable prefix states and teacher targets. No SSD target is needed."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file

import bench_fullcard_sglang as bench
from capture import Teacher
from examples import WINDOW, fingerprint


class Prefix(Teacher):
    """One prefix snapshot, followed by a separate fully supervised suffix."""

    def __init__(self, runner, limit):
        super().__init__(runner, limit, 8192)
        net = runner.torch_runner.model.model
        self.linear = runner.torch_runner.attn_backend.linear_attn_backend
        self.ple = net.layers[1].ple
        original = self.ple._short_conv

        def context(x, *a, **kw):
            n = self.prefix - self.offset
            if 0 < n <= self.chunk:
                self.data["ple"] = x[:n][-self.ple.short_conv_state_len :].T.contiguous().cpu()[None]
            return original(x, *a, **kw)

        self.ple._short_conv = context

        def final(_, args, out):
            if self.offset == self.n:
                self.data["output"] = out[: self.window].contiguous().cpu()

        net.register_forward_hook(final)

    def attach(self, lid):
        super().attach(lid)
        idx = self.layers[lid].indexer
        select = idx.select_prefill_tokens

        def warm(q, keys, starts, ends, pos, lengths, **kw):
            ids = select(q, keys, starts, ends, pos, lengths, **kw)
            if self.offset < self.prefix and self.offset + len(pos) > self.prefix - 512:
                rows = ids[-512:, :2048:4] // 4
                self.samples[lid]["warm"].append(rows.int().cpu())
            return ids

        idx.select_prefill_tokens = warm

    def snapshot(self):
        if self.offset != self.prefix:
            raise ValueError("Prefix boundary moved")
        rows = self.linear.forward_metadata.mamba_cache_indices
        if len(rows) != 1 or int(rows[0]) < 0:
            raise ValueError("Expected one recurrent sequence")
        for layer in range(40):
            if layer in bench.QSA_LAYERS:
                continue
            state = self.linear.state_layer_cache(layer)
            self.data[f"conv.{layer}"] = state.conv[0].index_select(0, rows).cpu()
            # Serving stores V x K. The differentiable FLA operator expects K x V.
            s = state.temporal.index_select(0, rows)
            self.data[f"recurrent.{layer}"] = s.transpose(-1, -2).contiguous().cpu()
        print(
            "STATE",
            self.prefix,
            int(rows[0]),
            {k: tuple(self.data[k].shape) for k in ["ple", "conv.0", "recurrent.0"]},
            flush=True,
        )

    def save(self, path, row):
        if self.offset != self.n or self.data["output"].shape != (self.window, 2048):
            raise ValueError(
                f"Incomplete target window {self.offset}, {self.n}, {self.data['output'].shape}"
            )
        path.mkdir()
        save_file(self.data, path / "state.safetensors")
        for i, lid in enumerate(bench.QSA_LAYERS):
            x = {
                k: torch.cat(v)
                for k, v in self.samples[lid].items()
                if k not in ("lag", "gain", "base", "rope")
            }
            x["warm"] = x["warm"][-512:].contiguous()
            if x["warm"].shape != (512, 512) or x["warm"].min() < 0 or x["warm"].max() >= self.prefix // 4:
                raise ValueError("Invalid warm set")
            pos = x["pos"].long()
            if (
                not torch.equal(pos, torch.arange(self.prefix, self.n))
                or x["pages"].min() < 0
                or (x["pages"] >= ((pos + 1) // 4)[:, None]).any()
                or not torch.isfinite(x["mass"]).all()
                or (x["mass"].float().sum(1) > 1.002).any()
            ):
                raise ValueError("Invalid supervised selection")
            x["keys"] = x["keys"][: self.prefix // 4].contiguous()
            x["kv"] = self.kv[i, : self.prefix // 4].cpu()
            save_file(x, path / f"{lid}.safetensors")
        (path / "record.json").write_text(json.dumps(row))

    def process(self, runner, row, inputs, folder):
        start = time.monotonic()
        p = self.prefix = row["prefix"]
        self.window = row.get("window", WINDOW)
        n = p + self.window
        with np.load(inputs / (row["name"] + ".npz"), allow_pickle=False) as src:
            tokens = src["tokens"]
        if (
            p % 4
            or p < 2560
            or n >= len(tokens)
            or sha256(tokens.tobytes()).hexdigest() != row["source_hash"]
        ):
            raise ValueError("Invalid teacher input")
        runner.clear()
        self.start(dict(split="train", length=n), np.empty(0, dtype=np.int64))
        self.data = {}
        req = bench.make_req(0, tokens[: min(p, self.chunk)].tolist(), max_new=1)
        runner.extend([req])
        for end in [*range(self.chunk * 2, p, self.chunk), p, n]:
            if self.offset == end:
                continue
            if self.offset == p:
                self.snapshot()
                self.pos = np.arange(p, n)
            req.full_untruncated_fill_ids.extend(tokens[self.offset : end].tolist())
            req.prefix_len = self.offset
            req.logprob_start_len = -1
            req.extend_end = end
            _, logits, _ = runner.extend([req])
            if self.offset != end:
                raise ValueError("Teacher offset mismatch")
        self.data["top"] = logits[0].topk(32).indices.cpu()
        self.save(folder, row)
        print("PREFIX", row["name"], p, round(time.monotonic() - start, 2), flush=True)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    rows = list(map(json.loads, args.plan.read_text().splitlines()))
    snapshot = fingerprint(args.refine) if args.refine else None
    if any(r.get("snapshot") != snapshot for r in rows):
        raise ValueError("The plan and prefix checkpoint disagree")
    limit = max(r["prefix"] + r.get("window", WINDOW) for r in rows)
    if any(r["split"] not in ("train", "dev") for r in rows) or limit > 1048576:
        raise ValueError("Invalid prefix plan")
    bench.use_external_kv()
    conf = SimpleNamespace(
        mode="teacher",
        matrix=True,
        host_input=True,
        ssd_ngram=False,
        fp8_linear=args.fp8_linear,
        adaptation=args.refine,
        early_index=None,
    )
    runner, *_ = bench.load_runner(conf, 0.92, limit + 320, 1, min(1048576, limit + 1024), [])
    teacher = Prefix(runner, limit)
    args.out.mkdir()
    for row in rows:
        teacher.process(runner, row, args.inputs, args.out / row["name"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("plan", "inputs", "out", "fp8-linear"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--refine", type=Path)
    run(parser.parse_args())
