"""Frozen Qwen4 teacher. One process per GPU, one request at a time. No NVMe target."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from safetensors.torch import save_file
import torch

import bench_fullcard_sglang as bench
from page_window import PageWindow


def attention_mass(q, keys, slots, indices, scale):
    """Average actual attention probabilities across 16 heads, summed per page."""
    parts = []
    for x, ids in zip(q.split(16), indices.split(16), strict=True):
        # Within-chunk K is still BF16 at prefill. Decode reads every K as FP8.
        k = keys[slots[ids.long()].long()].transpose(1, 2)
        k = k.view(torch.float8_e4m3fn) if k.dtype == torch.uint8 else k.to(torch.float8_e4m3fn)
        k = k.float()
        logits = (x.reshape(len(x), 2, 8, 256).float() @ k.transpose(-1, -2)) * scale
        logits.masked_fill_(ids[:, None, None, :] < 0, -torch.inf)
        w = logits.softmax(-1).mean((1, 2))
        parts.append(w[:, :2048].reshape(len(x), 512, 4).sum(-1))
    return torch.cat(parts).half()


class Teacher(PageWindow):
    """Use the serving prefill kernel with a complete FP8 prefix for each layer."""

    def __init__(self, runner, limit, chunk):
        self.chunk = chunk
        tr = runner.torch_runner
        self.layers = tr.model.model.layers
        tr.model.eval().requires_grad_(False)
        # Long prefixes can exceed the card even for a single example. Transfer
        # complete prefix slices on the producer stream only during training.
        host = limit > 524288
        self.kv = torch.empty((10, limit // 4, 4, 2, 2, 256), dtype=torch.uint8,
                              device="cpu" if host else "cuda", pin_memory=host)
        self.backend = tr.attn_backend.full_attn_backend
        self.backend.forward_extend = self.extend
        for lid in bench.QSA_LAYERS:
            self.attach(lid)

    def start(self, row, pos):
        self.seq = row
        self.n = row["length"]
        self.offset = 0
        self.pos = pos.astype(np.int64)
        self.samples = {lid: defaultdict(list) for lid in bench.QSA_LAYERS}

    def attach(self, lid):
        boundary = self.layers[lid-3].ffn_boundary
        prepare = boundary.prepare
        idx = self.layers[lid].indexer
        select = idx.select_prefill_tokens

        def early(*a, **kw):
            h = prepare(*a, **kw)
            if lid == 3:
                rel = self.pos - self.offset
                valid = (rel >= 0) & (rel < self.chunk)
                self.pick = torch.as_tensor(rel[valid], device=h.device)
            # The MoE may immediately reuse the activation buffer.
            self.h = h.index_select(0, self.pick)
            return h

        def oracle(q, keys, starts, ends, pos, lengths, **kw):
            selected = select(q, keys, starts, ends, pos, lengths, **kw)
            sample = self.samples[lid]
            if q.dtype != torch.float8_e4m3fn or keys.dtype != q.dtype:
                raise ValueError("Expected the deployment FP8 indexer")
            if self.pick.numel():
                p = self.pick
                sample["h"].append(self.h.cpu())
                sample["q"].append(q.view(torch.uint8)[p, :4].cpu())
                sample["pos"].append(pos[p].cpu())
                sample["rope"].append(idx.rotary_emb.cos_sin_cache[pos[p].long()].cpu())
                if self.seq["split"] != "train":
                    sample["base"].append(idx.index_qk_proj(self.h)[0][:, :512].cpu())
                    sample["lag"].append((selected[p-1, :2048:4] // 4).cpu())
            if self.offset + len(q) == self.n:
                if len(keys) != self.n // 4 or not idx.rotary_emb.is_neox_style:
                    raise ValueError("Unexpected compression ratio or RoPE layout")
                sample["keys"].append(keys.view(torch.uint8).reshape(-1, 128).cpu())
                sample["gain"].append(1.0 + idx.q_layernorm.weight.float().cpu())
            return selected

        boundary.prepare = early
        idx.select_prefill_tokens = oracle

    def gather(self, req, layer, prefix, pages):
        history = self.kv[layer, :prefix].to(pages.device, non_blocking=True)
        return history.index_select(0, pages)

    def materialize(self, req, layer, prefix, q, k, v, ids):
        kv, table = super().materialize(req, layer, prefix, q, k, v, ids)
        if self.pick.numel():
            rows = ids[self.pick]
            sample = self.samples[bench.QSA_LAYERS[layer]]
            sample["pages"].append((rows[:, :2048:4] // 4).cpu())
            mass = attention_mass(q[self.pick], kv[:, 0], table, rows, self.scale)
            sample["mass"].append(mass.cpu())
        return kv, table

    def extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices=None, **kw):
        n = len(topk_indices)
        lid = bench.QSA_TO_IDX[layer.layer_id]
        if not save_kv_cache or n % 4 or n + self.offset != int(forward_batch.seq_lens_cpu[0]):
            raise ValueError("Expected one page-aligned text prefix")
        self.scale = layer.scaling
        query = q.reshape(-1, 16, 256)
        out = self.attend(0, lid, self.offset, query[:n], k, v, topk_indices.int(), self.scale)
        packed = torch.stack((k[:n].reshape(n, 2, 256), v[:n].reshape(n, 2, 256)), 1)
        raw = packed.to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1, 4, 2, 2, 256)
        self.kv[lid, self.offset//4:(self.offset+n)//4].copy_(raw, non_blocking=True)
        if lid == 9:
            self.offset += n
        return self.backend._pad_extend_output(out, len(query))

    def save(self, folder):
        if self.offset != self.n:
            raise ValueError("Incomplete prefix")
        tmp = folder.with_suffix(".partial")
        tmp.mkdir()
        for lid, samples in self.samples.items():
            tensors = {k: torch.cat(v).contiguous() for k, v in samples.items()}
            p, ids = tensors["pos"], tensors["pages"]
            if not np.array_equal(p.numpy(), self.pos) or ids.min() < 0 or (ids > (p[:, None]-3)//4).any():
                raise ValueError(f"Noncausal training label at layer {lid}")
            if not torch.isfinite(tensors["mass"]).all() or (tensors["mass"].float().sum(-1) > 1.002).any():
                raise ValueError("Invalid attention weights")
            if self.n <= 4 * 65536:
                tensors["pages"] = ids.to(torch.uint16)
            save_file(tensors, tmp / f"{lid}.safetensors")
        (tmp / "record.json").write_text(json.dumps(dict(self.seq, sampled=len(self.pos))))
        tmp.rename(folder)


@torch.inference_mode()
def capture(args, teacher_type=Teacher):
    torch.set_num_threads(3)
    rows = [json.loads(s) for s in args.manifest.read_text().splitlines()]
    limit = max(r["length"] for r in rows)
    bench.use_external_kv()
    conf = SimpleNamespace(mode="teacher", matrix=True, host_input=True,
                           ssd_ngram=False, fp8_linear=args.fp8_linear)
    runner, *_ = bench.load_runner(conf, .92, limit + 320, 1, min(1048576, limit+1024), [])
    teacher = teacher_type(runner, limit, args.chunk)
    for row in rows:
        start = time.monotonic()
        name = row["name"]
        with np.load(args.inputs / f"{name}.npz", allow_pickle=False) as z:
            tokens, pos = z["tokens"], z["pos"]
        if (len(tokens) != row["length"] or len(pos) != row["sampled"]
                or sha256(tokens.tobytes()).hexdigest() != row["sha256"]
                or sha256(pos.tobytes()).hexdigest() != row["positions_sha256"]
                or (pos % args.chunk == 0).any() or pos[-1] >= row["unpadded"]):
            raise ValueError(name)
        runner.clear()
        teacher.start(row, pos)
        bench.chunked_prefill_req(runner, 0, tokens.tolist(), args.chunk, max_new=1)
        teacher.save(args.out / name)
        print("CAPTURED", name, len(teacher.pos), round(time.monotonic()-start, 2), flush=True)
    return teacher


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk", type=int, choices=(4096, 8192), default=8192)
    p.add_argument("--fp8-linear", required=True)
    capture(p.parse_args())
