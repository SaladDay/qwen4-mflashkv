"""Held-out teacher-forced decode windows. Native HBM or synchronous NVMe at full context."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file

import bench_fullcard_sglang as bench
from capture import attention_mass


class Decode:
    def __init__(self, runner, ctrl):
        self.ctrl = ctrl
        tr = runner.torch_runner
        self.layers = tr.model.model.layers
        self.backend = tr.attn_backend.full_attn_backend
        self.cache = {}
        for lid in bench.QSA_LAYERS:
            self.attach(lid)
        if ctrl:
            # Use the selected physical pages before the next step can evict them.
            sparse = ctrl.sparse_qsa

            def observe_pages(q, k, v, selection, pages, *a, **kw):
                slots = (pages[0, :, None] * 4 + torch.arange(4, device=q.device)).flatten()
                mass = attention_mass(q.reshape(1, 16, 256), k.view(torch.uint8).flatten(0, 1),
                                      slots, selection[:, :2051], 1/16)
                self.rows[self.lid]["mass"].append(mass)
                return sparse(q, k, v, selection, pages, *a, **kw)

            ctrl.sparse_qsa = observe_pages
        else:
            decode = self.backend.forward_decode

            def observe(q, k, v, layer, *args, **kwargs):
                self.rows[layer.layer_id]["full"].append(q.reshape(-1, 16, 256)[:1].clone())
                return decode(q, k, v, layer, *args, **kwargs)

            self.backend.forward_decode = observe

    def attach(self, lid):
        boundary = self.layers[lid-3].ffn_boundary
        prepare = boundary.prepare
        idx = self.layers[lid].indexer
        select = idx.select_decode_tokens

        def early(h, batch):
            x = prepare(h, batch)
            if batch.forward_mode.is_decode():
                self.rows[lid]["h"].append(x[:1].clone())
            return x

        def oracle(q, keys, table, lengths, maximum, pos, seq, **kw):
            ids = select(q, keys, table, lengths, maximum, pos, seq, **kw)
            d = self.rows[lid]
            d["pos"].append(pos[:1].clone())
            d["q"].append(q[:1, :4].view(torch.uint8).clone())
            d["pages"].append(ids if ids.shape[1] == 512 else ids[:, :2048:4] // 4)
            self.lid = lid
            self.cache[lid] = keys, table
            return ids

        boundary.prepare = early
        idx.select_decode_tokens = oracle

    def collect(self, runner, tokens, pos, out):
        lo, hi = int(pos[0]) - 1, int(pos[-1]) + 1
        runner.clear()
        if self.ctrl:
            self.ctrl.reset_for_new_workload()
            self.ctrl.begin_sweep(1, lo, (hi-lo+3)//4)
            self.ctrl.warm_row = 0
        self.rows = {lid: defaultdict(list) for lid in bench.QSA_LAYERS}
        _, _, batch = bench.chunked_prefill_req(runner, 0, tokens[:lo].tolist(), 8192, max_new=hi-lo+1)
        if self.ctrl:
            self.ctrl.release_chunk_scratch()
            self.ctrl.prepare_decode(batch.req_pool_indices[:1].cpu().numpy(), (hi-lo+3)//4)
            self.ctrl.reset_stats()
        for token in torch.tensor(tokens[lo:hi], dtype=torch.long, device="cuda"):
            runner.decode(token.view(1), batch)
        if self.ctrl:
            torch.cuda.synchronize()
            print("NVME", json.dumps(self.ctrl.get_stats()), flush=True)
        else:
            pool = self.backend.token_to_kv_pool
            slots = self.backend.req_to_token_pool.req_to_token[batch.req_pool_indices.long()[0], :hi]
        take = torch.tensor(pos - lo, device="cuda", dtype=torch.long)
        out.mkdir(parents=True)
        for lid, rows in self.rows.items():
            d = {key: torch.cat(xs) for key, xs in rows.items()}
            lag = d["pages"][take-1]
            d = {key: x[take] for key, x in d.items()}
            if not np.array_equal(d["pos"].cpu().numpy(), pos):
                raise ValueError("Decode position mismatch")
            p, ids = d["pos"], d["pages"]
            if ids.min() < 0 or (ids > (p[:, None]-3)//4).any():
                raise ValueError("Noncausal page")
            keys, table = self.cache[lid]
            d["keys"] = keys.view(torch.uint8)[table[0].long()].reshape(-1, 128)[:hi//4].clone()
            idx = self.layers[lid].indexer
            d["gain"] = 1.0 + idx.q_layernorm.weight.float()
            d["rope"] = idx.rotary_emb.cos_sin_cache[p.long()]
            d["base"] = idx.index_qk_proj(d["h"])[0][:, :512].contiguous()
            d["lag"] = lag
            if not self.ctrl:
                # The last incomplete page is also visible to attention.
                body = (4 * ids[..., None] + torch.arange(4, device="cuda")).flatten(1)
                tail = (p[:, None] + 1) // 4 * 4 + torch.arange(3, device="cuda")
                seq = torch.cat((body, tail.masked_fill(tail > p[:, None], -1)), 1)
                k = pool.layer_router.read(lid).key()
                d["mass"] = attention_mass(d.pop("full"), k.view(torch.uint8), slots, seq, 1/16)
            if not torch.isfinite(d["mass"]).all() or (d["mass"].float().sum(-1) > 1.002).any():
                raise ValueError("Invalid decode mass")
            save_file({key: val.contiguous().cpu() for key, val in d.items()}, out / f"{lid}.safetensors")


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    rows = list(map(json.loads, args.manifest.read_text().splitlines()))
    limit = max(r["length"] for r in rows)
    conf = SimpleNamespace(mode="hbm", matrix=True, host_input=True, ssd_ngram=False,
                           fp8_linear=args.fp8_linear)
    ctrl = None
    capacity = None
    if args.nvme:
        bench.use_external_kv()
        capacity = limit + 320
        conf.mode = "offload_m0_v2"
    runner, *_ = bench.load_runner(conf, .91, capacity, 1, min(1048576, limit+1024), [])
    if args.nvme:
        ctrl = bench.MFlashCGController(runner.torch_runner, bench.load_mflash_cg_lib(),
                                        hbm_slots=786432, use_lookahead=False, adapters={})
        ctrl.set_runtime_mode()
    decoder = Decode(runner, ctrl)
    for r in rows:
        name = r["name"]
        if r["split"] != "dev":
            raise ValueError("Pair only development examples")
        with np.load(args.inputs / f"{name}.npz", allow_pickle=False) as packet:
            tokens, pos = packet["tokens"], packet["pos"]
        if (sha256(tokens.tobytes()).hexdigest() != r["sha256"] or
                sha256(pos.tobytes()).hexdigest() != r["positions_sha256"]):
            raise ValueError(name)
        pos = pos[pos > pos[-1] - args.steps]
        out = args.out / name
        decoder.collect(runner, tokens, pos, out)
        (out / "record.json").write_text(json.dumps(dict(r, sampled=len(pos))))
        print("DECODE", name, len(pos), int(pos[0]), int(pos[-1]), flush=True)
    if ctrl:
        ctrl.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fp8-linear", required=True)
    p.add_argument("--nvme", action="store_true", help="Use the preconfigured exclusive scratch target")
    p.add_argument("--steps", type=int, default=256)
    run(p.parse_args())
