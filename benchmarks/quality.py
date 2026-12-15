"""Forced continuation NLL and post-reselection attention. Never use these runs for timing."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import bench_fullcard_sglang as bench
from capture import attention_mass
from prompt_batch import load_batch, sha
from measure import metrics, present


# Stop early enough that the last probed tail is on disk after step 255.
STEPS = range(17, 256, 15)


class ObservedController(bench.MFlashCGController):
    """Keep the reference selector and its workspace out of performance graphs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        size = len(self.row_ids)
        self.native = torch.empty((10, size, 512), dtype=torch.int32, device="cuda")
        self.selected = torch.empty_like(self.native)
        self.query = torch.empty((10, size, 16, 256), dtype=torch.bfloat16, device="cuda")
        self.record = []
        for lid in bench.QSA_LAYERS:
            self.observe_index(self.layers[lid].indexer, lid)
        attend = self.sparse_qsa

        def observe_query(q, *a, **kw):
            full = q.reshape(-1, 16, 256)
            self.query[self.index, :len(full)].copy_(full)
            return attend(q, *a, **kw)

        self.sparse_qsa = observe_query

    def observe_index(self, idx, lid):
        project = idx.project_qk
        forward = idx._forward_impl
        i = bench.QSA_TO_IDX[lid]

        def store_q(*a, **kw):
            result = project(*a, **kw)
            self.q = result[0]
            return result

        def observe(hidden_states, positions, forward_batch, indexer_metadata, *a, **kw):
            selected = forward(hidden_states, positions, forward_batch, indexer_metadata, *a, **kw)
            if forward_batch.forward_mode.is_decode():
                meta = indexer_metadata
                seq = meta.get_seqlens_int32()[:len(selected)]
                native = idx.select_decode_tokens(
                    self.q, *meta.get_decode_mqa_inputs(lid), seq-1, seq, defer_expansion=True)
                self.native[i, :len(selected)].copy_(native)
                self.selected[i, :len(selected)].copy_(selected)
                self.index = i
            return selected

        idx.project_qk = store_q
        idx._forward_impl = observe

    def snapshot(self, bs):
        self.record.append(tuple(x[:, :bs].cpu() for x in (self.native, self.selected, self.query)))

    def measure(self, req, layer, native, selected, q):
        # Only read the union of the native pages and their partial tails. The
        # reference is conditioned on the actual state reached in this run.
        pos = torch.tensor(STEPS, device="cuda") + self.next_expected_tokens - 1
        for pages in (native, selected):
            if ((pages < 0).any() or (pages >= (pos[:, None]+1)//4).any()
                    or (pages.sort(1).values.diff(dim=1) == 0).any()):
                raise ValueError("Invalid QSA selection")
        all_ids = torch.cat([native, (pos//4).int()[:, None]], dim=1)
        ids, inverse = all_ids.unique(return_inverse=True)
        source = ids.cpu().numpy()
        raw = torch.empty((len(ids), 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
        read = self.lib.mflash_cg_read_prefill_to_gpu
        rc = read(self.eng, int(req), layer, source.ctypes.data, len(ids), raw.data_ptr())
        if rc:
            raise RuntimeError(f"QSA replay read failed: {rc}")
        k = raw.flatten(0, 1)[:, 0]
        slots = torch.arange(len(k), device="cuda")
        tokens = (inverse.long()[..., None] * 4 + torch.arange(4, device="cuda")).flatten(1)
        valid = 2048 + (pos+1) % 4
        tokens.masked_fill_(torch.arange(2052, device="cuda") >= valid[:, None], -1)
        mass = attention_mass(q, k, slots, tokens, 1/16).float()
        result = metrics(dict(pos=pos, pages=native, mass=mass), selected)
        # Measure actual selection, including any page completed at this step.
        result["total_mass"] = 1 - (mass * ~present(native, selected)).sum(1)
        values = torch.stack(list(result.values()), dim=1)
        if not torch.isfinite(values).all() or (values < -.002).any() or (values > 1.002).any():
            raise ValueError("Invalid reconstructed mass")
        return result.keys(), values.tolist()

    def score(self, slots, output):
        if len(self.record) != len(STEPS):
            raise ValueError("Incomplete QSA snapshots")
        data = [torch.stack(items) for items in zip(*self.record, strict=True)]
        with output.open("x") as f:
            writer = csv.writer(f, lineterminator="\n")
            for i, lid in enumerate(bench.QSA_LAYERS):
                for row, req in enumerate(slots):
                    keys, values = self.measure(req, i, *(x[:, i, row].cuda() for x in data))
                    if not i and not row:
                        writer.writerow(["layer", "row", "step", *keys])
                    for step, stats in zip(STEPS, values, strict=True):
                        writer.writerow([lid, row, step, *stats])
        self.record.clear()
        bench.check_engine(self.lib, self.eng)


def trace(runner, ctrl, batch, targets):
    """Trace 40 CUDA graph steps. Time a separate interval after collection stops."""
    def segment(steps):
        ctrl.reset_stats()
        torch.cuda.synchronize()
        times, outputs = [], []
        for step in steps:
            start = time.perf_counter()
            nxt, _ = runner.decode(targets[step-1], batch)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
            outputs.append(nxt.clone())
        torch.cuda.synchronize()
        return dict(stats=ctrl.get_stats(), times_ms=times,
                    output_sha256=sha(torch.stack(outputs).cpu().numpy().tobytes()))

    segment(range(1, 51))
    torch.cuda.cudart().cudaProfilerStart()
    profiled = segment(range(51, 91))
    torch.cuda.cudart().cudaProfilerStop()
    segment(range(91, 101))
    timed = segment(range(101, 256))
    return dict(profiled=profiled, timed=timed)


@torch.inference_mode()
def run(args):
    n, bs = args.context, args.batch
    prompts, records = load_batch(args.inputs, bs, n)
    hbm = args.mode == "hbm"
    learned = args.mode == "offload_m3_v2"
    measured = learned or args.mode == "offload_prev"
    if args.trace and (not learned or args.wave):
        raise ValueError("Trace a single batch with L-3 prefetch")
    holder = {}
    args.matrix, args.host_input, args.ssd_ngram = True, True, False
    if not hbm:
        heads = bench.load_adapters(os.environ["MFLASHKV_ADAPTER_PATH"]) if learned else {}
        if measured and not args.trace:
            bench.MFlashCGController = ObservedController
        bench.apply_mflash_noop_patches(holder, args.hbm_slots, measured, heads,
                                       residency_bonus=args.bonus if measured else 0.)
    width = min(args.wave or bs, bs)
    sizes = sorted({1, width, (bs-1) % width + 1})
    runner, *_ = bench.load_runner(args, args.fraction, None if hbm else width * (n+320),
                                   width, min(1048576, n+1024), sizes)
    ctrl = holder.get("ctrl")
    tr = runner.torch_runner
    if set(sizes) - set(tr.decode_cuda_graph_runner.capture_bs) or width * (n+320) > tr.max_total_num_tokens:
        raise ValueError("Uncaptured or infeasible batch")
    output = Path(os.environ["MFLASHKV_OUT_JSON"])
    stats = []
    for start in range(0, bs, width):
        rows = records[start:start+width]
        b = len(rows)
        targets = torch.tensor([r["target_ids"] for r in rows], device="cuda", dtype=torch.long).T.contiguous()
        if targets.shape != (256, b):
            raise ValueError("Expected 256 reference tokens")
        _, batch, _, _ = bench.prefill_batch(runner, ctrl, prompts[start:start+b], b, n, args.chunk, 256)
        if args.trace:
            replay = trace(runner, ctrl, batch, targets)
            ctrl.close()
            with output.open("x") as f:
                json.dump(dict(context=n, batch=bs, slots=args.hbm_slots, bonus=args.bonus,
                               prompts=[r["sha256"] for r in rows],
                               target_sha256=sha(targets.cpu().numpy().tobytes()), **replay), f)
            return
        if ctrl:
            ctrl.reset_stats()
        losses = []
        for step in range(1, 256):
            _, logits = runner.decode(targets[step-1], batch)
            loss = torch.nn.functional.cross_entropy(logits[:b].float(), targets[step], reduction="none")
            losses.append(loss)
            if measured and step in STEPS:
                ctrl.snapshot(b)
        for row, cost in zip(rows, torch.stack(losses).T.tolist(), strict=True):
            row["nll"] = cost
            row["target_sha256"] = sha(np.asarray(row.pop("target_ids"), dtype="<i4").tobytes())
        if ctrl:
            stats.append(ctrl.get_stats())
        if measured:
            slots = batch.req_pool_indices[:b].cpu().tolist()
            ctrl.score(slots, output.with_suffix(f".attention-{start}.csv"))
        print("FORCED", n, start, b, flush=True)
    if ctrl:
        ctrl.close()
    result = dict(mode=args.mode, context=n, batch=bs, wave=width, chunk=args.chunk,
                  fp8_linear=bool(args.fp8_linear), slots=args.hbm_slots if ctrl else 0,
                  bonus=args.bonus if measured else 0., stats=stats, rows=records,
                  ppl=float(np.exp(np.mean([r["nll"] for r in records]))))
    with output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("PPL", result["ppl"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("hbm", "offload_prev", "offload_m3_v2", "offload_m0_v2"), required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--wave", type=int)
    p.add_argument("--fp8-linear")
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--fraction", type=float, default=.94)
    p.add_argument("--hbm-slots", type=int, default=917504)
    p.add_argument("--bonus", type=float, default=.15)
    p.add_argument("--trace", action="store_true", help="Measure overlap instead of quality")
    run(p.parse_args())
