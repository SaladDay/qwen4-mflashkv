#!/usr/bin/env python3
"""Isolated per-cell benchmark runner for the Strictly Lossless (--exact) 7x7 matrix
and 32K OOM boundary sweeps.

Each invocation runs inside a single GPU container with a specified (ctx, bs,
victim_gib, hbm_slots) and serializes timed decode under an exclusive host lock
so PCIe, Pinned DRAM, and NVMe SSD bandwidth remain uncontended across workers.
"""
import argparse
import fcntl
import json
import os
import shutil
import sys
import time
import traceback

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, "/work/bench")
import torch
from bench_exact_lossless import (
    DEFAULT_SO,
    build_long_prompts,
    init_sglang_runner,
    is_oom_error,
    make_req,
    timed_decode,
)

GATE_LOCK = "/nvme_tmp/locks/exact_decode_gate.lock"
ACTIVE_DECODER_FLAG = "/nvme_tmp/locks/active_nvme_decoder"


def wait_for_nvme_decoder_clear(max_wait_s: float = 20.0):
    t0 = time.time()
    while os.path.exists(ACTIVE_DECODER_FLAG) and (time.time() - t0) < max_wait_s:
        time.sleep(0.25)


def chunked_prefill_req_gated(runner, Req, SamplingParams, rid, tok_ids, chunk_size, max_new):
    n = len(tok_ids)
    c0 = min(chunk_size, n)
    wait_for_nvme_decoder_clear()
    req = make_req(Req, SamplingParams, rid, tok_ids[:c0], max_new=max_new)
    nxt, logits, batch = runner.extend([req])
    off = c0
    while off < n:
        wait_for_nvme_decoder_clear()
        c = min(chunk_size, n - off)
        req.full_untruncated_fill_ids.extend(tok_ids[off : off + c])
        req.prefix_len = off
        req.logprob_start_len = -1
        req.extend_end = len(req.full_untruncated_fill_ids)
        nxt, logits, batch = runner.extend([req])
        off += c
    return nxt, logits, batch


def save_matrix_cell(out_json: str, cell_key: str, payload: dict):
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    lock_path = out_json + ".lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        data = {"cells": {}}
        if os.path.exists(out_json):
            try:
                with open(out_json) as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {"cells": {}}
        if not isinstance(data.get("cells"), dict):
            data["cells"] = {}
        data["cells"][cell_key] = payload
        tmp = out_json + f".tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, out_json)
        fcntl.flock(lf, fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctx", type=int, required=True)
    parser.add_argument("--bs", type=int, required=True)
    parser.add_argument("--victim-gib", type=float, default=24.0)
    parser.add_argument("--hbm-slots", type=int, default=624640)
    parser.add_argument("--ssd-path", type=str, required=True)
    parser.add_argument("--out-json", type=str, default="/work/results/exact_matrix_results.json")
    parser.add_argument("--cell-key", type=str, required=True)
    parser.add_argument("--use-lookahead", action="store_true")
    parser.add_argument("--k-pre", type=int, default=256)
    parser.add_argument("--spec-bonus", type=float, default=0.35)
    parser.add_argument("--max-spec-ssd", type=int, default=1536)
    parser.add_argument("--max-gap-p1", type=int, default=0)
    parser.add_argument("--max-gap-p2", type=int, default=1)
    parser.add_argument("--mode5-direct-max-bs", type=int, default=104)
    parser.add_argument("--so-path", type=str, default=DEFAULT_SO)
    parser.add_argument("--record-oom", action="store_true")
    args = parser.parse_args()

    os.makedirs("/nvme_tmp/locks", exist_ok=True)
    with open("/work/cache/eval_data/eval_ppl.json") as f:
        ppl_data = json.load(f)
    with open("/work/cache/eval_data/train_distill.json") as f:
        distill_data = json.load(f)

    ctx = int(args.ctx)
    bs = int(args.bs)
    vgib = float(args.victim_gib)
    use_la = bool(args.use_lookahead)
    needed = bs * (ctx + 256)
    max_toks = needed + bs * 256 + 16384
    max_lblk = bs * ((ctx + 512 + 3) // 4 + 64) + 512
    num_ssd = max(10 * max_lblk + 16384, (bs * ((ctx + 128 + 3) // 4 + 64) + 8192) * 10)
    max_reqs = max(bs + 2, 4)

    rec = {
        "cell_key": args.cell_key,
        "seq_len": ctx,
        "bs": bs,
        "victim_gib": vgib,
        "hbm_slots": int(args.hbm_slots),
        "use_lookahead": use_la,
        "status": "UNKNOWN",
        "live_kv_tokens": bs * ctx,
        "qsa_kv_gb": (bs * ctx * 10240) / 1e9,
    }

    ctrl = None
    runner = None
    exit_code = 1
    try:
        runner, ctrl, _, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks,
            max_reqs=max_reqs,
            bs_capture=[1, bs] if bs > 1 else [1],
            tag=f"qwen4_m_{args.cell_key}_{args.hbm_slots}",
            ctrl_kwargs={
                "so_path": args.so_path,
                "ssd_path": args.ssd_path.encode(),
                "num_ssd_blocks": num_ssd,
                "max_logical_blks": max_lblk,
                "hbm_slots": int(args.hbm_slots),
                "exact_mode": True,
                "use_lookahead": use_la,
                "victim_gib": vgib,
                "k_pre": int(args.k_pre),
                "spec_bonus": float(args.spec_bonus),
                "max_spec_ssd": int(args.max_spec_ssd),
                "max_gap_p1": int(args.max_gap_p1),
                "max_gap_p2": int(args.max_gap_p2),
                "force_spill": 0,
                "dual_graph": use_la,
                "dual_graph_max_bs": 7 if use_la else 0,
                "mode5_direct_max_bs": int(args.mode5_direct_max_bs),
            },
        )
        actual_max_tok = int(runner.torch_runner.max_total_num_tokens)
        if actual_max_tok < needed:
            rec["status"] = "CUDA_OOM"
            rec["error"] = f"actual_max_total_num_tokens={actual_max_tok} < needed={needed}"
            exit_code = 42
        else:
            prompts = build_long_prompts(ppl_data + distill_data, bs, ctx)
            runner.clear()
            ctrl.reset_for_new_workload()
            ctrl.release_chunk_scratch()
            ctrl.next_expected_tokens = ctx
            torch.cuda.empty_cache()

            nxt_list = []
            acc_batch = None
            t_pf0 = time.perf_counter()
            for r in range(bs):
                nxt_r, _, b_r = chunked_prefill_req_gated(
                    runner, Req, SamplingParams, r, prompts[r], chunk_size=4096, max_new=64
                )
                nxt_list.append(nxt_r.reshape(1))
                if acc_batch is None:
                    acc_batch = b_r
                else:
                    acc_batch.merge_batch(b_r)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t_pf0

            import numpy as np
            res_blks = 32 if bs >= 40 else 64
            nxt = torch.cat(nxt_list, dim=0)
            req_slots_np = acc_batch.req_pool_indices[:bs].cpu().numpy().astype(np.int32)

            created_flag = False
            with open(GATE_LOCK, "w") as gf:
                fcntl.flock(gf, fcntl.LOCK_EX)
                try:
                    if bs * ctx > 2162688 or vgib < 16.0:
                        with open(ACTIVE_DECODER_FLAG, "w") as af:
                            af.write(f"{os.getpid()}\n")
                        created_flag = True

                    ctrl.release_chunk_scratch()
                    ctrl.prepare_decode(req_slots_np, reserve_decode_blks=res_blks)
                    ctrl.reset_stats()
                    t_c0 = time.perf_counter()
                    for _ in range(4):
                        nxt, _ = runner.decode(nxt, acc_batch)
                    torch.cuda.synchronize()
                    cold_ms = ((time.perf_counter() - t_c0) * 1000.0) / 4.0
                    cold_st = ctrl.get_stats(timed_steps=4)

                    perf = timed_decode(runner, ctrl, nxt, acc_batch, bs, warmup=6, steps=40)
                    ctrl.lib.mflash_cg_drain_flushes(ctrl.eng)

                    rec.update(perf)
                    rec["seq_len"] = ctx
                    rec["prefill_s"] = prefill_s
                    rec["live_kv_tokens"] = bs * ctx
                    rec["qsa_kv_gb"] = (bs * ctx * 10240) / 1e9
                    rec["cold_4step_ms"] = cold_ms
                    rec["cold_stats"] = cold_st
                    rec["status"] = "OK"
                    exit_code = 0
                finally:
                    if created_flag and os.path.exists(ACTIVE_DECODER_FLAG):
                        try:
                            os.remove(ACTIVE_DECODER_FLAG)
                        except OSError:
                            pass
                    fcntl.flock(gf, fcntl.LOCK_UN)

            ctrl.lib.mflash_cg_set_mode(ctrl.eng, 0)
            ctrl.reset_for_new_workload()
            runner.clear()

    except Exception as exc:
        if is_oom_error(exc):
            rec["status"] = "CUDA_OOM"
            exit_code = 42
        else:
            rec["status"] = f"ERROR:{type(exc).__name__}"
            exit_code = 1
        rec["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        if ctrl is not None:
            try:
                ctrl.destroy()
            except Exception:
                pass

    if rec["status"] == "OK" or (rec["status"] == "CUDA_OOM" and args.record_oom) or exit_code == 1:
        save_matrix_cell(args.out_json, args.cell_key, rec)

    if rec["status"] == "CUDA_OOM" and os.path.exists(args.ssd_path):
        try:
            st = os.stat(args.ssd_path)
            if st.st_size > 40 * (1024 ** 3):
                os.remove(args.ssd_path)
        except OSError:
            pass

    print(
        f"[cell {args.cell_key} hbm={args.hbm_slots}] status={rec['status']} "
        f"tot={rec.get('total_tps', '-')} mode={rec.get('stats', {}).get('mode', '-')} "
        f"vram={rec.get('vram_used_mib', '-')} err={rec.get('error', '')}",
        flush=True,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
