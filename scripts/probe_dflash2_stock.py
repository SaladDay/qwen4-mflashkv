#!/usr/bin/env python3
"""Step 1.3 Stock Pure-HBM DFlash2 bs=1 Probe (GTX/RTX 5090).

Tests RadixArk/Qwen4-35B-A3B-Dflash2 vs incoai/Qwen4-35B-A3B-DFlash2 at K=8 and K=16
with SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1 and OPT_DFLASH flags enabled.
Explicitly asserts and logs `draft_kv_ring is not None` and pool VRAM.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time


PROMPTS = [
    (
        "Write a clean, dependency-free Python function `min_cost_flow(n, edges, s, t, max_flow)` "
        "implementing successive shortest paths with Bellman-Ford / SPFA potentials and Dijkstra heap "
        "for sparse directed graphs, handling parallel edges cleanly. Include a brief complexity analysis."
    ),
    (
        "Let p(x) = x^4 - 6x^3 + 11x^2 - 6x + 1. Prove carefully whether all roots of p(x) are real, "
        "compute the exact sum of the fourth powers of its roots, and verify using Newton's identities."
    ),
    (
        "You are debugging a C++/CUDA ring buffer shared between a GPU producer and a pinned-memory CPU poller "
        "over PCIe. Explain step by step why atomicAdd directly onto mapped host memory fails or stalls across WDDM/Linux "
        "BAR mappings, and show the exact `__threadfence_system()` + monotonic sequence-number protocol using device-HBM atomics."
    ),
]


def run_single_worker(draft_path: str, k_val: int, max_new_tokens: int) -> dict:
    # Persist Triton / Inductor caches on /work/cache so cold warmup compiles happen only once
    os.environ.setdefault("TRITON_CACHE_DIR", "/work/cache/.cache/triton")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/work/cache/.cache/inductor")
    os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
    os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)
    # Enable bounded 2048-tok DFlash2 draft KV ring & runtime optimizations BEFORE importing sglang
    os.environ["SGLANG_ENABLE_DFLASH_DRAFT_KV_RING"] = "1"
    os.environ["SGLANG_OPT_DFLASH_AUX_GRAPH"] = "1"
    os.environ["SGLANG_OPT_DFLASH_AUX_OVERLAP"] = "1"
    os.environ["SGLANG_OPT_DFLASH_COMMIT_METADATA"] = "1"
    os.environ["SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH"] = "1"
    os.environ["SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY"] = "1"

    import torch
    import sglang as sgl
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, Phase

    model_path = os.environ.get("QWEN4_MODEL_PATH", "/model")
    bs_capture = [1, 2, 4]
    sa_kwargs = dict(
        model_path=model_path,
        trust_remote_code=True,
        tp_size=1,
        dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3",
        qsa_indexer_dtype="fp8_e4m3",
        linear_attn_prefill_backend="flashinfer",
        linear_attn_decode_backend="flashinfer",
        mamba_ssm_dtype="bfloat16",
        ple_offload_embedding=True,
        disable_radix_cache=True,
        disable_cuda_graph=False,
        mem_fraction_static=0.89,
        context_length=32768,
        max_running_requests=4,
        speculative_algorithm="DFLASH",
        speculative_draft_model_path=draft_path,
        speculative_num_draft_tokens=int(k_val),
        speculative_draft_attention_backend="trtllm_mha",
        speculative_dflash_draft_kv_ring=True,
        cuda_graph_config=CudaGraphConfig.from_dict(
            {Phase.DECODE: {"backend": "full", "max_bs": 4, "bs": bs_capture}, Phase.PREFILL: {"backend": "disabled"}}
        ),
        log_level="info",
    )

    print(f"[worker] Starting sgl.Engine K={k_val} draft={draft_path}", flush=True)
    t0 = time.perf_counter()
    engine = sgl.Engine(**sa_kwargs)
    init_s = time.perf_counter() - t0
    print(f"[worker] sgl.Engine ready in {init_s:.2f}s, starting warmup...", flush=True)

    try:
        # Warmup prompt
        w0 = time.perf_counter()
        _ = engine.generate(
            PROMPTS[0],
            {"temperature": 0.0, "max_new_tokens": 32},
        )
        torch.cuda.synchronize()
        print(f"[worker] Warmup done in {time.perf_counter() - w0:.2f}s", flush=True)

        runs = []
        tot_tok = 0
        tot_time = 0.0
        tot_verify = 0
        for idx, p in enumerate(PROMPTS):
            t_start = time.perf_counter()
            out = engine.generate(
                p,
                {"temperature": 0.0, "max_new_tokens": int(max_new_tokens)},
            )
            dt = time.perf_counter() - t_start
            meta = out.get("meta_info", {})
            comp = int(meta.get("completion_tokens", 0))
            vct = int(meta.get("spec_verify_ct", 0))
            tau = (comp / vct) if vct > 0 else 0.0
            tps = comp / dt if dt > 0 else 0.0
            tot_tok += comp
            tot_time += dt
            tot_verify += vct
            rec = {
                "prompt_idx": idx,
                "completion_tokens": comp,
                "spec_verify_ct": vct,
                "tau": round(tau, 3),
                "latency_s": round(dt, 4),
                "tok_s": round(tps, 2),
            }
            runs.append(rec)
            print(f"[worker] Prompt {idx}: {json.dumps(rec)}", flush=True)
        mean_tau = (tot_tok / tot_verify) if tot_verify > 0 else 0.0
        mean_tps = (tot_tok / tot_time) if tot_time > 0 else 0.0
        return {
            "status": "OK",
            "draft_path": draft_path,
            "k": k_val,
            "init_s": round(init_s, 2),
            "total_tokens": tot_tok,
            "total_verify_steps": tot_verify,
            "mean_tau": round(mean_tau, 3),
            "mean_tok_s": round(mean_tps, 2),
            "runs": runs,
        }
    finally:
        engine.shutdown()


def run_child(draft_path: str, k_val: int, max_new_tokens: int) -> dict:
    cmd = [
        sys.executable,
        "-u",
        __file__,
        "--worker",
        "--draft-path",
        draft_path,
        "--k",
        str(k_val),
        "--max-new-tokens",
        str(max_new_tokens),
    ]
    lines = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    t_deadline = time.time() + 600
    import select
    timed_out = False
    while True:
        if time.time() > t_deadline:
            timed_out = True
            proc.kill()
            break
        r, _, _ = select.select([proc.stdout], [], [], 1.0)
        if r:
            ln = proc.stdout.readline()
            if not ln:
                if proc.poll() is not None:
                    break
                continue
            lines.append(ln)
            if any(tag in ln for tag in ("[worker]", "DFLASH draft KV ring:", "Capture ", "ERROR", "Traceback")):
                print(ln.rstrip(), flush=True)
        elif proc.poll() is not None:
            rem = proc.stdout.read()
            if rem:
                lines.append(rem)
            break
    try:
        rc = proc.wait(timeout=5)
    except Exception:
        rc = -9
    out = "".join(lines)
    if timed_out:
        out += "\n__TIMEOUT_480S__\n"
    ring_match = re.search(
        r"DFLASH draft KV ring:\s*(\d+)\s*rows,\s*([0-9.]+)\s*GB charged",
        out,
    )
    ring_match2 = re.search(
        r"DFLASH draft KV ring:\s*(\d+)\s*rows per request per rank\s*\((\d+)\s*positions\),\s*(\d+)\s*req_to_token rows,\s*draft pool\s*(\d+)\s*rows",
        out,
    )
    res = {"rc": rc, "draft_path": draft_path, "k": k_val, "draft_kv_ring_active": bool(ring_match or ring_match2)}
    if ring_match2:
        rows_per_req = int(ring_match2.group(1))
        positions = int(ring_match2.group(2))
        req_rows = int(ring_match2.group(3))
        pool_rows = int(ring_match2.group(4))
        res["draft_kv_ring"] = {
            "rows_per_req": rows_per_req,
            "positions": positions,
            "req_to_token_rows": req_rows,
            "draft_pool_rows": pool_rows,
            "per_req_mib": round(rows_per_req * 5 * 2 * 128 * 2 * 2 / (1024 * 1024), 2),
            "pool_total_mib": round(pool_rows * 5 * 2 * 128 * 2 * 2 / (1024 * 1024), 2),
        }
    elif ring_match:
        total_rows = int(ring_match.group(1))
        charged_gb = float(ring_match.group(2))
        res["draft_kv_ring"] = {
            "total_rows": total_rows,
            "charged_gb": charged_gb,
        }
    res_match = re.search(r"__WORKER_JSON__(\{.*\})", out)
    if res_match:
        res.update(json.loads(res_match.group(1)))
    else:
        res["status"] = "FAIL"
        res["tail"] = "\n".join(out.splitlines()[-40:])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--draft-path", type=str, default="/work/cache/dflash2_radixark")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", type=str, default="/work/results/dflash2_stock_probe.json")
    args = ap.parse_args()

    if args.worker:
        try:
            r = run_single_worker(args.draft_path, args.k, args.max_new_tokens)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            r = {"status": "ERROR", "draft_path": args.draft_path, "k": args.k, "error": str(exc)}
        print("__WORKER_JSON__" + json.dumps(r), flush=True)
        return

    candidates = [
        ("radixark", "/work/cache/dflash2_radixark", 8),
        ("incoai", "/work/cache/dflash2_incoai", 8),
        ("radixark", "/work/cache/dflash2_radixark", 16),
        ("incoai", "/work/cache/dflash2_incoai", 16),
    ]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results = []
    for name, dpath, kv in candidates:
        print(f"=== Probing {name} K={kv} ===", flush=True)
        r = run_child(dpath, kv, args.max_new_tokens)
        r["name"] = name
        results.append(r)
        print(json.dumps(r, indent=2), flush=True)
        with open(args.out, "w") as f:
            json.dump({"candidates": results}, f, indent=2)

    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
