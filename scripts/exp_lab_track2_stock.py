#!/usr/bin/env python3
"""Track 2 Exploratory Lab (GPU 1): Stock DFlash2 Ablations, Stage Breakdown & Online FP8 Draft.

Strictly isolated to GPU 1 (`CUDA_VISIBLE_DEVICES=1 taskset -c 24-31,88-95`).
Measures:
  1. Per-round CUDA-Event latency breakdown (zero mid-run sync):
     `draft_fwd_ms`, `draft_sample_ms`, `target_verify_ms`, `accept_aux_ms`, `round_ms`.
  2. A/B ablations on `dflash2_incoai` (K=8, 4 coding/math/refactor prompts):
     - `baseline_trtllm_5opt`: trtllm_mha + 5 mainline SGLANG_OPT_DFLASH_* flags
     - `no_opt_trtllm`: trtllm_mha + all SGLANG_OPT_DFLASH_* = 0
     - `mega_opt_trtllm`: trtllm_mha + NV_MEGA_RUNTIME + K31_GB + SM120_NVFP4_PHASE_LAYOUT
     - `flashinfer_5opt`: draft_attention_backend="flashinfer" + 5 OPT_DFLASH_*
     - `ragged_cap_accept`: trtllm_mha + 5 OPT_DFLASH_* + SGLANG_RAGGED_VERIFY_MODE=cap-accept
     - `online_fp8_draft`: trtllm_mha + 5 OPT_DFLASH_* + online Fp8Config on DFlash2DraftModel
"""

import argparse
import functools
import json
import os
import re
import select
import statistics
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
    (
        "Refactor the following Python function into a unified diff patch that adds thread-safe LRU eviction "
        "with an explicit byte budget without changing the public signature:\n"
        "```python\n"
        "class BlockCache:\n"
        "    def __init__(self, max_slots: int):\n"
        "        self.max_slots = max_slots\n"
        "        self.store = {}\n"
        "    def get(self, key: int):\n"
        "        return self.store.get(key)\n"
        "    def put(self, key: int, val: bytes):\n"
        "        if len(self.store) >= self.max_slots and key not in self.store:\n"
        "            oldest = next(iter(self.store))\n"
        "            del self.store[oldest]\n"
        "        self.store[key] = val\n"
        "```\n"
        "Output the refactored code and concise unified diff."
    ),
]


CASE_SPECS = {
    "baseline_trtllm_5opt": {
        "draft_attn_backend": "trtllm_mha",
        "opt_mode": "5opt",
        "online_fp8_draft": False,
        "env": {},
    },
    "no_opt_trtllm": {
        "draft_attn_backend": "trtllm_mha",
        "opt_mode": "none",
        "online_fp8_draft": False,
        "env": {},
    },
    "mega_opt_trtllm": {
        "draft_attn_backend": "trtllm_mha",
        "opt_mode": "mega",
        "online_fp8_draft": False,
        "env": {
            "SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION": "1",
            "SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION": "1",
            "SGLANG_OPT_SM120_NVFP4_PHASE_LAYOUT": "1",
        },
    },
    "flashinfer_5opt": {
        "draft_attn_backend": "flashinfer",
        "opt_mode": "5opt",
        "online_fp8_draft": False,
        "env": {},
    },
    "fa4_5opt": {
        "draft_attn_backend": "fa4",
        "opt_mode": "5opt",
        "online_fp8_draft": False,
        "env": {},
    },
    "ragged_cap_accept": {
        "draft_attn_backend": "trtllm_mha",
        "opt_mode": "5opt",
        "online_fp8_draft": False,
        "env": {
            "SGLANG_RAGGED_VERIFY_MODE": "cap-accept",
        },
    },
    "online_fp8_draft": {
        "draft_attn_backend": "trtllm_mha",
        "opt_mode": "5opt",
        "online_fp8_draft": True,
        "env": {},
    },
}


def _configure_env(case_cfg: dict):
    os.environ["TRITON_CACHE_DIR"] = "/work/cache/.cache/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/work/cache/.cache/inductor"
    os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
    os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)

    os.environ["SGLANG_ENABLE_DFLASH_DRAFT_KV_RING"] = "1"
    opt_mode = case_cfg["opt_mode"]
    five_flags = [
        "SGLANG_OPT_DFLASH_AUX_GRAPH",
        "SGLANG_OPT_DFLASH_AUX_OVERLAP",
        "SGLANG_OPT_DFLASH_COMMIT_METADATA",
        "SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH",
        "SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY",
    ]
    if opt_mode == "none":
        for fl in five_flags:
            os.environ[fl] = "0"
    elif opt_mode in ("5opt", "mega"):
        for fl in five_flags:
            os.environ[fl] = "1"

    for k, v in case_cfg.get("env", {}).items():
        os.environ[k] = str(v)


def _install_online_fp8_draft_patch():
    """Unlock online Fp8Config dynamic quantization on DFlash2DraftModel linear layers."""
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.models.dflash import DFlash2DraftModel, DFlashDraftModel

    def _fp8_own_qc(_cfg=None):
        return Fp8Config(is_checkpoint_fp8_serialized=False)

    DFlashDraftModel.supports_quantization = True
    DFlashDraftModel.own_quant_config = staticmethod(_fp8_own_qc)
    DFlash2DraftModel.supports_quantization = True
    DFlash2DraftModel.own_quant_config = staticmethod(_fp8_own_qc)
    # Fused context KV assumes dense BF16 qkv_proj weights; allow clean fallback to qkv_proj.
    DFlash2DraftModel.supports_fused_context_kv = False


def _install_stage_profiler(prof_path: str):
    """Attach zero-sync CUDA-Event timing around DFlashWorkerV2 draft & verify inside sglang::scheduler."""
    import torch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    prof = {
        "enabled": False,
        "records": [],
        "draft_weight_mib": None,
        "draft_model_quant": None,
        "draft_attn_backend": None,
    }

    orig_alloc = ModelRunner.alloc_memory_pool

    @functools.wraps(orig_alloc)
    def _wrap_alloc(self, *args, **kwargs):
        res = orig_alloc(self, *args, **kwargs)
        rp = getattr(self, "req_to_token_pool", None)
        if not getattr(self, "is_draft_worker", False) and rp is not None and callable(getattr(rp, "free", None)) and not getattr(rp, "_exp_lab_t2_free", False):
            orig_free = rp.free

            @functools.wraps(orig_free)
            def _wrap_free(free_index, *a, **kw):
                r = orig_free(free_index, *a, **kw)
                if prof["records"]:
                    torch.cuda.synchronize()
                    summary = _summarize_prof(prof)
                    summary["draft_weight_mib"] = prof["draft_weight_mib"]
                    summary["draft_model_quant"] = prof["draft_model_quant"]
                    tmp = prof_path + ".tmp"
                    with open(tmp, "w") as f:
                        json.dump(summary, f)
                    os.replace(tmp, prof_path)
                    prof["records"].clear()
                return r

            rp.free = _wrap_free
            rp._exp_lab_t2_free = True
        return res

    ModelRunner.alloc_memory_pool = _wrap_alloc

    orig_init = DFlashWorkerV2.__init__
    orig_fwd = DFlashWorkerV2.forward_batch_generation

    @functools.wraps(orig_init)
    def _wrap_init(self, *args, **kwargs):
        res = orig_init(self, *args, **kwargs)
        dm = getattr(self, "draft_model", None)
        if dm is not None:
            param_bytes = sum(p.numel() * p.element_size() for p in dm.parameters())
            buf_bytes = sum(b.numel() * b.element_size() for b in dm.buffers())
            prof["draft_weight_mib"] = round((param_bytes + buf_bytes) / (1024.0 ** 2), 2)
            q_layers = sum(1 for _, m in dm.named_modules() if getattr(m, "quant_method", None) is not None)
            prof["draft_model_quant"] = {"quantized_modules": q_layers}

        dmr = getattr(self, "draft_model_runner", None)
        tw = getattr(self, "target_worker", None)
        if dmr is not None and tw is not None and not getattr(self, "_exp_lab_prof_wrapped", False):
            orig_dmr_fwd = dmr.forward
            orig_tw_fwd = tw.forward_batch_generation

            @functools.wraps(orig_dmr_fwd)
            def _wrap_dmr_fwd(fb, *a, **kw):
                cur = prof.get("_cur")
                if cur is not None and prof["enabled"]:
                    cur["d0"] = torch.cuda.Event(enable_timing=True)
                    cur["d1"] = torch.cuda.Event(enable_timing=True)
                    cur["d0"].record()
                    out = orig_dmr_fwd(fb, *a, **kw)
                    cur["d1"].record()
                    return out
                return orig_dmr_fwd(fb, *a, **kw)

            @functools.wraps(orig_tw_fwd)
            def _wrap_tw_fwd(*a, **kw):
                cur = prof.get("_cur")
                is_verify = bool(kw.get("is_verify", False))
                if cur is not None and prof["enabled"] and is_verify:
                    cur["v0"] = torch.cuda.Event(enable_timing=True)
                    cur["v1"] = torch.cuda.Event(enable_timing=True)
                    cur["v0"].record()
                    out = orig_tw_fwd(*a, **kw)
                    cur["v1"].record()
                    return out
                return orig_tw_fwd(*a, **kw)

            dmr.forward = _wrap_dmr_fwd
            tw.forward_batch_generation = _wrap_tw_fwd
            self._exp_lab_prof_wrapped = True
        return res

    @functools.wraps(orig_fwd)
    def _wrap_fwd(self, batch, *args, **kwargs):
        is_dec = (
            not batch.forward_mode.is_extend()
            and not batch.is_extend_in_batch
            and not batch.forward_mode.is_idle()
        )
        if not is_dec:
            return orig_fwd(self, batch, *args, **kwargs)
        prof["enabled"] = True
        cur = {
            "r0": torch.cuda.Event(enable_timing=True),
            "r1": torch.cuda.Event(enable_timing=True),
        }
        prof["_cur"] = cur
        cur["r0"].record()
        try:
            return orig_fwd(self, batch, *args, **kwargs)
        finally:
            cur["r1"].record()
            prof["_cur"] = None
            if "d0" in cur and "v0" in cur:
                prof["records"].append(cur)

    DFlashWorkerV2.__init__ = _wrap_init
    DFlashWorkerV2.forward_batch_generation = _wrap_fwd
    return prof


def _summarize_prof(prof: dict) -> dict:
    recs = prof["records"]
    if not recs:
        return {"steps": 0}
    round_ms, draft_ms, sample_ms, verify_ms, accept_ms = [], [], [], [], []
    for c in recs:
        try:
            r = c["r0"].elapsed_time(c["r1"])
            d = c["d0"].elapsed_time(c["d1"])
            s = c["d1"].elapsed_time(c["v0"])
            v = c["v0"].elapsed_time(c["v1"])
            a = c["v1"].elapsed_time(c["r1"])
            round_ms.append(r)
            draft_ms.append(d)
            sample_ms.append(s)
            verify_ms.append(v)
            accept_ms.append(a)
        except Exception:
            pass
    if not round_ms:
        return {"steps": 0}
    return {
        "steps": len(round_ms),
        "round_p50_ms": round(statistics.median(round_ms), 3),
        "round_mean_ms": round(sum(round_ms) / len(round_ms), 3),
        "draft_fwd_p50_ms": round(statistics.median(draft_ms), 3),
        "draft_sample_p50_ms": round(statistics.median(sample_ms), 3),
        "target_verify_p50_ms": round(statistics.median(verify_ms), 3),
        "accept_aux_p50_ms": round(statistics.median(accept_ms), 3),
        "draft_total_share_pct": round(
            100.0 * (statistics.median(draft_ms) + statistics.median(sample_ms)) / max(1e-6, statistics.median(round_ms)),
            1,
        ),
    }


def _query_gpu1_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, tot_b = torch.cuda.mem_get_info(0)
                return int((tot_b - free_b) // (1024 * 1024))
        except Exception:
            pass
        return -1


def run_worker(case_name: str, draft_path: str, k_val: int, max_new_tokens: int) -> dict:
    import tempfile
    case_cfg = CASE_SPECS[case_name]
    _configure_env(case_cfg)
    hook_dir = tempfile.mkdtemp(prefix="exp_lab_t2_hook_")
    prof_path = os.path.join(hook_dir, "prof.json")
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(hook_dir, "sitecustomize.py"), "w") as f:
        f.write(
            f"""import os, sys
if os.environ.get("EXP_LAB_T2_SCHED_HOOK", "0") == "1":
    _s = {repr(scripts_dir)}
    if _s not in sys.path:
        sys.path.insert(0, _s)
    import exp_lab_track2_stock as _t2
    if {repr(bool(case_cfg.get("online_fp8_draft", False)))}:
        _t2._install_online_fp8_draft_patch()
    _t2._install_stage_profiler({repr(prof_path)})
"""
        )
    os.environ["EXP_LAB_T2_SCHED_HOOK"] = "1"
    prev_pp = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = f"{hook_dir}:{scripts_dir}" + (f":{prev_pp}" if prev_pp else "")

    import sglang as sgl
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, Phase

    model_path = os.environ.get("QWEN4_MODEL_PATH", "/model")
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
        speculative_draft_attention_backend=case_cfg["draft_attn_backend"],
        speculative_dflash_draft_kv_ring=True,
        cuda_graph_config=CudaGraphConfig.from_dict(
            {Phase.DECODE: {"backend": "full", "max_bs": 4, "bs": [1, 2, 4]}, Phase.PREFILL: {"backend": "disabled"}}
        ),
        log_level="info",
    )

    print(f"[lab_t2] Starting {case_name} backend={case_cfg['draft_attn_backend']} fp8_draft={case_cfg['online_fp8_draft']}", flush=True)
    t0 = time.perf_counter()
    engine = sgl.Engine(**sa_kwargs)
    init_s = time.perf_counter() - t0
    vram_after_init_mib = _query_gpu1_mib()

    try:
        _ = engine.generate(PROMPTS[0], {"temperature": 0.0, "max_new_tokens": 32})

        runs = []
        tot_tok = 0
        tot_time = 0.0
        tot_verify = 0
        draft_w_mib = None
        draft_quant = None
        for idx, p in enumerate(PROMPTS):
            if os.path.exists(prof_path):
                os.remove(prof_path)
            ts = time.perf_counter()
            out = engine.generate(p, {"temperature": 0.0, "max_new_tokens": int(max_new_tokens), "ignore_eos": True})
            dt = time.perf_counter() - ts
            bk = {"steps": 0}
            for _ in range(20):
                if os.path.exists(prof_path):
                    try:
                        with open(prof_path, "r") as pf:
                            bk = json.load(pf)
                        draft_w_mib = bk.pop("draft_weight_mib", draft_w_mib)
                        draft_quant = bk.pop("draft_model_quant", draft_quant)
                        break
                    except Exception:
                        pass
                time.sleep(0.05)

            meta = out.get("meta_info", {})
            comp = int(meta.get("completion_tokens", 0))
            vct = int(meta.get("spec_verify_ct", 0))
            tau = (comp / vct) if vct > 0 else 0.0
            tps = (comp / dt) if dt > 0 else 0.0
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
                "breakdown": bk,
                "text_head": out.get("text", "")[:120],
            }
            runs.append(rec)
            print(f"[lab_t2] {case_name} p{idx}: tok_s={rec['tok_s']} tau={rec['tau']} bk={bk}", flush=True)

        return {
            "status": "OK",
            "case": case_name,
            "draft_attn_backend": case_cfg["draft_attn_backend"],
            "online_fp8_draft": bool(case_cfg["online_fp8_draft"]),
            "init_s": round(init_s, 2),
            "vram_after_init_mib": vram_after_init_mib,
            "draft_weight_mib": draft_w_mib,
            "draft_model_quant": draft_quant,
            "total_tokens": tot_tok,
            "total_verify_steps": tot_verify,
            "mean_tau": round(tot_tok / tot_verify, 3) if tot_verify > 0 else 0.0,
            "mean_tok_s": round(tot_tok / tot_time, 2) if tot_time > 0 else 0.0,
            "runs": runs,
        }
    finally:
        engine.shutdown()


def run_child(case_name: str, draft_path: str, k_val: int, max_new_tokens: int) -> dict:
    cmd = [
        sys.executable,
        "-u",
        __file__,
        "--worker",
        "--case",
        case_name,
        "--draft-path",
        draft_path,
        "--k",
        str(k_val),
        "--max-new-tokens",
        str(max_new_tokens),
    ]
    lines = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    t_deadline = time.time() + 480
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
            if any(t in ln for t in ("[lab_t2]", "Load weight end.", "DFLASH draft KV ring:", "Initialized DFLASH", "ERROR", "Traceback")):
                print(ln.rstrip(), flush=True)
        elif proc.poll() is not None:
            rem = proc.stdout.read()
            if rem:
                lines.append(rem)
            break
    try:
        rc = proc.wait(timeout=10)
    except Exception:
        rc = -9
    out = "".join(lines)
    m = re.search(r"__LAB_T2_JSON__(\{.*\})", out)
    res = {"case": case_name, "rc": rc, "timed_out": timed_out}
    # Parse draft Load weight mem usage from SGLang logs
    draft_mem = re.findall(r"type=DFlash2DraftModel,\s*avail mem=([0-9.]+)\s*GB,\s*mem usage=([0-9.]+)\s*GB", out)
    if draft_mem:
        res["draft_avail_mem_gb"] = float(draft_mem[-1][0])
        res["draft_mem_usage_gb"] = float(draft_mem[-1][1])
    if m:
        res.update(json.loads(m.group(1)))
    else:
        res["status"] = "FAIL"
        res["tail"] = "\n".join(out.splitlines()[-40:])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--case", type=str, default="baseline_trtllm_5opt")
    ap.add_argument("--cases", type=str, default="baseline_trtllm_5opt,no_opt_trtllm,mega_opt_trtllm,flashinfer_5opt,ragged_cap_accept,online_fp8_draft")
    ap.add_argument("--draft-path", type=str, default="/work/cache/dflash2_incoai")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--out", type=str, default="/work/results/exp_lab_track2_stock.json")
    args = ap.parse_args()

    if args.worker:
        try:
            r = run_worker(args.case, args.draft_path, args.k, args.max_new_tokens)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            r = {"status": "ERROR", "case": args.case, "error": str(exc)}
        print("__LAB_T2_JSON__" + json.dumps(r), flush=True)
        return

    gpu1_mib = _query_gpu1_mib()
    if gpu1_mib > 256:
        raise RuntimeError(f"GPU 1 not clean before Track 2 run: {gpu1_mib} MiB")

    case_list = [c.strip() for c in args.cases.split(",") if c.strip()]
    results = {
        "gpu_id": 1,
        "draft_path": args.draft_path,
        "k": int(args.k),
        "max_new_tokens": int(args.max_new_tokens),
        "cases": {},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for cname in case_list:
        print(f"=== Running Track 2 Case: {cname} ===", flush=True)
        res = run_child(cname, args.draft_path, args.k, args.max_new_tokens)
        results["cases"][cname] = res
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"=== Finished {cname}: status={res.get('status')} mean_tok_s={res.get('mean_tok_s')} mean_tau={res.get('mean_tau')} ===", flush=True)

    print(f"Track 2 saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
