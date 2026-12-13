#!/usr/bin/env python3
"""Pure-HBM GPU-6 Exploratory Pack (ZERO NVMe I/O):
1. Genuine Online FP8 Draft Quantization (`DFlash2DraftModel` linear layers -> Fp8Config)
2. `fa4` vs `trtllm_mha` draft attention backend check on SM120
3. `bs=16` Pure-HBM (`8K x 16`, ReplaySSM): `static` vs `cap-accept`, `VERIFY_NUM_STAGES={2,4}`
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
import tempfile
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


def install_genuine_fp8_draft_patch():
    """Patch ModelRunner + DFlash2DraftModel inside sglang::scheduler so draft weights quantize to FP8."""
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.models.dflash import DFlash2DraftModel, DFlashDraftModel

    DFlashDraftModel.supports_quantization = True
    DFlashDraftModel.own_quant_config = staticmethod(
        lambda hf_cfg, qc=None: qc if qc is not None else Fp8Config(is_checkpoint_fp8_serialized=False)
    )
    DFlash2DraftModel.supports_quantization = True
    DFlash2DraftModel.own_quant_config = staticmethod(
        lambda hf_cfg, qc=None: qc if qc is not None else Fp8Config(is_checkpoint_fp8_serialized=False)
    )
    DFlash2DraftModel.supports_fused_context_kv = False

    orig_load = ModelRunner.load_model

    @functools.wraps(orig_load)
    def _wrap_load(self, *args, **kwargs):
        if getattr(self, "is_draft_worker", False):
            self.model_config.quantization = "fp8"
        return orig_load(self, *args, **kwargs)

    ModelRunner.load_model = _wrap_load


def install_profiler(prof_path: str):
    import torch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    prof = {"records": [], "draft_weight_mib": None, "fp8_modules": 0, "total_modules": 0}
    orig_alloc = ModelRunner.alloc_memory_pool

    @functools.wraps(orig_alloc)
    def _wrap_alloc(self, *args, **kwargs):
        res = orig_alloc(self, *args, **kwargs)
        rp = getattr(self, "req_to_token_pool", None)
        if not getattr(self, "is_draft_worker", False) and rp is not None and callable(getattr(rp, "free", None)) and not getattr(rp, "_exp_lab_hp_free", False):
            orig_free = rp.free

            @functools.wraps(orig_free)
            def _wrap_free(free_index, *a, **kw):
                r = orig_free(free_index, *a, **kw)
                if prof["records"]:
                    torch.cuda.synchronize()
                    r_ms, d_ms, v_ms = [], [], []
                    for c in prof["records"]:
                        try:
                            r_ms.append(c["r0"].elapsed_time(c["r1"]))
                            d_ms.append(c["d0"].elapsed_time(c["d1"]))
                            v_ms.append(c["v0"].elapsed_time(c["v1"]))
                        except Exception:
                            pass
                    out = {
                        "steps": len(r_ms),
                        "round_p50_ms": round(statistics.median(r_ms), 3) if r_ms else None,
                        "draft_fwd_p50_ms": round(statistics.median(d_ms), 3) if d_ms else None,
                        "target_verify_p50_ms": round(statistics.median(v_ms), 3) if v_ms else None,
                        "draft_weight_mib": prof["draft_weight_mib"],
                        "fp8_modules": prof["fp8_modules"],
                        "total_modules": prof["total_modules"],
                    }
                    tmp = prof_path + ".tmp"
                    with open(tmp, "w") as f:
                        json.dump(out, f)
                    os.replace(tmp, prof_path)
                    prof["records"].clear()
                return r

            rp.free = _wrap_free
            rp._exp_lab_hp_free = True
        return res

    ModelRunner.alloc_memory_pool = _wrap_alloc

    orig_init = DFlashWorkerV2.__init__
    orig_fwd = DFlashWorkerV2.forward_batch_generation

    @functools.wraps(orig_init)
    def _wrap_init(self, *args, **kwargs):
        res = orig_init(self, *args, **kwargs)
        dm = getattr(self, "draft_model", None)
        if dm is not None:
            pbytes = sum(p.numel() * p.element_size() for p in dm.parameters())
            bbytes = sum(b.numel() * b.element_size() for b in dm.buffers())
            prof["draft_weight_mib"] = round((pbytes + bbytes) / (1024.0 ** 2), 2)
            prof["fp8_modules"] = sum(
                1 for _, m in dm.named_modules() if "fp8" in type(getattr(m, "quant_method", None)).__name__.lower()
            )
            prof["total_modules"] = sum(1 for _, m in dm.named_modules() if getattr(m, "quant_method", None) is not None)
        dmr = getattr(self, "draft_model_runner", None)
        tw = getattr(self, "target_worker", None)
        if dmr is not None and tw is not None and not getattr(self, "_exp_lab_hp_wrapped", False):
            orig_dmr = dmr.forward
            orig_tw = tw.forward_batch_generation

            @functools.wraps(orig_dmr)
            def _wdmr(fb, *a, **kw):
                cur = prof.get("_cur")
                if cur is not None:
                    cur["d0"] = torch.cuda.Event(enable_timing=True)
                    cur["d1"] = torch.cuda.Event(enable_timing=True)
                    cur["d0"].record()
                    out = orig_dmr(fb, *a, **kw)
                    cur["d1"].record()
                    return out
                return orig_dmr(fb, *a, **kw)

            @functools.wraps(orig_tw)
            def _wtw(*a, **kw):
                cur = prof.get("_cur")
                if cur is not None and bool(kw.get("is_verify", False)):
                    cur["v0"] = torch.cuda.Event(enable_timing=True)
                    cur["v1"] = torch.cuda.Event(enable_timing=True)
                    cur["v0"].record()
                    out = orig_tw(*a, **kw)
                    cur["v1"].record()
                    return out
                return orig_tw(*a, **kw)

            dmr.forward = _wdmr
            tw.forward_batch_generation = _wtw
            self._exp_lab_hp_wrapped = True
        return res

    @functools.wraps(orig_fwd)
    def _wrap_fwd(self, batch, *args, **kwargs):
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch or batch.forward_mode.is_idle():
            return orig_fwd(self, batch, *args, **kwargs)
        cur = {"r0": torch.cuda.Event(enable_timing=True), "r1": torch.cuda.Event(enable_timing=True)}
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


CASES = {
    "genuine_fp8_draft": {"bs": 1, "ctx": 32768, "backend": "trtllm_mha", "fp8_draft": True, "replayssm": False, "env": {}},
    "fa4_draft_backend": {"bs": 1, "ctx": 32768, "backend": "fa4", "fp8_draft": False, "replayssm": False, "env": {}},
    "bs16_static_s2": {"bs": 16, "ctx": 8192, "backend": "trtllm_mha", "fp8_draft": False, "replayssm": True, "env": {"SGLANG_RAGGED_VERIFY_MODE": "static", "SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES": "2"}},
    "bs16_cap_accept_s2": {"bs": 16, "ctx": 8192, "backend": "trtllm_mha", "fp8_draft": False, "replayssm": True, "env": {"SGLANG_RAGGED_VERIFY_MODE": "cap-accept", "SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES": "2"}},
    "bs16_static_s4": {"bs": 16, "ctx": 8192, "backend": "trtllm_mha", "fp8_draft": False, "replayssm": True, "env": {"SGLANG_RAGGED_VERIFY_MODE": "static", "SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES": "4"}},
}


def run_worker(case_name: str) -> dict:
    cfg = CASES[case_name]
    os.environ["TRITON_CACHE_DIR"] = "/work/cache/.cache/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/work/cache/.cache/inductor"
    os.environ["SGLANG_ENABLE_DFLASH_DRAFT_KV_RING"] = "1"
    for k in (
        "SGLANG_OPT_DFLASH_AUX_GRAPH",
        "SGLANG_OPT_DFLASH_AUX_OVERLAP",
        "SGLANG_OPT_DFLASH_COMMIT_METADATA",
        "SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH",
        "SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY",
    ):
        os.environ[k] = "1"
    for k, v in cfg["env"].items():
        os.environ[k] = str(v)

    hook_dir = tempfile.mkdtemp(prefix="exp_lab_hp_")
    prof_path = os.path.join(hook_dir, "prof.json")
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(hook_dir, "sitecustomize.py"), "w") as f:
        f.write(
            f"""import os, sys
if os.environ.get("EXP_LAB_HP_HOOK", "0") == "1":
    _s = {repr(scripts_dir)}
    if _s not in sys.path:
        sys.path.insert(0, _s)
    import exp_lab_hbm_pack as _hp
    if {repr(bool(cfg["fp8_draft"]))}:
        _hp.install_genuine_fp8_draft_patch()
    _hp.install_profiler({repr(prof_path)})
"""
        )
    os.environ["EXP_LAB_HP_HOOK"] = "1"
    prev_pp = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = f"{hook_dir}:{scripts_dir}" + (f":{prev_pp}" if prev_pp else "")

    import sglang as sgl
    from transformers import AutoTokenizer
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, Phase

    model_path = os.environ.get("QWEN4_MODEL_PATH", "/model")
    bs = int(cfg["bs"])
    cg_bs = [1, 2, 4] if bs == 1 else [1, 4, 8, 16]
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
        context_length=32768 if bs == 1 else 16384,
        max_running_requests=bs + 2,
        max_mamba_cache_size=bs + 2,
        chunked_prefill_size=2048,
        max_prefill_tokens=2048,
        speculative_algorithm="DFLASH",
        speculative_draft_model_path="/work/cache/dflash2_incoai",
        speculative_num_draft_tokens=8,
        speculative_draft_attention_backend=cfg["backend"],
        speculative_dflash_draft_kv_ring=True,
        cuda_graph_config=CudaGraphConfig.from_dict(
            {Phase.DECODE: {"backend": "full", "max_bs": max(cg_bs), "bs": cg_bs}, Phase.PREFILL: {"backend": "disabled"}}
        ),
        log_level="info",
    )
    if cfg["replayssm"]:
        sa_kwargs["enable_linear_replayssm_spec"] = True
        sa_kwargs["linear_replayssm_cache_len"] = 16

    t0 = time.perf_counter()
    engine = sgl.Engine(**sa_kwargs)
    init_s = time.perf_counter() - t0
    try:
        if bs == 1:
            _ = engine.generate(PROMPTS[0], {"temperature": 0.0, "max_new_tokens": 32})
            runs = []
            tot_tok, tot_t, tot_v = 0, 0.0, 0
            bk_last = {}
            for idx, p in enumerate(PROMPTS):
                if os.path.exists(prof_path):
                    os.remove(prof_path)
                ts = time.perf_counter()
                out = engine.generate(p, {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True})
                dt = time.perf_counter() - ts
                if os.path.exists(prof_path):
                    with open(prof_path, "r") as pf:
                        bk_last = json.load(pf)
                m = out.get("meta_info", {})
                c = int(m.get("completion_tokens", 0))
                v = int(m.get("spec_verify_ct", 0))
                tot_tok += c
                tot_t += dt
                tot_v += v
                runs.append({"prompt_idx": idx, "tok_s": round(c / dt, 2), "tau": round(c / v, 3) if v else 0.0, "bk": bk_last})
                print(f"[lab_hp] {case_name} p{idx}: {runs[-1]}", flush=True)
            return {
                "status": "OK",
                "case": case_name,
                "init_s": round(init_s, 2),
                "mean_tok_s": round(tot_tok / tot_t, 2),
                "mean_tau": round(tot_tok / tot_v, 3) if tot_v else 0.0,
                "draft_weight_mib": bk_last.get("draft_weight_mib"),
                "fp8_modules": bk_last.get("fp8_modules"),
                "total_modules": bk_last.get("total_modules"),
                "runs": runs,
            }
        else:
            tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            with open("/work/cache/eval_data/eval_ppl.json") as f:
                data = json.load(f)
            corp = []
            for item in data:
                corp.extend(item["input_ids"] if isinstance(item, dict) else item)
            q_ids = tok.encode("\n\nExplain the key invariants of the code above concisely:\n", add_special_tokens=False)
            ctx_n = int(cfg["ctx"])
            batch_ids = [corp[(i * 7919) % 50000 : (i * 7919) % 50000 + ctx_n - len(q_ids)] + q_ids for i in range(bs)]
            _ = engine.generate(input_ids=[corp[:256] for _ in range(bs)], sampling_params=[{"temperature": 0.0, "max_new_tokens": 16}] * bs)
            if os.path.exists(prof_path):
                os.remove(prof_path)
            ts = time.perf_counter()
            outs = engine.generate(input_ids=batch_ids, sampling_params=[{"temperature": 0.0, "max_new_tokens": 64, "ignore_eos": True}] * bs)
            dt = time.perf_counter() - ts
            bk_last = {}
            if os.path.exists(prof_path):
                with open(prof_path, "r") as pf:
                    bk_last = json.load(pf)
            comps = [int(o.get("meta_info", {}).get("completion_tokens", 0)) for o in outs]
            vcts = [int(o.get("meta_info", {}).get("spec_verify_ct", 0)) for o in outs]
            tot_c, tot_v = sum(comps), sum(vcts)
            res = {
                "status": "OK",
                "case": case_name,
                "bs": bs,
                "ctx_len": ctx_n,
                "init_s": round(init_s, 2),
                "wall_s": round(dt, 4),
                "tok_s": round(tot_c / dt, 2),
                "single_user_tps": round((tot_c / bs) / dt, 2),
                "mean_tau": round(tot_c / tot_v, 3) if tot_v else 0.0,
                "breakdown": bk_last,
            }
            print(f"[lab_hp] {case_name}: {res}", flush=True)
            return res
    finally:
        engine.shutdown()


def run_child(case_name: str) -> dict:
    proc = subprocess.Popen(
        [sys.executable, "-u", __file__, "--worker", "--case", case_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    t_dead = time.time() + 480
    while True:
        if time.time() > t_dead:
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
            if any(k in ln for k in ("[lab_hp]", "Load weight end.", "DFLASH draft KV ring:", "Initialized DFLASH", "ERROR", "Traceback")):
                print(ln.rstrip(), flush=True)
        elif proc.poll() is not None:
            rem = proc.stdout.read()
            if rem:
                lines.append(rem)
            break
    rc = proc.wait(timeout=10)
    out = "".join(lines)
    m = re.search(r"__LAB_HP_JSON__(\{.*\})", out)
    res = {"case": case_name, "rc": rc}
    dm = re.findall(r"type=DFlash2DraftModel,\s*avail mem=([0-9.]+)\s*GB,\s*mem usage=([0-9.]+)\s*GB", out)
    if dm:
        res["draft_avail_mem_gb"] = float(dm[-1][0])
        res["draft_mem_usage_gb"] = float(dm[-1][1])
    if m:
        res.update(json.loads(m.group(1)))
    else:
        res["status"] = "FAIL"
        res["tail"] = "\n".join(out.splitlines()[-35:])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--case", type=str, default="genuine_fp8_draft")
    ap.add_argument("--cases", type=str, default="genuine_fp8_draft,fa4_draft_backend,bs16_static_s2,bs16_cap_accept_s2,bs16_static_s4")
    ap.add_argument("--out", type=str, default="/work/results/exp_lab_hbm_pack.json")
    args = ap.parse_args()

    if args.worker:
        try:
            r = run_worker(args.case)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            r = {"status": "ERROR", "case": args.case, "error": str(exc)}
        print("__LAB_HP_JSON__" + json.dumps(r), flush=True)
        return

    results = {"cases": {}}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for cname in [c.strip() for c in args.cases.split(",") if c.strip()]:
        print(f"=== Running HBM Pack Case: {cname} ===", flush=True)
        results["cases"][cname] = run_child(cname)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
