#!/usr/bin/env python3
"""Track 1 Exploratory Lab (1x RTX 5090): MFlashKV x DFlash2 Overlap & Profiling.

Measures:
  1. Exact per-stage CUDA-Event timing breakdown under `1M` NVMe spillover (`ROUTE_TRITIER_SPILL`):
     `draft_fwd_ms`, `draft_sample_ms`, `target_verify_ms`, `mflash_verify_io_pack_ms`, `qsa_trtllm_ms`, `accept_aux_ms`.
  2. Consecutive-step (`t-1 -> t`) QSA Top-512 block-ID Jaccard & Recall overlap across all 10 QSA layers.
  3. A/B Prototype: Draft-Window-Overlapped NVMe/DRAM Pre-Warm (`--prewarm`) launching
     `mflash_u_post_layer` + `mflash_u_finish_and_pack(d_seqs=0)` on a side stream `s_prewarm`
     at the start of `DFlashWorkerV2` drafting (overlapping 8-ring io_uring + DRAM/HBM promotion
     with the 5-layer DFlash2 draft forward), while verifying exact greedy token parity (`mismatches == 0`).

Strictly isolated: NEVER modifies mainline `src/`, `scripts/mflash_dflash_plugin.py`, or `scripts/bench_unified_dflash.py`.
"""

import argparse
import ctypes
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


DEFAULT_SO = "/work/build/libmflash_unified.so"
DEFAULT_DRAFT_PATH = "/work/cache/dflash2_incoai"
DEFAULT_NGRAM_SSD = "/nvme_tmp/ple_table/qwen4_ngram_fp8.bin"
DEFAULT_PPL_PATH = "/work/cache/eval_data/eval_ppl.json"
DEFAULT_DISTILL_PATH = "/work/cache/eval_data/train_distill.json"

CODE_REFACTOR_SUFFIX = (
    "\n\n### Task\n"
    "In the codebase context above, identify the core block-table classification and verify packing logic. "
    "Write a concise Python reference implementation of a deduplicated block-table builder `build_shared_pages(topk_rows, page_size=64)` "
    "that aligns shared Top-K blocks across K=8 speculative rows into shared page IDs, and derive the HBM bandwidth reduction ratio.\n"
)


def _load_corpus(ppl_path: str, distill_path: str) -> list:
    corpus = []
    for p in (ppl_path, distill_path):
        if os.path.exists(p):
            with open(p, "r") as f:
                data = json.load(f)
            for item in data:
                ids = item["input_ids"] if isinstance(item, dict) and "input_ids" in item else item
                corpus.extend(int(x) for x in ids)
    if not corpus:
        raise RuntimeError("Empty corpus")
    return corpus


def _build_prompt_ids(corpus: list, tokenizer, ctx_len: int, seed_idx: int = 0) -> list:
    q_toks = tokenizer.encode(CODE_REFACTOR_SUFFIX, add_special_tokens=False)
    need = ctx_len - len(q_toks)
    buf = []
    pos = (seed_idx * 19937) % len(corpus)
    while len(buf) < need:
        take = min(need - len(buf), len(corpus) - pos)
        buf.extend(corpus[pos : pos + take])
        pos = (pos + take) % len(corpus)
    return buf[:need] + q_toks


def _query_gpu_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def attach_scheduler_hooks(holder: dict, cfg: dict):
    """Run inside sglang::scheduler via sitecustomize.py: install Track 1 breakdown + prewarm hooks."""
    import torch
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
    import mflash_dflash_plugin as mdp

    prewarm_enabled = bool(cfg.get("exp_lab_prewarm", False))
    bs_max = int(cfg.get("exp_lab_bs_max", 1))
    min_ctx = int(cfg.get("exp_lab_min_ctx", 4096))
    lab_telem_path = str(cfg.get("lab_telemetry_path", "") or "")
    QSA_TO_IDX = mdp.QSA_TO_IDX

    lab_state = {
        "enabled": False,
        "prewarm_ready": False,
        "round_records": [],
        "last_topk_gpu": None,
        "topk_history_gpu": [],
        "cur_round": None,
        "jaccard_samples": [],
        "recall_samples": [],
        "prewarm_calls": 0,
        "prewarm_launched_steps": 0,
        "prewarm_ms": [],
        "s_prewarm": None,
        "dummy_init": False,
    }

    def _ensure_prewarm_buffers(ctrl, device, bs: int):
        if lab_state["dummy_init"]:
            return
        lab_state["s_prewarm"] = torch.cuda.Stream(device=device)
        lab_state["ev_draft_entry"] = torch.cuda.Event(enable_timing=False)
        lab_state["ev_prewarm_done"] = torch.cuda.Event(enable_timing=False)
        lab_state["pw_req_slots"] = torch.zeros(bs, dtype=torch.int32, device=device)
        lab_state["pw_pb_lens"] = torch.zeros(bs, dtype=torch.int32, device=device)
        lab_state["pw_zero_lens"] = torch.zeros(bs, dtype=torch.int32, device=device)
        lab_state["pw_k_new"] = torch.zeros((bs, 512), dtype=torch.uint8, device=device)
        lab_state["pw_v_new"] = torch.zeros((bs, 512), dtype=torch.uint8, device=device)
        stride = 2048
        lab_state["pw_pk"] = torch.zeros((bs * stride, 2, 256), dtype=torch.bfloat16, device=device)
        lab_state["pw_pv"] = torch.zeros((bs * stride, 2, 256), dtype=torch.bfloat16, device=device)
        lab_state["pw_vc"] = torch.zeros(bs, dtype=torch.int32, device=device)
        lab_state["dummy_init"] = True

    def _run_prewarm(ctrl, req_slots_tensor: torch.Tensor, pb_len: int):
        if not prewarm_enabled or ctrl is None or not ctrl.offload_active:
            return
        if not lab_state["prewarm_ready"] or lab_state["last_topk_gpu"] is None:
            return
        bs = int(req_slots_tensor.numel())
        if bs <= 0 or bs > bs_max:
            return
        _ensure_prewarm_buffers(ctrl, req_slots_tensor.device, bs_max)
        s_main = torch.cuda.current_stream(req_slots_tensor.device)
        s_pw = lab_state["s_prewarm"]
        lab_state["ev_draft_entry"].record(s_main)
        s_pw.wait_event(lab_state["ev_draft_entry"])
        t_pw0 = time.perf_counter()
        with torch.cuda.stream(s_pw):
            lab_state["pw_req_slots"][:bs].copy_(req_slots_tensor.to(torch.int32), non_blocking=True)
            lab_state["pw_pb_lens"][:bs].fill_(int(pb_len))
            lab_state["pw_zero_lens"][:bs].zero_()
            pw_st_ptr = int(s_pw.cuda_stream)
            uva_st_ptr = 0
            for q_idx in range(10):
                ctrl.lib.mflash_u_post_layer(
                    ctrl.eng,
                    q_idx,
                    bs,
                    512,
                    lab_state["last_topk_gpu"][q_idx].data_ptr(),
                    lab_state["pw_req_slots"].data_ptr(),
                    lab_state["pw_pb_lens"].data_ptr(),
                    pw_st_ptr,
                    uva_st_ptr,
                )
                ctrl.lib.mflash_u_finish_and_pack(
                    ctrl.eng,
                    q_idx,
                    bs,
                    2048,
                    0,
                    lab_state["pw_k_new"].data_ptr(),
                    lab_state["pw_v_new"].data_ptr(),
                    lab_state["pw_req_slots"].data_ptr(),
                    lab_state["pw_zero_lens"].data_ptr(),
                    lab_state["pw_pk"].data_ptr(),
                    lab_state["pw_pv"].data_ptr(),
                    lab_state["pw_vc"].data_ptr(),
                    pw_st_ptr,
                    uva_st_ptr,
                )
                lab_state["prewarm_calls"] += 1
        lab_state["ev_prewarm_done"].record(s_pw)
        lab_state["prewarm_launched_steps"] += 1
        lab_state["prewarm_ms"].append((time.perf_counter() - t_pw0) * 1000.0)

    # Wrap _install_verify_and_indexer_hooks to measure mflash_u_verify_post_and_pack vs trtllm_decode + TopK overlap
    orig_install_vh = mdp._install_verify_and_indexer_hooks

    @functools.wraps(orig_install_vh)
    def _wrap_install_vh(ctrl, model_runner):
        orig_install_vh(ctrl, model_runner)
        if getattr(model_runner, "is_draft_worker", False):
            return
        fb = ctrl.full_backend
        if getattr(fb, "_exp_lab_t1_wrapped", False):
            return
        orig_fb_ext = fb._forward_extend
        orig_vpp = ctrl.lib.mflash_u_verify_post_and_pack

        def _timed_vpp(*a, **kw):
            cur = lab_state.get("cur_round")
            if lab_state["enabled"] and cur is not None:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                res = orig_vpp(*a, **kw)
                e1.record()
                cur["vpp_events"].append((e0, e1))
                return res
            return orig_vpp(*a, **kw)

        ctrl.lib.mflash_u_verify_post_and_pack = _timed_vpp

        @functools.wraps(orig_fb_ext)
        def _wrap_t1_ext(q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices=None, **kwargs):
            is_verify = getattr(forward_batch.forward_mode, "is_target_verify", lambda: False)()
            if is_verify and topk_indices is not None and layer.layer_id in QSA_TO_IDX:
                q_idx = QSA_TO_IDX[layer.layer_id]
                bs = int(forward_batch.req_pool_indices.numel())
                K = max(1, int(topk_indices.shape[0]) // max(1, bs))
                if lab_state["last_topk_gpu"] is None:
                    lab_state["last_topk_gpu"] = [torch.zeros((bs_max, 512), dtype=torch.int32, device=q.device) for _ in range(10)]
                if bs <= bs_max and topk_indices.shape[1] >= 512:
                    # Capture this D2D copy right inside the verify CUDA graph so every replay updates last_topk_gpu!
                    lab_state["last_topk_gpu"][q_idx][:bs].copy_(topk_indices[::K, :512].to(torch.int32), non_blocking=True)
                if lab_state["enabled"] and not torch.cuda.is_current_stream_capturing():
                    cur = lab_state.get("cur_round")
                    if cur is not None:
                        q0 = torch.cuda.Event(enable_timing=True)
                        q1 = torch.cuda.Event(enable_timing=True)
                        q0.record()
                        out = orig_fb_ext(q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, topk_indices=topk_indices, **kwargs)
                        q1.record()
                        cur["qsa_events"].append((q0, q1))
                        return out
            return orig_fb_ext(q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, topk_indices=topk_indices, **kwargs)

        fb._forward_extend = _wrap_t1_ext
        fb._exp_lab_t1_wrapped = True

    mdp._install_verify_and_indexer_hooks = _wrap_install_vh

    # Wrap DFlashWorkerV2 for round timing + launching prewarm right before draft_model_runner.forward
    orig_dw_init = DFlashWorkerV2.__init__
    orig_dw_fwd = DFlashWorkerV2.forward_batch_generation

    @functools.wraps(orig_dw_init)
    def _wrap_dw_init(self, *args, **kwargs):
        res = orig_dw_init(self, *args, **kwargs)
        dmr = getattr(self, "draft_model_runner", None)
        tw = getattr(self, "target_worker", None)
        if dmr is not None and tw is not None and not getattr(self, "_exp_lab_t1_dw_wrapped", False):
            orig_dmr_fwd = dmr.forward
            orig_tw_fwd = tw.forward_batch_generation

            @functools.wraps(orig_dmr_fwd)
            def _wrap_dmr(fb, *a, **kw):
                cur = lab_state.get("cur_round")
                ctrl = holder.get("ctrl")
                if lab_state["enabled"] and cur is not None:
                    cur["d0"] = torch.cuda.Event(enable_timing=True)
                    cur["d1"] = torch.cuda.Event(enable_timing=True)
                    cur["d0"].record()
                    out = orig_dmr_fwd(fb, *a, **kw)
                    cur["d1"].record()
                    if prewarm_enabled and cur.get("req_slots") is not None:
                        _run_prewarm(ctrl, cur["req_slots"], cur["pb_len"])
                    return out
                return orig_dmr_fwd(fb, *a, **kw)

            @functools.wraps(orig_tw_fwd)
            def _wrap_tw(*a, **kw):
                cur = lab_state.get("cur_round")
                is_verify = bool(kw.get("is_verify", False))
                if lab_state["enabled"] and cur is not None and is_verify:
                    if prewarm_enabled and lab_state["dummy_init"] and lab_state["prewarm_launched_steps"] > 0:
                        torch.cuda.current_stream(self.device).wait_event(lab_state["ev_prewarm_done"])
                    cur["v0"] = torch.cuda.Event(enable_timing=True)
                    cur["v1"] = torch.cuda.Event(enable_timing=True)
                    cur["v0"].record()
                    out = orig_tw_fwd(*a, **kw)
                    cur["v1"].record()
                    return out
                return orig_tw_fwd(*a, **kw)

            dmr.forward = _wrap_dmr
            tw.forward_batch_generation = _wrap_tw
            self._exp_lab_t1_dw_wrapped = True
        return res

    @functools.wraps(orig_dw_fwd)
    def _wrap_dw_fwd(self, batch, *args, **kwargs):
        is_dec = (
            not batch.forward_mode.is_extend()
            and not batch.is_extend_in_batch
            and not batch.forward_mode.is_idle()
        )
        pb_len = int(batch.seq_lens[0].item()) if (is_dec and batch.seq_lens.numel() > 0) else 0
        if not (is_dec and pb_len >= min_ctx):
            lab_state["enabled"] = False
            return orig_dw_fwd(self, batch, *args, **kwargs)
        lab_state["enabled"] = True
        cur = {
            "r0": torch.cuda.Event(enable_timing=True),
            "r1": torch.cuda.Event(enable_timing=True),
            "vpp_events": [],
            "qsa_events": [],
            "req_slots": batch.req_pool_indices[: len(batch.seq_lens)].clone(),
            "pb_len": pb_len,
        }
        lab_state["cur_round"] = cur
        cur["r0"].record()
        try:
            out = orig_dw_fwd(self, batch, *args, **kwargs)
            if lab_state["last_topk_gpu"] is not None:
                lab_state["prewarm_ready"] = True
                if len(lab_state["topk_history_gpu"]) < 64:
                    lab_state["topk_history_gpu"].append([t[0].clone() for t in lab_state["last_topk_gpu"]])
            return out
        finally:
            cur["r1"].record()
            lab_state["cur_round"] = None
            if "d0" in cur and "v0" in cur:
                lab_state["round_records"].append(cur)

    DFlashWorkerV2.__init__ = _wrap_dw_init
    DFlashWorkerV2.forward_batch_generation = _wrap_dw_fwd

    orig_dump_telem = mdp._dump_telemetry

    @functools.wraps(orig_dump_telem)
    def _wrap_dump_telem(ctrl, reason: str = ""):
        orig_dump_telem(ctrl, reason=reason)
        if reason == "req_free" and lab_telem_path and lab_state["round_records"]:
            try:
                summary = _summarize_lab(lab_state)
                tmp = lab_telem_path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(summary, f)
                os.replace(tmp, lab_telem_path)
            except Exception:
                pass

    mdp._dump_telemetry = _wrap_dump_telem
    return lab_state


def _summarize_lab(lab_state: dict) -> dict:
    recs = lab_state["round_records"]
    if not recs:
        return {"steps": 0}
    r_ms, d_ms, s_ms, v_ms, a_ms, vpp_ms, qsa_ms = [], [], [], [], [], [], []
    for c in recs:
        try:
            r_ms.append(c["r0"].elapsed_time(c["r1"]))
            d_ms.append(c["d0"].elapsed_time(c["d1"]))
            s_ms.append(c["d1"].elapsed_time(c["v0"]))
            v_ms.append(c["v0"].elapsed_time(c["v1"]))
            a_ms.append(c["v1"].elapsed_time(c["r1"]))
            if c["vpp_events"]:
                vpp_ms.append(sum(e0.elapsed_time(e1) for e0, e1 in c["vpp_events"]))
            if c["qsa_events"]:
                qsa_ms.append(sum(e0.elapsed_time(e1) for e0, e1 in c["qsa_events"]))
        except Exception:
            pass
    if not r_ms:
        return {"steps": 0}
    hist = lab_state["topk_history_gpu"]
    jac = []
    rec = []
    if len(hist) >= 2:
        for t in range(1, len(hist)):
            for q_idx in range(10):
                a_set = set(int(x) for x in hist[t][q_idx].tolist() if int(x) >= 0)
                b_set = set(int(x) for x in hist[t - 1][q_idx].tolist() if int(x) >= 0)
                if a_set and b_set:
                    inter = len(a_set & b_set)
                    jac.append(inter / len(a_set | b_set))
                    rec.append(inter / len(a_set))
    return {
        "steps": len(r_ms),
        "round_p50_ms": round(statistics.median(r_ms), 3),
        "round_mean_ms": round(sum(r_ms) / len(r_ms), 3),
        "draft_fwd_p50_ms": round(statistics.median(d_ms), 3),
        "draft_sample_p50_ms": round(statistics.median(s_ms), 3),
        "target_verify_p50_ms": round(statistics.median(v_ms), 3),
        "qsa_10layer_total_p50_ms": round(statistics.median(qsa_ms), 3) if qsa_ms else None,
        "mflash_verify_post_pack_10layer_p50_ms": round(statistics.median(vpp_ms), 3) if vpp_ms else None,
        "accept_aux_p50_ms": round(statistics.median(a_ms), 3),
        "topk_jaccard_mean": round(sum(jac) / len(jac), 4) if jac else None,
        "topk_recall_mean": round(sum(rec) / len(rec), 4) if rec else None,
        "prewarm_launched_steps": lab_state["prewarm_launched_steps"],
        "prewarm_calls": lab_state["prewarm_calls"],
        "prewarm_launch_cpu_p50_ms": round(statistics.median(lab_state["prewarm_ms"]), 3) if lab_state["prewarm_ms"] else None,
    }


def run_worker(spec: dict) -> dict:
    os.environ["TRITON_CACHE_DIR"] = "/work/cache/.cache/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/work/cache/.cache/inductor"
    os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
    os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)

    os.environ["SGLANG_ENABLE_DFLASH_DRAFT_KV_RING"] = "1"
    os.environ["SGLANG_OPT_DFLASH_AUX_GRAPH"] = "1"
    os.environ["SGLANG_OPT_DFLASH_AUX_OVERLAP"] = "1"
    os.environ["SGLANG_OPT_DFLASH_COMMIT_METADATA"] = "1"
    os.environ["SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH"] = "1"
    os.environ["SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY"] = "1"

    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    # Generate sitecustomize.py so hooks run inside sglang::scheduler subprocess
    cfg_payload = dict(spec["plugin_cfg"])
    cfg_payload["exp_lab_prewarm"] = bool(spec["prewarm"])
    cfg_payload["exp_lab_bs_max"] = int(spec["bs"])
    cfg_payload["exp_lab_min_ctx"] = max(4096, int(spec["ctx_len"]) // 2)
    cfg_payload["lab_telemetry_path"] = spec["lab_telemetry_path"]

    cfg_file = spec["plugin_cfg_path"]
    with open(cfg_file, "w") as f:
        json.dump(cfg_payload, f, indent=2)
    hook_dir = spec["hook_dir"]
    os.makedirs(hook_dir, exist_ok=True)
    sc_path = os.path.join(hook_dir, "sitecustomize.py")
    with open(sc_path, "w") as f:
        f.write(
            f"""import json, os, sys, traceback
if os.environ.get("MFLASH_DFLASH_ENABLE", "0") == "1":
    try:
        _scripts = {repr(scripts_dir)}
        if _scripts not in sys.path:
            sys.path.insert(0, _scripts)
        _cfg_path = os.environ.get("MFLASH_DFLASH_CONFIG_JSON", "")
        if _cfg_path and os.path.exists(_cfg_path):
            with open(_cfg_path, "r") as _f:
                _cfg = json.load(_f)
            import mflash_dflash_plugin as _mdp
            import exp_lab_track1_overlap as _t1
            _holder = _mdp.apply_dflash_unified_engine(_cfg)
            _t1.attach_scheduler_hooks(_holder, _cfg)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        os._exit(2)
"""
        )
    os.environ["MFLASH_DFLASH_ENABLE"] = "1"
    os.environ["MFLASH_DFLASH_CONFIG_JSON"] = cfg_file
    prev_pp = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = f"{hook_dir}:{scripts_dir}" + (f":{prev_pp}" if prev_pp else "")

    import sglang as sgl
    from transformers import AutoTokenizer
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, Phase

    model_path = os.environ.get("QWEN4_MODEL_PATH", "/model")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    corpus = _load_corpus(DEFAULT_PPL_PATH, DEFAULT_DISTILL_PATH)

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
        mem_fraction_static=float(spec["mem_fraction_static"]),
        context_length=int(spec["context_length"]),
        max_running_requests=max(int(spec["bs"]) + 2, 4),
        max_mamba_cache_size=max(int(spec["bs"]) + 2, 4),
        max_total_tokens=int(spec["max_total_tokens"]),
        chunked_prefill_size=2048,
        max_prefill_tokens=2048,
        speculative_algorithm="DFLASH",
        speculative_draft_model_path=spec["draft_path"],
        speculative_num_draft_tokens=int(spec["k"]),
        speculative_draft_attention_backend="trtllm_mha",
        speculative_dflash_draft_kv_ring=True,
        cuda_graph_config=CudaGraphConfig.from_dict(
            {Phase.DECODE: {"backend": "full", "max_bs": int(spec["bs"]), "bs": [int(spec["bs"])]}, Phase.PREFILL: {"backend": "disabled"}}
        ),
        log_level="info",
    )

    print(f"[lab_t1] Starting sgl.Engine variant={spec['name']} ctx={spec['ctx_len']} bs={spec['bs']} prewarm={spec['prewarm']}", flush=True)
    t0 = time.perf_counter()
    engine = sgl.Engine(**sa_kwargs)
    init_s = time.perf_counter() - t0
    telemetry_path = spec["telemetry_path"]

    try:
        # Short warmup
        _ = engine.generate(input_ids=_build_prompt_ids(corpus, tokenizer, 256, seed_idx=99), sampling_params={"temperature": 0.0, "max_new_tokens": 16})

        prompt_ids = _build_prompt_ids(corpus, tokenizer, int(spec["ctx_len"]), seed_idx=7)
        if os.path.exists(telemetry_path):
            os.remove(telemetry_path)
        lab_telem_path = spec["lab_telemetry_path"]
        if os.path.exists(lab_telem_path):
            os.remove(lab_telem_path)

        ts = time.perf_counter()
        out = engine.generate(
            input_ids=prompt_ids,
            sampling_params={"temperature": 0.0, "max_new_tokens": int(spec["max_new_tokens"]), "ignore_eos": True},
        )
        wall_s = time.perf_counter() - ts

        telem = {}
        for _ in range(20):
            if os.path.exists(telemetry_path):
                try:
                    with open(telemetry_path, "r") as tf:
                        telem = json.load(tf)
                    break
                except Exception:
                    pass
            time.sleep(0.05)

        lab_bk = {}
        for _ in range(20):
            if os.path.exists(lab_telem_path):
                try:
                    with open(lab_telem_path, "r") as lf:
                        lab_bk = json.load(lf)
                    break
                except Exception:
                    pass
            time.sleep(0.05)

        meta = out.get("meta_info", {})
        comp = int(meta.get("completion_tokens", 0))
        vct = int(meta.get("spec_verify_ct", 0))
        out_ids = out.get("output_ids") or tokenizer.encode(out.get("text", ""), add_special_tokens=False)[:comp]
        raw_decode_s = telem.get("decode_s")
        decode_s = float(raw_decode_s) if (raw_decode_s is not None and float(raw_decode_s) > 0) else wall_s
        decode_tokens = max(1, comp - 1) if raw_decode_s is not None else comp
        st = telem.get("stats", {})

        return {
            "status": "OK",
            "name": spec["name"],
            "prewarm": bool(spec["prewarm"]),
            "ctx_len": int(spec["ctx_len"]),
            "bs": int(spec["bs"]),
            "init_s": round(init_s, 2),
            "wall_s": round(wall_s, 4),
            "prefill_s": round(max(0.0, wall_s - decode_s), 4),
            "decode_s": round(decode_s, 4),
            "completion_tokens": comp,
            "decode_tokens": decode_tokens,
            "tok_s": round(decode_tokens / decode_s, 2),
            "mean_tau": round(comp / vct, 3) if vct > 0 else 1.0,
            "spec_verify_ct": vct,
            "active_route": int(telem.get("active_route", st.get("active_route", -1))),
            "hbm_hit_rate": st.get("hit_rate", -1),
            "dram_hit_rate": st.get("dram_hit_rate", -1),
            "nvme_miss_rate": st.get("nvme_miss_rate", -1),
            "nvme_misses": st.get("nvme_misses", 0),
            "dram_hits": st.get("dram_hits", 0),
            "hbm_hits": st.get("hbm_hits", 0),
            "mb_per_step": st.get("mb_per_step", 0.0),
            "timeout_flag": int(st.get("timeout_flag", 0)),
            "breakdown": lab_bk,
            "output_ids": [int(x) for x in out_ids],
        }
    finally:
        engine.shutdown()


def invoke_child(spec: dict, timeout_s: int = 900) -> dict:
    sdir = tempfile.mkdtemp(prefix="exp_lab_t1_")
    spec = dict(spec)
    spec["hook_dir"] = os.path.join(sdir, "hook")
    spec["telemetry_path"] = os.path.join(sdir, "telem.json")
    spec["lab_telemetry_path"] = os.path.join(sdir, "lab_telem.json")
    spec["plugin_cfg_path"] = os.path.join(sdir, "plugin.json")
    spec["plugin_cfg"]["telemetry_path"] = spec["telemetry_path"]
    spath = os.path.join(sdir, "spec.json")
    with open(spath, "w") as f:
        json.dump(spec, f, indent=2)

    proc = subprocess.Popen(
        [sys.executable, "-u", __file__, "--worker", "--spec", spath],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    t_dead = time.time() + timeout_s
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
            if any(k in ln for k in ("[lab_t1]", "[mflash]", "DFLASH draft KV ring:", "ERROR", "Traceback")):
                print(ln.rstrip(), flush=True)
        elif proc.poll() is not None:
            rem = proc.stdout.read()
            if rem:
                lines.append(rem)
            break
    rc = proc.wait(timeout=10)
    out = "".join(lines)
    m = re.search(r"__LAB_T1_JSON__(\{.*\})", out)
    if not m:
        return {"status": "FAIL", "name": spec["name"], "rc": rc, "tail": "\n".join(out.splitlines()[-40:])}
    res = json.loads(m.group(1))
    res["rc"] = rc
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--spec", type=str, default="")
    ap.add_argument("--ctx-len", type=int, default=1048064)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--force-spill", type=int, default=1)
    ap.add_argument("--out", type=str, default="/work/results/exp_lab_track1_overlap.json")
    args = ap.parse_args()

    if args.worker:
        with open(args.spec, "r") as f:
            spec = json.load(f)
        try:
            r = run_worker(spec)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            r = {"status": "ERROR", "name": spec.get("name"), "error": str(exc)}
        print("__LAB_T1_JSON__" + json.dumps(r), flush=True)
        return

    gpu_mib = _query_gpu_mib()
    if gpu_mib > 256:
        raise RuntimeError(f"GPU not clean before Track 1 run: {gpu_mib} MiB")

    from bench_unified_dflash import compute_engine_sizing
    ctx_len = int(args.ctx_len)
    sizing = compute_engine_sizing(ctx_len, 1, args.max_new_tokens, use_dflash=True, hbm_slots_override=-1, dram_gib=7.5)

    def _make_spec(name: str, prewarm: bool) -> dict:
        return {
            "name": name,
            "prewarm": prewarm,
            "ctx_len": ctx_len,
            "context_length": max(ctx_len + 512, 1048576),
            "bs": 1,
            "k": 8,
            "draft_path": DEFAULT_DRAFT_PATH,
            "max_new_tokens": int(args.max_new_tokens),
            "mem_fraction_static": sizing["mem_fraction_static"],
            "max_total_tokens": sizing["max_total_tokens"],
            "plugin_cfg": {
                "so_path": DEFAULT_SO,
                "profile_name": "exact",
                "policy_name": "clock",
                "ssd_path": f"/var/tmp/exp_lab_t1_{name}.bin",
                "max_logical_blks": sizing["max_logical_blks"],
                "hbm_slots": sizing["hbm_slots"],
                "dram_gib": 7.5,
                "max_ctx_tokens": sizing["max_ctx_tokens"],
                "ngram_ssd_path": "",
                "ngram_cache_mib": 512,
                "force_spill": int(args.force_spill),
                "use_lookahead": False,
                "residency_bias": 0.0,
                "spec_hbm_slots_per_bank": 0,
                "verify_dram_hbm_slots": sizing["v_dram_hbm_slots"],
            },
        }

    try:
        base_res = invoke_child(_make_spec("1m_exact_no_prewarm", prewarm=False), timeout_s=1200)
        pw_res = invoke_child(_make_spec("1m_exact_draft_prewarm", prewarm=True), timeout_s=1200)
    finally:
        for nm in ("1m_exact_no_prewarm", "1m_exact_draft_prewarm"):
            p = f"/var/tmp/exp_lab_t1_{nm}.bin"
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    mm = -1
    if base_res.get("status") == "OK" and pw_res.get("status") == "OK":
        b_ids = base_res.pop("output_ids", [])
        p_ids = pw_res.pop("output_ids", [])
        n = min(len(b_ids), len(p_ids))
        mm = sum(1 for x, y in zip(b_ids[:n], p_ids[:n]) if x != y) + abs(len(b_ids) - len(p_ids))
    else:
        base_res.pop("output_ids", None)
        pw_res.pop("output_ids", None)

    out_payload = {
        "ctx_len": ctx_len,
        "force_spill": int(args.force_spill),
        "exact_parity_mismatches": mm,
        "baseline_no_prewarm": base_res,
        "draft_overlapped_prewarm": pw_res,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(json.dumps(out_payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
