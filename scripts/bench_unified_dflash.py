#!/usr/bin/env python3
"""Unified MFlashKV + DFlash2 Benchmark & Differential Parity Driver (sgl.Engine, ABI v2).

Single unified codebase sharing:
  - `1× RTX 5090 (32 GiB)` HBM pool + Unified Host Cache (`0.50 GiB` 4-way N-gram + configurable DRAM KV) + `1× NVMe SSD`
  - Bounded `2,048`-token DFlash2 Draft KV Ring (`0.03 GiB` total)
  - 3-tier exclusive engine (`CACHE_RESIDENT_L1`, `CACHE_RESIDENT_L1_L2`, `CACHE_SPILL_NVME`)

Subcommands:
  --mode parity    Run Gate 2 Differential Parity + 8/8 NIAH Spillover Suite -> results/dflash2_parity_gate.json
  --mode frontier  Run Exp A (bs=1 16K..1M), Exp B (32K bs=1..32), Exp C (42.9 GB NVMe spillover) -> results/dflash2_frontier_results.json
"""

import argparse
import hashlib
import json
import os
import random
import re
import resource
import select
import subprocess
import sys
import tempfile
import time


DEFAULT_PPL_PATH = "/work/cache/eval_data/eval_ppl.json"
DEFAULT_DISTILL_PATH = "/work/cache/eval_data/train_distill.json"
DEFAULT_NGRAM_SSD = "/nvme_tmp/ple_table/qwen4_ngram_fp8.bin"
DEFAULT_SO = "/work/build/libmflash_unified.so"
DEFAULT_DRAFT_PATH = "/work/cache/dflash2_incoai"

CODING_MATH_QUERIES = [
    (
        "\n\n### Task\nBased on the technical context above, write a clean, self-contained Python "
        "implementation of `min_cost_flow(n, edges, s, t, max_flow)` using successive shortest paths "
        "with SPFA potentials and a binary heap Dijkstra, handling parallel and zero-cost reverse edges. "
        "Conclude with a tight time/space complexity derivation.\n"
    ),
    (
        "\n\n### Task\nIn C++/CUDA, explain why `atomicAdd` directly onto host-mapped pinned BAR memory "
        "can stall or corrupt ordering across PCIe, then write the complete producer/consumer lock-free "
        "sequence protocol using device-HBM atomics, `__threadfence_system()`, and acquire/release loads.\n"
    ),
    (
        "\n\n### Task\nLet p(x) = x^4 - 7x^3 + 17x^2 - 17x + 6. Factor p(x) completely over the integers, "
        "verify every root, and use Newton's power-sum identities S_k to compute S_1, S_2, S_3, and S_4 "
        "step by step without substituting roots directly into x^4.\n"
    ),
    (
        "\n\n### Task\nRefactor the async Rust Tokio work-stealing batch dispatcher pattern into a minimal "
        "struct with bounded mpsc backpressure, graceful shutdown via CancellationToken, and zero-copy "
        "Bytes slice forwarding, explaining each lifetime and Send/Sync bound.\n"
    ),
    (
        "\n\n### Task\nGiven a paged sparse-attention gather kernel unpacking 4-token 4 KiB FP8 blocks "
        "into page-aligned BF16 scratch (`page=32`), derive the exact causal boundary condition for "
        "partially filled prefix tail blocks (`P_b % 4`) during K-token speculative verification.\n"
    ),
    (
        "\n\n### Task\nWrite a unified diff patch optimizing a SQLite write-ahead log (WAL) connection pool "
        "in Python (`asyncio`): eliminate per-query lock starvation, enable `PRAGMA synchronous=NORMAL`, "
        "and add bounded retry with exponential backoff on `SQLITE_BUSY`.\n"
    ),
    (
        "\n\n### Task\nProve cleanly whether a 2-bit CLOCK eviction sweep combined with a `2Q` (`ac >= 2`) "
        "admission gate prevents one-hit-wonder thrashing under adversarial cyclic scans of length `C + k`, "
        "and derive the exact steady-state hit ratio when `k <= 0.25 C`.\n"
    ),
    (
        "\n\n### Task\nImplement a Triton kernel `@triton.jit def fused_rms_norm_rope_pack(...)` that performs "
        "per-head RMSNorm, NeoX-style rotary embedding, and FP8 E4M3 quantization in one fused pass, "
        "including exact pointer masking for non-power-of-two head counts.\n"
    ),
]


def _load_token_corpus(ppl_path: str, distill_path: str) -> list:
    corpus = []
    for p in (ppl_path, distill_path):
        if os.path.exists(p):
            with open(p, "r") as f:
                data = json.load(f)
            for item in data:
                ids = item["input_ids"] if isinstance(item, dict) and "input_ids" in item else item
                corpus.extend(int(x) for x in ids)
    if not corpus:
        raise RuntimeError(f"Empty token corpus from {ppl_path} / {distill_path}")
    return corpus


def build_realistic_prompt_ids(corpus: list, tokenizer, ctx_len: int, seed_idx: int = 0) -> list:
    """Build exact-length prompt token IDs from real text/code corpus + coding/math suffix task."""
    q_txt = CODING_MATH_QUERIES[seed_idx % len(CODING_MATH_QUERIES)]
    q_toks = tokenizer.encode(q_txt, add_special_tokens=False)
    if ctx_len <= len(q_toks) + 16:
        return q_toks[:ctx_len] if len(q_toks) >= ctx_len else ([corpus[0]] * (ctx_len - len(q_toks)) + q_toks)
    need = ctx_len - len(q_toks)
    stride = 19937
    buf = []
    pos = (seed_idx * stride) % len(corpus)
    while len(buf) < need:
        take = min(need - len(buf), len(corpus) - pos)
        buf.extend(corpus[pos : pos + take])
        pos = (pos + take) % len(corpus)
    out = buf[:need] + q_toks
    assert len(out) == ctx_len, f"len(out)={len(out)} != {ctx_len}"
    return out


def build_niah_prompt_ids(corpus: list, tokenizer, ctx_len: int, depth: float, code: str, tag: str) -> list:
    """Build exact-length Passkey NIAH prompt at fractional depth `depth`."""
    needle = tokenizer.encode(f"\n>>> CRITICAL VERIFY: Secret token for {tag} is {code}. <<<\n", add_special_tokens=False)
    q_toks = tokenizer.encode(f"\nQuestion: What is the exact 6-digit secret token for {tag}? Reply digits only: ", add_special_tokens=False)
    need = ctx_len - len(needle) - len(q_toks)
    if need < 64:
        raise ValueError(f"ctx_len={ctx_len} too small for NIAH")
    off = ((ctx_len // 1024) * 409 + int(depth * 10000)) % max(1, len(corpus) - need)
    filler = []
    pos = off
    while len(filler) < need:
        take = min(need - len(filler), len(corpus) - pos)
        filler.extend(corpus[pos : pos + take])
        pos = (pos + take) % len(corpus)
    sp = int(depth * len(filler))
    return (filler[:sp] + needle + filler[sp:] + q_toks)[:ctx_len]


CODE_EDIT_SNIPPET = '''
class TieredBlockRouter:
    """Routes sparse attention KV lookups across HBM, NUMA-pinned DRAM, and NVMe SSD."""

    def __init__(self, hbm_slots: int, dram_slots: int, max_logical_blks: int, page_size: int = 64):
        self.hbm_slots = int(hbm_slots)
        self.dram_slots = int(dram_slots)
        self.max_logical_blks = int(max_logical_blks)
        self.page_size = int(page_size)
        self.page_table = [-1] * self.max_logical_blks
        self.hbm_hits = 0
        self.dram_hits = 0
        self.nvme_misses = 0

    def classify_block(self, lidx: int) -> int:
        if lidx < 0 or lidx >= self.max_logical_blks:
            return -1
        pte = self.page_table[lidx]
        if pte >= 0:
            if (pte & 0x40000000) == 0:
                self.hbm_hits += 1
                return 1
            self.dram_hits += 1
            return 2
        self.nvme_misses += 1
        return 3

    def promote_to_dram(self, lidx: int, dram_slot: int) -> bool:
        if lidx < 0 or lidx >= self.max_logical_blks:
            return False
        if dram_slot < 0 or dram_slot >= self.dram_slots:
            return False
        self.page_table[lidx] = 0x40000000 | dram_slot
        return True

    def promote_to_hbm(self, lidx: int, hbm_slot: int) -> bool:
        if lidx < 0 or lidx >= self.max_logical_blks:
            return False
        if hbm_slot < 0 or hbm_slot >= self.hbm_slots:
            return False
        self.page_table[lidx] = hbm_slot
        return True
'''

CODE_EDIT_TASK = (
    "\n\n### Refactoring Task\n"
    "Rewrite the complete `TieredBlockRouter` class from the codebase above in full Python "
    "(do not omit any method or use `...` placeholders), adding a `threading.Lock()` around "
    "`page_table` and hit/miss counter updates, plus a `snapshot_stats(self) -> dict` method "
    "returning `hbm_hits`, `dram_hits`, `nvme_misses`, and `hit_rate`. Keep all existing method "
    "names, arguments, and logic intact.\n```python\n"
)


def build_code_edit_prompt_ids(corpus: list, tokenizer, ctx_len: int) -> list:
    """Build deterministic high-margin code-edit refactoring prompt of exact token length."""
    mod_toks = tokenizer.encode(CODE_EDIT_SNIPPET, add_special_tokens=False)
    task_toks = tokenizer.encode(CODE_EDIT_TASK, add_special_tokens=False)
    need_filler = ctx_len - len(mod_toks) - len(task_toks)
    assert need_filler >= 64, f"ctx_len={ctx_len} too small for code_edit"
    sp = int(0.45 * need_filler)
    filler = []
    pos = 12345 % len(corpus)
    while len(filler) < need_filler:
        take = min(need_filler - len(filler), len(corpus) - pos)
        filler.extend(corpus[pos : pos + take])
        pos = (pos + take) % len(corpus)
    out = filler[:sp] + mod_toks + filler[sp:need_filler] + task_toks
    assert len(out) == ctx_len, f"len(out)={len(out)} != {ctx_len}"
    return out


def compute_engine_sizing(
    ctx_len: int,
    bs: int,
    max_new_tokens: int,
    use_dflash: bool,
    hbm_slots_override: int = -1,
    dram_gib: float = 7.5,
    replayssm: bool = False,
) -> dict:
    """Compute Unified Engine + SGLang VRAM parameters so Target + Draft + CG fit cleanly in 32 GiB RTX 5090."""
    live_tokens = int(bs) * (int(ctx_len) + max(256, int(max_new_tokens) + 64))
    max_logical_blks = max(int(bs) * ((int(ctx_len) + max(1024, int(max_new_tokens) + 1024) + 3) // 4 + 64) + 4096, 65536)

    if hbm_slots_override > 0:
        hbm_slots = int(hbm_slots_override)
    elif use_dflash or max_logical_blks > 1_500_000 or (bs >= 16 and not replayssm):
        hbm_slots = 240000 if int(ctx_len) >= 262144 else 300000
    else:
        hbm_slots = 480000

    v_dram_hbm_slots = 16384
    verify_rows = min(1024, max(256, int(bs) * 16))
    # UnifiedEngineController HBM allocation outside SGLang's mem_fraction_static pool:
    # hbm_pool_u8 (hbm_slots*4KB) + page_table/dedup (10*lblk*4B) + d_staging (128MB) + d_verify_dram_hbm (64MB) + tails/misc (~80MB)
    ue_bytes = (
        hbm_slots * 4096
        + 10 * max_logical_blks * 4
        + v_dram_hbm_slots * 4096
        + 210 * 1024 * 1024
    )
    ue_mib = ue_bytes / (1024.0 ** 2)
    tot_vram_mib = 32607.0
    # Leave >= 1.42 GiB after UnifiedEngineController so SGLang target+draft KV sizing, CGs, and chunk-2048 prefill fit cleanly
    headroom_mib = 1420.0 if use_dflash else 850.0
    mem_frac = 1.0 - (ue_mib + headroom_mib) / tot_vram_mib
    # SGLang DFlash2 + Mamba requires mem_fraction_static >= 0.888 in _profile_available_bytes
    if use_dflash:
        mem_frac = min(0.895, max(0.888, mem_frac))
    else:
        mem_frac = min(0.915, max(0.820, mem_frac))

    return {
        "max_total_tokens": max(live_tokens + 4096, 32768),
        "max_logical_blks": int(max_logical_blks),
        "max_ctx_tokens": int(ctx_len + max_new_tokens + 256),
        "hbm_slots": int(hbm_slots),
        "v_dram_hbm_slots": int(v_dram_hbm_slots),
        "dram_gib": float(dram_gib),
        "mem_fraction_static": round(mem_frac, 4),
        "ue_est_mib": round(ue_mib, 1),
    }


def _query_gpu_smi(gpu_idx: int = 0) -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_idx}", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        u, t = [int(x.strip()) for x in out.split(",")]
        return {"vram_used_mib": u, "vram_total_mib": t}
    except Exception:
        return {"vram_used_mib": -1, "vram_total_mib": -1}


def run_worker_entry(spec: dict) -> dict:
    """In-container worker process running a single sgl.Engine instance for one config + job list."""
    os.environ["TRITON_CACHE_DIR"] = "/work/cache/.cache/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/work/cache/.cache/inductor"
    os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
    os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)

    use_dflash = bool(spec.get("use_dflash", True))
    use_mflash = bool(spec.get("use_mflash", True))
    telemetry_path = spec["telemetry_path"]

    if use_dflash:
        os.environ["SGLANG_ENABLE_DFLASH_DRAFT_KV_RING"] = "1"
        os.environ["SGLANG_OPT_DFLASH_AUX_GRAPH"] = "1"
        os.environ["SGLANG_OPT_DFLASH_AUX_OVERLAP"] = "1"
        os.environ["SGLANG_OPT_DFLASH_COMMIT_METADATA"] = "1"
        os.environ["SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH"] = "1"
        os.environ["SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY"] = "1"
    else:
        os.environ["SGLANG_ENABLE_DFLASH_DRAFT_KV_RING"] = "0"

    if use_mflash:
        import mflash_dflash_plugin as mdp
        cfg_file = spec["plugin_cfg_path"]
        plugin_cfg = dict(spec["plugin_cfg"])
        plugin_cfg["telemetry_path"] = telemetry_path
        with open(cfg_file, "w") as f:
            json.dump(plugin_cfg, f, indent=2)
        hook_dir = mdp.generate_sitecustomize(spec["hook_dir"])
        os.environ["MFLASH_DFLASH_ENABLE"] = "1"
        os.environ["MFLASH_DFLASH_CONFIG_JSON"] = cfg_file
        prev_pp = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = f"{hook_dir}:{os.path.dirname(os.path.abspath(__file__))}" + (f":{prev_pp}" if prev_pp else "")
    else:
        os.environ["MFLASH_DFLASH_ENABLE"] = "0"

    import torch
    import sglang as sgl
    from transformers import AutoTokenizer
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, Phase

    model_path = os.environ.get("QWEN4_MODEL_PATH", "/model")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    corpus = _load_token_corpus(spec.get("ppl_path", DEFAULT_PPL_PATH), spec.get("distill_path", DEFAULT_DISTILL_PATH))

    bs_max_cap = int(spec["bs_max"])
    cg_bs = [int(x) for x in spec["cg_bs"]] if spec.get("cg_bs") else sorted({1, 2, 4, 8, 16, 32} & set(range(1, max(bs_max_cap, 1) + 1)) | {bs_max_cap})
    max_reqs = max(bs_max_cap + 2, 4)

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
        disable_cuda_graph=bool(spec.get("disable_cuda_graph", False)),
        mem_fraction_static=float(spec["sizing"]["mem_fraction_static"]),
        context_length=int(spec["context_length"]),
        max_running_requests=int(max_reqs),
        max_mamba_cache_size=int(spec.get("max_mamba_cache_size", max_reqs)),
        max_total_tokens=int(spec["sizing"]["max_total_tokens"]),
        chunked_prefill_size=int(spec.get("chunked_prefill_size", 2048 if use_dflash else 16384)),
        max_prefill_tokens=int(spec.get("max_prefill_tokens", 2048 if use_dflash else 16384)),
        log_level="info",
    )
    if not bool(spec.get("disable_cuda_graph", False)):
        sa_kwargs["cuda_graph_config"] = CudaGraphConfig.from_dict(
            {
                Phase.DECODE: {"backend": "full", "max_bs": max(cg_bs), "bs": cg_bs},
                Phase.PREFILL: {"backend": "disabled"},
            }
        )
    if bool(spec.get("replayssm", False)):
        sa_kwargs["enable_linear_replayssm_spec"] = True
        sa_kwargs["linear_replayssm_cache_len"] = int(spec.get("replayssm_len", 16))
    if use_dflash:
        sa_kwargs.update(
            speculative_algorithm="DFLASH",
            speculative_draft_model_path=spec["draft_path"],
            speculative_num_draft_tokens=int(spec["k"]),
            speculative_draft_attention_backend=str(spec.get("draft_attn_backend", "trtllm_mha")),
            speculative_dflash_draft_kv_ring=True,
        )

    print(f"[bench_worker] Starting sgl.Engine use_dflash={use_dflash} dram_gib={spec['plugin_cfg']['dram_gib']} "
          f"ctx={spec['context_length']} max_bs={bs_max_cap} mem_frac={sa_kwargs['mem_fraction_static']} replayssm={spec.get('replayssm', False)}",
          flush=True)
    t_init0 = time.perf_counter()
    engine = sgl.Engine(**sa_kwargs)
    init_s = time.perf_counter() - t_init0
    print(f"[bench_worker] sgl.Engine ready in {init_s:.2f}s", flush=True)

    outputs = []
    try:
        # Quick warmup at bs=bs_max so Triton/FlashInfer JIT & CG replay never contaminate first timed cell
        if spec.get("warmup_first", True):
            if bs_max_cap == 1:
                w_ids = build_realistic_prompt_ids(corpus, tokenizer, 256, seed_idx=99)
                _ = engine.generate(input_ids=w_ids, sampling_params={"temperature": 0.0, "max_new_tokens": 16})
            else:
                w_batch = [build_realistic_prompt_ids(corpus, tokenizer, 256, seed_idx=90 + b) for b in range(bs_max_cap)]
                _ = engine.generate(
                    input_ids=w_batch,
                    sampling_params=[{"temperature": 0.0, "max_new_tokens": 16}] * bs_max_cap,
                )
            print(f"[bench_worker] Warmup (bs={bs_max_cap}) done", flush=True)

        for jidx, job in enumerate(spec["jobs"]):
            jtype = job["type"]
            bs = int(job["bs"])
            ctx_len = int(job["ctx_len"])
            max_new = int(job["max_new_tokens"])
            sampling_params = {"temperature": 0.0, "max_new_tokens": max_new, "ignore_eos": bool(job.get("ignore_eos", True))}

            if jtype == "niah":
                code = str(job["code"])
                tag = str(job["tag"])
                depth = float(job["depth"])
                prompt_batch = [build_niah_prompt_ids(corpus, tokenizer, ctx_len, depth, code, tag)]
            elif jtype == "code_edit":
                prompt_batch = [build_code_edit_prompt_ids(corpus, tokenizer, ctx_len) for _ in range(bs)]
            else:
                seed_base = int(job.get("seed_base", jidx * 37))
                prompt_batch = [
                    build_realistic_prompt_ids(corpus, tokenizer, ctx_len, seed_idx=seed_base + b)
                    for b in range(bs)
                ]

            # Remove stale telemetry before running job
            if os.path.exists(telemetry_path):
                try:
                    os.remove(telemetry_path)
                except OSError:
                    pass

            t0 = time.perf_counter()
            if bs == 1:
                raw_out = engine.generate(input_ids=prompt_batch[0], sampling_params=sampling_params)
                res_list = [raw_out]
            else:
                res_list = engine.generate(input_ids=prompt_batch, sampling_params=[sampling_params] * bs)
            wall_s = time.perf_counter() - t0

            # Allow telemetry file write from _wrap_free if scheduler is a millisecond behind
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

            smi = _query_gpu_smi(0)
            comp_list = []
            vct_list = []
            out_id_lists = []
            texts = []
            for ro in res_list:
                meta = ro.get("meta_info", {})
                comp = int(meta.get("completion_tokens", 0))
                vct = int(meta.get("spec_verify_ct", 0))
                comp_list.append(comp)
                vct_list.append(vct)
                txt = ro.get("text", "")
                texts.append(txt)
                oids = ro.get("output_ids")
                if oids is None:
                    oids = tokenizer.encode(txt, add_special_tokens=False)[:comp]
                out_id_lists.append([int(x) for x in oids])

            tot_comp = sum(comp_list)
            tot_vct = sum(vct_list)
            mean_tau = (tot_comp / tot_vct) if tot_vct > 0 else 1.0
            raw_decode_s = telem.get("decode_s")
            decode_s = float(raw_decode_s) if (raw_decode_s is not None and float(raw_decode_s) > 0) else wall_s
            prefill_s = round(max(0.0, wall_s - float(raw_decode_s)), 4) if raw_decode_s is not None else 0.0
            decode_tokens = max(1, tot_comp - bs) if raw_decode_s is not None else tot_comp
            total_tps = decode_tokens / decode_s if decode_s > 0 else 0.0
            single_user_tps = (decode_tokens / bs) / decode_s if decode_s > 0 else 0.0
            st = telem.get("stats", {})
            ng = st.get("ngram") or {}

            rec = {
                "job_name": job["name"],
                "type": jtype,
                "use_dflash": use_dflash,
                "k": int(spec.get("k", 1)) if use_dflash else 1,
                "replayssm": bool(spec.get("replayssm", False)),
                "seq_len": ctx_len,
                "bs": bs,
                "live_kv_tokens": bs * ctx_len,
                "qsa_kv_gb": round((bs * ctx_len * 10240) / 1e9, 4),
                "max_new_tokens": max_new,
                "completion_tokens": comp_list,
                "total_tokens": tot_comp,
                "decode_tokens": decode_tokens,
                "wall_s": round(wall_s, 4),
                "prefill_s": prefill_s,
                "decode_s": round(decode_s, 4),
                "step_p50_ms": telem.get("step_p50_ms"),
                "step_mean_ms": telem.get("step_mean_ms"),
                "tok_s": round(total_tps, 2),
                "single_user_tps": round(single_user_tps, 2),
                "mean_tau": round(mean_tau, 3),
                "spec_verify_ct": vct_list,
                "active_tier": int(telem.get("active_tier", st.get("active_tier", -1))),
                "vram_used_mib": smi["vram_used_mib"],
                "vram_allocated_mib": telem.get("vram_allocated_mib", -1),
                "host_rss_gib": telem.get("host_rss_gib", -1),
                "hbm_hit_rate": st.get("hit_rate", -1),
                "dram_hit_rate": st.get("dram_hit_rate", -1),
                "nvme_miss_rate": st.get("nvme_miss_rate", -1),
                "nvme_misses": st.get("nvme_misses", 0),
                "dram_hits": st.get("dram_hits", 0),
                "hbm_hits": st.get("hbm_hits", 0),
                "mb_per_step": st.get("mb_per_step", 0.0),
                "ngram_hit_rate": ng.get("hit_rate", -1),
                "ngram_timeout_flag": int(ng.get("timeout_flag", 0)),
                "timeout_flag": int(st.get("timeout_flag", 0)),
            }
            if jtype == "niah":
                pred = texts[0].strip()
                rec["niah_target"] = job["code"]
                rec["niah_depth"] = float(job["depth"])
                rec["niah_pred"] = pred[:48]
                rec["niah_ok"] = bool(job["code"] in pred)
            if job.get("return_tokens", False):
                rec["output_ids"] = out_id_lists
            outputs.append(rec)
            print(f"[bench_worker] Job {job['name']}: tok_s={rec['tok_s']} single={rec['single_user_tps']} "
                  f"tau={rec['mean_tau']} tier={rec['active_tier']} to={rec['timeout_flag']} "
                  f"mb_step={rec['mb_per_step']:.2f} vram={rec['vram_used_mib']}MiB", flush=True)
    finally:
        engine.shutdown()

    return {"status": "OK", "init_s": round(init_s, 2), "jobs": outputs}


def invoke_worker(spec: dict, timeout_s: int = 900) -> dict:
    """Spawn a clean worker subprocess, stream key status lines, and parse __BENCH_JSON__."""
    spec_dir = tempfile.mkdtemp(prefix="mflash_df_spec_")
    spec_path = os.path.join(spec_dir, "spec.json")
    hook_dir = os.path.join(spec_dir, "hook")
    telemetry_path = os.path.join(spec_dir, "telemetry.json")
    plugin_cfg_path = os.path.join(spec_dir, "plugin_cfg.json")
    spec = dict(spec)
    spec["hook_dir"] = hook_dir
    spec["telemetry_path"] = telemetry_path
    spec["plugin_cfg_path"] = plugin_cfg_path
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=2)

    cmd = [sys.executable, "-u", __file__, "--worker", "--spec", spec_path]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    t_deadline = time.time() + timeout_s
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
            if any(k in ln for k in ("[bench_worker]", "DFLASH draft KV ring:", "Capture ", "ERROR", "Traceback", "ValueError")):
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

    # Parse SGLang startup telemetry lines
    ring_m1 = re.search(r"DFLASH draft KV ring:\s*(\d+)\s*rows,\s*([0-9.]+)\s*GB charged", out)
    ring_m2 = re.search(
        r"DFLASH draft KV ring:\s*(\d+)\s*rows per request per rank\s*\((\d+)\s*positions\),\s*(\d+)\s*req_to_token rows,\s*draft pool\s*(\d+)\s*rows",
        out,
    )
    tcg_m = re.search(r"Capture target verify CUDA graph end\. bs=([^\n,]+)", out)
    dcg_m = re.search(r"Capture draft verify CUDA graph end\. bs=([^\n,]+)", out)
    dec_cg_m = re.search(r"Capture decode CUDA graph end\. bs=([^\n,]+)", out)

    draft_ring_mib = 0.0
    if ring_m2:
        pool_rows = int(ring_m2.group(4))
        draft_ring_mib = round(pool_rows * 5 * 2 * 128 * 2 * 2 / (1024.0 * 1024.0), 2)
    elif ring_m1:
        draft_ring_mib = round(float(ring_m1.group(2)) * 1024.0, 2)

    m = re.search(r"__BENCH_JSON__(\{.*\})", out)
    if not m:
        return {
            "status": "FAIL",
            "rc": rc,
            "timed_out": timed_out,
            "tail": "\n".join(out.splitlines()[-60:]),
        }
    res = json.loads(m.group(1))
    res["rc"] = rc
    res["draft_kv_ring_active"] = bool(ring_m1 or ring_m2)
    res["draft_kv_ring_mib"] = draft_ring_mib
    res["target_cg_enabled"] = bool(tcg_m or dec_cg_m)
    res["draft_cg_enabled"] = bool(dcg_m)
    for j in res.get("jobs", []):
        j["draft_kv_ring_active"] = res["draft_kv_ring_active"]
        j["draft_kv_ring_mib"] = res["draft_kv_ring_mib"]
        j["target_cg_enabled"] = res["target_cg_enabled"]
        j["draft_cg_enabled"] = res["draft_cg_enabled"]
    return res


def _build_plugin_cfg(
    sizing: dict,
    ssd_path: str,
    ngram_ssd_path: str,
    force_spill: int = 0,
    residency_bias: float = 0.35,
    max_gap: int = 1,
) -> dict:
    return {
        "so_path": DEFAULT_SO,
        "ssd_path": ssd_path,
        "max_logical_blks": sizing["max_logical_blks"],
        "hbm_slots": sizing["hbm_slots"],
        "dram_gib": sizing["dram_gib"],
        "max_ctx_tokens": sizing["max_ctx_tokens"],
        "ngram_ssd_path": ngram_ssd_path,
        "ngram_cache_mib": 512,
        "force_spill": int(force_spill),
        "use_lookahead": False,
        "residency_bias": float(residency_bias),
        "max_gap": int(max_gap),
        "verify_dram_hbm_slots": sizing["v_dram_hbm_slots"],
    }


def run_direct_verify_bit_parity(ssd_prefix: str) -> dict:
    """Direct QSA/MFlashKV Verify Bit-Parity Harness (no LLM MoE jitter): asserts 0.0 max abs diff vs AR & trtllm_decode."""
    import ctypes
    import math
    import torch
    import bench_unified_engine as bue
    import mflash_dflash_plugin as mdp
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import _resolve_trtllm_sparse_decode
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

    trtllm_decode = _resolve_trtllm_sparse_decode()
    assert trtllm_decode is not None, "trtllm_decode unavailable on this GPU"

    lib = bue.load_unified_lib(DEFAULT_SO)
    mdp.bind_dflash_verify_abi(lib)
    lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16).view(torch.uint16).cpu().numpy()
    lib.mflash_u_set_fp8_lut(lut.ctypes.data)

    device = torch.device("cuda:0")
    num_qsa_layers = 10
    num_q_heads = 16
    num_kv_heads = 2
    head_dim = 256
    page = 32
    topk = 512
    compress_ratio = 4
    topk_exp = topk * compress_ratio + compress_ratio - 1
    stride = ((topk_exp + page - 1) // page) * page
    bmm1_scale = 1.0 / math.sqrt(head_dim)

    hbm_slots = 18000
    max_lblk = 16384
    nvme_cap = num_qsa_layers * max_lblk * 4096
    hbm_pool = torch.zeros((hbm_slots, 4096), dtype=torch.uint8, device=device)
    tail_kv = torch.zeros((16, num_qsa_layers, 4, 2, num_kv_heads, head_dim), dtype=torch.uint8, device=device)
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    cases = []
    for tier_name, force_spill, dram_gib, exp_tier in (
        ("CACHE_RESIDENT_L1_L2", 0, 0.50, 2),
        ("CACHE_SPILL_NVME", 1, 0.01, 3),
    ):
        ssd_path = f"{ssd_prefix}_direct_{tier_name}.bin"
        os.makedirs(os.path.dirname(ssd_path), exist_ok=True)
        bue.prezero_ssd_file_safely(ssd_path, nvme_cap)
        cfg = bue.UnifiedConfig(
            abi_version=2,
            num_qsa_layers=num_qsa_layers,
            max_bs=16,
            max_logical_blks=max_lblk,
            hbm_slots_total=hbm_slots,
            decode_free_per_layer=1300,
            uva_ctas=64,
            io_workers=4,
            dram_budget_bytes=int(dram_gib * (1024 ** 3)),
            nvme_cap_bytes=nvme_cap,
            nvme_path=ssd_path.encode(),
        )
        eng = lib.mflash_u_create(ctypes.byref(cfg), hbm_pool.data_ptr(), tail_kv.data_ptr())
        assert eng, f"mflash_u_create failed for {tier_name}"
        try:
            rc = lib.mflash_u_verify_init(eng, 256, 4096)
            assert rc == 0, f"mflash_u_verify_init failed: {rc}"

            def _run_case(cname: str, pb_list: list, K: int, commit_sched: list):
                lib.mflash_u_reset_all(eng)
                tail_kv.zero_()
                bs = len(pb_list)
                df_slots = [1 + i for i in range(bs)]
                ar_slots = [1 + bs + i for i in range(bs)]
                max_end = max(pb + sum(commit_sched) + K + 8 for pb in pb_list)
                gen = torch.Generator(device="cpu").manual_seed(1234 + sum(pb_list))
                raw_k = torch.randint(0, 120, (bs, num_qsa_layers, max_end, num_kv_heads, head_dim), generator=gen, dtype=torch.uint8).to(device)
                raw_v = torch.randint(0, 120, (bs, num_qsa_layers, max_end, num_kv_heads, head_dim), generator=gen, dtype=torch.uint8).to(device)

                st = torch.cuda.current_stream().cuda_stream
                for b, pb in enumerate(pb_list):
                    exp_tot = pb + sum(commit_sched) + K + 8
                    assert lib.mflash_u_register_request(eng, df_slots[b], exp_tot, -1) >= 0
                    assert lib.mflash_u_register_request(eng, ar_slots[b], exp_tot, -1) >= 0
                    n_full = pb // 4
                    for q in range(num_qsa_layers):
                        blk_k = raw_k[b, q, : n_full * 4].reshape(n_full, 4, 512)
                        blk_v = raw_v[b, q, : n_full * 4].reshape(n_full, 4, 512)
                        blks = torch.stack([blk_k, blk_v], dim=2).reshape(n_full, 4096).contiguous()
                        assert lib.mflash_u_write_prefill(eng, df_slots[b], q, 0, n_full, blks.data_ptr(), st) == 0
                        assert lib.mflash_u_write_prefill(eng, ar_slots[b], q, 0, n_full, blks.data_ptr(), st) == 0
                    rem = pb & 3
                    if rem > 0:
                        for q in range(num_qsa_layers):
                            tail_kv[df_slots[b], q, :rem, 0].copy_(raw_k[b, q, n_full * 4 : pb])
                            tail_kv[df_slots[b], q, :rem, 1].copy_(raw_v[b, q, n_full * 4 : pb])
                            tail_kv[ar_slots[b], q, :rem, 0].copy_(raw_k[b, q, n_full * 4 : pb])
                            tail_kv[ar_slots[b], q, :rem, 1].copy_(raw_v[b, q, n_full * 4 : pb])

                all_slots = (ctypes.c_int32 * (2 * bs))(*(df_slots + ar_slots))
                res_blks = max(16, (sum(commit_sched) + 3) // 4 + 32)
                tier = lib.mflash_u_prepare_decode(eng, all_slots, 2 * bs, res_blks, force_spill)
                assert tier == exp_tier, f"{tier_name}/{cname}: tier={tier} != {exp_tier}"

                d_df_slots = torch.tensor(df_slots, dtype=torch.int32, device=device)
                d_ar_slots = torch.tensor(ar_slots, dtype=torch.int32, device=device)
                d_pk_ver = torch.zeros((bs * K * stride, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
                d_pv_ver = torch.zeros_like(d_pk_ver)
                d_vc_ver = torch.zeros((bs * K,), dtype=torch.int32, device=device)
                d_pk_ar = torch.zeros((bs, stride, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
                d_pv_ar = torch.zeros_like(d_pk_ar)
                d_vc_ar = torch.zeros((bs,), dtype=torch.int32, device=device)

                n_pages = bs * K * (stride // page)
                bt_rows = torch.arange(n_pages, dtype=torch.int32, device=device).view(bs * K, stride // page)
                cnt_sz = get_trtllm_gen_multi_ctas_kv_counter_bytes(
                    bs * K, num_q_heads, torch.cuda.get_device_properties(device).multi_processor_count
                )
                cnt_buf = torch.zeros(cnt_sz, dtype=torch.uint8, device=device)
                empty_bids = torch.full((bs, topk), -1, dtype=torch.int32, device=device)

                cur_lens = list(pb_list)
                max_k_diff = 0.0
                max_v_diff = 0.0
                vc_mm = 0
                max_out_diff = 0.0

                for step_i, clen in enumerate(commit_sched):
                    do_check = (clen == K) and (step_i == 0 or step_i == len(commit_sched) - 1 or (step_i % 64 == 0))
                    rseqs = []
                    bids = torch.full((bs * K, topk), -1, dtype=torch.int32, device=device)
                    for b in range(bs):
                        for k_off in range(K):
                            r = b * K + k_off
                            sl = cur_lens[b] + k_off + 1
                            rseqs.append(sl)
                            n_blks = sl // 4
                            if n_blks <= topk:
                                bids[r, :n_blks] = torch.arange(n_blks, dtype=torch.int32, device=device)
                            else:
                                bids[r] = torch.linspace(0, n_blks - 1, topk, dtype=torch.int64, device=device).to(torch.int32)
                    d_rseqs = torch.tensor(rseqs, dtype=torch.int32, device=device)

                    if do_check:
                        for q in (0, num_qsa_layers - 1):
                            k_new_v = torch.stack([raw_k[b, q, cur_lens[b] : cur_lens[b] + K] for b in range(bs)], dim=0).contiguous()
                            v_new_v = torch.stack([raw_v[b, q, cur_lens[b] : cur_lens[b] + K] for b in range(bs)], dim=0).contiguous()
                            lib.mflash_u_verify_post_and_pack(
                                eng, q, bs, K, topk, stride,
                                bids.data_ptr(), k_new_v.data_ptr(), v_new_v.data_ptr(),
                                d_df_slots.data_ptr(), d_rseqs.data_ptr(),
                                d_pk_ver.data_ptr(), d_pv_ver.data_ptr(), d_vc_ver.data_ptr(),
                                st, 0,
                            )
                            if q == 0:
                                pk_ref_rows = torch.zeros_like(d_pk_ver)
                                pv_ref_rows = torch.zeros_like(d_pv_ver)
                                vc_ref_rows = torch.zeros_like(d_vc_ver)
                                for k_off in range(K):
                                    step_sl = torch.tensor([cur_lens[b] + k_off + 1 for b in range(bs)], dtype=torch.int32, device=device)
                                    step_bids = bids.view(bs, K, topk)[:, k_off, :].contiguous()
                                    k_step = torch.stack([raw_k[b, q, cur_lens[b] + k_off] for b in range(bs)], dim=0).contiguous()
                                    v_step = torch.stack([raw_v[b, q, cur_lens[b] + k_off] for b in range(bs)], dim=0).contiguous()
                                    lib.mflash_u_post_layer(eng, q, bs, topk, step_bids.data_ptr(), d_ar_slots.data_ptr(), step_sl.data_ptr(), st, 0)
                                    lib.mflash_u_finish_and_pack(
                                        eng, q, bs, stride,
                                        k_step.data_ptr(), v_step.data_ptr(), d_ar_slots.data_ptr(), step_sl.data_ptr(),
                                        d_pk_ar.data_ptr(), d_pv_ar.data_ptr(), d_vc_ar.data_ptr(), st, 0,
                                    )
                                    for b in range(bs):
                                        r = b * K + k_off
                                        vc_ref_rows[r] = d_vc_ar[b]
                                        vc_i = int(d_vc_ar[b].item())
                                        pk_ref_rows[r * stride : r * stride + vc_i].copy_(d_pk_ar[b, :vc_i])
                                        pv_ref_rows[r * stride : r * stride + vc_i].copy_(d_pv_ar[b, :vc_i])

                                torch.cuda.synchronize()
                                vc_mm += int((d_vc_ver != vc_ref_rows).sum().item())
                                for r in range(bs * K):
                                    vcr = int(vc_ref_rows[r].item())
                                    max_k_diff = max(max_k_diff, float((d_pk_ver[r * stride : r * stride + vcr] - pk_ref_rows[r * stride : r * stride + vcr]).abs().max().item()))
                                    max_v_diff = max(max_v_diff, float((d_pv_ver[r * stride : r * stride + vcr] - pv_ref_rows[r * stride : r * stride + vcr]).abs().max().item()))

                                q_in = torch.randn((bs * K, num_q_heads, head_dim), dtype=torch.bfloat16, device=device)
                                kc_ver = d_pk_ver.view(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
                                vc_ver_t = d_pv_ver.view(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
                                kc_ref = pk_ref_rows.view(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
                                vc_ref_t = pv_ref_rows.view(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
                                out_ver = trtllm_decode(
                                    query=q_in, kv_cache=(kc_ver, vc_ver_t), workspace_buffer=ws,
                                    block_tables=bt_rows, seq_lens=d_vc_ver, max_seq_len=stride,
                                    bmm1_scale=bmm1_scale, bmm2_scale=1.0, out_dtype=None, kv_cache_sf=None,
                                    multi_ctas_kv_counter_buffer=cnt_buf,
                                )
                                out_ref = trtllm_decode(
                                    query=q_in, kv_cache=(kc_ref, vc_ref_t), workspace_buffer=ws,
                                    block_tables=bt_rows, seq_lens=vc_ref_rows, max_seq_len=stride,
                                    bmm1_scale=bmm1_scale, bmm2_scale=1.0, out_dtype=None, kv_cache_sf=None,
                                    multi_ctas_kv_counter_buffer=cnt_buf,
                                )
                                max_out_diff = max(max_out_diff, float((out_ver - out_ref).abs().max().item()))

                        for q in range(1, num_qsa_layers):
                            k_new_v = torch.stack([raw_k[b, q, cur_lens[b] : cur_lens[b] + K] for b in range(bs)], dim=0).contiguous()
                            v_new_v = torch.stack([raw_v[b, q, cur_lens[b] : cur_lens[b] + K] for b in range(bs)], dim=0).contiguous()
                            lib.mflash_u_verify_post_and_pack(
                                eng, q, bs, K, topk, stride,
                                bids.data_ptr(), k_new_v.data_ptr(), v_new_v.data_ptr(),
                                d_df_slots.data_ptr(), d_rseqs.data_ptr(),
                                d_pk_ver.data_ptr(), d_pv_ver.data_ptr(), d_vc_ver.data_ptr(),
                                st, 0,
                            )
                            for k_off in range(K):
                                step_sl = torch.tensor([cur_lens[b] + k_off + 1 for b in range(bs)], dtype=torch.int32, device=device)
                                step_bids = bids.view(bs, K, topk)[:, k_off, :].contiguous()
                                k_step = torch.stack([raw_k[b, q, cur_lens[b] + k_off] for b in range(bs)], dim=0).contiguous()
                                v_step = torch.stack([raw_v[b, q, cur_lens[b] + k_off] for b in range(bs)], dim=0).contiguous()
                                lib.mflash_u_post_layer(eng, q, bs, topk, step_bids.data_ptr(), d_ar_slots.data_ptr(), step_sl.data_ptr(), st, 0)
                                lib.mflash_u_finish_and_pack(
                                    eng, q, bs, stride,
                                    k_step.data_ptr(), v_step.data_ptr(), d_ar_slots.data_ptr(), step_sl.data_ptr(),
                                    d_pk_ar.data_ptr(), d_pv_ar.data_ptr(), d_vc_ar.data_ptr(), st, 0,
                                )
                    else:
                        for q in range(num_qsa_layers):
                            k_new_v = torch.stack([raw_k[b, q, cur_lens[b] : cur_lens[b] + K] for b in range(bs)], dim=0).contiguous()
                            v_new_v = torch.stack([raw_v[b, q, cur_lens[b] : cur_lens[b] + K] for b in range(bs)], dim=0).contiguous()
                            lib.mflash_u_verify_post_and_pack(
                                eng, q, bs, K, topk, stride,
                                bids.data_ptr(), k_new_v.data_ptr(), v_new_v.data_ptr(),
                                d_df_slots.data_ptr(), d_rseqs.data_ptr(),
                                d_pk_ver.data_ptr(), d_pv_ver.data_ptr(), d_vc_ver.data_ptr(),
                                st, 0,
                            )
                            for k_off in range(clen):
                                step_sl = torch.tensor([cur_lens[b] + k_off + 1 for b in range(bs)], dtype=torch.int32, device=device)
                                k_step = torch.stack([raw_k[b, q, cur_lens[b] + k_off] for b in range(bs)], dim=0).contiguous()
                                v_step = torch.stack([raw_v[b, q, cur_lens[b] + k_off] for b in range(bs)], dim=0).contiguous()
                                lib.mflash_u_post_layer(eng, q, bs, topk, empty_bids.data_ptr(), d_ar_slots.data_ptr(), step_sl.data_ptr(), st, 0)
                                lib.mflash_u_finish_and_pack(
                                    eng, q, bs, stride,
                                    k_step.data_ptr(), v_step.data_ptr(), d_ar_slots.data_ptr(), step_sl.data_ptr(),
                                    d_pk_ar.data_ptr(), d_pv_ar.data_ptr(), d_vc_ar.data_ptr(), st, 0,
                                )

                    d_pre = torch.tensor(cur_lens, dtype=torch.int32, device=device)
                    d_cl = torch.full((bs,), clen, dtype=torch.int32, device=device)
                    lib.mflash_u_commit_verify_tokens(eng, bs, K, d_df_slots.data_ptr(), d_pre.data_ptr(), d_cl.data_ptr(), st)
                    for b in range(bs):
                        cur_lens[b] += clen

                ust = bue.UnifiedStats()
                lib.mflash_u_get_stats(eng, ctypes.byref(ust))
                rec = {
                    "tier": tier_name,
                    "case": cname,
                    "active_tier": int(ust.active_tier),
                    "decode_steps": int(ust.decode_steps),
                    "hbm_hits": int(ust.hbm_hits),
                    "dram_hits": int(ust.dram_hits),
                    "nvme_misses": int(ust.nvme_misses),
                    "timeout_flag": int(ust.timeout_flag),
                    "packed_k_max_abs_diff": max_k_diff,
                    "packed_v_max_abs_diff": max_v_diff,
                    "valid_counts_mismatches": vc_mm,
                    "trtllm_out_max_abs_diff": max_out_diff,
                }
                assert rec["timeout_flag"] == 0, rec
                if exp_tier == 3:
                    assert rec["active_tier"] == 3 and rec["nvme_misses"] > 0, rec
                assert max_k_diff == 0.0 and max_v_diff == 0.0 and vc_mm == 0 and max_out_diff == 0.0, rec
                cases.append(rec)

            for r in range(4):
                _run_case(f"tail_mod_{r}", [4096 + r], 8, [8])
            _run_case("bs4_mixed_tails", [4096, 4097, 4098, 4099], 8, [8])
            _run_case("wraparound_2100", [4096], 8, [8] + ([1, 3, 5, 7, 2, 6, 8] * 65) + [4, 8])
        finally:
            lib.mflash_u_destroy(eng)
            if os.path.exists(ssd_path):
                try:
                    os.remove(ssd_path)
                except OSError:
                    pass

    return {"status": "OK", "all_passed": True, "cases": cases}


def invoke_direct_verify_bit_parity(ssd_prefix: str, timeout_s: int = 300) -> dict:
    """Spawn clean subprocess for Direct QSA/MFlashKV Verify Bit-Parity Harness."""
    cmd = [sys.executable, "-u", __file__, "--direct-verify-parity", "--ssd-prefix", ssd_prefix]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s)
    m = re.search(r"__DIRECT_PARITY_JSON__(\{.*\})", p.stdout)
    if p.returncode != 0 or not m:
        raise RuntimeError(f"Direct verify bit-parity failed rc={p.returncode}:\n" + "\n".join(p.stdout.splitlines()[-40:]))
    return json.loads(m.group(1))


def _save_json(path: str, payload: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _diff_outputs(rows_a: list, rows_b: list) -> tuple:
    mm = 0
    tot = 0
    first_diff = None
    for row_idx, (ra, rb) in enumerate(zip(rows_a, rows_b)):
        n_cmp = min(len(ra), len(rb))
        tot += max(len(ra), len(rb))
        for pos in range(n_cmp):
            if ra[pos] != rb[pos]:
                mm += 1
                if first_diff is None:
                    first_diff = {"row": row_idx, "pos": pos, "tok_a": int(ra[pos]), "tok_b": int(rb[pos])}
        if len(ra) != len(rb):
            mm += abs(len(ra) - len(rb))
            if first_diff is None:
                first_diff = {"row": row_idx, "pos": n_cmp, "len_a": len(ra), "len_b": len(rb)}
    agree = round(1.0 - (mm / max(1, tot)), 4)
    return mm, tot, agree, first_diff


def run_parity_mode(args) -> dict:
    """Gate 2 Differential Parity Suite (Branch B: Direct Bit-Parity + Deterministic & Stability E2E)."""
    out_path = args.out or "/work/results/dflash2_parity_gate.json"
    summary = {
        "draft_path": args.draft_path,
        "k": int(args.k),
        "sm120_nvfp4_moe_jitter_note": (
            "On RTX 5090 (SM120), stock Pure-HBM AR (use_mflash=False, use_dflash=False) exhibits ~1.5e-5 "
            "run-to-run non-determinism starting at layers.0.mlp.experts (NVFP4 FusedMoE) across all SM120-supported "
            "runners (flashinfer_cutlass and marlin; triton/cutlass/flashinfer_cutedsl unsupported; "
            "enable_deterministic_inference crashes in FlashInfer qsa_fast_topk k=512). Downstream 32-layer MoE+QSA "
            "top-k discontinuities amplify this into 0.2-1.1 logprob jitter on low-margin random-corpus prompts. "
            "Therefore Gate 2 verifies strict 0.0 bit-parity directly on QSA/MFlashKV + trtllm_decode plus "
            "high-margin deterministic E2E parity (32K Code-Edit, Exact/Approx NIAH) and AR-vs-AR stability tracking."
        ),
        "direct_verify_bit_parity": {},
        "checks": [],
        "spill_niah": {},
    }

    print("=== [Parity 0/4] Direct QSA/MFlashKV Verify Bit-Parity Harness (CACHE_RESIDENT_L1_L2 + CACHE_SPILL_NVME) ===", flush=True)
    direct_res = invoke_direct_verify_bit_parity(args.ssd_prefix)
    summary["direct_verify_bit_parity"] = direct_res
    assert direct_res.get("all_passed"), f"Direct verify bit-parity failed: {direct_res}"
    for rec in direct_res["cases"]:
        print(f"[DIRECT BIT-PARITY] {json.dumps(rec)}", flush=True)
    _save_json(out_path, summary)

    # 1. Parity 1/4 & 2/4: Tail alignments P_b % 4 in {0,1,2,3} + bs=4 + wraparound + deterministic 32K Code-Edit & NIAH
    sizing_small = compute_engine_sizing(
        ctx_len=32768, bs=4, max_new_tokens=2120, use_dflash=True, hbm_slots_override=300000, dram_gib=7.5
    )
    sizing_ar_small = compute_engine_sizing(
        ctx_len=32768, bs=4, max_new_tokens=2120, use_dflash=False, hbm_slots_override=300000, dram_gib=7.5
    )
    rng_niah = random.Random(20261213)
    code_4k = f"{rng_niah.randint(100000, 999999)}"
    tail_jobs = [
        {"name": f"tail_mod_{r}", "type": "realistic", "ctx_len": 4096 + r, "bs": 1, "max_new_tokens": 64, "ignore_eos": True, "seed_base": r + 1, "return_tokens": True}
        for r in range(4)
    ] + [
        {"name": "batch_bs4", "type": "realistic", "ctx_len": 4096, "bs": 4, "max_new_tokens": 64, "ignore_eos": True, "seed_base": 20, "return_tokens": True},
        {"name": "wraparound_2100", "type": "realistic", "ctx_len": 4096, "bs": 1, "max_new_tokens": 2100, "ignore_eos": True, "seed_base": 50, "return_tokens": True},
        {"name": "code_edit_32k", "type": "code_edit", "ctx_len": 32768, "bs": 1, "max_new_tokens": 64, "ignore_eos": True, "return_tokens": True},
        {"name": "exact_niah_4k", "type": "niah", "ctx_len": 4096, "bs": 1, "max_new_tokens": 16, "ignore_eos": False, "depth": 0.50, "code": code_4k, "tag": "DF_EXACT_4K", "return_tokens": True},
    ]
    ar_small_jobs = list(tail_jobs) + [
        {"name": f"tail_mod_{r}_rep", "type": "realistic", "ctx_len": 4096 + r, "bs": 1, "max_new_tokens": 64, "ignore_eos": True, "seed_base": r + 1, "return_tokens": True}
        for r in range(4)
    ] + [
        {"name": "code_edit_32k_rep", "type": "code_edit", "ctx_len": 32768, "bs": 1, "max_new_tokens": 64, "ignore_eos": True, "return_tokens": True},
    ]

    spec_ar_small = {
        "use_dflash": False,
        "use_mflash": True,
        "bs_max": 4,
        "context_length": 36864,
        "chunked_prefill_size": 2048,
        "max_prefill_tokens": 2048,
        "sizing": sizing_ar_small,
        "plugin_cfg": _build_plugin_cfg(sizing_ar_small, f"{args.ssd_prefix}_p_ar.bin", args.ngram_ssd_path, force_spill=0),
        "jobs": ar_small_jobs,
    }
    spec_df_small = {
        "use_dflash": True,
        "use_mflash": True,
        "draft_path": args.draft_path,
        "k": int(args.k),
        "draft_attn_backend": args.draft_attn_backend,
        "bs_max": 4,
        "context_length": 36864,
        "chunked_prefill_size": 2048,
        "max_prefill_tokens": 2048,
        "sizing": sizing_small,
        "plugin_cfg": _build_plugin_cfg(sizing_small, f"{args.ssd_prefix}_p_df.bin", args.ngram_ssd_path, force_spill=0),
        "jobs": tail_jobs,
    }

    print("=== [Parity 1/4] Unified AR baseline (tails + self-repeats + bs=4 + wraparound 2100 + 32K Code-Edit + NIAH) ===", flush=True)
    res_ar_small = invoke_worker(spec_ar_small, timeout_s=600)
    assert res_ar_small["status"] == "OK", f"AR small failed: {res_ar_small}"

    print("=== [Parity 2/4] Unified DFlash2 (tails + bs=4 + wraparound 2100 + 32K Code-Edit + NIAH) ===", flush=True)
    res_df_small = invoke_worker(spec_df_small, timeout_s=600)
    assert res_df_small["status"] == "OK", f"DFlash2 small failed: {res_df_small}"
    assert res_df_small["draft_kv_ring_active"], "Expected draft_kv_ring_active == True"
    assert res_df_small["target_cg_enabled"] and res_df_small["draft_cg_enabled"], f"Expected target+draft CG enabled: {res_df_small}"

    ar_by_name = {j["job_name"]: j for j in res_ar_small["jobs"]}
    for dfj in res_df_small["jobs"]:
        name = dfj["job_name"]
        arj = ar_by_name[name]
        assert dfj["timeout_flag"] == 0 and dfj["ngram_timeout_flag"] == 0, f"Timeout in {name}: {dfj}"
        assert dfj["active_tier"] == 1, f"Expected active_tier==1 for {name}: {dfj}"
        assert dfj["mean_tau"] >= 1.5, f"Unexpectedly low mean_tau in {name}: {dfj}"
        assert len(dfj["output_ids"]) == len(arj["output_ids"])
        mismatches, tot_cmp, agree, first_diff = _diff_outputs(arj["output_ids"], dfj["output_ids"])

        ar_rep = ar_by_name.get(f"{name}_rep")
        ar_self_mm, ar_self_agree, ar_self_first = (None, None, None)
        if ar_rep is not None:
            ar_self_mm, _, ar_self_agree, ar_self_first = _diff_outputs(arj["output_ids"], ar_rep["output_ids"])

        chk = {
            "name": name,
            "mismatches": mismatches,
            "total_compared": tot_cmp,
            "df_vs_ar_agree": agree,
            "df_vs_ar_first_diff": first_diff,
            "ar_self_mismatches": ar_self_mm,
            "ar_self_agree": ar_self_agree,
            "ar_self_first_diff": ar_self_first,
            "df_tokens": dfj["total_tokens"],
            "ar_tokens": arj["total_tokens"],
            "df_tok_s": dfj["tok_s"],
            "ar_tok_s": arj["tok_s"],
            "tau": dfj["mean_tau"],
            "active_tier": dfj["active_tier"],
            "draft_kv_ring_active": dfj["draft_kv_ring_active"],
            "target_cg_enabled": dfj["target_cg_enabled"],
            "draft_cg_enabled": dfj["draft_cg_enabled"],
            "timeout_flag": dfj["timeout_flag"],
        }
        if name == "exact_niah_4k":
            chk["niah_ok"] = bool(dfj.get("niah_ok"))
            chk["ar_niah_ok"] = bool(arj.get("niah_ok"))
            assert chk["niah_ok"] and chk["ar_niah_ok"], f"4K NIAH failed: {chk}"
        summary["checks"].append(chk)
        print(f"[PARITY CHECK] {json.dumps(chk)}", flush=True)
        _save_json(out_path, summary)

    # 2. ReplaySSM parity verification on GDN (tails + bs=4 + code_edit_32k)
    if args.test_replayssm:
        replay_jobs = [j for j in tail_jobs if j["name"] not in ("wraparound_2100", "exact_niah_4k")]
        spec_df_replay = {
            "use_dflash": True,
            "use_mflash": True,
            "replayssm": True,
            "replayssm_len": 16,
            "draft_path": args.draft_path,
            "k": int(args.k),
            "draft_attn_backend": args.draft_attn_backend,
            "bs_max": 4,
            "context_length": 36864,
            "chunked_prefill_size": 2048,
            "max_prefill_tokens": 2048,
            "sizing": sizing_small,
            "plugin_cfg": _build_plugin_cfg(sizing_small, f"{args.ssd_prefix}_p_rep.bin", args.ngram_ssd_path, force_spill=0),
            "jobs": replay_jobs,
        }
        print("=== [Parity ReplaySSM] Unified DFlash2 + ReplaySSM ===", flush=True)
        res_rep = invoke_worker(spec_df_replay, timeout_s=600)
        assert res_rep["status"] == "OK", f"ReplaySSM worker failed: {res_rep}"
        rep_mm = 0
        for dfj in res_rep["jobs"]:
            arj = ar_by_name[dfj["job_name"]]
            assert dfj["timeout_flag"] == 0 and dfj["ngram_timeout_flag"] == 0
            assert dfj["active_tier"] == 1 and dfj["mean_tau"] >= 1.5
            mm, tot_cmp, agree, first_diff = _diff_outputs(arj["output_ids"], dfj["output_ids"])
            rep_mm += mm
            summary["checks"].append({
                "name": f"replayssm_{dfj['job_name']}",
                "mismatches": mm,
                "total_compared": tot_cmp,
                "df_vs_ar_agree": agree,
                "df_vs_ar_first_diff": first_diff,
                "df_tok_s": dfj["tok_s"],
                "tau": dfj["mean_tau"],
                "active_tier": dfj["active_tier"],
                "timeout_flag": dfj["timeout_flag"],
            })
        summary["replayssm_exact_mismatches"] = rep_mm
        _save_json(out_path, summary)
        print(f"[PARITY REPLAYSSM] total_mismatches={rep_mm}", flush=True)

    # 3. 1M Single-Stream forced 3-tier NVMe spillover (DFlash2 vs AR) + 1M NIAH
    ctx_1m = 1048064
    code_1m = f"{rng_niah.randint(100000, 999999)}"
    jobs_1m = [
        {"name": "1m_spill_parity", "type": "realistic", "ctx_len": ctx_1m, "bs": 1, "max_new_tokens": 64, "ignore_eos": True, "seed_base": 77, "return_tokens": True},
        {"name": "1m_spill_niah", "type": "niah", "ctx_len": ctx_1m, "bs": 1, "max_new_tokens": 16, "ignore_eos": False, "depth": 0.62, "code": code_1m, "tag": "DF_UNIFIED_1M"},
    ]
    sizing_1m_df = compute_engine_sizing(ctx_1m, 1, 128, use_dflash=True, hbm_slots_override=240000, dram_gib=7.5)
    sizing_1m_ar = compute_engine_sizing(ctx_1m, 1, 128, use_dflash=False, hbm_slots_override=240000, dram_gib=7.5)
    spec_1m_ar = {
        "use_dflash": False,
        "use_mflash": True,
        "bs_max": 1,
        "context_length": 1048576,
        "chunked_prefill_size": 2048,
        "max_prefill_tokens": 2048,
        "sizing": sizing_1m_ar,
        "plugin_cfg": _build_plugin_cfg(sizing_1m_ar, f"{args.ssd_prefix}_1m_ar.bin", args.ngram_ssd_path, force_spill=1),
        "jobs": [jobs_1m[0]],
    }
    spec_1m_df = {
        "use_dflash": True,
        "use_mflash": True,
        "draft_path": args.draft_path,
        "k": int(args.k),
        "draft_attn_backend": args.draft_attn_backend,
        "bs_max": 1,
        "context_length": 1048576,
        "chunked_prefill_size": 2048,
        "max_prefill_tokens": 2048,
        "sizing": sizing_1m_df,
        "plugin_cfg": _build_plugin_cfg(sizing_1m_df, f"{args.ssd_prefix}_1m_df.bin", args.ngram_ssd_path, force_spill=1),
        "jobs": jobs_1m,
    }
    print("=== [Parity 3/4] 1M Unified AR + 1M Unified DFlash2 (force_spill=1 -> active_tier==3 + NVMe reads) ===", flush=True)
    res_1m_ar = invoke_worker(spec_1m_ar, timeout_s=2700)
    assert res_1m_ar["status"] == "OK", f"1M AR failed: {res_1m_ar}"
    res_1m_df = invoke_worker(spec_1m_df, timeout_s=2700)
    assert res_1m_df["status"] == "OK", f"1M DFlash2 failed: {res_1m_df}"

    j_ar1m = res_1m_ar["jobs"][0]
    j_df1m = res_1m_df["jobs"][0]
    j_niah1m = res_1m_df["jobs"][1]
    assert j_df1m["active_tier"] == 3 and j_df1m["nvme_misses"] > 0, f"Expected active_tier==3 & nvme_misses>0, got {j_df1m}"
    mm_1m, tot_1m, agree_1m, first_1m = _diff_outputs(j_ar1m["output_ids"], j_df1m["output_ids"])
    chk_1m = {
        "name": "1m_spill_parity",
        "mismatches": mm_1m,
        "total_compared": tot_1m,
        "df_vs_ar_agree": agree_1m,
        "df_vs_ar_first_diff": first_1m,
        "active_tier": j_df1m["active_tier"],
        "nvme_misses": j_df1m["nvme_misses"],
        "mb_per_step": j_df1m["mb_per_step"],
        "df_tok_s": j_df1m["tok_s"],
        "ar_tok_s": j_ar1m["tok_s"],
        "tau": j_df1m["mean_tau"],
        "niah_1m_ok": bool(j_niah1m["niah_ok"]),
        "timeout_flag": j_df1m["timeout_flag"],
    }
    summary["checks"].append(chk_1m)
    _save_json(out_path, summary)
    print(f"[PARITY 1M] {json.dumps(chk_1m)}", flush=True)
    assert j_niah1m["niah_ok"] and j_df1m["timeout_flag"] == 0 and j_df1m["mean_tau"] >= 1.5, f"1M parity failed: {chk_1m}"

    # 4. 8/8 NIAH under forced 3-tier spillover (8 depths across 256K + 1M)
    print("=== [Parity 4/4] Unified DFlash2 8/8 Spillover NIAH ===", flush=True)
    spill_details = []
    for ctx_n, depths in ((1048064, [0.10, 0.35, 0.65, 0.90]), (262144, [0.15, 0.40, 0.60, 0.85])):
        sz_ap = compute_engine_sizing(ctx_n, 1, 32, use_dflash=True, hbm_slots_override=240000, dram_gib=7.5)
        njobs = [
            {
                "name": f"spill_niah_{ctx_n}_d{int(d*100)}",
                "type": "niah",
                "ctx_len": ctx_n,
                "bs": 1,
                "max_new_tokens": 16,
                "ignore_eos": False,
                "depth": d,
                "code": f"{rng_niah.randint(100000, 999999)}",
                "tag": f"SP_{ctx_n}_{idx}",
            }
            for idx, d in enumerate(depths)
        ]
        spec_ap = {
            "use_dflash": True,
            "use_mflash": True,
            "draft_path": args.draft_path,
            "k": int(args.k),
            "draft_attn_backend": args.draft_attn_backend,
            "bs_max": 1,
            "context_length": 1048576 if ctx_n > 300000 else 270336,
            "chunked_prefill_size": 2048,
            "max_prefill_tokens": 2048,
            "sizing": sz_ap,
            "plugin_cfg": _build_plugin_cfg(sz_ap, f"{args.ssd_prefix}_sp_niah_{ctx_n}.bin", args.ngram_ssd_path, force_spill=1),
            "jobs": njobs,
        }
        res_ap = invoke_worker(spec_ap, timeout_s=4500 if ctx_n > 300000 else 1800)
        assert res_ap["status"] == "OK", f"Spillover NIAH failed: {res_ap}"
        for j in res_ap["jobs"]:
            spill_details.append(j)
            assert j["active_tier"] == 3 and j["timeout_flag"] == 0, f"Unexpected NIAH telemetry: {j}"

    ap_pass = sum(1 for x in spill_details if x["niah_ok"])
    summary["spill_niah"] = {
        "passed": ap_pass,
        "total": len(spill_details),
        "cnt": f"{ap_pass}/{len(spill_details)}",
        "all_passed": ap_pass == len(spill_details),
        "details": spill_details,
    }
    niah_4k_ok = all(
        c.get("niah_ok", False) and c.get("ar_niah_ok", False)
        for c in summary["checks"]
        if c["name"] == "exact_niah_4k"
    )
    summary["all_passed"] = (
        bool(summary["direct_verify_bit_parity"].get("all_passed"))
        and niah_4k_ok
        and bool(chk_1m["niah_1m_ok"])
        and bool(summary["spill_niah"]["all_passed"])
        and all(c["timeout_flag"] == 0 and c["tau"] >= 1.5 for c in summary["checks"])
    )
    _save_json(out_path, summary)
    assert summary["all_passed"], f"Gate 2 Parity failed: {summary}"
    print(f"Gate 2 Parity PASSED -> {out_path}", flush=True)
    return summary


def run_frontier_mode(args) -> dict:
    """Exp A (bs=1 16K..1M), Exp B (32K bs=1..32), Exp C (42.9 GB NVMe spillover)."""
    out_path = args.out or "/work/results/dflash2_frontier_results.json"
    dram_kv_gib = float(args.dram_gib)
    if os.path.exists(out_path):
        with open(out_path, "r") as f:
            results = json.load(f)
    else:
        results = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "draft_path": args.draft_path,
            "k": int(args.k),
            "dram_gib": round(dram_kv_gib + 0.5, 2),
            "dram_kv_gib": dram_kv_gib,
            "ngram_cache_mib": 512,
            "exp_a_single_stream": {},
            "exp_b_32k_concurrency": {},
            "exp_c_42g_spillover": {},
        }

    exps = set(["A", "B", "C"] if args.exp == "all" else [args.exp])

    # Exp A: bs=1 16K..1M (one engine at 1M context_length covers all 6 lengths in ONE startup!)
    if "A" in exps:
        ctxs_a = [16384, 32768, 131072, 262144, 524288, 1048064]
        hbm_a = 240000
        sz_a = compute_engine_sizing(1048064, 1, 256, use_dflash=True, hbm_slots_override=hbm_a, dram_gib=dram_kv_gib, replayssm=bool(args.use_replayssm))
        jobs_a = [
            {
                "name": f"A_{c}x1",
                "type": "realistic",
                "ctx_len": c,
                "bs": 1,
                "max_new_tokens": 256,
                "ignore_eos": True,
                "seed_base": idx * 5 + 1,
            }
            for idx, c in enumerate(ctxs_a)
        ]
        spec_a = {
            "use_dflash": True,
            "use_mflash": True,
            "replayssm": bool(args.use_replayssm),
            "replayssm_len": 16,
            "draft_path": args.draft_path,
            "k": int(args.k),
            "draft_attn_backend": args.draft_attn_backend,
            "bs_max": 1,
            "context_length": 1048576,
            "sizing": sz_a,
            "plugin_cfg": _build_plugin_cfg(sz_a, f"{args.ssd_prefix}_expA_{args.gpu_tag}.bin", args.ngram_ssd_path),
            "jobs": jobs_a,
        }
        print(f"=== [Exp A] bs=1 16K..1M dram_kv_gib={dram_kv_gib} ===", flush=True)
        res_a = invoke_worker(spec_a, timeout_s=3600)
        assert res_a["status"] == "OK", f"Exp A failed: {res_a}"
        for j in res_a["jobs"]:
            assert j["timeout_flag"] == 0 and j["ngram_timeout_flag"] == 0
            results["exp_a_single_stream"][f"{j['seq_len']}x1"] = j
        _save_json(out_path, results)

    # Exp B: 32K concurrency sweep bs=1,4,8,16,32
    if "B" in exps:
        bss_b = [int(x) for x in args.bs_list.split(",") if x.strip()] if args.bs_list else [1, 4, 8, 16, 32]
        sub_groups = [[b for b in bss_b if b <= 8], [b for b in bss_b if b > 8]]
        for grp in sub_groups:
            if not grp:
                continue
            max_b = max(grp)
            use_rep = bool(args.use_replayssm)
            sz_b = compute_engine_sizing(32768, max_b, 128, use_dflash=True, hbm_slots_override=300000, dram_gib=dram_kv_gib, replayssm=use_rep)
            jobs_b = [
                {
                    "name": f"B_32768x{b}",
                    "type": "realistic",
                    "ctx_len": 32768,
                    "bs": b,
                    "max_new_tokens": 96,
                    "ignore_eos": True,
                    "seed_base": 100 + b,
                }
                for b in grp
            ]
            spec_b = {
                "use_dflash": True,
                "use_mflash": True,
                "replayssm": use_rep,
                "replayssm_len": 16,
                "draft_path": args.draft_path,
                "k": int(args.k),
                "draft_attn_backend": args.draft_attn_backend,
                "bs_max": max_b,
                "context_length": 36864,
                "sizing": sz_b,
                "plugin_cfg": _build_plugin_cfg(sz_b, f"{args.ssd_prefix}_expB_b{max_b}_{args.gpu_tag}.bin", args.ngram_ssd_path),
                "jobs": jobs_b,
            }
            print(f"=== [Exp B] 32K bs={grp} dram_kv_gib={dram_kv_gib} replayssm={use_rep} ===", flush=True)
            res_b = invoke_worker(spec_b, timeout_s=1200)
            assert res_b["status"] == "OK", f"Exp B {grp} failed: {res_b}"
            for j in res_b["jobs"]:
                assert j["timeout_flag"] == 0 and j["ngram_timeout_flag"] == 0
                results["exp_b_32k_concurrency"][f"32768x{j['bs']}"] = j
            _save_json(out_path, results)

    # Exp C: 42.9 GB NVMe spillover (128K×16, 128K×32, 512K×8, 1M×4)
    if "C" in exps:
        cells_c = [(131072, 16), (131072, 32), (524288, 8), (1048064, 4)]
        for ctx_c, bs_c in cells_c:
            use_rep = bool(args.use_replayssm)
            sz_c = compute_engine_sizing(ctx_c, bs_c, 96, use_dflash=True, hbm_slots_override=(240000 if ctx_c >= 524288 else 300000), dram_gib=dram_kv_gib, replayssm=use_rep)
            spec_c = {
                "use_dflash": True,
                "use_mflash": True,
                "replayssm": use_rep,
                "replayssm_len": 16,
                "draft_path": args.draft_path,
                "k": int(args.k),
                "draft_attn_backend": args.draft_attn_backend,
                "bs_max": bs_c,
                "context_length": max(ctx_c + 512, 1048576 if ctx_c >= 524288 else ctx_c + 512),
                "sizing": sz_c,
                "plugin_cfg": _build_plugin_cfg(sz_c, f"{args.ssd_prefix}_expC_{ctx_c}x{bs_c}_{args.gpu_tag}.bin", args.ngram_ssd_path),
                "jobs": [
                    {
                        "name": f"C_{ctx_c}x{bs_c}",
                        "type": "realistic",
                        "ctx_len": ctx_c,
                        "bs": bs_c,
                        "max_new_tokens": 64,
                        "ignore_eos": True,
                        "seed_base": 300 + bs_c,
                    }
                ],
            }
            print(f"=== [Exp C] {ctx_c}x{bs_c} dram_kv_gib={dram_kv_gib} replayssm={use_rep} ===", flush=True)
            res_c = invoke_worker(spec_c, timeout_s=5400)
            assert res_c["status"] == "OK", f"Exp C {ctx_c}x{bs_c} failed: {res_c}"
            for j in res_c["jobs"]:
                assert j["timeout_flag"] == 0 and j["ngram_timeout_flag"] == 0
                results["exp_c_42g_spillover"][f"{ctx_c}x{bs_c}"] = j
            _save_json(out_path, results)

    print(f"Frontier results saved -> {out_path}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--direct-verify-parity", action="store_true")
    ap.add_argument("--spec", type=str, default="")
    ap.add_argument("--mode", choices=["parity", "frontier"], default="parity")
    ap.add_argument("--exp", choices=["all", "A", "B", "C"], default="all")
    ap.add_argument("--dram-gib", type=float, default=7.5)
    ap.add_argument("--bs-list", type=str, default="")
    ap.add_argument("--draft-path", type=str, default=DEFAULT_DRAFT_PATH)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--draft-attn-backend", type=str, default="trtllm_mha")
    ap.add_argument("--ngram-ssd-path", type=str, default=DEFAULT_NGRAM_SSD)
    ap.add_argument("--ssd-prefix", type=str, default="/nvme_tmp/df_unified")
    ap.add_argument("--gpu-tag", type=str, default="g0")
    ap.add_argument("--test-replayssm", action="store_true", default=True)
    ap.add_argument("--no-test-replayssm", dest="test_replayssm", action="store_false")
    ap.add_argument("--use-replayssm", action="store_true", default=False)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.direct_verify_parity:
        r = run_direct_verify_bit_parity(args.ssd_prefix)
        print("__DIRECT_PARITY_JSON__" + json.dumps(r), flush=True)
        return

    if args.worker:
        with open(args.spec, "r") as f:
            spec = json.load(f)
        try:
            r = run_worker_entry(spec)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            r = {"status": "ERROR", "error": str(exc)}
        print("__BENCH_JSON__" + json.dumps(r), flush=True)
        return

    if args.mode == "parity":
        run_parity_mode(args)
    else:
        run_frontier_mode(args)


if __name__ == "__main__":
    main()
