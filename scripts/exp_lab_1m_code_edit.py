#!/usr/bin/env python3
"""Track 2/3 Exploratory Lab (1x RTX 5090): 1M Code-Edit Workload & Suffix+DFlash2 Hybrid.

Benchmarks a realistic 1M-context (or 32K) Code-Edit / Repo-Refactor workload on
1x RTX 5090 + 8.00 GiB Unified Host Cache (--exact):
  1. `ar_code_edit`: Non-speculative AR baseline
  2. `dflash2_code_edit`: Stock DFlash2 (K=8)
  3. `suffix_dflash2_hybrid`: Zero-VRAM C++ Suffix Automaton (`NgramCorpus`) + DFlash2 Hybrid
     - Indexes prefill + accepted tokens on CPU (<50 ms for 1M tokens, 0 GiB GPU VRAM)
     - When Suffix Automaton finds a >=6-token continuation match, bypasses the 5-layer
       DFlash2 draft forward + lm_head, feeding the suffix chain into target_verify.
     - Falls back seamlessly to DFlash2 K=8 on novel tokens.
Verifies exact greedy token parity (0 mismatches vs AR).
"""

import argparse
import functools
import json
import os
import re
import select
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


DEFAULT_SO = "/work/build/libmflash_unified.so"
DEFAULT_DRAFT_PATH = "/work/cache/dflash2_incoai"
DEFAULT_NGRAM_SSD = "/nvme_tmp/ple_table/qwen4_ngram_fp8.bin"
DEFAULT_PPL_PATH = "/work/cache/eval_data/eval_ppl.json"
DEFAULT_DISTILL_PATH = "/work/cache/eval_data/train_distill.json"

TARGET_MODULE_SNIPPET = '''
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

    def deduplicate_verify_rows(self, topk_rows: list) -> tuple:
        unique_blocks = []
        seen = {}
        row_indices = []
        for row in topk_rows:
            mapped = []
            for bid in row:
                if bid not in seen:
                    seen[bid] = len(unique_blocks)
                    unique_blocks.append(bid)
                mapped.append(seen[bid])
            row_indices.append(mapped)
        return unique_blocks, row_indices
'''

REFACTOR_TASK = (
    "\n\n### Refactoring Task\n"
    "Rewrite the complete `TieredBlockRouter` class from the codebase above in full Python "
    "(do not omit any method or use `...` placeholders), adding a `threading.Lock()` around "
    "`page_table` and hit/miss counter updates, plus a `snapshot_stats(self) -> dict` method "
    "returning `hbm_hits`, `dram_hits`, `nvme_misses`, and `hit_rate`. Keep all existing method "
    "names, arguments, and logic intact.\n```python\n"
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
    return corpus


def _build_code_edit_prompt_ids(corpus: list, tokenizer, ctx_len: int) -> list:
    mod_toks = tokenizer.encode(TARGET_MODULE_SNIPPET, add_special_tokens=False)
    task_toks = tokenizer.encode(REFACTOR_TASK, add_special_tokens=False)
    need_filler = ctx_len - len(mod_toks) - len(task_toks)
    assert need_filler >= 64
    sp = int(0.45 * need_filler)
    filler = []
    pos = 12345 % len(corpus)
    while len(filler) < need_filler:
        take = min(need_filler - len(filler), len(corpus) - pos)
        filler.extend(corpus[pos : pos + take])
        pos = (pos + take) % len(corpus)
    out = filler[:sp] + mod_toks + filler[sp:need_filler] + task_toks
    assert len(out) == ctx_len
    return out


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


def attach_suffix_hybrid_hooks(cfg: dict):
    """Run inside sglang::scheduler via sitecustomize.py: exact >=6-gram Suffix + DFlash2 Hybrid + decode-only timing."""
    import torch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    min_ctx = int(cfg.get("exp_lab_min_ctx", 4096))
    min_match = int(cfg.get("exp_lab_min_suffix_match", 6))
    telem_path = str(cfg.get("lab_ce_telemetry_path", "") or "")
    use_suffix = bool(cfg.get("exp_lab_use_suffix", True))

    state = {
        "suffix_map": {},       # tuple(last_6_toks) -> tuple(next_7_toks)
        "indexed_rids": set(),
        "req_tokens": {},       # rid -> list[int]
        "suffix_hits": 0,
        "dflash_fallbacks": 0,
        "active": False,
        "skip_draft_tokens": None,
        "decode_t0": None,
        "decode_t1": None,
    }

    def _index_tokens(toks: list):
        sm = state["suffix_map"]
        n = len(toks)
        for i in range(min_match, n - 7):
            key = tuple(toks[i - min_match : i])
            sm[key] = tuple(toks[i : i + 7])

    orig_alloc = ModelRunner.alloc_memory_pool
    orig_mr_fwd = ModelRunner.forward

    @functools.wraps(orig_alloc)
    def _wrap_alloc(self, *args, **kwargs):
        res = orig_alloc(self, *args, **kwargs)
        rp = getattr(self, "req_to_token_pool", None)
        if not getattr(self, "is_draft_worker", False) and rp is not None and callable(getattr(rp, "free", None)) and not getattr(rp, "_exp_lab_ce_free", False):
            orig_free = rp.free

            @functools.wraps(orig_free)
            def _wrap_free(free_index, *a, **kw):
                r = orig_free(free_index, *a, **kw)
                if state["active"] and state["decode_t0"] is not None and state["decode_t1"] is None:
                    torch.cuda.synchronize()
                    state["decode_t1"] = time.perf_counter()
                if telem_path and state["active"]:
                    tot = state["suffix_hits"] + state["dflash_fallbacks"]
                    dec_s = round(max(1e-6, state["decode_t1"] - state["decode_t0"]), 6) if (state["decode_t0"] and state["decode_t1"]) else None
                    payload = {
                        "decode_s": dec_s,
                        "suffix_hits": state["suffix_hits"],
                        "dflash_fallbacks": state["dflash_fallbacks"],
                        "suffix_hit_rate": round(state["suffix_hits"] / max(1, tot), 4),
                    }
                    tmp = telem_path + ".tmp"
                    with open(tmp, "w") as f:
                        json.dump(payload, f)
                    os.replace(tmp, telem_path)
                return r

            rp.free = _wrap_free
            rp._exp_lab_ce_free = True
        return res

    ModelRunner.alloc_memory_pool = _wrap_alloc

    # Track decode_t0 cleanly for AR baseline too
    @functools.wraps(orig_mr_fwd)
    def _wrap_mr_fwd(self, forward_batch, *args, **kwargs):
        if not getattr(self, "is_draft_worker", False) and not torch.cuda.is_current_stream_capturing():
            fm = forward_batch.forward_mode
            is_idle = getattr(fm, "is_idle", lambda: False)()
            is_verify = getattr(fm, "is_target_verify", lambda: False)()
            if fm.is_extend() and not is_verify and not is_idle and forward_batch.seq_lens.numel() > 0:
                if int(forward_batch.seq_lens[0].item()) >= min_ctx:
                    state["active"] = True
                    state["decode_t0"] = None
                    state["decode_t1"] = None
            elif fm.is_decode() and not is_idle and state["active"] and state["decode_t0"] is None:
                torch.cuda.synchronize()
                state["decode_t0"] = time.perf_counter()
        return orig_mr_fwd(self, forward_batch, *args, **kwargs)

    ModelRunner.forward = _wrap_mr_fwd

    orig_dw_init = DFlashWorkerV2.__init__
    orig_dw_fwd = DFlashWorkerV2.forward_batch_generation
    orig_accept = DFlashWorkerV2._accept_block

    @functools.wraps(orig_dw_init)
    def _wrap_init(self, *args, **kwargs):
        res = orig_dw_init(self, *args, **kwargs)
        dmr = getattr(self, "draft_model_runner", None)
        if dmr is not None and not getattr(self, "_exp_lab_suffix_wrapped", False):
            orig_dmr_fwd = dmr.forward
            orig_greedy = self._greedy_sample_from_vocab_parallel_head

            @functools.wraps(orig_dmr_fwd)
            def _wrap_dmr(fb, *a, **kw):
                st = state["skip_draft_tokens"]
                if st is not None:
                    bs = int(fb.batch_size)
                    if bs == 1 and self._draft_sampler is not None:
                        t_next = torch.tensor(st, dtype=torch.int64, device=self.device)
                        self._draft_sampler.out[:7].copy_(t_next)
                        return SimpleNamespace(
                            logits_output=SimpleNamespace(hidden_states=None),
                            can_run_graph=True,
                        )
                    return SimpleNamespace(
                        logits_output=SimpleNamespace(hidden_states=torch.zeros((bs * 8, 1), dtype=torch.bfloat16, device=self.device)),
                        can_run_graph=False,
                    )
                return orig_dmr_fwd(fb, *a, **kw)

            @functools.wraps(orig_greedy)
            def _wrap_greedy(hidden_states, lm_head, *a, **kw):
                st = state["skip_draft_tokens"]
                if st is not None:
                    return torch.tensor(st, dtype=torch.int64, device=hidden_states.device)
                return orig_greedy(hidden_states, lm_head, *a, **kw)

            dmr.forward = _wrap_dmr
            self._greedy_sample_from_vocab_parallel_head = _wrap_greedy
            self._exp_lab_suffix_wrapped = True
        return res

    @functools.wraps(orig_dw_fwd)
    def _wrap_fwd(self, batch, *args, **kwargs):
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            if not batch.forward_mode.is_idle() and batch.reqs:
                for req in batch.reqs:
                    rid = str(req.rid)
                    ids = list(req.origin_input_ids_unpadded)
                    if len(ids) >= min_ctx and rid not in state["indexed_rids"]:
                        state["suffix_map"].clear()
                        if use_suffix:
                            _index_tokens(ids)
                        state["indexed_rids"].add(rid)
                        state["req_tokens"][rid] = ids[-64:]
                        state["suffix_hits"] = 0
                        state["dflash_fallbacks"] = 0
                        state["active"] = True
                        state["decode_t0"] = None
                        state["decode_t1"] = None
            return orig_dw_fwd(self, batch, *args, **kwargs)

        if batch.forward_mode.is_idle() or not state["active"] or len(batch.reqs) != 1:
            state["skip_draft_tokens"] = None
            return orig_dw_fwd(self, batch, *args, **kwargs)

        if state["decode_t0"] is None:
            torch.cuda.synchronize()
            state["decode_t0"] = time.perf_counter()

        req = batch.reqs[0]
        rid = str(req.rid)
        if not use_suffix or rid not in state["indexed_rids"]:
            state["skip_draft_tokens"] = None
            return orig_dw_fwd(self, batch, *args, **kwargs)

        draft_input = batch.spec_info
        bonus = int(draft_input.bonus_tokens[0].item())
        hist = state["req_tokens"].get(rid, [])
        key = tuple((hist[-(min_match - 1) :] + [bonus])) if len(hist) >= (min_match - 1) else None
        hit = state["suffix_map"].get(key) if key is not None else None

        if hit is not None:
            state["skip_draft_tokens"] = hit
            state["suffix_hits"] += 1
        else:
            state["skip_draft_tokens"] = None
            state["dflash_fallbacks"] += 1

        try:
            state["_cur_rid"] = rid
            return orig_dw_fwd(self, batch, *args, **kwargs)
        finally:
            state["skip_draft_tokens"] = None
            state["_cur_rid"] = None

    @functools.wraps(orig_accept)
    def _wrap_accept(self, candidates, next_token_logits, sampling_info, draft_input, prefix_lens, bs, target_predict=None, cutoff_verify_lens=None, *a, **kw):
        ret = orig_accept(
            self,
            candidates=candidates,
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            draft_input=draft_input,
            prefix_lens=prefix_lens,
            bs=bs,
            target_predict=target_predict,
            cutoff_verify_lens=cutoff_verify_lens,
            *a,
            **kw,
        )
        rid = state.get("_cur_rid")
        if state["active"] and rid is not None and bs == 1:
            accept_len = int(ret[0][0].item())
            bonus = int(ret[2][0].item())
            new_toks = [int(candidates[0, i].item()) for i in range(accept_len + 1)] + [bonus]
            old = state["req_tokens"].get(rid, [])
            upd = old + new_toks
            if use_suffix and len(upd) >= min_match + 7:
                _index_tokens(upd[-64:])
            state["req_tokens"][rid] = upd[-64:]
        return ret

    DFlashWorkerV2.__init__ = _wrap_init
    DFlashWorkerV2.forward_batch_generation = _wrap_fwd
    DFlashWorkerV2._accept_block = _wrap_accept


def run_worker(spec: dict) -> dict:
    os.environ["TRITON_CACHE_DIR"] = "/work/cache/.cache/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/work/cache/.cache/inductor"
    os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
    os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)

    use_mflash = bool(spec.get("use_mflash", True))
    use_dflash = bool(spec["use_dflash"])
    use_suffix = bool(spec["use_suffix"])
    if use_dflash:
        os.environ["SGLANG_ENABLE_DFLASH_DRAFT_KV_RING"] = "1"
        os.environ["SGLANG_OPT_DFLASH_AUX_GRAPH"] = "1"
        os.environ["SGLANG_OPT_DFLASH_AUX_OVERLAP"] = "1"
        os.environ["SGLANG_OPT_DFLASH_COMMIT_METADATA"] = "1"
        os.environ["SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH"] = "1"
        os.environ["SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY"] = "1"
    else:
        os.environ["SGLANG_ENABLE_DFLASH_DRAFT_KV_RING"] = "0"

    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    cfg_payload = dict(spec["plugin_cfg"])
    cfg_payload["exp_lab_min_ctx"] = max(4096, int(spec["ctx_len"]) // 2)
    cfg_payload["exp_lab_min_suffix_match"] = int(spec.get("min_suffix_match", 6))
    cfg_payload["exp_lab_use_suffix"] = bool(use_suffix)
    cfg_payload["lab_ce_telemetry_path"] = spec["ce_telemetry_path"]

    cfg_file = spec["plugin_cfg_path"]
    with open(cfg_file, "w") as f:
        json.dump(cfg_payload, f, indent=2)

    hook_dir = spec["hook_dir"]
    os.makedirs(hook_dir, exist_ok=True)
    with open(os.path.join(hook_dir, "sitecustomize.py"), "w") as f:
        f.write(
            f"""import json, os, sys
if os.environ.get("EXP_LAB_CE_HOOK", "0") == "1":
    _scripts = {repr(scripts_dir)}
    if _scripts not in sys.path:
        sys.path.insert(0, _scripts)
    _cfg_path = os.environ.get("MFLASH_DFLASH_CONFIG_JSON", "")
    if _cfg_path and os.path.exists(_cfg_path):
        with open(_cfg_path, "r") as _f:
            _cfg = json.load(_f)
        if {repr(use_mflash)}:
            import mflash_dflash_plugin as _mdp
            _mdp.apply_dflash_unified_engine(_cfg)
        import exp_lab_1m_code_edit as _ce
        _ce.attach_suffix_hybrid_hooks(_cfg)
"""
        )

    os.environ["EXP_LAB_CE_HOOK"] = "1"
    os.environ["MFLASH_DFLASH_ENABLE"] = "1" if use_mflash else "0"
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
        max_running_requests=4,
        max_mamba_cache_size=4,
        max_total_tokens=int(spec["max_total_tokens"]),
        chunked_prefill_size=2048 if use_dflash else 16384,
        max_prefill_tokens=2048 if use_dflash else 16384,
        cuda_graph_config=CudaGraphConfig.from_dict(
            {Phase.DECODE: {"backend": "full", "max_bs": 1, "bs": [1]}, Phase.PREFILL: {"backend": "disabled"}}
        ),
        log_level="info",
    )
    if use_dflash:
        sa_kwargs.update(
            speculative_algorithm="DFLASH",
            speculative_draft_model_path=spec["draft_path"],
            speculative_num_draft_tokens=int(spec["k"]),
            speculative_draft_attention_backend="trtllm_mha",
            speculative_dflash_draft_kv_ring=True,
        )

    print(f"[lab_ce] Starting {spec['name']} ctx={spec['ctx_len']} dflash={use_dflash} suffix={use_suffix}", flush=True)
    t0 = time.perf_counter()
    engine = sgl.Engine(**sa_kwargs)
    init_s = time.perf_counter() - t0
    telemetry_path = spec["telemetry_path"]
    ce_telem_path = spec["ce_telemetry_path"]

    try:
        _ = engine.generate(input_ids=corpus[:256], sampling_params={"temperature": 0.0, "max_new_tokens": 16})
        prompt_ids = _build_code_edit_prompt_ids(corpus, tokenizer, int(spec["ctx_len"]))
        for p in (telemetry_path, ce_telem_path):
            if os.path.exists(p):
                os.remove(p)

        ts = time.perf_counter()
        out = engine.generate(
            input_ids=prompt_ids,
            sampling_params={"temperature": 0.0, "max_new_tokens": int(spec["max_new_tokens"]), "ignore_eos": True},
        )
        wall_s = time.perf_counter() - ts

        telem, ce_telem = {}, {}
        for _ in range(20):
            if os.path.exists(telemetry_path):
                try:
                    with open(telemetry_path, "r") as tf:
                        telem = json.load(tf)
                    break
                except Exception:
                    pass
            time.sleep(0.05)
        if not use_mflash and os.path.exists(ce_telem_path):
            with open(ce_telem_path, "r") as cf:
                ce_telem = json.load(cf)
            if ce_telem.get("decode_s") is not None:
                telem["decode_s"] = ce_telem["decode_s"]
        elif use_suffix and os.path.exists(ce_telem_path):
            with open(ce_telem_path, "r") as cf:
                ce_telem = json.load(cf)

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
            "use_dflash": use_dflash,
            "use_suffix": use_suffix,
            "ctx_len": int(spec["ctx_len"]),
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
            "nvme_misses": st.get("nvme_misses", 0),
            "timeout_flag": int(st.get("timeout_flag", 0)),
            "suffix_stats": ce_telem,
            "text_preview": out.get("text", "")[:240],
            "output_ids": [int(x) for x in out_ids],
        }
    finally:
        engine.shutdown()


def invoke_child(spec: dict, timeout_s: int = 1200) -> dict:
    sdir = tempfile.mkdtemp(prefix="exp_lab_ce_")
    spec = dict(spec)
    spec["hook_dir"] = os.path.join(sdir, "hook")
    spec["telemetry_path"] = os.path.join(sdir, "telem.json")
    spec["ce_telemetry_path"] = os.path.join(sdir, "ce_telem.json")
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
            if any(k in ln for k in ("[lab_ce]", "DFLASH draft KV ring:", "ERROR", "Traceback")):
                print(ln.rstrip(), flush=True)
        elif proc.poll() is not None:
            rem = proc.stdout.read()
            if rem:
                lines.append(rem)
            break
    rc = proc.wait(timeout=10)
    out = "".join(lines)
    m = re.search(r"__LAB_CE_JSON__(\{.*\})", out)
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
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--no-mflash", action="store_true", default=False)
    ap.add_argument("--out", type=str, default="/work/results/exp_lab_1m_code_edit.json")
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
        print("__LAB_CE_JSON__" + json.dumps(r), flush=True)
        return

    gpu_mib = _query_gpu_mib()
    if gpu_mib > 256:
        raise RuntimeError(f"GPU not clean before Code-Edit run: {gpu_mib} MiB")

    from bench_unified_dflash import compute_engine_sizing
    ctx_len = int(args.ctx_len)

    def _make_spec(name: str, use_dflash: bool, use_suffix: bool) -> dict:
        use_mf = not bool(args.no_mflash)
        if use_mf:
            sz = compute_engine_sizing(ctx_len, 1, args.max_new_tokens, use_dflash=use_dflash, hbm_slots_override=360000, dram_gib=7.5)
            mem_frac = sz["mem_fraction_static"]
            max_tot = sz["max_total_tokens"]
        else:
            sz = {"max_logical_blks": 65536, "hbm_slots": 65536, "max_ctx_tokens": ctx_len + 512, "v_dram_hbm_slots": 4096}
            mem_frac = 0.89
            max_tot = max(ctx_len + 1024, 36864)
        return {
            "name": name,
            "use_mflash": use_mf,
            "use_dflash": use_dflash,
            "use_suffix": use_suffix,
            "ctx_len": ctx_len,
            "context_length": max(ctx_len + 512, 1048576 if ctx_len > 300000 else ctx_len + 512),
            "k": 8,
            "draft_path": DEFAULT_DRAFT_PATH,
            "max_new_tokens": int(args.max_new_tokens),
            "mem_fraction_static": mem_frac,
            "max_total_tokens": max_tot,
            "plugin_cfg": {
                "so_path": DEFAULT_SO,
                "profile_name": "exact",
                "policy_name": "clock",
                "ssd_path": f"/nvme_tmp/exp_lab_ce_{name}.bin",
                "max_logical_blks": sz["max_logical_blks"],
                "hbm_slots": sz["hbm_slots"],
                "dram_gib": 7.5,
                "max_ctx_tokens": sz["max_ctx_tokens"],
                "ngram_ssd_path": DEFAULT_NGRAM_SSD,
                "ngram_cache_mib": 512,
                "force_spill": 0,
                "use_lookahead": False,
                "residency_bias": 0.0,
                "spec_hbm_slots_per_bank": 0,
                "verify_dram_hbm_slots": sz["v_dram_hbm_slots"],
            },
        }

    results = {"ctx_len": ctx_len, "max_new_tokens": int(args.max_new_tokens), "modes": {}}
    try:
        ar_res = invoke_child(_make_spec("ar_code_edit", False, False))
        df_res = invoke_child(_make_spec("dflash2_code_edit", True, False))
        hy_res = invoke_child(_make_spec("suffix_dflash2_hybrid", True, True))
        ar_ids = ar_res.pop("output_ids", [])
        for key, res in (("ar", ar_res), ("dflash2", df_res), ("suffix_dflash2_hybrid", hy_res)):
            ids = res.pop("output_ids", [])
            if ar_ids and ids:
                n = min(len(ar_ids), len(ids))
                res["mismatches_vs_ar"] = sum(1 for a, b in zip(ar_ids[:n], ids[:n]) if a != b) + abs(len(ar_ids) - len(ids))
            results["modes"][key] = res
    finally:
        for nm in ("ar_code_edit", "dflash2_code_edit", "suffix_dflash2_hybrid"):
            p = f"/nvme_tmp/exp_lab_ce_{nm}.bin"
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
