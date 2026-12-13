#!/usr/bin/env python3
"""Unified MFlashKV Benchmark & NIAH Sanity Runner (ABI v2).

Drives libmflash_unified.so via the unified src/mflash_unified.h v2 C ABI across:
  - 3-tier exclusive FP8 KV engine (CACHE_RESIDENT_L1 / CACHE_RESIDENT_L1_L2 / CACHE_SPILL_NVME)
  - Optional L-3 Lookahead (default m=3) or Layer-L selection (--no-lookahead, m=0)
  - Configurable host DRAM KV budget (--dram-gib 0..16, including 0 GiB)

Supports:
  1. Single-cell or multi-cell benchmark sweeps (--ctx / --bs or --ctx-list / --bs-list)
  2. NIAH accuracy & timeout_flag==0 sanity checks (--parity-check --niah-ctxs ...)
"""
import argparse
import ctypes
import fcntl
import functools
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import traceback
from array import array

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
QSA_TO_IDX = {lid: i for i, lid in enumerate(QSA_LAYERS)}
MAX_ACTIVE_SLOTS = 104

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_SO = os.path.join(REPO_ROOT, "build", "libmflash_unified.so")
_REPO_ADAPTERS = os.path.join(REPO_ROOT, "cache", "lookahead_adapters_m3.pt")
DEFAULT_SO = _REPO_SO if (os.path.exists(_REPO_SO) or not os.path.exists("/work/build/libmflash_unified.so")) else "/work/build/libmflash_unified.so"
DEFAULT_ADAPTERS = _REPO_ADAPTERS if (os.path.exists(_REPO_ADAPTERS) or not os.path.exists("/work/cache/lookahead_adapters_m3.pt")) else "/work/cache/lookahead_adapters_m3.pt"

# CacheTierState (ABI v2)
CACHE_IDLE = 0
CACHE_RESIDENT_L1 = 1
CACHE_RESIDENT_L1_L2 = 2
CACHE_SPILL_NVME = 3


class UnifiedConfig(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("num_qsa_layers", ctypes.c_uint32),
        ("max_bs", ctypes.c_uint32),
        ("max_logical_blks", ctypes.c_uint32),
        ("hbm_slots_total", ctypes.c_uint32),
        ("decode_free_per_layer", ctypes.c_uint32),
        ("uva_ctas", ctypes.c_uint32),
        ("io_workers", ctypes.c_uint32),
        ("dram_budget_bytes", ctypes.c_uint64),
        ("nvme_cap_bytes", ctypes.c_uint64),
        ("nvme_path", ctypes.c_char_p),
    ]


class UnifiedStats(ctypes.Structure):
    _fields_ = [
        ("decode_steps", ctypes.c_uint64),
        ("hbm_hits", ctypes.c_uint64),
        ("dram_hits", ctypes.c_uint64),
        ("nvme_misses", ctypes.c_uint64),
        ("io_spans", ctypes.c_uint64),
        ("gpu_bypass_steps", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("flush_enqueued", ctypes.c_uint64),
        ("flush_completed", ctypes.c_uint64),
        ("timeout_flag", ctypes.c_uint64),
        ("active_tier", ctypes.c_int32),
        ("uring_caps", ctypes.c_uint32),
        ("uva_wait_ms_avg", ctypes.c_double),
        ("io_wait_ms_avg", ctypes.c_double),
        ("flush_drain_ms_avg", ctypes.c_double),
        ("bg_lru_ms_avg", ctypes.c_double),
    ]


class UnifiedNgramStats(ctypes.Structure):
    _fields_ = [
        ("gathers", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
        ("cache_misses", ctypes.c_uint64),
        ("unique_sectors_read", ctypes.c_uint64),
        ("io_spans", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("prefill_gathers", ctypes.c_uint64),
        ("decode_gathers", ctypes.c_uint64),
        ("timeout_flag", ctypes.c_uint64),
        ("cache_slots", ctypes.c_uint64),
        ("num_rows", ctypes.c_uint64),
        ("attached", ctypes.c_int32),
        ("pad", ctypes.c_uint32),
        ("io_wait_ms_avg", ctypes.c_double),
    ]


assert ctypes.sizeof(UnifiedConfig) == 56, f"Unexpected UnifiedConfig size {ctypes.sizeof(UnifiedConfig)}"
assert ctypes.sizeof(UnifiedStats) == 120, f"Unexpected UnifiedStats size {ctypes.sizeof(UnifiedStats)}"
assert ctypes.sizeof(UnifiedNgramStats) == 104, f"Unexpected UnifiedNgramStats size {ctypes.sizeof(UnifiedNgramStats)}"


def get_host_rss_gib():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 3)
    except Exception:
        pass
    return 0.0


def get_gpu_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()
        used, tot = [int(x.strip()) for x in out[0].split(",")]
        return used, tot
    except Exception:
        return int(torch.cuda.memory_allocated() / (1024 * 1024)), 32607


def is_oom_error(exc: Exception) -> bool:
    tb = traceback.format_exc()
    s = f"{exc}\n{tb}".lower()
    return (
        isinstance(exc, torch.cuda.OutOfMemoryError)
        or "out of memory" in s
        or "outofmemoryerror" in s
        or "cuda_oom" in s
        or "mflash_u_create failed" in s
        or "mflash_u_ngram_gather_async failed rc=-12" in s
        or "read_selected_prefill rc=-12" in s
        or ("cudaerror" in s and "memory" in s)
    )


def oom_evidence(exc: Exception) -> str | None:
    """Return the OOM-like exception in the __cause__/__context__ chain (root cause first)."""
    chain, seen, cur = [], set(), exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__
    for e in reversed(chain):
        s = f"{type(e).__name__}: {e}"
        sl = s.lower()
        if (
            isinstance(e, torch.cuda.OutOfMemoryError)
            or "out of memory" in sl
            or "rc=-12" in sl
            or "mflash_u_create failed" in sl
        ):
            return s[:600]
    return None


def prezero_ssd_file_safely(ssd_path: str, file_bytes: int):
    os.makedirs(os.path.dirname(ssd_path), exist_ok=True)
    fd = os.open(ssd_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        st = os.fstat(fd)
        if st.st_size >= file_bytes:
            return
        try:
            os.posix_fallocate(fd, 0, file_bytes)
            return
        except OSError:
            os.ftruncate(fd, file_bytes)
        chunk_b = 16 * 1024 * 1024
        zbuf = bytes(chunk_b)
        start_off = min(int(st.st_size), int(st.st_blocks * 512))
        start_off = (start_off // chunk_b) * chunk_b
        off = start_off
        while off < file_bytes:
            cur = min(chunk_b, file_bytes - off)
            buf = zbuf if cur == chunk_b else bytes(cur)
            w = os.pwrite(fd, buf, off)
            if w != cur:
                raise RuntimeError(f"prezero pwrite short {w} != {cur}")
            off += cur
        os.fdatasync(fd)
    finally:
        os.close(fd)


class LookaheadQueryAdapter(nn.Module):
    def __init__(self, hidden_size=2048, q_dim=512, rank=512):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.lin = nn.Linear(hidden_size, q_dim, bias=False)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, q_dim, bias=False)
        self.lin_down_w = None

    def forward(self, h_la: torch.Tensor, q_base: torch.Tensor) -> torch.Tensor:
        hn = F.rms_norm(h_la, (h_la.shape[-1],), self.norm.weight, 1e-6)
        if self.lin_down_w is not None:
            ld = F.linear(hn, self.lin_down_w)
            return q_base + ld[:, :512] + F.linear(F.silu(ld[:, 512:]), self.up.weight)
        return q_base + F.linear(hn, self.lin.weight) + F.linear(F.silu(F.linear(hn, self.down.weight)), self.up.weight)


def load_adapters(path: str):
    ckpt = torch.load(path, map_location="cuda")
    out = {}
    for k, sd in ckpt.items():
        lid = int(k)
        m = LookaheadQueryAdapter().cuda()
        m.load_state_dict(sd)
        m = m.to(torch.bfloat16).eval()
        m.lin_down_w = torch.cat([m.lin.weight.data, m.down.weight.data], dim=0).contiguous()
        out[lid] = m
    return out


def load_unified_lib(so_path: str):
    lib = ctypes.CDLL(so_path)
    lib.mflash_u_set_fp8_lut.argtypes = [ctypes.c_void_p]
    lib.mflash_u_set_fp8_lut.restype = None

    lib.mflash_u_create.argtypes = [ctypes.POINTER(UnifiedConfig), ctypes.c_uint64, ctypes.c_uint64]
    lib.mflash_u_create.restype = ctypes.c_void_p
    lib.mflash_u_destroy.argtypes = [ctypes.c_void_p]
    lib.mflash_u_destroy.restype = None
    lib.mflash_u_reset_all.argtypes = [ctypes.c_void_p]
    lib.mflash_u_reset_all.restype = None
    lib.mflash_u_set_idle.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.mflash_u_set_idle.restype = None

    lib.mflash_u_set_runtime_knobs.argtypes = [
        ctypes.c_void_p, ctypes.c_float, ctypes.c_int32,
    ]
    lib.mflash_u_set_runtime_knobs.restype = None

    lib.mflash_u_register_request.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32]
    lib.mflash_u_register_request.restype = ctypes.c_int
    lib.mflash_u_write_prefill.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.mflash_u_write_prefill.restype = ctypes.c_int
    lib.mflash_u_add_prefill_hotness.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.mflash_u_add_prefill_hotness.restype = None
    lib.mflash_u_read_selected_prefill.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.mflash_u_read_selected_prefill.restype = ctypes.c_int

    lib.mflash_u_prepare_decode.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.mflash_u_prepare_decode.restype = ctypes.c_int
    lib.mflash_u_apply_residency_bias.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.mflash_u_apply_residency_bias.restype = None
    lib.mflash_u_post_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.mflash_u_post_layer.restype = None
    lib.mflash_u_finish_and_pack.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.mflash_u_finish_and_pack.restype = None

    lib.mflash_u_save_session.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p]
    lib.mflash_u_save_session.restype = ctypes.c_int
    lib.mflash_u_load_session.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32]
    lib.mflash_u_load_session.restype = ctypes.c_int
    lib.mflash_u_drain_flushes.argtypes = [ctypes.c_void_p]
    lib.mflash_u_drain_flushes.restype = None
    lib.mflash_u_reset_stats.argtypes = [ctypes.c_void_p]
    lib.mflash_u_reset_stats.restype = None
    lib.mflash_u_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(UnifiedStats)]
    lib.mflash_u_get_stats.restype = None

    lib.mflash_u_ngram_attach.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32),
    ]
    lib.mflash_u_ngram_attach.restype = ctypes.c_int
    lib.mflash_u_ngram_gather_async.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.mflash_u_ngram_gather_async.restype = ctypes.c_int
    lib.mflash_u_ngram_reset_stats.argtypes = [ctypes.c_void_p]
    lib.mflash_u_ngram_reset_stats.restype = None
    lib.mflash_u_ngram_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(UnifiedNgramStats)]
    lib.mflash_u_ngram_get_stats.restype = None

    lut_u16 = (
        torch.arange(256, dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .to(torch.bfloat16)
        .view(torch.uint16)
        .numpy()
    )
    lib.mflash_u_set_fp8_lut(np.ascontiguousarray(lut_u16, dtype=np.uint16).ctypes.data)
    return lib


def _fits_fast_resident(
    ctx_v: int,
    bs_v: int,
    hbm_slots_v: int,
    dram_gib_v: float,
    force_spill_v: int,
    reserve_blks_v: int = None,
) -> bool:
    """Mirror mflash_u_prepare_decode resident L1 / L1+L2 capacity decision before CUDA graph capture."""
    if int(force_spill_v) != 0:
        return False
    spl = int(hbm_slots_v) // 10
    res_blks_est = int(reserve_blks_v) if reserve_blks_v is not None else (24 if bs_v >= 64 else (32 if bs_v >= 40 else 64))
    dec_res = bs_v * res_blks_est
    decode_free_per_layer = 16384
    need_blks = bs_v * (ctx_v // 4)
    if (need_blks + dec_res) <= spl and dec_res <= decode_free_per_layer:
        return True
    dram_bytes = int(round(float(dram_gib_v) * (1024.0 ** 3)))
    dram_slots_pl = (dram_bytes // 4096) // 10
    if dram_slots_pl <= 0:
        return False
    max_dec_res = min(decode_free_per_layer, max(0, spl - 256))
    if dec_res > max_dec_res:
        return False
    return need_blks <= (spl - dec_res) + dram_slots_pl


class UnifiedEngineController:
    def __init__(
        self,
        model_runner,
        lib,
        ssd_path: str,
        max_logical_blks: int,
        hbm_slots: int,
        dram_gib: float,
        adapters: dict,
        max_ctx_tokens: int = 132096,
        residency_bias: float = 0.35,
        max_gap: int = 1,
        force_spill: int = 0,
        capture_topk_debug: bool = False,
        ngram_ssd_path: str = "",
        ngram_cache_mib: int = 512,
        use_lookahead: bool = True,
    ):
        self.model_runner = model_runner
        self.lib = lib
        self.max_logical_blks = int(max_logical_blks)
        self.hbm_slots = int(hbm_slots)
        self.dram_gib = float(dram_gib)
        self.dram_bytes = int(round(self.dram_gib * (1024.0 ** 3)))
        self.ssd_path = ssd_path

        self.adapters = adapters or {}
        has_all_adapters = bool(self.adapters) and all(lid in self.adapters for lid in QSA_LAYERS)
        self.use_lookahead = bool(use_lookahead and has_all_adapters)
        self.lookahead_m = 3 if self.use_lookahead else 0
        self.residency_bias = float(residency_bias)
        self.max_gap = int(max_gap)
        self.force_spill = int(force_spill)
        self.record_topk_debug = bool(capture_topk_debug)
        self.offload_active = True
        self.active_tier = CACHE_IDLE
        self.next_expected_tokens = 32768
        self._last_cg_pack = {}

        # Contiguous LBA NVMe capacity (pure 4 KiB FP8)
        self.nvme_cap_bytes = (10 * self.max_logical_blks + 16384) * 4096

        self.layers = model_runner.model.model.layers
        self.full_backend = model_runner.attn_backend.full_attn_backend
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            _resolve_flash_attn_varlen_func,
            _resolve_trtllm_sparse_decode,
        )
        self.trtllm_decode = _resolve_trtllm_sparse_decode()
        self.fa_func = _resolve_flash_attn_varlen_func()
        assert self.trtllm_decode is not None, "Expected SM120 trtllm_decode"

        self.hbm_pool_u8 = torch.zeros((max(self.hbm_slots, 10), 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
        self.tail_kv = torch.zeros((MAX_ACTIVE_SLOTS, 10, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
        self.debug_topk_buf = torch.full((10, MAX_ACTIVE_SLOTS, 512), -1, dtype=torch.int32, device="cuda")

        # Probe VRAM before pre-zeroing NVMe file
        probe_ints = 10 * self.max_logical_blks + (2 * 1024 * 1024)
        tmp_probe = torch.empty((probe_ints,), dtype=torch.int32, device="cuda")
        del tmp_probe
        torch.cuda.empty_cache()

        prezero_ssd_file_safely(self.ssd_path, self.nvme_cap_bytes)
        torch.cuda.synchronize()

        cfg = UnifiedConfig()
        cfg.abi_version = 2
        cfg.num_qsa_layers = 10
        cfg.max_bs = MAX_ACTIVE_SLOTS
        cfg.max_logical_blks = self.max_logical_blks
        cfg.hbm_slots_total = self.hbm_slots
        cfg.decode_free_per_layer = 16384
        cfg.uva_ctas = 256
        cfg.io_workers = 8
        cfg.dram_budget_bytes = self.dram_bytes
        cfg.nvme_cap_bytes = self.nvme_cap_bytes
        cfg.nvme_path = self.ssd_path.encode()

        self.eng = lib.mflash_u_create(
            ctypes.byref(cfg), self.hbm_pool_u8.data_ptr(), self.tail_kv.data_ptr()
        )
        if not self.eng:
            self.hbm_pool_u8 = None
            self.tail_kv = None
            torch.cuda.empty_cache()
            raise RuntimeError("CUDA_OOM: mflash_u_create failed")

        lib.mflash_u_set_idle(self.eng, 1)
        self._sync_runtime_knobs()

        pool = model_runner.token_to_kv_pool
        ks0 = pool.get_qsa_key_state_buffer(QSA_LAYERS[0])
        self.dummy_key_state = torch.zeros(
            (MAX_ACTIVE_SLOTS, ks0.shape[1] * ks0.shape[2]), dtype=ks0.dtype, device="cuda"
        )
        self.dummy_rope_pos = torch.zeros((MAX_ACTIVE_SLOTS, 3), dtype=torch.int64, device="cuda")
        self.dummy_cache_loc = torch.arange(MAX_ACTIVE_SLOTS, dtype=torch.int64, device="cuda")
        self.dummy_qk_buf = torch.zeros((10, MAX_ACTIVE_SLOTS, 640), dtype=torch.bfloat16, device="cuda")
        self.dummy_topk = torch.full((MAX_ACTIVE_SLOTS, 512), -1, dtype=torch.int32, device="cuda")
        self.qsa_comp_dtype = pool.qsa_compressed_dtype
        self.rope_axis_maps = {
            lid: self.layers[lid].indexer._rope_axis_map(torch.device("cuda")) for lid in QSA_LAYERS
        }

        self._host_raw = None
        self._host_aligned = None
        self._chunk_gpu_k = None
        self._chunk_gpu_v = None
        self.ngram_ssd_path = str(ngram_ssd_path or "")
        self.ngram_cache_mib = int(ngram_cache_mib)
        self.ngram_attached = False
        if self.ngram_ssd_path:
            self.ngram_attached = attach_ngram_ssd_to_engine(
                model_runner, lib, self.eng, self.ngram_ssd_path, self.ngram_cache_mib
            )
            if not self.ngram_attached:
                raise RuntimeError(f"Failed to attach N-gram SSD cache from {self.ngram_ssd_path}")
        self._install_hooks()

    def _sync_runtime_knobs(self):
        eff_bias = self.residency_bias if self.active_tier == CACHE_SPILL_NVME else 0.0
        self.lib.mflash_u_set_runtime_knobs(
            self.eng,
            ctypes.c_float(eff_bias),
            ctypes.c_int32(self.max_gap),
        )

    def _ensure_host_buf(self, n_bytes: int):
        if self._host_aligned is None or self._host_aligned.nbytes < n_bytes:
            raw = np.empty(n_bytes + 4096, dtype=np.uint8)
            off = (4096 - (raw.ctypes.data % 4096)) % 4096
            self._host_raw = raw
            self._host_aligned = raw[off : off + n_bytes]
        return self._host_aligned[:n_bytes]

    def ensure_chunk_scratch(self, total_tokens: int):
        if self._chunk_gpu_k is None or self._chunk_gpu_k.shape[0] < total_tokens:
            self._chunk_gpu_k = None
            self._chunk_gpu_v = None
            torch.cuda.empty_cache()
            self._chunk_gpu_k = torch.empty((total_tokens, 2, 256), dtype=torch.bfloat16, device="cuda")
            self._chunk_gpu_v = torch.empty((total_tokens, 2, 256), dtype=torch.bfloat16, device="cuda")
        return self._chunk_gpu_k[:total_tokens], self._chunk_gpu_v[:total_tokens]

    def release_chunk_scratch(self):
        if self._chunk_gpu_k is not None:
            self._chunk_gpu_k = None
            self._chunk_gpu_v = None
            torch.cuda.empty_cache()

    def set_runtime_knobs(self, residency_bias=None, max_gap=None):
        if residency_bias is not None:
            self.residency_bias = float(residency_bias)
        if max_gap is not None:
            self.max_gap = int(max_gap)
        self._sync_runtime_knobs()

    def reset_for_new_workload(self):
        if self.eng:
            self.lib.mflash_u_set_idle(self.eng, 1)
            self.lib.mflash_u_reset_all(self.eng)
        if self.tail_kv is not None:
            self.tail_kv.zero_()
        self.active_tier = CACHE_IDLE
        self._sync_runtime_knobs()

    def set_idle(self, idle: bool = True):
        if self.eng:
            self.lib.mflash_u_set_idle(self.eng, 1 if idle else 0)
            if idle:
                self.active_tier = CACHE_IDLE
                self._sync_runtime_knobs()

    def reset_stats(self):
        if self.eng:
            self.lib.mflash_u_reset_stats(self.eng)
            if self.ngram_attached:
                self.lib.mflash_u_ngram_reset_stats(self.eng)

    def prepare_decode(self, req_slots_np, reserve_decode_blks=64):
        arr = np.ascontiguousarray(req_slots_np, dtype=np.int32)
        self.active_tier = int(
            self.lib.mflash_u_prepare_decode(
                self.eng, arr.ctypes.data, len(arr), int(reserve_decode_blks), int(self.force_spill)
            )
        )
        self._sync_runtime_knobs()
        return self.active_tier

    def get_stats(self, timed_steps: int = 1):
        st = UnifiedStats()
        self.lib.mflash_u_get_stats(self.eng, ctypes.byref(st))
        hbm_hits = int(st.hbm_hits)
        dram_hits = int(st.dram_hits)
        nvme_misses = int(st.nvme_misses)
        total_blks = hbm_hits + dram_hits + nvme_misses
        steps = max(1, int(timed_steps))
        return {
            "decode_steps": int(st.decode_steps),
            "hbm_hits": hbm_hits,
            "dram_hits": dram_hits,
            "nvme_misses": nvme_misses,
            "io_spans": int(st.io_spans),
            "gpu_bypass_steps": int(st.gpu_bypass_steps),
            "evictions": int(st.evictions),
            "flush_enqueued": int(st.flush_enqueued),
            "flush_completed": int(st.flush_completed),
            "timeout_flag": int(st.timeout_flag),
            "active_tier": int(st.active_tier),
            "uring_caps": int(st.uring_caps),
            "uva_wait_ms_avg": float(st.uva_wait_ms_avg),
            "io_wait_ms_avg": float(st.io_wait_ms_avg),
            "flush_drain_ms_avg": float(st.flush_drain_ms_avg),
            "bg_lru_ms_avg": float(st.bg_lru_ms_avg),
            "hit_rate": 0.0 if total_blks == 0 else (1.0 - nvme_misses / total_blks),
            "dram_hit_rate": 0.0 if total_blks == 0 else (dram_hits / total_blks),
            "nvme_miss_rate": 0.0 if total_blks == 0 else (nvme_misses / total_blks),
            "mb_per_step": (nvme_misses * 4096.0) / (steps * 1e6),
            "ngram": get_ngram_stats_dict(self.lib, self.eng) if self.ngram_attached else None,
        }

    def destroy(self):
        if getattr(self, "eng", None):
            self.lib.mflash_u_destroy(self.eng)
            self.eng = None

    def _install_hooks(self):
        ctrl = self
        from sglang.kernels.ops.attention.fast_topk import fast_topk
        from sglang.kernels.ops.attention.qsa_indexer import qsa_index_q_norm_rope_store
        from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata
        from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode
        from sglang.srt.layers.attention.qsa.qsa_indexer import build_rope_position_matrix
        from sglang.srt.layers.attention.qsa.sparse_attn import (
            sparse_gqa_fwd_interface_triton,
            sparse_gqa_fwd_interface_triton_ck,
        )

        # 1. Layer-level hooks (Lookahead L-3 + Layer L Indexer)
        if ctrl.use_lookahead:
            missing_lids = [lid for lid in QSA_LAYERS if lid not in ctrl.adapters]
            assert not missing_lids, f"Partial lookahead adapters missing for layers {missing_lids}"
        for lid, layer in enumerate(self.layers):
            target_lid = lid + ctrl.lookahead_m
            if ctrl.use_lookahead and target_lid in QSA_TO_IDX:
                orig_ffn_prep = layer.ffn_boundary.prepare

                @functools.wraps(orig_ffn_prep)
                def wrap_ffn_prep(
                    hidden_states, forward_batch,
                    _orig=orig_ffn_prep, _tgt=target_lid, _q_idx=QSA_TO_IDX[target_lid],
                ):
                    out = _orig(hidden_states, forward_batch)
                    if not (ctrl.offload_active and forward_batch.forward_mode.is_decode()):
                        return out

                    idx_meta = get_qsa_indexer_metadata(ctrl.full_backend, _tgt, forward_batch)
                    bs = idx_meta.sequence_lengths.shape[0]
                    h_la = out[:bs]
                    pos = forward_batch.positions
                    pos_valid = (pos[:, :bs] if pos.ndim == 2 else pos[:bs]).long()
                    lpos = idx_meta.decode_logical_positions
                    if lpos is None:
                        lpos = idx_meta.sequence_lengths - 1
                    lpos = lpos[:bs]
                    pre_comp_lens = torch.div(lpos, 4, rounding_mode="floor").to(torch.int32)
                    idx_mod = ctrl.layers[_tgt].indexer
                    q_heads_padded = ((idx_mod.index_n_heads + 7) // 8) * 8

                    q_base = idx_mod.index_qk_proj(h_la)[0][:, :512]
                    q_raw_bf16 = ctrl.adapters[_tgt](h_la, q_base)
                    qk_buf = ctrl.dummy_qk_buf[_q_idx, :bs]
                    qk_buf[:, :512] = q_raw_bf16
                    q_pred = qsa_index_q_norm_rope_store(
                        qk_buf, pos_valid, idx_mod.rotary_emb.cos_sin_cache, ctrl.rope_axis_maps[_tgt],
                        idx_mod.q_layernorm.weight.data, ctrl.dummy_cache_loc[:bs],
                        ctrl.dummy_key_state, ctrl.dummy_rope_pos,
                        idx_mod.index_n_heads, idx_mod.rotary_emb.rotary_dim,
                        idx_mod.q_layernorm.variance_epsilon, idx_mod.rotary_emb.is_neox_style,
                        q_heads_padded=q_heads_padded, out_dtype=ctrl.qsa_comp_dtype,
                    )
                    row_reqs = (
                        idx_meta.req_pool_indices[:bs]
                        if idx_meta.req_pool_indices is not None
                        else forward_batch.req_pool_indices[:bs]
                    ).to(torch.int32)
                    slens_i32 = idx_meta.sequence_lengths[:bs].to(torch.int32)
                    st = torch.cuda.current_stream().cuda_stream

                    comp_cache, page_table, _, max_model_len = idx_meta.get_decode_mqa_inputs(_tgt)
                    logits = qsa_mqa_decode(
                        q_pred, comp_cache, page_table, pre_comp_lens, max_model_len,
                        min_scored_len=idx_mod.block_topk,
                    )
                    ctrl.lib.mflash_u_apply_residency_bias(
                        ctrl.eng, _q_idx, bs, logits.shape[1],
                        logits.data_ptr(), 0, row_reqs.data_ptr(), pre_comp_lens.data_ptr(), st,
                    )
                    blk_pred = fast_topk(logits, pre_comp_lens, topk=idx_mod.block_topk, row_starts=None)

                    if ctrl.record_topk_debug:
                        ctrl.debug_topk_buf[_q_idx, :bs].copy_(blk_pred)
                    ctrl.lib.mflash_u_post_layer(
                        ctrl.eng, _q_idx, bs, blk_pred.shape[1],
                        blk_pred.data_ptr(), row_reqs.data_ptr(), slens_i32.data_ptr(), st, 0,
                    )
                    return out

                layer.ffn_boundary.prepare = wrap_ffn_prep

            if lid in QSA_TO_IDX:
                idx_mod = layer.indexer
                orig_idx_fwd = idx_mod._forward_impl
                q_idx = QSA_TO_IDX[lid]

                @functools.wraps(orig_idx_fwd)
                def wrap_idx_fwd(
                    hidden_states, positions, forward_batch, indexer_metadata,
                    cp_global_rope_positions=None,
                    _orig=orig_idx_fwd, _idx=idx_mod, _lid=lid, _q_idx=q_idx,
                ):
                    if not ctrl.offload_active:
                        return _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)

                    if forward_batch.forward_mode.is_decode():
                        logical_positions = indexer_metadata.decode_logical_positions
                        if logical_positions is None:
                            logical_positions = indexer_metadata.get_seqlens_expanded() - 1
                        num_valid = indexer_metadata.get_token_to_batch_idx().numel()
                        logical_positions = logical_positions[:num_valid]
                        hs = hidden_states[:num_valid]
                        pos = positions[:, :num_valid] if positions.ndim == 2 else positions[:num_valid]
                        state_slots = indexer_metadata.pending_ring_slots
                        q_heads_padded = ((_idx.index_n_heads + 7) // 8) * 8
                        q, token_k, state_stored = _idx.project_qk(
                            hs, pos, pool=indexer_metadata.token_to_kv_pool,
                            cache_loc=state_slots, q_heads_padded=q_heads_padded,
                        )
                        _idx.update_key_state_and_compress(
                            token_k, logical_positions, pos, indexer_metadata,
                            state_slots=state_slots, state_stored=state_stored,
                        )
                        if not ctrl.use_lookahead:
                            comp_cache, page_table, comp_lens, max_model_len = indexer_metadata.get_decode_mqa_inputs(_lid)
                            logits = qsa_mqa_decode(
                                q, comp_cache, page_table, comp_lens, max_model_len,
                                min_scored_len=_idx.block_topk,
                            )
                            comp_i32 = comp_lens[:num_valid].to(torch.int32)
                            req_pool_n = int(forward_batch.req_pool_indices.numel())
                            if req_pool_n > 0:
                                tok2b = indexer_metadata.get_token_to_batch_idx()[:num_valid].long().clamp(0, req_pool_n - 1)
                                row_reqs = forward_batch.req_pool_indices.index_select(0, tok2b).to(torch.int32)
                                st = torch.cuda.current_stream().cuda_stream
                                ctrl.lib.mflash_u_apply_residency_bias(
                                    ctrl.eng, _q_idx, num_valid, logits.shape[1],
                                    logits.data_ptr(), 0, row_reqs.data_ptr(), comp_i32.data_ptr(), st,
                                )
                            return fast_topk(logits, comp_i32, topk=_idx.block_topk, row_starts=None)
                        return ctrl.dummy_topk[:num_valid]

                    return _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)

                idx_mod._forward_impl = wrap_idx_fwd

        # 2. Hook _forward_trtllm_sparse (Decode Pack + TRTLLM Attention)
        fb = self.full_backend
        orig_trtllm = fb._forward_trtllm_sparse

        @functools.wraps(orig_trtllm)
        def wrap_trtllm(
            q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices,
            trtllm_decode, new_kv=None, kv_scales=None,
        ):
            if not ctrl.offload_active or new_kv is None or not forward_batch.forward_mode.is_decode():
                return orig_trtllm(
                    q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices,
                    trtllm_decode, new_kv=new_kv, kv_scales=kv_scales,
                )
            q_idx = QSA_TO_IDX[layer.layer_id]
            batch, topk = topk_indices.shape
            if ctrl.record_topk_debug and (not ctrl.use_lookahead):
                ctrl.debug_topk_buf[q_idx, :batch].copy_(topk_indices)

            compress_ratio = fb.compress_ratio
            topk_exp = topk * compress_ratio + compress_ratio - 1
            page = 32
            pages_per_row = (topk_exp + page - 1) // page
            stride = pages_per_row * page
            device = q.device
            sequence_lens = metadata.sequence_lengths.to(torch.int32)
            valid_counts = metadata.fa2_valid_counts if metadata.is_cuda_graph else torch.empty(batch, dtype=torch.int32, device=device)
            cu_strided, block_tables = fb._get_trtllm_sparse_tables(batch, pages_per_row, page, device)
            capacity_rows = fb._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
            num_kv_heads = k_buffer.shape[1]
            head_dim = k_buffer.shape[2]
            packed_k, packed_v = fb._get_fa2_scratch(max(capacity_rows, batch) * stride, num_kv_heads, head_dim, q.dtype, device)
            k_new, v_new, _, _ = new_kv
            row_requests = (metadata.row_req_pool_indices if metadata.row_req_pool_indices is not None else forward_batch.req_pool_indices).to(torch.int32)
            st = torch.cuda.current_stream().cuda_stream

            if not ctrl.use_lookahead:
                ctrl.lib.mflash_u_post_layer(
                    ctrl.eng, q_idx, batch, topk_indices.shape[1],
                    topk_indices.data_ptr(), row_requests.data_ptr(), sequence_lens.data_ptr(), st, 0,
                )
            if ctrl.record_topk_debug and q_idx == 9:
                ctrl._last_cg_pack[batch] = (
                    packed_k, packed_v, valid_counts, stride, num_kv_heads, head_dim
                )
            ctrl.lib.mflash_u_finish_and_pack(
                ctrl.eng, q_idx, batch, stride,
                k_new.data_ptr(), v_new.data_ptr(),
                row_requests.data_ptr(), sequence_lens.data_ptr(),
                packed_k.data_ptr(), packed_v.data_ptr(),
                valid_counts.data_ptr(), st, 0,
            )

            kc = packed_k[: batch * stride].view(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
            vc = packed_v[: batch * stride].view(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
            if fb._trtllm_workspace is None:
                fb._trtllm_workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
            from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes
            key = (batch, q.shape[1], device)
            if key not in fb._trtllm_counters:
                size = get_trtllm_gen_multi_ctas_kv_counter_bytes(
                    batch, q.shape[1], torch.cuda.get_device_properties(device).multi_processor_count,
                )
                fb._trtllm_counters[key] = torch.zeros(size, dtype=torch.uint8, device=device)
            output = trtllm_decode(
                query=q.contiguous(),
                kv_cache=(kc, vc),
                workspace_buffer=fb._trtllm_workspace,
                block_tables=block_tables,
                seq_lens=valid_counts,
                max_seq_len=stride,
                bmm1_scale=layer.scaling,
                bmm2_scale=1.0,
                out_dtype=None,
                kv_cache_sf=None,
                multi_ctas_kv_counter_buffer=fb._trtllm_counters[key],
            )
            return output.reshape(q.shape[0], -1)

        fb._forward_trtllm_sparse = wrap_trtllm

        # 3. Unified Prefill (_forward_extend)
        orig_ext = fb._forward_extend

        @functools.wraps(orig_ext)
        def wrap_extend(q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices=None, **kwargs):
            if not ctrl.offload_active or not save_kv_cache:
                return orig_ext(q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs)
            q_idx = QSA_TO_IDX[layer.layer_id]
            q3 = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
            num_output_rows = q3.shape[0]
            num_valid_rows = topk_indices.shape[0]
            q3 = q3[:num_valid_rows]
            topk_i32 = topk_indices.to(torch.int32).contiguous()

            extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
            sequence_lens = [int(x) for x in forward_batch.seq_lens_cpu]
            prefix_lens = [sequence_lens[i] - extend_lens[i] for i in range(len(extend_lens))]
            req_slots = forward_batch.req_pool_indices.tolist()
            st = torch.cuda.current_stream().cuda_stream

            if not any(prefix_lens):
                cu_seqlens_q = F.pad(
                    forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(0), (1, 0)
                ).contiguous()
                k_in = k[:num_valid_rows].to(torch.float8_e4m3fn).to(q3.dtype).contiguous()
                v_in = v[:num_valid_rows].to(torch.float8_e4m3fn).to(q3.dtype).contiguous()
                output = sparse_gqa_fwd_interface_triton(
                    q3.contiguous(), k_in, v_in, max(sequence_lens, default=1), topk_i32, cu_seqlens_q, layer.scaling,
                )
            else:
                assert len(extend_lens) == 1, "Chunked prefill expects bs=1"
                r_slot, p_len, c_len = req_slots[0], prefix_lens[0], extend_lens[0]
                assert p_len % 4 == 0, f"chunked prefix_len must be multiple of 4, got {p_len}"
                tot = p_len + c_len
                if tot <= 131072:
                    sk, sv = ctrl.ensure_chunk_scratch(tot)
                    n_pre_blks = p_len // 4
                    if n_pre_blks > 0:
                        for b0 in range(0, n_pre_blks, 8192):
                            b1 = min(b0 + 8192, n_pre_blks)
                            nb = b1 - b0
                            bids_np = np.arange(b0, b1, dtype=np.int32)
                            g_bf = torch.empty((nb, 4, 2, 2, 256), dtype=q3.dtype, device=q.device)
                            rc = ctrl.lib.mflash_u_read_selected_prefill(
                                ctrl.eng, r_slot, q_idx, bids_np.ctypes.data, nb, g_bf.data_ptr(), st
                            )
                            assert rc == 0, f"read_selected_prefill rc={rc}"
                            sk[b0 * 4 : b1 * 4].copy_(g_bf[:, :, 0].reshape(nb * 4, 2, 256))
                            sv[b0 * 4 : b1 * 4].copy_(g_bf[:, :, 1].reshape(nb * 4, 2, 256))
                            del g_bf
                    k_tail_src = k[:c_len].reshape(c_len, 2, 256).to(torch.float8_e4m3fn).to(q3.dtype)
                    v_tail_src = v[:c_len].reshape(c_len, 2, 256).to(torch.float8_e4m3fn).to(q3.dtype)
                    sk[p_len:tot].copy_(k_tail_src)
                    sv[p_len:tot].copy_(v_tail_src)
                    cu_q = torch.tensor([0, c_len], dtype=torch.int32, device=q.device)
                    cu_k = torch.tensor([0, tot], dtype=torch.int32, device=q.device)
                    seq_t = torch.tensor([tot], dtype=torch.int32, device=q.device)
                    output = sparse_gqa_fwd_interface_triton_ck(
                        q3.contiguous(), sk, sv, topk_i32, cu_q, cu_k, seq_t, layer.scaling, max_q=c_len,
                    )
                else:
                    ctrl.release_chunk_scratch()
                    k_cur = k[:c_len].reshape(c_len, 2, 256).to(torch.float8_e4m3fn).to(q3.dtype)
                    v_cur = v[:c_len].reshape(c_len, 2, 256).to(torch.float8_e4m3fn).to(q3.dtype)
                    output = torch.empty((c_len, layer.tp_q_head_num, layer.head_dim), dtype=q3.dtype, device=q.device)
                    sub_q = 1024
                    tile_q = 64
                    cu_q_tile = torch.zeros((2,), dtype=torch.int32, device=q.device)
                    cu_k_tile = torch.zeros((2,), dtype=torch.int32, device=q.device)
                    kv_lens_tile = torch.zeros((1,), dtype=torch.int32, device=q.device)

                    for s0 in range(0, c_len, sub_q):
                        s1 = min(c_len, s0 + sub_q)
                        sub_top = topk_i32[s0:s1]
                        valid_sub = sub_top >= 0
                        pre_toks_sub = sub_top[valid_sub & (sub_top < p_len)]
                        if pre_toks_sub.numel() > 0:
                            uniq_pre_bids = torch.unique(pre_toks_sub >> 2)
                            bids_np = np.ascontiguousarray(uniq_pre_bids.cpu().numpy(), dtype=np.int32)
                            n_ub = len(bids_np)
                            g_blks_bf = torch.empty((n_ub, 4, 2, 2, 256), dtype=q3.dtype, device=q.device)
                            rc = ctrl.lib.mflash_u_read_selected_prefill(
                                ctrl.eng, r_slot, q_idx, bids_np.ctypes.data, n_ub, g_blks_bf.data_ptr(), st
                            )
                            assert rc == 0, f"read_selected_prefill rc={rc}"
                        else:
                            uniq_pre_bids = None
                            g_blks_bf = None

                        for r0 in range(s0, s1, tile_q):
                            r1 = min(s1, r0 + tile_q)
                            qt = r1 - r0
                            sub_idx = topk_i32[r0:r1]
                            valid = sub_idx >= 0
                            uniq_toks, inv = torch.unique(sub_idx[valid], return_inverse=True)
                            u = int(uniq_toks.numel())
                            remapped = torch.full_like(sub_idx, -1)
                            if u > 0:
                                remapped[valid] = inv.to(torch.int32)
                            u_alloc = max(u, 1)
                            tk = torch.empty((u_alloc, 2, 256), dtype=q3.dtype, device=q.device)
                            tv = torch.empty((u_alloc, 2, 256), dtype=q3.dtype, device=q.device)
                            if u > 0:
                                cur_mask = uniq_toks >= p_len
                                if bool(cur_mask.any().item()):
                                    ctoks = uniq_toks[cur_mask] - p_len
                                    tk[cur_mask] = k_cur[ctoks]
                                    tv[cur_mask] = v_cur[ctoks]
                                pre_mask = ~cur_mask
                                if bool(pre_mask.any().item()) and uniq_pre_bids is not None:
                                    ptoks = uniq_toks[pre_mask]
                                    c_bids = torch.searchsorted(uniq_pre_bids, ptoks >> 2)
                                    subs = ptoks & 3
                                    tk[pre_mask] = g_blks_bf[c_bids, subs, 0]
                                    tv[pre_mask] = g_blks_bf[c_bids, subs, 1]
                            cu_q_tile[1] = qt
                            cu_k_tile[1] = u_alloc
                            kv_lens_tile[0] = p_len + r1
                            out_t = sparse_gqa_fwd_interface_triton_ck(
                                q3[r0:r1].contiguous(), tk, tv, remapped, cu_q_tile, cu_k_tile, kv_lens_tile,
                                layer.scaling, max_q=qt,
                            )
                            output[r0:r1].copy_(out_t)
                            del tk, tv, remapped, out_t
                        del g_blks_bf, uniq_pre_bids

            off = 0
            for r_slot, ext_l, pre_l in zip(req_slots, extend_lens, prefix_lens):
                assert r_slot < MAX_ACTIVE_SLOTS, f"r_slot={r_slot} >= MAX_ACTIVE_SLOTS"
                if q_idx == 0 and pre_l == 0:
                    ctrl.tail_kv[r_slot].zero_()
                    exp_tok = max(ext_l + 512, ctrl.next_expected_tokens + 512)
                    rc_reg = ctrl.lib.mflash_u_register_request(ctrl.eng, r_slot, exp_tok, -1)
                    assert rc_reg >= 0, f"mflash_u_register_request failed rc={rc_reg}"
                kr = k[off : off + ext_l].reshape(ext_l, 2, 256).to(torch.float8_e4m3fn).view(torch.uint8)
                vr = v[off : off + ext_l].reshape(ext_l, 2, 256).to(torch.float8_e4m3fn).view(torch.uint8)
                n_full = ext_l // 4
                n_rem = ext_l % 4
                start_blk = pre_l // 4
                if n_full > 0:
                    blks = torch.stack(
                        [kr[: n_full * 4].reshape(n_full, 4, 2, 256),
                         vr[: n_full * 4].reshape(n_full, 4, 2, 256)],
                        dim=2,
                    ).contiguous()
                    rc = ctrl.lib.mflash_u_write_prefill(
                        ctrl.eng, r_slot, q_idx, start_blk, n_full, blks.data_ptr(), st
                    )
                    assert rc == 0, f"mflash_u_write_prefill rc={rc}"
                if n_rem > 0:
                    ctrl.tail_kv[r_slot, q_idx, :n_rem, 0].copy_(kr[n_full * 4 :])
                    ctrl.tail_kv[r_slot, q_idx, :n_rem, 1].copy_(vr[n_full * 4 :])
                tot_toks = pre_l + ext_l
                n_tot_blks = tot_toks // 4
                if n_tot_blks > 0 and (pre_l == 0 or tot_toks >= max(0, ctrl.next_expected_tokens - 16384)):
                    topk_r = topk_i32[off : off + ext_l]
                    valid_t = topk_r[topk_r >= 0]
                    if valid_t.numel() > 0:
                        bids_t = (valid_t >> 2).to(torch.int64)
                        bids_t = bids_t[bids_t < n_tot_blks]
                        if bids_t.numel() > 0:
                            cnts_np = np.ascontiguousarray(
                                torch.bincount(bids_t, minlength=n_tot_blks).to(torch.int32).cpu().numpy(),
                                dtype=np.uint32,
                            )
                            dist_end = max(0, ctrl.next_expected_tokens - tot_toks)
                            w = 8 if dist_end < 4096 else (4 if dist_end < 8192 else (2 if dist_end < 12288 else 1))
                            ctrl.lib.mflash_u_add_prefill_hotness(
                                ctrl.eng, r_slot, q_idx, cnts_np.ctypes.data, n_tot_blks, w
                            )
                off += ext_l

            return fb._pad_extend_output(output, num_output_rows)

        fb._forward_extend = wrap_extend


def _validate_ngram_ready_meta(ngram_ssd_path: str) -> dict:
    if not ngram_ssd_path:
        return {}
    ready_path = ngram_ssd_path + ".ready"
    if not os.path.exists(ready_path):
        raise FileNotFoundError(f"N-gram SSD .ready marker missing: {ready_path}")
    if not os.path.exists(ngram_ssd_path):
        raise FileNotFoundError(f"N-gram SSD backing file missing: {ngram_ssd_path}")
    with open(ready_path) as f:
        meta = json.load(f)
    if int(meta.get("row_dim", 0)) != 128 or int(meta.get("num_rows", 0)) <= 0:
        raise ValueError(f"Invalid N-gram .ready metadata in {ready_path}: {meta}")
    expected_model_dir = os.path.realpath(os.environ.get("QWEN4_MODEL_PATH", "/model"))
    if meta.get("model_dir") and os.path.realpath(str(meta["model_dir"])) != expected_model_dir:
        raise ValueError(
            f"N-gram .ready model_dir mismatch: {meta['model_dir']} != {expected_model_dir}"
        )
    if os.path.getsize(ngram_ssd_path) < int(meta["num_rows"]) * 128:
        raise ValueError(f"N-gram SSD file truncated: {ngram_ssd_path}")
    return meta


def apply_ngram_model_load_patches(ngram_ssd_path: str):
    """Avoid allocating/loading the 20.48 GB host PLE N-gram table when SSD cache is ready."""
    if not ngram_ssd_path:
        return False
    _validate_ngram_ready_meta(ngram_ssd_path)
    import sglang.srt.models.qwen4_exp as qwen4_exp
    import sglang.srt.models.qwen4_exp_ple_table as ple_tbl

    if getattr(qwen4_exp, "_mflash_ngram_load_patched", False):
        return True

    def _dummy_allocate_ple_host_table(shape, dtype, backend="pinned", table_dir=None, tag=None):
        return torch.empty((1, int(shape[1])), dtype=dtype)

    ple_tbl.allocate_ple_host_table = _dummy_allocate_ple_host_table
    qwen4_exp.allocate_ple_host_table = _dummy_allocate_ple_host_table

    seen_lw = set()
    for cls_name in ("Qwen4ExpForConditionalGeneration", "Qwen4ExpVLModel", "Qwen4ExpModel"):
        cls = getattr(qwen4_exp, cls_name, None)
        if cls is None or not hasattr(cls, "load_weights"):
            continue
        orig_lw = cls.load_weights
        if id(orig_lw) in seen_lw:
            continue
        seen_lw.add(id(orig_lw))

        @functools.wraps(orig_lw)
        def _wrapped_load_weights(self, weights, _orig=orig_lw):
            def _filtered():
                for name, tensor in weights:
                    if ".ngram_embedding.shard_" in name:
                        continue
                    yield name, tensor

            loaded = _orig(self, _filtered())
            for mod_name, mod in self.named_modules():
                if type(mod).__name__ == "Qwen4ExpNGramEmbedding":
                    loaded.add(f"{mod_name}.ngram_embedding.weight")
            return loaded

        cls.load_weights = _wrapped_load_weights

    qwen4_exp._mflash_ngram_load_patched = True
    return True


def attach_ngram_ssd_to_engine(model_runner, lib, eng, ngram_ssd_path: str, ngram_cache_mib: int) -> bool:
    if not ngram_ssd_path:
        return False
    meta = _validate_ngram_ready_meta(ngram_ssd_path)
    num_rows = int(meta["num_rows"])
    cache_bytes = int(ngram_cache_mib) * 1024 * 1024
    attached = ctypes.c_int32(0)
    rc = lib.mflash_u_ngram_attach(eng, ngram_ssd_path.encode(), num_rows, cache_bytes, ctypes.byref(attached))
    if rc != 0 or attached.value != 1:
        raise RuntimeError(f"mflash_u_ngram_attach failed rc={rc} attached={attached.value}")

    layers = model_runner.model.model.layers
    if len(layers) <= 1 or getattr(layers[1], "ple", None) is None:
        raise RuntimeError("Expected layers[1].ple.ple_embedding.ngram_embedding for N-gram attach")
    emb = layers[1].ple.ple_embedding.ngram_embedding

    def _ngram_gather(input_ids: torch.Tensor, out=None) -> torch.Tensor:
        expected_shape = (*input_ids.shape, emb.embedding_dim)
        if out is None:
            output = emb.allocate_output(expected_shape, input_ids.device)
        else:
            if (
                tuple(out.shape) != expected_shape
                or out.dtype != torch.bfloat16
                or out.device != input_ids.device
                or not out.is_contiguous()
            ):
                raise ValueError(
                    f"invalid PLE prefetch output (shape={tuple(out.shape)} dtype={out.dtype} "
                    f"device={out.device} contig={out.is_contiguous()} vs expected={expected_shape})"
                )
            output = out

        flat_ids = input_ids.reshape(-1)
        if flat_ids.dtype != torch.int64:
            flat_ids = flat_ids.long()
        flat_ids = flat_ids.contiguous()
        n_rows = int(flat_ids.numel())
        if n_rows > 0:
            is_pf = 1 if (not torch.cuda.is_current_stream_capturing() and n_rows > 2048) else 0
            st_ptr = int(torch.cuda.current_stream(input_ids.device).cuda_stream)
            rc_g = lib.mflash_u_ngram_gather_async(
                eng, flat_ids.data_ptr(), output.data_ptr(), n_rows, is_pf, st_ptr
            )
            if rc_g != 0:
                raise RuntimeError(f"mflash_u_ngram_gather_async failed rc={rc_g}")
        return output

    emb.gather = _ngram_gather
    return True


def get_ngram_stats_dict(lib, eng):
    nst = UnifiedNgramStats()
    lib.mflash_u_ngram_get_stats(eng, ctypes.byref(nst))
    tot = max(1, int(nst.cache_hits + nst.cache_misses))
    return {
        "attached": int(nst.attached),
        "gathers": int(nst.gathers),
        "cache_hits": int(nst.cache_hits),
        "cache_misses": int(nst.cache_misses),
        "hit_rate": float(nst.cache_hits) / float(tot),
        "unique_sectors_read": int(nst.unique_sectors_read),
        "io_spans": int(nst.io_spans),
        "evictions": int(nst.evictions),
        "prefill_gathers": int(nst.prefill_gathers),
        "decode_gathers": int(nst.decode_gathers),
        "timeout_flag": int(nst.timeout_flag),
        "cache_slots": int(nst.cache_slots),
        "num_rows": int(nst.num_rows),
        "io_wait_ms_avg": float(nst.io_wait_ms_avg),
    }


def apply_unified_patches(
    holder: dict,
    lib,
    adapters: dict,
    max_ctx_tokens: int = 132096,
    **ctrl_kwargs,
):
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
    from sglang.srt.mem_cache.memory_pool import NoOpMHATokenToKVPool
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

    class UnifiedNoOpMHATokenToKVPool(NoOpMHATokenToKVPool):
        def set_kv_buffer(self, *args, **kwargs):
            return
        def get_key_buffer(self, layer_id: int):
            return self.k_buffer[layer_id - self.start_layer].view(self.dtype)
        def get_value_buffer(self, layer_id: int):
            return self.v_buffer[layer_id - self.start_layer].view(self.dtype)

    orig_qsa_init = QSATokenToKVPool.__init__

    @functools.wraps(orig_qsa_init)
    def patched_qsa_init(self, *args, **kwargs):
        kwargs["full_kv_pool_class"] = UnifiedNoOpMHATokenToKVPool
        return orig_qsa_init(self, *args, **kwargs)

    QSATokenToKVPool.__init__ = patched_qsa_init

    @staticmethod
    def patched_supports_fused(pool):
        storage = pool.full_kv_pool if type(pool).__name__ in ("HybridLinearKVPool", "QSATokenToKVPool") else pool
        return (
            isinstance(storage, NoOpMHATokenToKVPool)
            and not storage.is_quantized_kv_cache
            and storage.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        )

    QwenSparseAttnBackend._supports_fused_kv_pool = patched_supports_fused

    def patched_compute_cell_size(self, kvc, num_layers: int, dcp_size=None):
        return self._compute_qsa_cell_size(
            hf_config=kvc.model_config.hf_config,
            num_layers=num_layers,
            kv_shard_size=kvc.kv_shard_size,
        )

    DefaultPoolConfigurator._compute_cell_size = patched_compute_cell_size

    orig_init_cg = ModelRunner.init_cuda_graphs

    @functools.wraps(orig_init_cg)
    def patched_init_cg(self, capture_decode_cuda_graph: bool = True):
        ctrl = UnifiedEngineController(
            self,
            lib,
            adapters=adapters,
            max_ctx_tokens=max_ctx_tokens,
            **ctrl_kwargs,
        )
        holder["ctrl"] = ctrl
        orig_init_cg(self, capture_decode_cuda_graph=capture_decode_cuda_graph)

    ModelRunner.init_cuda_graphs = patched_init_cg


def init_sglang_runner(
    max_total_tokens: int,
    max_reqs: int,
    bs_capture: list,
    tag: str,
    so_path: str = DEFAULT_SO,
    adapters_path: str = DEFAULT_ADAPTERS,
    ctrl_kwargs: dict = None,
    context_length: int = None,
    disable_cuda_graph: bool = False,
    mem_fraction_static: float = None,
):
    from sglang.benchmark.one_batch import (
        _init_process_global_configs,
        _set_envs_and_config,
        declare_resolution,
        load_model,
    )
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, Phase
    from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.server_args import PortArgs, ServerArgs

    holder = {}
    if ctrl_kwargs is not None:
        ngram_ssd_path = str(ctrl_kwargs.get("ngram_ssd_path", "") or "")
        if ngram_ssd_path:
            apply_ngram_model_load_patches(ngram_ssd_path)
        lib = load_unified_lib(so_path)
        use_la_flag = bool(ctrl_kwargs.get("use_lookahead", True))
        adapters = load_adapters(adapters_path) if use_la_flag else {}
        apply_unified_patches(holder, lib, adapters=adapters, **ctrl_kwargs)

    if mem_fraction_static is not None:
        mem_frac = float(mem_fraction_static)
    elif ctrl_kwargs is not None:
        hbm_s = int(ctrl_kwargs.get("hbm_slots", 0))
        max_lb = int(ctrl_kwargs.get("max_logical_blks", 0))
        ngram_on = bool(ctrl_kwargs.get("ngram_ssd_path", ""))
        ext_mib = (
            (hbm_s * 4096.0 + 10.0 * max_lb * 4.0) / (1024.0 ** 2)
            + (16.0 if ngram_on else 0.0)
            + 850.0
        )
        try:
            tot_vram_mib = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2)
        except Exception:
            tot_vram_mib = 32607.0
        mem_frac = min(0.955, max(0.84, 1.0 - ext_mib / tot_vram_mib))
    else:
        mem_frac = 0.89

    sa_kwargs = dict(
        model_path=os.environ.get("QWEN4_MODEL_PATH", "/model"),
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
        disable_cuda_graph=bool(disable_cuda_graph),
        mem_fraction_static=mem_frac,
        max_total_tokens=None if ctrl_kwargs is None else int(max_total_tokens),
        max_running_requests=int(max_reqs),
        cuda_graph_config=None if disable_cuda_graph else CudaGraphConfig.from_dict(
            {Phase.DECODE: {"backend": "full", "max_bs": max(bs_capture), "bs": bs_capture}, Phase.PREFILL: {"backend": "disabled"}}
        ),
        log_level="warning",
    )
    if context_length is not None:
        sa_kwargs["context_length"] = int(context_length)
    server_args = ServerArgs(**sa_kwargs)
    declare_resolution(server_args, tag)
    server_args.resolve_once()
    _set_envs_and_config(server_args)
    port_args = PortArgs.init_new(server_args)
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(world_rank=spawn_world_rank(server_args, tp_rank=0, pp_rank=0), gpu_id=0),
    )
    _init_process_global_configs()

    runner, tokenizer = load_model(server_args, port_args, gpu_id=0, tp_rank=0)
    ctrl = holder.get("ctrl")
    return runner, tokenizer, ctrl, Req, SamplingParams


def build_long_prompts(data_list, count, length):
    corpus = []
    for item in data_list:
        ids = item["input_ids"] if isinstance(item, dict) and "input_ids" in item else item
        corpus.extend(ids)
    while len(corpus) < length + count * 256:
        corpus.extend(corpus)
    out = []
    stride = 193
    for i in range(count):
        st = (i * stride) % max(1, len(corpus) - length)
        out.append(corpus[st : st + length])
    return out


def make_req(Req, SamplingParams, rid, tok_ids, max_new=64):
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", tok_ids),
        sampling_params=SamplingParams(temperature=0.0, max_new_tokens=max_new),
    )
    req.full_untruncated_fill_ids = array("q", tok_ids)
    req.logprob_start_len = -1
    req.extend_end = len(tok_ids)
    return req


def wait_for_nvme_decoder_clear(flag_path: str, max_wait_s: float = 120.0):
    if not flag_path:
        return
    t0 = time.time()
    while os.path.exists(flag_path) and (time.time() - t0) < max_wait_s:
        time.sleep(0.25)


def chunked_prefill_req(runner, Req, SamplingParams, rid, tok_ids, chunk_size=4096, max_new=64, active_flag=""):
    n = len(tok_ids)
    c0 = min(chunk_size, n)
    wait_for_nvme_decoder_clear(active_flag)
    req = make_req(Req, SamplingParams, rid, tok_ids[:c0], max_new=max_new)
    nxt, logits, batch = runner.extend([req])
    off = c0
    while off < n:
        wait_for_nvme_decoder_clear(active_flag)
        c = min(chunk_size, n - off)
        req.full_untruncated_fill_ids.extend(tok_ids[off : off + c])
        req.prefix_len = off
        req.logprob_start_len = -1
        req.extend_end = len(req.full_untruncated_fill_ids)
        nxt, logits, batch = runner.extend([req])
        off += c
    return nxt, logits, batch


def timed_decode(runner, ctrl, nxt, batch, bs, warmup=6, steps=40):
    for _ in range(warmup):
        nxt, _ = runner.decode(nxt, batch)
    torch.cuda.synchronize()
    if ctrl:
        w_st = ctrl.get_stats(timed_steps=max(1, warmup))
        assert w_st["timeout_flag"] == 0, f"warmup timeout_flag != 0: {w_st}"
        if w_st.get("ngram") is not None:
            assert w_st["ngram"]["timeout_flag"] == 0, f"warmup ngram timeout_flag != 0: {w_st}"
        ctrl.reset_stats()
    times_ms = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        nxt, _ = runner.decode(nxt, batch)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med_ms = float(np.median(times_ms))
    mean_ms = float(np.mean(times_ms))
    single_tps = 1000.0 / med_ms
    total_tps = bs * single_tps
    used_mib, tot_mib = get_gpu_used_mib()
    st = ctrl.get_stats(timed_steps=steps) if ctrl else {}
    return {
        "bs": bs,
        "timed_steps": steps,
        "step_p50_ms": med_ms,
        "step_mean_ms": mean_ms,
        "single_user_tps": single_tps,
        "total_tps": total_tps,
        "vram_used_mib": used_mib,
        "vram_total_mib": tot_mib,
        "host_rss_gib": get_host_rss_gib(),
        "active_tier": st.get("active_tier", -1),
        "stats": st,
    }


def run_cell_on_runner(
    runner, ctrl, Req, SamplingParams, prompts, ctx: int, bs: int,
    warmup: int = 6, steps: int = 40, gate_lock: str = "", active_flag: str = "", prefill_lock: str = "",
):
    runner.clear()
    ctrl.reset_for_new_workload()
    ctrl.set_idle(True)
    ctrl.release_chunk_scratch()
    ctrl.next_expected_tokens = ctx
    torch.cuda.empty_cache()

    nxt_list = []
    acc_batch = None
    approx_kv_bytes = int(bs * ctx * 10240)
    heavy_prefill = (ctx >= 131072) or (approx_kv_bytes > ctrl.dram_bytes)

    def _run_prefill_body():
        nonlocal acc_batch
        t_pf0 = time.perf_counter()
        chunk_sz = 2048 if (bs >= 48 and ctx <= 65536) else 4096
        for r in range(bs):
            nxt_r, _, b_r = chunked_prefill_req(
                runner, Req, SamplingParams, r, prompts[r][:ctx],
                chunk_size=chunk_sz, max_new=64, active_flag=active_flag,
            )
            nxt_list.append(nxt_r.reshape(1))
            if acc_batch is None:
                acc_batch = b_r
            else:
                acc_batch.merge_batch(b_r)
        torch.cuda.synchronize()
        return time.perf_counter() - t_pf0

    if prefill_lock and heavy_prefill:
        os.makedirs(os.path.dirname(prefill_lock), exist_ok=True)
        with open(prefill_lock, "w") as pf_lf:
            fcntl.flock(pf_lf, fcntl.LOCK_EX)
            try:
                prefill_s = _run_prefill_body()
            finally:
                fcntl.flock(pf_lf, fcntl.LOCK_UN)
    else:
        prefill_s = _run_prefill_body()

    res_blks = 24 if bs >= 64 else (32 if bs >= 40 else 64)
    nxt = torch.cat(nxt_list, dim=0)
    req_slots_np = acc_batch.req_pool_indices[:bs].cpu().numpy().astype(np.int32)

    def _run_decode_body():
        ctrl.release_chunk_scratch()
        tier = ctrl.prepare_decode(req_slots_np, reserve_decode_blks=res_blks)
        assert tier != CACHE_IDLE, f"prepare_decode returned CACHE_IDLE (0): req_slots={req_slots_np.tolist()}"
        pre_st = ctrl.get_stats(timed_steps=1)
        assert pre_st["timeout_flag"] == 0, f"prepare_decode timeout_flag != 0: {pre_st}"
        if pre_st.get("ngram") is not None:
            assert pre_st["ngram"]["timeout_flag"] == 0, f"prepare_decode ngram timeout_flag != 0: {pre_st}"
        ctrl.reset_stats()
        t_c0 = time.perf_counter()
        cur_nxt = nxt
        for _ in range(4):
            cur_nxt, _ = runner.decode(cur_nxt, acc_batch)
        torch.cuda.synchronize()
        cold_ms = ((time.perf_counter() - t_c0) * 1000.0) / 4.0
        cold_st = ctrl.get_stats(timed_steps=4)
        assert cold_st["timeout_flag"] == 0, f"cold_4step timeout_flag != 0: {cold_st}"
        if cold_st.get("ngram") is not None:
            assert cold_st["ngram"]["timeout_flag"] == 0, f"cold_4step ngram timeout_flag != 0: {cold_st}"

        perf = timed_decode(runner, ctrl, cur_nxt, acc_batch, bs, warmup=warmup, steps=steps)
        ctrl.lib.mflash_u_drain_flushes(ctrl.eng)
        eff_bias = float(ctrl.residency_bias if ctrl.active_tier == CACHE_SPILL_NVME else 0.0)
        perf["seq_len"] = ctx
        perf["prefill_s"] = prefill_s
        perf["live_kv_tokens"] = bs * ctx
        perf["qsa_kv_gb"] = (bs * ctx * 10240) / 1e9
        perf["dram_gib"] = ctrl.dram_gib
        perf["use_lookahead"] = ctrl.use_lookahead
        perf["lookahead_m"] = ctrl.lookahead_m
        perf["knobs"] = {
            "residency_bias": eff_bias,
            "configured_residency_bias": ctrl.residency_bias,
            "max_gap": ctrl.max_gap,
        }
        perf["cold_4step_ms"] = cold_ms
        perf["cold_stats"] = cold_st
        perf["status"] = "OK"
        return perf

    if gate_lock:
        os.makedirs(os.path.dirname(gate_lock), exist_ok=True)
        created_flag = False
        with open(gate_lock, "w") as gf:
            fcntl.flock(gf, fcntl.LOCK_EX)
            try:
                approx_dram_bytes = int(bs * ctx * 10240)
                if active_flag and (approx_dram_bytes > ctrl.dram_bytes or ctrl.dram_gib < 16.0):
                    with open(active_flag, "w") as af:
                        af.write(f"{os.getpid()}\n")
                    created_flag = True
                rec = _run_decode_body()
            finally:
                if created_flag and active_flag and os.path.exists(active_flag):
                    try:
                        os.remove(active_flag)
                    except OSError:
                        pass
                fcntl.flock(gf, fcntl.LOCK_UN)
    else:
        rec = _run_decode_body()

    ctrl.set_idle(True)
    ctrl.reset_for_new_workload()
    runner.clear()
    return rec


def save_json_entry(out_json: str, section: str, key: str, payload: dict):
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    lock_path = out_json + ".lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        data = {}
        if os.path.exists(out_json):
            try:
                with open(out_json) as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        if section:
            sec_obj = data.setdefault(section, {})
            if isinstance(sec_obj, list):
                sec_obj.append(payload)
            else:
                sec_obj[key] = payload
        else:
            data[key] = payload
        tmp = out_json + f".tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, out_json)
        fcntl.flock(lf, fcntl.LOCK_UN)


def run_niah_sanity(args, ppl_data, distill_data):
    """Run unified NIAH accuracy & timeout sanity across `--niah-ctxs`."""
    niah_ctxs = [int(x) for x in args.niah_ctxs.split(",") if x.strip()]
    max_ctx = max(niah_ctxs)
    max_toks = max_ctx + 4096
    max_lblk = (max_ctx + 512 + 3) // 4 + 512
    all_fit_n = all(
        _fits_fast_resident(c, 1, args.hbm_slots, args.dram_gib, args.force_spill, reserve_blks_v=64)
        for c in niah_ctxs
    )
    use_la_n = (not bool(args.no_lookahead)) and (not all_fit_n)
    runner, tokenizer, ctrl, Req, SamplingParams = init_sglang_runner(
        max_total_tokens=max_toks,
        max_reqs=4,
        bs_capture=[1],
        tag=f"u_niah_{max_ctx}_d{args.dram_gib:g}_la{int(use_la_n)}",
        so_path=args.so_path,
        adapters_path=args.adapters_path,
        ctrl_kwargs={
            "ssd_path": args.ssd_path,
            "max_logical_blks": max_lblk,
            "hbm_slots": int(args.hbm_slots),
            "dram_gib": float(args.dram_gib),
            "max_ctx_tokens": max_ctx,
            "residency_bias": float(args.residency_bias),
            "max_gap": int(args.max_gap),
            "force_spill": int(args.force_spill),
            "use_lookahead": use_la_n,
            "ngram_ssd_path": args.ngram_ssd_path,
            "ngram_cache_mib": args.ngram_cache_mib,
        },
    )
    try:
        corpus = build_long_prompts(ppl_data + distill_data, 1, max_ctx + 32768)[0]
        rng = random.Random(20261212)
        depths = [float(x) for x in args.niah_depths.split(",") if x.strip()]
        details = []
        for ctx_len in niah_ctxs:
            for di, d in enumerate(depths):
                code = f"{rng.randint(100000, 999999)}"
                tag = f"UNIFIED_{ctx_len}_{di}"
                needle = tokenizer.encode(f"\n>>> CRITICAL VERIFY: Secret token for {tag} is {code}. <<<\n", add_special_tokens=False)
                q_toks = tokenizer.encode(f"\nQuestion: What is the exact 6-digit secret token for {tag}? Reply digits only: ", add_special_tokens=False)
                need = ctx_len - len(needle) - len(q_toks)
                off = ((ctx_len // 1024) * 409 + di * 1013) % max(1, len(corpus) - need)
                filler = corpus[off : off + need]
                sp = int(d * len(filler))
                prompt = (filler[:sp] + needle + filler[sp:] + q_toks)[:ctx_len]

                runner.clear()
                ctrl.reset_for_new_workload()
                ctrl.next_expected_tokens = ctx_len + 32
                nxt, _, batch = chunked_prefill_req(runner, Req, SamplingParams, 0, prompt, chunk_size=4096, max_new=12)
                ctrl.release_chunk_scratch()
                tier_n = ctrl.prepare_decode(batch.req_pool_indices[:1].cpu().numpy().astype(np.int32))
                assert tier_n != CACHE_IDLE, f"niah prepare_decode returned CACHE_IDLE (0) for ctx={ctx_len}"
                pre_st_n = ctrl.get_stats(timed_steps=1)
                assert pre_st_n["timeout_flag"] == 0, f"niah prepare_decode timeout_flag != 0: {pre_st_n}"
                if pre_st_n.get("ngram") is not None:
                    assert pre_st_n["ngram"]["timeout_flag"] == 0, f"niah prepare_decode ngram timeout_flag != 0: {pre_st_n}"
                ctrl.reset_stats()
                gen = [int(nxt[0].item())]
                for _ in range(11):
                    nxt, _ = runner.decode(nxt, batch)
                    gen.append(int(nxt[0].item()))
                pred = tokenizer.decode(gen).strip()
                ok = bool(re.search(rf"(?<!\d){re.escape(code)}(?!\d)", pred))
                st = ctrl.get_stats(timed_steps=11)
                ng = st.get("ngram") or {}
                ngram_to = int(ng.get("timeout_flag", 0))
                ngram_att = int(ng.get("attached", 0))
                details.append({
                    "ctx_len": ctx_len, "depth": d, "target": code, "ok": ok,
                    "pred": pred[:40], "active_tier": st["active_tier"],
                    "timeout_flag": st["timeout_flag"],
                    "ngram_timeout_flag": ngram_to,
                    "ngram_attached": ngram_att,
                })
                print(
                    f"[NIAH ctx={ctx_len} d={d}] ok={ok} target={code} pred={pred[:24]!r} "
                    f"tier={st['active_tier']} to={st['timeout_flag']} ng_to={ngram_to}",
                    flush=True,
                )
                ctrl.set_idle(True)
        passed = sum(1 for x in details if x["ok"])
        to_fails = sum(1 for x in details if x["timeout_flag"] != 0 or x.get("ngram_timeout_flag", 0) != 0)
        return {
            "dram_gib": args.dram_gib,
            "use_lookahead": bool(ctrl.use_lookahead),
            "lookahead_m": int(ctrl.lookahead_m),
            "effective_residency_bias": float(args.residency_bias if any(x["active_tier"] == CACHE_SPILL_NVME for x in details) else 0.0),
            "niah_ctxs": niah_ctxs,
            "passed": passed,
            "total": len(details),
            "all_passed": (passed == len(details) and to_fails == 0),
            "cnt": f"{passed}/{len(details)}",
            "overall_pct": round(100.0 * passed / len(details), 2),
            "timeout_failures": to_fails,
            "details": details,
        }
    finally:
        ctrl.destroy()


def main():
    parser = argparse.ArgumentParser(description="Unified MFlashKV Benchmark & NIAH Sanity Runner (ABI v2)")
    parser.add_argument("--dram-gib", type=float, default=0.0)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--ctx-list", type=str, default="", help="Optional comma-separated ctx sweep for single-process reuse")
    parser.add_argument("--bs-list", type=str, default="", help="Optional comma-separated bs sweep for single-process reuse")
    parser.add_argument("--parity-check", action="store_true", help="Run unified NIAH accuracy & timeout sanity suite")
    parser.add_argument("--niah-ctxs", type=str, default="131072,262144", help="Comma-separated NIAH context lengths")
    parser.add_argument("--niah-depths", type=str, default="0.15,0.38,0.62,0.85", help="Comma-separated fractional NIAH depths")
    parser.add_argument("--no-lookahead", action="store_true", help="Disable L-3 lookahead (use Layer-L selection m=0)")
    parser.add_argument("--so-path", type=str, default=DEFAULT_SO)
    parser.add_argument("--adapters-path", type=str, default=DEFAULT_ADAPTERS, help="Path to pre-distilled m=3 LookaheadQueryAdapter checkpoint (.pt)")
    parser.add_argument("--ssd-path", type=str, default="/nvme_tmp/unified_bench.bin")
    parser.add_argument("--hbm-slots", type=int, default=680960)
    parser.add_argument("--residency-bias", type=float, default=0.35)
    parser.add_argument("--max-gap", type=int, default=1)
    parser.add_argument("--force-spill", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--json-section", type=str, default="")
    parser.add_argument("--cell-key", type=str, default="")
    parser.add_argument("--record-oom", action="store_true")
    parser.add_argument("--gate-lock", type=str, default="")
    parser.add_argument("--active-decoder-flag", type=str, default="")
    parser.add_argument("--prefill-lock", type=str, default="")
    parser.add_argument("--ngram-ssd-path", type=str, default="", help="Optional O_DIRECT FP8 N-gram table path (/nvme_tmp/ple_table/qwen4_ngram_fp8.bin)")
    parser.add_argument("--ngram-cache-mib", type=int, default=512, help="4-way N-gram host cache budget in MiB (default 512)")
    args = parser.parse_args()

    with open("/work/cache/eval_data/eval_ppl.json") as f:
        ppl_data = json.load(f)
    with open("/work/cache/eval_data/train_distill.json") as f:
        distill_data = json.load(f)

    if args.parity_check:
        res = run_niah_sanity(args, ppl_data, distill_data)
        c_tag = "-".join(str(x) for x in res.get("niah_ctxs", []))
        pkey = f"niah_d{args.dram_gib:g}_c{c_tag}_la{int(res.get('use_lookahead', False))}_fs{int(args.force_spill)}"
        if args.out_json:
            save_json_entry(args.out_json, args.json_section, pkey, res)
        if not res.get("all_passed", False) or res.get("timeout_failures", 0) != 0:
            print(f"[ERROR] NIAH sanity gate failed: cnt={res.get('cnt')} timeout_failures={res.get('timeout_failures')}", flush=True)
            sys.exit(1)
        return

    ctxs = [int(x) for x in args.ctx_list.split(",") if x.strip()] if args.ctx_list else [int(args.ctx)]
    bss = [int(x) for x in args.bs_list.split(",") if x.strip()] if args.bs_list else [int(args.bs)]
    max_ctx = max(ctxs)
    max_bs = max(bss)

    needed = max_bs * (max_ctx + 80)
    max_toks = needed + max_bs * 128 + 4096
    max_lblk = max_bs * ((max_ctx + 512 + 3) // 4 + 64) + 512
    max_reqs = max(max_bs + 2, 4)

    all_fit = all(
        _fits_fast_resident(c, b, args.hbm_slots, args.dram_gib, args.force_spill)
        for c in ctxs for b in bss
    )
    use_la = (not bool(args.no_lookahead)) and (not all_fit)
    bs_capture = sorted(set([1] + bss))

    ctrl = None
    exit_code = 1
    try:
        runner, _, ctrl, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks,
            max_reqs=max_reqs,
            bs_capture=bs_capture,
            tag=f"u_fp8_{max_ctx}x{max_bs}_h{args.hbm_slots}",
            so_path=args.so_path,
            adapters_path=args.adapters_path,
            ctrl_kwargs={
                "ssd_path": args.ssd_path,
                "max_logical_blks": max_lblk,
                "hbm_slots": int(args.hbm_slots),
                "dram_gib": float(args.dram_gib),
                "max_ctx_tokens": max_ctx,
                "residency_bias": float(args.residency_bias),
                "max_gap": int(args.max_gap),
                "force_spill": int(args.force_spill),
                "use_lookahead": use_la,
                "ngram_ssd_path": args.ngram_ssd_path,
                "ngram_cache_mib": args.ngram_cache_mib,
            },
        )
        actual_max_tok = int(runner.torch_runner.max_total_num_tokens)
        if actual_max_tok < needed:
            raise RuntimeError(f"CUDA_OOM: actual_max_total_num_tokens={actual_max_tok} < needed={needed}")

        prompts = build_long_prompts(ppl_data + distill_data, max_bs, max_ctx)
        total_cells = len(ctxs) * len(bss)
        cell_idx = 0
        for c in ctxs:
            for b in bss:
                cell_idx += 1
                rec = run_cell_on_runner(
                    runner, ctrl, Req, SamplingParams, prompts, c, b,
                    warmup=args.warmup, steps=args.steps,
                    gate_lock=args.gate_lock, active_flag=args.active_decoder_flag,
                    prefill_lock=args.prefill_lock,
                )
                key = args.cell_key if (args.cell_key and len(ctxs) == 1 and len(bss) == 1) else f"{c}x{b}"
                rec["cell_key"] = key
                st = rec["stats"]
                print(
                    f"[unified {key} d={args.dram_gib}G la={int(ctrl.use_lookahead)}] "
                    f"tot={rec['total_tps']:.1f} single={rec['single_user_tps']:.1f} p50={rec['step_p50_ms']:.2f}ms "
                    f"tier={rec['active_tier']} hit={st['hit_rate']*100:.1f}% mb={st['mb_per_step']:.2f} "
                    f"vram={rec['vram_used_mib']}MiB to={st['timeout_flag']}",
                    flush=True,
                )
                assert st["timeout_flag"] == 0, f"timeout_flag != 0 in {key}"
                if st.get("ngram") is not None:
                    assert st["ngram"]["timeout_flag"] == 0, f"ngram timeout_flag != 0 in {key}"
                if args.out_json:
                    save_json_entry(args.out_json, args.json_section, key, rec)
                if cell_idx < total_cells:
                    time.sleep(2.0)
        exit_code = 0

    except Exception as exc:
        is_oom = is_oom_error(exc)
        exit_code = 42 if is_oom else 1
        if len(ctxs) == 1 and len(bss) == 1 and args.out_json and (not is_oom or args.record_oom):
            c, b = ctxs[0], bss[0]
            key = args.cell_key or f"{c}x{b}"
            rec = {
                "cell_key": key,
                "seq_len": c,
                "bs": b,
                "dram_gib": float(args.dram_gib),
                "use_lookahead": use_la,
                "status": "CUDA_OOM" if is_oom else f"ERROR:{type(exc).__name__}",
                "error": f"{type(exc).__name__}: {exc}",
                "oom_evidence": oom_evidence(exc) if is_oom else None,
                "live_kv_tokens": b * c,
                "qsa_kv_gb": (b * c * 10240) / 1e9,
            }
            save_json_entry(args.out_json, args.json_section, key, rec)
        print(f"[FAIL rc={exit_code}] {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
    finally:
        if ctrl is not None:
            try:
                ctrl.destroy()
            except Exception:
                pass

    if exit_code == 42 and os.path.exists(args.ssd_path):
        try:
            if os.stat(args.ssd_path).st_size > 20 * (1024 ** 3):
                os.remove(args.ssd_path)
        except OSError:
            pass

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
