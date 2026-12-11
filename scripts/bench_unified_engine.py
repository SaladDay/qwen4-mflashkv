#!/usr/bin/env python3
"""Unified MFlashKV / TriFlashKV Benchmark & Parity Runner.

Drives libmflash_unified.so via the frozen src/mflash_unified.h C ABI across:
  - --profile exact       (SEL_EXACT_TWOPASS + FMT_FP8_4K, delta=0.0)
  - --profile approx-fp8  (SEL_LOOKAHEAD_SINGLE + FMT_FP8_4K)
  - --profile approx-int4 (SEL_LOOKAHEAD_SINGLE + FMT_SYM_INT4_2K + 3.9 MiB LoRA + optional --pool4x)

Supports:
  1. Single-cell or multi-cell benchmark sweeps (--ctx / --bs or --ctx-list / --bs-list)
  2. Parity & quality sanity gates (--parity-check):
     - PROFILE_EXACT: Full CUDA Graph bit-exactness (mismatches==0, timeout_flag==0)
       and Shadow vs Pure HBM (trtllm_out_max_abs_diff==0.0) across Modes 1/3/4/5.
     - PROFILE_APPROX_INT4 / APPROX_FP8: 128K & 256K 8-task NIAH sanity + timeout_flag==0.
"""
import argparse
import ctypes
import fcntl
import functools
import json
import math
import os
import random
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
POOL4X_MAX_BS = 68

DEFAULT_SO = "/work/build/libmflash_unified.so"
DEFAULT_EXACT_ADAPTERS = "/work/cache/lookahead_adapters_m3.pt"
DEFAULT_APPROX_ADAPTERS = "/work/cache/lookahead_attnmass_m2.pt"
DEFAULT_APPROX_LORAS = "/work/cache/qsa_lora_triflash_m2_int4.pt"
DEFAULT_POOL4X_BUNDLE = "/work/cache/pool4x_cotrained_m2.pt"
DEFAULT_POOL4X_LORAS = "/work/cache/qsa_lora_ultra_pool4x_int4.pt"
DEFAULT_POOL4X_SO = "/work/triflash/libtriflashkv_8m.so"

# UnifiedProfile
PROFILE_EXACT = 0
PROFILE_APPROX_FP8 = 1
PROFILE_APPROX_INT4 = 2

# SelectionMode
SEL_EXACT_TWOPASS = 0
SEL_LOOKAHEAD_SINGLE = 1

# PayloadFmt
FMT_FP8_4K = 0
FMT_SYM_INT4_2K = 1

# IndexFmt
IDX_FP8_320B = 0
IDX_POOL4_FP4_45B = 1

# EvictionPolicy
EVICT_2BIT_CLOCK = 0
EVICT_EXACT_LRU = 1
EVICT_S3_FIFO_LRU = 2

# RouteTier
ROUTE_IDLE = 0
ROUTE_HBM_ONLY = 1
ROUTE_DIRECT_UVA = 2
ROUTE_TRITIER_SPILL = 3

PROFILE_MAP = {
    "exact": PROFILE_EXACT,
    "approx-fp8": PROFILE_APPROX_FP8,
    "approx-int4": PROFILE_APPROX_INT4,
}
POLICY_MAP = {
    "clock": EVICT_2BIT_CLOCK,
    "lru": EVICT_EXACT_LRU,
    "s3fifo": EVICT_S3_FIFO_LRU,
}

FP4_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


class UnifiedConfig(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("profile", ctypes.c_int32),
        ("payload_fmt", ctypes.c_int32),
        ("index_fmt", ctypes.c_int32),
        ("dram_policy", ctypes.c_int32),
        ("num_qsa_layers", ctypes.c_uint32),
        ("max_bs", ctypes.c_uint32),
        ("max_logical_blks", ctypes.c_uint32),
        ("hbm_slots_total", ctypes.c_uint32),
        ("spec_hbm_slots_per_bank", ctypes.c_uint32),
        ("decode_free_per_layer", ctypes.c_uint32),
        ("uva_ctas", ctypes.c_uint32),
        ("io_workers", ctypes.c_uint32),
        ("dram_budget_bytes", ctypes.c_uint64),
        ("nvme_cap_bytes", ctypes.c_uint64),
        ("scales_on_hbm", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 7),
        ("nvme_path", ctypes.c_char_p),
    ]


class UnifiedStats(ctypes.Structure):
    _fields_ = [
        ("decode_steps", ctypes.c_uint64),
        ("hbm_hits", ctypes.c_uint64),
        ("dram_hits", ctypes.c_uint64),
        ("spec_hits", ctypes.c_uint64),
        ("nvme_misses", ctypes.c_uint64),
        ("spec_ssd_misses", ctypes.c_uint64),
        ("delta_ssd_misses", ctypes.c_uint64),
        ("io_spans", ctypes.c_uint64),
        ("gpu_bypass_steps", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("ghost_hits", ctypes.c_uint64),
        ("flush_enqueued", ctypes.c_uint64),
        ("flush_completed", ctypes.c_uint64),
        ("timeout_flag", ctypes.c_uint64),
        ("active_route", ctypes.c_int32),
        ("uring_caps", ctypes.c_uint32),
        ("uva_wait_ms_avg", ctypes.c_double),
        ("io_wait_ms_avg", ctypes.c_double),
        ("flush_drain_ms_avg", ctypes.c_double),
        ("bg_lru_ms_avg", ctypes.c_double),
    ]


assert ctypes.sizeof(UnifiedConfig) == 88, f"Unexpected UnifiedConfig size {ctypes.sizeof(UnifiedConfig)}"
assert ctypes.sizeof(UnifiedStats) == 152, f"Unexpected UnifiedStats size {ctypes.sizeof(UnifiedStats)}"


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
    s = str(exc).lower()
    return (
        isinstance(exc, torch.cuda.OutOfMemoryError)
        or "out of memory" in s
        or "cuda_oom" in s
        or "mflash_u_create failed" in s
        or ("cudaerror" in s and "memory" in s)
    )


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


class CoTrainedPoolModule(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.probe = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        self.k_refiner = nn.Linear(dim, dim, bias=False)

    def forward_keys(self, kb_w: torch.Tensor) -> torch.Tensor:
        k_win = kb_w + F.linear(kb_w, self.k_refiner.weight.float())
        w_p = torch.softmax((k_win @ self.probe) / math.sqrt(128.0), dim=-1)
        return torch.einsum("nw,nwd->nd", w_p, k_win)


class QSAOutLoRA(nn.Module):
    def __init__(self, in_dim=4096, out_dim=2048, rank=32):
        super().__init__()
        self.A = nn.Linear(in_dim, rank, bias=False)
        self.B = nn.Linear(rank, out_dim, bias=False)

    def forward(self, attn_out: torch.Tensor) -> torch.Tensor:
        x = attn_out if attn_out.dtype == self.A.weight.dtype else attn_out.to(self.A.weight.dtype)
        y = F.linear(F.linear(x, self.A.weight), self.B.weight)
        return y if y.dtype == attn_out.dtype else y.to(attn_out.dtype)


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


def load_loras(path: str):
    ckpt = torch.load(path, map_location="cuda")
    out = {}
    for k, sd in ckpt.items():
        lid = int(k)
        m = QSAOutLoRA().cuda()
        m.load_state_dict(sd)
        m = m.to(torch.bfloat16).eval()
        out[lid] = m
    return out


def load_pool4x_bundle(path: str):
    ck = torch.load(path, map_location="cuda")
    ads, pms = {}, {}
    for k, sd in ck["ads"].items():
        lid = int(k)
        m = LookaheadQueryAdapter().cuda()
        m.load_state_dict(sd)
        m = m.to(torch.bfloat16).eval()
        m.lin_down_w = torch.cat([m.lin.weight.data, m.down.weight.data], dim=0).contiguous()
        ads[lid] = m
    for k, sd in ck["pms"].items():
        lid = int(k)
        pm = CoTrainedPoolModule().cuda()
        pm.load_state_dict(sd)
        pm = pm.float().eval()
        pms[lid] = pm
    return ads, pms


@torch.no_grad()
def pack_fp4_e2m1(k_p: torch.Tensor, levels_gpu: torch.Tensor):
    n_win = k_p.shape[0]
    xf = k_p.float().reshape(n_win, 8, 16)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale_fp8 = (amax / 6.0).to(torch.float8_e4m3fn)
    scale_f = scale_fp8.float().clamp(min=1e-8)
    xn = (xf / scale_f).clamp(-6.0, 6.0)
    mag_idx = torch.argmin((xn.abs()[..., None] - levels_gpu[None, None, None, :]).abs(), dim=-1).to(torch.uint8)
    sign_bit = (xn < 0).to(torch.uint8) * 8
    nib = mag_idx | sign_bit
    packed_q = (nib[:, :, 0::2] | (nib[:, :, 1::2] << 4)).reshape(n_win, 64).contiguous()
    packed_s = scale_fp8.view(torch.uint8).reshape(n_win, 8).contiguous()
    return packed_q, packed_s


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

    lib.mflash_u_set_profile.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.mflash_u_set_profile.restype = ctypes.c_int
    lib.mflash_u_set_runtime_knobs.argtypes = [
        ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32,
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
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.mflash_u_apply_residency_bias.restype = None
    lib.mflash_u_post_phase1.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.mflash_u_post_phase1.restype = None
    lib.mflash_u_post_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.mflash_u_post_layer.restype = None
    lib.mflash_u_finish_and_pack.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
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

    lut_u16 = (
        torch.arange(256, dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .to(torch.bfloat16)
        .view(torch.uint16)
        .numpy()
    )
    lib.mflash_u_set_fp8_lut(np.ascontiguousarray(lut_u16, dtype=np.uint16).ctypes.data)
    return lib


def load_pool4x_kernel_lib(unified_lib):
    """Resolve stateless Pool-4x score/expand kernels from libmflash_unified.so or libtriflashkv_8m.so."""
    for candidate_lib, prefix in [(unified_lib, "mflash_u_pool4x"), (unified_lib, "triflash_pool4x")]:
        if hasattr(candidate_lib, f"{prefix}_score_gpu") and hasattr(candidate_lib, f"{prefix}_expand_gpu"):
            sc_fn = getattr(candidate_lib, f"{prefix}_score_gpu")
            ex_fn = getattr(candidate_lib, f"{prefix}_expand_gpu")
            sc_fn.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ]
            ex_fn.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64,
            ]
            return sc_fn, ex_fn

    if os.path.exists(DEFAULT_POOL4X_SO):
        p4 = ctypes.CDLL(DEFAULT_POOL4X_SO)
        p4.triflash_set_fp8_lut.argtypes = [ctypes.c_void_p]
        lut_u16 = (
            torch.arange(256, dtype=torch.uint8)
            .view(torch.float8_e4m3fn)
            .to(torch.bfloat16)
            .view(torch.uint16)
            .numpy()
        )
        p4.triflash_set_fp8_lut(np.ascontiguousarray(lut_u16, dtype=np.uint16).ctypes.data)
        p4.triflash_pool4x_score_gpu.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ]
        p4.triflash_pool4x_expand_gpu.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
        ]
        return p4.triflash_pool4x_score_gpu, p4.triflash_pool4x_expand_gpu

    raise RuntimeError("Pool-4x requested but neither libmflash_unified.so nor libtriflashkv_8m.so provides pool4x kernels")


class UnifiedEngineController:
    def __init__(
        self,
        model_runner,
        lib,
        profile_name: str,
        policy_name: str,
        ssd_path: str,
        max_logical_blks: int,
        hbm_slots: int,
        dram_gib: float,
        adapters: dict,
        loras: dict = None,
        pool_modules: dict = None,
        pool4x: bool = False,
        max_ctx_tokens: int = 132096,
        residency_bias: float = 0.0,
        spec_bonus: float = 0.35,
        k_pre: int = 256,
        max_spec_ssd: int = 1536,
        max_gap_p1: int = 0,
        max_gap_p2: int = 1,
        force_spill: int = 0,
        dual_graph_max_bs: int = 7,
        mode5_direct_max_bs: int = 104,
        capture_topk_debug: bool = False,
        spec_hbm_slots_per_bank: int = -1,
    ):
        self.model_runner = model_runner
        self.lib = lib
        self.profile_name = profile_name
        self.profile_id = PROFILE_MAP[profile_name]
        self.policy_name = policy_name
        self.policy_id = POLICY_MAP[policy_name]
        self.payload_fmt = FMT_SYM_INT4_2K if self.profile_id == PROFILE_APPROX_INT4 else FMT_FP8_4K
        self.pool4x = bool(pool4x and self.profile_id == PROFILE_APPROX_INT4)
        self.index_fmt = IDX_POOL4_FP4_45B if self.pool4x else IDX_FP8_320B
        self.is_exact = (self.profile_id == PROFILE_EXACT)

        # M1 Convention #1: FMT_SYM_INT4_2K requires even max_logical_blks
        aligned_lblk = int(max_logical_blks)
        if self.payload_fmt == FMT_SYM_INT4_2K:
            aligned_lblk = (aligned_lblk + 1) & ~1
        self.max_logical_blks = aligned_lblk
        self.hbm_slots = int(hbm_slots)
        self.dram_gib = float(dram_gib)
        self.dram_bytes = int(round(self.dram_gib * (1024.0 ** 3)))
        self.ssd_path = ssd_path

        self.adapters = adapters or {}
        self.loras = loras or {}
        self.pool_modules = pool_modules or {}
        self.use_lookahead = bool(self.adapters)
        self.lookahead_m = 2 if self.profile_id == PROFILE_APPROX_INT4 else 3
        self.residency_bias = float(residency_bias)
        self.spec_bonus = float(spec_bonus)
        self.k_pre = int(k_pre)
        self.max_spec_ssd = int(max_spec_ssd)
        self.max_gap_p1 = int(max_gap_p1)
        self.max_gap_p2 = int(max_gap_p2)
        # v10-tuned Phase-1 knobs: large batches (bs > 8) use (spec_bonus, k_pre, max_spec_ssd) as given;
        # small batches (bs <= 8) use v10 suite2 bs=1 settings (0.0, 384, 0), i.e. no speculative SSD reads.
        self.base_spec_knobs = (self.spec_bonus, self.k_pre, self.max_spec_ssd)
        self.small_bs_spec_knobs = (0.0, 384, 0)
        self.auto_spec_knobs = True
        self.force_spill = int(force_spill)
        self.dual_graph_max_bs = int(dual_graph_max_bs) if (self.is_exact and self.use_lookahead) else 0
        self.mode5_direct_max_bs = int(mode5_direct_max_bs)
        self.record_topk_debug = bool(capture_topk_debug)
        self.offload_active = True
        self._capture_spec_enabled = bool(self.is_exact and self.use_lookahead)
        self.active_route = ROUTE_IDLE
        self.next_expected_tokens = 32768
        self._last_cg_pack = {}

        if spec_hbm_slots_per_bank >= 0:
            self.spec_hbm_slots_per_bank = int(spec_hbm_slots_per_bank)
        elif self.use_lookahead and (self.is_exact or (self.profile_id == PROFILE_APPROX_FP8 and self.dram_bytes > 0)):
            self.spec_hbm_slots_per_bank = 16384
        else:
            self.spec_hbm_slots_per_bank = 0

        # Contiguous LBA NVMe capacity
        sectors_per_layer = (self.max_logical_blks >> 1) if self.payload_fmt == FMT_SYM_INT4_2K else self.max_logical_blks
        self.nvme_cap_bytes = (10 * sectors_per_layer + 16384) * 4096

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
        cfg.abi_version = 1
        cfg.profile = self.profile_id
        cfg.payload_fmt = self.payload_fmt
        cfg.index_fmt = self.index_fmt
        cfg.dram_policy = self.policy_id
        cfg.num_qsa_layers = 10
        cfg.max_bs = POOL4X_MAX_BS if self.pool4x else MAX_ACTIVE_SLOTS
        cfg.max_logical_blks = self.max_logical_blks
        cfg.hbm_slots_total = self.hbm_slots
        cfg.spec_hbm_slots_per_bank = self.spec_hbm_slots_per_bank
        cfg.decode_free_per_layer = 16384
        cfg.uva_ctas = 256
        cfg.io_workers = 8
        cfg.dram_budget_bytes = self.dram_bytes
        cfg.nvme_cap_bytes = self.nvme_cap_bytes
        cfg.scales_on_hbm = 1 if self.max_logical_blks <= 450000 else 0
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
        lib.mflash_u_set_runtime_knobs(
            self.eng,
            ctypes.c_float(0.0 if self.is_exact else self.residency_bias),
            ctypes.c_float(self.spec_bonus),
            ctypes.c_int32(self.k_pre),
            ctypes.c_uint32(self.max_spec_ssd),
            ctypes.c_int32(self.max_gap_p1),
            ctypes.c_int32(self.max_gap_p2),
        )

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

        self.pool4x_score_fn = None
        self.pool4x_expand_fn = None
        if self.pool4x:
            self.pool4x_score_fn, self.pool4x_expand_fn = load_pool4x_kernel_lib(self.lib)
            self.max_p = ((int(max_ctx_tokens) + 256) // 16) + 16
            self.k_pool_q = torch.zeros((10, POOL4X_MAX_BS, self.max_p, 64), dtype=torch.uint8, device="cuda")
            self.k_pool_s = torch.zeros((10, POOL4X_MAX_BS, self.max_p, 8), dtype=torch.uint8, device="cuda")
            self.pool4x_scores = torch.empty((POOL4X_MAX_BS, self.max_p), dtype=torch.float32, device="cuda")
            self.pool4x_topv = torch.empty((POOL4X_MAX_BS, 128), dtype=torch.float32, device="cuda")
            self.pool4x_topi = torch.empty((POOL4X_MAX_BS, 128), dtype=torch.int64, device="cuda")
            self.pool4x_topi_i32 = torch.empty((POOL4X_MAX_BS, 128), dtype=torch.int32, device="cuda")
            self.pool4x_blk_pred = torch.empty((POOL4X_MAX_BS, 512), dtype=torch.int32, device="cuda")
            self.fp4_levels = FP4_LEVELS.cuda()

        self._host_raw = None
        self._host_aligned = None
        self._chunk_gpu_k = None
        self._chunk_gpu_v = None
        self._install_hooks()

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

    def set_runtime_knobs(self, residency_bias=None, spec_bonus=None, k_pre=None, max_spec_ssd=None, max_gap_p1=None, max_gap_p2=None):
        if residency_bias is not None:
            self.residency_bias = float(residency_bias)
        if spec_bonus is not None:
            self.spec_bonus = float(spec_bonus)
        if k_pre is not None:
            self.k_pre = int(k_pre)
        if max_spec_ssd is not None:
            self.max_spec_ssd = int(max_spec_ssd)
        if max_gap_p1 is not None:
            self.max_gap_p1 = int(max_gap_p1)
        if max_gap_p2 is not None:
            self.max_gap_p2 = int(max_gap_p2)
        self.lib.mflash_u_set_runtime_knobs(
            self.eng,
            ctypes.c_float(0.0 if self.is_exact else self.residency_bias),
            ctypes.c_float(self.spec_bonus),
            ctypes.c_int32(self.k_pre),
            ctypes.c_uint32(self.max_spec_ssd),
            ctypes.c_int32(self.max_gap_p1),
            ctypes.c_int32(self.max_gap_p2),
        )

    def reset_for_new_workload(self):
        if self.eng:
            self.lib.mflash_u_set_idle(self.eng, 1)
            self.lib.mflash_u_reset_all(self.eng)
        if self.tail_kv is not None:
            self.tail_kv.zero_()
        if self.pool4x:
            self.k_pool_q.zero_()
            self.k_pool_s.zero_()
        self.active_route = ROUTE_IDLE

    def set_idle(self, idle: bool = True):
        if self.eng:
            self.lib.mflash_u_set_idle(self.eng, 1 if idle else 0)
            if idle:
                self.active_route = ROUTE_IDLE

    def reset_stats(self):
        if self.eng:
            self.lib.mflash_u_reset_stats(self.eng)

    def prepare_decode(self, req_slots_np, reserve_decode_blks=64):
        arr = np.ascontiguousarray(req_slots_np, dtype=np.int32)
        self.active_route = int(
            self.lib.mflash_u_prepare_decode(
                self.eng, arr.ctypes.data, len(arr), int(reserve_decode_blks), int(self.force_spill)
            )
        )
        return self.active_route

    def get_stats(self, timed_steps: int = 1):
        st = UnifiedStats()
        self.lib.mflash_u_get_stats(self.eng, ctypes.byref(st))
        lookups = int(st.decode_steps) * 0  # computed below from hits+misses
        hbm_hits = int(st.hbm_hits)
        dram_hits = int(st.dram_hits)
        spec_hits = int(st.spec_hits)
        nvme_misses = int(st.nvme_misses)
        total_blks = hbm_hits + dram_hits + spec_hits + nvme_misses
        steps = max(1, int(timed_steps))
        blk_bytes = 2048.0 if self.payload_fmt == FMT_SYM_INT4_2K else 4096.0
        return {
            "decode_steps": int(st.decode_steps),
            "hbm_hits": hbm_hits,
            "dram_hits": dram_hits,
            "spec_hits": spec_hits,
            "nvme_misses": nvme_misses,
            "spec_ssd_misses": int(st.spec_ssd_misses),
            "delta_ssd_misses": int(st.delta_ssd_misses),
            "io_spans": int(st.io_spans),
            "gpu_bypass_steps": int(st.gpu_bypass_steps),
            "evictions": int(st.evictions),
            "ghost_hits": int(st.ghost_hits),
            "flush_enqueued": int(st.flush_enqueued),
            "flush_completed": int(st.flush_completed),
            "timeout_flag": int(st.timeout_flag),
            "active_route": int(st.active_route),
            "uring_caps": int(st.uring_caps),
            "uva_wait_ms_avg": float(st.uva_wait_ms_avg),
            "io_wait_ms_avg": float(st.io_wait_ms_avg),
            "flush_drain_ms_avg": float(st.flush_drain_ms_avg),
            "bg_lru_ms_avg": float(st.bg_lru_ms_avg),
            "hit_rate": 1.0 if (st.active_route == ROUTE_HBM_ONLY or total_blks == 0) else (1.0 - nvme_misses / total_blks),
            "dram_hit_rate": 0.0 if total_blks == 0 else (dram_hits / total_blks),
            "nvme_miss_rate": 0.0 if total_blks == 0 else (nvme_misses / total_blks),
            "mb_per_step": (nvme_misses * blk_bytes) / (steps * 1e6),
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

        # 1. Layer-level hooks (Lookahead L-3 or L-2, Layer L Indexer, Optional INT4 LoRA)
        for lid, layer in enumerate(self.layers):
            target_lid = lid + ctrl.lookahead_m
            if ctrl.use_lookahead and target_lid in QSA_TO_IDX and target_lid in ctrl.adapters:
                orig_ffn_prep = layer.ffn_boundary.prepare

                @functools.wraps(orig_ffn_prep)
                def wrap_ffn_prep(
                    hidden_states, forward_batch,
                    _orig=orig_ffn_prep, _tgt=target_lid, _q_idx=QSA_TO_IDX[target_lid],
                ):
                    out = _orig(hidden_states, forward_batch)
                    run_la = ctrl.offload_active and forward_batch.forward_mode.is_decode()
                    if ctrl.is_exact:
                        run_la = run_la and ctrl._capture_spec_enabled
                    if not run_la:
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

                    if ctrl.is_exact:
                        comp_cache, page_table, _, max_model_len = idx_meta.get_decode_mqa_inputs(_tgt)
                        logits = qsa_mqa_decode(
                            q_pred, comp_cache, page_table, pre_comp_lens, max_model_len,
                            min_scored_len=idx_mod.block_topk,
                        )
                        ctrl.lib.mflash_u_apply_residency_bias(
                            ctrl.eng, _q_idx, bs, logits.shape[1], 1,
                            logits.data_ptr(), 0, row_reqs.data_ptr(), pre_comp_lens.data_ptr(), st,
                        )
                        blk512 = fast_topk(logits, pre_comp_lens, topk=idx_mod.block_topk, row_starts=None)
                        ctrl.lib.mflash_u_post_phase1(
                            ctrl.eng, _q_idx, bs, blk512.shape[1], logits.shape[1],
                            blk512.data_ptr(), logits.data_ptr(), pre_comp_lens.data_ptr(),
                            row_reqs.data_ptr(), slens_i32.data_ptr(), 0, st, 0,
                        )
                    else:
                        if ctrl.pool4x:
                            q_bf16 = q_pred.to(torch.bfloat16).contiguous()
                            ctrl.pool4x_score_fn(
                                _q_idx, bs, ctrl.max_p, int(q_bf16.shape[1]),
                                q_bf16.data_ptr(), row_reqs.data_ptr(), slens_i32.data_ptr(),
                                ctrl.k_pool_q.data_ptr(), ctrl.k_pool_s.data_ptr(),
                                ctrl.pool4x_scores.data_ptr(), st,
                            )
                            torch.topk(
                                ctrl.pool4x_scores[:bs], 128, dim=-1,
                                out=(ctrl.pool4x_topv[:bs], ctrl.pool4x_topi[:bs]),
                            )
                            ctrl.pool4x_topi_i32[:bs].copy_(ctrl.pool4x_topi[:bs].to(torch.int32))
                            ctrl.pool4x_expand_fn(
                                bs, 128, ctrl.pool4x_topi_i32.data_ptr(), slens_i32.data_ptr(),
                                ctrl.pool4x_blk_pred.data_ptr(), st,
                            )
                            blk_pred = ctrl.pool4x_blk_pred[:bs]
                        else:
                            comp_cache, page_table, _, max_model_len = idx_meta.get_decode_mqa_inputs(_tgt)
                            logits = qsa_mqa_decode(
                                q_pred, comp_cache, page_table, pre_comp_lens, max_model_len,
                                min_scored_len=idx_mod.block_topk,
                            )
                            ctrl.lib.mflash_u_apply_residency_bias(
                                ctrl.eng, _q_idx, bs, logits.shape[1], 0,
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
                        if ctrl.pool4x:
                            return ctrl.dummy_topk[: indexer_metadata.get_token_to_batch_idx().numel()]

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
                        if ctrl.is_exact:
                            comp_cache, page_table, comp_lens, max_model_len = indexer_metadata.get_decode_mqa_inputs(_lid)
                            return _idx.select_decode_tokens(
                                q, comp_cache, page_table, comp_lens, max_model_len,
                                logical_positions, indexer_metadata.get_seqlens_int32()[:num_valid],
                                defer_expansion=True,
                            )
                        return ctrl.dummy_topk[:num_valid]

                    if not ctrl.pool4x:
                        return _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)

                    # Pool-4x prefill (bs=1): remap write_locs into per-req prefill scratchpad + pack Pool-4x FP4
                    logical_positions = getattr(forward_batch, "positions", None)
                    if logical_positions is None:
                        logical_positions = positions[0] if positions.ndim == 2 else positions
                    logical_positions = logical_positions.flatten()
                    num_valid = indexer_metadata.get_token_to_batch_idx().numel()
                    logical_positions = logical_positions[:num_valid]
                    hs = hidden_states[:num_valid]
                    pos = positions[:, :num_valid] if positions.ndim == 2 else positions[:num_valid]
                    pool = indexer_metadata.token_to_kv_pool
                    state_slots = indexer_metadata.pending_ring_slots
                    q, token_k, _ = _idx.project_qk(hs, pos, pool=pool, cache_loc=state_slots, q_heads_padded=None)

                    r_slot = int(forward_batch.req_pool_indices[0].item())
                    if indexer_metadata.write_locs is not None and indexer_metadata.write_locs.numel() > 0:
                        gpos = indexer_metadata.compress_group_positions.long()
                        local_write_locs = torch.div(gpos, 4, rounding_mode="floor") + 1
                        member_rows = indexer_metadata.compress_member_rows.long()
                        group_locs = (member_rows[:, None] + torch.arange(4, device=member_rows.device, dtype=torch.long)).clamp_max(token_k.shape[0] - 1)
                        source_rope = indexer_metadata.extend_rope_matrix
                        if source_rope is None:
                            source_rope = build_rope_position_matrix(pos, token_k.shape[0])
                        _idx._fused_compress_store(
                            pool, group_locs, local_write_locs, source_keys=token_k, source_rope=source_rope,
                        )
                        g0 = int(local_write_locs[0].item()) - 1
                        g1 = g0 + int(local_write_locs.numel())
                        w0 = g0 // 4
                        w1 = g1 // 4
                        if w1 > w0:
                            comp_buf = pool.get_qsa_compressed_k_buffer(_lid)
                            kb_w = comp_buf[1 + w0 * 4 : 1 + w1 * 4, 0, :].float().reshape(w1 - w0, 4, 128)
                            k_p = ctrl.pool_modules[_lid].forward_keys(kb_w)
                            pq, ps = pack_fp4_e2m1(k_p, ctrl.fp4_levels)
                            ctrl.k_pool_q[_q_idx, r_slot, w0:w1].copy_(pq)
                            ctrl.k_pool_s[_q_idx, r_slot, w0:w1].copy_(ps)

                    seq_lens = indexer_metadata.sequence_lengths.to(torch.int32)
                    n_comp = int(seq_lens[0].item()) // 4
                    comp_keys = pool.get_qsa_compressed_k_buffer(_lid)[1 : 1 + n_comp] if n_comp > 0 else pool.get_qsa_compressed_k_buffer(_lid)[:0]
                    row_starts = torch.zeros((num_valid,), dtype=torch.int32, device=q.device)
                    row_ends = torch.minimum(
                        torch.div(logical_positions.to(torch.int32) + 1, 4, rounding_mode="floor"),
                        torch.full((num_valid,), n_comp, dtype=torch.int32, device=q.device),
                    )
                    q_seq_ids = indexer_metadata.get_token_to_batch_idx().long()
                    row_slens = seq_lens.index_select(0, q_seq_ids)
                    return _idx.select_prefill_tokens(
                        q, comp_keys, row_starts, row_ends, logical_positions, row_slens, max_row_keys=n_comp,
                    )

                idx_mod._forward_impl = wrap_idx_fwd

                if (not ctrl.is_exact) and (ctrl.payload_fmt == FMT_SYM_INT4_2K) and (lid in ctrl.loras):
                    orig_o_proj = layer.o_proj.forward
                    _lora = ctrl.loras[lid]

                    @functools.wraps(orig_o_proj)
                    def wrap_o_proj(attn_output, *args, _orig=orig_o_proj, _lora=_lora, **kwargs):
                        res = _orig(attn_output, *args, **kwargs)
                        if ctrl.offload_active:
                            if isinstance(res, tuple):
                                return (res[0] + _lora(attn_output),) + res[1:]
                            return res + _lora(attn_output)
                        return res

                    layer.o_proj.forward = wrap_o_proj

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
            if ctrl.record_topk_debug and ctrl.is_exact:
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

            if ctrl.is_exact:
                ctrl.lib.mflash_u_post_layer(
                    ctrl.eng, q_idx, batch, topk_indices.shape[1],
                    topk_indices.data_ptr(), row_requests.data_ptr(), sequence_lens.data_ptr(), st, 0,
                )
            spec_fork = 1 if (ctrl.is_exact and ctrl.use_lookahead and ctrl._capture_spec_enabled) else 0
            if ctrl.record_topk_debug and q_idx == 9:
                ctrl._last_cg_pack[(batch, spec_fork)] = (
                    packed_k, packed_v, valid_counts, stride, num_kv_heads, head_dim
                )
            ctrl.lib.mflash_u_finish_and_pack(
                ctrl.eng, q_idx, batch, stride, spec_fork,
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
                k_in = k[:num_valid_rows].to(torch.float8_e4m3fn).to(q3.dtype).contiguous() if ctrl.is_exact else k[:num_valid_rows].contiguous()
                v_in = v[:num_valid_rows].to(torch.float8_e4m3fn).to(q3.dtype).contiguous() if ctrl.is_exact else v[:num_valid_rows].contiguous()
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
                    k_tail_src = k[:c_len].reshape(c_len, 2, 256)
                    v_tail_src = v[:c_len].reshape(c_len, 2, 256)
                    if ctrl.is_exact:
                        k_tail_src = k_tail_src.to(torch.float8_e4m3fn).to(q3.dtype)
                        v_tail_src = v_tail_src.to(torch.float8_e4m3fn).to(q3.dtype)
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
                    k_cur = k[:c_len].reshape(c_len, 2, 256)
                    v_cur = v[:c_len].reshape(c_len, 2, 256)
                    if ctrl.is_exact:
                        k_cur = k_cur.to(torch.float8_e4m3fn).to(q3.dtype)
                        v_cur = v_cur.to(torch.float8_e4m3fn).to(q3.dtype)
                    output = torch.empty((c_len, layer.tp_q_head_num, layer.head_dim), dtype=q3.dtype, device=q.device)
                    sub_q = 1024 if ctrl.payload_fmt == FMT_FP8_4K else 512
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


def install_dual_mode_graph_patch(ctrl: UnifiedEngineController):
    """Capture both non-speculative (res) and speculative L-3 graphs for bs <= dual_graph_max_bs in --exact."""
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

    orig_cap = FullCudaGraphBackend.capture_one
    orig_can = FullCudaGraphBackend.can_run
    orig_rep = FullCudaGraphBackend.replay

    @functools.wraps(orig_cap)
    def wrap_cap(self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
        bs_sz = getattr(shape_key, "size", 999)
        if ctrl.is_exact and ctrl.use_lookahead and bs_sz <= ctrl.dual_graph_max_bs:
            ctrl._capture_spec_enabled = False
            orig_cap(self, (shape_key, "res"), forward_fn, capture_inputs=capture_inputs, post_warmup_hook=post_warmup_hook)
            if post_warmup_hook is not None:
                post_warmup_hook()
        ctrl._capture_spec_enabled = bool(ctrl.is_exact and ctrl.use_lookahead)
        return orig_cap(self, shape_key, forward_fn, capture_inputs=capture_inputs, post_warmup_hook=post_warmup_hook)

    @functools.wraps(orig_can)
    def wrap_can(self, forward_batch, shape_key):
        bs_sz = getattr(shape_key, "size", 999)
        use_res = (ctrl.active_route in (ROUTE_HBM_ONLY,)) or (
            ctrl.active_route == ROUTE_DIRECT_UVA and bs_sz <= ctrl.mode5_direct_max_bs
        )
        if use_res and (shape_key, "res") in self._graphs:
            return True
        return orig_can(self, forward_batch, shape_key)

    @functools.wraps(orig_rep)
    def wrap_rep(self, shape_key, static_forward_batch, **kwargs):
        bs_sz = getattr(shape_key, "size", 999)
        use_res = (ctrl.active_route in (ROUTE_HBM_ONLY,)) or (
            ctrl.active_route == ROUTE_DIRECT_UVA and bs_sz <= ctrl.mode5_direct_max_bs
        )
        if use_res and (shape_key, "res") in self._graphs:
            return orig_rep(self, (shape_key, "res"), static_forward_batch, **kwargs)
        return orig_rep(self, shape_key, static_forward_batch, **kwargs)

    FullCudaGraphBackend.capture_one = wrap_cap
    FullCudaGraphBackend.can_run = wrap_can
    FullCudaGraphBackend.replay = wrap_rep


def apply_unified_patches(
    holder: dict,
    lib,
    adapters: dict,
    loras: dict = None,
    pool_modules: dict = None,
    pool4x: bool = False,
    max_ctx_tokens: int = 132096,
    dual_graph: bool = True,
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
        res = orig_qsa_init(self, *args, **kwargs)
        if pool4x:
            scratch_cap = ((int(max_ctx_tokens) + 256) // 4) + 256
            self.qsa_compressed_flat = None
            self.qsa_compressed_k_buffer_pool = []
            torch.cuda.empty_cache()
            self.qsa_compressed_capacity = scratch_cap
            self.qsa_compressed_flat = torch.zeros(
                (
                    len(self.full_attention_layer_id_mapping),
                    scratch_cap * self.qsa_index_kv_heads * self.qsa_index_head_dim,
                ),
                dtype=self.qsa_compressed_dtype,
                device=self.device,
            )
            self.qsa_compressed_k_buffer_pool = [
                self.qsa_compressed_flat[lo].view(scratch_cap, self.qsa_index_kv_heads, self.qsa_index_head_dim)
                for lo in range(len(self.full_attention_layer_id_mapping))
            ]
        return res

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
        if pool4x:
            return 45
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
            loras=loras,
            pool_modules=pool_modules,
            pool4x=pool4x,
            max_ctx_tokens=max_ctx_tokens,
            **ctrl_kwargs,
        )
        holder["ctrl"] = ctrl
        if dual_graph and ctrl.is_exact and ctrl.use_lookahead and ctrl.dual_graph_max_bs > 0:
            install_dual_mode_graph_patch(ctrl)
        orig_init_cg(self, capture_decode_cuda_graph=capture_decode_cuda_graph)

    ModelRunner.init_cuda_graphs = patched_init_cg


def init_sglang_runner(
    max_total_tokens: int,
    max_reqs: int,
    bs_capture: list,
    tag: str,
    so_path: str = DEFAULT_SO,
    ctrl_kwargs: dict = None,
    context_length: int = None,
    disable_cuda_graph: bool = False,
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
        lib = load_unified_lib(so_path)
        profile_name = ctrl_kwargs["profile_name"]
        pool4x = bool(ctrl_kwargs.get("pool4x", False))
        dram_gib = float(ctrl_kwargs.get("dram_gib", 0.0))
        use_la_flag = bool(ctrl_kwargs.pop("use_lookahead", True))
        adapters, loras, pms = {}, {}, {}
        if profile_name == "exact":
            if use_la_flag:
                adapters = load_adapters(DEFAULT_EXACT_ADAPTERS)
        elif profile_name == "approx-fp8":
            adapters = load_adapters(DEFAULT_EXACT_ADAPTERS)
        elif profile_name == "approx-int4":
            if pool4x:
                adapters, pms = load_pool4x_bundle(DEFAULT_POOL4X_BUNDLE)
                loras = load_loras(DEFAULT_POOL4X_LORAS)
            else:
                adapters = load_adapters(DEFAULT_APPROX_ADAPTERS)
                loras = load_loras(DEFAULT_APPROX_LORAS)
        apply_unified_patches(
            holder, lib, adapters=adapters, loras=loras, pool_modules=pms, **ctrl_kwargs
        )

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
        mem_fraction_static=0.91 if ctrl_kwargs is not None else 0.89,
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
        "active_route": st.get("active_route", -1),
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
    approx_kv_bytes = int(bs * ctx * (5120 if ctrl.payload_fmt == FMT_SYM_INT4_2K else 10240))
    heavy_prefill = (ctx >= 131072) or (approx_kv_bytes > ctrl.dram_bytes)

    def _run_prefill_body():
        nonlocal acc_batch
        t_pf0 = time.perf_counter()
        for r in range(bs):
            nxt_r, _, b_r = chunked_prefill_req(
                runner, Req, SamplingParams, r, prompts[r][:ctx],
                chunk_size=4096, max_new=64, active_flag=active_flag,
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

    res_blks = 32 if bs >= 40 else 64
    nxt = torch.cat(nxt_list, dim=0)
    req_slots_np = acc_batch.req_pool_indices[:bs].cpu().numpy().astype(np.int32)

    if ctrl.is_exact and ctrl.auto_spec_knobs:
        sb, kp, ms = ctrl.small_bs_spec_knobs if bs <= 8 else ctrl.base_spec_knobs
        ctrl.set_runtime_knobs(spec_bonus=sb, k_pre=kp, max_spec_ssd=ms)

    def _run_decode_body():
        ctrl.release_chunk_scratch()
        ctrl.prepare_decode(req_slots_np, reserve_decode_blks=res_blks)
        ctrl.reset_stats()
        t_c0 = time.perf_counter()
        cur_nxt = nxt
        for _ in range(4):
            cur_nxt, _ = runner.decode(cur_nxt, acc_batch)
        torch.cuda.synchronize()
        cold_ms = ((time.perf_counter() - t_c0) * 1000.0) / 4.0
        cold_st = ctrl.get_stats(timed_steps=4)

        perf = timed_decode(runner, ctrl, cur_nxt, acc_batch, bs, warmup=warmup, steps=steps)
        ctrl.lib.mflash_u_drain_flushes(ctrl.eng)
        perf["seq_len"] = ctx
        perf["prefill_s"] = prefill_s
        perf["live_kv_tokens"] = bs * ctx
        perf["qsa_kv_gb"] = (bs * ctx * 10240) / 1e9
        perf["dram_gib"] = ctrl.dram_gib
        perf["pool4x"] = ctrl.pool4x
        perf["profile"] = ctrl.profile_name
        perf["policy"] = ctrl.policy_name
        perf["spec_knobs"] = {"spec_bonus": ctrl.spec_bonus, "k_pre": ctrl.k_pre, "max_spec_ssd": ctrl.max_spec_ssd,
                              "max_gap_p1": ctrl.max_gap_p1, "max_gap_p2": ctrl.max_gap_p2}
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
                approx_dram_bytes = int(bs * ctx * (5120 if ctrl.payload_fmt == FMT_SYM_INT4_2K else 10240))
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


def run_exact_parity_gate(args, ppl_data, distill_data):
    """Run Full CUDA Graph parity (submode='cg') or Shadow vs Pure HBM parity (submode='shadow').
    Each submode loads SGLang once per process (SGLang init_parallel_runtime forbids 2nd load_model).
    """
    if args.parity_mode == "cg":
        vgib = float(args.dram_gib)
        use_la = bool(vgib <= 4.0 or args.use_exact_la)
        dmax_list = [104, 0] if (vgib >= 7.0 and use_la) else [104]
        cg_results = []
        max_toks = 280000
        max_lblk = 80000
        runner, _, ctrl, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks,
            max_reqs=8,
            bs_capture=[1, 4],
            tag=f"u_pcg_v{int(vgib)}_{int(use_la)}",
            so_path=args.so_path,
            ctrl_kwargs={
                "profile_name": "exact",
                "policy_name": args.policy,
                "ssd_path": args.ssd_path,
                "max_logical_blks": max_lblk,
                "hbm_slots": int(args.hbm_slots) if args.hbm_slots != 624640 else 160000,
                "dram_gib": vgib,
                "use_lookahead": use_la,
                "spec_bonus": args.spec_bonus,
                "k_pre": args.k_pre,
                "max_spec_ssd": args.max_spec_ssd,
                "max_gap_p1": args.max_gap_p1,
                "max_gap_p2": args.max_gap_p2,
                "capture_topk_debug": True,
                "dual_graph_max_bs": 4 if use_la else 0,
            },
        )
        try:
            for dmax in dmax_list:
                ctrl.mode5_direct_max_bs = dmax
                for ctx, bs in [(262144, 1), (32768, 4)]:
                    runner.clear()
                    ctrl.reset_for_new_workload()
                    ctrl.release_chunk_scratch()
                    ctrl.next_expected_tokens = ctx
                    torch.cuda.empty_cache()

                    prompts = build_long_prompts(ppl_data + distill_data, bs, ctx)
                    nxt_list, acc_batch = [], None
                    for r in range(bs):
                        nxt_r, _, b_r = chunked_prefill_req(runner, Req, SamplingParams, r, prompts[r], chunk_size=4096, max_new=32)
                        nxt_list.append(nxt_r.reshape(1))
                        acc_batch = b_r if acc_batch is None else (acc_batch.merge_batch(b_r) or acc_batch)
                    torch.cuda.synchronize()
                    ctrl.release_chunk_scratch()

                    r_slots_np = acc_batch.req_pool_indices[:bs].cpu().numpy().astype(np.int32)
                    n_full = ctx // 4
                    gt_k, gt_v = [], []
                    st_raw = torch.cuda.current_stream().cuda_stream
                    for b in range(bs):
                        bids_np = np.arange(n_full, dtype=np.int32)
                        g_bf = torch.empty((n_full, 4, 2, 2, 256), dtype=torch.bfloat16, device="cuda")
                        rc = ctrl.lib.mflash_u_read_selected_prefill(
                            ctrl.eng, int(r_slots_np[b]), 9, bids_np.ctypes.data, n_full, g_bf.data_ptr(), st_raw
                        )
                        assert rc == 0, f"read_selected_prefill failed rc={rc}"
                        torch.cuda.synchronize()
                        gt_k.append(g_bf[:, :, 0].reshape(n_full, 4, 512).cpu())
                        gt_v.append(g_bf[:, :, 1].reshape(n_full, 4, 512).cpu())
                        del g_bf

                    prep_route = ctrl.prepare_decode(r_slots_np)
                    ctrl.reset_stats()
                    active_fork = 0 if (prep_route == ROUTE_HBM_ONLY or (prep_route == ROUTE_DIRECT_UVA and bs <= dmax) or not use_la) else 1
                    assert (bs, active_fork) in ctrl._last_cg_pack, f"Missing cg pack {(bs, active_fork)}"
                    pk_t, pv_t, vc_t, stride_cg, nkh, hd = ctrl._last_cg_pack[(bs, active_fork)]

                    nxt = torch.cat(nxt_list, dim=0)
                    max_dk, max_dv, mismatches, hist_blks_checked = 0.0, 0.0, 0, 0
                    steps_chk = 16
                    for _ in range(steps_chk):
                        nxt, _ = runner.decode(nxt, acc_batch)
                        torch.cuda.synchronize()
                        sl_now = acc_batch.seq_lens[:bs].cpu().tolist()
                        topk_cpu = ctrl.debug_topk_buf[9, :bs].cpu()
                        vc_cpu = vc_t[:bs].cpu().tolist()
                        pk_cpu = pk_t[: bs * stride_cg].view(bs, stride_cg, nkh * hd).cpu()
                        pv_cpu = pv_t[: bs * stride_cg].view(bs, stride_cg, nkh * hd).cpu()
                        for b in range(bs):
                            sl = int(sl_now[b])
                            mh = (sl - 1) // 4
                            ctb = mh if (sl % 4 == 0) else -1
                            tk = topk_cpu[b]
                            is_out = ((tk >= 0) & (tk < mh)) | (tk == ctb)
                            pbids = tk[is_out]
                            nvb = int(pbids.numel())
                            qpos = sl - 1
                            vc_exp = nvb * 4 + max(0, (qpos + 1) - ((qpos + 1) // 4) * 4)
                            if int(vc_cpu[b]) != vc_exp:
                                mismatches += 1
                            hist_mask = (pbids >= 0) & (pbids < n_full)
                            h_idxs = hist_mask.nonzero().flatten()
                            if h_idxs.numel() > 0:
                                bids_h = pbids[h_idxs]
                                exp_k = gt_k[b][bids_h].reshape(-1, 512)
                                exp_v = gt_v[b][bids_h].reshape(-1, 512)
                                tok_offs = (h_idxs.unsqueeze(1) * 4 + torch.arange(4)).reshape(-1)
                                got_k = pk_cpu[b, tok_offs]
                                got_v = pv_cpu[b, tok_offs]
                                dk = float((got_k.float() - exp_k.float()).abs().max().item())
                                dv = float((got_v.float() - exp_v.float()).abs().max().item())
                                max_dk = max(max_dk, dk)
                                max_dv = max(max_dv, dv)
                                if dk > 0.0 or dv > 0.0:
                                    mismatches += 1
                                hist_blks_checked += int(h_idxs.numel())

                    st = ctrl.get_stats(timed_steps=steps_chk)
                    rec = {
                        "dram_gib": vgib, "use_la": use_la, "dmax": dmax, "ctx": ctx, "bs": bs,
                        "active_route": prep_route, "spec_fork": active_fork,
                        "hist_blks_checked": hist_blks_checked, "mismatches": mismatches,
                        "packed_k_max_abs_diff": max_dk, "packed_v_max_abs_diff": max_dv,
                        "timeout_flag": int(st["timeout_flag"]), "stats": st,
                    }
                    cg_results.append(rec)
                    print(f"[parity_cg] {json.dumps(rec)}", flush=True)
                    assert mismatches == 0 and st["timeout_flag"] == 0, f"Parity CG failed: {rec}"
                    runner.clear()
        finally:
            ctrl.destroy()
        return {"cg_parity": cg_results}

    # Shadow vs Pure HBM exact output check (trtllm_out_max_abs_diff == 0.0) across Modes 3/4/5
    results = {"shadow_parity": []}
    from sglang.benchmark.one_batch import _init_process_global_configs, _set_envs_and_config, declare_resolution, load_model
    from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import _resolve_trtllm_sparse_decode
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.server_args import PortArgs, ServerArgs
    from sglang.kernels.ops.attention.fast_topk import fast_topk
    from sglang.kernels.ops.attention.qsa_indexer import qsa_index_q_norm_rope_store

    lib = load_unified_lib(args.so_path)
    adapters = load_adapters(DEFAULT_EXACT_ADAPTERS)
    server_args = ServerArgs(
        model_path=os.environ.get("QWEN4_MODEL_PATH", "/model"),
        trust_remote_code=True, tp_size=1, dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3", qsa_indexer_dtype="fp8_e4m3",
        linear_attn_prefill_backend="flashinfer", linear_attn_decode_backend="flashinfer",
        mamba_ssm_dtype="bfloat16", ple_offload_embedding=True,
        disable_radix_cache=True, disable_cuda_graph=True,
        mem_fraction_static=0.89, max_total_tokens=232000, max_running_requests=8,
        log_level="warning",
    )
    declare_resolution(server_args, "u_parity_shadow")
    server_args.resolve_once()
    _set_envs_and_config(server_args)
    port_args = PortArgs.init_new(server_args)
    publish(server_args, role="scheduler", ranks=SpawnRanks(world_rank=spawn_world_rank(server_args, tp_rank=0, pp_rank=0), gpu_id=0))
    _init_process_global_configs()
    runner, _ = load_model(server_args, port_args, gpu_id=0, tp_rank=0)
    mr = runner.torch_runner
    fb = mr.attn_backend.full_attn_backend
    trtllm_decode = _resolve_trtllm_sparse_decode()

    sh_max_lblk, sh_num_ssd = 60000, 640000
    prezero_ssd_file_safely(args.ssd_path, sh_num_ssd * 4096)
    tail_kv_u8 = torch.zeros((MAX_ACTIVE_SLOTS, 10, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
    pool_kv = mr.token_to_kv_pool
    ks0 = pool_kv.get_qsa_key_state_buffer(QSA_LAYERS[0])
    dummy_ks = torch.zeros((MAX_ACTIVE_SLOTS, ks0.shape[1] * ks0.shape[2]), dtype=ks0.dtype, device="cuda")
    dummy_rp = torch.zeros((MAX_ACTIVE_SLOTS, 3), dtype=torch.int64, device="cuda")
    dummy_cl = torch.arange(MAX_ACTIVE_SLOTS, dtype=torch.int64, device="cuda")
    dummy_qk = torch.zeros((10, MAX_ACTIVE_SLOTS, 640), dtype=torch.bfloat16, device="cuda")
    rope_maps = {lid: mr.model.model.layers[lid].indexer._rope_axis_map(torch.device("cuda")) for lid in QSA_LAYERS}
    qsa_cdtype = pool_kv.qsa_compressed_dtype

    shadow_state = {"eng": None, "active": False, "use_p1": False, "stats": None}

    for target_lid in QSA_LAYERS:
        lay = mr.model.model.layers[target_lid - 3]
        orig_p = lay.ffn_boundary.prepare

        @functools.wraps(orig_p)
        def wrap_sh_p1(hidden_states, forward_batch, _orig=orig_p, _tgt=target_lid, _q_idx=QSA_TO_IDX[target_lid]):
            out = _orig(hidden_states, forward_batch)
            eng = shadow_state["eng"]
            if shadow_state["active"] and shadow_state["use_p1"] and eng is not None and forward_batch.forward_mode.is_decode():
                idx_meta = get_qsa_indexer_metadata(fb, _tgt, forward_batch)
                bs = idx_meta.sequence_lengths.shape[0]
                h_la = out[:bs]
                pos = forward_batch.positions
                pos_v = (pos[:, :bs] if pos.ndim == 2 else pos[:bs]).long()
                lpos = idx_meta.decode_logical_positions
                if lpos is None:
                    lpos = idx_meta.sequence_lengths - 1
                lpos = lpos[:bs]
                pre_cl = torch.div(lpos, 4, rounding_mode="floor").to(torch.int32)
                cc, pt, _, mml = idx_meta.get_decode_mqa_inputs(_tgt)
                imod = mr.model.model.layers[_tgt].indexer
                qhp = ((imod.index_n_heads + 7) // 8) * 8
                qb = imod.index_qk_proj(h_la)[0][:, :512]
                dummy_qk[_q_idx, :bs, :512] = adapters[_tgt](h_la, qb)
                q_pred = qsa_index_q_norm_rope_store(
                    dummy_qk[_q_idx, :bs], pos_v, imod.rotary_emb.cos_sin_cache, rope_maps[_tgt],
                    imod.q_layernorm.weight.data, dummy_cl[:bs], dummy_ks, dummy_rp,
                    imod.index_n_heads, imod.rotary_emb.rotary_dim, imod.q_layernorm.variance_epsilon,
                    imod.rotary_emb.is_neox_style, q_heads_padded=qhp, out_dtype=qsa_cdtype,
                )
                row_reqs = (idx_meta.req_pool_indices[:bs] if idx_meta.req_pool_indices is not None else forward_batch.req_pool_indices[:bs]).to(torch.int32)
                lg = qsa_mqa_decode(q_pred, cc, pt, pre_cl, mml, min_scored_len=imod.block_topk)
                st = torch.cuda.current_stream().cuda_stream
                lib.mflash_u_apply_residency_bias(eng, _q_idx, bs, lg.shape[1], 1, lg.data_ptr(), 0, row_reqs.data_ptr(), pre_cl.data_ptr(), st)
                b512 = fast_topk(lg, pre_cl, topk=imod.block_topk, row_starts=None)
                lib.mflash_u_post_phase1(
                    eng, _q_idx, bs, b512.shape[1], lg.shape[1], b512.data_ptr(), lg.data_ptr(),
                    pre_cl.data_ptr(), row_reqs.data_ptr(), idx_meta.sequence_lengths[:bs].to(torch.int32).data_ptr(), 0, st, 0,
                )
            return out

        lay.ffn_boundary.prepare = wrap_sh_p1

    orig_trtllm = fb._forward_trtllm_sparse

    @functools.wraps(orig_trtllm)
    def shadow_trtllm(q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices, trtllm_decode_fn, new_kv=None, kv_scales=None):
        if not shadow_state["active"] or new_kv is None or not forward_batch.forward_mode.is_decode():
            return orig_trtllm(q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices, trtllm_decode_fn, new_kv=new_kv, kv_scales=kv_scales)

        k_new, v_new, _, _ = new_kv
        k_new_c, v_new_c = k_new.contiguous(), v_new.contiguous()
        out_ref = orig_trtllm(q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices, trtllm_decode_fn, new_kv=new_kv, kv_scales=kv_scales)

        batch, topk = topk_indices.shape
        compress_ratio = fb.compress_ratio
        topk_exp = topk * compress_ratio + compress_ratio - 1
        page = 32
        pages_per_row = (topk_exp + page - 1) // page
        stride = pages_per_row * page
        capacity_rows = fb._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
        num_kv_heads, head_dim = k_buffer.shape[1], k_buffer.shape[2]
        pk_ref, pv_ref = fb._get_fa2_scratch(max(capacity_rows, batch) * stride, num_kv_heads, head_dim, q.dtype, q.device)
        pk_ref_c = pk_ref[: batch * stride].reshape(batch, stride, num_kv_heads, head_dim).clone()
        pv_ref_c = pv_ref[: batch * stride].reshape(batch, stride, num_kv_heads, head_dim).clone()

        row_requests = (metadata.row_req_pool_indices if metadata.row_req_pool_indices is not None else forward_batch.req_pool_indices).to(torch.int32)
        seq_lens = metadata.sequence_lengths.to(torch.int32)
        eng = shadow_state["eng"]
        q_idx = QSA_TO_IDX[layer.layer_id]
        pk_sh, pv_sh = torch.empty_like(pk_ref_c), torch.empty_like(pv_ref_c)
        vc_sh = torch.empty(batch, dtype=torch.int32, device=q.device)
        st = torch.cuda.current_stream().cuda_stream
        lib.mflash_u_post_layer(eng, q_idx, batch, topk, topk_indices.data_ptr(), row_requests.data_ptr(), seq_lens.data_ptr(), st, 0)
        lib.mflash_u_finish_and_pack(
            eng, q_idx, batch, stride, 1 if shadow_state["use_p1"] else 0,
            k_new_c.data_ptr(), v_new_c.data_ptr(), row_requests.data_ptr(), seq_lens.data_ptr(),
            pk_sh.data_ptr(), pv_sh.data_ptr(), vc_sh.data_ptr(), st, 0,
        )
        _, block_tables = fb._get_trtllm_sparse_tables(batch, pages_per_row, page, q.device)
        kc = pk_sh.reshape(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
        vc = pv_sh.reshape(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
        out_sh = trtllm_decode_fn(
            query=q.contiguous(), kv_cache=(kc, vc), workspace_buffer=fb._trtllm_workspace,
            block_tables=block_tables, seq_lens=vc_sh, max_seq_len=stride,
            bmm1_scale=layer.scaling, bmm2_scale=1.0, out_dtype=None, kv_cache_sf=None,
            multi_ctas_kv_counter_buffer=fb._trtllm_counters[(batch, q.shape[1], q.device)],
        ).reshape(q.shape[0], -1)

        sd = shadow_state["stats"]
        sd["layer_steps"] += 1
        dout = float((out_ref.float() - out_sh.float()).abs().max().item())
        sd["max_dout"] = max(sd["max_dout"], dout)
        if dout > 0.0:
            sd["mismatches"] += 1
        return out_ref

    fb._forward_trtllm_sparse = shadow_trtllm

    hbm_pool_u8 = None
    cur_slots = -1
    for label, sh_slots, vgib, fspill, use_la_sh in [
        ("Mode3_resident", 576000, 0.0, 0, False),
        ("Mode4_exact_v0_spill", 160000, 0.0, 1, True),
        ("Mode4_exact_v4_spill", 160000, 4.0, 1, True),
        ("Mode5_gpu_direct_v16", 160000, 16.0, 0, False),
    ]:
        if sh_slots != cur_slots:
            hbm_pool_u8 = None
            torch.cuda.empty_cache()
            hbm_pool_u8 = torch.zeros((sh_slots, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
            cur_slots = sh_slots

        cfg = UnifiedConfig()
        cfg.abi_version = 1
        cfg.profile = PROFILE_EXACT
        cfg.payload_fmt = FMT_FP8_4K
        cfg.index_fmt = IDX_FP8_320B
        cfg.dram_policy = POLICY_MAP[args.policy]
        cfg.num_qsa_layers = 10
        cfg.max_bs = MAX_ACTIVE_SLOTS
        cfg.max_logical_blks = sh_max_lblk
        cfg.hbm_slots_total = sh_slots
        cfg.spec_hbm_slots_per_bank = 16384 if use_la_sh else 0
        cfg.decode_free_per_layer = 16384
        cfg.uva_ctas = 256
        cfg.io_workers = 8
        cfg.dram_budget_bytes = int(round(vgib * (1024.0 ** 3)))
        cfg.nvme_cap_bytes = sh_num_ssd * 4096
        cfg.scales_on_hbm = 1
        cfg.nvme_path = args.ssd_path.encode()

        eng = lib.mflash_u_create(ctypes.byref(cfg), hbm_pool_u8.data_ptr(), tail_kv_u8.data_ptr())
        assert eng, f"shadow create failed for {label}"
        lib.mflash_u_set_runtime_knobs(eng, 0.0, args.spec_bonus, args.k_pre, args.max_spec_ssd, args.max_gap_p1, args.max_gap_p2)
        shadow_state["eng"] = eng
        shadow_state["use_p1"] = use_la_sh

        for ctx, bs in [(65536, 1), (229376, 1)]:
            runner.clear()
            lib.mflash_u_set_idle(eng, 1)
            lib.mflash_u_reset_all(eng)
            tail_kv_u8.zero_()
            shadow_state["active"] = False
            torch.cuda.empty_cache()

            prompts = build_long_prompts(ppl_data + distill_data, bs, ctx)
            nxt_list, acc_batch = [], None
            for r in range(bs):
                nxt_r, _, b_r = chunked_prefill_req(runner, Req, SamplingParams, r, prompts[r], chunk_size=4096, max_new=72)
                nxt_list.append(nxt_r.reshape(1))
                acc_batch = b_r if acc_batch is None else (acc_batch.merge_batch(b_r) or acc_batch)
            torch.cuda.synchronize()

            r_slots_np = acc_batch.req_pool_indices[:bs].cpu().numpy().astype(np.int32)
            n_full, n_rem = ctx // 4, ctx % 4
            st_raw = torch.cuda.current_stream().cuda_stream
            for rs_i in r_slots_np:
                rs_i = int(rs_i)
                tok_locs = mr.req_to_token_pool.req_to_token[rs_i, :ctx].long()
                assert lib.mflash_u_register_request(eng, rs_i, ctx + 512, -1) >= 0
                for q_idx, lid in enumerate(QSA_LAYERS):
                    kb = pool_kv.get_key_buffer(lid)[tok_locs].view(torch.uint8).reshape(ctx, 512)
                    vb = pool_kv.get_value_buffer(lid)[tok_locs].view(torch.uint8).reshape(ctx, 512)
                    if n_full > 0:
                        blks = torch.stack([kb[: n_full * 4].reshape(n_full, 4, 512), vb[: n_full * 4].reshape(n_full, 4, 512)], dim=2).contiguous()
                        assert lib.mflash_u_write_prefill(eng, rs_i, q_idx, 0, n_full, blks.data_ptr(), st_raw) == 0
                    if n_rem > 0:
                        tail_kv_u8[rs_i, q_idx, :n_rem, 0].copy_(kb[n_full * 4 :].reshape(n_rem, 2, 256))
                        tail_kv_u8[rs_i, q_idx, :n_rem, 1].copy_(vb[n_full * 4 :].reshape(n_rem, 2, 256))

            route_sel = lib.mflash_u_prepare_decode(eng, r_slots_np.ctypes.data, bs, 64, fspill)
            lib.mflash_u_reset_stats(eng)
            shadow_state["stats"] = {"layer_steps": 0, "mismatches": 0, "max_dout": 0.0}
            shadow_state["active"] = True
            nxt = torch.cat(nxt_list, dim=0)
            for _ in range(32):
                nxt, _ = runner.decode(nxt, acc_batch)
            torch.cuda.synchronize()
            shadow_state["active"] = False

            st_u = UnifiedStats()
            lib.mflash_u_get_stats(eng, ctypes.byref(st_u))
            sd = shadow_state["stats"]
            rec = {
                "variant": label, "ctx": ctx, "bs": bs, "active_route": int(route_sel),
                "layer_steps_checked": sd["layer_steps"], "mismatches": sd["mismatches"],
                "trtllm_out_max_abs_diff": sd["max_dout"], "timeout_flag": int(st_u.timeout_flag),
            }
            results["shadow_parity"].append(rec)
            print(f"[parity_shadow] {json.dumps(rec)}", flush=True)
            assert sd["mismatches"] == 0 and sd["max_dout"] == 0.0 and st_u.timeout_flag == 0, f"Shadow parity failed: {rec}"
            runner.clear()

        shadow_state["eng"] = None
        lib.mflash_u_destroy(eng)

    return results


def run_approx_niah_sanity(args, ppl_data, distill_data):
    """Run 128K & 256K 8-task NIAH sanity check for approx-int4 / approx-fp8."""
    runner, tokenizer, ctrl, Req, SamplingParams = init_sglang_runner(
        max_total_tokens=270336,
        max_reqs=4,
        bs_capture=[1],
        tag=f"u_niah_{args.profile}",
        so_path=args.so_path,
        ctrl_kwargs={
            "profile_name": args.profile,
            "policy_name": args.policy,
            "ssd_path": args.ssd_path,
            "max_logical_blks": 70000,
            "hbm_slots": 220000 if args.dram_gib > 1.0 else 40000,
            "dram_gib": args.dram_gib,
            "pool4x": args.pool4x,
            "max_ctx_tokens": 262144,
            "residency_bias": args.residency_bias,
            "max_gap_p1": args.max_gap_p1,
            "max_gap_p2": args.max_gap_p2,
        },
    )
    try:
        corpus = build_long_prompts(ppl_data + distill_data, 1, 300000)[0]
        rng = random.Random(20261212)
        depths = [0.15, 0.38, 0.62, 0.85]
        details = []
        for ctx_len in (131072, 262144):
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
                ctrl.prepare_decode(batch.req_pool_indices[:1].cpu().numpy().astype(np.int32))
                ctrl.reset_stats()
                gen = [int(nxt[0].item())]
                for _ in range(11):
                    nxt, _ = runner.decode(nxt, batch)
                    gen.append(int(nxt[0].item()))
                pred = tokenizer.decode(gen).strip()
                ok = bool(code in pred)
                st = ctrl.get_stats(timed_steps=11)
                details.append({
                    "ctx_len": ctx_len, "depth": d, "target": code, "ok": ok,
                    "pred": pred[:40], "active_route": st["active_route"], "timeout_flag": st["timeout_flag"],
                })
                print(f"[NIAH {args.profile} ctx={ctx_len} d={d}] ok={ok} target={code} pred={pred[:24]!r} route={st['active_route']} to={st['timeout_flag']}", flush=True)
                ctrl.set_idle(True)
        passed = sum(1 for x in details if x["ok"])
        return {
            "profile": args.profile,
            "dram_gib": args.dram_gib,
            "cnt": f"{passed}/{len(details)}",
            "overall_pct": round(100.0 * passed / len(details), 2),
            "timeout_failures": sum(1 for x in details if x["timeout_flag"] != 0),
            "details": details,
        }
    finally:
        ctrl.destroy()


def main():
    parser = argparse.ArgumentParser(description="Unified MFlashKV / TriFlashKV Benchmark & Parity Runner")
    parser.add_argument("--profile", choices=["exact", "approx-fp8", "approx-int4"], required=True)
    parser.add_argument("--dram-gib", type=float, default=0.0)
    parser.add_argument("--policy", choices=["clock", "lru", "s3fifo"], default="clock")
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--ctx-list", type=str, default="", help="Optional comma-separated ctx sweep for single-process reuse")
    parser.add_argument("--bs-list", type=str, default="", help="Optional comma-separated bs sweep for single-process reuse")
    parser.add_argument("--pool4x", action="store_true", help="Enable IDX_POOL4_FP4_45B for >2M active context in approx-int4")
    parser.add_argument("--parity-check", action="store_true", help="Run numerical parity (exact) or NIAH sanity (approx)")
    parser.add_argument("--parity-mode", choices=["cg", "shadow"], default="cg", help="Exact parity submode (one SGLang load per process)")
    parser.add_argument("--so-path", type=str, default=DEFAULT_SO)
    parser.add_argument("--ssd-path", type=str, default="/nvme_tmp/unified_bench.bin")
    parser.add_argument("--hbm-slots", type=int, default=624640)
    parser.add_argument("--spec-hbm-slots", type=int, default=-1)
    parser.add_argument("--residency-bias", type=float, default=0.35)
    parser.add_argument("--spec-bonus", type=float, default=0.35)
    parser.add_argument("--k-pre", type=int, default=256)
    parser.add_argument("--max-spec-ssd", type=int, default=1536)
    parser.add_argument("--max-gap-p1", type=int, default=0)
    parser.add_argument("--max-gap-p2", type=int, default=1)
    parser.add_argument("--force-spill", type=int, default=0)
    parser.add_argument("--mode5-direct-max-bs", type=int, default=104)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--json-section", type=str, default="")
    parser.add_argument("--cell-key", type=str, default="")
    parser.add_argument("--record-oom", action="store_true")
    parser.add_argument("--gate-lock", type=str, default="")
    parser.add_argument("--active-decoder-flag", type=str, default="")
    parser.add_argument("--prefill-lock", type=str, default="")
    parser.add_argument("--use-exact-la", action="store_true", help="Force L-3 lookahead in exact even when dram-gib > 4")
    parser.add_argument("--no-auto-spec-knobs", action="store_true", help="Exact: keep --spec-bonus/--k-pre/--max-spec-ssd for all bs (disable bs<=8 v10 switch)")
    args = parser.parse_args()

    with open("/work/cache/eval_data/eval_ppl.json") as f:
        ppl_data = json.load(f)
    with open("/work/cache/eval_data/train_distill.json") as f:
        distill_data = json.load(f)

    if args.parity_check:
        if args.profile == "exact":
            res = run_exact_parity_gate(args, ppl_data, distill_data)
            pkey = f"parity_exact_{args.parity_mode}_v{int(args.dram_gib)}_la{int(args.dram_gib <= 4.0 or args.use_exact_la)}"
        else:
            res = run_approx_niah_sanity(args, ppl_data, distill_data)
            pkey = f"parity_{args.profile}_v{int(args.dram_gib)}"
        if args.out_json:
            save_json_entry(args.out_json, args.json_section, pkey, res)
        return

    ctxs = [int(x) for x in args.ctx_list.split(",") if x.strip()] if args.ctx_list else [int(args.ctx)]
    bss = [int(x) for x in args.bs_list.split(",") if x.strip()] if args.bs_list else [int(args.bs)]
    max_ctx = max(ctxs)
    max_bs = max(bss)

    needed = max_bs * (max_ctx + 256)
    max_toks = needed + max_bs * 256 + 8192
    max_lblk = max_bs * ((max_ctx + 512 + 3) // 4 + 64) + 512
    if args.profile == "approx-int4":
        max_lblk = (max_lblk + 1) & ~1
    max_reqs = max(max_bs + 2, 4)

    use_la_exact = bool(args.dram_gib <= 4.0 or args.use_exact_la)
    bs_capture = sorted(set([1] + bss))

    ctrl = None
    exit_code = 1
    try:
        runner, _, ctrl, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks,
            max_reqs=max_reqs,
            bs_capture=bs_capture,
            tag=f"u_{args.profile}_{max_ctx}x{max_bs}_h{args.hbm_slots}",
            so_path=args.so_path,
            context_length=(max_ctx + 1024) if args.pool4x else None,
            ctrl_kwargs={
                "profile_name": args.profile,
                "policy_name": args.policy,
                "ssd_path": args.ssd_path,
                "max_logical_blks": max_lblk,
                "hbm_slots": int(args.hbm_slots),
                "dram_gib": float(args.dram_gib),
                "pool4x": bool(args.pool4x),
                "max_ctx_tokens": max_ctx,
                "residency_bias": float(args.residency_bias),
                "spec_bonus": float(args.spec_bonus),
                "k_pre": int(args.k_pre),
                "max_spec_ssd": int(args.max_spec_ssd),
                "max_gap_p1": int(args.max_gap_p1),
                "max_gap_p2": int(args.max_gap_p2),
                "force_spill": int(args.force_spill),
                "mode5_direct_max_bs": int(args.mode5_direct_max_bs),
                "spec_hbm_slots_per_bank": int(args.spec_hbm_slots),
                "use_lookahead": use_la_exact if args.profile == "exact" else True,
                "dual_graph_max_bs": 7 if (args.profile == "exact" and use_la_exact) else 0,
            },
        )
        if args.no_auto_spec_knobs:
            ctrl.auto_spec_knobs = False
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
                if args.out_json:
                    save_json_entry(args.out_json, args.json_section, key, rec)
                st = rec["stats"]
                print(
                    f"[{args.profile} {key} d={args.dram_gib}G p4x={int(args.pool4x)}] "
                    f"tot={rec['total_tps']:.1f} single={rec['single_user_tps']:.1f} p50={rec['step_p50_ms']:.2f}ms "
                    f"route={rec['active_route']} hit={st['hit_rate']*100:.1f}% mb={st['mb_per_step']:.2f} "
                    f"vram={rec['vram_used_mib']}MiB to={st['timeout_flag']}",
                    flush=True,
                )
                assert st["timeout_flag"] == 0, f"timeout_flag != 0 in {key}"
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
                "pool4x": bool(args.pool4x),
                "profile": args.profile,
                "policy": args.policy,
                "status": "CUDA_OOM" if is_oom else f"ERROR:{type(exc).__name__}",
                "error": f"{type(exc).__name__}: {exc}",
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
