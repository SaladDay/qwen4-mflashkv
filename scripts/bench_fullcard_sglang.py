#!/usr/bin/env python3
"""Fixed-batch SGLang replay for Qwen4.

With --matrix, offload_native moves QSA selection ahead by --early-index layers.
The controls predict at L−3 (offload_m3_v2), reuse the last query (offload_prev)
or wait for QSA (offload_m0_v2). Local runs overwrite
the active Shared NVMe target. HBM runs do not open a storage link.
"""
import argparse
import atexit
from contextlib import nullcontext
import ctypes
import functools
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from array import array
from collections import defaultdict

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
QSA_TO_IDX = {lid: i for i, lid in enumerate(QSA_LAYERS)}
NVME_DIR = os.environ.get("MFLASHKV_NVME_DIR", "/tmp")
SSD_PATH = os.environ.get("MFLASHKV_SSD_FILE", os.path.join(NVME_DIR, "qwen4_fullcard_14g.bin")).encode("utf-8")
NUM_SSD_BLOCKS = 3670016  # 14.0 GiB of 4 KiB blocks
LOCAL_SSD_BLOCKS = 10 * 393216  # Local binaries before mflash_cg_local_blocks
MAX_ACTIVE_SLOTS = 132  # Local request indices start at 1. Legacy graphs stay at <=64.
FULL_PREFIX_LIMIT = 131072
DECODE_RESERVE = 32
GRAPH_BS_LIST = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64]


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


@triton.jit
def _adapter_add_store(q, ld, up, out, q_stride: tl.constexpr, out_stride: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    base = tl.load(q + row * q_stride + col)
    linear = tl.load(ld + row * 1024 + col)
    delta = tl.load(up + row * 512 + col)
    # Match the eager path's intermediate BF16 rounding.
    partial = (base.to(tl.float32) + linear.to(tl.float32)).to(tl.bfloat16)
    tl.store(out + row * out_stride + col, partial.to(tl.float32) + delta.to(tl.float32))


class LookaheadQueryAdapter(nn.Module):
    def __init__(self, hidden_size=2048, q_dim=512, rank=512):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.lin = nn.Linear(hidden_size, q_dim, bias=False)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, q_dim, bias=False)
        self.lin_down_w = None

    def store(self, h_la, indexer, qk_buf):
        q_base = indexer.index_qk_proj(h_la)[0][:, :512]
        hn = F.rms_norm(h_la, (h_la.shape[-1],), self.norm.weight, 1e-6)
        ld = F.linear(hn, self.lin_down_w)
        up = F.linear(F.silu(ld[:, 512:]), self.up.weight)
        _adapter_add_store[(h_la.shape[0],)](
            q_base, ld, up, qk_buf, q_base.stride(0), qk_buf.stride(0)
        )


def load_adapters(path):
    if path.startswith("native:"):
        from lookahead import NativeQuery
        return {i: NativeQuery(path[7:]) for i in QSA_LAYERS}
    if path.endswith(".safetensors"):
        from lookahead import load_heads
        return load_heads(path, QSA_LAYERS)
    ckpt = torch.load(path, map_location="cuda", weights_only=True)
    if {int(k) for k in ckpt} != set(QSA_LAYERS):
        raise ValueError("Lookahead requires an adapter for every QSA layer")
    out = {}
    for k, sd in ckpt.items():
        lid = int(k)
        m = LookaheadQueryAdapter().cuda()
        m.load_state_dict(sd)
        m = m.to(torch.bfloat16).eval()
        m.lin_down_w = torch.cat([m.lin.weight.data, m.down.weight.data], dim=0).contiguous()
        out[lid] = m
    return out


def load_mflash_cg_lib():
    lib_path = os.environ.get("MFLASHKV_LIB_PATH", os.path.join(REPO_ROOT, "build", "libmflashkv_qwen4.so"))
    lib = ctypes.CDLL(lib_path)
    lib.mflash_cg_set_fp8_lut.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_create.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int
    ]
    lib.mflash_cg_create.restype = ctypes.c_void_p
    lib.mflash_cg_destroy.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "mflash_cg_error"):
        lib.mflash_cg_error.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_set_mode.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.mflash_cg_set_residency_bonus.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.mflash_cg_reset_all.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_reset_stats.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_get_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.mflash_cg_drain_flushes.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_register_request.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32
    ]
    lib.mflash_cg_prepare_decode.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.mflash_cg_prepare_decode.restype = ctypes.c_int
    if hasattr(lib, "mflash_cg_uses_local"):
        p, i = ctypes.c_void_p, ctypes.c_int
        lib.mflash_cg_load_warm.argtypes = [p, p, i, i, p]
        lib.mflash_cg_load_warm.restype = i
        lib.mflash_cg_score_resident.argtypes = [p, i, i, i, p, p, p, i, i, i, p, p, p, p]
        lib.mflash_cg_score_resident.restype = None
        lib.mflash_cg_mask_cold.argtypes = [p, i, i, i, p, p, p, p]
        lib.mflash_cg_mask_cold.restype = None
        lib.mflash_cg_finish_selected_qsa.argtypes = [p, i, i, i, p, p, p, p, p, p, p, p]
        lib.mflash_cg_finish_selected_qsa.restype = None
        lib.mflash_cg_wait_writeback.argtypes = [p, p]
        lib.mflash_cg_wait_writeback.restype = None
    lib.mflash_cg_write_prefill_blocks.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.mflash_cg_write_prefill_blocks.restype = ctypes.c_int
    lib.mflash_cg_read_prefill_blocks.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p,
    ]
    lib.mflash_cg_read_prefill_blocks.restype = ctypes.c_int
    lib.mflash_cg_read_selected_prefill_blocks.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
    ]
    lib.mflash_cg_read_selected_prefill_blocks.restype = ctypes.c_int
    lib.mflash_cg_apply_residency_bonus.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float, ctypes.c_uint64,
    ]
    lib.mflash_cg_post_prefetch.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.mflash_cg_finish_and_pack.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lut_u16 = (
        torch.arange(256, dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .to(torch.bfloat16)
        .view(torch.uint16)
        .numpy()
    )
    # Local builds with configurable page counts report initialization errors.
    lib.mflash_cg_set_fp8_lut.restype = ctypes.c_int if hasattr(lib, "mflash_cg_local_blocks") else None
    if lib.mflash_cg_set_fp8_lut(np.ascontiguousarray(lut_u16, dtype=np.uint16).ctypes.data):
        raise RuntimeError("Failed to initialize the GPU FP8 conversion table")
    return lib


def page_store_metadata(ctrl):
    # The test library exposes the same Local API but serves pages from mapped RAM.
    if ctrl is not None and hasattr(ctrl.lib, "mflash_cg_test_pages"):
        return {"transport": "mapped_host"}
    return {}


def local_blocks(lib):
    return getattr(lib, "mflash_cg_local_blocks", lambda: LOCAL_SSD_BLOCKS)()


def max_batch(lib):
    return getattr(lib, "mflash_cg_local_max_batch", lambda: 64)()


def check_local_batch(lib, hbm_slots, batch, context, outputs):
    """Check the disk reservation and the simultaneous working set before raw I/O."""
    if not hasattr(lib, "mflash_cg_uses_local") or not 0 < batch <= max_batch(lib):
        raise ValueError("Expected the Local target with enough request slots")
    # Registration reserves at least 512 output tokens plus 64 pages per request.
    per_request = (context + 3) // 4 + max(128, (outputs + 3) // 4) + 64
    if batch * per_request > local_blocks(lib) // len(QSA_LAYERS):
        raise ValueError("Batch exceeds the Local KV address space")
    if hbm_slots // len(QSA_LAYERS) < batch * 513:
        raise ValueError("Insufficient GPU slots for the selected pages and tails")


def create_engine(lib, path, num_blocks, hbm_pool, tail_kv, use_lookahead, extra_pages=0):
    if hasattr(lib, "mflash_cg_uses_local"):
        num_blocks = local_blocks(lib) + extra_pages
    elif os.path.exists(path) and not os.path.isfile(path):
        raise ValueError("io_uring requires a regular scratch file")
    eng = lib.mflash_cg_create(
        path, num_blocks, hbm_pool.data_ptr(), len(hbm_pool), tail_kv.data_ptr(), int(use_lookahead)
    )
    if not eng:
        raise RuntimeError("mflash_cg_create failed")
    return eng


def check_engine(lib, eng):
    if hasattr(lib, "mflash_cg_error"):
        rc = lib.mflash_cg_error(eng)
        if rc:
            raise RuntimeError(f"MFlashKV local I/O failed with error {rc}")


def alloc_aligned_u8(n_bytes: int):
    raw = np.empty(n_bytes + 4096, dtype=np.uint8)
    off = (4096 - (raw.ctypes.data % 4096)) % 4096
    return raw, raw[off : off + n_bytes]


class MFlashCGController:
    writeback_for_replay = False

    def __init__(self, model_runner, lib, hbm_slots: int, use_lookahead: bool, adapters: dict,
                 residency_bonus: float = 0.0, use_bonus_hook: bool = False, ssd_ngram: bool = False,
                 layer_prefill: bool = False, shared_reads: bool = False):
        self.model_runner = model_runner
        self.lib = lib
        self.early = getattr(model_runner, "early_index", None)
        self.local = hasattr(lib, "mflash_cg_uses_local")
        if (self.early or layer_prefill or shared_reads) and not self.local:
            raise ValueError("Early indexing, layer prefill and shared reads require the Local backend")
        if shared_reads and not (adapters and use_lookahead and residency_bonus > 0):
            raise ValueError("Shared reads require L−3 prefetch and a positive residency bonus")
        self.layer_prefill = layer_prefill
        self.stream_prefill = bool(self.early or layer_prefill)
        slots = max_batch(lib) + 4
        self.hbm_slots = int(hbm_slots)
        self.use_lookahead = bool(use_lookahead)
        self.adapters = adapters or {}
        self.last_query = None
        self.index_stream = None
        if self.local and self.adapters:
            self.index_stream = torch.cuda.Stream()
            self.index_input = torch.empty((slots, 2048), dtype=torch.bfloat16, device="cuda")
        self.residency_bonus = float(residency_bonus)
        self.use_bonus_hook = bool(use_bonus_hook or self.residency_bonus > 0.0)
        self.offload_active = True

        self.layers = model_runner.model.model.layers
        self.full_backend = model_runner.attn_backend.full_attn_backend

        # One allocation lets direct QSA address historical and tail pages with one table.
        self.all_pages = torch.zeros(
            (self.hbm_slots + slots * 10, 4, 2, 2, 256), dtype=torch.uint8, device="cuda"
        )
        self.hbm_pool_u8 = self.all_pages[:self.hbm_slots]
        self.tail_kv = self.all_pages[self.hbm_slots:].view(slots, 10, 4, 2, 2, 256)
        self.window = None
        if self.local:
            from page_window import PageWindow, StreamingWindow
            self.window = StreamingWindow(self) if self.stream_prefill else PageWindow(self)
            from flashinfer.sparse import qsa_sparse_paged_attention
            self.sparse_qsa = qsa_sparse_paged_attention
            self.k_view, self.v_view = self.all_pages.view(torch.float8_e4m3fn).unbind(2)
            self.page_table = torch.empty((slots, 513), dtype=torch.int32, device="cuda")
            self.selection = torch.empty((slots, 2053), dtype=torch.int32, device="cuda")
            self.row_ids = torch.arange(slots, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        extra = self.layers[1].ple.ple_embedding.ngram_embedding.weight.nbytes // 4096 if ssd_ngram else 0
        self.eng = create_engine(lib, SSD_PATH, NUM_SSD_BLOCKS, self.hbm_pool_u8, self.tail_kv, use_lookahead, extra)
        atexit.register(self.close)
        if ssd_ngram:
            from ssd_embedding import setup
            setup(self, os.environ["QWEN4_MODEL_PATH"])
        self.request_reserve = 512
        self.next_expected_tokens = 16384
        self.force_spill = 0
        self.active_mode = 0
        # Mode 0 during CUDA graph capture
        lib.mflash_cg_set_mode(self.eng, 0)
        lib.mflash_cg_set_residency_bonus(self.eng, ctypes.c_float(self.residency_bonus))
        if shared_reads:
            lib.mflash_cg_enable_shared_reads.argtypes = [ctypes.c_void_p]
            lib.mflash_cg_enable_shared_reads.restype = None
            lib.mflash_cg_enable_shared_reads(self.eng)

        # Fixed addresses for graph replay. Matrix batches keep the same rows
        # from prefill through the last decode step.
        self.next_ids = None
        if self.adapters:
            pool = model_runner.token_to_kv_pool
            ks0 = pool.get_qsa_key_state_buffer(QSA_LAYERS[0])
            self.dummy_key_state = ks0.new_zeros((slots, ks0.shape[1] * ks0.shape[2]))
            self.dummy_rope_pos = torch.zeros((slots, 3), dtype=torch.int64, device="cuda")
            self.dummy_cache_loc = torch.arange(slots, dtype=torch.int64, device="cuda")
            self.dummy_qk_buf = torch.zeros((10, slots, 640), dtype=torch.bfloat16, device="cuda")
            self.dummy_topk = torch.full((slots, 512), -1, dtype=torch.int32, device="cuda")
            self.qsa_comp_dtype = pool.qsa_compressed_dtype
            if self.local and not isinstance(self.adapters[QSA_LAYERS[0]], LookaheadQueryAdapter):
                # Fixed-batch graphs keep rows in request order until reset.
                self.last_query = torch.zeros((10, slots, 4, 128), device="cuda", dtype=self.qsa_comp_dtype)
            self.rope_axis_maps = {
                lid: self.layers[lid].indexer._rope_axis_map(torch.device("cuda")) for lid in QSA_LAYERS
            }
        elif self.use_lookahead and not self.early:
            self.initial_ids = torch.arange(512, dtype=torch.int32, device="cuda")
            self.next_ids = self.initial_ids.expand(len(QSA_LAYERS), slots, -1).clone()

        # Prefill / chunked-prefill state
        self.global_req_epoch = 0
        self.slot_to_greq = {}
        self._host_raw = None
        self._host_aligned = None
        self._chunk_gpu_k = None
        self._chunk_gpu_v = None
        self.warm_ids = None
        self.preload = "warm" if self.local else "position"

        self._install_hooks()

    def _ensure_host_buf(self, n_bytes: int):
        if self._host_aligned is None or self._host_aligned.nbytes < n_bytes:
            self._host_raw, self._host_aligned = alloc_aligned_u8(n_bytes)
        return self._host_aligned[:n_bytes]

    def ensure_chunk_scratch(self, total_tokens: int):
        if self._chunk_gpu_k is None or self._chunk_gpu_k.shape[0] < total_tokens:
            self._chunk_gpu_k = None
            self._chunk_gpu_v = None
            torch.cuda.empty_cache()
            self._chunk_gpu_k = torch.empty((total_tokens, 2, 256), dtype=torch.bfloat16, device="cuda")
            self._chunk_gpu_v = torch.empty((total_tokens, 2, 256), dtype=torch.bfloat16, device="cuda")
        return self._chunk_gpu_k[:total_tokens], self._chunk_gpu_v[:total_tokens]

    def close(self):
        atexit.unregister(self.close)
        self.lib.mflash_cg_destroy(self.eng)

    def release_chunk_scratch(self):
        self._chunk_gpu_k = None
        self._chunk_gpu_v = None
        torch.cuda.empty_cache()

    def reset_for_new_workload(self):
        self.lib.mflash_cg_reset_all(self.eng)
        check_engine(self.lib, self.eng)
        self.warm_ids = None
        self.tail_kv.zero_()
        if self.last_query is not None:
            self.last_query.zero_()
        if self.next_ids is not None:
            self.next_ids.copy_(self.initial_ids)
        self.slot_to_greq.clear()

    def set_runtime_mode(self):
        self.lib.mflash_cg_set_mode(self.eng, 2 if self.use_lookahead else 1)

    def set_residency_bonus(self, bonus: float):
        self.residency_bonus = float(bonus)
        self.lib.mflash_cg_set_residency_bonus(self.eng, ctypes.c_float(self.residency_bonus))

    def reset_stats(self):
        self.lib.mflash_cg_reset_stats(self.eng)

    def begin_sweep(self, bs, seq_len, reserve):
        self.next_expected_tokens = seq_len
        self.request_reserve = max(512, 4 * reserve)
        if self.window:
            self.window.hits = self.window.reads = 0
            self.seed_pages = None
        if self.preload != "warm" or not self.window:
            return
        blocks = seq_len // 4
        slots = self.hbm_slots // len(QSA_LAYERS)
        if not self.force_spill and (blocks + reserve) * bs <= slots:
            return
        quota = min(blocks, (slots - 64) // bs)
        self.warm_ids = torch.empty((len(QSA_LAYERS), bs, quota), dtype=torch.int32, device="cuda")

    def select_warm(self, layer, topk):
        # Each complete block expands to four token indices. Ignore the visible
        # tail of each query, which was not chosen by the indexer.
        n = self.next_expected_tokens // 4
        ids = self.warm_ids[layer, self.warm_row]
        bids = topk[-512:, ::4] >> 2
        if self.next_ids is not None and n >= 512:
            self.next_ids[layer, self.warm_row].copy_(bids[-1, :512])
        pos = torch.arange(len(bids), device=bids.device, dtype=torch.int32)[:, None]
        full = (self.next_expected_tokens - len(bids) + pos + 1) // 4
        index = torch.where(bids < full, bids + 1, 0).long()
        last = torch.full((n + 1,), -1, device=bids.device, dtype=torch.int32)
        last.scatter_reduce_(0, index.flatten(), pos.expand_as(bids).flatten(), "amax")
        # Break ties by lower block ID. Seed PureLRU from oldest to newest.
        priority = last[1:] * n + torch.arange(n - 1, -1, -1, device=bids.device, dtype=torch.int32)
        # A short request may fit entirely in its share of a ragged batch.
        if n < len(ids):
            ids[n:].fill_(-1)
            ids = ids[:n]
        scores, blocks = priority.topk(len(ids))
        ids.copy_(torch.where(scores >= 0, blocks, -1).flip(0))

    def prepare_decode(self, req_slots_np, reserve_decode_blks=DECODE_RESERVE):
        arr = np.ascontiguousarray(req_slots_np, dtype=np.int32)
        if self.warm_ids is not None:
            bids = self.warm_ids.transpose(1, 2).contiguous().cpu().numpy()
            self.seed_pages = int(np.count_nonzero(bids >= 0))
            self.active_mode = self.lib.mflash_cg_load_warm(
                self.eng, arr.ctypes.data, len(arr), bids.shape[1], bids.ctypes.data,
            )
            self.warm_ids = None
        else:
            self.active_mode = self.lib.mflash_cg_prepare_decode(
                self.eng, arr.ctypes.data, len(arr), reserve_decode_blks,
                int(self.force_spill or self.writeback_for_replay),
            )
        if self.active_mode < 0:
            raise RuntimeError(f"mflash_cg_prepare_decode failed with error {self.active_mode}")
        return self.active_mode

    def get_stats(self):
        u64 = np.zeros(8, dtype=np.uint64)
        f64 = np.zeros(3, dtype=np.float64)
        self.lib.mflash_cg_get_stats(self.eng, u64.ctypes.data, f64.ctypes.data)
        lookups, hits, misses, evictions, flushes, wait_ns, flags, extra = [int(x) for x in u64]
        check_engine(self.lib, self.eng)
        timeout_flag = (flags >> 32) & 0xFFFFFFFF
        fixed_buf = flags & 0xFFFFFFFF
        mode_now = (extra >> 32) & 0xFFFFFFFF
        spans = extra & 0xFFFFFFFF
        return {
            "lookups": lookups,
            "hits": hits,
            "misses": misses,
            "hit_rate": 1.0 if (mode_now == 3 or lookups == 0) else (hits / lookups),
            "evictions": evictions,
            "flushes": flushes,
            "gpu_wait_ms": wait_ns / 1e6,
            "bg_lru_ms": float(f64[0]) / 1e3,
            "bg_uring_ms": float(f64[1]) / 1e3,
            "bg_flush_ms": float(f64[2]) / 1e3,
            "timeout_flag": timeout_flag,
            "fixed_buf": fixed_buf,
            "mode": mode_now,
            "spans": spans,
        }

    def score_resident(self, layer, query, keys, table, lengths, rows, width):
        batch = query.shape[0]
        if (query.shape != (batch, 8, 128) or keys.shape[2:] != (1, 128)
                or query.dtype != torch.float8_e4m3fn or keys.dtype != query.dtype
                or table.shape[0] != batch or table.shape[1] * keys.shape[1] < width
                or lengths.numel() != batch or rows.numel() != batch or not keys.is_contiguous()):
            raise ValueError(f"Unexpected FP8 QSA layout: {query.shape}, {keys.shape}, {table.shape}, {width}")
        query = query.contiguous()
        table = table.int().contiguous()
        rows = rows.contiguous()
        logits = torch.empty((batch, width), device=query.device, dtype=torch.float32)
        self.lib.mflash_cg_score_resident(
            self.eng, layer, batch, width, query.data_ptr(), keys.data_ptr(), table.data_ptr(),
            table.shape[1], keys.shape[1], keys.shape[0], lengths.data_ptr(), rows.data_ptr(),
            logits.data_ptr(), torch.cuda.current_stream().cuda_stream,
        )
        return logits

    def _install_hooks(self):
        ctrl = self
        from sglang.kernels.ops.attention.fast_topk import fast_topk
        from sglang.kernels.ops.attention.qsa_indexer import qsa_index_q_norm_rope_store
        from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata
        from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode
        from sglang.srt.layers.attention.qsa.sparse_attn import (
            sparse_gqa_fwd_interface_triton,
            sparse_gqa_fwd_interface_triton_ck,
        )

        def select_blocks(idx_mod, q_idx, q_for_score, comp_cache, page_table, pre_comp_lens,
                          max_model_len, lpos, seq_lens, row_reqs, *, resident_only=False):
            if not resident_only and not ctrl.use_bonus_hook:
                return idx_mod.select_decode_tokens(
                    q_for_score, comp_cache, page_table, pre_comp_lens, max_model_len,
                    lpos, seq_lens, defer_expansion=True,
                )
            pre_i32 = pre_comp_lens.int().contiguous()
            if resident_only and ctrl.next_ids is None:
                logits = ctrl.score_resident(q_idx, q_for_score, comp_cache, page_table, pre_i32,
                                             row_reqs, max_model_len)
                return fast_topk(logits, pre_i32, topk=idx_mod.block_topk, row_starts=None)
            logits = qsa_mqa_decode(
                q_for_score,
                comp_cache,
                page_table,
                pre_comp_lens,
                max_model_len,
                min_scored_len=idx_mod.block_topk,
            )
            args = (ctrl.eng, q_idx, q_for_score.shape[0], logits.shape[1],
                    logits.data_ptr(), pre_i32.data_ptr(), row_reqs.data_ptr())
            stream = torch.cuda.current_stream().cuda_stream
            if ctrl.use_bonus_hook and (not resident_only or ctrl.next_ids is not None):
                ctrl.lib.mflash_cg_apply_residency_bonus(*args, ctypes.c_float(ctrl.residency_bonus), stream)
            if ctrl.next_ids is not None:
                # Save the unmasked choice before restricting this step to the
                # current directory. All surviving logits share the same bonus.
                nxt = fast_topk(logits, pre_i32, topk=idx_mod.block_topk, row_starts=None)
                ctrl.next_ids[q_idx, :len(nxt)].copy_(nxt)
            if resident_only:
                ctrl.lib.mflash_cg_mask_cold(*args, stream)

            return fast_topk(logits, pre_i32, topk=idx_mod.block_topk, row_starts=None)

        def join_writeback(layer, args, kwargs, output):
            # Join after the FFN, before the next lookahead reuses the I/O batch.
            if ctrl.offload_active and kwargs["forward_batch"].forward_mode.is_decode():
                ctrl.lib.mflash_cg_wait_writeback(ctrl.eng, torch.cuda.current_stream().cuda_stream)

        def post_early(ids, batch, *, lid, q_idx):
            meta = get_qsa_indexer_metadata(ctrl.full_backend, lid, batch)
            lengths = meta.sequence_lengths.to(torch.int32)
            req = meta.req_pool_indices if meta.req_pool_indices is not None else batch.req_pool_indices
            req = req.to(torch.int32)
            if ids.shape != (len(lengths), 512) or not ids.is_contiguous() or ids.dtype != torch.int32:
                raise ValueError("Expected 512 unexpanded QSA page IDs per request")
            ctrl.lib.mflash_cg_post_prefetch(
                ctrl.eng, q_idx, 2, len(lengths), 512, ids.data_ptr(),
                req.data_ptr(), lengths.data_ptr(), torch.cuda.current_stream().cuda_stream,
            )

        def prefetch_previous(layer, args, kwargs, *, lid, q_idx):
            batch = kwargs["forward_batch"]
            if not ctrl.offload_active or not batch.forward_mode.is_decode():
                return
            meta = get_qsa_indexer_metadata(ctrl.full_backend, lid, batch)
            lengths = meta.sequence_lengths.to(torch.int32)
            req = meta.req_pool_indices if meta.req_pool_indices is not None else batch.req_pool_indices
            req = req.to(torch.int32)
            ctrl.lib.mflash_cg_post_prefetch(
                ctrl.eng, q_idx, 2, len(lengths), 512, ctrl.next_ids[q_idx].data_ptr(),
                req.data_ptr(), lengths.data_ptr(), torch.cuda.current_stream().cuda_stream,
            )

        # L-3 plans transfers. L selects pages with the current query.
        for lid, layer in enumerate(self.layers):
            if ctrl.adapters:
                target_lid = lid + 3
                if target_lid in QSA_TO_IDX and target_lid in ctrl.adapters:
                    orig_ffn_prep = layer.ffn_boundary.prepare
                    residual_tap = getattr(ctrl.adapters[target_lid], "tap", None) == "residual"
                    if residual_tap:
                        # Reuse the target mixer at L−3. Never call it twice during prefill.
                        mix = layer.mlp_hyper_connection.mix

                        def read(residual, *args, _mix=mix, _target=self.layers[target_lid], **kw):
                            if ctrl.read_early:
                                ctrl.early_input = _target.attn_hyper_connection.mix(residual)[0]
                            return _mix(residual, *args, **kw)

                        layer.mlp_hyper_connection.mix = read

                    @functools.wraps(orig_ffn_prep)
                    def wrap_ffn_prep(
                        hidden_states, forward_batch,
                        _orig=orig_ffn_prep, _tgt=target_lid, _q_idx=QSA_TO_IDX[target_lid], _res=residual_tap
                    ):
                        decode = ctrl.offload_active and forward_batch.forward_mode.is_decode()
                        ctrl.read_early = _res and decode
                        out = _orig(hidden_states, forward_batch)
                        if not decode:
                            return out

                        idx_meta = get_qsa_indexer_metadata(ctrl.full_backend, _tgt, forward_batch)
                        bs = idx_meta.sequence_lengths.shape[0]
                        h_la = (ctrl.early_input if _res else out)[:bs]
                        ctrl.early_input = None
                        if ctrl.index_stream is not None:
                            # The FFN can reuse its input before lookahead finishes.
                            h_la = ctrl.index_input[:bs].copy_(h_la)
                            ctrl.index_stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(ctrl.index_stream):
                            pos = forward_batch.positions
                            pos_valid = (pos[:, :bs] if pos.ndim == 2 else pos[:bs]).long()
                            lpos = idx_meta.decode_logical_positions
                            if lpos is None:
                                lpos = idx_meta.sequence_lengths - 1
                            lpos = lpos[:bs]
                            pre_comp_lens = torch.div(lpos, 4, rounding_mode="floor").to(torch.int32)
                            comp_cache, page_table, _, max_model_len = idx_meta.get_decode_mqa_inputs(_tgt)
                            idx_mod = ctrl.layers[_tgt].indexer
                            q_heads_padded = ((idx_mod.index_n_heads + 7) // 8) * 8

                            qk_buf = ctrl.dummy_qk_buf[_q_idx, :bs]
                            ctrl.adapters[_tgt].store(h_la, idx_mod, qk_buf)
                            q_pred = qsa_index_q_norm_rope_store(
                                qk_buf,
                                pos_valid,
                                idx_mod.rotary_emb.cos_sin_cache,
                                ctrl.rope_axis_maps[_tgt],
                                idx_mod.q_layernorm.weight.data,
                                ctrl.dummy_cache_loc[:bs],
                                ctrl.dummy_key_state,
                                ctrl.dummy_rope_pos,
                                idx_mod.index_n_heads,
                                idx_mod.rotary_emb.rotary_dim,
                                idx_mod.q_layernorm.variance_epsilon,
                                idx_mod.rotary_emb.is_neox_style,
                                q_heads_padded=q_heads_padded,
                                out_dtype=ctrl.qsa_comp_dtype,
                            )
                            row_reqs = (
                                idx_meta.req_pool_indices[:bs]
                                if idx_meta.req_pool_indices is not None
                                else forward_batch.req_pool_indices[:bs]
                            ).to(torch.int32)
                            if ctrl.last_query is not None:
                                # Average in rotated query space, before the single index scan.
                                prior = ctrl.last_query[_q_idx, :bs]
                                pred = q_pred[:, :4]
                                pred.copy_(torch.lerp(pred.float(), prior.float(), .5))
                            blk_pred = select_blocks(
                                idx_mod, _q_idx, q_pred, comp_cache, page_table, pre_comp_lens, max_model_len,
                                lpos, idx_meta.sequence_lengths[:bs], row_reqs,
                            )
                            ctrl.lib.mflash_cg_post_prefetch(
                                ctrl.eng, _q_idx, 2, bs, blk_pred.shape[1],
                                blk_pred.data_ptr(), row_reqs.data_ptr(),
                                idx_meta.sequence_lengths.to(torch.int32).data_ptr(),
                                torch.cuda.current_stream().cuda_stream,
                            )
                        return out

                    layer.ffn_boundary.prepare = wrap_ffn_prep

            if lid in QSA_TO_IDX:
                if ctrl.next_ids is not None:
                    hook = functools.partial(prefetch_previous, lid=lid, q_idx=QSA_TO_IDX[lid])
                    self.layers[lid - 3].register_forward_pre_hook(hook, with_kwargs=True)
                if ctrl.local and ctrl.use_lookahead:
                    layer.register_forward_hook(join_writeback, with_kwargs=True)
                if ctrl.local:
                    # FlashInfer consumes the gate inside attention, before the output projection.
                    orig_prepare = layer._prepare_qkv_gate

                    @functools.wraps(orig_prepare)
                    def prepare_gate(positions, hidden_states, forward_batch, _orig=orig_prepare):
                        q, k, v, gate = _orig(positions=positions, hidden_states=hidden_states,
                                               forward_batch=forward_batch)
                        if ctrl.offload_active and forward_batch.forward_mode.is_decode():
                            ctrl.qsa_gate = gate
                            gate = None
                        return q, k, v, gate

                    layer._prepare_qkv_gate = prepare_gate

                if ctrl.early:
                    branch = ctrl.early[lid]
                    branch.stage = functools.partial(ctrl.window.stage, QSA_TO_IDX[lid])
                    if ctrl.use_lookahead:
                        # Prefill ends before decode. One side stream serves all ten disjoint lookahead windows.
                        branch.stream = ctrl.window.io
                        branch.prefetch = functools.partial(post_early, lid=lid, q_idx=QSA_TO_IDX[lid])

                idx_mod = layer.indexer
                orig_idx_fwd = idx_mod._forward_impl
                q_idx = QSA_TO_IDX[lid]

                @functools.wraps(orig_idx_fwd)
                def wrap_idx_fwd(
                    hidden_states, positions, forward_batch, indexer_metadata,
                    cp_global_rope_positions=None,
                    _orig=orig_idx_fwd, _idx=idx_mod, _lid=lid, _q_idx=q_idx,
                ):
                    if not ctrl.offload_active or not forward_batch.forward_mode.is_decode():
                        return _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)

                    # Maintain exact compressed K_I cache for future steps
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
                    if ctrl.index_stream is not None:
                        # Finish reading the old index before appending to it. I/O joins at attention.
                        torch.cuda.current_stream().wait_stream(ctrl.index_stream)
                    if ctrl.last_query is not None:
                        ctrl.last_query[_q_idx, :num_valid].copy_(q[:, :4])
                    _idx.update_key_state_and_compress(
                        token_k, logical_positions, pos, indexer_metadata,
                        state_slots=state_slots, state_stored=state_stored,
                    )
                    if ctrl.use_lookahead and not ctrl.local:
                        return ctrl.dummy_topk[:num_valid]

                    comp_cache, page_table, lengths, max_model_len = indexer_metadata.get_decode_mqa_inputs(_lid)
                    if not ctrl.local:
                        # The BF16 packer appends the current page even when it is full.
                        lengths = torch.div(logical_positions, 4, rounding_mode="floor").to(torch.int32)
                    row_reqs = (
                        indexer_metadata.req_pool_indices[:num_valid]
                        if getattr(indexer_metadata, "req_pool_indices", None) is not None
                        else forward_batch.req_pool_indices[:num_valid]
                    ).to(torch.int32)
                    return select_blocks(
                        _idx, _q_idx, q, comp_cache, page_table, lengths, max_model_len,
                        logical_positions, indexer_metadata.get_seqlens_int32()[:num_valid], row_reqs,
                        resident_only=ctrl.use_lookahead and not ctrl.early,
                    )

                idx_mod._forward_impl = wrap_idx_fwd

        # 2. Hook _forward_trtllm_sparse inside CUDA Graph for decode!
        fb = self.full_backend
        orig_trtllm = fb._forward_trtllm_sparse

        @functools.wraps(orig_trtllm)
        def wrap_trtllm(
            q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices,
            trtllm_decode, new_kv=None, *args, **kwargs,
        ):
            if not ctrl.offload_active or new_kv is None or not forward_batch.forward_mode.is_decode():
                return orig_trtllm(
                    q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices,
                    trtllm_decode, new_kv, *args, **kwargs
                )
            q_idx = QSA_TO_IDX[layer.layer_id]
            batch, topk = topk_indices.shape
            sequence_lens = metadata.sequence_lengths
            k_new, v_new, _, _ = new_kv
            row_requests = (metadata.row_req_pool_indices if metadata.row_req_pool_indices is not None else forward_batch.req_pool_indices).to(torch.int32)
            sequence_lens = sequence_lens.to(torch.int32)

            st = torch.cuda.current_stream().cuda_stream
            if not ctrl.use_lookahead:
                ctrl.lib.mflash_cg_post_prefetch(
                    ctrl.eng, q_idx, 1, batch, topk_indices.shape[1],
                    topk_indices.data_ptr(), row_requests.data_ptr(),
                    sequence_lens.data_ptr(), st,
                )
            if ctrl.local:
                ctrl.lib.mflash_cg_finish_selected_qsa(
                    ctrl.eng, q_idx, batch, ctrl.hbm_slots, k_new.data_ptr(), v_new.data_ptr(),
                    row_requests.data_ptr(), sequence_lens.data_ptr(), topk_indices.data_ptr(), ctrl.page_table.data_ptr(),
                    ctrl.selection.data_ptr(), st,
                )
                gate = ctrl.qsa_gate.reshape_as(q).contiguous()
                ctrl.qsa_gate = None
                output = ctrl.sparse_qsa(
                    q, ctrl.k_view, ctrl.v_view, ctrl.selection[:batch], ctrl.page_table[:batch],
                    ctrl.row_ids[:batch], False, k_scale=1.0, v_scale=1.0, output_gate=gate,
                )
                return output.reshape(batch, -1)

            compress_ratio = fb.compress_ratio
            topk_exp = topk * compress_ratio + compress_ratio - 1
            page = 32
            pages_per_row = (topk_exp + page - 1) // page
            stride = pages_per_row * page
            device = q.device
            valid_counts = metadata.fa2_valid_counts if metadata.is_cuda_graph else torch.empty(batch, dtype=torch.int32, device=device)
            _, block_tables = fb._get_trtllm_sparse_tables(batch, pages_per_row, page, device)
            capacity_rows = fb._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
            num_kv_heads = k_buffer.shape[1]
            head_dim = k_buffer.shape[2]
            packed_k, packed_v = fb._get_fa2_scratch(
                max(capacity_rows, batch) * stride, num_kv_heads, head_dim, q.dtype, device
            )
            ctrl.lib.mflash_cg_finish_and_pack(
                ctrl.eng, q_idx, batch, stride,
                k_new.data_ptr(), v_new.data_ptr(),
                row_requests.data_ptr(), sequence_lens.data_ptr(),
                packed_k.data_ptr(), packed_v.data_ptr(),
                valid_counts.data_ptr(), st,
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

        # 3. Hook prefill to write complete 4-token blocks straight to NVMe SSD
        #    and gather selected prefix blocks in O(1)-VRAM tiles for chunked prefill up to 1.05M!
        # Upstream SGLang 1.0 exposes the public method directly.
        extend_name = "_forward_extend" if hasattr(fb, "_forward_extend") else "forward_extend"
        orig_ext = getattr(fb, extend_name)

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

            if ctrl.warm_ids is not None and sequence_lens[0] == ctrl.next_expected_tokens:
                ctrl.select_warm(q_idx, topk_i32)

            if not any(prefix_lens):
                cu_seqlens_q = F.pad(
                    forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(0), (1, 0)
                ).contiguous()
                output = sparse_gqa_fwd_interface_triton(
                    q3.contiguous(),
                    k[:num_valid_rows].contiguous(),
                    v[:num_valid_rows].contiguous(),
                    max(sequence_lens, default=1),
                    topk_i32,
                    cu_seqlens_q,
                    layer.scaling,
                )
            else:
                assert len(extend_lens) == 1, "Chunked prefill expects bs=1"
                r_slot = req_slots[0]
                p_len = prefix_lens[0]
                c_len = extend_lens[0]
                assert p_len % 4 == 0, f"chunked prefix_len must be multiple of 4, got {p_len}"
                tot = p_len + c_len
                if ctrl.window:
                    if ctrl.layer_prefill:
                        ctrl.window.stage(q_idx, topk_i32, forward_batch)
                    output = ctrl.window.attend(r_slot, q_idx, p_len, q3, k, v, topk_i32, layer.scaling)
                elif tot <= FULL_PREFIX_LIMIT:
                    sk, sv = ctrl.ensure_chunk_scratch(tot)
                    n_pre_blks = p_len // 4
                    if n_pre_blks > 0:
                        h_buf = ctrl._ensure_host_buf(n_pre_blks * 4096)
                        rc = ctrl.lib.mflash_cg_read_prefill_blocks(ctrl.eng, r_slot, q_idx, n_pre_blks, h_buf.ctypes.data)
                        assert rc == 0, f"chunk read_prefill rc={rc}"
                        for b0 in range(0, n_pre_blks, 4096):
                            b1 = min(b0 + 4096, n_pre_blks)
                            nb = b1 - b0
                            g_u8 = torch.from_numpy(h_buf[b0 * 4096 : b1 * 4096]).to(device="cuda").view(nb, 4, 2, 2, 256)
                            g_bf = g_u8.view(torch.float8_e4m3fn).to(q3.dtype)
                            sk[b0 * 4 : b1 * 4].copy_(g_bf[:, :, 0].reshape(nb * 4, 2, 256))
                            sv[b0 * 4 : b1 * 4].copy_(g_bf[:, :, 1].reshape(nb * 4, 2, 256))
                            del g_u8, g_bf
                    sk[p_len:tot].copy_(k[:c_len].reshape(c_len, 2, 256))
                    sv[p_len:tot].copy_(v[:c_len].reshape(c_len, 2, 256))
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
                    output = torch.empty((c_len, layer.tp_q_head_num, layer.head_dim), dtype=q3.dtype, device=q.device)
                    sub_q = 256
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
                            h_buf = ctrl._ensure_host_buf(n_ub * 4096)
                            rc = ctrl.lib.mflash_cg_read_selected_prefill_blocks(
                                ctrl.eng, r_slot, q_idx, bids_np.ctypes.data, n_ub, h_buf.ctypes.data
                            )
                            assert rc == 0, f"read_selected_prefill_blocks rc={rc}"
                            g_blks_u8 = torch.from_numpy(h_buf).to(device=q.device).view(n_ub, 4, 2, 2, 256)
                        else:
                            uniq_pre_bids = None
                            g_blks_u8 = None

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
                                    g_bf = g_blks_u8[c_bids, subs].view(torch.float8_e4m3fn).to(q3.dtype)
                                    tk[pre_mask] = g_bf[:, 0]
                                    tv[pre_mask] = g_bf[:, 1]
                                    del g_bf
                            cu_q_tile[1] = qt
                            cu_k_tile[1] = u_alloc
                            kv_lens_tile[0] = p_len + r1
                            out_t = sparse_gqa_fwd_interface_triton_ck(
                                q3[r0:r1].contiguous(), tk, tv, remapped, cu_q_tile, cu_k_tile, kv_lens_tile,
                                layer.scaling, max_q=qt,
                            )
                            output[r0:r1].copy_(out_t)
                            del tk, tv, remapped, out_t
                        del g_blks_u8, uniq_pre_bids

            # Flush complete 4-token blocks of each request's extend slice to NVMe SSD!
            off = 0
            for r_slot, ext_l, pre_l in zip(req_slots, extend_lens, prefix_lens):
                if not 0 < r_slot < len(ctrl.tail_kv):
                    raise ValueError(f"Invalid request slot: {r_slot}")
                if q_idx == 0 and pre_l == 0:
                    ctrl.global_req_epoch += 1
                    if ctrl.stream_prefill:
                        ctrl.window.request = r_slot
                    ctrl.slot_to_greq[r_slot] = ctrl.global_req_epoch
                    ctrl.tail_kv[r_slot].zero_()
                    ctrl.lib.mflash_cg_register_request(ctrl.eng, r_slot, ctrl.global_req_epoch, max(ext_l, ctrl.next_expected_tokens) + ctrl.request_reserve)
                greq = ctrl.slot_to_greq[r_slot]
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
                    if ctrl.window:
                        ctrl.window.store(q_idx, start_blk, blks)
                    if ctrl.stream_prefill:
                        ctrl.window.post(q_idx, blks, start_blk)
                    else:
                        host_ptr = None
                        if ctrl.local:
                            # The synchronous prefill API does not take the SGLang producer stream.
                            torch.cuda.current_stream().synchronize()
                        else:
                            h_buf = ctrl._ensure_host_buf(n_full * 4096)
                            h_buf[:] = blks.reshape(-1).cpu().numpy()
                            host_ptr = h_buf.ctypes.data
                        rc = ctrl.lib.mflash_cg_write_prefill_blocks(
                            ctrl.eng, r_slot, greq, q_idx, start_blk, n_full, host_ptr, blks.data_ptr()
                        )
                        assert rc == 0, f"write_prefill_blocks rc={rc}"
                if n_rem > 0:
                    ctrl.tail_kv[r_slot, q_idx, :n_rem, 0].copy_(kr[n_full * 4 :])
                    ctrl.tail_kv[r_slot, q_idx, :n_rem, 1].copy_(vr[n_full * 4 :])
                off += ext_l

            return fb._pad_extend_output(output, num_output_rows)

        setattr(fb, extend_name, wrap_extend)


def use_external_kv():
    """Keep the QSA index in SGLang while a separate store owns full KV."""
    from sglang.srt.mem_cache.memory_pool import NoOpMHATokenToKVPool
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend

    class MFlashNoOpMHATokenToKVPool(NoOpMHATokenToKVPool):
        def set_kv_buffer(self, *args, **kwargs):
            return
        def get_key_buffer(self, layer_id: int):
            return self.k_buffer[layer_id - self.start_layer].view(self.dtype)
        def get_value_buffer(self, layer_id: int):
            return self.v_buffer[layer_id - self.start_layer].view(self.dtype)

    orig_qsa_init = QSATokenToKVPool.__init__

    @functools.wraps(orig_qsa_init)
    def patched_qsa_init(self, *args, **kwargs):
        kwargs["full_kv_pool_class"] = MFlashNoOpMHATokenToKVPool
        return orig_qsa_init(self, *args, **kwargs)

    QSATokenToKVPool.__init__ = patched_qsa_init

    @staticmethod
    def patched_supports_fused(pool):
        if type(pool).__name__ in ("HybridLinearKVPool", "QSATokenToKVPool"):
            storage = pool.full_kv_pool
        else:
            storage = pool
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


def apply_mflash_noop_patches(holder: dict, hbm_slots: int, use_lookahead: bool, adapters: dict,
                             residency_bonus: float = 0.0, force_spill: int = 0,
                             use_bonus_hook: bool = False, ssd_ngram: bool = False,
                             layer_prefill: bool = False, shared_reads: bool = False):
    """In-process patches so QSA full_kv_pool consumes 0 MB HBM while CUDA Graph captures MFlashCGController."""
    from sglang.srt.model_executor.model_runner import ModelRunner

    use_external_kv()
    orig_init_cg = ModelRunner.init_cuda_graphs

    @functools.wraps(orig_init_cg)
    def patched_init_cg(self, capture_decode_cuda_graph: bool = True):
        lib = load_mflash_cg_lib()
        ctrl = MFlashCGController(
            self, lib, hbm_slots=hbm_slots, use_lookahead=use_lookahead, adapters=adapters,
            residency_bonus=residency_bonus, use_bonus_hook=use_bonus_hook, ssd_ngram=ssd_ngram,
            layer_prefill=layer_prefill, shared_reads=shared_reads,
        )
        ctrl.force_spill = int(force_spill)
        holder["ctrl"] = ctrl
        orig_init_cg(self, capture_decode_cuda_graph=capture_decode_cuda_graph)
        ctrl.set_runtime_mode()

    ModelRunner.init_cuda_graphs = patched_init_cg


def make_req(rid, tok_ids, max_new=64):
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


def chunked_prefill_req(runner, rid, tok_ids, chunk_size=8192, max_new=64):
    n = len(tok_ids)
    c0 = min(chunk_size, n)
    req = make_req(rid, tok_ids[:c0], max_new=max_new)
    nxt, logits, batch = runner.extend([req])
    off = c0
    while off < n:
        c = min(chunk_size, n - off)
        req.full_untruncated_fill_ids.extend(tok_ids[off : off + c])
        req.prefix_len = off
        req.logprob_start_len = -1
        req.extend_end = len(req.full_untruncated_fill_ids)
        nxt, logits, batch = runner.extend([req])
        off += c
    return nxt, logits, batch


def build_long_prompts(ppl_data, count, length):
    corpus = []
    for s in ppl_data:
        corpus.extend(s["input_ids"])
    while len(corpus) < length + count * 256:
        corpus.extend(corpus)
    out = []
    stride = 193
    for i in range(count):
        st = (i * stride) % max(1, len(corpus) - length)
        out.append(corpus[st : st + length])
    return out


def eval_niah_quality(runner, ctrl, tokenizer, niah_data):
    batches, cur, cur_t = [], [], 0
    for s in niah_data:
        l = len(s["input_ids"])
        if cur and (len(cur) >= 2 or cur_t + l > 4096):
            batches.append(cur); cur, cur_t = [], 0
        cur.append(s); cur_t += l
    if cur:
        batches.append(cur)

    by_len = defaultdict(list)
    if ctrl:
        ctrl.reset_for_new_workload()
    for chunk in batches:
        runner.clear()
        if ctrl:
            ctrl.reset_for_new_workload()
        if len(chunk) == 1 and len(chunk[0]["input_ids"]) > 4096:
            if ctrl:
                ctrl.next_expected_tokens = len(chunk[0]["input_ids"])
            nxt, _, batch = chunked_prefill_req(runner, 0, chunk[0]["input_ids"], chunk_size=4096, max_new=12)
        else:
            if ctrl:
                ctrl.next_expected_tokens = max(len(s["input_ids"]) for s in chunk)
            reqs = [make_req(i, s["input_ids"], max_new=12) for i, s in enumerate(chunk)]
            nxt, _, batch = runner.extend(reqs)
        if ctrl:
            ctrl.prepare_decode(batch.req_pool_indices[:len(chunk)].cpu().numpy().astype(np.int32))
        gen = [[int(nxt[i].item())] for i in range(len(chunk))]
        for t in range(11):
            nxt, _ = runner.decode(nxt, batch)
            nxt_l = nxt.tolist()
            for i in range(len(chunk)):
                gen[i].append(int(nxt_l[i]))
        for i, s in enumerate(chunk):
            pred = tokenizer.decode(gen[i])
            ok = int(s["target_code"] in pred)
            bucket = "4k" if s["ctx_len"] < 6000 else ("8k" if s["ctx_len"] < 12000 else "16k")
            by_len[bucket].append(ok)
    runner.clear()
    if ctrl:
        ctrl.reset_for_new_workload()
    all_ok = sum(sum(v) for v in by_len.values())
    all_n = sum(len(v) for v in by_len.values())
    res = {k: sum(v) / len(v) for k, v in sorted(by_len.items())}
    res["overall"] = all_ok / all_n
    res["correct"] = f"{all_ok}/{all_n}"
    return res


def eval_ppl_quality(runner, ctrl, ppl_data, n_docs=2, ctx_tokens=8192, cont_tokens=64):
    """Teacher-forced NLL/PPL + Top-1 token agreement check under decode path."""
    corpus = []
    for s in ppl_data:
        corpus.extend(s["input_ids"])
    tot_nll = 0.0
    tot_tok = 0
    tot_top1 = 0
    if ctrl:
        ctrl.reset_for_new_workload()
    for i in range(n_docs):
        st = i * (ctx_tokens + cont_tokens + 64)
        ids = corpus[st : st + ctx_tokens + cont_tokens]
        if len(ids) < ctx_tokens + cont_tokens:
            break
        runner.clear()
        if ctrl:
            ctrl.reset_for_new_workload()
            ctrl.next_expected_tokens = ctx_tokens + cont_tokens + 16
        pre = ids[:ctx_tokens]
        targets = ids[ctx_tokens : ctx_tokens + cont_tokens]
        nxt, logits, batch = chunked_prefill_req(runner, 0, pre, chunk_size=4096, max_new=cont_tokens + 4)
        if ctrl:
            ctrl.prepare_decode(batch.req_pool_indices[:1].cpu().numpy().astype(np.int32))
        logp = F.log_softmax(logits[0].float(), dim=-1)
        tot_nll += -float(logp[targets[0]].item())
        tot_top1 += int(int(nxt[0].item()) == targets[0])
        tot_tok += 1
        for t in range(cont_tokens - 1):
            gt_tok = torch.tensor([targets[t]], dtype=nxt.dtype, device=nxt.device)
            nxt, logits = runner.decode(gt_tok, batch)
            logp = F.log_softmax(logits[0].float(), dim=-1)
            tot_nll += -float(logp[targets[t + 1]].item())
            tot_top1 += int(int(nxt[0].item()) == targets[t + 1])
            tot_tok += 1
    runner.clear()
    if ctrl:
        ctrl.reset_for_new_workload()
    mean_nll = tot_nll / max(tot_tok, 1)
    return {
        "tokens": tot_tok,
        "mean_nll": mean_nll,
        "ppl": math.exp(min(mean_nll, 20.0)),
        "top1_acc": tot_top1 / max(tot_tok, 1),
    }


def timed_decode(runner, ctrl, nxt, batch, bs, warmup=8, steps=48, *, decode=None):
    decode = decode or runner.decode
    for _ in range(warmup):
        nxt, _ = decode(nxt, batch)
    torch.cuda.synchronize()
    if ctrl:
        ctrl.reset_stats()
    times_ms = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        nxt, _ = decode(nxt, batch)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med_ms = float(np.median(times_ms))
    mean_ms = float(np.mean(times_ms))
    single_tps = 1000.0 / med_ms
    total_tps = bs * single_tps
    used_mib, tot_mib = get_gpu_used_mib()
    st = ctrl.get_stats() if ctrl else {}
    return {
        "bs": bs,
        "timed_steps": steps,
        "times_ms": times_ms,
        "step_p50_ms": med_ms,
        "step_mean_ms": mean_ms,
        "single_user_tps": single_tps,
        "total_tps": total_tps,
        "vram_used_mib": used_mib,
        "vram_total_mib": tot_mib,
        "stats": st,
    }


def prefill_batch(runner, ctrl, prompts_pool, bs, seq_len, chunk_size, max_new):
    """Prefill each request once, then prepare a single fixed decode batch."""
    runner.clear()
    if ctrl:
        ctrl.reset_for_new_workload()
        ctrl.release_chunk_scratch()
    torch.cuda.empty_cache()
    nxt_list = []
    acc_batch = None
    if ctrl:
        reserve = max(DECODE_RESERVE, (max_new + 3) // 4)
        ctrl.begin_sweep(bs, seq_len, reserve)
    t_pf0 = time.perf_counter()
    plan = nullcontext(chunked_prefill_req)
    if ctrl and ctrl.layer_prefill:
        from page_window import layer_prefill
        if any(len(prompts_pool[r]) != seq_len for r in range(bs)):
            raise ValueError("Layer prefill requires equal prompt lengths")
        plan = layer_prefill(ctrl.window, runner, seq_len, chunked_prefill_req)
    with plan as prefill:
        for r in range(bs):
            if ctrl:
                ctrl.warm_row = r
                ctrl.next_expected_tokens = len(prompts_pool[r])
            nxt_r, _, b_r = prefill(runner, r, prompts_pool[r], chunk_size=chunk_size, max_new=max_new)
            nxt_list.append(nxt_r.reshape(1))
            if acc_batch is None:
                acc_batch = b_r
            else:
                acc_batch.merge_batch(b_r)
        torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pf0
    prepare_s = 0.0
    if ctrl:
        ctrl.release_chunk_scratch()
        t_prepare = time.perf_counter()
        ctrl.prepare_decode(acc_batch.req_pool_indices[:bs].cpu().numpy().astype(np.int32), reserve)
        prepare_s = time.perf_counter() - t_prepare
    nxt = torch.cat(nxt_list, dim=0)
    return nxt, acc_batch, prefill_s, prepare_s


def merge_and_decode_sweep(runner, ctrl, prompts_pool, bs_list, seq_len, chunk_size, label, max_new=64, warmup=6, steps=40, *, record=False):
    records = []
    max_tokens = runner.torch_runner.max_total_num_tokens
    max_reqs = runner.torch_runner.server_args.max_running_requests
    for bs in bs_list:
        total_tok = bs * (seq_len + max_new)
        if ctrl is None and total_tok > max_tokens:
            print(f"[{label}] bs={bs} skipped/cutoff: needs {total_tok} > max_total_num_tokens={max_tokens}", flush=True)
            records.append({"bs": bs, "status": "CAPACITY_CUTOFF", "needed_tokens": total_tok, "max_total_num_tokens": max_tokens})
            break
        if bs > max_reqs:
            print(f"[{label}] bs={bs} cutoff: bs > max_running_requests={max_reqs}", flush=True)
            records.append({"bs": bs, "status": "MAX_REQS_CUTOFF", "max_running_requests": max_reqs})
            break
        try:
            nxt, acc_batch, prefill_s, prepare_s = prefill_batch(
                runner, ctrl, prompts_pool, bs, seq_len, chunk_size, max_new)
            decode = runner.decode
            if record:
                # Capture a copy before graph replay reuses the output buffer.
                generated = [nxt.clone()]

                def decode(tokens, batch, outputs=generated):
                    ids, logits = runner.decode(tokens, batch)
                    outputs.append(ids.reshape(-1).clone())
                    return ids, logits

            if ctrl:
                ctrl.reset_stats()
            t_c0 = time.perf_counter()
            for _ in range(4):
                nxt, _ = decode(nxt, acc_batch)
            torch.cuda.synchronize()
            cold_ms = ((time.perf_counter() - t_c0) * 1000.0) / 4.0
            cold_st = ctrl.get_stats() if ctrl else {}

            rec = timed_decode(runner, ctrl, nxt, acc_batch, bs, warmup=warmup, steps=steps, decode=decode)
            if record:
                rec["output_ids"] = torch.stack(generated).T.cpu().tolist()
            rec["seq_len"] = seq_len
            rec["prefill_s"] = prefill_s
            rec["prepare_s"] = prepare_s
            rec["live_kv_tokens"] = bs * seq_len
            rec["qsa_kv_gb"] = (bs * seq_len * 10240) / 1e9
            rec["cold_6step_ms"] = cold_ms
            rec["cold_single_tps"] = 1000.0 / cold_ms
            rec["cold_total_tps"] = bs * (1000.0 / cold_ms)
            rec["cold_stats"] = cold_st
            rec["status"] = "OK"
            records.append(rec)
            print(
                f"[{label}] bs={bs:2d} ctx={seq_len} ({bs*seq_len:,} toks, {rec['qsa_kv_gb']:.2f} GB KV) | "
                f"single={rec['single_user_tps']:.1f} tok/s total={rec['total_tps']:.1f} tok/s "
                f"(cold={rec['cold_total_tps']:.1f} tok/s, pf={prefill_s:.1f}s) | vram={rec['vram_used_mib']} MiB | "
                f"hit={rec['stats'].get('hit_rate', 1.0)*100:.1f}% wait={rec['stats'].get('gpu_wait_ms',0)/steps:.3f}ms",
                flush=True,
            )
            runner.clear()
            if ctrl:
                ctrl.reset_for_new_workload()
        except Exception as e:
            print(f"[{label}] bs={bs} FAILED: {type(e).__name__}: {e}", flush=True)
            records.append({"bs": bs, "status": f"ERROR:{type(e).__name__}", "error": str(e)})
            runner.clear()
            if ctrl:
                ctrl.release_chunk_scratch()
                ctrl.reset_for_new_workload()
            torch.cuda.empty_cache()
            break
    return records


def build_niah_prompt_exact_len(filler_stream, tokenizer, seq_len: int, seed: int):
    import random
    rng = random.Random(seed)
    codenames = ["FALCON", "ORION", "ZEPHYR", "COBALT"]
    codes = [f"{rng.randint(100000, 999999)}" for _ in range(4)]
    target_idx = 0
    target_name = codenames[target_idx]
    target_code = codes[target_idx]
    needles = [
        tokenizer.encode(
            f"\n>>> IMPORTANT RECORD: Verification code for codename {c} is {cd}. <<<\n",
            add_special_tokens=False,
        )
        for c, cd in zip(codenames, codes)
    ]
    q_text = (
        f"\nQuestion: Based only on the log records above, what is the exact 6-digit "
        f"verification code assigned to codename {target_name}? "
        f"Reply with only the 6-digit number: "
    )
    q_toks = tokenizer.encode(q_text, add_special_tokens=False)
    filler_needed = seq_len - sum(len(x) for x in needles) - len(q_toks)
    off = (seed * 997) % max(1, len(filler_stream) - filler_needed)
    filler = filler_stream[off : off + filler_needed]
    depths = [0.14, 0.38, 0.62, 0.86]
    splits = [int(d * len(filler)) for d in depths]
    prompt = []
    prev = 0
    for k, sp in enumerate(splits):
        prompt.extend(filler[prev:sp])
        prompt.extend(needles[k])
        prev = sp
    prompt.extend(filler[prev:])
    prompt.extend(q_toks)
    assert len(prompt) == seq_len, f"NIAH prompt len {len(prompt)} != {seq_len}"
    return prompt, target_name, target_code, depths[target_idx]


def single_user_context_sweep(runner, ctrl, long_corpus, ctx_list, chunk_size, label, tokenizer=None, niah_stream=None):
    records = []
    max_tokens = runner.torch_runner.max_total_num_tokens
    for idx_ctx, seq_len in enumerate(ctx_list):
        if ctrl is None and seq_len + 60 > max_tokens:
            print(f"[{label}] seq={seq_len} cutoff > max_total_num_tokens={max_tokens}", flush=True)
            records.append({"seq_len": seq_len, "status": "CAPACITY_CUTOFF", "max_total_num_tokens": max_tokens})
            break
        try:
            runner.clear()
            if ctrl:
                ctrl.reset_for_new_workload()
                ctrl.release_chunk_scratch()
            torch.cuda.empty_cache()
            niah_meta = None
            if tokenizer is not None and niah_stream is not None:
                toks, t_name, t_code, t_depth = build_niah_prompt_exact_len(niah_stream, tokenizer, seq_len, seed=1000 + idx_ctx)
                niah_meta = (t_name, t_code, t_depth)
            else:
                toks = long_corpus[0][:seq_len]
            if ctrl:
                ctrl.next_expected_tokens = seq_len
            csize = 2048 if seq_len >= 262144 else chunk_size
            t_pf0 = time.perf_counter()
            nxt, _, batch = chunked_prefill_req(runner, 0, toks, chunk_size=csize, max_new=60)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t_pf0
            if ctrl:
                ctrl.release_chunk_scratch()
                ctrl.prepare_decode(batch.req_pool_indices[:1].cpu().numpy().astype(np.int32))
            niah_info = {}
            if niah_meta is not None:
                gen = [int(nxt[0].item())]
                for _ in range(11):
                    nxt, _ = runner.decode(nxt, batch)
                    gen.append(int(nxt[0].item()))
                pred_txt = tokenizer.decode(gen).strip()
                t_name, t_code, t_depth = niah_meta
                niah_info = {
                    "niah_pass": bool(t_code in pred_txt),
                    "niah_target": t_code,
                    "niah_depth": t_depth,
                    "niah_pred": pred_txt,
                }
                print(
                    f"[{label} NIAH] seq={seq_len:,} target={t_code}@{t_depth} pred={pred_txt!r} pass={niah_info['niah_pass']}",
                    flush=True,
                )
            rec = timed_decode(runner, ctrl, nxt, batch, 1, warmup=4, steps=40)
            rec["seq_len"] = seq_len
            rec["prefill_s"] = prefill_s
            rec["qsa_kv_gb"] = (seq_len * 10240) / 1e9
            rec["status"] = "OK"
            rec.update(niah_info)
            records.append(rec)
            print(
                f"[{label}] bs=1 seq={seq_len:,} ({rec['qsa_kv_gb']:.2f} GB KV) | "
                f"tps={rec['single_user_tps']:.1f} tok/s ({rec['step_p50_ms']:.2f} ms, prefill={prefill_s:.1f}s) | "
                f"vram={rec['vram_used_mib']} MiB | hit={rec['stats'].get('hit_rate',1.0)*100:.1f}%",
                flush=True,
            )
            runner.clear()
            if ctrl:
                ctrl.reset_for_new_workload()
        except Exception as e:
            print(f"[{label}] seq={seq_len} FAILED: {type(e).__name__}: {e}", flush=True)
            records.append({"seq_len": seq_len, "status": f"ERROR:{type(e).__name__}", "error": str(e)})
            runner.clear()
            if ctrl:
                ctrl.release_chunk_scratch()
                ctrl.reset_for_new_workload()
            torch.cuda.empty_cache()
            break
    return records


def verify_chunked_parity(runner, ctrl, ppl_data):
    toks = ppl_data[0]["input_ids"][:8192]
    runner.clear()
    if ctrl:
        ctrl.reset_for_new_workload()
        ctrl.next_expected_tokens = len(toks)
    nxt1, _, b1 = chunked_prefill_req(runner, 0, toks, chunk_size=8192, max_new=12)
    if ctrl:
        ctrl.prepare_decode(b1.req_pool_indices[:1].cpu().numpy().astype(np.int32))
    gen1 = [int(nxt1[0].item())]
    for _ in range(7):
        nxt1, _ = runner.decode(nxt1, b1)
        gen1.append(int(nxt1[0].item()))

    runner.clear()
    if ctrl:
        ctrl.reset_for_new_workload()
        ctrl.next_expected_tokens = len(toks)
    nxt2, _, b2 = chunked_prefill_req(runner, 0, toks, chunk_size=4096, max_new=12)
    if ctrl:
        ctrl.prepare_decode(b2.req_pool_indices[:1].cpu().numpy().astype(np.int32))
    gen2 = [int(nxt2[0].item())]
    for _ in range(7):
        nxt2, _ = runner.decode(nxt2, b2)
        gen2.append(int(nxt2[0].item()))
    runner.clear()
    if ctrl:
        ctrl.reset_for_new_workload()
    matches = sum(int(a == b) for a, b in zip(gen1, gen2))
    print(f"=== CHUNKED PARITY (1x8K vs 2x4K): {matches}/8 | g1={gen1} g2={gen2} ===", flush=True)
    return {"matches": f"{matches}/8", "gen_8k": gen1, "gen_2x4k": gen2}


@torch.no_grad()
def pin_text_embedding(model):
    """Reuse SGLang's PLE gather for the independent BF16 input table."""
    from sglang.srt.models.qwen4_exp import Qwen4ExpPinnedHostEmbedding

    source = model.model.embed_tokens
    weight = source.weight
    if source.tp_size != 1 or weight.dtype != torch.bfloat16 or weight.data_ptr() == model.lm_head.weight.data_ptr():
        raise ValueError("--host-input needs an untied BF16 table on one GPU")
    ids = torch.arange(0, source.num_embeddings, 37, device=weight.device)
    expected = source(ids)
    if not hasattr(source, "weight_scale"):
        source.register_buffer("weight_scale", None)
    host = Qwen4ExpPinnedHostEmbedding(source)
    host.weight.copy_(weight)
    if not host.weight.is_pinned() or not torch.equal(expected, host(ids)):
        raise RuntimeError("Input embedding check failed")
    model.model.embed_tokens = host


def add_index_args(parser):
    parser.add_argument("--early-index", type=int, choices=(0, 1, 2), help="Layers ahead of QSA (0 keeps the index at attention)")
    parser.add_argument("--adaptation")
    parser.add_argument("--layer-prefill", action="store_true", help="Prefill equal-length requests by layer group")
    parser.add_argument("--shared-reads", action="store_true", help="Use read counts to target 16 cold pages per request up to one queue wave")


def check_index_args(parser, args):
    if args.shared_reads and args.mode != "offload_m3_v2":
        parser.error("--shared-reads requires offload_m3_v2")
    if args.layer_prefill and (
        args.mode not in ("offload_m0_v2", "offload_m3_v2") or args.early_index is not None
        or getattr(args, "ssd_ngram", False)
    ):
        parser.error("Use layer prefill with on-demand or L−3 reads and host N-grams")
    if args.mode == "offload_native" and args.early_index is None:
        parser.error("--early-index is required with offload_native")
    modes = ("offload_native", "hbm", "offload_m0_v2")
    if args.early_index is not None and args.mode not in modes:
        parser.error("An early index cannot replace the L−3 predictor")
    if args.adaptation and args.mode not in (*modes, "offload_m3_v2"):
        parser.error("Unsupported checkpoint mode")


def adaptation_hash(path):
    if path:
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    model = os.environ.get("QWEN4_MODEL_PATH")
    if model:
        notice = os.path.join(model, "mflashkv", "NOTICE")
        if os.path.isfile(notice):
            with open(notice) as f:
                digest, = [s.split(": ", 1)[1].strip() for s in f if s.startswith("Joint checkpoint SHA256: ")]
            if len(digest) != 64 or len(bytes.fromhex(digest)) != 32:
                raise ValueError("Invalid checkpoint hash in the exported model")
            return digest


def benchmark_weights(args, adapter=None):
    """Identify the update and any separately supplied lookahead selector."""
    record = dict(adaptation_sha256=adaptation_hash(args.adaptation))
    if os.getenv("MFLASHKV_TUNED_FP8") == "1":
        record["tuned_fp8"] = True
    for key in ("layer_prefill", "shared_reads"):
        if getattr(args, key, False):
            record[key] = True
    if args.mode == "offload_m3_v2" and not args.adaptation:
        path = adapter or os.environ["MFLASHKV_ADAPTER_PATH"]
        record["selector"] = path if path.startswith("native:") else adaptation_hash(path)
    return record


def load_runner(args, fraction, max_tokens, max_reqs, window, bs_capture):
    global Req, SamplingParams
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

    server_args = ServerArgs(
        model_path=os.environ.get("QWEN4_MODEL_PATH", "Qwen/Qwen3.5-35B-A3B"),
        trust_remote_code=True,
        disable_flashinfer_autotune=bool(args.matrix),
        context_length=window,
        json_model_override_args=json.dumps({"text_config": {"max_position_embeddings": window}}) if window else "{}",
        tp_size=1,
        moe_runner_backend=os.environ.get("MFLASHKV_MOE_RUNNER_BACKEND", "auto"),
        dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3",
        qsa_indexer_dtype="fp8_e4m3",
        linear_attn_prefill_backend="flashinfer",
        linear_attn_decode_backend="flashinfer",
        mamba_ssm_dtype="bfloat16",
        ple_offload_embedding=True,
        disable_radix_cache=True,
        disable_cuda_graph=not bs_capture,
        mem_fraction_static=fraction,
        max_total_tokens=max_tokens,
        max_running_requests=max_reqs,
        cuda_graph_config=CudaGraphConfig.from_dict(
            {Phase.DECODE: {"backend": "full", "max_bs": max(bs_capture), "bs": bs_capture}, Phase.PREFILL: {"backend": "disabled"}}
        ) if bs_capture else None,
        log_level="warning",
    )
    declare_resolution(server_args, f"qwen4_step5_{args.mode}")
    server_args.resolve_once()
    _set_envs_and_config(server_args)
    port_args = PortArgs.init_new(server_args)
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(world_rank=spawn_world_rank(server_args, tp_rank=0, pp_rank=0), gpu_id=0),
    )
    _init_process_global_configs()

    if args.ssd_ngram:
        from sglang.srt.models import qwen4_exp
        from ssd_embedding import metadata
        host_allocator = qwen4_exp.allocate_ple_host_table
        qwen4_exp.allocate_ple_host_table = metadata
    if args.matrix:
        from sglang.srt.model_executor.model_runner import ModelRunner
        allocate = ModelRunner.alloc_memory_pool

        @functools.wraps(allocate)
        def text_allocate(self, *a, **kw):
            # Release the unused vision weights before SGLang sizes the KV pool.
            self.model.visual.cpu()
            if args.ssd_ngram:
                qwen4_exp.allocate_ple_host_table = host_allocator
            if args.host_input:
                pin_text_embedding(self.model)
            if args.fp8_linear:
                from linear_fp8 import install
                install(self.model, args.fp8_linear)
            if getattr(args, "early_index", None) is not None or getattr(args, "adaptation", None):
                from early_index import install
                self.early_index = install(self.model, args.early_index, QSA_LAYERS, args.adaptation)
            torch.cuda.empty_cache()
            return allocate(self, *a, **kw)

        ModelRunner.alloc_memory_pool = text_allocate
    t0 = time.time()
    try:
        runner, tokenizer = load_model(server_args, port_args, gpu_id=0, tp_rank=0)
    finally:
        if args.matrix:
            ModelRunner.alloc_memory_pool = allocate
        if args.ssd_ngram:
            qwen4_exp.allocate_ple_host_table = host_allocator
    return runner, tokenizer, server_args, t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "hbm",
            "hbm_iso1m",
            "offload_m3_v2",
            "offload_native",
            "offload_m3_16k_1m",
            "offload_m3_iso1m",
            "offload_m0_v2",
            "offload_prev",
            "stress_m3_v2",
            "stress_m0_v2",
        ],
        required=True,
    )
    parser.add_argument("--hbm-slots", type=int, default=624640)  # 2,440 MiB partitioned pool (>248K)
    parser.add_argument("--max-reqs", type=int, default=36)
    parser.add_argument("--out-key", type=str, default="")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--probe-32k-bs", type=str, default="")
    parser.add_argument("--mem-fraction-static", type=float, help="SGLang static memory fraction for --matrix")
    parser.add_argument("--matrix", help="Text-only contexts in Ki tokens x batch, e.g. 32x32,64x16")
    parser.add_argument("--prefill-chunk", type=int, choices=(2048, 4096, 8192),
                        help="Prefill tokens per chunk in matrix runs")
    parser.add_argument("--fp8-linear", metavar="FILE", help="Qwen4 FP8 projections from linear_fp8.py")
    parser.add_argument("--host-input", action="store_true", help="Use pinned memory for the text input embedding")
    parser.add_argument("--prompt-dir", help="Independent prompt batches prepared by benchmarks/packets.py")
    parser.add_argument("--preload", choices=["warm", "position"], default="warm",
                        help="Local spill batches: retain recently selected prefill blocks or sample by position")
    parser.add_argument("--only-32k", action="store_true")
    parser.add_argument("--force-spill", type=int, default=0)
    parser.add_argument("--residency-bonus", type=float, default=0.0)
    parser.add_argument("--calib-bonuses", type=str, default="")
    parser.add_argument("--ssd-ngram", action="store_true",
                        help="Store the FP8 N-gram table after the Local KV area (M3 matrix only)")
    add_index_args(parser)
    args = parser.parse_args()
    check_index_args(parser, args)
    if (args.early_index is not None or args.adaptation or args.layer_prefill or args.shared_reads) and not args.matrix:
        parser.error("Model adaptations require a text matrix")
    if (args.mode == "offload_prev" or args.prefill_chunk) and not args.matrix:
        parser.error("Previous-query prefetch and --prefill-chunk require --matrix")
    if (args.host_input or args.prompt_dir) and not args.matrix:
        parser.error("--host-input and --prompt-dir require --matrix")
    if args.fp8_linear and not args.matrix:
        parser.error("--fp8-linear requires --matrix")
    if args.ssd_ngram and (args.mode != "offload_m3_v2" or not args.matrix):
        parser.error("--ssd-ngram requires --mode offload_m3_v2 and --matrix")
    fraction = 0.89 if args.mode in ("hbm", "hbm_iso1m") else 0.88
    if args.mem_fraction_static is not None:
        if not args.matrix or not 0 < args.mem_fraction_static < 1:
            parser.error("Use --mem-fraction-static between 0 and 1 with --matrix")
        fraction = args.mem_fraction_static
    if args.matrix is not None:
        matrix_sizes = GRAPH_BS_LIST + list(range(72, 129, 8))
        out = os.environ.get("MFLASHKV_OUT_JSON")
        if not out or os.path.lexists(out):
            parser.error("--matrix requires a fresh MFLASHKV_OUT_JSON path")
        if args.mode not in ("hbm", "offload_prev", "offload_m3_v2", "offload_m0_v2", "offload_native"):
            parser.error("Choose a supported text matrix mode")
        if not math.isfinite(args.residency_bonus) or args.residency_bonus < 0:
            parser.error("Expected a nonnegative, finite residency bonus")
        if not 1 <= args.max_reqs <= 128:
            parser.error("Choose 1 to 128 requests")
        if args.mode != "hbm":
            lib = load_mflash_cg_lib()
            if args.ssd_ngram and not hasattr(lib, "mflash_cg_write_ngram"):
                parser.error("Rebuild the Local library to use --ssd-ngram")
            if args.max_reqs > max_batch(lib):
                parser.error("Rebuild the Local library for this batch size")
        cells = []
        for spec in args.matrix.split(","):
            try:
                k, bs = map(int, spec.split("x"))
            except ValueError:
                parser.error("Expected comma-separated pairs such as 32x32,64x16")
            if not 1 <= k <= 1024 or bs not in matrix_sizes or bs > args.max_reqs:
                parser.error(f"Unsupported context or batch: {spec}")
            ctx = min(k * 1024, 1048064)
            if args.mode != "hbm":
                check_local_batch(lib, args.hbm_slots, bs, ctx, 256)
            cells.append((ctx, bs))

    holder = {}
    is_hbm = args.mode in ("hbm", "hbm_iso1m")
    use_la = args.mode in ("offload_m3_v2", "offload_m3_16k_1m", "offload_m3_iso1m", "stress_m3_v2")
    filename = "qwen4-l3.safetensors" if args.matrix else "lookahead_adapters_m3.pt"
    adapter_path = os.environ.get("MFLASHKV_ADAPTER_PATH", os.path.join(REPO_ROOT, "cache", filename))
    if not is_hbm:
        adapters = load_adapters(args.adaptation or adapter_path) if use_la else {}
        apply_mflash_noop_patches(
            holder,
            hbm_slots=args.hbm_slots,
            use_lookahead=use_la or args.mode in ("offload_prev", "offload_native"),
            adapters=adapters,
            residency_bonus=args.residency_bonus,
            force_spill=args.force_spill,
            use_bonus_hook=(args.residency_bonus > 0.0 or bool(args.calib_bonuses)),
            ssd_ngram=args.ssd_ngram, layer_prefill=args.layer_prefill, shared_reads=args.shared_reads,
        )

    max_reqs = 24 if is_hbm and not args.matrix else args.max_reqs
    max_tokens = 1064960
    if args.matrix:
        # The paged allocator checks for one free 64-token page per row before every decode.
        matrix_reserve = 256 + 64
        max_tokens = max(bs * (ctx + matrix_reserve) for ctx, bs in cells)
        bs_capture = sorted({1} | {bs for _, bs in cells})
    elif args.mode == "offload_m3_16k_1m":
        bs_capture = [b for b in [1, 40, 48, 56, 64] if b <= max_reqs]
    else:
        bs_capture = [b for b in GRAPH_BS_LIST if b <= max_reqs]
    # Qwen4 uses a fixed RoPE frequency. Bound the table and request map to
    # the benchmark window, including space for the entire generation.
    window = min(1048576, max(ctx for ctx, _ in cells) + 1024) if args.matrix else None
    runner, tokenizer, server_args, t0 = load_runner(
        args, fraction, None if is_hbm else max_tokens, max_reqs, window, bs_capture
    )
    ctrl = holder.get("ctrl")
    if ctrl and ctrl.local:
        ctrl.preload = args.preload
    tr = runner.torch_runner
    if args.matrix:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    used_mib, tot_mib = get_gpu_used_mib()
    rope_len = int(tr.model.model.layers[QSA_LAYERS[0]].indexer.rotary_emb.cos_sin_cache.shape[0])
    info = {
        "mode": args.mode,
        "row_fp8": 71 if args.fp8_linear else 0,
        "early_index": args.early_index,
        **benchmark_weights(args, adapter_path),
        "load_s": time.time() - t0,
        "max_total_num_tokens": int(tr.max_total_num_tokens),
        "max_running_requests": int(tr.server_args.max_running_requests),
        "rope_cache_len": rope_len,
        "captured_graph_bs": list(getattr(tr.decode_cuda_graph_runner, "capture_bs", []) or []),
        "init_vram_used_mib": used_mib,
        "init_vram_total_mib": tot_mib,
        "hbm_slots": args.hbm_slots if ctrl else 0,
        "preload": ctrl.preload if ctrl else None,
        "backend": ("local" if ctrl.local else "io_uring") if ctrl else "hbm",
        "residency_bonus": float(args.residency_bonus),
        "force_spill": int(args.force_spill),
    }
    print(f"=== INIT [{args.mode}]: {json.dumps(info)} ===", flush=True)

    if not args.prompt_dir:
        eval_dir = os.environ.get("MFLASHKV_EVAL_DIR", os.path.join(REPO_ROOT, "cache", "eval_data"))
        with open(os.path.join(eval_dir, "eval_niah.json")) as f:
            niah_data = json.load(f)
        with open(os.path.join(eval_dir, "eval_ppl.json")) as f:
            ppl_data = json.load(f)
        with open(os.path.join(eval_dir, "train_distill.json")) as f:
            distill_data = json.load(f)

    results_dir = os.path.join(REPO_ROOT, "results")
    out_path = os.environ.get("MFLASHKV_OUT_JSON", os.path.join(results_dir, "fullcard_1m_sglang.json"))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    all_res = {}
    if os.path.exists(out_path):
        try:
            with open(out_path) as f:
                all_res = json.load(f)
        except Exception:
            all_res = {}

    mode_res = {"info": info, **page_store_metadata(ctrl)}

    if args.matrix:
        # One token from prefill, four cold steps, six warmup steps, 245 timed steps.
        info.update(text_only=True, cold_steps=4, warmup_steps=6, decode_steps=255,
                    host_input=args.host_input, context_length=server_args.context_length,
                    mem_fraction_static=fraction, allocator_reserve=matrix_reserve,
                    local_pages_per_layer=local_blocks(ctrl.lib) // len(QSA_LAYERS) if ctrl else 0,
                    ssd_ngram=args.ssd_ngram, paged_prefill=bool(ctrl and ctrl.window))
        mode_res.update(cells=[], complete=False)
        with open(out_path, "x") as output:
            json.dump(mode_res, output, allow_nan=False)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(out_path) or ".") as folder:
            pending = os.path.join(folder, "result.json")
            for ctx, bs in cells:
                if bs not in info["captured_graph_bs"] or ctx + 256 > info["rope_cache_len"]:
                    raise ValueError(f"Uncaptured batch or invalid context: {ctx} x {bs}")
                if bs * (ctx + matrix_reserve) > info["max_total_num_tokens"]:
                    rec = {"bs": bs, "seq_len": ctx, "status": "CAPACITY_CUTOFF"}
                else:
                    if args.prompt_dir:
                        from prompt_batch import check_output, load_batch
                        prompts, rows = load_batch(args.prompt_dir, bs, ctx)
                    else:
                        prompts = build_long_prompts(ppl_data + distill_data, bs, ctx)
                    chunk = args.prefill_chunk or (2048 if bs >= 48 or ctx >= 262144 else 4096)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    rec, = merge_and_decode_sweep(runner, ctrl, prompts, [bs], ctx, chunk, "MATRIX",
                                                  max_new=256, warmup=6, steps=245, record=bool(args.prompt_dir))
                    torch.cuda.synchronize()
                    rec["batch_wall_s"] = time.perf_counter() - start
                    if rec["status"] != "OK":
                        raise RuntimeError(str(rec))
                    rec["cold_step_ms"] = rec.pop("cold_6step_ms")
                    rec["input_sha256"] = hashlib.sha256(np.asarray(prompts, dtype="<i4").tobytes()).hexdigest()
                    rec["chunk_size"] = chunk
                    rec["aggregate_tps"] = 1000 * bs / rec["step_mean_ms"]
                    if args.prompt_dir:
                        check_output(rec, rows)
                    if ctrl and ctrl.window:
                        rec.update(prefill_hits=ctrl.window.hits, prefill_reads=ctrl.window.reads,
                                   warm_seed_pages=ctrl.seed_pages)
                mode_res["cells"].append(rec)
                mode_res["complete"] = len(mode_res["cells"]) == len(cells)
                # A failed write leaves the previous complete JSON snapshot intact.
                with open(pending, "x") as output:
                    json.dump(mode_res, output, allow_nan=False, indent=2)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(pending, out_path)
                print("DONE", ctx, bs, rec["status"], "aggregate_tps", rec.get("aggregate_tps"), flush=True)
        if ctrl:
            ctrl.close()
        return

    if args.calib_bonuses:
        assert ctrl is not None
        bonuses = [float(x) for x in args.calib_bonuses.split(",") if x.strip()]
        mode_res["chunk_parity"] = verify_chunked_parity(runner, ctrl, ppl_data)
        calib = {}
        prompts_32k_probe = []
        bs_probe = [int(x) for x in args.probe_32k_bs.split(",") if x.strip()] if args.probe_32k_bs else []
        if bs_probe:
            prompts_32k_probe = build_long_prompts(ppl_data + distill_data, max(bs_probe), 32768)
        for bval in bonuses:
            ctrl.set_residency_bonus(bval)
            entry = {}
            if not bs_probe:
                entry["niah"] = eval_niah_quality(runner, ctrl, tokenizer, niah_data)
                entry["ppl"] = eval_ppl_quality(runner, ctrl, ppl_data)
            else:
                entry["probe_32k"] = merge_and_decode_sweep(
                    runner, ctrl, prompts_32k_probe, bs_probe, 32768, 4096, f"CALIB_32K_RB{bval}"
                )
            calib[str(bval)] = entry
            print(f"=== CALIB rb={bval}: {json.dumps(entry)} ===", flush=True)
        mode_res["calib"] = calib
        out_key = args.out_key or f"calib_{args.mode}"
        all_res[out_key] = mode_res
        with open(out_path, "w") as f:
            json.dump(all_res, f, indent=2)
        print(f"Saved calib {out_key} -> {out_path}", flush=True)
        ctrl.close()
        return

    if args.mode in ("hbm", "offload_m3_v2") and not args.skip_eval:
        mode_res["niah"] = eval_niah_quality(runner, ctrl, tokenizer, niah_data)
        print(f"=== NIAH [{args.mode}]: {mode_res['niah']} ===", flush=True)
        mode_res["ppl"] = eval_ppl_quality(runner, ctrl, ppl_data)
        print(f"=== PPL [{args.mode}]: {mode_res['ppl']} ===", flush=True)

    if args.eval_only:
        if ctrl is not None:
            mode_res["chunk_parity"] = verify_chunked_parity(runner, ctrl, ppl_data)
        if args.probe_32k_bs:
            bs_probe = [int(x) for x in args.probe_32k_bs.split(",") if x.strip()]
            prompts_32k = build_long_prompts(ppl_data + distill_data, max(bs_probe), 32768)
            mode_res["probe_32k"] = merge_and_decode_sweep(runner, ctrl, prompts_32k, bs_probe, 32768, 4096, "PROBE_32K")
        out_key = args.out_key or f"{args.mode}_eval_rb{args.residency_bonus}"
        all_res[out_key] = mode_res
        with open(out_path, "w") as f:
            json.dump(all_res, f, indent=2)
        print(f"Saved eval-only {out_key} -> {out_path}", flush=True)
        if ctrl:
            ctrl.close()
        return

    def save_checkpoint(key: str, data: dict):
        cur = {}
        if os.path.exists(out_path):
            try:
                with open(out_path) as f:
                    cur = json.load(f)
            except Exception:
                cur = {}
        cur[key] = data
        with open(out_path, "w") as f:
            json.dump(cur, f, indent=2)
        print(f"Saved {key} -> {out_path}", flush=True)

    if args.mode == "hbm":
        prompts_16k = build_long_prompts(ppl_data + distill_data, 24, 16384)
        prompts_32k = build_long_prompts(ppl_data + distill_data, 16, 32768)
        long_1m = build_long_prompts(ppl_data + distill_data, 1, 262144)
        mode_res["w1_16k_concurrency"] = merge_and_decode_sweep(
            runner, None, prompts_16k, [1, 2, 4, 6, 8, 10, 12, 14, 15, 16], 16384, 4096, "HBM_16K"
        )
        mode_res["w2_32k_concurrency"] = merge_and_decode_sweep(
            runner, None, prompts_32k, [1, 2, 4, 6, 7, 8], 32768, 4096, "HBM_32K"
        )
        mode_res["w3_bs1_ctx"] = single_user_context_sweep(
            runner, None, long_1m, [16384, 65536, 131072, 196608, 229376, 262144], 4096, "HBM_CTX"
        )
    elif args.mode == "hbm_iso1m":
        target = all_res.get("hbm", {"info": info})
        p64k = build_long_prompts(ppl_data + distill_data, 4, 65536)
        p128k = build_long_prompts(ppl_data + distill_data, 2, 131072)
        p256k = build_long_prompts(ppl_data + distill_data, 1, 262144)
        target["w4_64k_concurrency"] = merge_and_decode_sweep(runner, None, p64k, [1, 2, 3, 4], 65536, 4096, "HBM_64K")
        target["w5_128k_concurrency"] = merge_and_decode_sweep(runner, None, p128k, [1, 2], 131072, 4096, "HBM_128K")
        target["w6_256k_concurrency"] = merge_and_decode_sweep(runner, None, p256k, [1], 262144, 2048, "HBM_256K")
        save_checkpoint("hbm", target)
        return
    elif args.mode == "offload_m3_v2":
        if not args.skip_eval:
            mode_res["chunk_parity"] = verify_chunked_parity(runner, ctrl, ppl_data)
        if not args.only_32k:
            prompts_16k = build_long_prompts(ppl_data + distill_data, 48, 16384)
            mode_res["w1_16k_concurrency"] = merge_and_decode_sweep(
                runner, ctrl, prompts_16k, [1, 2, 4, 6, 8, 10, 12, 14, 15, 16, 20, 24, 28, 32, 36], 16384, 4096, "MFLASH_V2_M3_16K"
            )
        prompts_32k = build_long_prompts(ppl_data + distill_data, 36, 32768)
        mode_res["w2_32k_concurrency"] = merge_and_decode_sweep(
            runner, ctrl, prompts_32k, [1, 2, 4, 6, 7, 8, 10, 12, 16, 20, 24, 32], 32768, 4096, "MFLASH_V2_M3_32K"
        )
        if not args.only_32k:
            long_1m = build_long_prompts(ppl_data + distill_data, 1, min(1048064, max(rope_len - 128, 524288)))
            mode_res["w3_bs1_ctx"] = single_user_context_sweep(
                runner, ctrl, long_1m,
                [16384, 65536, 131072, 196608, 229376, 262144, 393216, 524288, 786432, 1048064],
                4096, "MFLASH_V2_M3_CTX",
            )
    elif args.mode == "offload_m3_16k_1m":
        target = all_res.get("offload_m3_v2", {"info": info})
        bs_extra = [b for b in [40, 48, 56, 64] if b <= max_reqs]
        prompts_16k = build_long_prompts(ppl_data + distill_data, max(bs_extra), 16384)
        extra_16k = merge_and_decode_sweep(
            runner, ctrl, prompts_16k, bs_extra, 16384, 1024, "MFLASH_V2_M3_16K_1M", max_new=40, warmup=4, steps=32,
        )
        existing = [
            r for r in target.get("w1_16k_concurrency", [])
            if r.get("status") == "OK" and r.get("bs") not in set(bs_extra)
        ]
        target["w1_16k_concurrency"] = sorted(existing + extra_16k, key=lambda x: x.get("bs", 0))
        save_checkpoint("offload_m3_v2", target)
        ctrl.close()
        return
    elif args.mode == "offload_m3_iso1m":
        target = all_res.get("offload_m3_v2", {"info": info})
        filler_stream = build_long_prompts(ppl_data + distill_data, 1, 1100000)[0]
        target["w3_bs1_ctx"] = single_user_context_sweep(
            runner, ctrl, [filler_stream],
            [16384, 65536, 131072, 196608, 229376, 262144, 393216, 524288, 786432, 1048064],
            4096, "MFLASH_V2_M3_CTX_1M", tokenizer=tokenizer, niah_stream=filler_stream,
        )
        save_checkpoint("offload_m3_v2", target)
        p64k = build_long_prompts(ppl_data + distill_data, 16, 65536)
        target["w4_64k_concurrency"] = merge_and_decode_sweep(
            runner, ctrl, p64k, [1, 2, 3, 4, 8, 12, 16], 65536, 4096, "MFLASH_V2_M3_64K", max_new=48, warmup=4, steps=36,
        )
        save_checkpoint("offload_m3_v2", target)
        p128k = build_long_prompts(ppl_data + distill_data, 8, 131072)
        target["w5_128k_concurrency"] = merge_and_decode_sweep(
            runner, ctrl, p128k, [1, 2, 4, 6, 8], 131072, 4096, "MFLASH_V2_M3_128K", max_new=48, warmup=4, steps=36,
        )
        save_checkpoint("offload_m3_v2", target)
        p256k = build_long_prompts(ppl_data + distill_data, 4, 262144)
        target["w6_256k_concurrency"] = merge_and_decode_sweep(
            runner, ctrl, p256k, [1, 2, 4], 262144, 2048, "MFLASH_V2_M3_256K", max_new=48, warmup=4, steps=36,
        )
        save_checkpoint("offload_m3_v2", target)
        p512k = build_long_prompts(ppl_data + distill_data, 2, 524288)
        target["w7_512k_concurrency"] = merge_and_decode_sweep(
            runner, ctrl, p512k, [1, 2], 524288, 2048, "MFLASH_V2_M3_512K", max_new=48, warmup=4, steps=36,
        )
        save_checkpoint("offload_m3_v2", target)
        ctrl.close()
        return
    elif args.mode == "offload_m0_v2":
        prompts_32k = build_long_prompts(ppl_data + distill_data, 32, 32768)
        long_1m = build_long_prompts(ppl_data + distill_data, 1, 524288)
        mode_res["w2_32k_concurrency"] = merge_and_decode_sweep(
            runner, ctrl, prompts_32k, [1, 4, 7, 8, 12, 16, 24, 32], 32768, 4096, "MFLASH_V2_M0_32K"
        )
        mode_res["w3_bs1_ctx"] = single_user_context_sweep(
            runner, ctrl, long_1m,
            [16384, 131072, 229376, 262144, 393216, 524288],
            4096, "MFLASH_V2_M0_CTX",
        )
    elif args.mode in ("stress_m3_v2", "stress_m0_v2"):
        prompts_16k = build_long_prompts(ppl_data + distill_data, 8, 16384)
        prompts_32k = build_long_prompts(ppl_data + distill_data, 8, 32768)
        mode_res["stress_16k"] = merge_and_decode_sweep(
            runner, ctrl, prompts_16k, [1, 4, 8], 16384, 4096, f"{args.mode.upper()}_16K_{args.hbm_slots}"
        )
        mode_res["stress_32k"] = merge_and_decode_sweep(
            runner, ctrl, prompts_32k, [1, 4, 8], 32768, 4096, f"{args.mode.upper()}_32K_{args.hbm_slots}"
        )

    out_key = args.out_key or (args.mode if not args.mode.startswith("stress_") else f"{args.mode}_{args.hbm_slots}")
    save_checkpoint(out_key, mode_res)
    if ctrl:
        ctrl.close()


if __name__ == "__main__":
    main()
