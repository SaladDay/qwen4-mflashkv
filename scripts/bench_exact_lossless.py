#!/usr/bin/env python3
"""Strictly Lossless (--exact) MFlashKV v3 Parity, Tuning & Scaling Benchmark.

All measurements run on 1x RTX 5090 (32,607 MiB) with full SGLang Decode CUDA Graphs
and uncontended Intel D5-P5530 NVMe SSD.
"""
import argparse
import ctypes
import fcntl
import functools
import json
import os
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
DEFAULT_SO = "/work/bench/libmflash_cg_v3_exact.so"
DEFAULT_ADAPTERS = "/work/cache/lookahead_adapters_m3.pt"
DEFAULT_OUT = "/work/results/exact_lossless_results.json"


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
        or "mflash_cg_create_v3 failed" in s
        or ("cudaerror" in s and "memory" in s)
    )


def prezero_ssd_file_safely(ssd_path: bytes, num_ssd_blocks: int):
    file_bytes = int(num_ssd_blocks) * 4096
    path_str = ssd_path.decode()
    fd = os.open(path_str, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        st = os.fstat(fd)
        if st.st_size >= file_bytes and st.st_blocks * 512 >= file_bytes:
            return
        try:
            os.posix_fallocate(fd, 0, file_bytes)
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


def load_adapters(path):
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


def load_mflash_v3_lib(so_path: str):
    lib = ctypes.CDLL(so_path)
    lib.mflash_cg_set_fp8_lut.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_create_v3.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64,
    ]
    lib.mflash_cg_create_v3.restype = ctypes.c_void_p
    lib.mflash_cg_destroy.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_set_mode.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.mflash_cg_set_residency_bonus.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.mflash_cg_set_spec_params.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_uint32,
    ]
    lib.mflash_cg_set_io_params.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.mflash_cg_reset_all.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_reset_stats.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_get_stats_v3.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.mflash_cg_drain_flushes.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_register_request.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32,
    ]
    lib.mflash_cg_prepare_decode.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.mflash_cg_prepare_decode.restype = ctypes.c_int
    lib.mflash_cg_write_prefill_blocks.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.mflash_cg_write_prefill_blocks.restype = ctypes.c_int
    lib.mflash_cg_add_prefill_hotness.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.mflash_cg_add_prefill_hotness.restype = None
    lib.mflash_cg_read_prefill_blocks.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p,
    ]
    lib.mflash_cg_read_prefill_blocks.restype = ctypes.c_int
    lib.mflash_cg_read_selected_prefill_blocks.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
    ]
    lib.mflash_cg_read_selected_prefill_blocks.restype = ctypes.c_int
    lib.mflash_cg_apply_spec_residency_bonus.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.mflash_cg_post_phase1_select.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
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
    lib.mflash_cg_finish_and_pack_v4.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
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
    lib.mflash_cg_set_fp8_lut(np.ascontiguousarray(lut_u16, dtype=np.uint16).ctypes.data)
    return lib


def alloc_aligned_u8(n_bytes: int):
    raw = np.empty(n_bytes + 4096, dtype=np.uint8)
    off = (4096 - (raw.ctypes.data % 4096)) % 4096
    return raw, raw[off : off + n_bytes]


class MFlashV3ExactController:
    def __init__(
        self, model_runner, lib, ssd_path: bytes, num_ssd_blocks: int, max_logical_blks: int,
        hbm_slots: int, exact_mode: bool, use_lookahead: bool, adapters: dict,
        victim_gib: float = 0.0, k_pre: int = 384, spec_bonus: float = 0.0, max_spec_ssd: int = 0,
        max_gap_p1: int = -1, max_gap_p2: int = -1,
        capture_topk_debug: bool = False, dual_graph_max_bs: int = 16, mode5_direct_max_bs: int = 7,
    ):
        self.model_runner = model_runner
        self.lib = lib
        self.ssd_path = ssd_path
        self.num_ssd_blocks = int(num_ssd_blocks)
        self.max_logical_blks = int(max_logical_blks)
        self.hbm_slots = int(hbm_slots)
        self.exact_mode = bool(exact_mode)
        self.use_lookahead = bool(use_lookahead)
        self.adapters = adapters or {}
        self.victim_gib = float(victim_gib)
        self.k_pre = int(k_pre)
        self.spec_bonus = float(spec_bonus)
        self.max_spec_ssd = int(max_spec_ssd)
        self.offload_active = True
        self._capture_spec_enabled = bool(self.use_lookahead)
        self.dual_graph_max_bs = int(dual_graph_max_bs)
        self.mode5_direct_max_bs = int(mode5_direct_max_bs)
        self.record_topk_debug = bool(capture_topk_debug)
        self.debug_topk_buf = torch.full((10, MAX_ACTIVE_SLOTS, 512), -1, dtype=torch.int32, device="cuda")
        self._last_cg_pack = {}

        self.layers = model_runner.model.model.layers
        self.full_backend = model_runner.attn_backend.full_attn_backend
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            _resolve_trtllm_sparse_decode,
            _resolve_flash_attn_varlen_func,
        )
        self.trtllm_decode = _resolve_trtllm_sparse_decode()
        self.fa_func = _resolve_flash_attn_varlen_func()
        assert self.trtllm_decode is not None, "Expected SM120 trtllm_decode"

        self.hbm_pool_u8 = torch.zeros((self.hbm_slots, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
        self.tail_kv = torch.zeros((MAX_ACTIVE_SLOTS, 10, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
        # Probe exact d_page_table + metadata VRAM before pre-zeroing disk
        tmp_probe = torch.empty((10 * self.max_logical_blks + 4 * 1024 * 1024,), dtype=torch.int32, device="cuda")
        del tmp_probe
        torch.cuda.empty_cache()

        prezero_ssd_file_safely(self.ssd_path, self.num_ssd_blocks)
        torch.cuda.synchronize()
        victim_bytes = int(round(self.victim_gib * (1024.0 ** 3)))
        self.eng = lib.mflash_cg_create_v3(
            self.ssd_path, self.num_ssd_blocks, self.hbm_pool_u8.data_ptr(),
            self.hbm_slots, self.tail_kv.data_ptr(),
            1 if self.use_lookahead else 0, self.max_logical_blks, victim_bytes,
        )
        if not self.eng:
            self.hbm_pool_u8 = None
            self.tail_kv = None
            torch.cuda.empty_cache()
            raise RuntimeError("CUDA_OOM: mflash_cg_create_v3 failed")

        self.next_expected_tokens = 16384
        self.force_spill = 0
        self.active_mode = 0
        lib.mflash_cg_set_mode(self.eng, 0)
        lib.mflash_cg_set_residency_bonus(self.eng, ctypes.c_float(0.0))
        lib.mflash_cg_set_spec_params(
            self.eng, ctypes.c_int32(self.k_pre), ctypes.c_float(self.spec_bonus), ctypes.c_uint32(self.max_spec_ssd)
        )
        lib.mflash_cg_set_io_params(self.eng, ctypes.c_int32(int(max_gap_p1)), ctypes.c_int32(int(max_gap_p2)))

        pool = model_runner.token_to_kv_pool
        ks0 = pool.get_qsa_key_state_buffer(QSA_LAYERS[0])
        self.dummy_key_state = torch.zeros(
            (MAX_ACTIVE_SLOTS, ks0.shape[1] * ks0.shape[2]), dtype=ks0.dtype, device="cuda"
        )
        self.dummy_rope_pos = torch.zeros((MAX_ACTIVE_SLOTS, 3), dtype=torch.int64, device="cuda")
        self.dummy_cache_loc = torch.arange(MAX_ACTIVE_SLOTS, dtype=torch.int64, device="cuda")
        self.dummy_qk_buf = torch.zeros((10, MAX_ACTIVE_SLOTS, 640), dtype=torch.bfloat16, device="cuda")
        self.qsa_comp_dtype = pool.qsa_compressed_dtype
        self.rope_axis_maps = {
            lid: self.layers[lid].indexer._rope_axis_map(torch.device("cuda")) for lid in QSA_LAYERS
        }

        self.global_req_epoch = 0
        self.slot_to_greq = {}
        self._host_raw = None
        self._host_aligned = None
        self._chunk_gpu_k = None
        self._chunk_gpu_v = None

        self._install_hooks()

    def set_spec_params(self, k_pre: int, spec_bonus: float, max_spec_ssd: int):
        self.k_pre = int(k_pre)
        self.spec_bonus = float(spec_bonus)
        self.max_spec_ssd = int(max_spec_ssd)
        self.lib.mflash_cg_set_spec_params(
            self.eng, ctypes.c_int32(self.k_pre), ctypes.c_float(self.spec_bonus), ctypes.c_uint32(self.max_spec_ssd)
        )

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

    def release_chunk_scratch(self):
        self._chunk_gpu_k = None
        self._chunk_gpu_v = None
        torch.cuda.empty_cache()

    def reset_for_new_workload(self):
        if self.eng:
            self.lib.mflash_cg_reset_all(self.eng)
        if self.tail_kv is not None:
            self.tail_kv.zero_()
        self.slot_to_greq.clear()

    def reset_stats(self):
        self.lib.mflash_cg_reset_stats(self.eng)

    def prepare_decode(self, req_slots_np, reserve_decode_blks=64):
        arr = np.ascontiguousarray(req_slots_np, dtype=np.int32)
        self.active_mode = int(
            self.lib.mflash_cg_prepare_decode(
                self.eng, arr.ctypes.data, len(arr), int(reserve_decode_blks),
                int(self.force_spill), 1 if self.exact_mode else 0,
            )
        )
        return self.active_mode

    def get_stats(self, timed_steps: int = 1):
        u64 = np.zeros(16, dtype=np.uint64)
        f64 = np.zeros(4, dtype=np.float64)
        self.lib.mflash_cg_get_stats_v3(self.eng, u64.ctypes.data, f64.ctypes.data)
        (
            lookups, p2_hits, ssd_misses, victim_hits, evictions, flushes,
            wait_ns, flags, extra, spec_ssd, delta_ssd, spec_vhit, delta_vhit,
            vslots_tot, k_pre, max_spec_ssd,
        ) = [int(x) for x in u64]
        timeout_flag = (flags >> 32) & 0xFFFFFFFF
        fixed_buf = flags & 0xFFFFFFFF
        mode_now = (extra >> 32) & 0xFFFFFFFF
        spans = extra & 0xFFFFFFFF
        steps = max(1, int(timed_steps))
        return {
            "lookups": lookups,
            "phase2_hits": p2_hits,
            "ssd_misses": ssd_misses,
            "victim_hits": victim_hits,
            "spec_ssd_misses": spec_ssd,
            "delta_ssd_misses": delta_ssd,
            "spec_victim_hits": spec_vhit,
            "delta_victim_hits": delta_vhit,
            "hit_rate": 1.0 if (mode_now == 3 or lookups == 0) else (1.0 - (ssd_misses / lookups)),
            "hbm_only_hit_rate": 1.0 if (mode_now == 3 or lookups == 0) else (1.0 - ((ssd_misses + victim_hits) / lookups)),
            "victim_hit_rate": 0.0 if (ssd_misses + victim_hits == 0) else (victim_hits / (ssd_misses + victim_hits)),
            "mb_per_step": (ssd_misses * 4096.0) / (steps * 1e6),
            "evictions": evictions,
            "flushes": flushes,
            "gpu_wait_ms": wait_ns / 1e6,
            "gpu_wait_per_step_ms": (wait_ns / 1e6) / steps,
            "bg_lru_ms": float(f64[0]) / 1e3,
            "bg_uring_ms": float(f64[1]) / 1e3,
            "bg_flush_ms": float(f64[2]) / 1e3,
            "victim_gib_alloc": float(f64[3]),
            "timeout_flag": timeout_flag,
            "fixed_buf": fixed_buf,
            "mode": mode_now,
            "spans": spans,
            "k_pre": k_pre,
            "max_spec_ssd": max_spec_ssd,
            "spec_bonus": self.spec_bonus,
        }

    def destroy(self):
        if getattr(self, "eng", None):
            self.lib.mflash_cg_destroy(self.eng)
            self.eng = None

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

        # 1. Layer L-3 Speculative Lookahead (captured ONLY in spill graph when _capture_spec_enabled=True)
        for lid, layer in enumerate(self.layers):
            if ctrl.use_lookahead:
                target_lid = lid + 3
                if target_lid in QSA_TO_IDX and target_lid in ctrl.adapters:
                    orig_ffn_prep = layer.ffn_boundary.prepare

                    @functools.wraps(orig_ffn_prep)
                    def wrap_ffn_prep(
                        hidden_states, forward_batch,
                        _orig=orig_ffn_prep, _tgt=target_lid, _q_idx=QSA_TO_IDX[target_lid]
                    ):
                        out = _orig(hidden_states, forward_batch)
                        if ctrl.offload_active and ctrl._capture_spec_enabled and forward_batch.forward_mode.is_decode():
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
                            comp_cache, page_table, _, max_model_len = idx_meta.get_decode_mqa_inputs(_tgt)
                            idx_mod = ctrl.layers[_tgt].indexer
                            q_heads_padded = ((idx_mod.index_n_heads + 7) // 8) * 8

                            q_base = idx_mod.index_qk_proj(h_la)[0][:, :512]
                            q_raw_bf16 = ctrl.adapters[_tgt](h_la, q_base)
                            qk_buf = ctrl.dummy_qk_buf[_q_idx, :bs]
                            qk_buf[:, :512] = q_raw_bf16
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
                            logits = qsa_mqa_decode(
                                q_pred, comp_cache, page_table, pre_comp_lens, max_model_len,
                                min_scored_len=idx_mod.block_topk,
                            )
                            st = torch.cuda.current_stream().cuda_stream
                            ctrl.lib.mflash_cg_apply_spec_residency_bonus(
                                ctrl.eng, _q_idx, bs, logits.shape[1],
                                logits.data_ptr(), pre_comp_lens.data_ptr(), row_reqs.data_ptr(), st,
                            )
                            blk512 = fast_topk(logits, pre_comp_lens, topk=idx_mod.block_topk, row_starts=None)
                            ctrl.lib.mflash_cg_post_phase1_select(
                                ctrl.eng, _q_idx, bs, logits.shape[1],
                                logits.data_ptr(), blk512.data_ptr(), pre_comp_lens.data_ptr(),
                                row_reqs.data_ptr(), idx_meta.sequence_lengths[:bs].to(torch.int32).data_ptr(), st,
                            )
                        return out

                    layer.ffn_boundary.prepare = wrap_ffn_prep

            # 2. Layer L Indexer: ALWAYS exact delta=0.0 in --exact mode!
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
                    if not ctrl.offload_active or not forward_batch.forward_mode.is_decode():
                        return _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)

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
                    comp_cache, page_table, comp_lens, max_model_len = indexer_metadata.get_decode_mqa_inputs(_lid)
                    # Strictly delta = 0.0 native QSA Indexer selection (identical to orig_idx_fwd)
                    return _idx.select_decode_tokens(
                        q, comp_cache, page_table, comp_lens, max_model_len,
                        logical_positions, indexer_metadata.get_seqlens_int32()[:num_valid],
                        defer_expansion=True,
                    )

                idx_mod._forward_impl = wrap_idx_fwd

        # 3. Hook _forward_trtllm_sparse (Phase 2 / Sync / Mode 3)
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
                    trtllm_decode, new_kv=new_kv, kv_scales=kv_scales
                )
            q_idx = QSA_TO_IDX[layer.layer_id]
            batch, topk = topk_indices.shape
            if ctrl.record_topk_debug:
                ctrl.debug_topk_buf[q_idx, :batch].copy_(topk_indices)

            compress_ratio = fb.compress_ratio
            topk_exp = topk * compress_ratio + compress_ratio - 1
            page = 32
            pages_per_row = (topk_exp + page - 1) // page
            stride = pages_per_row * page
            device = q.device
            sequence_lens = metadata.sequence_lengths
            valid_counts = metadata.fa2_valid_counts if metadata.is_cuda_graph else torch.empty(batch, dtype=torch.int32, device=device)
            cu_strided, block_tables = fb._get_trtllm_sparse_tables(batch, pages_per_row, page, device)
            capacity_rows = fb._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
            num_kv_heads = k_buffer.shape[1]
            head_dim = k_buffer.shape[2]
            packed_k, packed_v = fb._get_fa2_scratch(max(capacity_rows, batch) * stride, num_kv_heads, head_dim, q.dtype, device)
            k_new, v_new, _, _ = new_kv
            row_requests = (metadata.row_req_pool_indices if metadata.row_req_pool_indices is not None else forward_batch.req_pool_indices).to(torch.int32)
            sequence_lens = sequence_lens.to(torch.int32)

            st = torch.cuda.current_stream().cuda_stream
            ctrl.lib.mflash_cg_post_prefetch(
                ctrl.eng, q_idx, 1, batch, topk_indices.shape[1],
                topk_indices.data_ptr(), row_requests.data_ptr(),
                sequence_lens.data_ptr(), st,
            )
            spec_fork = 1 if (ctrl.use_lookahead and ctrl._capture_spec_enabled) else 0
            if ctrl.record_topk_debug and q_idx == 9:
                ctrl._last_cg_pack[(batch, spec_fork)] = (
                    packed_k, packed_v, valid_counts, stride, num_kv_heads, head_dim
                )
            ctrl.lib.mflash_cg_finish_and_pack_v4(
                ctrl.eng, q_idx, batch, stride, spec_fork,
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

        # 4. Exact Prefill (_forward_extend) with wider sub_q=1024 tiles at >128K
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

            if not any(prefix_lens):
                cu_seqlens_q = F.pad(
                    forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(0), (1, 0)
                ).contiguous()
                k_fp8 = k[:num_valid_rows].to(torch.float8_e4m3fn).to(q3.dtype).contiguous()
                v_fp8 = v[:num_valid_rows].to(torch.float8_e4m3fn).to(q3.dtype).contiguous()
                output = sparse_gqa_fwd_interface_triton(
                    q3.contiguous(),
                    k_fp8,
                    v_fp8,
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
                if tot <= 131072:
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
                    sk[p_len:tot].copy_(k[:c_len].reshape(c_len, 2, 256).to(torch.float8_e4m3fn).to(q3.dtype))
                    sv[p_len:tot].copy_(v[:c_len].reshape(c_len, 2, 256).to(torch.float8_e4m3fn).to(q3.dtype))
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

            off = 0
            for r_slot, ext_l, pre_l in zip(req_slots, extend_lens, prefix_lens):
                assert r_slot < MAX_ACTIVE_SLOTS, f"r_slot={r_slot} >= MAX_ACTIVE_SLOTS={MAX_ACTIVE_SLOTS}"
                if q_idx == 0 and pre_l == 0:
                    ctrl.global_req_epoch += 1
                    ctrl.slot_to_greq[r_slot] = ctrl.global_req_epoch
                    ctrl.tail_kv[r_slot].zero_()
                    ctrl.lib.mflash_cg_register_request(
                        ctrl.eng, r_slot, ctrl.global_req_epoch, max(ext_l + 512, ctrl.next_expected_tokens + 512)
                    )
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
                    h_buf = ctrl._ensure_host_buf(n_full * 4096)
                    h_buf[:] = blks.reshape(-1).cpu().numpy()
                    rc = ctrl.lib.mflash_cg_write_prefill_blocks(
                        ctrl.eng, r_slot, greq, q_idx, start_blk, n_full, h_buf.ctypes.data, blks.data_ptr()
                    )
                    assert rc == 0, f"write_prefill_blocks rc={rc}"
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
                            ctrl.lib.mflash_cg_add_prefill_hotness(
                                ctrl.eng, r_slot, q_idx, cnts_np.ctypes.data, n_tot_blks, w
                            )
                off += ext_l

            return fb._pad_extend_output(output, num_output_rows)

        fb._forward_extend = wrap_extend


def install_dual_mode_graph_patch(ctrl: MFlashV3ExactController):
    """Capture both Mode 3 (no L-3) and Mode 4 (with L-3) graphs for bs <= 16 inside FullCudaGraphBackend."""
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

    orig_cap = FullCudaGraphBackend.capture_one
    orig_can = FullCudaGraphBackend.can_run
    orig_rep = FullCudaGraphBackend.replay

    @functools.wraps(orig_cap)
    def wrap_cap(self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
        bs_sz = getattr(shape_key, "size", 999)
        if ctrl.use_lookahead and bs_sz <= ctrl.dual_graph_max_bs:
            ctrl._capture_spec_enabled = False
            orig_cap(self, (shape_key, "res"), forward_fn, capture_inputs=capture_inputs, post_warmup_hook=post_warmup_hook)
            if post_warmup_hook is not None:
                post_warmup_hook()
        ctrl._capture_spec_enabled = bool(ctrl.use_lookahead)
        return orig_cap(self, shape_key, forward_fn, capture_inputs=capture_inputs, post_warmup_hook=post_warmup_hook)

    @functools.wraps(orig_can)
    def wrap_can(self, forward_batch, shape_key):
        bs_sz = getattr(shape_key, "size", 999)
        use_res = (ctrl.active_mode in (1, 3)) or (ctrl.active_mode == 5 and bs_sz <= ctrl.mode5_direct_max_bs)
        if use_res and (shape_key, "res") in self._graphs:
            return True
        return orig_can(self, forward_batch, shape_key)

    @functools.wraps(orig_rep)
    def wrap_rep(self, shape_key, static_forward_batch, **kwargs):
        bs_sz = getattr(shape_key, "size", 999)
        use_res = (ctrl.active_mode in (1, 3)) or (ctrl.active_mode == 5 and bs_sz <= ctrl.mode5_direct_max_bs)
        if use_res and (shape_key, "res") in self._graphs:
            return orig_rep(self, (shape_key, "res"), static_forward_batch, **kwargs)
        return orig_rep(self, shape_key, static_forward_batch, **kwargs)

    FullCudaGraphBackend.capture_one = wrap_cap
    FullCudaGraphBackend.can_run = wrap_can
    FullCudaGraphBackend.replay = wrap_rep


def apply_mflash_v3_patches(
    holder: dict, lib, ssd_path: bytes, num_ssd_blocks: int, max_logical_blks: int,
    hbm_slots: int, exact_mode: bool, use_lookahead: bool, adapters: dict,
    victim_gib: float = 0.0, k_pre: int = 384, spec_bonus: float = 0.0,
    max_spec_ssd: int = 0, max_gap_p1: int = -1, max_gap_p2: int = -1,
    force_spill: int = 0, dual_graph: bool = True,
    capture_topk_debug: bool = False, dual_graph_max_bs: int = 16, mode5_direct_max_bs: int = 7,
):
    from sglang.srt.mem_cache.memory_pool import NoOpMHATokenToKVPool
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
    from sglang.srt.model_executor.model_runner import ModelRunner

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

    orig_init_cg = ModelRunner.init_cuda_graphs

    @functools.wraps(orig_init_cg)
    def patched_init_cg(self, capture_decode_cuda_graph: bool = True):
        ctrl = MFlashV3ExactController(
            self, lib, ssd_path=ssd_path, num_ssd_blocks=num_ssd_blocks, max_logical_blks=max_logical_blks,
            hbm_slots=hbm_slots, exact_mode=exact_mode, use_lookahead=use_lookahead, adapters=adapters,
            victim_gib=victim_gib, k_pre=k_pre, spec_bonus=spec_bonus, max_spec_ssd=max_spec_ssd,
            max_gap_p1=max_gap_p1, max_gap_p2=max_gap_p2,
            capture_topk_debug=capture_topk_debug, dual_graph_max_bs=dual_graph_max_bs,
            mode5_direct_max_bs=mode5_direct_max_bs,
        )
        ctrl.force_spill = int(force_spill)
        holder["ctrl"] = ctrl
        if dual_graph and use_lookahead:
            install_dual_mode_graph_patch(ctrl)
        orig_init_cg(self, capture_decode_cuda_graph=capture_decode_cuda_graph)

    ModelRunner.init_cuda_graphs = patched_init_cg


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


def make_req(Req, SamplingParams, rid, tok_ids, max_new=80):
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


def chunked_prefill_req(runner, Req, SamplingParams, rid, tok_ids, chunk_size, max_new):
    n = len(tok_ids)
    c0 = min(chunk_size, n)
    req = make_req(Req, SamplingParams, rid, tok_ids[:c0], max_new=max_new)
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


def run_64step_trace(runner, ctrl, hbm_spy_buf, Req, SamplingParams, prompts, bs, ctx, chunk_size=4096):
    runner.clear()
    if ctrl:
        ctrl.reset_for_new_workload()
        ctrl.release_chunk_scratch()
        ctrl.next_expected_tokens = ctx
        ctrl.record_topk_debug = True
    torch.cuda.empty_cache()

    csize = chunk_size
    nxt_list = []
    acc_batch = None
    first_logits_list = []
    for r in range(bs):
        nxt_r, ext_logits, b_r = chunked_prefill_req(runner, Req, SamplingParams, r, prompts[r], chunk_size=csize, max_new=72)
        nxt_list.append(nxt_r.reshape(1))
        first_logits_list.append(ext_logits.float().cpu())
        if acc_batch is None:
            acc_batch = b_r
        else:
            acc_batch.merge_batch(b_r)
    torch.cuda.synchronize()
    if ctrl:
        ctrl.release_chunk_scratch()
        res_blks = 32 if bs >= 40 else 64
        ctrl.prepare_decode(acc_batch.req_pool_indices[:bs].cpu().numpy().astype(np.int32), reserve_decode_blks=res_blks)
        ctrl.reset_stats()

    nxt = torch.cat(nxt_list, dim=0)
    gen_tokens = [[int(nxt[b].item())] for b in range(bs)]
    step0_dec_logits = None
    topk_trace = []

    for step in range(64):
        nxt, dec_logits = runner.decode(nxt, acc_batch)
        torch.cuda.synchronize()
        if step == 0:
            step0_dec_logits = dec_logits.float().cpu().clone()
        buf = ctrl.debug_topk_buf if ctrl is not None else hbm_spy_buf
        topk_trace.append(buf[:, :bs, :].cpu().clone())
        if step < 63:
            nxt_l = nxt.tolist()
            for b in range(bs):
                gen_tokens[b].append(int(nxt_l[b]))

    st = ctrl.get_stats(timed_steps=64) if ctrl else {}
    if ctrl:
        ctrl.lib.mflash_cg_set_mode(ctrl.eng, 0)
        ctrl.reset_for_new_workload()
    runner.clear()
    return {
        "ctx": ctx,
        "bs": bs,
        "mode": st.get("mode", -1),
        "gen_tokens": gen_tokens,
        "ext_logits": torch.cat(first_logits_list, dim=0),
        "dec0_logits": step0_dec_logits,
        "topk_trace": torch.stack(topk_trace, dim=0),  # [64, 10, bs, 512]
        "stats": st,
    }


def compare_traces(ref: dict, cand: dict) -> dict:
    assert ref["ctx"] == cand["ctx"] and ref["bs"] == cand["bs"]
    bs = ref["bs"]
    t_ref = ref["topk_trace"]  # [64, 10, bs, 512]
    t_cand = cand["topk_trace"]
    recalls = []
    exact_layer_steps = 0
    total_layer_steps = 0
    for s in range(64):
        for q in range(10):
            for b in range(bs):
                s_ref = set(x for x in t_ref[s, q, b].tolist() if x >= 0)
                s_cnd = set(x for x in t_cand[s, q, b].tolist() if x >= 0)
                total_layer_steps += 1
                if s_ref == s_cnd:
                    exact_layer_steps += 1
                recalls.append(len(s_ref & s_cnd) / max(1, len(s_ref)))

    tok_matches = 0
    tok_total = 0
    for b in range(bs):
        for a, c in zip(ref["gen_tokens"][b], cand["gen_tokens"][b]):
            tok_total += 1
            if a == c:
                tok_matches += 1

    ext_diff = float((ref["ext_logits"] - cand["ext_logits"]).abs().max().item())
    dec0_diff = float((ref["dec0_logits"] - cand["dec0_logits"]).abs().max().item())
    return {
        "ctx": ref["ctx"],
        "bs": bs,
        "cand_mode": cand["mode"],
        "topk_recall_mean": float(np.mean(recalls)),
        "topk_recall_min": float(np.min(recalls)),
        "exact_topk_layer_steps": f"{exact_layer_steps}/{total_layer_steps}",
        "greedy_token_matches": f"{tok_matches}/{tok_total}",
        "greedy_parity": (tok_matches == tok_total),
        "ext_logits_max_abs_diff": ext_diff,
        "dec0_logits_max_abs_diff": dec0_diff,
        "stats": cand.get("stats", {}),
    }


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
        "stats": st,
    }


def run_single_cell_perf(runner, ctrl, Req, SamplingParams, prompts, ctx, bs, chunk_size=4096, warmup=6, steps=40):
    runner.clear()
    if ctrl:
        ctrl.reset_for_new_workload()
        ctrl.release_chunk_scratch()
        ctrl.next_expected_tokens = ctx
    torch.cuda.empty_cache()

    csize = chunk_size
    nxt_list = []
    acc_batch = None
    t_pf0 = time.perf_counter()
    for r in range(bs):
        nxt_r, _, b_r = chunked_prefill_req(runner, Req, SamplingParams, r, prompts[r], chunk_size=csize, max_new=64)
        nxt_list.append(nxt_r.reshape(1))
        if acc_batch is None:
            acc_batch = b_r
        else:
            acc_batch.merge_batch(b_r)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pf0

    if ctrl:
        ctrl.release_chunk_scratch()
        res_blks = 32 if bs >= 40 else 64
        ctrl.prepare_decode(acc_batch.req_pool_indices[:bs].cpu().numpy().astype(np.int32), reserve_decode_blks=res_blks)
    nxt = torch.cat(nxt_list, dim=0)

    if ctrl:
        ctrl.reset_stats()
    t_c0 = time.perf_counter()
    for _ in range(4):
        nxt, _ = runner.decode(nxt, acc_batch)
    torch.cuda.synchronize()
    cold_ms = ((time.perf_counter() - t_c0) * 1000.0) / 4.0
    cold_st = ctrl.get_stats(timed_steps=4) if ctrl else {}

    rec = timed_decode(runner, ctrl, nxt, acc_batch, bs, warmup=warmup, steps=steps)
    rec["seq_len"] = ctx
    rec["prefill_s"] = prefill_s
    rec["live_kv_tokens"] = bs * ctx
    rec["qsa_kv_gb"] = (bs * ctx * 10240) / 1e9
    rec["cold_4step_ms"] = cold_ms
    rec["cold_stats"] = cold_st
    rec["status"] = "OK"

    if ctrl:
        ctrl.lib.mflash_cg_drain_flushes(ctrl.eng)
        ctrl.lib.mflash_cg_set_mode(ctrl.eng, 0)
        ctrl.reset_for_new_workload()
    runner.clear()
    return rec


def save_results_section(out_json: str, section: str, payload):
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    lock_path = out_json + ".lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        data = {}
        if os.path.exists(out_json):
            try:
                with open(out_json) as f:
                    data = json.load(f)
            except Exception:
                data = {}
        data[section] = payload
        tmp = out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, out_json)
        fcntl.flock(lf, fcntl.LOCK_UN)


def init_sglang_runner(
    max_total_tokens: int, max_reqs: int, bs_capture: list, tag: str,
    ctrl_kwargs: dict = None, install_hbm_spy: bool = False, disable_cuda_graph: bool = False,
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
    hbm_spy_holder = {}
    if ctrl_kwargs is not None:
        lib = load_mflash_v3_lib(ctrl_kwargs.pop("so_path"))
        adapters = load_adapters(DEFAULT_ADAPTERS) if ctrl_kwargs.get("use_lookahead") else {}
        apply_mflash_v3_patches(holder, lib, adapters=adapters, **ctrl_kwargs)
    elif install_hbm_spy:
        from sglang.srt.model_executor.model_runner import ModelRunner
        orig_init_cg_spy = ModelRunner.init_cuda_graphs

        @functools.wraps(orig_init_cg_spy)
        def patched_init_cg_spy(self, capture_decode_cuda_graph: bool = True):
            hbm_spy_buf = torch.full((10, MAX_ACTIVE_SLOTS, 512), -1, dtype=torch.int32, device="cuda")
            hbm_spy_holder["buf"] = hbm_spy_buf
            fb = self.attn_backend.full_attn_backend
            orig_trtllm = fb._forward_trtllm_sparse

            @functools.wraps(orig_trtllm)
            def spy_trtllm(q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices, trtllm_decode, new_kv=None, kv_scales=None):
                if forward_batch.forward_mode.is_decode() and new_kv is not None:
                    q_idx = QSA_TO_IDX[layer.layer_id]
                    hbm_spy_buf[q_idx, : topk_indices.shape[0]].copy_(topk_indices)
                return orig_trtllm(q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices, trtllm_decode, new_kv=new_kv, kv_scales=kv_scales)

            fb._forward_trtllm_sparse = spy_trtllm
            orig_init_cg_spy(self, capture_decode_cuda_graph=capture_decode_cuda_graph)

        ModelRunner.init_cuda_graphs = patched_init_cg_spy

    server_args = ServerArgs(
        model_path="/model",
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
        max_total_tokens=None if ctrl_kwargs is None else max_total_tokens,
        max_running_requests=max_reqs,
        cuda_graph_config=None if disable_cuda_graph else CudaGraphConfig.from_dict(
            {Phase.DECODE: {"backend": "full", "max_bs": max(bs_capture), "bs": bs_capture}, Phase.PREFILL: {"backend": "disabled"}}
        ),
        log_level="warning",
    )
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

    runner, _ = load_model(server_args, port_args, gpu_id=0, tp_rank=0)
    ctrl = holder.get("ctrl")
    hbm_spy_buf = hbm_spy_holder.get("buf")

    return runner, ctrl, hbm_spy_buf, Req, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--action",
        choices=["parity_ref", "parity_m0", "parity_check", "parity_shadow", "parity_snapshot", "parity_cg", "tune", "ab_io", "bench_ctx", "bench_bs", "bench_bs_cell"],
        required=True,
    )
    parser.add_argument("--variant", choices=["exact_v0", "exact_v4", "exact_v8", "exact_v16", "exact_v20", "exact_v24", "m0_exact"], default="exact_v0")
    parser.add_argument("--ssd-path", type=str, default="/nvme_tmp/exact_v3.bin")
    parser.add_argument("--so-path", type=str, default=DEFAULT_SO)
    parser.add_argument("--out-json", type=str, default=DEFAULT_OUT)
    parser.add_argument("--hbm-slots", type=int, default=624640)
    parser.add_argument("--victim-gib", type=float, default=0.0)
    parser.add_argument("--k-pre", type=int, default=384)
    parser.add_argument("--spec-bonus", type=float, default=0.0)
    parser.add_argument("--max-spec-ssd", type=int, default=0)
    parser.add_argument("--max-gap-p1", type=int, default=-1)
    parser.add_argument("--max-gap-p2", type=int, default=-1)
    parser.add_argument("--bs-cell", type=int, default=48)
    parser.add_argument("--mode5-direct-max-bs", type=int, default=104)
    parser.add_argument("--disable-lookahead", action="store_true")
    parser.add_argument("--tune-tag", type=str, default="")
    parser.add_argument("--ctx-list", type=str, default="")
    parser.add_argument("--bs-list", type=str, default="")
    parser.add_argument("--parity-scope", choices=["hbm", "m0", "all"], default="all")
    args = parser.parse_args()

    with open("/work/cache/eval_data/eval_ppl.json") as f:
        ppl_data = json.load(f)
    with open("/work/cache/eval_data/train_distill.json") as f:
        distill_data = json.load(f)

    if args.action == "parity_ref":
        runner, ctrl, hbm_spy_buf, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=260000, max_reqs=8, bs_capture=[1, 4], tag="qwen4_parity_hbm",
            ctrl_kwargs=None, install_hbm_spy=True,
        )
        refs = {}
        for ctx in [16384, 65536, 131072, 229376]:
            prompts = build_long_prompts(ppl_data + distill_data, 1, ctx)
            refs[f"{ctx}x1"] = run_64step_trace(runner, None, hbm_spy_buf, Req, SamplingParams, prompts, 1, ctx)
            print(f"[parity_ref] {ctx}x1 done", flush=True)
        prompts_32x4 = build_long_prompts(ppl_data + distill_data, 4, 32768)
        refs["32768x4"] = run_64step_trace(runner, None, hbm_spy_buf, Req, SamplingParams, prompts_32x4, 4, 32768)
        print("[parity_ref] 32768x4 done", flush=True)
        torch.save(refs, "/nvme_tmp/parity_hbm_ref.pt")
        return

    if args.action == "parity_m0":
        max_toks = 1064960
        max_lblk = 270000
        num_ssd = 2750000
        runner, ctrl, _, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks, max_reqs=4, bs_capture=[1], tag="qwen4_parity_m0",
            ctrl_kwargs={
                "so_path": args.so_path, "ssd_path": args.ssd_path.encode(),
                "num_ssd_blocks": num_ssd, "max_logical_blks": max_lblk,
                "hbm_slots": args.hbm_slots, "exact_mode": True, "use_lookahead": False,
                "victim_gib": 0.0, "force_spill": 1, "dual_graph": False,
                "capture_topk_debug": True,
            },
        )
        refs = {}
        for ctx in [262144, 524288, 1048064]:
            prompts = build_long_prompts(ppl_data + distill_data, 1, ctx)
            refs[f"{ctx}x1"] = run_64step_trace(runner, ctrl, None, Req, SamplingParams, prompts, 1, ctx)
            print(f"[parity_m0] {ctx}x1 done", flush=True)
        torch.save(refs, "/nvme_tmp/parity_m0_ref.pt")
        ctrl.destroy()
        return

    if args.action == "parity_shadow":
        from sglang.srt.layers.attention.qsa.fused_kv import fused_kv_prepare
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import _resolve_trtllm_sparse_decode
        from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode
        from sglang.kernels.ops.attention.fast_topk import fast_topk
        from sglang.kernels.ops.attention.qsa_indexer import qsa_index_q_norm_rope_store
        from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata

        lib = load_mflash_v3_lib(args.so_path)
        adapters = load_adapters(DEFAULT_ADAPTERS)
        # Keep Pure HBM mem_fraction lower so shadow 580K-slot MFlash pool fits in remaining VRAM
        from sglang.benchmark.one_batch import _init_process_global_configs, _set_envs_and_config, declare_resolution, load_model
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.server_args import PortArgs, ServerArgs

        server_args = ServerArgs(
            model_path="/model", trust_remote_code=True, tp_size=1, dtype="bfloat16",
            kv_cache_dtype="fp8_e4m3", qsa_indexer_dtype="fp8_e4m3",
            linear_attn_prefill_backend="flashinfer", linear_attn_decode_backend="flashinfer",
            mamba_ssm_dtype="bfloat16", ple_offload_embedding=True,
            disable_radix_cache=True, disable_cuda_graph=True,
            mem_fraction_static=0.89, max_total_tokens=232000, max_running_requests=8,
            log_level="warning",
        )
        declare_resolution(server_args, "qwen4_parity_shadow")
        server_args.resolve_once()
        _set_envs_and_config(server_args)
        port_args = PortArgs.init_new(server_args)
        publish(server_args, role="scheduler", ranks=SpawnRanks(world_rank=spawn_world_rank(server_args, tp_rank=0, pp_rank=0), gpu_id=0))
        _init_process_global_configs()
        runner, _ = load_model(server_args, port_args, gpu_id=0, tp_rank=0)
        mr = runner.torch_runner
        fb = mr.attn_backend.full_attn_backend
        trtllm_decode = _resolve_trtllm_sparse_decode()

        shadow_slots = 576000
        shadow_max_lblk = 60000
        shadow_num_ssd = 640000
        hbm_pool_u8 = torch.zeros((shadow_slots, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
        tail_kv_u8 = torch.zeros((MAX_ACTIVE_SLOTS, 10, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
        prezero_ssd_file_safely(args.ssd_path.encode(), shadow_num_ssd)

        shadow_state = {"eng": None, "active": False, "use_p1": False, "stats": None, "fb": fb, "mr": mr}

        pool_kv = mr.token_to_kv_pool
        ks0 = pool_kv.get_qsa_key_state_buffer(QSA_LAYERS[0])
        dummy_ks = torch.zeros((MAX_ACTIVE_SLOTS, ks0.shape[1] * ks0.shape[2]), dtype=ks0.dtype, device="cuda")
        dummy_rp = torch.zeros((MAX_ACTIVE_SLOTS, 3), dtype=torch.int64, device="cuda")
        dummy_cl = torch.arange(MAX_ACTIVE_SLOTS, dtype=torch.int64, device="cuda")
        dummy_qk = torch.zeros((10, MAX_ACTIVE_SLOTS, 640), dtype=torch.bfloat16, device="cuda")
        rope_maps = {lid: mr.model.model.layers[lid].indexer._rope_axis_map(torch.device("cuda")) for lid in QSA_LAYERS}
        qsa_cdtype = pool_kv.qsa_compressed_dtype

        for target_lid in QSA_LAYERS:
            spec_lid = target_lid - 3
            lay = mr.model.model.layers[spec_lid]
            if hasattr(lay, "ffn_boundary") and hasattr(lay.ffn_boundary, "prepare"):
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
                        lib.mflash_cg_apply_spec_residency_bonus(eng, _q_idx, bs, lg.shape[1], lg.data_ptr(), pre_cl.data_ptr(), row_reqs.data_ptr(), st)
                        b512 = fast_topk(lg, pre_cl, topk=imod.block_topk, row_starts=None)
                        lib.mflash_cg_post_phase1_select(
                            eng, _q_idx, bs, lg.shape[1], lg.data_ptr(), b512.data_ptr(), pre_cl.data_ptr(),
                            row_reqs.data_ptr(), idx_meta.sequence_lengths[:bs].to(torch.int32).data_ptr(), st,
                        )
                    return out

                lay.ffn_boundary.prepare = wrap_sh_p1

        orig_trtllm = fb._forward_trtllm_sparse

        @functools.wraps(orig_trtllm)
        def shadow_trtllm(q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices, trtllm_decode_fn, new_kv=None, kv_scales=None):
            if not shadow_state["active"] or new_kv is None or not forward_batch.forward_mode.is_decode():
                return orig_trtllm(q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices, trtllm_decode_fn, new_kv=new_kv, kv_scales=kv_scales)

            # Save new_kv before orig_trtllm touches buffers (orig reads new_kv)
            k_new, v_new, _, _ = new_kv
            k_new_c = k_new.contiguous()
            v_new_c = v_new.contiguous()
            out_ref = orig_trtllm(q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices, trtllm_decode_fn, new_kv=new_kv, kv_scales=kv_scales)

            batch, topk = topk_indices.shape
            compress_ratio = fb.compress_ratio
            topk_exp = topk * compress_ratio + compress_ratio - 1
            page = 32
            pages_per_row = (topk_exp + page - 1) // page
            stride = pages_per_row * page
            capacity_rows = fb._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
            num_kv_heads = k_buffer.shape[1]
            head_dim = k_buffer.shape[2]
            pk_ref, pv_ref = fb._get_fa2_scratch(max(capacity_rows, batch) * stride, num_kv_heads, head_dim, q.dtype, q.device)
            pk_ref_c = pk_ref[: batch * stride].reshape(batch, stride, num_kv_heads, head_dim).clone()
            pv_ref_c = pv_ref[: batch * stride].reshape(batch, stride, num_kv_heads, head_dim).clone()
            vc_ref_c = metadata.fa2_valid_counts[:batch].clone() if metadata.fa2_valid_counts is not None else None
            # Actually fused_kv_prepare in eager writes into a fresh empty valid_counts inside orig_trtllm when not cuda graph; recompute ref vc or inspect!
            row_requests = (metadata.row_req_pool_indices if metadata.row_req_pool_indices is not None else forward_batch.req_pool_indices).to(torch.int32)
            seq_lens = metadata.sequence_lengths.to(torch.int32)
            # Re-read ref valid_counts cleanly from fused_kv_prepare formula or shadow_pk comparison:
            # Run shadow MFlashKV!
            eng = shadow_state["eng"]
            q_idx = QSA_TO_IDX[layer.layer_id]
            pk_sh = torch.empty_like(pk_ref_c)
            pv_sh = torch.empty_like(pv_ref_c)
            vc_sh = torch.empty(batch, dtype=torch.int32, device=q.device)
            st = torch.cuda.current_stream().cuda_stream
            lib.mflash_cg_post_prefetch(eng, q_idx, 1, batch, topk, topk_indices.data_ptr(), row_requests.data_ptr(), seq_lens.data_ptr(), st)
            lib.mflash_cg_finish_and_pack_v4(
                eng, q_idx, batch, stride, 1 if shadow_state["use_p1"] else 0,
                k_new_c.data_ptr(), v_new_c.data_ptr(),
                row_requests.data_ptr(), seq_lens.data_ptr(), pk_sh.data_ptr(), pv_sh.data_ptr(), vc_sh.data_ptr(), st,
            )
            _, block_tables = fb._get_trtllm_sparse_tables(batch, pages_per_row, page, q.device)
            kc = pk_sh.reshape(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
            vc = pv_sh.reshape(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
            key = (batch, q.shape[1], q.device)
            out_sh = trtllm_decode_fn(
                query=q.contiguous(), kv_cache=(kc, vc), workspace_buffer=fb._trtllm_workspace,
                block_tables=block_tables, seq_lens=vc_sh, max_seq_len=stride,
                bmm1_scale=layer.scaling, bmm2_scale=1.0, out_dtype=None, kv_cache_sf=None,
                multi_ctas_kv_counter_buffer=fb._trtllm_counters[key],
            ).reshape(q.shape[0], -1)

            sd = shadow_state["stats"]
            sd["layer_steps"] += 1
            max_dk = 0.0
            max_dv = 0.0
            vc_mism = 0
            for b in range(batch):
                nv = int(vc_sh[b].item())
                sl = int(seq_lens[b].item())
                qpos = sl - 1
                vc_exp = min(sl // 4, 512) * 4 + max(0, (qpos + 1) - ((qpos + 1) // 4) * 4)
                if nv != vc_exp:
                    vc_mism += 1
                if nv > 0:
                    dk = float((pk_ref_c[b, :nv].float() - pk_sh[b, :nv].float()).abs().max().item())
                    dv = float((pv_ref_c[b, :nv].float() - pv_sh[b, :nv].float()).abs().max().item())
                    if dk > max_dk: max_dk = dk
                    if dv > max_dv: max_dv = dv
            dout = float((out_ref.float() - out_sh.float()).abs().max().item())
            if max_dk > sd["max_dk"]: sd["max_dk"] = max_dk
            if max_dv > sd["max_dv"]: sd["max_dv"] = max_dv
            if dout > sd["max_dout"]: sd["max_dout"] = dout
            if vc_mism > 0 or max_dk > 0.0 or max_dv > 0.0 or dout > 0.0:
                sd["mismatches"] += 1
                if sd["mismatches"] <= 2:
                    for b in range(batch):
                        nv = int(vc_sh[b].item())
                        d_mask = (pk_ref_c[b, :nv].float() - pk_sh[b, :nv].float()).abs().amax(dim=(1, 2)) > 0
                        bad_i = d_mask.nonzero().flatten()[:5].tolist()
                        if bad_i:
                            print(f"  [dbg mismatch] q_idx={q_idx} b={b} nv={nv} bad_toks={bad_i} ref0={pk_ref_c[b, bad_i[0], 0, 0].item()} sh0={pk_sh[b, bad_i[0], 0, 0].item()} dout={dout}", flush=True)
            return out_ref

        fb._forward_trtllm_sparse = shadow_trtllm

        shadow_results = []
        raw_buf = [None]
        for label, sh_slots, vgib, fspill, use_la_shadow in [
            ("Mode3_resident", shadow_slots, 0.0, 0, False),
            ("Mode4_exact_v0_spill", 160000, 0.0, 1, True),
            ("Mode4_exact_v0.5_tritier_spill", 160000, 0.5, 1, True),
            ("Mode4_exact_v4_spill", 160000, 4.0, 1, True),
            ("Mode4_exact_v16_spill", 160000, 16.0, 1, True),
            ("Mode5_gpu_direct_v16", 160000, 16.0, 0, True),
            ("Mode5_gpu_direct_v16_nola", 160000, 16.0, 0, False),
        ]:
            if sh_slots != hbm_pool_u8.shape[0]:
                hbm_pool_u8 = None
                torch.cuda.empty_cache()
                hbm_pool_u8 = torch.zeros((sh_slots, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
            vbytes = int(round(vgib * (1024.0 ** 3)))
            eng = lib.mflash_cg_create_v3(
                args.ssd_path.encode(), shadow_num_ssd, hbm_pool_u8.data_ptr(),
                sh_slots, tail_kv_u8.data_ptr(), 1 if use_la_shadow else 0, shadow_max_lblk, vbytes,
            )
            assert eng, f"shadow create_v3 failed for {label}"
            lib.mflash_cg_set_residency_bonus(eng, ctypes.c_float(0.0))
            lib.mflash_cg_set_spec_params(eng, ctypes.c_int32(args.k_pre), ctypes.c_float(args.spec_bonus), ctypes.c_uint32(args.max_spec_ssd))
            shadow_state["eng"] = eng
            shadow_state["use_p1"] = use_la_shadow

            cases = (
                [(16384, 1), (65536, 1), (131072, 1), (229376, 1), (32768, 4)]
                if label in ("Mode3_resident", "Mode4_exact_v0_spill")
                else (
                    [(229376, 1), (32768, 4)]
                    if label in ("Mode5_gpu_direct_v16_nola", "Mode4_exact_v0.5_tritier_spill")
                    else [(65536, 1), (229376, 1), (32768, 4)]
                )
            )
            for ctx, bs in cases:
                runner.clear()
                lib.mflash_cg_set_mode(eng, 0)
                lib.mflash_cg_reset_all(eng)
                tail_kv_u8.zero_()
                shadow_state["active"] = False
                import gc
                gc.collect()
                torch.cuda.empty_cache()

                prompts = build_long_prompts(ppl_data + distill_data, bs, ctx)
                nxt_list = []
                acc_batch = None
                for r in range(bs):
                    nxt_r, _, b_r = chunked_prefill_req(runner, Req, SamplingParams, r, prompts[r], chunk_size=4096, max_new=72)
                    nxt_list.append(nxt_r.reshape(1))
                    if acc_batch is None:
                        acc_batch = b_r
                    else:
                        acc_batch.merge_batch(b_r)
                torch.cuda.synchronize()

                # Populate shadow engine with Pure HBM's EXACT quantized KV cache
                r_slots_np = acc_batch.req_pool_indices[:bs].cpu().numpy().astype(np.int32)
                n_full = ctx // 4
                n_rem = ctx % 4
                need_bytes = max(4096, n_full * 4096)
                if raw_buf[0] is None or raw_buf[0][1].nbytes < need_bytes:
                    raw_buf[0] = alloc_aligned_u8(need_bytes)
                h_arr = raw_buf[0][1][: n_full * 4096]
                for bi, rs in enumerate(r_slots_np):
                    rs_i = int(rs)
                    tok_locs = mr.req_to_token_pool.req_to_token[rs_i, :ctx].long()
                    lib.mflash_cg_register_request(eng, rs_i, bi + 1 + ctx, ctx + 512)
                    for q_idx, lid in enumerate(QSA_LAYERS):
                        kb = pool_kv.get_key_buffer(lid)[tok_locs].view(torch.uint8).reshape(ctx, 512)
                        vb = pool_kv.get_value_buffer(lid)[tok_locs].view(torch.uint8).reshape(ctx, 512)
                        if n_full > 0:
                            blks = torch.stack([kb[: n_full * 4].reshape(n_full, 4, 512), vb[: n_full * 4].reshape(n_full, 4, 512)], dim=2).contiguous()
                            h_arr[:] = blks.reshape(-1).cpu().numpy()
                            rc = lib.mflash_cg_write_prefill_blocks(eng, rs_i, bi + 1 + ctx, q_idx, 0, n_full, h_arr.ctypes.data, blks.data_ptr())
                            assert rc == 0
                        if n_rem > 0:
                            tail_kv_u8[rs_i, q_idx, :n_rem, 0].copy_(kb[n_full * 4 :].reshape(n_rem, 2, 256))
                            tail_kv_u8[rs_i, q_idx, :n_rem, 1].copy_(vb[n_full * 4 :].reshape(n_rem, 2, 256))
                mode_sel = lib.mflash_cg_prepare_decode(eng, r_slots_np.ctypes.data, bs, 64, fspill, 1)
                lib.mflash_cg_reset_stats(eng)

                shadow_state["stats"] = {"layer_steps": 0, "mismatches": 0, "max_dk": 0.0, "max_dv": 0.0, "max_dout": 0.0}
                shadow_state["active"] = True
                nxt = torch.cat(nxt_list, dim=0)
                for _ in range(64):
                    nxt, _ = runner.decode(nxt, acc_batch)
                torch.cuda.synchronize()
                shadow_state["active"] = False

                u64 = np.zeros(16, dtype=np.uint64)
                f64 = np.zeros(4, dtype=np.float64)
                lib.mflash_cg_get_stats_v3(eng, u64.ctypes.data, f64.ctypes.data)
                sd = shadow_state["stats"]
                rec = {
                    "variant": label,
                    "ctx": ctx,
                    "bs": bs,
                    "mode": int(mode_sel),
                    "layer_steps_checked": sd["layer_steps"],
                    "mismatches": sd["mismatches"],
                    "packed_k_max_abs_diff": sd["max_dk"],
                    "packed_v_max_abs_diff": sd["max_dv"],
                    "trtllm_out_max_abs_diff": sd["max_dout"],
                    "lookups": int(u64[0]),
                    "ssd_misses": int(u64[2]),
                    "victim_hits": int(u64[3]),
                }
                shadow_results.append(rec)
                print(f"[parity_shadow] {json.dumps(rec)}", flush=True)
                runner.clear()

            shadow_state["eng"] = None
            lib.mflash_cg_destroy(eng)

        save_results_section(args.out_json, "suite1_parity_shadow_vs_hbm", shadow_results)
        return

    if args.action == "parity_check":
        hbm_refs = torch.load("/nvme_tmp/parity_hbm_ref.pt", map_location="cpu") if args.parity_scope in ("hbm", "all") else {}
        m0_refs = torch.load("/nvme_tmp/parity_m0_ref.pt", map_location="cpu") if args.parity_scope in ("m0", "all") else {}
        max_toks = 1064960 if args.parity_scope in ("m0", "all") else 300000
        max_lblk = 270000 if args.parity_scope in ("m0", "all") else 80000
        num_ssd = 2750000 if args.parity_scope in ("m0", "all") else 900000
        runner, ctrl, _, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks, max_reqs=8, bs_capture=[1, 4], tag=f"qwen4_pchk_v{int(args.victim_gib)}",
            ctrl_kwargs={
                "so_path": args.so_path, "ssd_path": args.ssd_path.encode(),
                "num_ssd_blocks": num_ssd, "max_logical_blks": max_lblk,
                "hbm_slots": args.hbm_slots, "exact_mode": True, "use_lookahead": True,
                "victim_gib": args.victim_gib, "k_pre": args.k_pre, "spec_bonus": args.spec_bonus,
                "max_spec_ssd": args.max_spec_ssd, "force_spill": 0, "dual_graph": True,
                "capture_topk_debug": True,
            },
        )
        out_res = []
        if args.parity_scope in ("hbm", "all"):
            # 1. Compare <=229K against Pure HBM (Mode 3 normal + Mode 4 force_spill on 16K and 32Kx4)
            for key, ctx, bs, fspill in [
                ("16384x1", 16384, 1, 0),
                ("16384x1", 16384, 1, 1),
                ("65536x1", 65536, 1, 0),
                ("131072x1", 131072, 1, 0),
                ("229376x1", 229376, 1, 0),
                ("32768x4", 32768, 4, 0),
                ("32768x4", 32768, 4, 1),
            ]:
                ctrl.force_spill = fspill
                prompts = build_long_prompts(ppl_data + distill_data, bs, ctx)
                cand = run_64step_trace(runner, ctrl, None, Req, SamplingParams, prompts, bs, ctx)
                cmp_rec = compare_traces(hbm_refs[key], cand)
                cmp_rec["ref_type"] = "Pure_HBM"
                cmp_rec["force_spill"] = fspill
                cmp_rec["victim_gib"] = args.victim_gib
                out_res.append(cmp_rec)
                print(f"[parity vs HBM v={args.victim_gib}] {key} spill={fspill} | {json.dumps(cmp_rec)}", flush=True)

        if args.parity_scope in ("m0", "all"):
            # 2. Compare >=256K against m=0 exact reference
            ctrl.force_spill = 0
            for key, ctx in [("262144x1", 262144), ("524288x1", 524288), ("1048064x1", 1048064)]:
                prompts = build_long_prompts(ppl_data + distill_data, 1, ctx)
                cand = run_64step_trace(runner, ctrl, None, Req, SamplingParams, prompts, 1, ctx)
                cmp_rec = compare_traces(m0_refs[key], cand)
                cmp_rec["ref_type"] = "m0_exact"
                cmp_rec["force_spill"] = 0
                cmp_rec["victim_gib"] = args.victim_gib
                out_res.append(cmp_rec)
                print(f"[parity vs m0 v={args.victim_gib}] {key} | {json.dumps(cmp_rec)}", flush=True)

        sec = f"suite1_parity_{args.parity_scope}_v{int(args.victim_gib)}"
        save_results_section(args.out_json, sec, out_res)
        ctrl.destroy()
        return

    if args.action == "parity_snapshot":
        max_toks = 1064960
        max_lblk = 270000
        num_ssd = 2750000
        runner, ctrl, _, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks, max_reqs=4, bs_capture=[1], tag=f"qwen4_psnap_v{int(args.victim_gib)}",
            ctrl_kwargs={
                "so_path": args.so_path, "ssd_path": args.ssd_path.encode(),
                "num_ssd_blocks": num_ssd, "max_logical_blks": max_lblk,
                "hbm_slots": args.hbm_slots, "exact_mode": True, "use_lookahead": True,
                "victim_gib": args.victim_gib, "k_pre": args.k_pre, "spec_bonus": args.spec_bonus,
                "max_spec_ssd": args.max_spec_ssd, "force_spill": 0, "dual_graph": True,
                "capture_topk_debug": True, "mode5_direct_max_bs": args.mode5_direct_max_bs,
            },
        )
        mr = runner.torch_runner
        pool_kv = mr.token_to_kv_pool
        snap_results = []
        meta_path = b"/nvme_tmp/parity_snap_session.meta"

        def run_from_snap(cand_mode: int, nxt_init: torch.Tensor, acc_b):
            ctrl.reset_stats()
            ctrl.active_mode = int(cand_mode)
            ctrl.lib.mflash_cg_set_mode(ctrl.eng, int(cand_mode))
            nxt_cur = nxt_init.clone()
            gen_tokens = [int(nxt_cur[0].item())]
            dec0_logits = None
            topk_trace = []
            for step in range(64):
                nxt_cur, dec_logits = runner.decode(nxt_cur, acc_b)
                torch.cuda.synchronize()
                if step == 0:
                    dec0_logits = dec_logits.float().cpu().clone()
                topk_trace.append(ctrl.debug_topk_buf[:, :1, :].cpu().clone())
                if step < 63:
                    gen_tokens.append(int(nxt_cur[0].item()))
            st = ctrl.get_stats(timed_steps=64)
            return {
                "mode": cand_mode,
                "gen_tokens": [gen_tokens],
                "dec0_logits": dec0_logits,
                "topk_trace": torch.stack(topk_trace, dim=0),
                "stats": st,
            }

        for ctx in [262144, 524288, 1048064]:
            runner.clear()
            ctrl.reset_for_new_workload()
            ctrl.release_chunk_scratch()
            ctrl.next_expected_tokens = ctx
            torch.cuda.empty_cache()

            prompts = build_long_prompts(ppl_data + distill_data, 1, ctx)
            csize = 4096
            nxt_0, ext_logits, acc_batch = chunked_prefill_req(runner, Req, SamplingParams, 0, prompts[0], chunk_size=csize, max_new=200)
            torch.cuda.synchronize()
            ctrl.release_chunk_scratch()
            rs = int(acc_batch.req_pool_indices[0].item())
            greq = ctrl.slot_to_greq[rs]
            assert ctrl.lib.mflash_cg_save_session(ctrl.eng, rs, meta_path) == 0

            # Snapshot exact post-prefill GPU/CPU state
            snap = {
                "qsa_comp": pool_kv.qsa_compressed_flat.detach().cpu().clone(),
                "qsa_ks": [t.detach().cpu().clone() for t in pool_kv.qsa_key_state_buffer_pool],
                "qsa_rp": pool_kv.qsa_rope_position_buffer.detach().cpu().clone(),
                "mamba_conv": [t.detach().cpu().clone() for t in pool_kv.mamba_pool.mamba_cache.conv],
                "mamba_temp": pool_kv.mamba_pool.mamba_cache.temporal.detach().cpu().clone(),
                "req_to_token": mr.req_to_token_pool.req_to_token[rs, : ctx + 200].detach().cpu().clone(),
                "tail_kv": ctrl.tail_kv[rs].detach().cpu().clone(),
                "seq_lens": acc_batch.seq_lens.detach().cpu().clone(),
                "seq_lens_cpu": acc_batch.seq_lens_cpu.detach().cpu().clone(),
                "orig_seq_lens": acc_batch.orig_seq_lens.detach().cpu().clone(),
                "decode_batch_idx": [r.decode_batch_idx for r in acc_batch.reqs],
                "nxt": nxt_0.reshape(1).detach().cpu().clone(),
                "ext_logits": ext_logits.float().cpu().clone(),
            }

            def restore_snap():
                ctrl.lib.mflash_cg_drain_flushes(ctrl.eng)
                ctrl.lib.mflash_cg_set_mode(ctrl.eng, 0)
                ctrl.reset_for_new_workload()
                pool_kv.qsa_compressed_flat.copy_(snap["qsa_comp"])
                for t, s in zip(pool_kv.qsa_key_state_buffer_pool, snap["qsa_ks"]):
                    t.copy_(s)
                pool_kv.qsa_rope_position_buffer.copy_(snap["qsa_rp"])
                for t, s in zip(pool_kv.mamba_pool.mamba_cache.conv, snap["mamba_conv"]):
                    t.copy_(s)
                pool_kv.mamba_pool.mamba_cache.temporal.copy_(snap["mamba_temp"])
                mr.req_to_token_pool.req_to_token[rs, : ctx + 200].copy_(snap["req_to_token"])
                acc_batch.seq_lens.copy_(snap["seq_lens"])
                acc_batch.seq_lens_cpu.copy_(snap["seq_lens_cpu"])
                acc_batch.orig_seq_lens.copy_(snap["orig_seq_lens"])
                acc_batch.seq_lens_sum = None
                for req_o, db_i in zip(acc_batch.reqs, snap["decode_batch_idx"]):
                    req_o.decode_batch_idx = db_i
                ctrl.tail_kv[rs].copy_(snap["tail_kv"])
                nblks = ctrl.lib.mflash_cg_load_session(ctrl.eng, rs, greq, ctx + 512, meta_path)
                assert nblks >= 0, f"load_session failed rc={nblks}"
                prep_m = ctrl.prepare_decode(np.array([rs], dtype=np.int32))
                torch.cuda.synchronize()
                return snap["nxt"].cuda(), prep_m

            # Run candidate FIRST while prefill victim_pool is still warm (captures Mode 5 for v=16!)
            prep_m = ctrl.prepare_decode(np.array([rs], dtype=np.int32))
            torch.cuda.synchronize()
            cand_res = run_from_snap(prep_m, nxt_0.reshape(1), acc_batch)
            cand_res["ctx"] = ctx
            cand_res["bs"] = 1
            cand_res["ext_logits"] = snap["ext_logits"]

            nxt_m1, _ = restore_snap()
            ref_m1 = run_from_snap(1, nxt_m1, acc_batch)
            ref_m1["ctx"] = ctx
            ref_m1["bs"] = 1
            ref_m1["ext_logits"] = snap["ext_logits"]

            cmp_rec = compare_traces(ref_m1, cand_res)
            cmp_rec["ref_type"] = "m0_exact_same_snapshot"
            cmp_rec["victim_gib"] = args.victim_gib
            cmp_rec["cfg"] = {"k_pre": args.k_pre, "spec_bonus": args.spec_bonus, "max_spec_ssd": args.max_spec_ssd}
            snap_results.append(cmp_rec)
            print(f"[parity_snapshot v={args.victim_gib}] {ctx}x1 | {json.dumps(cmp_rec)}", flush=True)

            ctrl.lib.mflash_cg_set_mode(ctrl.eng, 0)
            ctrl.reset_for_new_workload()
            runner.clear()

        save_results_section(args.out_json, f"suite1_parity_snapshot_v{int(args.victim_gib)}", snap_results)
        ctrl.destroy()
        return

    if args.action == "parity_cg":
        max_toks = 280000
        max_lblk = 80000
        num_ssd = 880000
        use_la = not args.disable_lookahead
        runner, ctrl, _, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks, max_reqs=8, bs_capture=[1, 4], tag=f"qwen4_pcg_v{int(args.victim_gib)}",
            ctrl_kwargs={
                "so_path": args.so_path, "ssd_path": args.ssd_path.encode(),
                "num_ssd_blocks": num_ssd, "max_logical_blks": max_lblk,
                "hbm_slots": args.hbm_slots, "exact_mode": True, "use_lookahead": use_la,
                "victim_gib": args.victim_gib, "k_pre": args.k_pre, "spec_bonus": args.spec_bonus,
                "max_spec_ssd": args.max_spec_ssd, "max_gap_p1": args.max_gap_p1, "max_gap_p2": args.max_gap_p2,
                "force_spill": 0, "dual_graph": use_la,
                "dual_graph_max_bs": 4 if use_la else 0, "capture_topk_debug": True,
                "mode5_direct_max_bs": args.mode5_direct_max_bs,
            },
        )
        cg_results = []
        dmax_list = [104, 0] if args.victim_gib >= 7.0 else [104]
        for dmax in dmax_list:
            ctrl.mode5_direct_max_bs = dmax
            for ctx, bs in [(262144, 1), (32768, 4)]:
                runner.clear()
                ctrl.reset_for_new_workload()
                ctrl.release_chunk_scratch()
                ctrl.next_expected_tokens = ctx
                torch.cuda.empty_cache()

                prompts = build_long_prompts(ppl_data + distill_data, bs, ctx)
                nxt_list = []
                acc_batch = None
                for r in range(bs):
                    nxt_r, _, b_r = chunked_prefill_req(runner, Req, SamplingParams, r, prompts[r], chunk_size=4096, max_new=32)
                    nxt_list.append(nxt_r.reshape(1))
                    if acc_batch is None:
                        acc_batch = b_r
                    else:
                        acc_batch.merge_batch(b_r)
                torch.cuda.synchronize()
                ctrl.release_chunk_scratch()

                r_slots_np = acc_batch.req_pool_indices[:bs].cpu().numpy().astype(np.int32)
                n_full = ctx // 4
                gt_k = []
                gt_v = []
                _, h_gt = alloc_aligned_u8(max(1, n_full) * 4096)
                for b in range(bs):
                    rc = ctrl.lib.mflash_cg_read_prefill_blocks(ctrl.eng, int(r_slots_np[b]), 9, n_full, h_gt.ctypes.data)
                    assert rc == 0, f"read_prefill failed rc={rc}"
                    arr_u8 = torch.from_numpy(h_gt[: n_full * 4096].copy()).view(n_full, 4, 2, 2, 256)
                    arr_bf = arr_u8.view(torch.float8_e4m3fn).to(torch.bfloat16)
                    gt_k.append(arr_bf[:, :, 0].reshape(n_full, 4, 512))
                    gt_v.append(arr_bf[:, :, 1].reshape(n_full, 4, 512))

                prep_m = ctrl.prepare_decode(r_slots_np)
                ctrl.reset_stats()
                active_fork = 0 if (prep_m in (1, 3) or (prep_m == 5 and bs <= dmax)) else 1
                assert (bs, active_fork) in ctrl._last_cg_pack, f"Missing cg pack for {(bs, active_fork)}"
                pk_t, pv_t, vc_t, stride_cg, nkh, hd = ctrl._last_cg_pack[(bs, active_fork)]

                nxt = torch.cat(nxt_list, dim=0)
                max_dk = 0.0
                max_dv = 0.0
                mismatches = 0
                hist_blks_checked = 0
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
                            if dk > max_dk: max_dk = dk
                            if dv > max_dv: max_dv = dv
                            if dk > 0.0 or dv > 0.0:
                                mismatches += 1
                            hist_blks_checked += int(h_idxs.numel())

                st = ctrl.get_stats(timed_steps=steps_chk)
                rec = {
                    "victim_gib": args.victim_gib,
                    "dmax": dmax,
                    "ctx": ctx,
                    "bs": bs,
                    "mode": int(prep_m),
                    "spec_fork": int(active_fork),
                    "steps_checked": steps_chk,
                    "hist_blks_checked": hist_blks_checked,
                    "mismatches": mismatches,
                    "packed_k_max_abs_diff": max_dk,
                    "packed_v_max_abs_diff": max_dv,
                    "timeout_flag": int(st["timeout_flag"]),
                    "stats": st,
                }
                cg_results.append(rec)
                print(f"[parity_cg v={args.victim_gib}] {json.dumps(rec)}", flush=True)
                runner.clear()

        pcg_sec = args.tune_tag if args.tune_tag else f"suite1_parity_cudagraph_v{int(args.victim_gib)}{'' if use_la else '_nola'}"
        save_results_section(args.out_json, pcg_sec, cg_results)
        ctrl.destroy()
        return

    if args.action == "tune":
        max_toks = 1065984
        max_lblk = 275000
        num_ssd = 2850000
        use_la = not args.disable_lookahead
        dg_max = 32 if (use_la and args.victim_gib >= 7.0) else (7 if use_la else 0)
        runner, ctrl, _, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks, max_reqs=36, bs_capture=[1, 32], tag=f"qwen4_tune_v{int(args.victim_gib)}",
            ctrl_kwargs={
                "so_path": args.so_path, "ssd_path": args.ssd_path.encode(),
                "num_ssd_blocks": num_ssd, "max_logical_blks": max_lblk,
                "hbm_slots": args.hbm_slots, "exact_mode": True, "use_lookahead": use_la,
                "victim_gib": args.victim_gib, "k_pre": 512, "spec_bonus": -0.35, "max_spec_ssd": 0,
                "force_spill": 0, "dual_graph": use_la, "dual_graph_max_bs": dg_max,
                "mode5_direct_max_bs": args.mode5_direct_max_bs,
            },
        )
        prompts_32x32 = build_long_prompts(ppl_data + distill_data, 32, 32768)
        prompts_1m = build_long_prompts(ppl_data + distill_data, 1, 1048064)
        tune_res = []
        if args.victim_gib >= 7.0:
            # Auto-promoted Mode 5 (VRAM + 8-24 GiB NUMA-0 Host DRAM): Direct UVA vs L-3 DMA Fork
            configs = [(104, 512, 0.0, 0)] if not use_la else [
                (104, 512, 0.0, 0),
                (0, 512, 0.0, 0),
            ]
        elif not use_la:
            configs = [(104, 512, 0.0, 0)]
        elif args.victim_gib > 0:
            # Exclusive 3-Tier Mode 4 + v7 Disk-IO (SQPOLL, Zero-Write Decode, Prefill Warming)
            configs = [
                (104, 384, -0.15, 0),
                (104, 384, -0.25, 0),
                (104, 384, -0.35, 0),
                (104, 256, 0.35, 1536),
            ]
        else:
            configs = [
                (104, 384, 0.35, 1536),
                (104, 320, 0.35, 1536),
                (104, 256, 0.35, 1536),
                (104, 384, -0.25, 0),
            ]
        for dmax, k_pre, sb, max_ssd in configs:
            ctrl.mode5_direct_max_bs = dmax
            ctrl.set_spec_params(k_pre, sb, max_ssd)
            r32 = run_single_cell_perf(runner, ctrl, Req, SamplingParams, prompts_32x32, 32768, 32, warmup=4, steps=24)
            r32["cfg"] = {"mode5_direct_max_bs": dmax, "k_pre": k_pre, "spec_bonus": sb, "max_spec_ssd": max_ssd, "victim_gib": args.victim_gib}
            tune_res.append(r32)
            print(
                f"[tune 32Kx32 v={args.victim_gib}] dmax={dmax} kp={k_pre} sb={sb} cap={max_ssd} m={r32['stats']['mode']} | "
                f"tot={r32['total_tps']:.1f} p50={r32['step_p50_ms']:.2f}ms wait={r32['stats']['gpu_wait_per_step_ms']:.2f}ms "
                f"mb={r32['stats']['mb_per_step']:.1f} spans={r32['stats']['spans']} vhit={r32['stats']['victim_hit_rate']*100:.1f}% spec_v={r32['stats']['spec_victim_hits']/24:.1f}",
                flush=True,
            )

        # Prefill 1M once and sweep all decode configs on it
        runner.clear()
        ctrl.reset_for_new_workload()
        ctrl.release_chunk_scratch()
        ctrl.next_expected_tokens = 1048064
        torch.cuda.empty_cache()
        t_pf0 = time.perf_counter()
        nxt_1m, _, batch_1m = chunked_prefill_req(runner, Req, SamplingParams, 0, prompts_1m[0], chunk_size=4096, max_new=300)
        torch.cuda.synchronize()
        prefill_1m_s = time.perf_counter() - t_pf0
        ctrl.release_chunk_scratch()
        rs_1m = batch_1m.req_pool_indices[:1].cpu().numpy().astype(np.int32)
        cur_nxt = nxt_1m.reshape(1)
        for dmax, k_pre, sb, max_ssd in configs:
            ctrl.mode5_direct_max_bs = dmax
            ctrl.set_spec_params(k_pre, sb, max_ssd)
            ctrl.prepare_decode(rs_1m)
            r1m = timed_decode(runner, ctrl, cur_nxt, batch_1m, 1, warmup=4, steps=24)
            r1m["seq_len"] = 1048064
            r1m["prefill_s"] = prefill_1m_s
            r1m["live_kv_tokens"] = 1048064
            r1m["qsa_kv_gb"] = (1048064 * 10240) / 1e9
            r1m["status"] = "OK"
            r1m["cfg"] = {"mode5_direct_max_bs": dmax, "k_pre": k_pre, "spec_bonus": sb, "max_spec_ssd": max_ssd, "victim_gib": args.victim_gib}
            tune_res.append(r1m)
            print(
                f"[tune 1Mx1 v={args.victim_gib}] dmax={dmax} kp={k_pre} sb={sb} cap={max_ssd} m={r1m['stats']['mode']} | "
                f"tps={r1m['single_user_tps']:.1f} p50={r1m['step_p50_ms']:.2f}ms wait={r1m['stats']['gpu_wait_per_step_ms']:.2f}ms "
                f"mb={r1m['stats']['mb_per_step']:.2f} spans={r1m['stats']['spans']} ssd_m={r1m['stats']['ssd_misses']/24:.1f}/step spec_v={r1m['stats']['spec_victim_hits']/24:.1f}",
                flush=True,
            )
            ctrl.lib.mflash_cg_drain_flushes(ctrl.eng)
        ctrl.lib.mflash_cg_set_mode(ctrl.eng, 0)
        ctrl.reset_for_new_workload()
        runner.clear()
        tune_section = args.tune_tag if args.tune_tag else f"tune_v{int(args.victim_gib)}"
        save_results_section(args.out_json, tune_section, tune_res)
        ctrl.destroy()
        return

    if args.action == "ab_io":
        max_toks = 1065984
        max_lblk = 275000
        num_ssd = 2850000
        runner, ctrl, _, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks, max_reqs=36, bs_capture=[1, 32], tag=f"qwen4_ab_v{int(args.victim_gib)}",
            ctrl_kwargs={
                "so_path": args.so_path, "ssd_path": args.ssd_path.encode(),
                "num_ssd_blocks": num_ssd, "max_logical_blks": max_lblk,
                "hbm_slots": args.hbm_slots, "exact_mode": True, "use_lookahead": True,
                "victim_gib": args.victim_gib, "k_pre": 256, "spec_bonus": 0.35, "max_spec_ssd": 1536,
                "max_gap_p1": 0, "max_gap_p2": 0,
                "force_spill": 0, "dual_graph": True, "dual_graph_max_bs": 7,
                "mode5_direct_max_bs": 104,
            },
        )
        ab_res = []
        prompts_32x32 = build_long_prompts(ppl_data + distill_data, 32, 32768)
        ctrl.set_spec_params(256, 0.35, 1536)
        for gp in (0, 1):
            ctrl.lib.mflash_cg_set_io_params(ctrl.eng, ctypes.c_int32(gp), ctypes.c_int32(gp))
            r32 = run_single_cell_perf(runner, ctrl, Req, SamplingParams, prompts_32x32, 32768, 32, warmup=4, steps=24)
            r32["cfg"] = {"workload": "32Kx32_LA", "victim_gib": args.victim_gib, "gap": gp}
            ab_res.append(r32)
            print(
                f"[ab_io 32Kx32 v={args.victim_gib}] gap={gp} m={r32['stats']['mode']} | "
                f"tot={r32['total_tps']:.1f} p50={r32['step_p50_ms']:.2f}ms wait={r32['stats']['gpu_wait_per_step_ms']:.2f}ms "
                f"mb={r32['stats']['mb_per_step']:.1f} spans={r32['stats']['spans']} vhit={r32['stats']['victim_hit_rate']*100:.1f}%",
                flush=True,
            )

        runner.clear()
        ctrl.reset_for_new_workload()
        ctrl.release_chunk_scratch()
        ctrl.next_expected_tokens = 1048064
        torch.cuda.empty_cache()
        prompts_1m = build_long_prompts(ppl_data + distill_data, 1, 1048064)
        t_pf0 = time.perf_counter()
        nxt_1m, _, batch_1m = chunked_prefill_req(runner, Req, SamplingParams, 0, prompts_1m[0], chunk_size=4096, max_new=300)
        torch.cuda.synchronize()
        prefill_1m_s = time.perf_counter() - t_pf0
        ctrl.release_chunk_scratch()
        rs_1m = batch_1m.req_pool_indices[:1].cpu().numpy().astype(np.int32)
        cur_nxt = nxt_1m.reshape(1)
        for gp in (0, 1):
            ctrl.lib.mflash_cg_set_io_params(ctrl.eng, ctypes.c_int32(gp), ctypes.c_int32(gp))
            ctrl.prepare_decode(rs_1m)
            ctrl.active_mode = 1
            ctrl.lib.mflash_cg_set_mode(ctrl.eng, 1)
            r1m = timed_decode(runner, ctrl, cur_nxt, batch_1m, 1, warmup=4, steps=24)
            r1m["seq_len"] = 1048064
            r1m["prefill_s"] = prefill_1m_s
            r1m["status"] = "OK"
            r1m["cfg"] = {"workload": "1Mx1_NoLA", "victim_gib": args.victim_gib, "gap": gp}
            ab_res.append(r1m)
            print(
                f"[ab_io 1Mx1 v={args.victim_gib}] gap={gp} m={r1m['stats']['mode']} | "
                f"tps={r1m['single_user_tps']:.1f} p50={r1m['step_p50_ms']:.2f}ms wait={r1m['stats']['gpu_wait_per_step_ms']:.2f}ms "
                f"mb={r1m['stats']['mb_per_step']:.2f} spans={r1m['stats']['spans']} vhit={r1m['stats']['victim_hit_rate']*100:.1f}%",
                flush=True,
            )
            ctrl.lib.mflash_cg_drain_flushes(ctrl.eng)
        ctrl.lib.mflash_cg_set_mode(ctrl.eng, 0)
        ctrl.reset_for_new_workload()
        runner.clear()
        sec = args.tune_tag if args.tune_tag else f"ab_io_v9_v{int(args.victim_gib)}"
        save_results_section(args.out_json, sec, ab_res)
        ctrl.destroy()
        return

    if args.action == "bench_ctx":
        ctxs = [int(x) for x in args.ctx_list.split(",") if x.strip()] if args.ctx_list else [
            16384, 65536, 131072, 229376, 262144, 393216, 524288, 786432, 1048064
        ]
        use_la = (args.variant != "m0_exact") and (not args.disable_lookahead)
        vgib = 0.0 if args.variant in ("exact_v0", "m0_exact") else args.victim_gib
        max_toks = 1064960
        max_lblk = 270000
        num_ssd = 2750000
        runner, ctrl, _, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks, max_reqs=4, bs_capture=[1], tag=f"qwen4_ctx_{args.variant}",
            ctrl_kwargs={
                "so_path": args.so_path, "ssd_path": args.ssd_path.encode(),
                "num_ssd_blocks": num_ssd, "max_logical_blks": max_lblk,
                "hbm_slots": args.hbm_slots, "exact_mode": True, "use_lookahead": use_la,
                "victim_gib": vgib, "k_pre": args.k_pre, "spec_bonus": args.spec_bonus,
                "max_spec_ssd": args.max_spec_ssd, "max_gap_p1": args.max_gap_p1, "max_gap_p2": args.max_gap_p2,
                "force_spill": 0, "dual_graph": use_la, "dual_graph_max_bs": 7 if use_la else 0,
                "mode5_direct_max_bs": args.mode5_direct_max_bs,
            },
        )
        out = []
        for ctx in ctxs:
            prompts = build_long_prompts(ppl_data + distill_data, 1, ctx)
            rec = run_single_cell_perf(runner, ctrl, Req, SamplingParams, prompts, ctx, 1, warmup=6, steps=40)
            out.append(rec)
            st = rec["stats"]
            print(
                f"[suite2 {args.variant}] ctx={ctx:7d} | tps={rec['single_user_tps']:5.1f} p50={rec['step_p50_ms']:5.2f}ms "
                f"wait={st['gpu_wait_per_step_ms']:5.2f}ms mb={st['mb_per_step']:5.2f} "
                f"hit={st['hit_rate']*100:5.1f}% vhit={st['victim_hit_rate']*100:4.1f}% vram={rec['vram_used_mib']}MiB",
                flush=True,
            )
        save_results_section(args.out_json, f"suite2_ctx_{args.variant}", out)
        ctrl.destroy()
        return

    if args.action == "bench_bs":
        bs_all = [int(x) for x in args.bs_list.split(",") if x.strip()] if args.bs_list else [
            1, 2, 4, 7, 8, 12, 16, 24, 32
        ]
        use_la = (args.variant != "m0_exact") and (not args.disable_lookahead)
        vgib = 0.0 if args.variant in ("exact_v0", "m0_exact") else args.victim_gib
        max_b = max(bs_all)
        max_toks = max(1064960, max_b * 33024 + 8192)
        max_lblk = max_b * ((32768 + 512 + 3) // 4 + 64) + 512
        num_ssd = (max_b * ((32768 + 128 + 3) // 4 + 64) + 8192) * 10
        runner, ctrl, _, Req, SamplingParams = init_sglang_runner(
            max_total_tokens=max_toks, max_reqs=max(max_b, 4), bs_capture=sorted(set(bs_all)), tag=f"qwen4_bs_{args.variant}",
            ctrl_kwargs={
                "so_path": args.so_path, "ssd_path": args.ssd_path.encode(),
                "num_ssd_blocks": num_ssd, "max_logical_blks": max_lblk,
                "hbm_slots": args.hbm_slots, "exact_mode": True, "use_lookahead": use_la,
                "victim_gib": vgib, "k_pre": args.k_pre, "spec_bonus": args.spec_bonus,
                "max_spec_ssd": args.max_spec_ssd, "max_gap_p1": args.max_gap_p1, "max_gap_p2": args.max_gap_p2,
                "force_spill": 0, "dual_graph": use_la, "dual_graph_max_bs": 7 if use_la else 0,
                "mode5_direct_max_bs": args.mode5_direct_max_bs,
            },
        )
        prompts_32k = build_long_prompts(ppl_data + distill_data, max_b, 32768)
        out = []
        for bs in bs_all:
            rec = run_single_cell_perf(runner, ctrl, Req, SamplingParams, prompts_32k, 32768, bs, warmup=6, steps=40)
            out.append(rec)
            st = rec["stats"]
            print(
                f"[suite3 {args.variant}] bs={bs:2d} | single={rec['single_user_tps']:5.1f} tot={rec['total_tps']:6.1f} "
                f"p50={rec['step_p50_ms']:5.2f}ms wait={st['gpu_wait_per_step_ms']:5.2f}ms mb={st['mb_per_step']:5.2f} "
                f"hit={st['hit_rate']*100:5.1f}% vhit={st['victim_hit_rate']*100:4.1f}% vram={rec['vram_used_mib']}MiB",
                flush=True,
            )
        save_results_section(args.out_json, f"suite3_32k_{args.variant}", out)
        ctrl.destroy()
        return

    if args.action == "bench_bs_cell":
        bs = int(args.bs_cell)
        ctx = 32768
        use_la = (args.variant != "m0_exact") and (not args.disable_lookahead)
        vgib = 0.0 if args.variant in ("exact_v0", "m0_exact") else args.victim_gib
        needed = bs * (ctx + 256)
        max_toks = needed + bs * 256 + 16384
        max_lblk = bs * ((ctx + 512 + 3) // 4 + 64) + 512
        num_ssd = (bs * ((ctx + 128 + 3) // 4 + 64) + 8192) * 10
        rec = {"bs": bs, "seq_len": ctx, "status": "UNKNOWN"}
        ctrl = None
        try:
            runner, ctrl, _, Req, SamplingParams = init_sglang_runner(
                max_total_tokens=max_toks, max_reqs=max(bs, 4), bs_capture=[1, bs], tag=f"qwen4_cell_{args.variant}_{bs}",
                ctrl_kwargs={
                    "so_path": args.so_path, "ssd_path": args.ssd_path.encode(),
                    "num_ssd_blocks": num_ssd, "max_logical_blks": max_lblk,
                    "hbm_slots": args.hbm_slots, "exact_mode": True, "use_lookahead": use_la,
                    "victim_gib": vgib, "k_pre": args.k_pre, "spec_bonus": args.spec_bonus,
                    "max_spec_ssd": args.max_spec_ssd, "max_gap_p1": args.max_gap_p1, "max_gap_p2": args.max_gap_p2,
                    "force_spill": 0, "dual_graph": use_la, "dual_graph_max_bs": 7 if use_la else 0,
                    "mode5_direct_max_bs": args.mode5_direct_max_bs,
                },
            )
            actual_max_tok = int(runner.torch_runner.max_total_num_tokens)
            if actual_max_tok < needed:
                rec["status"] = "CUDA_OOM"
                rec["error"] = f"actual_max_total_num_tokens={actual_max_tok} < needed={needed}"
            else:
                prompts = build_long_prompts(ppl_data + distill_data, bs, ctx)
                rec = run_single_cell_perf(runner, ctrl, Req, SamplingParams, prompts, ctx, bs, warmup=6, steps=40)
        except Exception as exc:
            rec["status"] = "CUDA_OOM" if is_oom_error(exc) else f"ERROR:{type(exc).__name__}"
            rec["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if ctrl is not None:
                ctrl.destroy()
        save_results_section(args.out_json, f"suite3_32k_{args.variant}_bs{bs}", rec)
        print(f"[suite3 cell {args.variant}] bs={bs} -> {rec.get('status')} tot={rec.get('total_tps', '-')} err={rec.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
