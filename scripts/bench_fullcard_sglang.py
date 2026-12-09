#!/usr/bin/env python3
"""Full-32GB-Card High-TPS CUDA-Graph Qwen4 + MSA2 Lookahead + MFlashKV v2.1 Benchmark.

Zero analytical extrapolation:
Every capacity limit, OOM cliff, Single-User TPS, and Total System TPS is measured directly
on 1x NVIDIA RTX 5090 (32,607 MiB) under full production SGLang CUDA Graphs + FlashInfer GDN.

Sub-modes (each runs in a clean isolated process):
  --mode hbm          : Native SGLang Pure HBM baseline at mem_fraction_static=0.89
  --mode offload_m3_v2: Qwen4 + MFlashKV v2.1 (Mode 3 GPU-resident fast path + Mode 2 Lookahead m=3)
  --mode offload_m0_v2: Same MFlashKV v2.1 offload without Lookahead (Sync NVMe m=0)
  --mode stress_m3_v2 : Constrained-HBM CUDA-Graph miss-stress comparison (Lookahead m=3)
  --mode stress_m0_v2 : Constrained-HBM CUDA-Graph miss-stress comparison (Sync m=0)
"""
import argparse
import ctypes
import functools
import json
import math
import os
import subprocess
import sys
import time
import traceback
from array import array
from collections import defaultdict

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
QSA_TO_IDX = {lid: i for i, lid in enumerate(QSA_LAYERS)}
NVME_DIR = os.environ.get("MFLASHKV_NVME_DIR", "/tmp")
SSD_PATH = os.environ.get("MFLASHKV_SSD_FILE", os.path.join(NVME_DIR, "qwen4_fullcard_14g.bin")).encode("utf-8")
NUM_SSD_BLOCKS = 3670016  # 14.0 GiB of 4 KiB blocks
MAX_ACTIVE_SLOTS = 68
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


def load_mflash_cg_lib():
    lib_path = os.environ.get("MFLASHKV_LIB_PATH", os.path.join(REPO_ROOT, "build", "libmflashkv_qwen4.so"))
    lib = ctypes.CDLL(lib_path)
    lib.mflash_cg_set_fp8_lut.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_create.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int
    ]
    lib.mflash_cg_create.restype = ctypes.c_void_p
    lib.mflash_cg_destroy.argtypes = [ctypes.c_void_p]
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
    lib.mflash_cg_set_fp8_lut(np.ascontiguousarray(lut_u16, dtype=np.uint16).ctypes.data)
    return lib


def alloc_aligned_u8(n_bytes: int):
    raw = np.empty(n_bytes + 4096, dtype=np.uint8)
    off = (4096 - (raw.ctypes.data % 4096)) % 4096
    return raw, raw[off : off + n_bytes]


class MFlashCGController:
    def __init__(self, model_runner, lib, hbm_slots: int, use_lookahead: bool, adapters: dict, residency_bonus: float = 0.0, use_bonus_hook: bool = False):
        self.model_runner = model_runner
        self.lib = lib
        self.hbm_slots = int(hbm_slots)
        self.use_lookahead = bool(use_lookahead)
        self.adapters = adapters or {}
        self.residency_bonus = float(residency_bonus)
        self.use_bonus_hook = bool(use_bonus_hook or self.residency_bonus > 0.0)
        self.offload_active = True

        self.layers = model_runner.model.model.layers
        self.full_backend = model_runner.attn_backend.full_attn_backend
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            _resolve_trtllm_sparse_decode,
            _resolve_flash_attn_varlen_func,
        )
        self.trtllm_decode = _resolve_trtllm_sparse_decode()
        self.fa_func = _resolve_flash_attn_varlen_func()
        assert self.trtllm_decode is not None, "Expected SM120 trtllm_decode"

        # Allocate Partitioned HBM Block Pool + tiny Tail Buffer
        self.hbm_pool_u8 = torch.zeros((self.hbm_slots, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
        self.tail_kv = torch.zeros((MAX_ACTIVE_SLOTS, 10, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        self.eng = lib.mflash_cg_create(
            SSD_PATH, NUM_SSD_BLOCKS, self.hbm_pool_u8.data_ptr(), self.hbm_slots, self.tail_kv.data_ptr(), 1 if self.use_lookahead else 0
        )
        self.next_expected_tokens = 16384
        self.force_spill = 0
        self.active_mode = 0
        assert self.eng, "mflash_cg_create failed"
        # Mode 0 during CUDA graph capture
        lib.mflash_cg_set_mode(self.eng, 0)
        lib.mflash_cg_set_residency_bonus(self.eng, ctypes.c_float(self.residency_bonus))

        # Lookahead scratch buffers (fixed GPU addresses -> safe inside CUDA Graph)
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

        # Prefill / chunked-prefill state
        self.global_req_epoch = 0
        self.slot_to_greq = {}
        self._host_raw = None
        self._host_aligned = None
        self._chunk_gpu_k = None
        self._chunk_gpu_v = None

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

    def release_chunk_scratch(self):
        self._chunk_gpu_k = None
        self._chunk_gpu_v = None
        torch.cuda.empty_cache()

    def reset_for_new_workload(self):
        self.lib.mflash_cg_reset_all(self.eng)
        self.tail_kv.zero_()
        self.slot_to_greq.clear()

    def set_runtime_mode(self):
        self.lib.mflash_cg_set_mode(self.eng, 2 if self.use_lookahead else 1)

    def set_residency_bonus(self, bonus: float):
        self.residency_bonus = float(bonus)
        self.lib.mflash_cg_set_residency_bonus(self.eng, ctypes.c_float(self.residency_bonus))

    def reset_stats(self):
        self.lib.mflash_cg_reset_stats(self.eng)

    def prepare_decode(self, req_slots_np, reserve_decode_blks=32):
        arr = np.ascontiguousarray(req_slots_np, dtype=np.int32)
        self.active_mode = int(self.lib.mflash_cg_prepare_decode(self.eng, arr.ctypes.data, len(arr), int(reserve_decode_blks), int(self.force_spill)))
        return self.active_mode

    def get_stats(self):
        u64 = np.zeros(8, dtype=np.uint64)
        f64 = np.zeros(3, dtype=np.float64)
        self.lib.mflash_cg_get_stats(self.eng, u64.ctypes.data, f64.ctypes.data)
        lookups, hits, misses, evictions, flushes, wait_ns, flags, extra = [int(x) for x in u64]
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

        def select_blocks(idx_mod, q_idx, q_for_score, comp_cache, page_table, pre_comp_lens, max_model_len, lpos, seq_lens, row_reqs):
            if not ctrl.use_bonus_hook:
                return idx_mod.select_decode_tokens(
                    q_for_score, comp_cache, page_table, pre_comp_lens, max_model_len,
                    lpos, seq_lens, defer_expansion=True,
                )
            logits = qsa_mqa_decode(
                q_for_score,
                comp_cache,
                page_table,
                pre_comp_lens,
                max_model_len,
                min_scored_len=idx_mod.block_topk,
            )
            pre_i32 = pre_comp_lens.to(torch.int32)
            ctrl.lib.mflash_cg_apply_residency_bonus(
                ctrl.eng, q_idx, q_for_score.shape[0], logits.shape[1],
                logits.data_ptr(), pre_i32.data_ptr(), row_reqs.data_ptr(),
                ctypes.c_float(ctrl.residency_bonus), torch.cuda.current_stream().cuda_stream,
            )
            return fast_topk(logits, pre_i32, topk=idx_mod.block_topk, row_starts=None)

        # 1. Layer L-3 Lookahead & Layer L indexer compression-only (m=3) or defer-block (m=0)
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
                        if ctrl.offload_active and forward_batch.forward_mode.is_decode():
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
                    _idx.update_key_state_and_compress(
                        token_k, logical_positions, pos, indexer_metadata,
                        state_slots=state_slots, state_stored=state_stored,
                    )
                    if ctrl.use_lookahead:
                        return ctrl.dummy_topk[:num_valid]

                    # Sync NVMe (m=0): select exact historical blocks (< lpos//4)
                    comp_cache, page_table, _, max_model_len = indexer_metadata.get_decode_mqa_inputs(_lid)
                    pre_comp_lens = torch.div(logical_positions, 4, rounding_mode="floor").to(torch.int32)
                    row_reqs = (
                        indexer_metadata.req_pool_indices[:num_valid]
                        if getattr(indexer_metadata, "req_pool_indices", None) is not None
                        else forward_batch.req_pool_indices[:num_valid]
                    ).to(torch.int32)
                    return select_blocks(
                        _idx, _q_idx, q, comp_cache, page_table, pre_comp_lens, max_model_len,
                        logical_positions, indexer_metadata.get_seqlens_int32()[:num_valid], row_reqs,
                    )

                idx_mod._forward_impl = wrap_idx_fwd

        # 2. Hook _forward_trtllm_sparse inside CUDA Graph for decode!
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
            if not ctrl.use_lookahead:
                ctrl.lib.mflash_cg_post_prefetch(
                    ctrl.eng, q_idx, 1, batch, topk_indices.shape[1],
                    topk_indices.data_ptr(), row_requests.data_ptr(),
                    sequence_lens.data_ptr(), st,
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

        # 3. Hook _forward_extend to write complete 4-token blocks straight to NVMe SSD
        #    and gather selected prefix blocks in O(1)-VRAM tiles for chunked prefill up to 1.05M!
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
                assert r_slot < MAX_ACTIVE_SLOTS, f"r_slot={r_slot} >= MAX_ACTIVE_SLOTS={MAX_ACTIVE_SLOTS}"
                if q_idx == 0 and pre_l == 0:
                    ctrl.global_req_epoch += 1
                    ctrl.slot_to_greq[r_slot] = ctrl.global_req_epoch
                    ctrl.tail_kv[r_slot].zero_()
                    ctrl.lib.mflash_cg_register_request(ctrl.eng, r_slot, ctrl.global_req_epoch, max(ext_l + 512, ctrl.next_expected_tokens + 512))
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
                off += ext_l

            return fb._pad_extend_output(output, num_output_rows)

        fb._forward_extend = wrap_extend


def apply_mflash_noop_patches(holder: dict, hbm_slots: int, use_lookahead: bool, adapters: dict, residency_bonus: float = 0.0, force_spill: int = 0, use_bonus_hook: bool = False):
    """In-process patches so QSA full_kv_pool consumes 0 MB HBM while CUDA Graph captures MFlashCGController."""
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
        lib = load_mflash_cg_lib()
        ctrl = MFlashCGController(
            self, lib, hbm_slots=hbm_slots, use_lookahead=use_lookahead, adapters=adapters,
            residency_bonus=residency_bonus, use_bonus_hook=use_bonus_hook,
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


def timed_decode(runner, ctrl, nxt, batch, bs, warmup=8, steps=48):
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
    st = ctrl.get_stats() if ctrl else {}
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


def merge_and_decode_sweep(runner, ctrl, prompts_pool, bs_list, seq_len, chunk_size, label, max_new=64, warmup=6, steps=40):
    records = []
    max_tokens = runner.torch_runner.max_total_num_tokens
    max_reqs = runner.torch_runner.server_args.max_running_requests
    csize = 2048 if seq_len >= 262144 else chunk_size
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
            runner.clear()
            if ctrl:
                ctrl.reset_for_new_workload()
                ctrl.release_chunk_scratch()
            torch.cuda.empty_cache()
            nxt_list = []
            acc_batch = None
            if ctrl:
                ctrl.next_expected_tokens = seq_len
            t_pf0 = time.perf_counter()
            for r in range(bs):
                nxt_r, _, b_r = chunked_prefill_req(runner, r, prompts_pool[r], chunk_size=csize, max_new=max_new)
                nxt_list.append(nxt_r.reshape(1))
                if acc_batch is None:
                    acc_batch = b_r
                else:
                    acc_batch.merge_batch(b_r)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t_pf0
            if ctrl:
                ctrl.release_chunk_scratch()
                ctrl.prepare_decode(acc_batch.req_pool_indices[:bs].cpu().numpy().astype(np.int32))
            nxt = torch.cat(nxt_list, dim=0)

            if ctrl:
                ctrl.reset_stats()
            t_c0 = time.perf_counter()
            for _ in range(4):
                nxt, _ = runner.decode(nxt, acc_batch)
            torch.cuda.synchronize()
            cold_ms = ((time.perf_counter() - t_c0) * 1000.0) / 4.0
            cold_st = ctrl.get_stats() if ctrl else {}

            rec = timed_decode(runner, ctrl, nxt, acc_batch, bs, warmup=warmup, steps=steps)
            rec["seq_len"] = seq_len
            rec["prefill_s"] = prefill_s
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "hbm",
            "hbm_iso1m",
            "offload_m3_v2",
            "offload_m3_16k_1m",
            "offload_m3_iso1m",
            "offload_m0_v2",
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
    parser.add_argument("--only-32k", action="store_true")
    parser.add_argument("--force-spill", type=int, default=0)
    parser.add_argument("--residency-bonus", type=float, default=0.0)
    parser.add_argument("--calib-bonuses", type=str, default="")
    args = parser.parse_args()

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

    holder = {}
    is_hbm = args.mode in ("hbm", "hbm_iso1m")
    use_la = args.mode in ("offload_m3_v2", "offload_m3_16k_1m", "offload_m3_iso1m", "stress_m3_v2")
    adapter_path = os.environ.get("MFLASHKV_ADAPTER_PATH", os.path.join(REPO_ROOT, "cache", "lookahead_adapters_m3.pt"))
    if not is_hbm:
        adapters = load_adapters(adapter_path) if use_la else {}
        apply_mflash_noop_patches(
            holder,
            hbm_slots=args.hbm_slots,
            use_lookahead=use_la,
            adapters=adapters,
            residency_bonus=args.residency_bonus,
            force_spill=args.force_spill,
            use_bonus_hook=(args.residency_bonus > 0.0 or bool(args.calib_bonuses)),
        )

    max_reqs = 24 if is_hbm else args.max_reqs
    if args.mode == "offload_m3_16k_1m":
        bs_capture = [b for b in [1, 40, 48, 56, 64] if b <= max_reqs]
    else:
        bs_capture = [b for b in GRAPH_BS_LIST if b <= max_reqs]
    server_args = ServerArgs(
        model_path=os.environ.get("QWEN4_MODEL_PATH", "Qwen/Qwen3.5-35B-A3B"),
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
        mem_fraction_static=0.89 if is_hbm else 0.88,
        max_total_tokens=None if is_hbm else 1064960,
        max_running_requests=max_reqs,
        cuda_graph_config=CudaGraphConfig.from_dict(
            {Phase.DECODE: {"backend": "full", "max_bs": max(bs_capture), "bs": bs_capture}, Phase.PREFILL: {"backend": "disabled"}}
        ),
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

    t0 = time.time()
    runner, tokenizer = load_model(server_args, port_args, gpu_id=0, tp_rank=0)
    ctrl = holder.get("ctrl")
    tr = runner.torch_runner
    used_mib, tot_mib = get_gpu_used_mib()
    rope_len = int(tr.model.model.layers[QSA_LAYERS[0]].indexer.rotary_emb.cos_sin_cache.shape[0])
    info = {
        "mode": args.mode,
        "load_s": time.time() - t0,
        "max_total_num_tokens": int(tr.max_total_num_tokens),
        "max_running_requests": int(tr.server_args.max_running_requests),
        "rope_cache_len": rope_len,
        "captured_graph_bs": list(getattr(tr.decode_cuda_graph_runner, "capture_bs", []) or []),
        "init_vram_used_mib": used_mib,
        "init_vram_total_mib": tot_mib,
        "hbm_slots": args.hbm_slots if ctrl else 0,
        "residency_bonus": float(args.residency_bonus),
        "force_spill": int(args.force_spill),
    }
    print(f"=== INIT [{args.mode}]: {json.dumps(info)} ===", flush=True)

    eval_dir = os.environ.get("MFLASHKV_EVAL_DIR", os.path.join(REPO_ROOT, "cache", "eval_data"))
    with open(os.path.join(eval_dir, "eval_niah.json")) as f:
        niah_data = json.load(f)
    with open(os.path.join(eval_dir, "eval_ppl.json")) as f:
        ppl_data = json.load(f)
    with open(os.path.join(eval_dir, "train_distill.json")) as f:
        distill_data = json.load(f)

    results_dir = os.path.join(REPO_ROOT, "results")
    out_path = os.environ.get("MFLASHKV_OUT_JSON", os.path.join(results_dir, "fullcard_1m_sglang.json"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    all_res = {}
    if os.path.exists(out_path):
        try:
            with open(out_path) as f:
                all_res = json.load(f)
        except Exception:
            all_res = {}

    mode_res = {"info": info}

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
        ctrl.lib.mflash_cg_destroy(ctrl.eng)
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
            ctrl.lib.mflash_cg_destroy(ctrl.eng)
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
        target["w6_256k_concurrency"] = merge_and_decode_sweep(runner, None, p256k, [1], 262144, 4096, "HBM_256K")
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
        ctrl.lib.mflash_cg_destroy(ctrl.eng)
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
            runner, ctrl, p256k, [1, 2, 4], 262144, 4096, "MFLASH_V2_M3_256K", max_new=48, warmup=4, steps=36,
        )
        save_checkpoint("offload_m3_v2", target)
        p512k = build_long_prompts(ppl_data + distill_data, 2, 524288)
        target["w7_512k_concurrency"] = merge_and_decode_sweep(
            runner, ctrl, p512k, [1, 2], 524288, 4096, "MFLASH_V2_M3_512K", max_new=48, warmup=4, steps=36,
        )
        save_checkpoint("offload_m3_v2", target)
        ctrl.lib.mflash_cg_destroy(ctrl.eng)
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
        ctrl.lib.mflash_cg_destroy(ctrl.eng)


if __name__ == "__main__":
    main()
