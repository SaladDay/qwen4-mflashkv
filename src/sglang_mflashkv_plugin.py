"""SGLang production server plugin for MFlashKV + Lookahead NVMe KV offload."""
import ctypes
import functools
import json
import os
import threading
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
QSA_TO_IDX = {lid: i for i, lid in enumerate(QSA_LAYERS)}
MAX_ACTIVE_SLOTS = 104  # Must match MAX_BS in mflash_cg_v2_server.cu

_PATCHED = False
_HOLDER: Dict[str, object] = {}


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


def load_mflash_server_lib(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    lib.mflash_cg_set_fp8_lut.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_create_server.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.mflash_cg_create_server.restype = ctypes.c_void_p
    lib.mflash_cg_destroy.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_set_mode.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.mflash_cg_set_residency_bonus.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.mflash_cg_reset_all.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_reset_stats.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_get_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.mflash_cg_get_host_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mflash_cg_drain_flushes.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_register_request.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32,
    ]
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


class MFlashServerController:
    def __init__(
        self,
        model_runner,
        lib,
        ssd_path: bytes,
        num_ssd_blocks: int,
        hbm_slots: int,
        use_lookahead: bool,
        adapters: dict,
        residency_bonus: float,
        max_slots: int,
        blks_per_slot: int,
        telemetry_path: str = "",
    ):
        self.model_runner = model_runner
        self.lib = lib
        self.hbm_slots = int(hbm_slots)
        self.use_lookahead = bool(use_lookahead)
        self.adapters = adapters or {}
        self.residency_bonus = float(residency_bonus)
        self.use_bonus_hook = bool(self.residency_bonus > 0.0)
        self.offload_active = True
        self.max_slots = min(int(max_slots), MAX_ACTIVE_SLOTS)
        self.blks_per_slot = int(blks_per_slot)
        self.telemetry_path = telemetry_path

        self.layers = model_runner.model.model.layers
        self.full_backend = model_runner.attn_backend.full_attn_backend
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            _resolve_flash_attn_varlen_func,
            _resolve_trtllm_sparse_decode,
        )
        self.trtllm_decode = _resolve_trtllm_sparse_decode()
        self.fa_func = _resolve_flash_attn_varlen_func()
        assert self.trtllm_decode is not None, "Expected SM120 trtllm_decode"

        self.hbm_pool_u8 = torch.zeros((self.hbm_slots, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
        self.tail_kv = torch.zeros((MAX_ACTIVE_SLOTS, 10, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        self.eng = lib.mflash_cg_create_server(
            ssd_path,
            int(num_ssd_blocks),
            self.hbm_pool_u8.data_ptr(),
            self.hbm_slots,
            self.tail_kv.data_ptr(),
            1 if self.use_lookahead else 0,
            self.max_slots,
            self.blks_per_slot,
        )
        assert self.eng, "mflash_cg_create_server failed"
        lib.mflash_cg_set_mode(self.eng, 0)
        lib.mflash_cg_set_residency_bonus(self.eng, ctypes.c_float(self.residency_bonus))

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

        self.global_req_epoch = 0
        self.slot_to_greq: Dict[int, int] = {}
        self.slot_live_tokens: Dict[int, int] = {}
        self.peak_live_tokens = 0
        self.peak_live_reqs = 0
        self.total_registered_reqs = 0
        self._host_raw = None
        self._host_aligned = None
        self._chunk_gpu_k = None
        self._chunk_gpu_v = None

        self._install_hooks()
        if self.telemetry_path:
            t = threading.Thread(target=self._telemetry_loop, daemon=True)
            t.start()

    def _telemetry_loop(self):
        while True:
            time.sleep(5.0)
            try:
                os.makedirs(os.path.dirname(self.telemetry_path), exist_ok=True)
                snap = {
                    "ts": time.time(),
                    "stats": self.get_stats(sync=False),
                    "peak_live_tokens": int(self.peak_live_tokens),
                    "peak_live_reqs": int(self.peak_live_reqs),
                    "cur_live_tokens": int(sum(self.slot_live_tokens.values())),
                    "cur_live_reqs": int(len(self.slot_live_tokens)),
                    "total_registered_reqs": int(self.total_registered_reqs),
                }
                tmp = self.telemetry_path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(snap, f)
                os.replace(tmp, self.telemetry_path)
            except Exception:
                pass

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
        if self._chunk_gpu_k is not None:
            self._chunk_gpu_k = None
            self._chunk_gpu_v = None
            torch.cuda.empty_cache()

    def set_runtime_mode(self):
        self.lib.mflash_cg_set_mode(self.eng, 2 if self.use_lookahead else 1)

    def get_stats(self, sync: bool = True):
        u64 = np.zeros(8, dtype=np.uint64)
        f64 = np.zeros(3, dtype=np.float64)
        if not sync:
            h6 = np.zeros(6, dtype=np.uint64)
            self.lib.mflash_cg_get_host_stats(self.eng, h6.ctypes.data)
            lookups, hits, misses, evictions, flushes, spans = [int(x) for x in h6]
            return {
                "lookups": lookups,
                "hits": hits,
                "misses": misses,
                "hit_rate": 1.0 if lookups == 0 else (hits / lookups),
                "evictions": evictions,
                "flushes": flushes,
                "spans": spans,
            }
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

    def _update_live_tokens(self, r_slot: int, seq_len: int):
        if r_slot <= 0:
            return
        self.slot_live_tokens[r_slot] = seq_len
        tot = sum(self.slot_live_tokens.values())
        if tot > self.peak_live_tokens:
            self.peak_live_tokens = tot
        if len(self.slot_live_tokens) > self.peak_live_reqs:
            self.peak_live_reqs = len(self.slot_live_tokens)

    def _load_prefix_to_gpu(self, r_slot: int, q_idx: int, pre_l: int, k_tail_dtype, out_k: torch.Tensor, out_v: torch.Tensor, dst_slice=None):
        """Read all prefix blocks [0 .. pre_l//4) from SSD plus optional tail_kv remainder."""
        n_pre_blks = pre_l // 4
        p_rem = pre_l % 4
        if n_pre_blks > 0:
            h_buf = self._ensure_host_buf(n_pre_blks * 4096)
            rc = self.lib.mflash_cg_read_prefill_blocks(self.eng, r_slot, q_idx, n_pre_blks, h_buf.ctypes.data)
            assert rc == 0, f"mflash_cg_read_prefill_blocks rc={rc}"
            for b0 in range(0, n_pre_blks, 4096):
                b1 = min(b0 + 4096, n_pre_blks)
                nb = b1 - b0
                g_u8 = torch.from_numpy(h_buf[b0 * 4096 : b1 * 4096]).to(device="cuda").view(nb, 4, 2, 2, 256)
                g_bf = g_u8.view(torch.float8_e4m3fn).to(k_tail_dtype)
                out_k[b0 * 4 : b1 * 4].copy_(g_bf[:, :, 0].reshape(nb * 4, 2, 256))
                out_v[b0 * 4 : b1 * 4].copy_(g_bf[:, :, 1].reshape(nb * 4, 2, 256))
                del g_u8, g_bf
        if p_rem > 0:
            t_bf = self.tail_kv[r_slot, q_idx, :p_rem].view(torch.float8_e4m3fn).to(k_tail_dtype)
            out_k[n_pre_blks * 4 : pre_l].copy_(t_bf[:, 0])
            out_v[n_pre_blks * 4 : pre_l].copy_(t_bf[:, 1])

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

        # Track slot release for exact live-KV telemetry
        rpool = getattr(self.model_runner, "req_to_token_pool", None)
        if rpool is not None and hasattr(rpool, "free"):
            orig_free = rpool.free

            @functools.wraps(orig_free)
            def wrap_free(free_index, _orig=orig_free):
                try:
                    if isinstance(free_index, int):
                        ctrl.slot_live_tokens.pop(free_index, None)
                    elif torch.is_tensor(free_index):
                        for idx in free_index.tolist():
                            ctrl.slot_live_tokens.pop(int(idx), None)
                    elif isinstance(free_index, (list, tuple)):
                        for idx in free_index:
                            ctrl.slot_live_tokens.pop(int(idx), None)
                except Exception:
                    pass
                return _orig(free_index)

            rpool.free = wrap_free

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

        orig_ext = fb._forward_extend

        @functools.wraps(orig_ext)
        def wrap_extend(q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices=None, **kwargs):
            if not ctrl.offload_active or not save_kv_cache:
                return orig_ext(q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs)
            q_idx = QSA_TO_IDX[layer.layer_id]
            q3 = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
            num_output_rows = q3.shape[0]
            num_valid_rows = topk_indices.shape[0]
            if num_valid_rows == 0 or not forward_batch.extend_seq_lens_cpu:
                return orig_ext(q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs)
            q3 = q3[:num_valid_rows]
            topk_i32 = topk_indices.to(torch.int32).contiguous()

            extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
            sequence_lens = [int(x) for x in forward_batch.seq_lens_cpu]
            prefix_lens = [sequence_lens[i] - extend_lens[i] for i in range(len(extend_lens))]
            req_slots = [int(x) for x in forward_batch.req_pool_indices.tolist()[:len(extend_lens)]]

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
                ctrl.lib.mflash_cg_drain_flushes(ctrl.eng)
                out_parts = []
                off = 0
                for r_slot, c_len, p_len, tot in zip(req_slots, extend_lens, prefix_lens, sequence_lens):
                    q_req = q3[off : off + c_len]
                    top_req = topk_i32[off : off + c_len]
                    k_req = k[off : off + c_len].reshape(c_len, 2, 256)
                    v_req = v[off : off + c_len].reshape(c_len, 2, 256)
                    off += c_len

                    if p_len == 0:
                        cu_q = torch.tensor([0, c_len], dtype=torch.int32, device=q.device)
                        out_req = sparse_gqa_fwd_interface_triton(
                            q_req.contiguous(), k_req.contiguous(), v_req.contiguous(),
                            tot, top_req.contiguous(), cu_q, layer.scaling,
                        )
                        out_parts.append(out_req)
                        continue

                    n_pre_blks = p_len // 4
                    p_rem = p_len % 4
                    if tot <= 131072:
                        sk, sv = ctrl.ensure_chunk_scratch(tot)
                        ctrl._load_prefix_to_gpu(r_slot, q_idx, p_len, q3.dtype, sk, sv)
                        sk[p_len:tot].copy_(k_req)
                        sv[p_len:tot].copy_(v_req)
                        cu_q = torch.tensor([0, c_len], dtype=torch.int32, device=q.device)
                        cu_k = torch.tensor([0, tot], dtype=torch.int32, device=q.device)
                        seq_t = torch.tensor([tot], dtype=torch.int32, device=q.device)
                        out_req = sparse_gqa_fwd_interface_triton_ck(
                            q_req.contiguous(), sk, sv, top_req.contiguous(), cu_q, cu_k, seq_t, layer.scaling, max_q=c_len,
                        )
                        out_parts.append(out_req)
                    else:
                        ctrl.release_chunk_scratch()
                        out_req = torch.empty((c_len, layer.tp_q_head_num, layer.head_dim), dtype=q3.dtype, device=q.device)
                        sub_q = 256
                        tile_q = 64
                        cu_q_tile = torch.zeros((2,), dtype=torch.int32, device=q.device)
                        cu_k_tile = torch.zeros((2,), dtype=torch.int32, device=q.device)
                        kv_lens_tile = torch.zeros((1,), dtype=torch.int32, device=q.device)
                        pre_aligned_end = n_pre_blks * 4
                        tail_bf_req = (
                            ctrl.tail_kv[r_slot, q_idx, :p_rem].view(torch.float8_e4m3fn).to(q3.dtype)
                            if p_rem > 0 else None
                        )

                        for s0 in range(0, c_len, sub_q):
                            s1 = min(c_len, s0 + sub_q)
                            sub_top = top_req[s0:s1]
                            valid_sub = sub_top >= 0
                            pre_toks_sub = sub_top[valid_sub & (sub_top < pre_aligned_end)]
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
                                sub_idx = top_req[r0:r1]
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
                                        tk[cur_mask] = k_req[ctoks]
                                        tv[cur_mask] = v_req[ctoks]
                                    if tail_bf_req is not None:
                                        tail_mask = (uniq_toks >= pre_aligned_end) & (uniq_toks < p_len)
                                        if bool(tail_mask.any().item()):
                                            ttoks = uniq_toks[tail_mask] - pre_aligned_end
                                            tk[tail_mask] = tail_bf_req[ttoks, 0]
                                            tv[tail_mask] = tail_bf_req[ttoks, 1]
                                    pre_mask = uniq_toks < pre_aligned_end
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
                                    q_req[r0:r1].contiguous(), tk, tv, remapped, cu_q_tile, cu_k_tile, kv_lens_tile,
                                    layer.scaling, max_q=qt,
                                )
                                out_req[r0:r1].copy_(out_t)
                                del tk, tv, remapped, out_t
                            del g_blks_u8, uniq_pre_bids
                        out_parts.append(out_req)
                output = torch.cat(out_parts, dim=0)

            # Flush complete 4-token blocks of each request to NVMe SSD (handling unaligned prefix remainder cleanly)
            off = 0
            for r_slot, ext_l, pre_l in zip(req_slots, extend_lens, prefix_lens):
                assert r_slot < ctrl.max_slots, f"r_slot={r_slot} >= max_slots={ctrl.max_slots}"
                if q_idx == 0 and pre_l == 0:
                    ctrl.global_req_epoch += 1
                    ctrl.slot_to_greq[r_slot] = ctrl.global_req_epoch
                    ctrl.total_registered_reqs += 1
                    ctrl.lib.mflash_cg_register_request(ctrl.eng, r_slot, ctrl.global_req_epoch, ctrl.blks_per_slot * 4)
                if q_idx == 0:
                    ctrl._update_live_tokens(r_slot, pre_l + ext_l)
                greq = ctrl.slot_to_greq[r_slot]
                kr = k[off : off + ext_l].reshape(ext_l, 2, 256).to(torch.float8_e4m3fn).view(torch.uint8)
                vr = v[off : off + ext_l].reshape(ext_l, 2, 256).to(torch.float8_e4m3fn).view(torch.uint8)
                p_rem = pre_l % 4
                if p_rem > 0:
                    tail_u8 = ctrl.tail_kv[r_slot, q_idx, :p_rem]
                    kr = torch.cat([tail_u8[:, 0], kr], dim=0)
                    vr = torch.cat([tail_u8[:, 1], vr], dim=0)
                tot_comb = p_rem + ext_l
                n_full = tot_comb // 4
                n_rem = tot_comb % 4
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
                ctrl.tail_kv[r_slot, q_idx].zero_()
                if n_rem > 0:
                    ctrl.tail_kv[r_slot, q_idx, :n_rem, 0].copy_(kr[n_full * 4 :])
                    ctrl.tail_kv[r_slot, q_idx, :n_rem, 1].copy_(vr[n_full * 4 :])
                off += ext_l

            return fb._pad_extend_output(output, num_output_rows)

        fb._forward_extend = wrap_extend


def install_patches_from_env():
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
    from sglang.srt.mem_cache.memory_pool import NoOpMHATokenToKVPool
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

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
        lib_path = os.environ.get("MFLASHKV_LIB_PATH", "/swe_local/mflash_plugin/libmflash_cg_v2_server.so")
        adapter_path = os.environ.get("MFLASHKV_ADAPTER_PATH", "/work_cache/lookahead_adapters_m3.pt")
        ssd_path = os.environ.get("MFLASHKV_SSD_PATH", "/nvme_tmp/kv_pool_server.bin").encode()
        ssd_gib = float(os.environ.get("MFLASHKV_SSD_GB", "25.0"))
        num_ssd_blocks = int(ssd_gib * 1024 * 1024 * 1024 // 4096)
        hbm_slots = int(os.environ.get("MFLASHKV_HBM_SLOTS", "609280"))
        use_la = int(os.environ.get("MFLASHKV_USE_LOOKAHEAD", "1")) != 0
        residency_bonus = float(os.environ.get("MFLASHKV_RESIDENCY_BONUS", "0.35"))
        max_slots = int(os.environ.get("MFLASHKV_MAX_SLOTS", "32"))
        max_tokens_per_slot = int(os.environ.get("MFLASHKV_MAX_TOKENS_PER_SLOT", "81920"))
        blks_per_slot = (max_tokens_per_slot + 3) // 4
        telemetry_path = os.environ.get("MFLASHKV_TELEMETRY_PATH", "")

        lib = load_mflash_server_lib(lib_path)
        adapters = load_adapters(adapter_path) if use_la else {}
        ctrl = MFlashServerController(
            self,
            lib=lib,
            ssd_path=ssd_path,
            num_ssd_blocks=num_ssd_blocks,
            hbm_slots=hbm_slots,
            use_lookahead=use_la,
            adapters=adapters,
            residency_bonus=residency_bonus,
            max_slots=max_slots,
            blks_per_slot=blks_per_slot,
            telemetry_path=telemetry_path,
        )
        _HOLDER["ctrl"] = ctrl
        print(
            f"[MFlashKV ServerPlugin] Initialized: hbm_slots={hbm_slots} ({hbm_slots*4096/1e9:.2f} GB) "
            f"ssd_gib={ssd_gib} max_slots={ctrl.max_slots} blks_per_slot={blks_per_slot} use_la={use_la} bonus={residency_bonus}",
            flush=True,
        )
        orig_init_cg(self, capture_decode_cuda_graph=capture_decode_cuda_graph)
        ctrl.set_runtime_mode()
        print("[MFlashKV ServerPlugin] CUDA Graphs captured; switched to runtime spill mode!", flush=True)

    ModelRunner.init_cuda_graphs = patched_init_cg
