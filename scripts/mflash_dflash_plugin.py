#!/usr/bin/env python3
"""MFlashKV + DFlash2 Unified 8.00 GiB Plugin for SGLang Qwen4-35B-A3B.

Attaches ONLY to the target worker (`getattr(model_runner, "is_draft_worker", False) == False`),
keeping DFlash2's draft model on HBM with its bounded 2,048-token sliding-window KV ring.

Capabilities:
  1. Raises N-gram SSD decode threshold to 8,192 rows (matched to MFLASH_U_NGRAM_MAX_DECODE_ROWS)
     with zero CPU N-gram table allocation (`apply_ngram_model_load_patches`).
  2. Hooks `QwenSparseAttnBackend._forward_extend` when `forward_mode.is_target_verify()` to route
     [bs * K, 512] Top-K lookups + new FP8 KV through `mflash_u_verify_post_and_pack` -> `trtllm_decode`.
  3. Hooks `DFlashWorkerV2.verify` + `DFlashWorkerV2._accept_block` unconditionally after acceptance
     (before Mamba verify commit) to commit accepted KV via `mflash_u_commit_verify_tokens`.
  4. Reserves ReqToTokenPool slot 0 so every live request slot is >= 1 (`mflash_u_*` valid slot contract).
"""

import ctypes
import functools
import json
import os
import sys
import time
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import bench_unified_engine as bue

CACHE_IDLE = bue.CACHE_IDLE
CACHE_SPILL_NVME = bue.CACHE_SPILL_NVME
QSA_LAYERS = bue.QSA_LAYERS
QSA_TO_IDX = bue.QSA_TO_IDX
MAX_ACTIVE_SLOTS = bue.MAX_ACTIVE_SLOTS
MFLASH_U_NGRAM_MAX_DECODE_ROWS = 8192
MAX_VERIFY_ROWS = 1024
DEFAULT_VERIFY_DRAM_HBM_SLOTS = 16384


def bind_dflash_verify_abi(lib):
    """Bind the 3 additive C ABI verification functions onto an already loaded libmflash_unified.so."""
    if getattr(lib, "_dflash_verify_bound", False):
        return lib

    lib.mflash_u_verify_init.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.mflash_u_verify_init.restype = ctypes.c_int

    lib.mflash_u_verify_post_and_pack.argtypes = [
        ctypes.c_void_p,  # handle
        ctypes.c_int,     # q_idx
        ctypes.c_int,     # bs
        ctypes.c_int,     # K
        ctypes.c_int,     # k_stride
        ctypes.c_int,     # stride
        ctypes.c_uint64,  # d_topk_bids_ptr
        ctypes.c_uint64,  # d_k_new_fp8_ptr
        ctypes.c_uint64,  # d_v_new_fp8_ptr
        ctypes.c_uint64,  # d_req_slots_ptr
        ctypes.c_uint64,  # d_row_seq_lens_ptr
        ctypes.c_uint64,  # d_packed_k_ptr
        ctypes.c_uint64,  # d_packed_v_ptr
        ctypes.c_uint64,  # d_valid_counts_ptr
        ctypes.c_uint64,  # s_main_ptr
        ctypes.c_uint64,  # s_uva_ptr
    ]
    lib.mflash_u_verify_post_and_pack.restype = None

    lib.mflash_u_commit_verify_tokens.argtypes = [
        ctypes.c_void_p,  # handle
        ctypes.c_int,     # bs
        ctypes.c_int,     # K
        ctypes.c_uint64,  # d_req_slots_ptr
        ctypes.c_uint64,  # d_prefix_lens_ptr
        ctypes.c_uint64,  # d_commit_lens_ptr
        ctypes.c_uint64,  # stream_ptr
    ]
    lib.mflash_u_commit_verify_tokens.restype = None

    lib._dflash_verify_bound = True
    return lib


def attach_ngram_ssd_8k(model_runner, lib, eng, ngram_ssd_path: str, ngram_cache_mib: int) -> bool:
    """Attach N-gram SSD cache on the target worker with an 8,192-row decode threshold."""
    if getattr(model_runner, "is_draft_worker", False) or not ngram_ssd_path:
        return False
    ok = bue.attach_ngram_ssd_to_engine(model_runner, lib, eng, ngram_ssd_path, ngram_cache_mib)
    if not ok:
        return False

    emb = model_runner.model.model.layers[1].ple.ple_embedding.ngram_embedding

    def _ngram_gather_8k(input_ids: torch.Tensor, out=None) -> torch.Tensor:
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
            is_pf = 1 if (not torch.cuda.is_current_stream_capturing() and n_rows > MFLASH_U_NGRAM_MAX_DECODE_ROWS) else 0
            st_ptr = int(torch.cuda.current_stream(input_ids.device).cuda_stream)
            rc_g = lib.mflash_u_ngram_gather_async(
                eng, flat_ids.data_ptr(), output.data_ptr(), n_rows, is_pf, st_ptr
            )
            if rc_g != 0:
                raise RuntimeError(f"mflash_u_ngram_gather_async failed rc={rc_g}")
        return output

    emb.gather = _ngram_gather_8k
    return True


def reserve_req_slot_zero(req_to_token_pool):
    """Guarantee ReqToTokenPool never allocates slot 0 so every active slot is >= 1."""
    if req_to_token_pool is None or getattr(req_to_token_pool, "_mflash_slot0_reserved", False):
        return
    if hasattr(req_to_token_pool, "free_slots") and req_to_token_pool.free_slots is not None:
        fs = req_to_token_pool.free_slots
        if isinstance(fs, list):
            if 0 in fs:
                fs.remove(0)
        elif hasattr(fs, "tolist"):
            vals = [v for v in fs.tolist() if v != 0]
            if len(vals) != len(fs):
                import numpy as np
                req_to_token_pool.free_slots = np.array(vals, dtype=fs.dtype) if hasattr(fs, "dtype") else vals
    orig_clear = getattr(req_to_token_pool, "clear", None)
    if callable(orig_clear):
        @functools.wraps(orig_clear)
        def _wrapped_clear(*args, **kwargs):
            res = orig_clear(*args, **kwargs)
            fs2 = getattr(req_to_token_pool, "free_slots", None)
            if isinstance(fs2, list) and 0 in fs2:
                fs2.remove(0)
            return res
        req_to_token_pool.clear = _wrapped_clear

    orig_alloc = getattr(req_to_token_pool, "alloc", None)
    if callable(orig_alloc):
        @functools.wraps(orig_alloc)
        def _wrapped_alloc(need_size: int, *args, **kwargs):
            res = orig_alloc(need_size, *args, **kwargs)
            if res is None:
                return None
            # Defensive fallback if pool re-initialized internally without using free_slots[0]
            if any(int(x) == 0 for x in res):
                extra = orig_alloc(1, *args, **kwargs)
                if extra is not None and len(extra) == 1 and int(extra[0]) != 0:
                    res = [int(extra[0]) if int(x) == 0 else int(x) for x in res]
            return res
        req_to_token_pool.alloc = _wrapped_alloc

    req_to_token_pool._mflash_slot0_reserved = True


def _resolve_trtllm_sparse():
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import _resolve_trtllm_sparse_decode
    return _resolve_trtllm_sparse_decode()


def _sync_runtime_residency_bias(ctrl, tier: int):
    """Set GPU residency bias dynamically: active only on 3-tier NVMe spillover decode/verify."""
    bias_val = float(ctrl.residency_bias) if (tier == CACHE_SPILL_NVME) else 0.0
    ctrl.lib.mflash_u_set_runtime_knobs(
        ctrl.eng,
        ctypes.c_float(bias_val),
        ctypes.c_int32(ctrl.max_gap),
    )


def _extend_multi_req_chunked(ctrl, fb, orig_forward_extend, q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs):
    """Fallback for multi-request chunked prefill when >=1 request has prefix_len > 0."""
    from types import SimpleNamespace
    q3 = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
    num_output_rows = q3.shape[0]
    extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
    sequence_lens = [int(x) for x in forward_batch.seq_lens_cpu]
    req_slots = [int(x) for x in forward_batch.req_pool_indices.tolist()]

    out_chunks = []
    off = 0
    for ext_l, seq_l, r_slot in zip(extend_lens, sequence_lens, req_slots):
        sub_fb = SimpleNamespace(
            forward_mode=forward_batch.forward_mode,
            batch_size=1,
            input_ids=None,
            req_pool_indices=forward_batch.req_pool_indices.new_tensor([r_slot]),
            seq_lens=forward_batch.seq_lens.new_tensor([seq_l]),
            extend_seq_lens=forward_batch.extend_seq_lens.new_tensor([ext_l]),
            extend_seq_lens_cpu=[ext_l],
            seq_lens_cpu=[seq_l],
        )
        sub_out = orig_forward_extend(
            q3[off : off + ext_l],
            k[off : off + ext_l],
            v[off : off + ext_l],
            layer,
            sub_fb,
            save_kv_cache=save_kv_cache,
            topk_indices=topk_indices[off : off + ext_l],
            **kwargs,
        )
        out_chunks.append(sub_out)
        off += ext_l
    out_cat = torch.cat(out_chunks, dim=0) if len(out_chunks) > 1 else out_chunks[0]
    return fb._pad_extend_output(out_cat, num_output_rows)


def _dump_telemetry(ctrl, reason: str = ""):
    """Atomically write controller + engine stats for out-of-process Engine drivers."""
    tpath = getattr(ctrl, "telemetry_path", "")
    if not tpath or not getattr(ctrl, "eng", None):
        return
    try:
        import resource
        import statistics
        st = ctrl.get_stats(timed_steps=max(1, int(getattr(ctrl, "_v_verify_calls", 1))))
        alloc_mib = round(torch.cuda.memory_allocated() / (1024.0 ** 2), 1)
        res_mib = round(torch.cuda.memory_reserved() / (1024.0 ** 2), 1)
        rss_gib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 2), 3)
        ring = getattr(ctrl, "_dflash_draft_kv_ring", None)
        t0 = getattr(ctrl, "_v_decode_t0", None)
        t1 = getattr(ctrl, "_v_decode_t1", None)
        decode_s = round(max(1e-6, t1 - t0), 6) if (t0 is not None and t1 is not None) else None
        step_ms = list(getattr(ctrl, "_v_decode_step_ms", []) or [])
        step_p50_ms = round(float(statistics.median(step_ms)), 3) if step_ms else None
        step_mean_ms = round(float(sum(step_ms) / len(step_ms)), 3) if step_ms else None
        payload = {
            "reason": reason,
            "active_tier": int(ctrl.active_tier),
            "vram_allocated_mib": alloc_mib,
            "vram_reserved_mib": res_mib,
            "host_rss_gib": rss_gib,
            "draft_kv_ring_active": ring is not None,
            "verify_calls": int(getattr(ctrl, "_v_verify_calls", 0)),
            "decode_s": decode_s,
            "step_p50_ms": step_p50_ms,
            "step_mean_ms": step_mean_ms,
            "step_count": len(step_ms),
            "stats": st,
        }
        tmp = tpath + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, tpath)
    except Exception:
        pass


def _install_verify_and_indexer_hooks(ctrl, model_runner):
    """Hook QwenSparseAttnBackend._forward_extend for is_target_verify() + optional --approx bias."""
    if getattr(model_runner, "is_draft_worker", False):
        return
    if getattr(ctrl, "_dflash_verify_hooks_installed", False):
        return

    bind_dflash_verify_abi(ctrl.lib)
    dev = model_runner.device
    max_verify_rows = MAX_VERIFY_ROWS
    v_dram_hbm_slots = int(getattr(ctrl, "verify_dram_hbm_slots", DEFAULT_VERIFY_DRAM_HBM_SLOTS))
    rc = ctrl.lib.mflash_u_verify_init(ctrl.eng, max_verify_rows, v_dram_hbm_slots)
    assert rc == 0, f"mflash_u_verify_init failed rc={rc}"

    ctrl._v_req_slots = torch.zeros(MAX_ACTIVE_SLOTS, dtype=torch.int32, device=dev)
    ctrl._v_commit_req_slots = torch.zeros(MAX_ACTIVE_SLOTS, dtype=torch.int32, device=dev)
    ctrl._v_prefix_lens = torch.zeros(MAX_ACTIVE_SLOTS, dtype=torch.int32, device=dev)
    ctrl._v_commit_lens = torch.zeros(MAX_ACTIVE_SLOTS, dtype=torch.int32, device=dev)
    ctrl._v_row_seq_lens = torch.zeros(max_verify_rows, dtype=torch.int32, device=dev)
    ctrl._v_valid_counts = torch.zeros(max_verify_rows, dtype=torch.int32, device=dev)
    ctrl._v_approx_row_reqs = torch.zeros(max_verify_rows, dtype=torch.int32, device=dev)
    ctrl._v_approx_comp_lens = torch.zeros(max_verify_rows, dtype=torch.int32, device=dev)
    ctrl._v_topk_i32 = torch.zeros((max_verify_rows, 512), dtype=torch.int32, device=dev)
    ctrl._v_k_fp8 = torch.zeros((max_verify_rows, 2, 256), dtype=torch.uint8, device=dev)
    ctrl._v_v_fp8 = torch.zeros((max_verify_rows, 2, 256), dtype=torch.uint8, device=dev)
    ctrl._v_prepared_slots = set()
    ctrl._v_dirty_slots = set()
    ctrl._v_pending_commit_req_slots = None
    ctrl._v_verify_calls = 0
    ctrl._v_decode_t0 = None
    ctrl._v_decode_t1 = None
    ctrl._v_decode_step_t = None
    ctrl._v_decode_step_ms = []

    req_pool = getattr(model_runner, "req_to_token_pool", None)
    if req_pool is not None and callable(getattr(req_pool, "free", None)) and not getattr(req_pool, "_mflash_free_hooked", False):
        orig_free = req_pool.free

        @functools.wraps(orig_free)
        def _wrap_free(free_index, *args, **kwargs):
            def _extract_slot(obj):
                kv = getattr(obj, "kv", None)
                if kv is not None and getattr(kv, "req_pool_idx", None) is not None:
                    return int(kv.req_pool_idx)
                if getattr(obj, "req_pool_idx", None) is not None:
                    return int(obj.req_pool_idx)
                return None

            s0 = _extract_slot(free_index)
            if s0 is not None:
                slots = [s0]
            elif isinstance(free_index, int):
                slots = [free_index]
            elif torch.is_tensor(free_index):
                slots = [int(x) for x in free_index.detach().cpu().tolist()]
            elif free_index is not None:
                slots = []
                for x in free_index:
                    sx = _extract_slot(x)
                    slots.append(sx if sx is not None else int(x))
            else:
                slots = []
            for s in slots:
                ctrl._v_prepared_slots.discard(s)
                ctrl._v_dirty_slots.discard(s)
            res = orig_free(free_index, *args, **kwargs)
            if len(ctrl._v_prepared_slots) == 0:
                if getattr(ctrl, "_v_decode_t0", None) is not None and getattr(ctrl, "_v_decode_t1", None) is None:
                    torch.cuda.synchronize()
                    ctrl._v_decode_t1 = time.perf_counter()
                torch.cuda.empty_cache()
            _dump_telemetry(ctrl, reason="req_free")
            return res

        req_pool.free = _wrap_free
        req_pool._mflash_free_hooked = True

    # Hook QSA Indexer residency bias on decode/verify (GPU bias=0 unless CACHE_SPILL_NVME)
    if float(ctrl.residency_bias) != 0.0:
        from sglang.kernels.ops.attention.fast_topk import fast_topk
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
        from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices, qsa_fast_topk
        from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode

        for lid, layer in enumerate(model_runner.model.model.layers):
            if lid not in QSA_TO_IDX:
                continue
            q_idx = QSA_TO_IDX[lid]
            idx_mod = layer.indexer
            orig_idx_fwd = idx_mod._forward_impl

            @functools.wraps(orig_idx_fwd)
            def _wrap_approx_idx(
                hidden_states,
                positions,
                forward_batch,
                indexer_metadata,
                cp_global_rope_positions=None,
                _orig=orig_idx_fwd,
                _idx=idx_mod,
                _lid=lid,
                _q_idx=q_idx,
            ):
                forward_mode = forward_batch.forward_mode
                is_verify = getattr(forward_mode, "is_target_verify", lambda: False)()
                if (
                    not ctrl.offload_active
                    or (ctrl.active_tier == CACHE_IDLE and not torch.cuda.is_current_stream_capturing())
                    or not (forward_mode.is_decode() or is_verify)
                ):
                    return _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)

                num_valid = indexer_metadata.get_token_to_batch_idx().numel()
                if num_valid <= 0 or num_valid > ctrl._v_approx_row_reqs.shape[0]:
                    return _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)
                hs = hidden_states[:num_valid]
                pos = positions[:, :num_valid] if positions.ndim == 2 else positions[:num_valid]
                lpos = getattr(indexer_metadata, "decode_logical_positions", None)
                if lpos is None:
                    lpos = indexer_metadata.get_seqlens_expanded() - 1
                lpos = lpos[:num_valid]
                state_slots = indexer_metadata.pending_ring_slots
                if state_slots is None:
                    state_slots = _idx._pending_ring_slots(
                        indexer_metadata,
                        lpos,
                        indexer_metadata.compress_member_rows is not None,
                    )
                q_heads_padded = ((_idx.index_n_heads + 7) // 8) * 8
                q, token_k, state_stored = _idx.project_qk(
                    hs, pos, pool=indexer_metadata.token_to_kv_pool,
                    cache_loc=state_slots, q_heads_padded=q_heads_padded,
                )
                _idx.update_key_state_and_compress(
                    token_k, lpos, pos, indexer_metadata,
                    state_slots=state_slots, state_stored=state_stored,
                )
                comp_cache, page_table, comp_lens, max_model_len = indexer_metadata.get_decode_mqa_inputs(_lid)
                use_fast_topk = (
                    q.is_cuda
                    and _idx.block_topk == 512
                    and not is_batch_invariant_mode_enabled()
                )
                logits = qsa_mqa_decode(
                    q, comp_cache, page_table, comp_lens, max_model_len,
                    min_scored_len=_idx.block_topk if use_fast_topk else 0,
                )
                req_pool_n = int(forward_batch.req_pool_indices.numel())
                comp_i32 = comp_lens[:num_valid].to(torch.int32)
                if req_pool_n > 0:
                    tok2b = indexer_metadata.get_token_to_batch_idx()[:num_valid].long().clamp(0, req_pool_n - 1)
                    row_reqs = forward_batch.req_pool_indices.index_select(0, tok2b).to(torch.int32)
                    ctrl._v_approx_row_reqs[:num_valid].copy_(row_reqs)
                    ctrl._v_approx_comp_lens[:num_valid].copy_(comp_i32)
                    st = torch.cuda.current_stream(q.device).cuda_stream
                    ctrl.lib.mflash_u_apply_residency_bias(
                        ctrl.eng, _q_idx, num_valid, logits.shape[1],
                        logits.data_ptr(), 0,
                        ctrl._v_approx_row_reqs.data_ptr(),
                        ctrl._v_approx_comp_lens.data_ptr(),
                        st,
                    )
                if use_fast_topk:
                    block_indices = fast_topk(logits, comp_i32, topk=_idx.block_topk, row_starts=None)
                else:
                    row_starts = torch.zeros_like(comp_i32, dtype=torch.int32)
                    block_indices = qsa_fast_topk(logits, row_starts, comp_i32, topk=_idx.block_topk)
                if q.is_cuda and indexer_metadata.defer_block_expansion:
                    return block_indices
                return expand_qsa_block_indices(
                    block_indices,
                    lpos,
                    indexer_metadata.get_seqlens_int32()[:num_valid],
                    compress_ratio=_idx.compress_ratio,
                    token_topk=_idx.token_topk,
                )

            idx_mod._forward_impl = _wrap_approx_idx

    # Hook QwenSparseAttnBackend._forward_extend BEFORE existing wrap_extend
    fb = ctrl.full_backend
    orig_forward_extend = fb._forward_extend
    pool = fb.token_to_kv_pool
    trtllm_decode = _resolve_trtllm_sparse()

    @functools.wraps(orig_forward_extend)
    def _wrap_verify_forward_extend(q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices=None, **kwargs):
        is_verify = getattr(forward_batch.forward_mode, "is_target_verify", lambda: False)()
        if not is_verify:
            if ctrl.offload_active and save_kv_cache and layer.layer_id in QSA_TO_IDX and forward_batch.forward_mode.is_extend():
                q_idx_ext = QSA_TO_IDX[layer.layer_id]
                extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
                sequence_lens = [int(x) for x in forward_batch.seq_lens_cpu]
                prefix_lens = [sequence_lens[i] - extend_lens[i] for i in range(len(extend_lens))]
                if (
                    q_idx_ext == 0
                    and not torch.cuda.is_current_stream_capturing()
                    and len(ctrl._v_prepared_slots) == 0
                    and len(ctrl._v_dirty_slots) == 0
                    and any(p == 0 for p in prefix_lens)
                ):
                    ctrl.reset_for_new_workload()
                    ctrl.reset_stats()
                    ctrl._v_verify_calls = 0
                    ctrl._v_decode_t0 = None
                    ctrl._v_decode_t1 = None
                    ctrl._v_decode_step_t = None
                    ctrl._v_decode_step_ms = []
                for rs_dirty in forward_batch.req_pool_indices.tolist():
                    if int(rs_dirty) > 0:
                        ctrl._v_dirty_slots.add(int(rs_dirty))
                if len(extend_lens) > 1 and any(p > 0 for p in prefix_lens):
                    return _extend_multi_req_chunked(
                        ctrl, fb, orig_forward_extend, q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs
                    )
            return orig_forward_extend(q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs)

        if not (ctrl.offload_active and save_kv_cache) or topk_indices is None or layer.layer_id not in QSA_TO_IDX:
            return orig_forward_extend(q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs)

        q_idx = QSA_TO_IDX[layer.layer_id]
        q3 = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        num_output_rows = q3.shape[0]
        num_valid_rows = topk_indices.shape[0]
        assert num_valid_rows <= MAX_VERIFY_ROWS, f"num_valid_rows={num_valid_rows} > MAX_VERIFY_ROWS={MAX_VERIFY_ROWS}"
        assert topk_indices.shape[1] <= 512, f"Expected compressed topk <= 512, got {topk_indices.shape}"
        q3 = q3[:num_valid_rows]

        bs = int(forward_batch.req_pool_indices.numel())
        if bs <= 0 or bs > MAX_ACTIVE_SLOTS or num_valid_rows % bs != 0:
            raise RuntimeError(f"Unexpected DFlash2 verify shape: num_valid_rows={num_valid_rows}, bs={bs}")
        K = num_valid_rows // bs

        ctrl._v_req_slots[:bs].copy_(forward_batch.req_pool_indices[:bs].to(torch.int32))
        metadata = fb._resolve_metadata(forward_batch)
        row_seq_lens = metadata.sequence_lengths[:num_valid_rows]
        if row_seq_lens.dtype != torch.int32 or not row_seq_lens.is_contiguous():
            ctrl._v_row_seq_lens[:num_valid_rows].copy_(row_seq_lens.to(torch.int32))
            seq_ptr = ctrl._v_row_seq_lens.data_ptr()
        else:
            seq_ptr = row_seq_lens.data_ptr()

        topk = topk_indices.shape[1]
        if topk_indices.dtype != torch.int32 or not topk_indices.is_contiguous():
            ctrl._v_topk_i32[:num_valid_rows, :topk].copy_(topk_indices.to(torch.int32))
            topk_ptr = ctrl._v_topk_i32.data_ptr()
        else:
            topk_ptr = topk_indices.data_ptr()

        k_fp8_u8 = k[:num_valid_rows].reshape(num_valid_rows, 2, 256).to(torch.float8_e4m3fn).view(torch.uint8)
        v_fp8_u8 = v[:num_valid_rows].reshape(num_valid_rows, 2, 256).to(torch.float8_e4m3fn).view(torch.uint8)
        ctrl._v_k_fp8[:num_valid_rows].copy_(k_fp8_u8)
        ctrl._v_v_fp8[:num_valid_rows].copy_(v_fp8_u8)

        compress_ratio = fb.compress_ratio
        topk_exp = topk * compress_ratio + compress_ratio - 1
        page = 32
        pages_per_row = (topk_exp + page - 1) // page
        stride = pages_per_row * page
        device = q.device

        capacity_rows = fb._cuda_graph_max_tokens if metadata.is_cuda_graph else num_valid_rows
        pool = fb.token_to_kv_pool
        lr = pool.layer_router.read(layer.layer_id)
        num_kv_heads = lr.key().shape[1]
        head_dim = lr.key().shape[2]
        packed_k, packed_v = fb._get_fa2_scratch(max(capacity_rows, num_valid_rows) * stride, num_kv_heads, head_dim, q.dtype, device)
        cu_strided, block_tables = fb._get_trtllm_sparse_tables(num_valid_rows, pages_per_row, page, device)
        valid_counts = ctrl._v_valid_counts[:num_valid_rows]
        st = torch.cuda.current_stream(device).cuda_stream

        ctrl.lib.mflash_u_verify_post_and_pack(
            ctrl.eng, q_idx, bs, K, topk, stride,
            topk_ptr,
            ctrl._v_k_fp8.data_ptr(),
            ctrl._v_v_fp8.data_ptr(),
            ctrl._v_req_slots.data_ptr(),
            seq_ptr,
            packed_k.data_ptr(),
            packed_v.data_ptr(),
            valid_counts.data_ptr(),
            st,
            0,
        )

        kc = packed_k[: num_valid_rows * stride].view(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
        vc = packed_v[: num_valid_rows * stride].view(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
        if fb._trtllm_workspace is None:
            fb._trtllm_workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes
        key = (num_valid_rows, q3.shape[1], device)
        if key not in fb._trtllm_counters:
            sz = get_trtllm_gen_multi_ctas_kv_counter_bytes(
                num_valid_rows, q3.shape[1], torch.cuda.get_device_properties(device).multi_processor_count,
            )
            fb._trtllm_counters[key] = torch.zeros(sz, dtype=torch.uint8, device=device)

        if trtllm_decode is None:
            raise RuntimeError("trtllm_decode unavailable on this GPU")
        output = trtllm_decode(
            query=q3.contiguous(),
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
        return fb._pad_extend_output(output, num_output_rows)

    fb._forward_extend = _wrap_verify_forward_extend

    # Ensure AR decode transitions activate prepare_decode cleanly when running under Scheduler without DFlashWorkerV2
    orig_mr_fwd = model_runner.forward
    if not getattr(orig_mr_fwd, "_mflash_ar_wrapped", False):
        @functools.wraps(orig_mr_fwd)
        def _wrap_mr_forward(forward_batch, *args, **kwargs):
            fm = forward_batch.forward_mode
            is_idle = getattr(fm, "is_idle", lambda: False)()
            is_verify = getattr(fm, "is_target_verify", lambda: False)()
            if not torch.cuda.is_current_stream_capturing() and fm.is_decode() and not is_idle and not is_verify:
                ensure_batch_prepared(ctrl, forward_batch.req_pool_indices)
                if getattr(ctrl, "_v_decode_t0", None) is None:
                    torch.cuda.synchronize()
                    t_now = time.perf_counter()
                    ctrl._v_decode_t0 = t_now
                    ctrl._v_decode_step_t = t_now
                out_fwd = orig_mr_fwd(forward_batch, *args, **kwargs)
                t_end = time.perf_counter()
                if ctrl._v_decode_step_t is not None and getattr(ctrl, "_v_verify_calls", 0) >= 1:
                    ctrl._v_decode_step_ms.append((t_end - ctrl._v_decode_step_t) * 1000.0)
                ctrl._v_decode_step_t = t_end
                ctrl._v_verify_calls = int(getattr(ctrl, "_v_verify_calls", 0)) + 1
                return out_fwd
            return orig_mr_fwd(forward_batch, *args, **kwargs)
        _wrap_mr_forward._mflash_ar_wrapped = True
        model_runner.forward = _wrap_mr_forward

    ctrl._dflash_verify_hooks_installed = True


def ensure_batch_prepared(ctrl, req_pool_indices: torch.Tensor, reserve_decode_blks: int = 64):
    """Synchronize newly prefilled requests into MFlashKV HBM/DRAM/NVMe decode route before verify/decode."""
    if ctrl is None or req_pool_indices is None or req_pool_indices.numel() == 0:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    slots_list = [int(x) for x in req_pool_indices.tolist() if int(x) > 0]
    if not slots_list:
        return
    cur_set = set(slots_list)
    need_prep = (
        bool(cur_set & ctrl._v_dirty_slots)
        or not cur_set.issubset(ctrl._v_prepared_slots)
        or ctrl.active_tier == CACHE_IDLE
    )
    if need_prep:
        import numpy as np
        torch.cuda.synchronize()
        arr = np.ascontiguousarray(sorted(cur_set), dtype=np.int32)
        route = ctrl.prepare_decode(arr, reserve_decode_blks=reserve_decode_blks)
        ctrl.set_idle(False)
        _sync_runtime_residency_bias(ctrl, route)
        ctrl._v_prepared_slots = set(cur_set)
        ctrl._v_dirty_slots.difference_update(cur_set)
        _dump_telemetry(ctrl, reason="prepare_decode")


def hook_dflash_worker(dflash_worker_cls, ctrl_holder: dict):
    """Wrap DFlashWorkerV2.forward_batch_generation and _accept_block for prepare_decode & verify commit."""
    if getattr(dflash_worker_cls, "_mflash_dflash_patched", False):
        return

    orig_init = dflash_worker_cls.__init__
    orig_fwd_batch_gen = dflash_worker_cls.forward_batch_generation
    orig_accept_block = dflash_worker_cls._accept_block

    @functools.wraps(orig_init)
    def _wrap_dw_init(self, *args, **kwargs):
        res = orig_init(self, *args, **kwargs)
        # Disable SGLang aux side-stream CUDA graph under MFlashKV unified runtime:
        # _aux_overlap lacks join_aux synchronization with MFlashKV's 3-tier stream/pool
        # transitions and triggers CUDA_ERROR_ILLEGAL_ADDRESS under ROUTE_TRITIER_SPILL.
        self._use_aux_graph = False
        self._aux_overlap = False
        ctrl = ctrl_holder.get("ctrl")
        if ctrl is not None:
            ctrl._dflash_draft_kv_ring = getattr(self, "draft_kv_ring", None)
        return res

    @functools.wraps(orig_fwd_batch_gen)
    def _wrap_dw_fwd_batch_gen(self, batch, *args, **kwargs):
        ctrl = ctrl_holder.get("ctrl")
        fm = getattr(batch, "forward_mode", None) if batch is not None else None
        is_decode_verify = (
            fm is not None
            and not fm.is_extend()
            and not getattr(batch, "is_extend_in_batch", False)
            and not getattr(fm, "is_idle", lambda: False)()
        )
        if ctrl is not None and is_decode_verify:
            bs = batch.batch_size() if hasattr(batch, "batch_size") else int(batch.req_pool_indices.numel())
            if bs > 0:
                r_slots = batch.req_pool_indices[:bs]
                ensure_batch_prepared(ctrl, r_slots)
                if getattr(ctrl, "_v_decode_t0", None) is None:
                    torch.cuda.synchronize()
                    t_now = time.perf_counter()
                    ctrl._v_decode_t0 = t_now
                    ctrl._v_decode_step_t = t_now
                ctrl._v_pending_commit_req_slots = r_slots
                ctrl._v_verify_calls = int(getattr(ctrl, "_v_verify_calls", 0)) + 1
            else:
                ctrl._v_pending_commit_req_slots = None
        try:
            ret_v = orig_fwd_batch_gen(self, batch, *args, **kwargs)
            if (
                ctrl is not None
                and is_decode_verify
                and getattr(ctrl, "_v_decode_step_t", None) is not None
                and getattr(ctrl, "_v_verify_calls", 0) >= 2
            ):
                t_end = time.perf_counter()
                ctrl._v_decode_step_ms.append((t_end - ctrl._v_decode_step_t) * 1000.0)
                ctrl._v_decode_step_t = t_end
            return ret_v
        finally:
            if ctrl is not None and is_decode_verify:
                ctrl._v_pending_commit_req_slots = None

    @functools.wraps(orig_accept_block)
    def _wrap_dw_accept_block(
        self,
        candidates,
        next_token_logits,
        sampling_info,
        draft_input,
        prefix_lens,
        bs,
        target_predict=None,
        cutoff_verify_lens=None,
        *args,
        **kwargs,
    ):
        ret = orig_accept_block(
            self,
            candidates=candidates,
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            draft_input=draft_input,
            prefix_lens=prefix_lens,
            bs=bs,
            target_predict=target_predict,
            cutoff_verify_lens=cutoff_verify_lens,
            *args,
            **kwargs,
        )
        ctrl = ctrl_holder.get("ctrl")
        if ctrl is not None and ctrl.offload_active and ctrl._v_pending_commit_req_slots is not None and bs > 0:
            # ret = (accept_len, commit_lens, bonus, out_tokens, new_seq_lens, cap_trim_lens)
            commit_lens = ret[1]
            r_slots = ctrl._v_pending_commit_req_slots[:bs]
            ctrl._v_commit_req_slots[:bs].copy_(r_slots.to(torch.int32))
            ctrl._v_prefix_lens[:bs].copy_(prefix_lens[:bs].to(torch.int32))
            ctrl._v_commit_lens[:bs].copy_(commit_lens[:bs].to(torch.int32))
            st = torch.cuda.current_stream(r_slots.device).cuda_stream
            ctrl.lib.mflash_u_commit_verify_tokens(
                ctrl.eng,
                int(bs),
                int(self.block_size),
                ctrl._v_commit_req_slots.data_ptr(),
                ctrl._v_prefix_lens.data_ptr(),
                ctrl._v_commit_lens.data_ptr(),
                st,
            )
        return ret

    dflash_worker_cls.__init__ = _wrap_dw_init
    dflash_worker_cls.forward_batch_generation = _wrap_dw_fwd_batch_gen
    dflash_worker_cls._accept_block = _wrap_dw_accept_block
    dflash_worker_cls._mflash_dflash_patched = True


def apply_dflash_unified_engine(cfg: dict) -> dict:
    """Install all MFlashKV + DFlash2 hooks in-process before ModelRunner loads weights."""
    so_path = cfg.get("so_path", bue.DEFAULT_SO)
    ngram_ssd_path = str(cfg.get("ngram_ssd_path", "") or "")
    hbm_slots = int(cfg.get("hbm_slots", 480000))
    dram_gib = float(cfg.get("dram_gib", 7.5))
    max_logical_blks = int(cfg.get("max_logical_blks", 393216))
    max_ctx_tokens = int(cfg.get("max_ctx_tokens", 132096))
    ngram_cache_mib = int(cfg.get("ngram_cache_mib", 512))
    force_spill = int(cfg.get("force_spill", 0))
    use_lookahead = bool(cfg.get("use_lookahead", False))
    residency_bias = float(cfg.get("residency_bias", 0.35))
    max_gap = int(cfg.get("max_gap", 1))
    verify_dram_hbm_slots = int(cfg.get("verify_dram_hbm_slots", DEFAULT_VERIFY_DRAM_HBM_SLOTS))

    if ngram_ssd_path:
        bue.apply_ngram_model_load_patches(ngram_ssd_path)

    lib = bue.load_unified_lib(so_path)
    bind_dflash_verify_abi(lib)

    adapters = {}
    if use_lookahead:
        adapters = bue.load_adapters(cfg.get("adapters_path", bue.DEFAULT_ADAPTERS))

    holder = {"ctrl": None}

    ctrl_kwargs = dict(
        ssd_path=str(cfg.get("ssd_path", "/nvme_tmp/dflash2_unified_kv.bin")),
        max_logical_blks=max_logical_blks,
        hbm_slots=hbm_slots,
        dram_gib=dram_gib,
        ngram_ssd_path=ngram_ssd_path,
        ngram_cache_mib=ngram_cache_mib,
        use_lookahead=use_lookahead,
        force_spill=force_spill,
        residency_bias=residency_bias,
        max_gap=max_gap,
    )

    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
    from sglang.srt.mem_cache.memory_pool import NoOpMHATokenToKVPool
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    if not getattr(ModelRunner, "_mflash_dflash_mr_patched", False):
        orig_qsa_init = QSATokenToKVPool.__init__

        class _UnifiedNoOpPool(NoOpMHATokenToKVPool):
            def set_kv_buffer(self, *args, **kwargs):
                return
            def get_key_buffer(self, layer_id: int):
                return self.k_buffer[layer_id - self.start_layer].view(self.dtype)
            def get_value_buffer(self, layer_id: int):
                return self.v_buffer[layer_id - self.start_layer].view(self.dtype)

        @functools.wraps(orig_qsa_init)
        def _patched_qsa_init(self, *args, **kwargs):
            kwargs["full_kv_pool_class"] = _UnifiedNoOpPool
            return orig_qsa_init(self, *args, **kwargs)

        QSATokenToKVPool.__init__ = _patched_qsa_init

        @staticmethod
        def _patched_supports_fused(pool):
            storage = pool.full_kv_pool if type(pool).__name__ in ("HybridLinearKVPool", "QSATokenToKVPool") else pool
            return (
                isinstance(storage, NoOpMHATokenToKVPool)
                and not storage.is_quantized_kv_cache
                and storage.dtype in (torch.bfloat16, torch.float8_e4m3fn)
            )

        QwenSparseAttnBackend._supports_fused_kv_pool = _patched_supports_fused

        def _patched_compute_cell_size(self, kvc, num_layers: int, dcp_size=None):
            return self._compute_qsa_cell_size(
                hf_config=kvc.model_config.hf_config,
                num_layers=num_layers,
                kv_shard_size=kvc.kv_shard_size,
            )

        DefaultPoolConfigurator._compute_cell_size = _patched_compute_cell_size

        # Reserve slot 0 cleanly only for target pool (not draft)
        orig_alloc_mem = ModelRunner.alloc_memory_pool
        @functools.wraps(orig_alloc_mem)
        def _patched_alloc_mem(self, *args, **kwargs):
            res = orig_alloc_mem(self, *args, **kwargs)
            if not getattr(self, "is_draft_worker", False) and getattr(self, "req_to_token_pool", None) is not None:
                reserve_req_slot_zero(self.req_to_token_pool)
            return res
        ModelRunner.alloc_memory_pool = _patched_alloc_mem

        orig_init_cg = ModelRunner.init_cuda_graphs

        @functools.wraps(orig_init_cg)
        def _patched_init_cg(self, capture_decode_cuda_graph: bool = True):
            if getattr(self, "is_draft_worker", False):
                # Draft worker stays purely in HBM with bounded DFlashDraftKVRing; NEVER offload or attach N-gram!
                return orig_init_cg(self, capture_decode_cuda_graph=capture_decode_cuda_graph)

            reserve_req_slot_zero(getattr(self, "req_to_token_pool", None))
            # Skip N-gram re-attach inside UnifiedEngineController.__init__; we attach with 8K threshold directly below!
            saved_ng = ctrl_kwargs.pop("ngram_ssd_path", "")
            ctrl = bue.UnifiedEngineController(
                self,
                lib,
                adapters=adapters,
                max_ctx_tokens=max_ctx_tokens,
                ngram_ssd_path="",
                **ctrl_kwargs,
            )
            ctrl_kwargs["ngram_ssd_path"] = saved_ng
            ctrl.verify_dram_hbm_slots = verify_dram_hbm_slots
            ctrl.next_expected_tokens = int(max_ctx_tokens)
            ctrl.telemetry_path = str(cfg.get("telemetry_path", "") or "")
            if saved_ng:
                ok_ng = attach_ngram_ssd_8k(self, lib, ctrl.eng, saved_ng, ngram_cache_mib)
                ctrl.ngram_attached = ok_ng
            holder["ctrl"] = ctrl
            _install_verify_and_indexer_hooks(ctrl, self)
            # Keep CACHE_IDLE and GPU residency bias=0 during CUDA Graph warmup/capture!
            ctrl.offload_active = True
            ctrl.set_idle(True)
            _sync_runtime_residency_bias(ctrl, CACHE_IDLE)
            res = orig_init_cg(self, capture_decode_cuda_graph=capture_decode_cuda_graph)
            torch.cuda.empty_cache()
            return res

        ModelRunner.init_cuda_graphs = _patched_init_cg
        ModelRunner._mflash_dflash_mr_patched = True

    hook_dflash_worker(DFlashWorkerV2, holder)
    return holder


def generate_sitecustomize(hook_dir: str) -> str:
    """Create a tiny env-gated sitecustomize.py inside hook_dir for sglang.Engine subprocess injection."""
    os.makedirs(hook_dir, exist_ok=True)
    sc_path = os.path.join(hook_dir, "sitecustomize.py")
    content = f"""import json, os, sys, traceback
if os.environ.get("MFLASH_DFLASH_ENABLE", "0") == "1":
    try:
        _scripts = {repr(_THIS_DIR)}
        if _scripts not in sys.path:
            sys.path.insert(0, _scripts)
        _cfg_path = os.environ.get("MFLASH_DFLASH_CONFIG_JSON", "")
        if _cfg_path and os.path.exists(_cfg_path):
            with open(_cfg_path, "r") as _f:
                _cfg = json.load(_f)
            import mflash_dflash_plugin as _mdp
            _mdp.apply_dflash_unified_engine(_cfg)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        os._exit(2)
"""
    with open(sc_path, "w") as f:
        f.write(content)
    return hook_dir


def activate_from_env():
    """Explicit entry point if imported directly."""
    cfg_path = os.environ.get("MFLASH_DFLASH_CONFIG_JSON", "")
    if os.environ.get("MFLASH_DFLASH_ENABLE", "0") == "1" and cfg_path and os.path.exists(cfg_path):
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
        return apply_dflash_unified_engine(cfg)
    return None
