#!/usr/bin/env python3
"""Step 1.1: Zero-Shot Path B Diagnostics on Qwen4-35B-A3B (GPU 1).

Measures:
  Part A: Real RTX 5090 CUDA-event latency breakdown (GDN vs MoE vs QSA_indexer vs QSA_attn)
          at ctx=8192 for batch sizes bs=1, 4, 8 -> exact GDN+MoE lookahead windows in us.
  Part B: Per-QSA-layer (3,7,...,39) hidden-state & indexer-query cosine similarity,
          Top-512 block overlap, and Oracle Dense Attention Mass Recall when substituting
          L-m (m=1,2,3) pre-MoE / pre-Attn states into frozen layer_L.indexer.
  Part C: End-to-end zero-shot decode functional evaluation on Multi-Key NIAH (24 tasks)
          and Long-Context Continuation PPL (12 sequences, 8K/16K).
"""
import argparse
import functools
import json
import math
import os
import time
from array import array
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from sglang.benchmark.one_batch import (
    _init_process_global_configs,
    _set_envs_and_config,
    declare_resolution,
    load_model,
    prepare_synthetic_inputs_for_latency_test,
)
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import PortArgs, ServerArgs


QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


def project_q_only(indexer, h_src, positions_valid, target_dtype, q_heads_padded):
    qk, _ = indexer.index_qk_proj(h_src)
    q_raw = qk[:, : indexer.index_n_heads * indexer.index_head_dim]
    q = indexer.q_layernorm(q_raw.reshape(-1, indexer.index_head_dim)).reshape(
        -1, indexer.index_n_heads, indexer.index_head_dim
    )
    q = indexer.apply_rope(positions_valid, q)
    q = q.to(target_dtype)
    if q_heads_padded is not None and q.shape[1] < q_heads_padded:
        q_pad = torch.zeros(
            (q.shape[0], q_heads_padded, q.shape[2]),
            dtype=q.dtype,
            device=q.device,
        )
        q_pad[:, : q.shape[1], :] = q
        q = q_pad
    return q


class PathBController:
    def __init__(self, layers):
        self.layers = layers
        self.mode = "idle"  # "idle", "timing", "diag", "inject"
        self.inject_offset = 2
        self.inject_source = "pre_moe"
        self.inject_layers = set(QSA_LAYERS[1:])  # default {7..39}

        self.captured_pre_moe = {}
        self.captured_pre_attn = {}

        # Timing storage: list of (start_event, end_event) per category
        self.timing_events = defaultdict(list)

        # Diag storage
        self.diag_records = defaultdict(list)  # key -> list of floats
        self.k_hist = {L: [] for L in QSA_LAYERS}  # list of [T, 2, 256] per seq on CPU/GPU
        self.q_curr = {}
        self.collect_qkv_for_oracle = False

        self._install_hooks()

    def reset_step_buffers(self):
        self.captured_pre_moe.clear()
        self.captured_pre_attn.clear()
        self.q_curr.clear()

    def clear_oracle_kv(self):
        for L in QSA_LAYERS:
            self.k_hist[L] = []

    def _install_hooks(self):
        ctrl = self
        for layer_id, layer in enumerate(self.layers):
            # 1. Capture pre-Attn & pre-MoE states
            orig_prep_attn = layer._prepare_attn_stage

            @functools.wraps(orig_prep_attn)
            def wrap_prep_attn(hidden_states, forward_batch, ple_batch=None, captured=None,
                               _orig=orig_prep_attn, _lid=layer_id):
                out = _orig(hidden_states, forward_batch, ple_batch, captured)
                if ctrl.mode in ("diag", "inject") and forward_batch.forward_mode.is_decode():
                    ctrl.captured_pre_attn[_lid] = out.detach()
                    ctrl.captured_pre_attn.pop(_lid - 4, None)
                return out

            layer._prepare_attn_stage = wrap_prep_attn

            orig_ffn_prep = layer.ffn_boundary.prepare

            @functools.wraps(orig_ffn_prep)
            def wrap_ffn_prep(hidden_states, forward_batch,
                              _orig=orig_ffn_prep, _lid=layer_id):
                out = _orig(hidden_states, forward_batch)
                if ctrl.mode in ("diag", "inject") and forward_batch.forward_mode.is_decode():
                    ctrl.captured_pre_moe[_lid] = out.detach()
                    ctrl.captured_pre_moe.pop(_lid - 4, None)
                return out

            layer.ffn_boundary.prepare = wrap_ffn_prep

            # 2. Timing hooks on _run_ffn_stage (all layers)
            orig_ffn_stage = layer._run_ffn_stage

            @functools.wraps(orig_ffn_stage)
            def wrap_ffn_stage(hidden_states, forward_batch,
                               _orig=orig_ffn_stage, _lid=layer_id):
                if ctrl.mode != "timing":
                    return _orig(hidden_states, forward_batch)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                res = _orig(hidden_states, forward_batch)
                ev1.record()
                ctrl.timing_events[f"moe_{'qsa' if _lid in QSA_LAYERS else 'gdn'}"].append((ev0, ev1))
                return res

            layer._run_ffn_stage = wrap_ffn_stage

            if layer_id not in QSA_LAYERS:
                orig_lin = layer.linear_attn.forward

                @functools.wraps(orig_lin)
                def wrap_lin(hidden_states, forward_batch, _orig=orig_lin):
                    if ctrl.mode != "timing":
                        return _orig(hidden_states, forward_batch)
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    res = _orig(hidden_states, forward_batch)
                    ev1.record()
                    ctrl.timing_events["gdn_attn"].append((ev0, ev1))
                    return res

                layer.linear_attn.forward = wrap_lin
            else:
                # Timing on self_attention
                orig_sa = layer.self_attention

                @functools.wraps(orig_sa)
                def wrap_sa(positions, hidden_states, forward_batch, _orig=orig_sa):
                    if ctrl.mode != "timing":
                        return _orig(positions, hidden_states, forward_batch)
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    res = _orig(positions, hidden_states, forward_batch)
                    ev1.record()
                    ctrl.timing_events["qsa_total_attn"].append((ev0, ev1))
                    return res

                layer.self_attention = wrap_sa

                # Capture Q, K for Oracle dense attention mass recall in diag mode
                orig_prep_qkv = layer._prepare_qkv_gate

                @functools.wraps(orig_prep_qkv)
                def wrap_prep_qkv(positions, hidden_states, forward_batch,
                                  _orig=orig_prep_qkv, _lid=layer_id):
                    q, k, v, gate = _orig(positions=positions, hidden_states=hidden_states, forward_batch=forward_batch)
                    if ctrl.mode == "diag" and ctrl.collect_qkv_for_oracle:
                        k_3d = k.detach().reshape(k.shape[0], 2, 256)
                        ctrl.k_hist[_lid].append(k_3d)
                        if forward_batch.forward_mode.is_decode():
                            ctrl.q_curr[_lid] = q.detach().reshape(q.shape[0], 16, 256)
                    return q, k, v, gate

                layer._prepare_qkv_gate = wrap_prep_qkv

                # Hook indexer._forward_impl for timing, diag, and zero-shot query injection
                idx_mod = layer.indexer
                orig_idx_fwd = idx_mod._forward_impl

                @functools.wraps(orig_idx_fwd)
                def wrap_idx_fwd(hidden_states, positions, forward_batch, indexer_metadata,
                                 cp_global_rope_positions=None,
                                 _orig=orig_idx_fwd, _idx=idx_mod, _lid=layer_id):
                    if ctrl.mode == "timing":
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev0.record()
                        out = _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)
                        ev1.record()
                        ctrl.timing_events["qsa_indexer"].append((ev0, ev1))
                        return out

                    if ctrl.mode == "idle":
                        return _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)

                    forward_mode = forward_batch.forward_mode
                    is_dec = forward_mode.is_decode()
                    if not is_dec:
                        return _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)

                    # Decode step handling for diag or inject:
                    logical_positions = indexer_metadata.decode_logical_positions
                    if logical_positions is None:
                        logical_positions = indexer_metadata.get_seqlens_expanded() - 1
                    num_valid = indexer_metadata.get_token_to_batch_idx().numel()
                    logical_positions = logical_positions[:num_valid]
                    h_valid = hidden_states[:num_valid]
                    pos_valid = positions[:, :num_valid] if positions.ndim == 2 else positions[:num_valid]
                    state_slots = indexer_metadata.pending_ring_slots
                    if state_slots is None:
                        state_slots = _idx._pending_ring_slots(
                            indexer_metadata, logical_positions, indexer_metadata.compress_member_rows is not None
                        )
                    q_heads_padded = ((_idx.index_n_heads + 7) // 8) * 8
                    pool = indexer_metadata.token_to_kv_pool

                    # Exact Q/K projection & K-cache write/compress (never corrupt K_I!)
                    q_exact, token_k, state_stored = _idx.project_qk(
                        h_valid, pos_valid, pool=pool, cache_loc=state_slots, q_heads_padded=q_heads_padded
                    )
                    _idx.update_key_state_and_compress(
                        token_k, logical_positions, pos_valid, indexer_metadata,
                        state_slots=state_slots, state_stored=state_stored
                    )
                    compressed_cache, page_table, compressed_lengths, max_model_len = (
                        indexer_metadata.get_decode_mqa_inputs(_idx.layer_id)
                    )
                    seq_lens_i32 = indexer_metadata.get_seqlens_int32()

                    if ctrl.mode == "diag":
                        # Always run exact selection for downstream forward integrity
                        blk_oracle = _idx.select_decode_tokens(
                            q_exact, compressed_cache, page_table, compressed_lengths,
                            max_model_len, logical_positions, seq_lens_i32, defer_expansion=True
                        )
                        # Self-check m=0 (torch norm+rope vs fused CUDA kernel)
                        q_m0 = project_q_only(_idx, h_valid, pos_valid, q_exact.dtype, q_heads_padded)
                        blk_m0 = _idx.select_decode_tokens(
                            q_m0, compressed_cache, page_table, compressed_lengths,
                            max_model_len, logical_positions, seq_lens_i32, defer_expansion=True
                        )
                        ctrl._record_diag(_lid, "m0_torch_check", h_valid, h_valid, q_exact, q_m0, blk_oracle, blk_m0,
                                          logical_positions, seq_lens_i32)

                        # Candidate m=1,2,3 pre-MoE and m=2 pre-Attn
                        cands = [
                            ("L-1_premoe", _lid - 1, ctrl.captured_pre_moe),
                            ("L-2_premoe", _lid - 2, ctrl.captured_pre_moe),
                            ("L-3_premoe", _lid - 3, ctrl.captured_pre_moe),
                            ("L-2_preattn", _lid - 2, ctrl.captured_pre_attn),
                        ]
                        for name, src_l, src_dict in cands:
                            if src_l in src_dict:
                                h_cand = src_dict[src_l][:num_valid]
                                q_cand = project_q_only(_idx, h_cand, pos_valid, q_exact.dtype, q_heads_padded)
                                blk_cand = _idx.select_decode_tokens(
                                    q_cand, compressed_cache, page_table, compressed_lengths,
                                    max_model_len, logical_positions, seq_lens_i32, defer_expansion=True
                                )
                                ctrl._record_diag(_lid, name, h_valid, h_cand, q_exact, q_cand, blk_oracle, blk_cand,
                                                  logical_positions, seq_lens_i32)

                        if q_exact.is_cuda and indexer_metadata.defer_block_expansion:
                            return blk_oracle
                        return expand_qsa_block_indices(
                            blk_oracle, logical_positions, seq_lens_i32, _idx.compress_ratio, _idx.token_topk
                        )

                    # ctrl.mode == "inject"
                    q_use = q_exact
                    if _lid in ctrl.inject_layers:
                        src_l = _lid - ctrl.inject_offset
                        src_dict = ctrl.captured_pre_moe if ctrl.inject_source == "pre_moe" else ctrl.captured_pre_attn
                        if src_l in src_dict:
                            h_cand = src_dict[src_l][:num_valid]
                            q_use = project_q_only(_idx, h_cand, pos_valid, q_exact.dtype, q_heads_padded)

                    return _idx.select_decode_tokens(
                        q_use, compressed_cache, page_table, compressed_lengths,
                        max_model_len, logical_positions, seq_lens_i32,
                        defer_expansion=(q_use.is_cuda and indexer_metadata.defer_block_expansion),
                    )

                idx_mod._forward_impl = wrap_idx_fwd

    def _record_diag(self, lid, tag, h_oracle, h_cand, q_oracle, q_cand, blk_oracle, blk_cand,
                     logical_positions, seq_lens_i32):
        # Compute per-row cos_h, cos_q, Top-512 block overlap, and Oracle Dense Attention Mass Recall
        cos_h = F.cosine_similarity(h_cand.float(), h_oracle.float(), dim=-1).mean().item()
        qo_flat = q_oracle[:, :4, :].float().reshape(q_oracle.shape[0], -1)
        qc_flat = q_cand[:, :4, :].float().reshape(q_cand.shape[0], -1)
        cos_q = F.cosine_similarity(qc_flat, qo_flat, dim=-1).mean().item()

        # Top-512 block recall
        b_o = blk_oracle[0].tolist()
        b_c = blk_cand[0].tolist()
        valid_o = set(x for x in b_o if x >= 0)
        valid_c = set(x for x in b_c if x >= 0)
        recall512 = len(valid_o & valid_c) / max(1, len(valid_o))

        self.diag_records[f"{lid}:{tag}:cos_h"].append(cos_h)
        self.diag_records[f"{lid}:{tag}:cos_q"].append(cos_q)
        self.diag_records[f"{lid}:{tag}:rec512"].append(recall512)

        if self.collect_qkv_for_oracle and lid in self.q_curr and self.k_hist[lid]:
            k_all = torch.cat(self.k_hist[lid], dim=0)  # [T_ctx, 2, 256]
            q_vec = self.q_curr[lid][0]  # [16, 256]
            k_rep = k_all.repeat_interleave(8, dim=1)  # [T_ctx, 16, 256]
            logits = torch.einsum("hd,thd->ht", q_vec.float(), k_rep.float()) / math.sqrt(256.0)
            probs = torch.softmax(logits, dim=-1).mean(dim=0)  # [T_ctx] average head attention mass

            # Expand blk_oracle and blk_cand to token positions cleanly
            toks_o = expand_qsa_block_indices(blk_oracle, logical_positions, seq_lens_i32, 4, 2048)[0]
            toks_c = expand_qsa_block_indices(blk_cand, logical_positions, seq_lens_i32, 4, 2048)[0]
            toks_o = toks_o[(toks_o >= 0) & (toks_o < k_all.shape[0])].unique()
            toks_c = toks_c[(toks_c >= 0) & (toks_c < k_all.shape[0])].unique()
            mass_o = probs[toks_o.long()].sum().item()
            mass_c = probs[toks_c.long()].sum().item()
            self.diag_records[f"{lid}:{tag}:mass_oracle"].append(mass_o)
            self.diag_records[f"{lid}:{tag}:mass_cand"].append(mass_c)


def make_req(rid, tok_ids, max_new=16):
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


def run_timing(runner, ctrl):
    print("\n=== PART A: RTX 5090 Per-Layer Compute Breakdown ===", flush=True)
    timing_summary = {}
    configs = [(1, 8192), (1, 4096), (2, 4096), (4, 4096)]
    for bs, ctx_len in configs:
        runner.clear()
        ctrl.mode = "idle"
        reqs = prepare_synthetic_inputs_for_latency_test(bs, ctx_len, output_len=32)
        nxt, _, batch = runner.extend(reqs)
        for _ in range(5):
            nxt, _ = runner.decode(nxt, batch)
        torch.cuda.synchronize()

        ctrl.timing_events.clear()
        ctrl.mode = "timing"
        for _ in range(20):
            ctrl.reset_step_buffers()
            nxt, _ = runner.decode(nxt, batch)
        torch.cuda.synchronize()
        ctrl.mode = "idle"

        def avg_us(key):
            evs = ctrl.timing_events[key]
            if not evs:
                return 0.0
            vals = [e0.elapsed_time(e1) * 1000.0 for e0, e1 in evs]
            return float(np.median(vals))

        gdn_a = avg_us("gdn_attn")
        gdn_m = avg_us("moe_gdn")
        qsa_i = avg_us("qsa_indexer")
        qsa_tot = avg_us("qsa_total_attn")
        qsa_a = max(0.0, qsa_tot - qsa_i)
        qsa_m = avg_us("moe_qsa")

        win_m1 = gdn_m
        win_m2 = gdn_m + gdn_a + gdn_m
        win_m3 = gdn_m + 2.0 * (gdn_a + gdn_m)
        row = {
            "bs": bs,
            "ctx": ctx_len,
            "gdn_attn_us": round(gdn_a, 1),
            "moe_us": round(gdn_m, 1),
            "gdn_layer_us": round(gdn_a + gdn_m, 1),
            "qsa_indexer_us": round(qsa_i, 1),
            "qsa_attn_us": round(qsa_a, 1),
            "qsa_layer_us": round(qsa_tot + qsa_m, 1),
            "win_L-1_premoe_us": round(win_m1, 1),
            "win_L-2_premoe_us": round(win_m2, 1),
            "win_L-3_premoe_us": round(win_m3, 1),
        }
        timing_summary[f"bs{bs}_ctx{ctx_len}"] = row
        print(
            f"bs={bs:2d} ctx={ctx_len:4d} | GDN={gdn_a:6.1f}us MoE={gdn_m:6.1f}us (1-layer={gdn_a+gdn_m:6.1f}us) | "
            f"QSA(idx={qsa_i:5.1f}us attn={qsa_a:5.1f}us) | "
            f"Window: L-1={win_m1:6.1f}us, L-2={win_m2:6.1f}us, L-3={win_m3:6.1f}us",
            flush=True,
        )
    runner.clear()
    return timing_summary


@torch.no_grad
def run_diagnostics(runner, ctrl, ppl_data, niah_data):
    print("\n=== PART B: Zero-Shot Hidden/Query Alignment, Top-512 Recall & Attn Mass Recall ===", flush=True)
    probe_seqs = []
    # Pick 3 8K PPL sequences + 3 8K NIAH sequences
    for s in [x for x in ppl_data if x["prefix_len"] == 8192][:3]:
        probe_seqs.append(("ppl", s["input_ids"][:8192], s["input_ids"][8192:8192 + 16]))
    for s in [x for x in niah_data if 7000 <= x["ctx_len"] <= 8500][:3]:
        probe_seqs.append(("niah", s["input_ids"], []))

    ctrl.diag_records.clear()
    for idx_s, (kind, pre_ids, cont_ids) in enumerate(probe_seqs):
        runner.clear()
        ctrl.clear_oracle_kv()
        ctrl.mode = "diag"
        ctrl.collect_qkv_for_oracle = True

        req = make_req(idx_s, pre_ids, max_new=16)
        nxt, _, batch = runner.extend([req])
        for t in range(16):
            ctrl.reset_step_buffers()
            in_tok = torch.tensor([cont_ids[t]], device="cuda", dtype=torch.int64) if cont_ids else nxt
            nxt, _ = runner.decode(in_tok, batch)

    ctrl.mode = "idle"
    ctrl.collect_qkv_for_oracle = False
    runner.clear()

    cands = ["m0_torch_check", "L-1_premoe", "L-2_premoe", "L-3_premoe", "L-2_preattn"]
    diag_summary = {}
    for cname in cands:
        print(f"\n--- Candidate: {cname} ---", flush=True)
        layer_rows = []
        for lid in QSA_LAYERS:
            ch = ctrl.diag_records.get(f"{lid}:{cname}:cos_h", [])
            if not ch:
                continue
            cq = ctrl.diag_records[f"{lid}:{cname}:cos_q"]
            r5 = ctrl.diag_records[f"{lid}:{cname}:rec512"]
            mo = ctrl.diag_records[f"{lid}:{cname}:mass_oracle"]
            mc = ctrl.diag_records[f"{lid}:{cname}:mass_cand"]
            row = {
                "layer": lid,
                "cos_h": float(np.mean(ch)),
                "cos_q": float(np.mean(cq)),
                "rec512": float(np.mean(r5)),
                "mass_oracle": float(np.mean(mo)) if mo else 0.0,
                "mass_cand": float(np.mean(mc)) if mc else 0.0,
            }
            layer_rows.append(row)
            print(
                f"  L={lid:2d} | cos_h={row['cos_h']:+.3f} | cos_q={row['cos_q']:+.3f} | "
                f"Top512_Rec={row['rec512']*100:5.1f}% | AttnMass: oracle={row['mass_oracle']*100:5.1f}% vs cand={row['mass_cand']*100:5.1f}%",
                flush=True,
            )
        if layer_rows:
            # Summary over L in {7..39} (exclude L=3 if missing L-3 or PLE layer 2)
            rows_7_39 = [r for r in layer_rows if r["layer"] >= 7]
            avg_row = {
                k: float(np.mean([r[k] for r in rows_7_39]))
                for k in ["cos_h", "cos_q", "rec512", "mass_oracle", "mass_cand"]
            }
            print(
                f"  MEAN(L=7..39) | cos_h={avg_row['cos_h']:+.3f} | cos_q={avg_row['cos_q']:+.3f} | "
                f"Top512_Rec={avg_row['rec512']*100:5.1f}% | AttnMass={avg_row['mass_cand']*100:5.1f}% (oracle {avg_row['mass_oracle']*100:5.1f}%)",
                flush=True,
            )
            diag_summary[cname] = {"per_layer": layer_rows, "mean_L7_39": avg_row}
    return diag_summary


@torch.no_grad
def eval_niah(runner, ctrl, tokenizer, niah_data, mode_cfg):
    # mode_cfg: ("baseline", None) or ("inject", offset, source, include_l3)
    runner.clear()
    if mode_cfg[0] == "baseline":
        ctrl.mode = "idle"
    else:
        ctrl.mode = "inject"
        ctrl.inject_offset = mode_cfg[1]
        ctrl.inject_source = mode_cfg[2]
        ctrl.inject_layers = set(QSA_LAYERS if mode_cfg[3] else QSA_LAYERS[1:])

    correct_by_len = defaultdict(list)
    # Batch dynamically so extend tokens <= 16384 (zero activation OOM)
    batches = []
    cur, cur_toks = [], 0
    for s in niah_data:
        slen = len(s["input_ids"])
        if cur and (len(cur) >= 4 or cur_toks + slen > 16384):
            batches.append(cur)
            cur, cur_toks = [], 0
        cur.append(s)
        cur_toks += slen
    if cur:
        batches.append(cur)

    for chunk in batches:
        runner.clear()
        reqs = [make_req(i, s["input_ids"], max_new=12) for i, s in enumerate(chunk)]
        nxt, _, batch = runner.extend(reqs)
        gen = [[int(nxt[i])] for i in range(len(chunk))]
        for _ in range(11):
            ctrl.reset_step_buffers()
            nxt, _ = runner.decode(nxt, batch)
            nxt_l = nxt.tolist()
            for i in range(len(chunk)):
                gen[i].append(int(nxt_l[i]))
        for i, s in enumerate(chunk):
            pred = tokenizer.decode(gen[i])
            ok = int(s["target_code"] in pred)
            bucket = 4096 if s["ctx_len"] < 6000 else (8192 if s["ctx_len"] < 12000 else 16384)
            correct_by_len[bucket].append(ok)

    ctrl.mode = "idle"
    runner.clear()
    all_ok = [v for vs in correct_by_len.values() for v in vs]
    return {
        "overall_acc": float(np.mean(all_ok)),
        "by_len": {str(k): float(np.mean(v)) for k, v in sorted(correct_by_len.items())},
    }


@torch.no_grad
def eval_ppl(runner, ctrl, ppl_data, mode_cfg, cont_steps=48):
    runner.clear()
    if mode_cfg[0] == "baseline":
        ctrl.mode = "idle"
    else:
        ctrl.mode = "inject"
        ctrl.inject_offset = mode_cfg[1]
        ctrl.inject_source = mode_cfg[2]
        ctrl.inject_layers = set(QSA_LAYERS if mode_cfg[3] else QSA_LAYERS[1:])

    nll_by_len = defaultdict(list)
    # Group by prefix_len so batches align seamlessly in decode, capping extend tokens <= 16384
    for p_len in sorted(set(s["prefix_len"] for s in ppl_data)):
        sub = [s for s in ppl_data if s["prefix_len"] == p_len]
        bs_cap = max(1, min(4, 16384 // p_len))
        for start in range(0, len(sub), bs_cap):
            chunk = sub[start : start + bs_cap]
            runner.clear()
            reqs = [make_req(i, s["input_ids"][:p_len], max_new=cont_steps + 2) for i, s in enumerate(chunk)]
            _, logits, batch = runner.extend(reqs)

            targets0 = torch.tensor([s["input_ids"][p_len] for s in chunk], device="cuda", dtype=torch.int64)
            lp0 = F.log_softmax(logits.float(), dim=-1)
            nll0 = -lp0.gather(1, targets0[:, None]).squeeze(1)
            nll_by_len[p_len].extend(nll0.cpu().tolist())

            cur_in = targets0
            for step in range(1, cont_steps):
                ctrl.reset_step_buffers()
                _, logits = runner.decode(cur_in, batch)
                tgt = torch.tensor([s["input_ids"][p_len + step] for s in chunk], device="cuda", dtype=torch.int64)
                lp = F.log_softmax(logits.float(), dim=-1)
                nll = -lp.gather(1, tgt[:, None]).squeeze(1)
                nll_by_len[p_len].extend(nll.cpu().tolist())
                cur_in = tgt

    ctrl.mode = "idle"
    runner.clear()
    all_nll = [v for vs in nll_by_len.values() for v in vs]
    return {
        "overall_ppl": float(math.exp(min(20.0, float(np.mean(all_nll))))),
        "overall_nll": float(np.mean(all_nll)),
        "by_len_ppl": {str(k): float(math.exp(min(20.0, float(np.mean(v))))) for k, v in sorted(nll_by_len.items())},
    }


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.environ.get("QWEN4_MODEL_PATH", "Qwen/Qwen3.5-35B-A3B")
    eval_dir = os.environ.get("MFLASHKV_EVAL_DIR", os.path.join(repo_root, "cache", "eval_data"))
    out_dir = os.path.join(repo_root, "results")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    server_args = ServerArgs(
        model_path=model_path,
        trust_remote_code=True,
        tp_size=1,
        mem_fraction_static=0.85,
        max_mamba_cache_size=20,
        kv_cache_dtype="fp8_e4m3",
        ple_offload_embedding=True,
        disable_cuda_graph=True,
        log_level="warning",
    )
    declare_resolution(server_args, "qwen4_step1_diag")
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
    print(f"Model loaded in {time.time()-t0:.1f}s, max_total_num_tokens={runner.torch_runner.max_total_num_tokens}", flush=True)

    layers = runner.torch_runner.model.model.layers
    ctrl = PathBController(layers)

    with open(os.path.join(eval_dir, "eval_niah.json")) as f:
        niah_data = json.load(f)
    with open(os.path.join(eval_dir, "eval_ppl.json")) as f:
        ppl_data = json.load(f)

    timing_res = run_timing(runner, ctrl)
    diag_res = run_diagnostics(runner, ctrl, ppl_data, niah_data)

    print("\n=== PART C: End-to-End Zero-Shot Functional Evaluation (Decode Lookahead) ===", flush=True)
    modes = [
        ("baseline_exact", ("baseline", None)),
        ("zs_L-1_premoe_L7_39", ("inject", 1, "pre_moe", False)),
        ("zs_L-2_premoe_L7_39", ("inject", 2, "pre_moe", False)),
        ("zs_L-3_premoe_L7_39", ("inject", 3, "pre_moe", False)),
        ("zs_L-2_premoe_ALL10", ("inject", 2, "pre_moe", True)),
    ]
    e2e_res = {}
    for label, mcfg in modes:
        t_m = time.time()
        ctrl.reset_step_buffers()
        torch.cuda.empty_cache()
        niah_r = eval_niah(runner, ctrl, tokenizer, niah_data, mcfg)
        ppl_r = eval_ppl(runner, ctrl, ppl_data, mcfg, cont_steps=48)
        e2e_res[label] = {"niah": niah_r, "ppl": ppl_r}
        print(
            f"{label:22s} | NIAH={niah_r['overall_acc']*100:5.1f}% {niah_r['by_len']} | "
            f"PPL={ppl_r['overall_ppl']:6.3f} {ppl_r['by_len_ppl']} | ({time.time()-t_m:.1f}s)",
            flush=True,
        )

    out = {"timing": timing_res, "diag": diag_res, "e2e": e2e_res}
    out_path = os.path.join(out_dir, "zeroshot_diag.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
