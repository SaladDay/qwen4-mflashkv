#!/usr/bin/env python3
"""Step 1.2: Train lightweight Lookahead Query Adapters on frozen Qwen4-35B-A3B backbone.

Trains tiny per-layer residual adapters (L in {3,7,11,...,39}, or {7..39}) mapping L-m
pre-MoE hidden states to layer-L QSA Indexer queries via KL(S_oracle || S_pred) + cosine loss
against real compressed QSA keys K_I, then evaluates Top-512 recall, Oracle Attn Mass Recall,
Multi-Key NIAH (24 tasks), and Long-Context PPL (12 seqs).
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
import torch.nn as nn
import torch.nn.functional as F

from sglang.benchmark.one_batch import (
    _init_process_global_configs,
    _set_envs_and_config,
    declare_resolution,
    load_model,
)
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import PortArgs, ServerArgs

QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


class LookaheadQueryAdapter(nn.Module):
    def __init__(self, hidden_size=2048, q_dim=512, rank=512):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.lin = nn.Linear(hidden_size, q_dim, bias=False)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, q_dim, bias=False)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.up.weight)

    def forward(self, h_la: torch.Tensor, q_base: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h_la.float())
        delta = self.lin(hn) + self.up(F.silu(self.down(hn)))
        return q_base.float() + delta


def diff_gemma_rmsnorm_and_rope(indexer, q_raw_f32: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    q4 = q_raw_f32.reshape(-1, indexer.index_n_heads, indexer.index_head_dim)
    eps = indexer.q_layernorm.variance_epsilon
    gw = indexer.q_layernorm.gemma_weight.float()
    q_norm = q4 * torch.rsqrt(q4.pow(2).mean(dim=-1, keepdim=True) + eps) * gw
    # Differentiable RoPE (pure PyTorch in SGLang apply_rope)
    return indexer.apply_rope(positions, q_norm)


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


class TrainEvalController:
    def __init__(self, layers):
        self.layers = layers
        self.mode = "idle"  # "idle", "collect", "diag", "inject"
        self.captured_pre_moe = {}

        # Collection buffers during extend of train_distill
        self.collect_offsets = (2, 3)
        self.collected = {m: {L: [] for L in QSA_LAYERS} for m in self.collect_offsets}
        self.sample_idx = None

        # Active adapters for diag / inject: {layer_id: LookaheadQueryAdapter}
        self.adapters = {}
        self.inject_offset = 2
        self.inject_layers = set(QSA_LAYERS)

        # Diag records
        self.diag_records = defaultdict(list)
        self.k_hist = {L: [] for L in QSA_LAYERS}
        self.q_curr = {}
        self.collect_qkv_for_oracle = False

        self._install_hooks()

    def reset_step_buffers(self):
        self.captured_pre_moe.clear()
        self.q_curr.clear()

    def clear_oracle_kv(self):
        for L in QSA_LAYERS:
            self.k_hist[L] = []

    def _install_hooks(self):
        ctrl = self
        for layer_id, layer in enumerate(self.layers):
            orig_ffn_prep = layer.ffn_boundary.prepare

            @functools.wraps(orig_ffn_prep)
            def wrap_ffn_prep(hidden_states, forward_batch,
                              _orig=orig_ffn_prep, _lid=layer_id):
                out = _orig(hidden_states, forward_batch)
                if ctrl.mode == "collect" and not forward_batch.forward_mode.is_decode():
                    if any((_lid + m) in QSA_LAYERS for m in ctrl.collect_offsets):
                        ctrl.captured_pre_moe[_lid] = out.detach()
                elif ctrl.mode in ("diag", "inject") and forward_batch.forward_mode.is_decode():
                    ctrl.captured_pre_moe[_lid] = out.detach()
                    ctrl.captured_pre_moe.pop(_lid - 4, None)
                return out

            layer.ffn_boundary.prepare = wrap_ffn_prep

            if layer_id in QSA_LAYERS:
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

                idx_mod = layer.indexer
                orig_idx_fwd = idx_mod._forward_impl

                @functools.wraps(orig_idx_fwd)
                def wrap_idx_fwd(hidden_states, positions, forward_batch, indexer_metadata,
                                 cp_global_rope_positions=None,
                                 _orig=orig_idx_fwd, _idx=idx_mod, _lid=layer_id):
                    if ctrl.mode == "idle":
                        return _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)

                    forward_mode = forward_batch.forward_mode
                    if ctrl.mode == "collect" and not forward_mode.is_decode():
                        # Run exact prefill indexer & harvest compressed keys + sampled queries
                        logical_positions = getattr(forward_batch, "positions", None)
                        if logical_positions is None:
                            logical_positions = positions[0] if positions.ndim == 2 else positions
                        logical_positions = logical_positions.flatten()
                        num_valid = indexer_metadata.get_token_to_batch_idx().numel()
                        logical_positions = logical_positions[:num_valid]
                        h_valid = hidden_states[:num_valid]
                        pos_valid = positions[:, :num_valid] if positions.ndim == 2 else positions[:num_valid]
                        state_slots = indexer_metadata.pending_ring_slots
                        if state_slots is None:
                            state_slots = _idx._pending_ring_slots(
                                indexer_metadata, logical_positions, indexer_metadata.compress_member_rows is not None
                            )
                        q_exact, token_k, state_stored = _idx.project_qk(
                            h_valid, pos_valid, pool=indexer_metadata.token_to_kv_pool,
                            cache_loc=state_slots, q_heads_padded=None
                        )
                        _idx.update_key_state_and_compress(
                            token_k, logical_positions, pos_valid, indexer_metadata,
                            state_slots=state_slots, state_stored=state_stored
                        )
                        compressed_keys, row_starts, row_ends, seq_lens = (
                            indexer_metadata.get_prefill_mqa_inputs(_idx.layer_id, logical_positions)
                        )
                        # Store subsampled training batch on CPU
                        sidx = ctrl.sample_idx
                        k_cpu = compressed_keys.detach().to(torch.bfloat16).cpu()  # [N_blk, 1, 128]
                        q_orac_cpu = q_exact[sidx].detach().to(torch.bfloat16).cpu()
                        pos_cpu = (pos_valid[:, sidx] if pos_valid.ndim == 2 else pos_valid[sidx]).cpu()
                        lpos_cpu = logical_positions[sidx].cpu()
                        for m in ctrl.collect_offsets:
                            src_l = _lid - m
                            if src_l in ctrl.captured_pre_moe:
                                h_cpu = ctrl.captured_pre_moe.pop(src_l)[sidx].detach().to(torch.bfloat16).cpu()
                                ctrl.collected[m][_lid].append((h_cpu, q_orac_cpu, k_cpu, pos_cpu, lpos_cpu))

                        row_seq_lens = seq_lens.index_select(0, indexer_metadata.get_token_to_batch_idx().long())
                        return _idx.select_prefill_tokens(
                            q_exact, compressed_keys, row_starts, row_ends, logical_positions,
                            row_seq_lens, max_row_keys=indexer_metadata.prefill_max_row_keys(getattr(forward_batch, "seq_lens_cpu", None)),
                        )

                    if not forward_mode.is_decode():
                        return _orig(hidden_states, positions, forward_batch, indexer_metadata, cp_global_rope_positions)

                    # Decode mode for diag or inject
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

                    q_exact, token_k, state_stored = _idx.project_qk(
                        h_valid, pos_valid, pool=indexer_metadata.token_to_kv_pool,
                        cache_loc=state_slots, q_heads_padded=q_heads_padded
                    )
                    _idx.update_key_state_and_compress(
                        token_k, logical_positions, pos_valid, indexer_metadata,
                        state_slots=state_slots, state_stored=state_stored
                    )
                    compressed_cache, page_table, compressed_lengths, max_model_len = (
                        indexer_metadata.get_decode_mqa_inputs(_idx.layer_id)
                    )
                    seq_lens_i32 = indexer_metadata.get_seqlens_int32()

                    def compute_adapter_q(h_la, adapter):
                        q_base = _idx.index_qk_proj(h_la)[0][:, :512]
                        q_raw_f = adapter(h_la, q_base) if adapter is not None else q_base
                        q_r = diff_gemma_rmsnorm_and_rope(_idx, q_raw_f, pos_valid).to(q_exact.dtype)
                        if q_r.shape[1] < q_heads_padded:
                            qp = torch.zeros((q_r.shape[0], q_heads_padded, q_r.shape[2]), dtype=q_r.dtype, device=q_r.device)
                            qp[:, : q_r.shape[1], :] = q_r
                            return qp
                        return q_r

                    if ctrl.mode == "diag":
                        blk_oracle = _idx.select_decode_tokens(
                            q_exact, compressed_cache, page_table, compressed_lengths,
                            max_model_len, logical_positions, seq_lens_i32, defer_expansion=True
                        )
                        src_l = _lid - ctrl.inject_offset
                        if _lid in ctrl.inject_layers and src_l in ctrl.captured_pre_moe:
                            h_la = ctrl.captured_pre_moe[src_l][:num_valid]
                            q_pred = compute_adapter_q(h_la, ctrl.adapters.get(_lid))
                            blk_pred = _idx.select_decode_tokens(
                                q_pred, compressed_cache, page_table, compressed_lengths,
                                max_model_len, logical_positions, seq_lens_i32, defer_expansion=True
                            )
                            ctrl._record_diag(_lid, h_valid, h_la, q_exact, q_pred, blk_oracle, blk_pred,
                                              logical_positions, seq_lens_i32)
                        if q_exact.is_cuda and indexer_metadata.defer_block_expansion:
                            return blk_oracle
                        return expand_qsa_block_indices(
                            blk_oracle, logical_positions, seq_lens_i32, _idx.compress_ratio, _idx.token_topk
                        )

                    # ctrl.mode == "inject"
                    q_use = q_exact
                    src_l = _lid - ctrl.inject_offset
                    if _lid in ctrl.inject_layers and src_l in ctrl.captured_pre_moe:
                        h_la = ctrl.captured_pre_moe[src_l][:num_valid]
                        q_use = compute_adapter_q(h_la, ctrl.adapters.get(_lid))
                    return _idx.select_decode_tokens(
                        q_use, compressed_cache, page_table, compressed_lengths,
                        max_model_len, logical_positions, seq_lens_i32,
                        defer_expansion=(q_use.is_cuda and indexer_metadata.defer_block_expansion),
                    )

                idx_mod._forward_impl = wrap_idx_fwd

    def _record_diag(self, lid, h_oracle, h_cand, q_oracle, q_cand, blk_oracle, blk_cand,
                     logical_positions, seq_lens_i32):
        qo_flat = q_oracle[:, :4, :].float().reshape(q_oracle.shape[0], -1)
        qc_flat = q_cand[:, :4, :].float().reshape(q_cand.shape[0], -1)
        cos_q = F.cosine_similarity(qc_flat, qo_flat, dim=-1).mean().item()
        b_o = set(x for x in blk_oracle[0].tolist() if x >= 0)
        b_c = set(x for x in blk_cand[0].tolist() if x >= 0)
        rec512 = len(b_o & b_c) / max(1, len(b_o))
        self.diag_records[f"{lid}:cos_q"].append(cos_q)
        self.diag_records[f"{lid}:rec512"].append(rec512)

        if self.collect_qkv_for_oracle and lid in self.q_curr and self.k_hist[lid]:
            k_all = torch.cat(self.k_hist[lid], dim=0)
            q_vec = self.q_curr[lid][0]
            k_rep = k_all.repeat_interleave(8, dim=1)
            logits = torch.einsum("hd,thd->ht", q_vec.float(), k_rep.float()) / math.sqrt(256.0)
            probs = torch.softmax(logits, dim=-1).mean(dim=0)
            toks_o = expand_qsa_block_indices(blk_oracle, logical_positions, seq_lens_i32, 4, 2048)[0]
            toks_c = expand_qsa_block_indices(blk_cand, logical_positions, seq_lens_i32, 4, 2048)[0]
            toks_o = toks_o[(toks_o >= 0) & (toks_o < k_all.shape[0])].unique()
            toks_c = toks_c[(toks_c >= 0) & (toks_c < k_all.shape[0])].unique()
            self.diag_records[f"{lid}:mass_o"].append(probs[toks_o.long()].sum().item())
            self.diag_records[f"{lid}:mass_c"].append(probs[toks_c.long()].sum().item())


def train_adapters_for_offset(layers, ctrl, m, epochs=25, lr=1e-3, rank=512):
    print(f"\n=== Training LookaheadQueryAdapter (offset m={m}, rank={rank}, epochs={epochs}) ===", flush=True)
    adapters = {}
    t_start = time.time()
    for lid in QSA_LAYERS:
        if lid - m < 0:
            continue
        samples = ctrl.collected[m][lid]
        if not samples:
            continue
        idx_mod = layers[lid].indexer
        adapter = LookaheadQueryAdapter(hidden_size=2048, q_dim=512, rank=rank).cuda()
        opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(samples))

        scale = 1.0 / math.sqrt(idx_mod.index_head_dim)
        # Train loop over 48 sequences
        for ep in range(epochs):
            perm = np.random.permutation(len(samples))
            ep_kl = 0.0
            ep_cos = 0.0
            for si in perm:
                h_cpu, q_orac_cpu, k_cpu, pos_cpu, lpos_cpu = samples[si]
                h_gpu = h_cpu.cuda(non_blocking=True)
                q_orac = q_orac_cpu.cuda(non_blocking=True).float()  # [M, 4, 128]
                k_blk = k_cpu[:, 0, :].cuda(non_blocking=True).float()  # [N_blk, 128]
                pos_gpu = pos_cpu.cuda(non_blocking=True)
                lpos_gpu = lpos_cpu.cuda(non_blocking=True)

                with torch.no_grad():
                    q_base = idx_mod.index_qk_proj(h_gpu)[0][:, :512]
                    s_orac = torch.relu(torch.einsum("mhd,nd->mnh", q_orac, k_blk)).sum(-1) * scale
                    blk_idx = torch.arange(k_blk.shape[0], device="cuda")
                    causal_mask = blk_idx[None, :] <= (lpos_gpu[:, None] // 4)
                    s_orac = s_orac.masked_fill(~causal_mask, -1e9)
                    p_orac = F.softmax(s_orac, dim=-1)

                q_raw_pred = adapter(h_gpu, q_base)
                q_pred = diff_gemma_rmsnorm_and_rope(idx_mod, q_raw_pred, pos_gpu)  # [M, 4, 128]
                s_pred = torch.relu(torch.einsum("mhd,nd->mnh", q_pred, k_blk)).sum(-1) * scale
                s_pred = s_pred.masked_fill(~causal_mask, -1e9)

                loss_kl = F.kl_div(F.log_softmax(s_pred, dim=-1), p_orac, reduction="batchmean")
                loss_cos = (1.0 - F.cosine_similarity(q_pred.flatten(1), q_orac.flatten(1), dim=-1)).mean()
                loss = loss_kl + 0.5 * loss_cos

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
                sched.step()
                ep_kl += float(loss_kl.item())
                ep_cos += float(1.0 - loss_cos.item())

        adapter.eval()
        adapters[lid] = adapter
        n_s = len(samples)
        print(f"  L={lid:2d} (src={lid-m:2d}) | final_KL={ep_kl/n_s:.4f} | final_cosQ={ep_cos/n_s:+.4f}", flush=True)

    print(f"Finished training offset m={m} in {time.time()-t_start:.1f}s", flush=True)
    return adapters


@torch.no_grad
def eval_diag_and_e2e(runner, ctrl, tokenizer, ppl_data, niah_data, adapters, m, include_l3=True):
    ctrl.adapters = adapters
    ctrl.inject_offset = m
    ctrl.inject_layers = set(QSA_LAYERS if include_l3 else QSA_LAYERS[1:])

    # 1. Part B style metrics on probe sequences
    probe_seqs = []
    for s in [x for x in ppl_data if x["prefix_len"] == 8192][:3]:
        probe_seqs.append((s["input_ids"][:8192], s["input_ids"][8192:8192 + 16]))
    for s in [x for x in niah_data if 7000 <= x["ctx_len"] <= 8500][:3]:
        probe_seqs.append((s["input_ids"], []))

    ctrl.diag_records.clear()
    for idx_s, (pre_ids, cont_ids) in enumerate(probe_seqs):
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

    diag_layers = {}
    for lid in sorted(ctrl.inject_layers):
        cq = ctrl.diag_records.get(f"{lid}:cos_q", [])
        if not cq:
            continue
        r5 = ctrl.diag_records[f"{lid}:rec512"]
        mo = ctrl.diag_records[f"{lid}:mass_o"]
        mc = ctrl.diag_records[f"{lid}:mass_c"]
        diag_layers[str(lid)] = {
            "cos_q": float(np.mean(cq)),
            "rec512": float(np.mean(r5)),
            "mass_o": float(np.mean(mo)) if mo else 0.0,
            "mass_c": float(np.mean(mc)) if mc else 0.0,
        }
        print(
            f"  L={lid:2d} | cos_q={diag_layers[str(lid)]['cos_q']:+.3f} | "
            f"Top512_Rec={diag_layers[str(lid)]['rec512']*100:5.1f}% | "
            f"AttnMass={diag_layers[str(lid)]['mass_c']*100:5.1f}% (oracle {diag_layers[str(lid)]['mass_o']*100:5.1f}%)",
            flush=True,
        )
    l7_39 = [v for k, v in diag_layers.items() if int(k) >= 7]
    mean_7_39 = {k: float(np.mean([x[k] for x in l7_39])) for k in ["cos_q", "rec512", "mass_o", "mass_c"]}
    print(
        f"  MEAN(L=7..39) | cos_q={mean_7_39['cos_q']:+.3f} | Top512_Rec={mean_7_39['rec512']*100:5.1f}% | "
        f"AttnMass={mean_7_39['mass_c']*100:5.1f}% (oracle {mean_7_39['mass_o']*100:5.1f}%)",
        flush=True,
    )

    # 2. End-to-End NIAH (all 24)
    ctrl.mode = "inject"
    correct_by_len = defaultdict(list)
    batches, cur, cur_toks = [], [], 0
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

    # 3. End-to-End PPL (all 12, cont=48)
    nll_by_len = defaultdict(list)
    for p_len in sorted(set(s["prefix_len"] for s in ppl_data)):
        sub = [s for s in ppl_data if s["prefix_len"] == p_len]
        bs_cap = max(1, min(4, 16384 // p_len))
        for start in range(0, len(sub), bs_cap):
            chunk = sub[start : start + bs_cap]
            runner.clear()
            reqs = [make_req(i, s["input_ids"][:p_len], max_new=50) for i, s in enumerate(chunk)]
            _, logits, batch = runner.extend(reqs)
            targets0 = torch.tensor([s["input_ids"][p_len] for s in chunk], device="cuda", dtype=torch.int64)
            lp0 = F.log_softmax(logits.float(), dim=-1)
            nll_by_len[p_len].extend((-lp0.gather(1, targets0[:, None]).squeeze(1)).cpu().tolist())
            cur_in = targets0
            for step in range(1, 48):
                ctrl.reset_step_buffers()
                _, logits = runner.decode(cur_in, batch)
                tgt = torch.tensor([s["input_ids"][p_len + step] for s in chunk], device="cuda", dtype=torch.int64)
                lp = F.log_softmax(logits.float(), dim=-1)
                nll_by_len[p_len].extend((-lp.gather(1, tgt[:, None]).squeeze(1)).cpu().tolist())
                cur_in = tgt

    ctrl.mode = "idle"
    runner.clear()
    all_ok = [v for vs in correct_by_len.values() for v in vs]
    all_nll = [v for vs in nll_by_len.values() for v in vs]
    niah_res = {
        "overall_acc": float(np.mean(all_ok)),
        "by_len": {str(k): float(np.mean(v)) for k, v in sorted(correct_by_len.items())},
    }
    ppl_res = {
        "overall_ppl": float(math.exp(min(20.0, float(np.mean(all_nll))))),
        "by_len_ppl": {str(k): float(math.exp(min(20.0, float(np.mean(v))))) for k, v in sorted(nll_by_len.items())},
    }
    print(f"  E2E m={m} (all_L={include_l3}): NIAH={niah_res['overall_acc']*100:5.1f}% {niah_res['by_len']} | PPL={ppl_res['overall_ppl']:6.3f} {ppl_res['by_len_ppl']}", flush=True)
    return {"diag_layers": diag_layers, "mean_L7_39": mean_7_39, "niah": niah_res, "ppl": ppl_res}


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.environ.get("QWEN4_MODEL_PATH", "Qwen/Qwen3.5-35B-A3B")
    cache_dir = os.path.join(repo_root, "cache")
    eval_dir = os.environ.get("MFLASHKV_EVAL_DIR", os.path.join(cache_dir, "eval_data"))
    out_dir = os.path.join(repo_root, "results")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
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
    declare_resolution(server_args, "qwen4_step2_train")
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
    print(f"Model loaded in {time.time()-t0:.1f}s", flush=True)

    layers = runner.torch_runner.model.model.layers
    ctrl = TrainEvalController(layers)

    with open(os.path.join(eval_dir, "train_distill.json")) as f:
        train_data = json.load(f)
    with open(os.path.join(eval_dir, "eval_niah.json")) as f:
        niah_data = json.load(f)
    with open(os.path.join(eval_dir, "eval_ppl.json")) as f:
        ppl_data = json.load(f)

    # Stage 1: Harvest frozen teacher targets across 48 4K sequences
    print(f"\n=== Stage 1: Harvesting teacher states from {len(train_data)} x 4K sequences ===", flush=True)
    t_h = time.time()
    ctrl.mode = "collect"
    for i, s in enumerate(train_data):
        runner.clear()
        ctrl.reset_step_buffers()
        toks = s["input_ids"][:4096]
        # Uniformly sample 256 query positions in [512..len-1]
        ctrl.sample_idx = torch.linspace(512, len(toks) - 1, steps=256, dtype=torch.long)
        req = make_req(i, toks, max_new=1)
        runner.extend([req])
    ctrl.mode = "idle"
    runner.clear()
    print(f"Harvested {len(train_data)} seqs in {time.time()-t_h:.1f}s", flush=True)

    results = {}
    for m in [2, 3]:
        torch.cuda.empty_cache()
        adapters = train_adapters_for_offset(layers, ctrl, m=m, epochs=30, lr=1.5e-3, rank=512)
        ckpt_path = os.path.join(cache_dir, f"lookahead_adapters_m{m}.pt")
        torch.save({k: v.state_dict() for k, v in adapters.items()}, ckpt_path)
        print(f"Saved {ckpt_path}", flush=True)
        print(f"\n=== Evaluating Trained Adapters (m={m}) ===", flush=True)
        torch.cuda.empty_cache()
        results[f"trained_m{m}_ALL10"] = eval_diag_and_e2e(runner, ctrl, tokenizer, ppl_data, niah_data, adapters, m=m, include_l3=True)
        torch.cuda.empty_cache()
        results[f"trained_m{m}_L7_39"] = eval_diag_and_e2e(runner, ctrl, tokenizer, ppl_data, niah_data, adapters, m=m, include_l3=False)

    out_path = os.path.join(out_dir, "lookahead_distill.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
