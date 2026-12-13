#!/usr/bin/env python3
"""Track 3 Exploratory Lab (GPU 1): SM120 trtllm_decode FP8 KV + Cross-Row Shared Page Dedup.

Microbenchmarks FlashInfer `trtllm_decode` on RTX 5090 (SM120) matching Qwen4-35B-A3B QSA geometry:
  - num_q_heads=16, num_kv_heads=2, head_dim=256, K=8 verify rows/req, Top-512 4-tok blocks (2048 tok/row).
Compares:
  1. `bf16_p32_ident`: Baseline BF16 KV, page=32, identity block_tables (current mflash_dflash_plugin.py)
  2. `bf16_p64_ident`: BF16 KV, page=64, identity block_tables (matches SGLang QwenSparseAttnBackend)
  3. `fp8_p64_ident`: Native FP8-E4M3 KV, page=64, identity block_tables (2x HBM BW reduction)
  4. `fp8_p64_dedup`: Native FP8-E4M3 KV, page=64, 90%-shared cross-row block_tables across K=8 rows
  5. `bf16_p64_dedup`: BF16 KV, page=64, 90%-shared cross-row block_tables across K=8 rows
Also measures end-to-end gather-pack + trtllm_decode kernel latency and FP8-vs-BF16 numerical accuracy.
"""

import argparse
import json
import os
import statistics
import time

import torch


def _resolve_trtllm_decode():
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import _resolve_trtllm_sparse_decode
    fn = _resolve_trtllm_sparse_decode()
    if fn is None:
        raise RuntimeError("trtllm_decode unavailable on this GPU")
    return fn


def _bench_cuda(fn, warmup: int = 20, iters: int = 100) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in events:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    ms = [s.elapsed_time(e) for s, e in events]
    return {
        "p50_us": round(statistics.median(ms) * 1000.0, 2),
        "mean_us": round((sum(ms) / len(ms)) * 1000.0, 2),
        "min_us": round(min(ms) * 1000.0, 2),
    }


def run_benchmark(bs_list: list, shared_frac: float = 0.90) -> dict:
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

    trtllm_decode = _resolve_trtllm_decode()
    device = torch.device("cuda:0")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    num_q_heads = 16
    num_kv_heads = 2
    head_dim = 256
    K = 8
    top_tokens = 2048
    bmm1_scale = 1.0 / (head_dim ** 0.5)

    results = {
        "gpu_name": torch.cuda.get_device_name(device),
        "sm_count": sm_count,
        "shared_frac": shared_frac,
        "rows": [],
    }

    torch.manual_seed(42)

    for bs in bs_list:
        num_rows = bs * K
        q = torch.randn((num_rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2
        cnt_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(num_rows, num_q_heads, sm_count)
        counter_buf = torch.zeros(cnt_bytes, dtype=torch.uint8, device=device)
        seq_lens = torch.full((num_rows,), top_tokens, dtype=torch.int32, device=device)

        # Build deterministic logical KV pool per request (bf16 + fp8) to validate accuracy identically
        for page in (32, 64):
            pages_per_row = top_tokens // page
            ident_pages = num_rows * pages_per_row
            shared_pages_per_row = int(round(pages_per_row * shared_frac))
            uniq_pages_per_req = pages_per_row + (K - 1) * max(1, pages_per_row - shared_pages_per_row)
            dedup_pages = bs * uniq_pages_per_req

            # Generate full KV data for all logical pages so ident & dedup compute identical attention on shared pages
            # Layout expected by trtllm_decode: [total_pages, num_kv_heads, page, head_dim]
            k_full_bf16 = torch.randn((ident_pages, num_kv_heads, page, head_dim), dtype=torch.bfloat16, device=device) * 0.25
            v_full_bf16 = torch.randn((ident_pages, num_kv_heads, page, head_dim), dtype=torch.bfloat16, device=device) * 0.25
            k_full_fp8 = k_full_bf16.to(torch.float8_e4m3fn)
            v_full_fp8 = v_full_bf16.to(torch.float8_e4m3fn)

            ident_bt = torch.arange(ident_pages, dtype=torch.int32, device=device).view(num_rows, pages_per_row)

            # Build realistic dedup block_table where row 0..K-1 of each req share `shared_pages_per_row` pages
            dedup_bt = torch.empty((num_rows, pages_per_row), dtype=torch.int32, device=device)
            src_page_ids = []
            for b in range(bs):
                base_p = b * uniq_pages_per_req
                for p in range(pages_per_row):
                    src_page_ids.append(b * K * pages_per_row + p)
                dedup_bt[b * K] = torch.arange(base_p, base_p + pages_per_row, dtype=torch.int32, device=device)
                cur = base_p + pages_per_row
                for r_off in range(1, K):
                    row_bt = dedup_bt[b * K].clone()
                    for p in range(shared_pages_per_row, pages_per_row):
                        row_bt[p] = cur
                        src_page_ids.append((b * K + r_off) * pages_per_row + p)
                        cur += 1
                    dedup_bt[b * K + r_off] = row_bt
            src_page_t = torch.tensor(src_page_ids, dtype=torch.long, device=device)
            k_dedup_bf16 = k_full_bf16.index_select(0, src_page_t).contiguous()
            v_dedup_bf16 = v_full_bf16.index_select(0, src_page_t).contiguous()
            k_dedup_fp8 = k_dedup_bf16.to(torch.float8_e4m3fn).contiguous()
            v_dedup_fp8 = v_dedup_bf16.to(torch.float8_e4m3fn).contiguous()

            # Reference BF16 output for accuracy check
            ref_out = trtllm_decode(
                query=q,
                kv_cache=(k_full_bf16, v_full_bf16),
                workspace_buffer=ws,
                block_tables=ident_bt,
                seq_lens=seq_lens,
                max_seq_len=top_tokens,
                bmm1_scale=bmm1_scale,
                bmm2_scale=1.0,
                out_dtype=None,
                kv_cache_sf=None,
                multi_ctas_kv_counter_buffer=counter_buf,
            )

            configs = [
                (f"bf16_p{page}_ident", (k_full_bf16, v_full_bf16), ident_bt, ident_pages, 2, False),
                (f"bf16_p{page}_dedup", (k_dedup_bf16, v_dedup_bf16), dedup_bt, dedup_pages, 2, False),
                (f"fp8_p{page}_ident", (k_full_fp8, v_full_fp8), ident_bt, ident_pages, 1, True),
                (f"fp8_p{page}_dedup", (k_dedup_fp8, v_dedup_fp8), dedup_bt, dedup_pages, 1, True),
            ]
            for name, kvc, bt, n_pages, elem_b, is_fp8 in configs:
                if page == 32 and "dedup" in name:
                    continue
                try:
                    out = trtllm_decode(
                        query=q,
                        kv_cache=kvc,
                        workspace_buffer=ws,
                        block_tables=bt,
                        seq_lens=seq_lens,
                        max_seq_len=top_tokens,
                        bmm1_scale=bmm1_scale,
                        bmm2_scale=1.0,
                        out_dtype=torch.bfloat16 if is_fp8 else None,
                        kv_cache_sf=None,
                        multi_ctas_kv_counter_buffer=counter_buf,
                    )
                    torch.cuda.synchronize()
                    t_res = _bench_cuda(
                        lambda: trtllm_decode(
                            query=q,
                            kv_cache=kvc,
                            workspace_buffer=ws,
                            block_tables=bt,
                            seq_lens=seq_lens,
                            max_seq_len=top_tokens,
                            bmm1_scale=bmm1_scale,
                            bmm2_scale=1.0,
                            out_dtype=torch.bfloat16 if is_fp8 else None,
                            kv_cache_sf=None,
                            multi_ctas_kv_counter_buffer=counter_buf,
                        )
                    )
                    max_diff = float((out - ref_out).abs().max().item()) if "ident" in name else None
                    cos_sim = (
                        float(torch.nn.functional.cosine_similarity(out.flatten().float(), ref_out.flatten().float(), dim=0).item())
                        if "ident" in name
                        else None
                    )
                    kv_mib = round((n_pages * 2 * num_kv_heads * page * head_dim * elem_b) / (1024.0 ** 2), 3)
                    rec = {
                        "bs": bs,
                        "num_rows": num_rows,
                        "variant": name,
                        "status": "OK",
                        "page_size": page,
                        "dtype": "fp8_e4m3" if is_fp8 else "bf16",
                        "kv_pool_mib_per_layer": kv_mib,
                        "kv_pool_mib_10layers": round(kv_mib * 10.0, 2),
                        "max_abs_diff": round(max_diff, 5) if max_diff is not None else None,
                        "cosine_sim": round(cos_sim, 6) if cos_sim is not None else None,
                        **t_res,
                    }
                except Exception as exc:
                    rec = {
                        "bs": bs,
                        "num_rows": num_rows,
                        "variant": name,
                        "status": "FAIL",
                        "error": str(exc)[:300],
                    }
                results["rows"].append(rec)
                print(json.dumps(rec), flush=True)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs-list", type=str, default="1,4,16")
    ap.add_argument("--shared-frac", type=float, default=0.90)
    ap.add_argument("--out", type=str, default="/work/results/exp_lab_track3_sm120.json")
    args = ap.parse_args()

    bs_list = [int(x.strip()) for x in args.bs_list.split(",") if x.strip()]
    res = run_benchmark(bs_list, shared_frac=args.shared_frac)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
