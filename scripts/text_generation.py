"""Model setup and greedy generation for a fixed decode batch."""

import os

import torch

import bench_fullcard_sglang as bench


@torch.inference_mode()
def load(args, width, shapes=None):
    n, bs, cap = args.context, args.batch, args.max_new
    if (
        not 0 < width <= min(128, bs)
        or n % 4
        or n < 2048
        or cap < 1
        or n + cap > 1048576
        or args.chunk < 4
        or args.chunk % 4
    ):
        raise ValueError("Invalid request size")
    serving = shapes is not None
    if shapes is None:
        shapes = sorted({1, width, (bs - 1) % width + 1})
    disk = args.mode != "hbm"
    args.matrix, args.host_input = True, True
    args.ssd_ngram = getattr(args, "ssd_ngram", False)
    holder = {}
    # SGLang rounds the token pool down to complete 64-token pages.
    # Round each row up before reserving its extra page.
    budget = width * ((n + cap + 63) // 64 + 1) * 64
    if disk:
        bench.check_local_batch(bench.load_mflash_cg_lib(), args.hbm_slots, width, n, cap)
        heads = (
            bench.load_adapters(args.adaptation or os.environ["MFLASHKV_ADAPTER_PATH"])
            if args.mode == "offload_m3_v2"
            else {}
        )
        bench.apply_mflash_noop_patches(
            holder, args.hbm_slots, args.mode != "offload_m0_v2", heads,
            residency_bonus=args.bonus, ssd_ngram=args.ssd_ngram,
            layer_prefill=getattr(args, "layer_prefill", False), shared_reads=getattr(args, "shared_reads", False),
        )
    runner, tokenizer, *_ = bench.load_runner(
        args, args.fraction, budget if disk or serving else None, width, min(1048576, n + cap + 512), shapes
    )
    tr = runner.torch_runner
    if set(shapes) - set(tr.decode_cuda_graph_runner.capture_bs) or budget > tr.max_total_num_tokens:
        raise ValueError("Batch exceeds the available GPU memory or captured graph sizes")
    return runner, tokenizer, holder.get("ctrl")


def generate(runner, batch, ids, cap, limits=None):
    ids = ids.reshape(-1)
    completed = torch.zeros_like(ids, dtype=torch.bool)
    tokens = []
    for step in range(cap):
        tokens.append(ids.clone())
        completed |= (ids == 248044) | (ids == 248046)
        if limits is not None:
            completed |= limits <= step + 1
        if completed.all().item() or step + 1 == cap:
            break
        # This is a fixed batch. A finished row holds its slot and receives only padding.
        ids, _ = runner.decode(ids.masked_fill(completed, 248044), batch)
        ids = ids.reshape(-1)
    return tokens
