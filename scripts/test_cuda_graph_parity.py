#!/usr/bin/env python3
"""Replay one QSA layer with the full-card benchmark's CUDA Graph API.

Default: the original resident and spill suites, including the io_uring probe.
--case pressure: randomized full TopK with evictions and newly written blocks.
--case l19: sampled TopK from the repository's L19 attention profile.
--case 32k: synthetic sink/recent/middle TopK at the 32 x 32K full-card shape.
Times cover graph replay through synchronization only, not model inference.
"""
import argparse
import ctypes
import hashlib
import json
import os
import time

import numpy as np
import torch

from bench_fullcard_sglang import (
    MAX_ACTIVE_SLOTS, REPO_ROOT, alloc_aligned_u8, check_engine, create_engine, load_mflash_cg_lib,
)

SSD_PATH = os.environ.get("MFLASHKV_TEST_SSD_FILE", "/tmp/test_mflashkv_cg_2g.bin").encode()
# batch, prefill tokens per request, total HBM slots, TopK, warmup, measured steps
CASES = {
    "resident": (8, 256, 624640, 64, 0, 64),
    "spill": (8, 1024, 7680, 64, 0, 64),
    "pressure": (8, 4096, 51200, 512, 4, 40),
    "l19": (8, 8192, 78080, 511, 0, 72),
    "32k": (32, 32768, 624640, 512, 6, 40),
}


def make_trace(case, total, cold_blocks):
    bs, init_len, slots, topk, _, _ = CASES[case]
    n = init_len // 4
    rng = np.random.default_rng(42)
    ids = np.full((total, bs, 512), -1, dtype=np.int32)
    if case == "l19":
        with open(os.path.join(REPO_ROOT, "results", "attention_profile_m3.json")) as f:
            samples = json.load(f)["map_2d_L19"]
        if total > len(samples):
            raise ValueError(f"L19 has only {len(samples)} sampled TopK rows")
        # The in-progress page is served from the tail, outside the history TopK.
        for rows, sample in zip(ids, samples):
            keys = np.asarray(sample["k"]) // 4
            rows[:, :topk] = keys[keys < sample["q"] // 4]
    elif case == "32k":
        # Sample middle blocks outside the original prepare_decode warm set.
        # This is a fixed input trace, independent of each backend's actual hits.
        rem = (slots // 10 - 64) // bs - 64
        tail = rem * 3 // 5
        mid = np.arange(64, n - tail)
        cold = np.delete(mid, np.arange(rem - tail) * len(mid) // (rem - tail))
        for b in range(bs):
            count = (cold_blocks + b) // bs
            if count > topk - 65 or count * total > len(cold):
                raise ValueError("Too many cold blocks or replay steps for the 32K trace")
            recent = topk - 64 - count
            ids[:, b, :64] = np.arange(64)
            ids[:, b, 64:64 + recent] = n + np.arange(total)[:, None] // 4 - np.arange(1, recent + 1)
            ids[:, b, 64 + recent:] = rng.permutation(cold)[:total * count].reshape(total, count)
    else:
        for step, rows in enumerate(ids):
            end = n + step // 4
            for row in rows:
                if end > n:
                    row[0] = end - 1  # newest complete decode block
                    row[1:topk] = rng.choice(end - 1, size=topk - 1, replace=False)
                else:
                    row[:topk] = rng.choice(end, size=topk, replace=False)
    return ids


def capture(lib, eng, bs, stride, req_slots, seq_lens, blk_ids, k_new, v_new, packed_k, packed_v, valid):
    lib.mflash_cg_set_mode(eng, 0)
    stream = torch.cuda.Stream()
    dummy_w = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda")
    dummy_x = torch.randn((bs, 256), dtype=torch.bfloat16, device="cuda")

    def forward():
        _ = dummy_x @ dummy_w
        lib.mflash_cg_post_prefetch(
            eng, 0, 2, bs, 512, blk_ids.data_ptr(), req_slots.data_ptr(), seq_lens.data_ptr(), stream.cuda_stream
        )
        lib.mflash_cg_finish_and_pack(
            eng, 0, bs, stride, k_new.data_ptr(), v_new.data_ptr(),
            req_slots.data_ptr(), seq_lens.data_ptr(), packed_k.data_ptr(), packed_v.data_ptr(),
            valid.data_ptr(), stream.cuda_stream,
        )

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            forward()
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        forward()
    # The captured matmul still reads these inputs during replay.
    return g, dummy_x, dummy_w


def prefill(lib, eng, ref, init_len, total):
    bs = len(ref)
    n = init_len // 4
    raw, buf = alloc_aligned_u8(n * 4096)
    pages = buf.reshape(n, 4096)
    host_ptr = None if hasattr(lib, "mflash_cg_uses_local") else buf.ctypes.data
    gpu_pages = torch.empty((n, 4096), dtype=torch.uint8, device="cuda")
    rng = np.random.default_rng(42)
    bids = np.array([n - 1, 0, 1, n // 2], dtype=np.int32)
    for b in range(bs):
        rs = b + 1
        lib.mflash_cg_register_request(eng, rs, b + 100, init_len + max(256, total))
        buf[:] = rng.integers(0, 118, size=buf.shape, dtype=np.uint8)
        for q in range(10):
            pages[:, 0] = q  # distinguish layers even at the same logical block ID
            gpu_pages.copy_(torch.from_numpy(pages))
            if q == 0:
                ref[b, :init_len].copy_(gpu_pages.view(init_len, 2, 2, 256))
            rc = lib.mflash_cg_write_prefill_blocks(
                eng, rs, b + 100, q, 0, n, host_ptr, gpu_pages.data_ptr()
            )
            if rc:
                raise RuntimeError(f"write_prefill request={rs} layer={q} rc={rc}")
        # Verify the last layer via the contiguous and indexed SSD read interfaces.
        if b in (0, bs - 1):
            expected = pages.copy()
            buf.fill(0)
            rc = lib.mflash_cg_read_prefill_blocks(eng, rs, 9, n, buf.ctypes.data)
            assert rc == 0 and np.array_equal(pages, expected), f"prefill readback request={rs} rc={rc}"
            buf.fill(0)
            rc = lib.mflash_cg_read_selected_prefill_blocks(
                eng, rs, 9, bids.ctypes.data, len(bids), buf.ctypes.data
            )
            assert rc == 0 and np.array_equal(pages[:len(bids)], expected[bids]), f"indexed readback request={rs} rc={rc}"


def check_flushes(lib, eng, ref, init_len, total):
    # The original CLOCK engine consumes a completed tail on the next post.
    n = total // 4 if hasattr(lib, "mflash_cg_uses_local") else (total - 1) // 4
    if not n:
        return
    raw, buf = alloc_aligned_u8(n * 4096)
    bids = np.arange(n, dtype=np.int32) + init_len // 4
    for b in range(len(ref)):
        rc = lib.mflash_cg_read_selected_prefill_blocks(eng, b + 1, 0, bids.ctypes.data, n, buf.ctypes.data)
        expected = ref[b, init_len:init_len + 4 * n].cpu().numpy().reshape(-1)
        assert rc == 0 and np.array_equal(buf, expected), f"tail readback request={b + 1} rc={rc}"


def replay(lib, eng, case, trace, warmup):
    bs, init_len, _, topk, _, _ = CASES[case]
    total = len(trace)
    stride = 2080 if topk > 128 else 544  # Full-card output rounds up to pages of 32 tokens.
    req_slots = torch.arange(1, bs + 1, dtype=torch.int32, device="cuda")
    seq_lens = torch.full((bs,), init_len + 1, dtype=torch.int32, device="cuda")
    blk_ids = torch.full((bs, 512), -1, dtype=torch.int32, device="cuda")
    k_new = torch.zeros((bs, 2, 256), dtype=torch.uint8, device="cuda")
    v_new = torch.zeros_like(k_new)
    packed_k = torch.zeros((bs, stride, 2, 256), dtype=torch.bfloat16, device="cuda")
    packed_v = torch.zeros_like(packed_k)
    valid = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    graph, dummy_x, dummy_w = capture(
        lib, eng, bs, stride, req_slots, seq_lens, blk_ids, k_new, v_new, packed_k, packed_v, valid
    )
    lib.mflash_cg_reset_all(eng)
    ref = torch.empty((bs, init_len + total, 2, 2, 256), dtype=torch.uint8, device="cuda")
    t0 = time.perf_counter()
    prefill(lib, eng, ref, init_len, total)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    rs_arr = np.arange(1, bs + 1, dtype=np.int32)
    spill = case != "resident"
    mode = lib.mflash_cg_prepare_decode(eng, rs_arr.ctypes.data, bs, max(32, (total + 3) // 4), int(spill))
    torch.cuda.synchronize()
    check_engine(lib, eng)
    assert mode == (2 if spill else 3), f"unexpected mode {mode}"
    print(f"  mode={mode} prefill+readback={t1 - t0:.3f}s prepare={time.perf_counter() - t1:.3f}s", flush=True)

    # Pack the independent reference on the GPU outside the timed region.
    dtype = torch.float8_e4m3fn
    rows = torch.arange(bs, device="cuda")[:, None]
    offsets = torch.arange(4, device="cuda")
    rng = np.random.default_rng(7)
    times = []
    for step, ids in enumerate(trace):
        pos = init_len + step
        blk_ids.copy_(torch.from_numpy(ids))
        seq_lens.fill_(pos + 1)
        for which, data in enumerate((k_new, v_new)):
            data.copy_(torch.from_numpy(rng.integers(0, 118, size=data.shape, dtype=np.uint8)))
            ref[:, pos, which].copy_(data)
        if step == warmup:
            lib.mflash_cg_reset_stats(eng)
        torch.cuda.synchronize()
        start = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1e6
        if step >= warmup:
            times.append(elapsed)
        check_engine(lib, eng)
        tail = pos % 4 + 1
        length = 4 * topk + tail
        assert torch.all(valid == length).item(), f"step={step} valid={valid.tolist()} expected={length}"
        hist = (4 * blk_ids[:, :topk, None] + offsets).reshape(bs, -1)
        recent = (pos + 1 - tail + offsets[:tail]).expand(bs, -1)
        expected = ref[rows, torch.cat((hist, recent), dim=1)].view(dtype).to(torch.bfloat16)
        for which, packed in enumerate((packed_k, packed_v)):
            got = packed[:, :length].view(torch.int16)
            want = expected[:, :, which].view(torch.int16)
            if not torch.equal(got, want):
                index = (got != want).nonzero()[0].tolist()
                raise AssertionError(f"{'KV'[which]} mismatch step={step} [row,pos,head,col]={index}")

    lib.mflash_cg_drain_flushes(eng)
    if spill:
        check_flushes(lib, eng, ref, init_len, total)
    u64 = np.zeros(8, dtype=np.uint64)
    f64 = np.zeros(3, dtype=np.float64)
    lib.mflash_cg_get_stats(eng, u64.ctypes.data, f64.ctypes.data)
    check_engine(lib, eng)
    lookups, hits, misses, evict, flush, wait_ns, flags, extra = map(int, u64)
    assert flags >> 32 == 0, f"timeout or I/O error: {flags >> 32}"
    if not spill:
        assert misses == 0 and wait_ns == 0
    if spill:
        assert lookups == len(times) * bs * topk and hits + misses == lookups
    print(
        f"  PASSED {total}/{total} BF16 BIT-EXACT! timed={len(times)} "
        f"p50_step={np.median(times):.1f} us mean={np.mean(times):.1f} us p95={np.percentile(times, 95):.1f} us | "
        f"lookups={lookups} hits={hits} misses={misses} misses/step={misses/len(times):.2f} "
        f"evict={evict} flush={flush} spans={extra & 0xffffffff} | gpu_wait={wait_ns/1e3/len(times):.2f} us/step",
        flush=True,
    )


def run_parity_suite(lib, case, args):
    bs, init_len, slots, topk, warmup, steps = CASES[case]
    if args.warmup is not None:
        warmup = args.warmup
    if args.steps is not None:
        steps = args.steps
    total = warmup + steps
    trace = make_trace(case, total, args.cold_blocks)
    digest = hashlib.sha256(trace.tobytes()).hexdigest()[:16]
    print(
        f"\n=== {case} bs={bs} init_len={init_len} hbm_slots={slots} topk={topk} "
        f"warmup={warmup} steps={steps} trace={digest} ===", flush=True,
    )
    hbm_pool = torch.zeros((slots, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
    tail_kv = torch.zeros((MAX_ACTIVE_SLOTS, 10, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    probe = case == "resident" and not args.skip_uring and hasattr(lib, "mflash_cg_bench_uring")
    num_blocks = bs * 10 * ((init_len + total + 3) // 4)
    if probe:
        num_blocks = 524288  # Original 2 GiB io_uring probe
    eng = create_engine(lib, SSD_PATH, num_blocks, hbm_pool, tail_kv, True)
    try:
        if probe:
            lib.mflash_cg_bench_uring.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p
            ]
            for run in (1, 2, 4, 8):
                gbps, kiops = ctypes.c_double(), ctypes.c_double()
                rc = lib.mflash_cg_bench_uring(eng, 4096, run, ctypes.byref(gbps), ctypes.byref(kiops))
                assert rc == 0, f"bench_uring rc={rc}"
                print(f"  [8Q io_uring] run_len={run} (x4K) -> {gbps.value:.2f} GB/s ({kiops.value:.1f} kIOPS)", flush=True)
        replay(lib, eng, case, trace, warmup)
    finally:
        lib.mflash_cg_destroy(eng)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["default", *CASES], default="default")
    parser.add_argument("--steps", type=int, help="timed replay steps after warmup")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--cold-blocks", type=int, default=447, help="new middle blocks per 32K batch")
    parser.add_argument("--skip-uring", action="store_true", help="skip the legacy bandwidth probe")
    args = parser.parse_args()
    if (args.steps is not None and args.steps < 1) or (args.warmup is not None and args.warmup < 0) or args.cold_blocks < 0:
        parser.error("steps must be positive, warmup and cold-blocks must be nonnegative")
    lib = load_mflash_cg_lib()
    print(f"library={lib._name}", flush=True)
    cases = ("resident", "spill") if args.case == "default" else (args.case,)
    for case in cases:
        run_parity_suite(lib, case, args)
