#!/usr/bin/env python3
"""Unit verification for libmflash_cg_v2.so:
1. NUMA-1 8-queue io_uring O_DIRECT bandwidth (random 4K & coalesced runs).
2. Mode 3 (RESIDENT_DIRECT_HBM) CUDA-Graph capture + 64-step BF16 bit-exact replay.
3. Mode 2 (SPILL_LOOKAHEAD_M3) CUDA-Graph capture + 64-step BF16 bit-exact replay under heavy CLOCK evictions & pos%4==3 flushes.
"""
import ctypes
import os
import time
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_PATH = os.environ.get("MFLASHKV_LIB_PATH", os.path.join(REPO_ROOT, "build", "libmflashkv_qwen4.so"))
SSD_PATH = os.environ.get("MFLASHKV_TEST_SSD_FILE", "/tmp/test_mflashkv_cg_2g.bin").encode("utf-8")
NUM_SSD_BLKS = 524288  # 2.0 GiB

def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    lib.mflash_cg_set_fp8_lut.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_create.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int
    ]
    lib.mflash_cg_create.restype = ctypes.c_void_p
    lib.mflash_cg_destroy.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_set_mode.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.mflash_cg_reset_all.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_reset_stats.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_get_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.mflash_cg_drain_flushes.argtypes = [ctypes.c_void_p]
    lib.mflash_cg_register_request.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32]
    lib.mflash_cg_write_prefill_blocks.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64
    ]
    lib.mflash_cg_write_prefill_blocks.restype = ctypes.c_int
    lib.mflash_cg_prepare_decode.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.mflash_cg_prepare_decode.restype = ctypes.c_int
    lib.mflash_cg_bench_uring.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib.mflash_cg_bench_uring.restype = ctypes.c_int
    lib.mflash_cg_post_prefetch.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64
    ]
    lib.mflash_cg_finish_and_pack.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64
    ]
    lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16).view(torch.uint16).numpy()
    lib.mflash_cg_set_fp8_lut(np.ascontiguousarray(lut, dtype=np.uint16).ctypes.data)
    return lib

def run_parity_suite(lib, hbm_slots: int, force_spill: int, label: str, init_len: int = 256):
    print(f"\n=== Suite [{label}] hbm_slots={hbm_slots} force_spill={force_spill} init_len={init_len} ===", flush=True)
    bs = 8
    n_prefill_blks = init_len // 4
    steps = 64
    stride = 544  # > 512 + 4

    hbm_pool = torch.zeros((hbm_slots, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
    tail_kv = torch.zeros((64, 10, 4, 2, 2, 256), dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    eng = lib.mflash_cg_create(SSD_PATH, NUM_SSD_BLKS, hbm_pool.data_ptr(), hbm_slots, tail_kv.data_ptr(), 1)
    assert eng, "create failed"

    if label == "MODE3_RESIDENT":
        for run_len in (1, 2, 4, 8):
            gbps = ctypes.c_double(0.0)
            kiops = ctypes.c_double(0.0)
            rc = lib.mflash_cg_bench_uring(eng, 4096, run_len, ctypes.byref(gbps), ctypes.byref(kiops))
            assert rc == 0, f"bench_uring rc={rc}"
            print(f"  [8Q io_uring] run_len={run_len} (x4K) -> {gbps.value:.2f} GB/s ({kiops.value:.1f} kIOPS)", flush=True)

    # Graph-static GPU tensors
    req_slots = torch.arange(1, bs + 1, dtype=torch.int32, device="cuda")
    seq_lens = torch.full((bs,), init_len + 1, dtype=torch.int32, device="cuda")
    blk_ids = torch.full((bs, 512), -1, dtype=torch.int32, device="cuda")
    k_new = torch.zeros((bs, 2, 256), dtype=torch.uint8, device="cuda")
    v_new = torch.zeros((bs, 2, 256), dtype=torch.uint8, device="cuda")
    packed_k = torch.zeros((bs * stride, 2, 256), dtype=torch.bfloat16, device="cuda")
    packed_v = torch.zeros((bs * stride, 2, 256), dtype=torch.bfloat16, device="cuda")
    valid_counts = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    dummy_w = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda")
    dummy_x = torch.randn((bs, 256), dtype=torch.bfloat16, device="cuda")

    # Capture CUDA Graph in mode 0
    lib.mflash_cg_set_mode(eng, 0)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(2):
            _ = dummy_x @ dummy_w
            lib.mflash_cg_post_prefetch(eng, 0, 2, bs, 512, blk_ids.data_ptr(), req_slots.data_ptr(), seq_lens.data_ptr(), stream.cuda_stream)
            lib.mflash_cg_finish_and_pack(
                eng, 0, bs, stride, k_new.data_ptr(), v_new.data_ptr(),
                req_slots.data_ptr(), seq_lens.data_ptr(), packed_k.data_ptr(), packed_v.data_ptr(),
                valid_counts.data_ptr(), stream.cuda_stream
            )
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        _ = dummy_x @ dummy_w
        lib.mflash_cg_post_prefetch(eng, 0, 2, bs, 512, blk_ids.data_ptr(), req_slots.data_ptr(), seq_lens.data_ptr(), stream.cuda_stream)
        lib.mflash_cg_finish_and_pack(
            eng, 0, bs, stride, k_new.data_ptr(), v_new.data_ptr(),
            req_slots.data_ptr(), seq_lens.data_ptr(), packed_k.data_ptr(), packed_v.data_ptr(),
            valid_counts.data_ptr(), stream.cuda_stream
        )
    torch.cuda.synchronize()

    # Populate prefill KV across 10 QSA layers (for q=0 test + rest)
    lib.mflash_cg_reset_all(eng)
    tail_kv.zero_()
    rng = np.random.default_rng(42)
    ref_hist = {}  # (b, pos) -> (k_fp8_u8, v_fp8_u8)

    # Aligned host staging
    nbytes = n_prefill_blks * 4096
    raw = np.empty(nbytes + 4096, dtype=np.uint8)
    off = (4096 - (raw.ctypes.data % 4096)) % 4096
    h_buf = raw[off : off + nbytes]

    for b in range(bs):
        rs = b + 1
        lib.mflash_cg_register_request(eng, rs, b + 100, init_len + 256)
        # Generate deterministic non-NaN FP8 bytes (0..120 avoiding 0x7f/0xff)
        k_u8 = rng.integers(0, 118, size=(init_len, 2, 256), dtype=np.uint8)
        v_u8 = rng.integers(0, 118, size=(init_len, 2, 256), dtype=np.uint8)
        for p in range(init_len):
            ref_hist[(b, p)] = (k_u8[p].copy(), v_u8[p].copy())
        blks_np = np.stack([k_u8.reshape(n_prefill_blks, 4, 2, 256), v_u8.reshape(n_prefill_blks, 4, 2, 256)], axis=2)
        h_buf[:] = blks_np.reshape(-1)
        blks_gpu = torch.from_numpy(blks_np).cuda()
        for q_idx in range(10):
            rc = lib.mflash_cg_write_prefill_blocks(eng, rs, b + 100, q_idx, 0, n_prefill_blks, h_buf.ctypes.data, blks_gpu.data_ptr())
            assert rc == 0

    rs_arr = np.arange(1, bs + 1, dtype=np.int32)
    chosen_mode = lib.mflash_cg_prepare_decode(eng, rs_arr.ctypes.data, bs, 32, force_spill)
    print(f"  prepare_decode -> active mode={chosen_mode}", flush=True)
    if force_spill == 0:
        assert chosen_mode == 3, f"expected Mode 3, got {chosen_mode}"
    else:
        assert chosen_mode == 2, f"expected Mode 2, got {chosen_mode}"

    lib.mflash_cg_reset_stats(eng)
    fp8_lut_bf16 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16).cpu()

    t_steps = []
    for stp in range(steps):
        cur_pos = init_len + stp
        cur_slen = cur_pos + 1
        max_hist_blk = (cur_slen - 1) >> 2
        sel_k = min(64, max_hist_blk)

        # Pick diverse block IDs (some sinks, some recent, including freshly flushed decode blocks!)
        blk_host = torch.full((bs, 512), -1, dtype=torch.int32)
        for b in range(bs):
            cand = rng.choice(max_hist_blk, size=sel_k, replace=False)
            # Force include newest completed decode block if any!
            if max_hist_blk > n_prefill_blks:
                cand[0] = max_hist_blk - 1
            blk_host[b, :sel_k] = torch.from_numpy(cand.astype(np.int32))

        kn_np = rng.integers(0, 118, size=(bs, 2, 256), dtype=np.uint8)
        vn_np = rng.integers(0, 118, size=(bs, 2, 256), dtype=np.uint8)
        for b in range(bs):
            ref_hist[(b, cur_pos)] = (kn_np[b].copy(), vn_np[b].copy())

        blk_ids.copy_(blk_host)
        seq_lens.fill_(cur_slen)
        k_new.copy_(torch.from_numpy(kn_np))
        v_new.copy_(torch.from_numpy(vn_np))
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        t_steps.append((time.perf_counter() - t0) * 1e6)

        vc_cpu = valid_counts.cpu().tolist()
        pk_cpu = packed_k.cpu()
        pv_cpu = packed_v.cpu()
        tail_cnt = (cur_pos & 3) + 1

        for b in range(bs):
            exp_vc = sel_k * 4 + tail_cnt
            assert vc_cpu[b] == exp_vc, f"step {stp} b={b}: valid_counts={vc_cpu[b]} != {exp_vc}"
            # Check all selected historical blocks
            row0 = b * stride
            for j in range(sel_k):
                bid = int(blk_host[b, j].item())
                for t in range(4):
                    pos_ref = bid * 4 + t
                    rk_u8, rv_u8 = ref_hist[(b, pos_ref)]
                    rk_bf = fp8_lut_bf16[torch.from_numpy(rk_u8).long()]
                    rv_bf = fp8_lut_bf16[torch.from_numpy(rv_u8).long()]
                    gk = pk_cpu[row0 + j * 4 + t]
                    gv = pv_cpu[row0 + j * 4 + t]
                    assert torch.equal(gk.view(torch.uint16), rk_bf.view(torch.uint16)), f"K mismatch stp={stp} b={b} bid={bid} t={t}"
                    assert torch.equal(gv.view(torch.uint16), rv_bf.view(torch.uint16)), f"V mismatch stp={stp} b={b} bid={bid} t={t}"
            # Check tail tokens
            tail_start_pos = (cur_pos >> 2) * 4
            for t in range(tail_cnt):
                rk_u8, rv_u8 = ref_hist[(b, tail_start_pos + t)]
                rk_bf = fp8_lut_bf16[torch.from_numpy(rk_u8).long()]
                rv_bf = fp8_lut_bf16[torch.from_numpy(rv_u8).long()]
                gk = pk_cpu[row0 + sel_k * 4 + t]
                gv = pv_cpu[row0 + sel_k * 4 + t]
                assert torch.equal(gk.view(torch.uint16), rk_bf.view(torch.uint16)), f"Tail K mismatch stp={stp} b={b} t={t}"
                assert torch.equal(gv.view(torch.uint16), rv_bf.view(torch.uint16)), f"Tail V mismatch stp={stp} b={b} t={t}"

    u64 = np.zeros(8, dtype=np.uint64)
    f64 = np.zeros(3, dtype=np.float64)
    lib.mflash_cg_get_stats(eng, u64.ctypes.data, f64.ctypes.data)
    lookups, hits, misses, evict, flush, wait_ns, flags, extra = [int(x) for x in u64]
    to_flag = (flags >> 32) & 0xFFFFFFFF
    fixed_buf = flags & 0xFFFFFFFF
    mode_now = (extra >> 32) & 0xFFFFFFFF
    spans = extra & 0xFFFFFFFF
    print(
        f"  PASSED {steps}/{steps} BF16 BIT-EXACT! p50_step={np.median(t_steps):.1f} us | "
        f"mode={mode_now} fixed_buf={fixed_buf} timeout={to_flag} | "
        f"lookups={lookups} hits={hits} misses={misses} evict={evict} flush={flush} spans={spans} | "
        f"gpu_wait={wait_ns/1e3/steps:.2f} us/step",
        flush=True,
    )
    assert to_flag == 0 and fixed_buf == 1
    if force_spill == 0:
        assert misses == 0 and wait_ns == 0
    lib.mflash_cg_destroy(eng)


if __name__ == "__main__":
    lib = load_lib()
    run_parity_suite(lib, hbm_slots=624640, force_spill=0, label="MODE3_RESIDENT", init_len=256)
    run_parity_suite(lib, hbm_slots=7680, force_spill=1, label="MODE2_SPILL_EVICT", init_len=1024)
