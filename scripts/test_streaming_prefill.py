"""Check ordered prefill transfers and the window on a disposable Shared target."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from bench_fullcard_sglang import check_engine, create_engine, load_mflash_cg_lib
from page_window import StreamingWindow


@torch.inference_mode()
def main():
    output = Path(os.environ["MFLASHKV_OUT_JSON"])
    if output.exists():
        raise FileExistsError(output)
    lib = load_mflash_cg_lib()
    pool = torch.empty((7680, 4, 2, 2, 256), device="cuda", dtype=torch.uint8)
    tail = pool.new_empty((1320, 4096))
    eng = create_engine(lib, b"", 0, pool, tail, True)
    torch.manual_seed(237)
    try:
        ctrl = SimpleNamespace(lib=lib, eng=eng, hbm_pool_u8=pool, hbm_slots=len(pool))
        w = StreamingWindow(ctrl)
        count = 70000
        total = 0
        for req, n in [(1, count), (2, 1024)]:
            lib.mflash_cg_register_request(eng, req, req, n * 4)
            w.request = req
            source = torch.randint_like(pool[:1].expand(n, -1, -1, -1, -1), 256)
            w.post(3, source)
            ids = torch.randperm(n, device="cuda", dtype=torch.int32)
            dest = torch.empty_like(source)
            w.post(3, dest, ids=ids)
            torch.cuda.current_stream().wait_stream(w.io)
            check_engine(lib, eng)
            torch.testing.assert_close(dest, source[ids], rtol=0, atol=0)
            total += n
            w.store(3, 0, source)
            batch = SimpleNamespace(seq_lens_cpu=[4*n + 4])
            picks = torch.tensor([0, 5, n-3, n-1], dtype=torch.int32, device="cuda")
            top = torch.full((4, 2051), -1, device="cuda", dtype=torch.int32)
            top[:, :16] = (4 * picks[:, None] + torch.arange(4, device="cuda")).flatten()
            w.stage(3, top, batch)
            raw, table, past = w.plan
            torch.cuda.current_stream().wait_stream(w.io)
            if past != 16:
                raise AssertionError("Bad page count")
            torch.testing.assert_close(raw[:4], source[picks], rtol=0, atol=0)
            torch.testing.assert_close(table[top[0, :16]], torch.arange(16, device="cuda", dtype=torch.int32))
        check_engine(lib, eng)
        bad = torch.tensor([0, n+64], dtype=torch.int32, device="cuda")
        w.post(3, dest[:2], ids=bad)
        torch.cuda.current_stream().wait_stream(w.io)
        if lib.mflash_cg_error(eng) >= 0:
            raise AssertionError("Accepted a page from outside the request")
        record = dict(seed=237, pages=total, ring_hits=w.hits, ring_reads=w.reads, invalid_rejected=True)
        print("STREAMING_CHECK", record)
        output.write_text(json.dumps(record))
    finally:
        lib.mflash_cg_destroy(eng)


if __name__ == "__main__":
    main()
