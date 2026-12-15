"""Round-trip disjoint pages across all ten layers of an 8 x 1M Local build.

Writes the dedicated Shared partition. Requires at least 2,097,664 pages per layer.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

from page_window import PageWindow

import numpy as np
import torch
from bench_fullcard_sglang import (
    check_engine,
    create_engine,
    load_mflash_cg_lib,
    local_blocks,
)


def main():
    out_path = Path(os.environ["MFLASHKV_OUT_JSON"])
    if os.path.lexists(out_path):
        raise FileExistsError(out_path)
    lib = load_mflash_cg_lib()
    pages = local_blocks(lib) // 10
    reserve = 1048576 // 4 + 64
    if pages < 8 * reserve:
        raise SystemExit("Build with enough pages for 8 x 1M")
    pool = torch.empty((7680, 4096), device="cuda", dtype=torch.uint8)
    tail = torch.empty((680, 4096), device="cuda", dtype=torch.uint8)
    eng = create_engine(lib, b"", 0, pool, tail, True)
    rng = np.random.default_rng(339)
    checks = {}
    try:
        for req in range(1, 9):
            lib.mflash_cg_register_request(eng, req, req, 1048576)
            check_engine(lib, eng)
            for layer in range(10):
                for start in (0, reserve - 2):
                    body = rng.integers(0, 256, (2, 4096), dtype=np.uint8)
                    checks[req, layer, start] = body
                    rc = lib.mflash_cg_write_prefill_blocks(
                        eng, req, req, layer, start, 2, body.ctypes.data, 0
                    )
                    if rc:
                        raise RuntimeError(rc)
        for (req, layer, start), body in reversed(list(checks.items())):
            ids = np.array([start + 1, start, start + 1], dtype=np.int32)
            actual = np.empty((3, 4096), dtype=np.uint8)
            rc = lib.mflash_cg_read_selected_prefill_blocks(
                eng, req, layer, ids.ctypes.data, len(ids), actual.ctypes.data
            )
            if rc:
                raise RuntimeError(rc)
            if not np.array_equal(actual, body[[1, 0, 1]]):
                raise AssertionError(
                    f"Page mismatch at request {req}, layer {layer}, offset {start}"
                )
        check_engine(lib, eng)
        # The same ring is reused by successive requests. The two oldest pages
        # are on the SSD and the final two are still in the ring.
        ctrl = SimpleNamespace(lib=lib, eng=eng, hbm_pool_u8=pool, hbm_slots=len(pool))
        window = PageWindow(ctrl)
        rows = np.arange(8, 0, -1, dtype=np.int32)
        selected = torch.tensor([0, 1, reserve - 2, reserve - 1], device="cuda")
        for req in rows:
            for layer in range(10):
                data = checks[req, layer, reserve - 2]
                window.store(layer, reserve - 2, torch.from_numpy(data).cuda())
                actual = window.gather(req, layer, reserve, selected)
                expected = np.vstack([checks[req, layer, 0], data])
                np.testing.assert_array_equal(actual.cpu().numpy(), expected)
        assert window.hits == window.reads == 160

        # Empty ranks can occur when a request selects fewer unique pages.
        ranks = np.empty((10, 3, len(rows)), dtype=np.int32)
        ranks[:, 0] = 1
        ranks[:, 0, ::2] = -1
        ranks[:, 1] = reserve - 1
        ranks[:, 2] = 0
        mode = lib.mflash_cg_load_warm(eng, rows.ctypes.data, len(rows), 3, ranks.ctypes.data)
        if mode != 2:
            raise RuntimeError(mode)
        for layer in range(10):
            expected = [
                checks[req, layer, 0 if bid < 2 else reserve - 2][bid % 2]
                for rank in ranks[layer]
                for req, bid in zip(rows, rank, strict=True)
                if bid >= 0
            ]
            base = layer * (len(pool) // 10)
            np.testing.assert_array_equal(pool[base : base + len(expected)].cpu().numpy(), expected)
        check_engine(lib, eng)
        # This request spans the entire layer and cannot follow any non-empty allocation.
        lib.mflash_cg_register_request(eng, 9, 9, pages * 4)
        if lib.mflash_cg_error(eng) >= 0:
            raise AssertionError("Accepted a request past the layer boundary")
        result = {
            "pages_per_layer": pages,
            "requests": 8,
            "layers": 10,
            "pages_written": 2 * len(checks),
            "pages_checked": 3 * len(checks),
            "ring_hits": window.hits,
            "ring_reads": window.reads,
            "warm_pages": int((ranks >= 0).sum()),
            "overflow_rejected": True,
            "seed": 339,
        }
        print("CHECKED", result)
        with out_path.open("x") as f:
            json.dump(result, f)
    finally:
        lib.mflash_cg_destroy(eng)


if __name__ == "__main__":
    main()
