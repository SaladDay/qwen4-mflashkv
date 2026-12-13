#!/usr/bin/env python3
"""Stream Qwen4 20.48 GB PLE N-gram shards into a contiguous O_DIRECT binary file.

Reads the 128 FP8 N-gram shards one shard at a time (~160 MiB peak slice) so
host RAM stays well below 500 MiB, writes /nvme_tmp/ple_table/qwen4_ngram_fp8.bin,
verifies N random rows bitwise against the safetensors source, and writes .ready.
"""

import argparse
import gc
import json
import os
import random
import re
import time

import torch
from safetensors import safe_open


SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.weight$")


def extract_ngram_table(model_path: str, out_path: str, verify_rows: int = 1000, force: bool = False):
    ready_path = out_path + ".ready"
    real_model_dir = os.path.realpath(model_path)
    if not force and os.path.exists(ready_path) and os.path.exists(out_path):
        try:
            with open(ready_path) as f:
                meta = json.load(f)
            if (
                os.path.getsize(out_path) >= int(meta.get("file_bytes", 0)) > 0
                and int(meta.get("row_dim", 0)) == 128
                and meta.get("model_dir") == real_model_dir
            ):
                print(
                    f"[extract_ngram] Ready marker already valid: {ready_path} "
                    f"(rows={meta['num_rows']}, bytes={meta['file_bytes']}, model_dir={real_model_dir})"
                )
                return meta
        except Exception:
            pass

    t0 = time.perf_counter()
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    shards = []
    for k, sf_name in weight_map.items():
        m = SHARD_RE.search(k)
        if m:
            shards.append((int(m.group(1)), k, sf_name))
    shards.sort(key=lambda x: x[0])
    if not shards:
        raise RuntimeError(f"No .ngram_embedding.shard_N.weight keys found in {index_path}")

    # Probe shard metadata (only header + shapes, zero tensor reads)
    by_file = {}
    shard_shapes = {}
    for sidx, key, sf_name in shards:
        by_file.setdefault(sf_name, []).append((sidx, key))

    for sf_name, items in by_file.items():
        sf_path = os.path.join(model_path, sf_name)
        with safe_open(sf_path, framework="pt", device="cpu") as sf:
            for sidx, key in items:
                sl = sf.get_slice(key)
                shape = tuple(sl.get_shape())
                dtype_str = sl.get_dtype()
                if len(shape) != 2 or dtype_str not in ("F8_E4M3", "torch.float8_e4m3fn"):
                    raise ValueError(f"Unexpected shard {key}: shape={shape} dtype={dtype_str}")
                shard_shapes[sidx] = (shape[0], shape[1], sf_name, key)

    expected_indices = list(range(len(shards)))
    if [s[0] for s in shards] != expected_indices:
        raise RuntimeError("Shard indices are not contiguous 0..N-1")

    shard_stride_rows = shard_shapes[0][0]
    row_dim = shard_shapes[0][1]
    if row_dim != 128:
        raise ValueError(f"Expected row_dim == 128 for Qwen4 N-gram FP8, got {row_dim}")
    total_rows = sum(shard_shapes[i][0] for i in expected_indices)
    raw_bytes = total_rows * row_dim
    # Pad to 4 KiB sector boundary for clean O_DIRECT sector reads
    file_bytes = ((raw_bytes + 4095) // 4096) * 4096

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if os.path.exists(ready_path):
        os.remove(ready_path)
    tmp_path = out_path + ".tmp"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    out_fd = os.open(tmp_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    try:
        try:
            os.posix_fallocate(out_fd, 0, file_bytes)
        except OSError:
            os.ftruncate(out_fd, file_bytes)

        written_rows = 0
        for sf_name in sorted(by_file.keys()):
            sf_path = os.path.join(model_path, sf_name)
            with safe_open(sf_path, framework="pt", device="cpu") as sf:
                for sidx, key in sorted(by_file[sf_name], key=lambda x: x[0]):
                    n_r, dim_c, _, _ = shard_shapes[sidx]
                    assert dim_c == row_dim
                    row_off = sidx * shard_stride_rows
                    byte_off = row_off * row_dim
                    t = sf.get_tensor(key).view(torch.uint8).contiguous()
                    mv = memoryview(t.numpy()).cast("B")
                    chunk_b = 16 * 1024 * 1024
                    pos = 0
                    while pos < len(mv):
                        cur = min(chunk_b, len(mv) - pos)
                        w = os.pwrite(out_fd, mv[pos : pos + cur], byte_off + pos)
                        if w <= 0:
                            raise RuntimeError(f"Short pwrite at shard {sidx}: w={w}")
                        pos += w
                    written_rows += n_r
                    mv.release()
                    del t
            gc.collect()

        if file_bytes > raw_bytes:
            os.pwrite(out_fd, bytes(file_bytes - raw_bytes), raw_bytes)
        os.fsync(out_fd)
    finally:
        os.close(out_fd)

    assert written_rows == total_rows
    os.replace(tmp_path, out_path)

    # Verify random rows bitwise against safetensors
    rng = random.Random(42)
    samples_by_file = {}
    for _ in range(verify_rows):
        sidx = rng.randrange(len(shards))
        n_r, _, sf_name, key = shard_shapes[sidx]
        local_r = rng.randrange(n_r)
        global_r = sidx * shard_stride_rows + local_r
        samples_by_file.setdefault(sf_name, []).append((key, local_r, global_r))

    vfd = os.open(out_path, os.O_RDONLY)
    checked = 0
    try:
        for sf_name, items in samples_by_file.items():
            sf_path = os.path.join(model_path, sf_name)
            with safe_open(sf_path, framework="pt", device="cpu") as sf:
                for key, local_r, global_r in items:
                    exp = sf.get_slice(key)[local_r : local_r + 1, :].view(torch.uint8).contiguous().numpy().tobytes()
                    got = os.pread(vfd, row_dim, global_r * row_dim)
                    if got != exp:
                        raise AssertionError(f"Bitwise verification mismatch at global_row={global_r} ({key}[{local_r}])")
                    checked += 1
    finally:
        os.close(vfd)

    elapsed = time.perf_counter() - t0
    meta = {
        "model_path": model_path,
        "model_dir": real_model_dir,
        "out_path": out_path,
        "num_rows": total_rows,
        "row_dim": row_dim,
        "row_bytes": row_dim,
        "shards": len(shards),
        "shard_size": shard_stride_rows,
        "raw_bytes": raw_bytes,
        "file_bytes": file_bytes,
        "verified_rows": checked,
        "elapsed_s": round(elapsed, 2),
    }
    tmp_ready = ready_path + ".tmp"
    with open(tmp_ready, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_ready, ready_path)
    print(
        f"[extract_ngram] Done in {elapsed:.1f}s: {out_path} "
        f"({total_rows} rows x {row_dim} B = {file_bytes / 1e9:.3f} GB, verified {checked}/{verify_rows} rows)"
    )
    return meta


def main():
    parser = argparse.ArgumentParser(description="Extract Qwen4 PLE N-gram FP8 table to SSD")
    parser.add_argument("--model-path", type=str, default=os.environ.get("QWEN4_MODEL_PATH", "/model"))
    parser.add_argument("--out-path", type=str, default="/nvme_tmp/ple_table/qwen4_ngram_fp8.bin")
    parser.add_argument("--verify-rows", type=int, default=1000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    extract_ngram_table(args.model_path, args.out_path, verify_rows=args.verify_rows, force=args.force)


if __name__ == "__main__":
    main()
