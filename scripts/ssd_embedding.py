"""Read Qwen4's FP8 N-gram rows through the Local KV link."""

import ctypes
import json
import re
import time
from pathlib import Path

import torch
from safetensors import safe_open

ROWS_PER_PAGE = 32
WIDTH = 128


def metadata(shape, dtype, **kwargs):
    if (
        dtype != torch.float8_e4m3fn
        or len(shape) != 2
        or shape[1] != WIDTH
        or not shape[0]
        or shape[0] % ROWS_PER_PAGE
    ):
        raise ValueError(f"Expected complete 4 KiB pages of FP8 embedding rows, got {shape} {dtype}")
    return torch.empty(tuple(shape), dtype=dtype, device="meta")


def shards(root, rows):
    weights = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    parts = {}
    for name, path in weights.items():
        m = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
        if m:
            index = int(m[1])
            if index in parts:
                raise ValueError("Expected a single N-gram embedding")
            parts[index] = name, root / path
    if set(parts) != set(range(128)):
        raise ValueError("Expected all 128 N-gram shards")
    carry = torch.empty((0, WIDTH), dtype=torch.uint8, device="cpu")
    for i in range(len(parts)):
        name, path = parts[i]
        with safe_open(str(path), framework="pt", device="cpu") as file:
            x = file.get_tensor(name)
            if x.dtype != torch.float8_e4m3fn or tuple(x.shape) != (rows // 128, WIDTH):
                raise ValueError(f"Unexpected shard {name} {x.dtype} {x.shape}")
            data = x.view(torch.uint8)
            if len(carry):
                n = ROWS_PER_PAGE - len(carry)
                yield torch.cat((carry, data[:n]))
                data = data[n:]
            n = len(data) // ROWS_PER_PAGE * ROWS_PER_PAGE
            yield data[:n]
            carry = data[n:].clone()
    if len(carry):
        raise ValueError("Partial last page")


def setup(ctrl, root):
    layer = ctrl.layers[1].ple
    emb = layer.ple_embedding.ngram_embedding
    if (
        emb.tp_size != 1
        or not emb.weight.is_meta
        or ctrl.index_stream is None
        or layer._prefetch_stream is None
    ):
        raise ValueError("Expected TP=1 with N-gram prefetch and M3")
    load = ctrl.lib.mflash_cg_write_ngram
    read = ctrl.lib.mflash_cg_read_ngram
    p, u = ctypes.c_void_p, ctypes.c_uint32
    load.argtypes = [p, p, u]
    read.argtypes = [p, p, p, u, p]
    rows = len(emb.weight)
    started = time.perf_counter()
    done = 0
    for data in shards(Path(root), rows):
        rc = load(ctrl.eng, data.data_ptr(), len(data) // ROWS_PER_PAGE)
        if rc:
            raise RuntimeError(f"N-gram initialization failed: {rc}")
        done += len(data)
    if done != rows:
        raise ValueError("Incomplete N-gram table")
    print("SSD_EMBEDDING", rows, rows * WIDTH, round(time.perf_counter() - started, 3), flush=True)

    def gather(input_ids, out=None):
        ids = input_ids.contiguous().long()
        shape = (*ids.shape, WIDTH)
        if out is None:
            out = emb.allocate_output(shape, ids.device)
        if (
            out.shape != shape
            or not out.is_contiguous()
            or out.dtype != torch.bfloat16
            or not ids.is_cuda
            or ids.device != out.device
        ):
            raise ValueError("Invalid PLE gather buffers")
        if not ids.numel():
            return out
        stream = torch.cuda.current_stream()
        restore = None
        rows = out
        # Prefill can coalesce repeated rows. Decode graphs need fixed-size buffers.
        if not torch.cuda.is_current_stream_capturing():
            ids, restore = torch.unique(ids.view(-1), return_inverse=True)
            rows = out.new_empty((ids.numel(), WIDTH))
        rc = read(ctrl.eng, ids.data_ptr(), rows.data_ptr(), ids.numel(), stream.cuda_stream)
        if rc:
            raise RuntimeError(f"N-gram read failed: {rc}")
        if restore is not None:
            torch.index_select(rows, 0, restore, out=out.view(-1, WIDTH))
        # PLE prefetch runs before layer 0. Its requests share the queue with the first QSA plan.
        ctrl.index_stream.wait_stream(stream)
        return out

    emb.gather = gather
