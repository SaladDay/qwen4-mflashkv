"""Verify the local N-gram gather against checkpoint bytes, including graph replay.
This overwrites scratch pages following the Local KV area on the target partition.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from bench_fullcard_sglang import check_engine, create_engine, load_mflash_cg_lib
from safetensors import safe_open
from ssd_embedding import metadata, setup


def reference(root):
    names = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    by_index = sorted(
        (int(key.split("shard_")[-1].split(".")[0]), key, root / path)
        for key, path in names.items()
        if "ngram_embedding.shard_" in key
    )
    generator = torch.Generator().manual_seed(77989)
    all_ids, values = [], []
    offset = 0
    for i, (index, key, path) in enumerate(by_index):
        if i != index:
            raise ValueError(f"Expected N-gram shard {i}, got {index}")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            src = f.get_tensor(key).view(torch.uint8)
            width = src.shape[1]
            ids = torch.randint(len(src), (512,), generator=generator)
            ids[:64] = torch.arange(64)
            ids[-64:] = torch.arange(len(src) - 64, len(src))
            values.append(src.index_select(0, ids).view(torch.float8_e4m3fn).bfloat16())
            all_ids.append(ids + offset)
            offset += len(src)
    perm = torch.randperm(sum(len(i) for i in all_ids), generator=generator)
    return torch.cat(all_ids)[perm], torch.cat(values)[perm], (offset, width)


def main():
    out_path = Path(os.environ["MFLASHKV_OUT_JSON"])
    if os.path.lexists(out_path):
        raise FileExistsError(out_path)
    root = Path(os.environ["QWEN4_MODEL_PATH"])
    ids, ref, shape = reference(root)
    if ids.numel() != 65536:
        raise ValueError("Expected 512 test rows from each of 128 N-gram shards")
    print("REFERENCE", shape, ids.numel(), flush=True)
    emb = SimpleNamespace(tp_size=1, weight=metadata(shape, torch.float8_e4m3fn))
    layer = SimpleNamespace(
        ple_embedding=SimpleNamespace(ngram_embedding=emb), _prefetch_stream=torch.cuda.Stream()
    )
    lib = load_mflash_cg_lib()
    kv = torch.zeros((7680, 4096), device="cuda", dtype=torch.uint8)
    tail = torch.zeros((680, 4096), device="cuda", dtype=torch.uint8)
    eng = create_engine(lib, b"", 0, kv, tail, True, emb.weight.nbytes // 4096)
    ctrl = SimpleNamespace(
        lib=lib, eng=eng, index_stream=torch.cuda.Stream(), layers=[None, SimpleNamespace(ple=layer)]
    )
    checked = 0
    try:
        setup(ctrl, str(root))
        check_engine(lib, eng)
        stream = layer._prefetch_stream

        def check(tensor, expected):
            nonlocal checked
            check_engine(lib, eng)
            actual = tensor.cpu().view(torch.int16)
            if not torch.equal(actual, expected.view(torch.int16)):
                raise AssertionError("N-gram rows do not match the checkpoint")
            checked += len(actual)

        for n in (1, 16, 128, 1023, 1024, 1025, 65536):
            inp = ids[:n].cuda()
            out = torch.empty((n, 128), device="cuda", dtype=torch.bfloat16)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                emb.gather(inp, out=out)
            check(out, ref[:n])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                emb.gather(inp, out=out)
                stream.wait_stream(ctrl.index_stream)
            for positions in (slice(-n, None), slice(n)):
                inp.copy_(ids[positions])
                graph.replay()
                check(out, ref[positions])
        mixed = torch.arange(131072, dtype=torch.long) * 547 % 17331
        inp = ids[mixed].reshape(-1, 16).cuda()
        out = torch.empty((8192, 16, 128), device="cuda", dtype=torch.bfloat16)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            emb.gather(inp, out=out)
        check(out.flatten(0, 1), ref[mixed])
        # Upload is sealed. An attempt to append even one page must fail before it reaches the link.
        if lib.mflash_cg_write_ngram(eng, ref.data_ptr(), 1) >= 0:
            raise AssertionError("Accepted an extra N-gram page")
        print("PLE_PASS", checked, "rows", checked * 128, "BF16 values", flush=True)
        output = {
            "shape": shape,
            "shards": 128,
            "rows": checked,
            "values": checked * 128,
            "unique_rows": ids.unique().numel(),
            "seed": 77989,
        }
        with out_path.open("x") as f:
            json.dump(output, f)
    finally:
        lib.mflash_cg_destroy(eng)


if __name__ == "__main__":
    main()
