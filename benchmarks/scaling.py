"""Compare head widths on the same 16 validation windows and on one CUDA device."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import load_file

from calibrate import ROWS, simulate
from lookahead import Lookahead


def load(folder, layer):
    weights = load_file(folder / f"{layer}.safetensors")
    module = Lookahead(weights["up.weight"].shape[1])
    module.load_state_dict(weights)
    return module.bfloat16().cuda().eval()


def time_heads(heads, batch):
    # Ten independent projections. The index scans and storage are outside this microbenchmark.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.randn(10, batch, 2048, dtype=torch.bfloat16, device="cuda")
        y = torch.empty(10, batch, 512, dtype=torch.bfloat16, device="cuda")

        def project():
            for i, head in enumerate(heads.values()):
                y[i].copy_(head(x[i]))

        for _ in range(8):
            project()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            project()
        for _ in range(30):
            graph.replay()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(9):
            start.record()
            for _ in range(200):
                graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / 200)
        return dict(batch=batch, median_us=median(times), trials_us=times)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    rows = list(map(json.loads, ROWS.read_text().splitlines()))
    if len(rows) != 16 or any(r["split"] != "dev" for r in rows):
        raise ValueError("Expected all 16 validation traces")
    heads = {i: load(args.heads, i) for i in range(3, 40, 4)}
    count = sum(p.numel() for h in heads.values() for p in h.parameters())
    extra = 2 * (count - 23592960) // 4096
    torch.cuda.synchronize()
    with args.out.open("x") as f:
        if args.time:
            print(json.dumps(dict(parameters=count, timings=[time_heads(heads, n) for n in (8, 32)])), file=f)
            return
        mixes = [("blend", a) for a in (0., .5, 1.)]
        for row in rows:
            name = row["name"]
            bs, pool = (8, 622592) if row["length"] > 900000 else (32, 917504)
            for lid, head in heads.items():
                x = load_file(args.capture / name / f"{lid}.safetensors", device="cuda")
                for slots in dict.fromkeys([pool, pool - extra]):
                    scores = simulate(x, head, bs, slots, mixes=mixes, bonus=())
                    for alpha, (miss, hist, core, direct) in zip((0., .5), scores[:2], strict=True):
                        print(json.dumps(dict(name=name, layer=lid, bs=bs, slots=slots, alpha=alpha,
                                              miss=miss, hist=hist, core=core, direct=direct)), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--heads", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture", type=Path)
    source.add_argument("--time", action="store_true")
    run(p.parse_args())
