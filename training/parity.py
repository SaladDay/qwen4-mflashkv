"""Compare saved prefill records to native forced decode at the exact same positions."""

import argparse
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from measure import FP8, cosine, metrics


def compare(teacher, decode):
    ia = torch.searchsorted(teacher["pos"], decode["pos"])
    if not torch.equal(teacher["pos"][ia], decode["pos"]):
        raise ValueError("Mismatched forced positions")
    p = teacher["pages"].int()[ia]
    ref = decode["pages"].int()
    common = metrics(decode, p)
    lt = len(decode["keys"])
    sums = {key: float(x.mean()) for key, x in common.items()}
    sums.update(
        h=float(cosine(teacher["h"][ia], decode["h"])),
        q=float(cosine(teacher["q"][ia].view(FP8), decode["q"].view(FP8))),
        k=float(cosine(teacher["keys"][:lt].view(FP8), decode["keys"].view(FP8))),
    )
    start = (int(decode["pos"][0]) - 1) // 4
    sums["new_pages"] = lt - start
    sums["k_decode"] = float(cosine(teacher["keys"][start:lt].view(FP8),
                                    decode["keys"][start:].view(FP8))) if lt > start else None
    # Total variation on union of all 512 pages, with a separate tail bucket.
    a, b = teacher["mass"][ia].float(), decode["mass"].float()
    ordered, ix = p.sort(dim=1)
    i = torch.searchsorted(ordered, ref.contiguous()).clamp_max(511)
    common_mass = torch.minimum(a.gather(1, ix.gather(1, i)), b)
    kept = (common_mass * (ordered.gather(1, i) == ref)).sum(1)
    tail = 1 - torch.maximum(a.sum(1), b.sum(1))
    sums["mass_overlap"] = float((kept + tail).mean())
    return sums


def main(args):
    torch.set_num_threads(2)
    for record in sorted(args.decode.glob("*/record.json")):
        r = json.loads(record.read_text())
        teacher = args.prefill / r["name"]
        stored = json.loads((teacher / "record.json").read_text())
        if r["split"] != "dev" or stored != dict(r, sampled=stored["sampled"]):
            raise ValueError("Mismatched packet")
        for layer in range(3, 40, 4):
            file = f"{layer}.safetensors"
            a, b = (load_file(where / file) for where in (teacher, record.parent))
            data = dict(name=r["name"], layer=layer, start=int(b["pos"][0]),
                        end=int(b["pos"][-1]), count=len(b["pos"]), **compare(a, b))
            print(json.dumps(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prefill", type=Path, required=True)
    p.add_argument("--decode", type=Path, required=True)
    main(p.parse_args())
