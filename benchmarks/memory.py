"""Measure the N-gram table and process memory outside the matrix timer."""

import json
import os
from pathlib import Path

import torch

import bench_fullcard_sglang as bench


def snapshot(ctrl):
    weight = ctrl.layers[1].ple.ple_embedding.ngram_embedding.weight
    if not (weight.is_meta or weight.is_pinned()):
        raise ValueError("Unexpected N-gram allocation")
    fields = {line.split(":")[0]: int(line.split()[1]) * 1024
              for line in Path("/proc/self/status").read_text().splitlines()
              if line.startswith(("VmRSS:", "VmHWM:"))}
    return dict(table_bytes=weight.nbytes, on_ssd=weight.is_meta,
                pinned_active=torch.cuda.memory.host_memory_stats()["active_bytes.current"], **fields)


if __name__ == "__main__":
    sweep = bench.merge_and_decode_sweep

    def measured(runner, ctrl, *args, **kwargs):
        before = snapshot(ctrl)
        cells = sweep(runner, ctrl, *args, **kwargs)
        with Path(os.environ["MFLASHKV_OUT_JSON"]).with_suffix(".memory.jsonl").open("a") as f:
            print(json.dumps(dict(before=before, after=snapshot(ctrl))), file=f)
        return cells

    bench.merge_and_decode_sweep = measured
    bench.main()
