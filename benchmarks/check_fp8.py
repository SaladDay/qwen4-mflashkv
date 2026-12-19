"""Compare SGLang's per-device FP8 dispatch with the default on all 71 projections."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from sglang.srt.layers.quantization import fp8_utils as fp8


@torch.inference_mode()
def check(path):
    torch.manual_seed(5090)
    assert torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5090"
    shapes = {(2048, 4096): 40, (12288, 2048): 30, (248320, 2048): 1}
    groups = defaultdict(list)
    with safe_open(path, framework="pt", device=0) as f:
        for key in sorted(f.keys()):
            if not key.endswith(".scale"):
                groups[tuple(f.get_slice(key).get_shape())].append(key)
        assert {k: len(v) for k, v in groups.items()} == shapes
        print("n,k,m,matrices,elements,differences,relative_l2,max_abs,configured")
        for (n, k), keys in groups.items():
            # Include the two dispatch boundaries and a typical prefill size.
            threshold = 32 if n == 248320 else 128
            for m in (1, 4, 8, 12, 16, 32, 33, 48, 56, 64, 96, 128, 129, 256):
                tuned = fp8.get_w8a8_channelwise_fp8_config(N=n, K=k, M=m) is not None
                assert tuned == (m <= threshold), (n, k, m, tuned)
                diffs, energy, error, peak = 0, 0., 0., 0.
                for key in keys:
                    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    w = f.get_tensor(key).T
                    scale = f.get_tensor(key + ".scale")
                    with patch.object(fp8, "get_w8a8_channelwise_fp8_config", return_value=None):
                        ref = fp8.apply_fp8_linear(x, w, scale)
                    out = fp8.apply_fp8_linear(x, w, scale)
                    assert out.dtype == ref.dtype == torch.bfloat16
                    assert out.shape == ref.shape == (m, n)
                    delta = out.float() - ref.float()
                    error += float(delta.square().sum())
                    energy += float(ref.float().square().sum())
                    peak = max(peak, float(delta.abs().amax()))
                    diffs += int(torch.count_nonzero(delta))
                rel = (error / energy) ** 0.5
                print(n, k, m, len(keys), n * m * len(keys), diffs, rel, peak, int(tuned), sep=",", flush=True)
                assert rel < 1e-3 and (tuned or diffs == 0)


@torch.inference_mode()
def profile(path):
    """Capture just the two projections, with no KV engine or storage access."""
    with safe_open(path, framework="pt", device=0) as f:
        keys = f.keys()
        key = next(k for k in keys if f.get_slice(k).get_shape() == [2048, 4096])
        weight = f.get_tensor(key).T
        scale = f.get_tensor(key + ".scale")

    def pair(q, xs, config):
        base = fp8.fp8_scaled_mm(q, weight, xs, scale, out_dtype=torch.bfloat16, bias=None)
        tuned = fp8.triton_scaled_mm(
            q, weight, xs, scale, torch.bfloat16, block_size_m=config["BLOCK_SIZE_M"],
            block_size_n=config["BLOCK_SIZE_N"], block_size_k=config["BLOCK_SIZE_K"],
            num_warps=config["num_warps"], num_stages=config["num_stages"], use_heuristic=False,
        )
        return base, tuned

    for m in (1, 32):
        torch.manual_seed(193)
        x = torch.randn((m, 4096), device="cuda", dtype=torch.bfloat16)
        q, xs = fp8.sglang_per_token_quant_fp8(x)
        config = fp8.get_w8a8_channelwise_fp8_config(N=2048, K=4096, M=m)
        if config is None:
            raise ValueError("Enable the tuned FP8 configurations for RTX 5090")

        warm = pair(q, xs, config)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        measured = pair(q, xs, config)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        assert all(torch.equal(a, b) for a, b in zip(warm, measured))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("projections", type=Path)
    parser.add_argument("--profile", action="store_true", help="Run the short Nsight Compute probe")
    args = parser.parse_args()
    (profile if args.profile else check)(args.projections)
