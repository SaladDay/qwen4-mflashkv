"""Offline row-wise FP8 projections for the single-GPU Qwen4 text benchmark."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from safetensors import safe_open
from safetensors.torch import save_file
import torch


def projections():
    # Source rows must follow SGLang's TP=1 concatenation order.
    for i in range(40):
        dst = f"model.layers.{i}."
        src = f"model.language_model.layers.{i}."
        if i % 4 == 3:
            yield dst + "o_proj", [src + "self_attn.o_proj.weight"]
        else:
            dst += "linear_attn."
            src += "linear_attn."
            yield dst + "in_proj_qkvz", [src + "in_proj_qkv.weight", src + "in_proj_z.weight"]
            yield dst + "out_proj", [src + "out_proj.weight"]
    yield "lm_head", ["lm_head.weight"]


def digest(w):
    return sha256(w.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def export(model, output):
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]

    def read(key):
        with safe_open(model / index[key], framework="pt") as f:
            return f.get_tensor(key)

    tensors, hashes = {}, {}
    for name, keys in projections():
        w = torch.cat([read(k) for k in keys])
        if w.dtype != torch.bfloat16 or w.ndim != 2:
            raise ValueError(f"Expected a BF16 matrix for {name}")
        scale = w.abs().amax(1, keepdim=True).float().clamp_min_(1e-12).div_(448)
        if not torch.isfinite(scale).all():
            raise ValueError(f"Non-finite projection in {name}")
        hashes[name] = digest(w)
        tensors[name] = (w.float() / scale).clamp_(-448, 448).to(torch.float8_e4m3fn)
        tensors[name + ".scale"] = scale
    if output.exists():
        raise FileExistsError(output)
    save_file(tensors, output, metadata=hashes)


class RowFP8:
    @staticmethod
    def apply(layer, x, bias=None):
        from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

        return apply_fp8_linear(x, layer.weight.t(), layer.weight_scale, bias=bias)


@torch.no_grad()
def install(model, path):
    """Replace weights before memory pool sizing and CUDA graph capture."""
    with safe_open(path, framework="pt") as f:
        hashes = f.metadata()
        for name, _ in projections():
            layer = model.get_submodule(name)
            w = layer.weight
            if w.dtype != torch.bfloat16 or not hashes or hashes.get(name) != digest(w):
                raise ValueError(f"Wrong checkpoint or packing for {name}")
            q, scale = f.get_tensor(name), f.get_tensor(name + ".scale")
            if (q.dtype != torch.float8_e4m3fn or q.shape != w.shape
                    or scale.dtype != torch.float32 or scale.shape != (w.shape[0], 1)):
                raise ValueError(f"Invalid FP8 projection for {name}")
            if name.endswith(".in_proj_qkvz"):
                # The small BF16 gates share the QKVZ storage. Keep just their rows
                # and release the packed BF16 path that bypasses the new weights.
                gdn = model.get_submodule(name.rsplit(".", 1)[0])
                fused = gdn._fused_in_proj_weight
                ba = gdn.in_proj_ba.weight
                if (fused is None or fused.data_ptr() != w.data_ptr()
                        or ba.data_ptr() != fused[w.shape[0]:].data_ptr()):
                    raise ValueError(f"Unexpected GDN packing for {name}")
                ba.data = ba.detach().clone()
                gdn._fused_in_proj_weight = None
                del fused
            layer.weight = torch.nn.Parameter(q.to(w.device), requires_grad=False)
            layer.register_buffer("weight_scale", scale.to(w.device))
            layer.quant_method = RowFP8()


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
