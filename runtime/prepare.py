"""Create the tested SM120 overrides inside the pinned, unmodified SGLang image."""

import hashlib
import json
from pathlib import Path

out = Path("/overrides")
cfg = json.loads(Path("/model/config.json").read_text())
if cfg["model_type"] != "qwen4_moe":
    raise ValueError("Expected the original Qwen4Moe checkpoint")
cfg.update(model_type="qwen4_exp", architectures=["Qwen4ExpForConditionalGeneration"])
cfg["text_config"].update(model_type="qwen4_exp_text", source_model_type="qwen4_moe")
cfg["vision_config"]["model_type"] = "qwen4_exp"
(out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def override(path, *changes):
    src = Path("/sgl-workspace/sglang/python/sglang", path)
    text = src.read_text()
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Unexpected image source in {path}")
        text = text.replace(before, after)
    (out / src.name).write_text(text)


# The agent evaluation image already enables SM120. Pin its unmodified override.
qwen = "srt/arg_groups/model_overrides/qwen4_exp.py"
digest = hashlib.sha256((Path("/sgl-workspace/sglang/python/sglang") / qwen).read_bytes()).hexdigest()
if digest == "8680cc5a4f37472a8750411960d17e03bc228952dab8172055c88624c4a7baac":
    override(qwen)
else:
    override(qwen,
             ("platform.is_sm90 or platform.is_sm100)", "platform.is_sm90 or platform.is_sm100 or platform.is_sm120)"),
             ("CUDA SM90/SM100 GPU", "CUDA SM90/SM100/SM120 GPU"))
override("kernels/ops/gemm/hc_mix.py",
         ("num_ctas = current_arch().num_sms\n", "num_ctas = current_arch().num_sms - 1\n"))
override("kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh",
         ("int blocks = sms * exec_cfg.blocks_per_sm;", "int blocks = (sms - 1) * exec_cfg.blocks_per_sm;"))
