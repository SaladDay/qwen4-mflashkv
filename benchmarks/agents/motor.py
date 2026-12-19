"""Single-worker greedy completion with the quality-test page store."""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import torch
from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.qwen4_detector import Qwen4Detector
from sglang.srt.parser.reasoning_parser import ReasoningParser
import bench_fullcard_sglang as bench
from fluency import repetition
from scores import ARMS
from text_generation import load, generate


def reply(**fields):
    print("\n@q4 " + json.dumps(fields), flush=True)


def parse_reply(raw, tools):
    thought, answer = ReasoningParser(model_type="qwen4", force_reasoning=True).parse_non_stream(raw)
    message = dict(role="assistant", content=answer or "", reasoning_content=thought or "")
    if not tools:
        return message, False
    # Use the serving parser with the declared schema, including typed booleans.
    detector = Qwen4Detector()
    parsed = detector.detect_and_parse(message["content"], [Tool(type="function", function=t) for t in tools])
    message["content"] = parsed.normal_text
    message["tool_calls"] = [dict(name=c.name, arguments=json.loads(c.parameters)) for c in parsed.calls]
    return message, detector.parse_error is not None or "</think>" not in raw


@torch.inference_mode()
def serve(arm, shared_reads):
    if arm not in ARMS or not hasattr(bench.load_mflash_cg_lib(), "mflash_cg_test_pages"):
        raise ValueError("Use the quality-test build and a supported arm")
    early = arm != "original"
    if arm == "native":
        os.environ["MFLASHKV_ADAPTER_PATH"] = "native:residual"
    adaptation = None if arm in ("native", "original") else f"/work/{arm}.safetensors"
    args = SimpleNamespace(
        batch=1, context=131072, chunk=8192, max_new=6144, fraction=.94,
        fp8_linear="/work/linear.safetensors", early_index=None, hbm_slots=26214,
        mode="offload_m3_v2" if early else "offload_m0_v2",
        adaptation=adaptation, bonus=.15 if early else 0., shared_reads=shared_reads,
    )
    runner, tokenizer, ctrl = load(args, 1, [1])
    try:
        reply(ready=arm)
        for line in sys.stdin:
            request = json.loads(line)
            messages = [{k: v for k, v in m.items() if k in ("role", "content", "reasoning_content", "tool_calls")}
                        for m in request["messages"]]
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                return_dict=False, enable_thinking=True, tools=request.get("tools"))
            if len(ids) > args.context:
                reply(overflow=len(ids))
                continue
            limit = min(request.get("max_tokens", args.max_new), args.max_new)
            first, batch, *_ = bench.prefill_batch(runner, ctrl, [ids], 1, len(ids), args.chunk, limit)
            ctrl.reset_stats()
            tokens = torch.cat(generate(runner, batch, first, limit)).tolist()
            stats = ctrl.get_stats()
            if stats["timeout_flag"]:
                raise RuntimeError("Page store timeout")
            finished = tokens[-1] in (248044, 248046)
            body = tokens[:-1] if finished else tokens
            message, invalid = parse_reply(tokenizer.decode(body), request.get("tools"))
            reply(message=message, format_error=invalid, finish="stop" if finished else "length",
                  prompt=len(ids), completion=len(tokens),
                  lookups=stats["lookups"], misses=stats["misses"], **repetition(tokens))
    finally:
        ctrl.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--shared-reads", action="store_true")
    opts = parser.parse_args()
    serve(opts.arm, opts.shared_reads)
