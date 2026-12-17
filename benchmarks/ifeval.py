"""Check short instruction following without SSD access. Keep raw responses private."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random


def run(a, cases):
    import torch
    import bench_fullcard_sglang as bench
    from text_generation import generate

    a.mode, a.matrix, a.host_input = "hbm", True, True
    a.early_index, a.ssd_ngram = None, False
    width, cap = 32, 2048
    shapes = [1, len(cases) % width, width]
    digest = bench.adaptation_hash(a.adaptation)
    with torch.inference_mode(), a.responses.open("x") as out:
        runner, tok, *_ = bench.load_runner(a, 0.93, None, width, 4096, shapes)
        for start in range(0, len(cases), width):
            chunk = cases[start : start + width]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": case["prompt"]}],
                    tokenize=True,
                    add_generation_prompt=True,
                    reasoning_effort="off",
                    return_dict=False,
                )
                for case in chunk
            ]
            longest = max(map(len, prompts))
            if longest + cap > 4096 or len(chunk) * (longest + cap) > runner.torch_runner.max_total_num_tokens:
                raise ValueError("Prompt exceeds the context or KV pool")
            ids, batch, *_ = bench.prefill_batch(runner, None, prompts, len(chunk), longest, 2048, cap)
            tokens = torch.stack(generate(runner, batch, ids, cap), 1).tolist()
            for case, seq in zip(chunk, tokens, strict=True):
                end = next((i for i, t in enumerate(seq) if t in (248044, 248046)), len(seq))
                record = dict(
                    key=case["key"],
                    checkpoint=digest,
                    fp8=bool(a.fp8_linear),
                    tokens=end,
                    response=tok.decode(seq[:end], skip_special_tokens=True),
                )
                print(json.dumps(record), file=out)
            out.flush()
            print("COMPLETED", start + len(chunk), flush=True)


def score(a, cases):
    import langdetect
    from instruction_following_eval import evaluation_lib as ev

    langdetect.DetectorFactory.seed = 0
    random.seed(0)
    rows = list(map(json.loads, a.responses.read_text().splitlines()))
    if [r["key"] for r in rows] != [r["key"] for r in cases] or len(
        {(r["checkpoint"], r["fp8"]) for r in rows}
    ) != 1:
        raise ValueError("Expected one complete model run in the original order")
    checks = (ev.test_instruction_following_strict, ev.test_instruction_following_loose)
    with a.scores.open("x") as out:
        for row, example in zip(rows, ev.read_prompt_list(a.data), strict=True):
            response = row.pop("response")
            row["sha256"] = sha256(response.encode()).hexdigest()
            for check, key in zip(checks, ("strict", "loose")):
                result = check(example, {example.prompt: response})
                row[key] = result.follow_instruction_list
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("responses", type=Path)
    p.add_argument("--scores", type=Path, help="Score an existing response file with the Google verifier")
    p.add_argument("--adaptation")
    p.add_argument("--fp8-linear")
    args = p.parse_args()
    data = args.data.read_bytes()
    if sha256(data).hexdigest() != "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49":
        p.error("Use the pinned IFEval data")
    (score if args.scores else run)(args, list(map(json.loads, data.splitlines())))
