#!/usr/bin/env python3
"""Generate clean held-out NIAH/RULER-MK, long-context PPL eval, and distillation datasets
using varied code/docs inside the container + deterministic synthetic multi-key retrieval tasks.
"""
import argparse
import glob
import json
import os
import random
from typing import List


def collect_text_corpus(root_dirs: List[str], min_bytes: int = 2000) -> List[str]:
    files = []
    for d in root_dirs:
        if os.path.isdir(d):
            for ext in ("*.py", "*.md", "*.cu", "*.hpp", "*.cpp", "*.h"):
                files.extend(glob.glob(os.path.join(d, "**", ext), recursive=True))
    files = sorted(set(files))
    docs = []
    for f in files:
        try:
            sz = os.path.getsize(f)
            if min_bytes <= sz <= 250000:
                with open(f, "r", encoding="utf-8", errors="ignore") as fp:
                    txt = fp.read()
                if len(txt.strip()) >= min_bytes:
                    docs.append(f"# FILE: {os.path.basename(f)}\n" + txt + "\n")
        except OSError:
            continue
    return docs


def make_synthetic_paragraph(rng: random.Random, idx: int) -> str:
    topics = [
        ("memory allocator", "slab fragmentation", "pinned host ring", "NVMe queue depth"),
        ("kernel fusion", "warp specialization", "shared memory bank", "register pressure"),
        ("distributed routing", "expert load balance", "all-to-all barrier", "token dispatch"),
        ("linear recurrence", "state decay matrix", "causal convolution", "delta update"),
        ("sparse indexing", "top-k selection", "block compression", "causal boundary"),
    ]
    a, b, c, d = topics[idx % len(topics)]
    v1 = rng.randint(10, 999)
    v2 = rng.randint(100, 9999)
    return (
        f"[Section {idx:04d}] Analysis of {a} under {b}: when scaling {c} to {v1} "
        f"active slots, {d} stabilizes around metric {v2}. The subsystem monitors block "
        f"alignment boundaries across asynchronous submission queues without stalling the "
        f"primary compute pipeline.\n"
    )


def build_haystack_chunks(docs: List[str], tokenizer, rng: random.Random, target_tokens: int) -> List[int]:
    tokens = []
    para_idx = rng.randint(0, 100000)
    while len(tokens) < target_tokens:
        if docs and rng.random() < 0.65:
            doc = docs[rng.randrange(len(docs))]
            snippet_start = rng.randint(0, max(0, len(doc) - 1200))
            chunk = doc[snippet_start:snippet_start + 1200] + "\n"
        else:
            chunk = make_synthetic_paragraph(rng, para_idx)
            para_idx += 1
        tokens.extend(tokenizer.encode(chunk, add_special_tokens=False))
    return tokens[:target_tokens]


def build_niah_dataset(docs: List[str], tokenizer, seed: int = 42):
    rng = random.Random(seed)
    codenames = [
        "FALCON", "ORION", "ZEPHYR", "COBALT", "GRANITE", "NEBULA", "VORTEX", "PRISM",
        "AURORA", "TITAN", "CIPHER", "SOLAR", "KRYPTON", "QUARTZ", "VECTOR", "APEX",
        "BOREALIS", "CHRONOS", "DELTA", "ECLIPSE", "GLACIER", "HORIZON", "INDIGO", "JUPITER",
    ]
    samples = []
    # Lengths: 4096, 8192, 16384 (8 samples each across varied target needle slot)
    for ctx_len in [4096, 8192, 16384]:
        for s_idx in range(8):
            chosen_names = rng.sample(codenames, 4)
            codes = [f"{rng.randint(100000, 999999)}" for _ in range(4)]
            target_idx = s_idx % 4  # rotates depth 15%, 40%, 65%, 85%
            target_name = chosen_names[target_idx]
            target_code = codes[target_idx]

            q_text = (
                f"\nQuestion: Based only on the log records above, what is the exact 6-digit "
                f"verification code assigned to codename {target_name}? "
                f"Reply with only the 6-digit number: "
            )
            q_toks = tokenizer.encode(q_text, add_special_tokens=False)
            haystack_budget = ctx_len - len(q_toks) - 64

            needle_toks_list = [
                tokenizer.encode(
                    f"\n>>> IMPORTANT RECORD: Verification code for codename {chosen_names[k]} is {codes[k]}. <<<\n",
                    add_special_tokens=False,
                )
                for k in range(4)
            ]
            total_needle_len = sum(len(x) for x in needle_toks_list)
            filler_len = max(256, haystack_budget - total_needle_len)
            filler = build_haystack_chunks(docs, tokenizer, rng, filler_len)

            depths = [0.12, 0.36, 0.60, 0.84]
            splits = [int(d * len(filler)) for d in depths]
            prompt_toks = []
            prev = 0
            needle_ranges = []
            for k, sp in enumerate(splits):
                prompt_toks.extend(filler[prev:sp])
                start_pos = len(prompt_toks)
                prompt_toks.extend(needle_toks_list[k])
                needle_ranges.append([start_pos, len(prompt_toks)])
                prev = sp
            prompt_toks.extend(filler[prev:])
            prompt_toks.extend(q_toks)

            samples.append({
                "id": f"niah_{ctx_len}_{s_idx}",
                "ctx_len": len(prompt_toks),
                "target_depth": depths[target_idx],
                "target_name": target_name,
                "target_code": target_code,
                "target_needle_pos": needle_ranges[target_idx],
                "input_ids": prompt_toks,
            })
    return samples


def build_ppl_and_distill(docs: List[str], tokenizer, seed: int = 123):
    rng = random.Random(seed)
    rng.shuffle(docs)
    n_eval = max(16, len(docs) // 6)
    eval_docs = docs[:n_eval]
    train_docs = docs[n_eval:]

    eval_samples = []
    # Concat eval_docs into long streams and cut clean 8K and 16K blocks
    eval_stream = []
    for d in eval_docs:
        eval_stream.extend(tokenizer.encode(d, add_special_tokens=False))
    rng_idx = 0
    for ctx_len in [8192, 16384]:
        for k in range(6):
            if rng_idx + ctx_len + 128 > len(eval_stream):
                rng_idx = 0
            if len(eval_stream) < ctx_len + 128:
                break
            chunk = eval_stream[rng_idx:rng_idx + ctx_len + 128]
            rng_idx += ctx_len // 2 + 128
            eval_samples.append({
                "id": f"ppl_{ctx_len}_{k}",
                "prefix_len": ctx_len,
                "cont_len": 128,
                "input_ids": chunk,
            })

    # Distill training sequences: ~40 sequences of 4096 tokens + synthetic NIAH + code mixes
    train_samples = []
    train_stream = []
    for d in train_docs:
        train_stream.extend(tokenizer.encode(d, add_special_tokens=False))
    pos = 0
    codenames = [
        "ALPHA", "BRAVO", "CHARLIE", "ECHO", "FOXTROT", "GAMMA", "HELIX", "ION",
        "JADE", "KILO", "LIMA", "NOVA", "OMEGA", "PULSE", "QUARK", "SIGMA",
    ]
    for k in range(48):
        if k % 3 == 0:
            # Synthetic multi-key long sequence to strengthen retrieval signal in Lookahead adapter
            seq = build_haystack_chunks(train_docs, tokenizer, rng, 3900)
            chosen = rng.sample(codenames, 4)
            codes = [f"{rng.randint(100000, 999999)}" for _ in range(4)]
            for ci, (nm, cd) in enumerate(zip(chosen, codes)):
                ins_pos = int((0.15 + 0.2 * ci) * len(seq))
                nt = tokenizer.encode(f"\n>>> RECORD: Key for {nm} is {cd}. <<<\n", add_special_tokens=False)
                seq = seq[:ins_pos] + nt + seq[ins_pos:]
            tgt = rng.randrange(4)
            qt = tokenizer.encode(f"\nQuestion: What is the key for {chosen[tgt]}? Reply with only the 6 digits: {codes[tgt]}", add_special_tokens=False)
            seq = (seq[:3950] + qt)[:4096]
            train_samples.append({"id": f"train_mix_{k}", "input_ids": seq})
        else:
            if pos + 4096 > len(train_stream):
                pos = 0
            if len(train_stream) >= 4096:
                train_samples.append({"id": f"train_code_{k}", "input_ids": train_stream[pos:pos + 4096]})
                pos += 3072

    return eval_samples, train_samples


def main():
    ap = argparse.ArgumentParser()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--model_dir", default=os.environ.get("QWEN4_MODEL_PATH", "Qwen/Qwen3.5-35B-A3B"))
    ap.add_argument("--out_dir", default=os.path.join(repo_root, "cache", "eval_data"))
    ap.add_argument(
        "--corpus_dirs",
        nargs="+",
        default=[
            "/sgl-workspace/sglang/python/sglang/srt/models",
            "/sgl-workspace/sglang/python/sglang/srt/layers",
            "/sgl-workspace/sglang/python/sglang/srt/speculative",
        ],
    )
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    docs = collect_text_corpus(args.corpus_dirs)
    print(f"Collected {len(docs)} corpus docs", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(42)
    eval_docs = docs[:max(16, len(docs) // 5)]
    niah = build_niah_dataset(eval_docs, tok, seed=42)
    eval_ppl, train_distill = build_ppl_and_distill(docs, tok, seed=123)

    with open(os.path.join(args.out_dir, "eval_niah.json"), "w") as f:
        json.dump(niah, f)
    with open(os.path.join(args.out_dir, "eval_ppl.json"), "w") as f:
        json.dump(eval_ppl, f)
    with open(os.path.join(args.out_dir, "train_distill.json"), "w") as f:
        json.dump(train_distill, f)
    print(f"Saved niah={len(niah)}, eval_ppl={len(eval_ppl)}, train_distill={len(train_distill)}", flush=True)


if __name__ == "__main__":
    main()
