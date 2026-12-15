"""Build candidate packets. Only the audited manifest is passed to the teacher."""

import argparse
from collections import Counter
from itertools import chain
from hashlib import file_digest, sha256
from importlib import import_module
import json
from pathlib import Path
import random
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from jsonschema import Draft202012Validator
from transformers import AutoTokenizer


FILES = json.loads(Path(__file__).with_name("datasets.json").read_text())
REJECTED = json.loads(Path(__file__).with_name("review_exclusions.json").read_text())
MAX_LEN = 1_048_064
SPLITS = ("test", "dev", "train")
TASKS = ("chat", "reason", "swe", "gov", "zh", "qa", "book", "search")


def digest(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return sha256(" ".join(text.split()).encode()).hexdigest()


def read(folder, name):
    suffix = FILES[name]["url"].split(".")[-1]
    path = folder / f"{name}.{suffix}"
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != FILES[name]["sha256"]:
            raise ValueError(f"Unexpected source: {path}")
    return path


def records(folder, name, columns=None):
    path = read(folder, name)
    if path.suffix == ".jsonl":
        with path.open() as f:
            for i, line in enumerate(f):
                yield f"{name}/{i}", json.loads(line)
        return
    n = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=columns):
        for row in batch.to_pylist():
            yield f"{name}/{n}", row
            n += 1


def answer(question, reply, reasoning=None):
    return [dict(role="user", content=question),
            dict(role="assistant", content=reply, reasoning_content=reasoning)]


def conversations(row, task):
    if task == "search":
        from search_trace import conversation
        return conversation(row)
    if task == "chat":
        messages = row["messages"]
        if len(messages) < 4 or len(messages) % 2:
            return
        if any(m["role"] != ("user", "assistant")[i % 2] or not m["content"].strip()
               for i, m in enumerate(messages)):
            return
        for m in messages[1::2]:
            text = m["content"].rstrip()
            if text.count("```") % 2 or re.search(r"(?i)\b(a|an|the|of|in|with|to|and|or|for|by|their)$", text):
                return
            # Many source replies end abruptly at a generation limit.
            if len(text) >= 1800 and re.search(r"[a-zA-Z0-9,:;-]$", text):
                return
        if sum(len(m["content"]) for m in messages) < 7200:
            return
        return messages, None, "off", row["messages"][0]["content"]
    if task == "reason":
        if re.search(r"(?i)https?://|\\boxed\s*\{|\b(?:answer|solution)\s*[:.]\s*\S|"
                     r"\b(?:diagram|figure|pictured|shaded|drawing|image|illustration)\b|"
                     r"\b(?:shown|depicted) (?:in|below|above)|\\includegraphics", row["problem"]):
            return
        # Only a complete, machine-verified solution. Never expose the reference solution.
        for solution, complete, ok in zip(row["generations"], row["is_reasoning_complete"],
                                           row["correctness_math_verify"], strict=True):
            if complete and ok:
                m = re.fullmatch(r"\s*<think>(.+?)</think>\s*(.+)", solution, re.S)
                if m and r"\boxed" in m[2]:
                    question = re.sub(r"^\s*(?:#\s*)?[0-9.]+[.)]\s*", "", row["problem"])
                    return answer(row["problem"], m[2], m[1]), None, "high", question
        return
    messages = row["messages"]
    if not row["resolved"] or messages[-1]["role"] != "assistant" or not messages[-1]["content"]:
        return
    # Preserve the actions and observations of a solved issue, not the reference patch.
    tools = []
    for info in map(json.loads, row["tools"]):
        if "function" in info:
            tools.append(info)
        else:
            tools.append(dict(type="function", function=dict(
                name=info["name"], description=info["description"], parameters=info["input_schema"])))
    names = {t["function"]["name"] for t in tools}
    pending = 0
    for m in messages:
        if m["role"] == "tool":
            if not pending:
                return
            pending -= 1
        else:
            if pending:
                return
            calls = m.get("tool_calls") or []
            for call in calls:
                f = call["function"]
                if f["name"] not in names or not isinstance(json.loads(f["arguments"]), dict):
                    return
            pending = len(calls)
    if pending or messages[1]["role"] != "user":
        return
    return messages, tools, "high", row["repo"]


def valid_calls(messages, tools):
    schemas = {f["name"]: Draft202012Validator(f["parameters"]) for f in
               (tool["function"] for tool in tools)}
    for message in messages:
        for call in message.get("tool_calls") or ():
            f = call["function"]
            args = f["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            if not schemas[f["name"]].is_valid(args):
                return False
    return True


def encode(tok, messages, tools=None, effort="off"):
    # The model's own segments distinguish ordinary generated text, tool calls,
    # tool responses and protocol delimiters, even for multi-turn tasks.
    encoder = import_module(type(tok).__module__).Qwen4ChatEncoder(tok)
    segments = encoder.encode(messages, tools, reasoning_effort=effort)
    tokens, spans = [], []
    for s in segments:
        begin = len(tokens)
        tokens.extend(tok.tokenize_segment(s.text, allow_special=s.allow_special))
        if s.trainable and not s.allow_special and len(tokens) > begin:
            spans.append((begin, len(tokens), s.tag))
    return tokens, spans


def sample(tokens, spans, key, split, anchors=()):
    ids = np.asarray(tokens, dtype="<i4")
    mask = np.zeros(len(ids), dtype=bool)
    for start, end, _ in spans:
        mask[start:end] = True
    idx = np.flatnonzero(mask & (ids < 248044))
    # A full top-512 needs 2,048 tokens. Keep the lag query within the same chunk.
    idx = idx[(idx >= 2304) & (idx % 4096 != 0)]
    if len(idx) < 24:
        return
    rng = np.random.default_rng(int(key[:16], 16))
    cap = 256 << np.searchsorted([6144, 24576, 98304, 196608, 393216], len(ids))
    cap = min(cap, 4096 if split == "train" else 512, max(64, len(idx) // 2), len(idx))
    # Include generation restarts after prefill or tool output. Spread remaining
    # samples over equal-sized strata of the available response positions.
    first = np.intersect1d(idx, [b for b, _, _ in spans])
    starts = rng.choice(first, min(len(first), cap // 8), replace=False)
    rest = np.setdiff1d(idx, starts, assume_unique=True)
    edges = np.linspace(0, len(rest), cap - len(starts) + 1, dtype=np.int64)
    points = rest[rng.integers(edges[:-1], edges[1:])]
    return np.union1d(np.concatenate([starts, points]), anchors).astype("<i4")


class Packets:
    def __init__(self, args):
        self.task = args.task
        self.data = args.data
        self.out = args.out
        self.tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        self.rng = random.Random(40531 + TASKS.index(args.task))
        self.stats = Counter()
        self.rows = []

    def emit(self, split, sources, tokens, spans, group=None, **meta):
        used = len(tokens)
        if not 2560 <= used <= MAX_LEN or not spans:
            return False
        # Align only AFTER the final token. No padding can influence a label.
        ids = np.asarray(tokens + [self.tok.pad_token_id] * (-used % 4), dtype="<i4")
        key = sha256(ids.tobytes()).hexdigest()
        pos = sample(ids, spans, key, split, meta.get("answer_positions", ()))
        if pos is None:
            return False
        name = f"{self.task}-{len(self.rows):05}"
        with (self.out / f"{name}.npz").open("xb") as f:
            np.savez(f, tokens=ids, pos=pos)
        self.rows.append(dict(name=name, task=self.task, split=split, sources=sources,
                              group=group, length=len(ids), unpadded=used, sha256=key,
                              positions_sha256=sha256(pos.tobytes()).hexdigest(), sampled=len(pos),
                              spans=spans, **meta))
        self.stats[split] += 1
        return True

    def native(self):
        limit = {"chat": 1600, "reason": 1650, "swe": None, "search": 420}[self.task]
        seen, by_group = set(), Counter()
        main = ["reb7", "reb5", "swe2", "swe", "reb2"] if self.task == "swe" else [self.task]
        extra = [k for k in FILES if k.startswith(("swe", "reb", "open", "cx")) and k not in main]
        parts = main + extra if self.task == "swe" else main
        for source, row in chain.from_iterable(records(self.data, name) for name in parts):
            long_trace = source.split("/")[0] not in main
            if long_trace:
                # Focus the additional shards on intact long sessions.
                if not row["resolved"] or sum(len(m["content"] or "") + len(m.get("reasoning_content") or "")
                                               + len(str(m.get("tool_calls") or "")) for m in row["messages"]) < 490000:
                    continue
            try:
                item = conversations(row, self.task)
            except json.JSONDecodeError:
                self.stats["malformed_call"] += 1
                continue
            if item is None:
                self.stats["quality_filter"] += 1
                continue
            messages, tools, effort, group = item
            group = digest(group)
            task_id = digest(row["instance_id"] if self.task == "swe" else
                             next(m["content"] for m in messages if m["role"] == "user"))
            if task_id in seen or by_group[group] >= (16 if self.task == "swe" else 1):
                self.stats["reused"] += 1
                continue
            residue = int(group[:8], 16) % 100
            split = "test" if residue < 5 else "dev" if residue < 10 else "train"
            info = {}
            if self.task == "swe":
                # Cap common language/source combinations; keep very long traces.
                size = sum(len(m["content"] or "") for m in messages)
                lang = row["language"]
                if (not long_trace and size < 580000 and
                        (self.stats["lang:" + lang] >= (585 if lang == "python" else 215)
                         or self.stats["shard:" + source.split("/")[0]] >= 480)):
                    continue
                info = {"language": lang}
            if tools and not valid_calls(messages, tools):
                self.stats["invalid_arguments"] += 1
                continue
            ids, spans = encode(self.tok, messages, tools, effort)
            if long_trace and sum(max(0, e - max(b, 262144)) for b, e, _ in spans) < 128:
                continue
            if self.emit(split, [source], ids, spans, group=group, **info):
                if self.task == "swe":
                    self.stats["lang:" + lang] += 1
                    self.stats["shard:" + source.split("/")[0]] += 1
                seen.add(task_id)
                by_group[group] += 1
            else:
                self.stats["length_filter"] += 1
            if self.task != "swe" and self.stats["train"] >= limit:
                break

    def build(self):
        self.out.mkdir(parents=True, exist_ok=True)
        if self.task in ("chat", "reason", "swe", "search"):
            self.native()
        else:
            from documents import build
            build(self)
        dest = self.out / (self.task + ".jsonl")
        with dest.open("x") as f:
            for row in self.rows:
                print(json.dumps(row, separators=(",", ":")), file=f)
        print(self.task, dict(self.stats), sum(r["length"] for r in self.rows),
              sum(r["sampled"] for r in self.rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    Packets(p.parse_args()).build()
