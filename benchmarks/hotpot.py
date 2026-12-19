"""Offline generation check on withheld HotpotQA validation articles, not the official task."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import string

import numpy as np
from transformers import AutoTokenizer

from prompt_batch import chat_frame, load_batch, sha
from prepare import records


def sources(data, count=256):
    rows, articles, conflicts = [], {}, set()
    for _, row in records(data, "qa-val"):
        c = row["context"]
        docs = dict(zip(c["title"], c["sentences"], strict=True))
        for t, sentences in docs.items():
            text = f"[{t}]\n" + " ".join(s.strip() for s in sentences) + "\n\n"
            if articles.setdefault(t, text) != text:
                conflicts.add(t)
        facts = row["supporting_facts"]
        pairs = list(zip(facts["title"], facts["sent_id"], strict=True))
        if len(set(facts["title"])) >= 2 and all(
                t in docs and 0 <= j < len(docs[t]) and docs[t][j].strip() for t, j in pairs):
            rows.append(row)
    for t in conflicts:
        del articles[t]
    rng = random.Random(839)
    rng.shuffle(rows)
    used, selected = set(), []
    for row in rows:
        titles = set(row["supporting_facts"]["title"])
        if not used & titles and titles <= articles.keys():
            used.update(titles)
            selected.append(row)
            if len(selected) == count:
                break
    if len(selected) != count:
        raise ValueError("Insufficient distinct evidence")
    return articles, selected, used


def prepare(tok, data, output, extra=False):
    # Reserve the original 256 questions, including their supporting titles.
    articles, selected, used = sources(data, 1280 if extra else 256)
    if extra:
        selected = selected[256:]
    tokens = {t: tok.tokenize_segment(s) for t, s in articles.items()}
    batches = [(128, 32768)] if extra else [(32, 262144), (8, 1048064)]
    for bs, n in batches:
        rng = random.Random(457)
        distractors = [t for t in articles if t not in used]
        rng.shuffle(distractors)
        prompts, info = [], []
        for i in range(bs):
            questions = selected[8*i:8*i+8]
            titles = sorted({t for q in questions for t in q["supporting_facts"]["title"]})
            ask = "\n".join(f"{j}. {q['question']}" for j, q in enumerate(questions, 1))
            task = ("Use the articles above to answer the following questions. Return exactly "
                    "eight lines, numbered 1. to 8. Give only a short answer on each line. "
                    "Do not explain your answers.\n" + ask)
            head, tail = chat_frame(tok, "", "\n\n" + task)
            budget = n - len(head) - len(tail)
            remaining = budget - sum(len(tokens[t]) for t in titles)
            if remaining <= 0:
                raise ValueError("Evidence exceeds the packet budget")
            # Reserve the last, potentially truncated article for a distractor.
            while remaining > 0:
                t = distractors.pop()
                remaining -= len(tokens[t])
                if remaining > 0:
                    titles.append(t)
            rng.shuffle(titles)
            body = [x for title in titles + [t] for x in tokens[title]]
            prompt = np.asarray(head + body[:budget] + tail, dtype="<i4")
            prompts.append(prompt)
            info.append(dict(doc_id=i, questions=[q["id"] for q in questions],
                             articles=len(titles)+1, sha256=sha(prompt.tobytes())))
        output.mkdir(exist_ok=True)
        with (output / f"{n}.npy").open("xb") as f:
            np.save(f, np.stack(prompts))
        with (output / f"{n}.json").open("x") as f:
            json.dump(info, f)
        load_batch(output, bs, n)
        print(n, bs, sum(r["articles"] for r in info), sha(np.stack(prompts).tobytes()))


def normalize(s):
    clean = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", clean).split()


def compare(pred, gold):
    a, b = normalize(pred), normalize(gold)
    if not a:
        return 0, 0.
    special = [["yes"], ["no"], ["noanswer"]]
    if a != b and (a in special or b in special):
        return 0, 0.
    matches = sum((Counter(a) & Counter(b)).values())
    return int(a == b), 2 * matches / (len(a) + len(b))


def score(tok, data, result):
    answers = {r["id"]: r["answer"] for _, r in records(data, "qa-val")}
    with result.open() as f:
        run = json.load(f)
    if not run["complete"]:
        raise ValueError("Incomplete generation")
    scores = []
    for cell in run["cells"]:
        for row in cell["rows"]:
            ids = row["output_ids"]
            if sha(np.asarray(ids, dtype="<i4").tobytes()) != row["output_sha256"]:
                raise ValueError("Output mismatch")
            text = tok.decode(ids[:row["stop"]], skip_special_tokens=True)
            lines = re.findall(r"(?m)^[ \t]*([1-8])[.):][ \t]*(.+)$", text)
            for i, key in enumerate(row["questions"], 1):
                found = [s for j, s in lines if int(j) == i]
                answer = found[0] if len(found) == 1 else ""
                em, f1 = compare(answer, answers[key])
                scores.append(dict(id=key, row=row["doc_id"], parsed=bool(answer), em=em, f1=f1))
    if len({x["id"] for x in scores}) != len(scores):
        raise ValueError("Repeated question")
    with result.with_suffix(".scores.json").open("x") as f:
        json.dump(scores, f)
    print(len(scores), {k: np.mean([r[k] for r in scores]).item() for k in ("parsed", "em", "f1")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/model")
    p.add_argument("--data", type=Path, required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--out-32k", type=Path, help="Pack the next 1,024 questions into 128 new requests")
    action.add_argument("--score", type=Path)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if args.score:
        score(tokenizer, args.data, args.score)
    else:
        prepare(tokenizer, args.data, args.out or args.out_32k, extra=args.out_32k is not None)
