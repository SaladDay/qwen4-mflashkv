"""Natural continuations and multi-source tasks with intact evidence and held-out answers."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import chain
import re

import numpy as np

from fingerprints import sentences, signature
from prepare import FILES, MAX_LEN, REJECTED, SPLITS, answer, digest, encode, records
from search_trace import normalize


@dataclass
class Item:
    key: str
    text: list[str]
    ask: str
    reply: str
    size: int


def grounded(text, summary, zh):
    # A coarse support screen, not a claim of factual entailment.
    pattern = r"(?=([\u3400-\u9fff]{2}))" if zh else r"[a-z]{4,}"
    words = set(re.findall(pattern, summary.casefold()))
    values = set(re.findall(r"\d{2,}", summary))
    matched = words.intersection(re.findall(pattern, text.casefold()))
    supported = values.intersection(re.findall(r"\d{2,}", text))
    return (len(matched) >= (.32 if zh else .76) * max(1, len(words))
            and len(supported) >= .5 * len(values))


def reports(p):
    seen, covered, previous = set(), set(), set()
    parts = ["gov", "gov2"] if p.task == "gov" else ["zh", "zh2", "zh3", "zh4", "zh5", "zh6"]
    if p.task == "gov":
        for part in ("gov-test", "gov-val"):
            for _, r in records(p.data, part):
                covered.update(signature(r["report"]))
                previous.update(sentences(r["report"]))
    for source, r in chain.from_iterable(records(p.data, part) for part in parts):
        if p.task == "gov":
            title, text, summary = "Report " + source.replace("/", "-"), r["report"], r["summary"]
            if len(text) < 6400 or len(summary) < 800:
                continue
        else:
            title = r["title"]
            lead, _, body = r["text"].partition("\n")
            text, summary = body.strip(), lead.strip()
            if len(text) < 3200 or len(summary) < 135 or "列表" in title or "消歧義" in title:
                continue
            if re.search(r"[（(][\s，、：；,;]*[）)]", summary) or summary[-1] not in "。！？":
                continue
            if len(re.findall(r"[\u3400-\u9fff]", summary)) < .5 * len(summary):
                continue
        key = digest(text)
        if key in seen or summary in text or "�" in text or "�" in summary:
            continue
        if not grounded(text, summary, p.task == "zh"):
            p.stats["weak_support"] += 1
            continue
        seen.add(key)
        sig = signature(text)
        if len(sig & covered) > .10 * len(sig):
            p.stats["similar_text"] += 1
            continue
        if p.task == "gov":
            lines = sentences(text)
            if sum(map(len, lines & previous)) >= .08 * max(1, sum(map(len, lines))):
                p.stats["shared_sentences"] += 1
                continue
            previous.update(lines)
        covered.update(sig)
        article = f"[{title}]\n{text.strip()}"
        size = len(p.tok.tokenize_segment(article))
        if 2304 <= size < MAX_LEN - 2048:
            yield Item(source, [article], title, summary.strip(), size)


def questions(p):
    # No article used by the HotpotQA validation set enters any training packet.
    avoid, seen = set(), set()
    for _, r in records(p.data, "qa-val", ["context", "question"]):
        avoid.update(r["context"]["title"])
        seen.add(digest(r["question"]))
    for part in ("qa", "qa2"):
        for source, r in records(p.data, part):
            facts, c = r["supporting_facts"], r["context"]
            articles = dict(zip(c["title"], c["sentences"], strict=True))
            annotated = list(zip(facts["title"], facts["sent_id"], strict=True))
            support = set(facts["title"])
            if source in REJECTED or len(support) < 2 or support & avoid or digest(r["question"]) in seen:
                continue
            if any(t not in articles or not 0 <= j < len(articles[t]) for t, j in annotated):
                continue
            evidence = [f"[{t}] {articles[t][j].strip()}" for t, j in annotated]
            key = normalize(r["answer"])
            if key in ("", "yes", "no") or not any(key in normalize(line) for line in evidence):
                continue
            if any(not articles[t][j].strip() for t, j in annotated):
                continue
            if len(set(evidence)) != len(evidence) or sum(map(len, evidence)) < 96:
                continue
            # Keep all gold articles. Drop repeated or held-out distractors.
            docs = [f"[{t}]\n{' '.join(x.strip() for x in sentences)}" for t, sentences in articles.items()
                    if t not in avoid]
            avoid.update(articles)
            seen.add(digest(r["question"]))
            reply = "\n".join(evidence + ["Answer: " + r["answer"]])
            text = "\n\n".join(docs)
            yield Item(source, docs, r["question"], reply, len(p.tok.tokenize_segment(text)))


def packet(p, parts, n, split):
    # Stratify the source positions. Shuffle request order independently.
    wanted = {"gov": 1 + n // 128, "zh": 1 + n // 32, "qa": 2 + n // 16}[p.task]
    select = [p.rng.choice(ids.tolist()) for ids in np.array_split(
        np.arange(len(parts)), min(wanted, len(parts)))]
    p.rng.shuffle(select)
    if p.task == "qa":
        prompt = "For each question, cite the supporting sentences with their article titles, then answer."
    elif p.task == "gov":
        prompt = "Summarize the following reports separately, in the requested order."
    else:
        prompt = "根据上面的资料，依次为下列词条撰写简明的导语。"
    requests = "\n".join(f"{k}. {parts[i].ask}" for k, i in enumerate(select, 1))
    response = "\n\n".join(f"{k}. {parts[i].reply}" for k, i in enumerate(select, 1))
    articles = [article for x in parts for article in x.text]
    if p.task == "qa":
        # Independent of question order. Retain both close and distant evidence.
        p.rng.shuffle(articles)
    context = "\n\n".join(articles)
    ids, spans = encode(p.tok, answer(f"{context}\n\n{prompt}\n{requests}", response))
    if n and len(ids) < .75 * n * 1024:
        return False
    extra = {}
    if p.task == "qa":
        # Guarantee coverage of short answers, even in a very long citation list.
        start, end, _ = spans[-1]
        reply, offsets = p.tok.model.decode_with_offsets(ids[start:end])
        matches = list(re.finditer(r"\nAnswer: (\S[^\n]*)", reply))
        if len(matches) != len(select):
            raise ValueError("Unaligned QA answers")
        anchors = []
        for match in matches:
            pos = start + bisect_right(offsets, match.start(1)) - 1
            # Keep the previous-query control in the same prefill chunk.
            anchors.append(pos - int(pos % 4096 == 0))
        extra["answer_positions"] = anchors
    return p.emit(split, [x.key for x in parts], ids, spans, targets=select,
                  doc_tokens=[x.size for x in parts], **extra)


def bundles(p):
    items = iter(questions(p) if p.task == "qa" else reports(p))
    # Longest first. Documents are never trimmed to hit a nominal bucket.
    groups = {"gov": ((1024, 24), (512, 22), (256, 44), (128, 48), (64, 60), (0, 480),
                       (320, 9), (384, 9), (640, 9), (768, 9), (896, 9)),
              "qa": ((1024, 10), (704, 6), (512, 4), (384, 5),
                     (256, 8), (128, 12), (64, 24), (16, 88), (8, 80)),
              "zh": ((1024, 16), (512, 16), (256, 28), (128, 32), (64, 48), (0, 300))}
    for n, count in groups[p.task]:
        goal = min(n * 1024, MAX_LEN)
        for j in range(count):
            quota = max(1, count // 16, 3 if n >= 512 and count >= 14 else 2 if n >= 256 and count >= 8 else 1)
            split = SPLITS[min(j // quota, 2)]
            for _ in range(5):
                parts, budget = [], 0
                while not parts or (n and budget < .96 * goal):
                    x = next(items, None)
                    if x is None:
                        p.stats["exhausted_at_k"] = n
                        return
                    if n and budget + x.size > .984 * goal:
                        if budget > .86 * goal:
                            break
                        continue
                    budget += x.size + 2
                    parts.append(x)
                if packet(p, parts, n, split):
                    break
                p.stats["rejected_bundles"] += 1
        print(p.task, n, dict(p.stats), flush=True)


def books(p):
    # Look at the long tail first, using only one contiguous passage per title.
    candidates, used = [], set()
    for part in [key for key in FILES if key.startswith("book")]:
        for ref, r in records(p.data, part):
            text = r["text"]
            title = r["short_book_title"]
            if len(text) < 28_000 or re.search("dictionary|encyclop|concordance|index of", title, re.I):
                continue
            if text.count("�") > 2 or not 0 < r["publication_date"] < 1920:
                continue
            if edition := re.search("shakespeare|king james|douay.rheims", title, re.I):
                title = edition[0]
            candidates.append((len(text), ref, digest(title)))
    candidates.sort(reverse=True)
    selected = {}
    for n, count in [(1024, 44), (512, 32), (256, 56), (128, 66), (64, 84), (16, 76)]:
        goal = min(n * 1024, MAX_LEN)
        eligible = [r for r in candidates if r[0] >= 3.45 * goal and r[2] not in used]
        if n != 1024:
            p.rng.shuffle(eligible)
        for _, ref, group in eligible[:count]:
            if group not in used:
                used.add(group)
                selected[ref] = (goal, group)
    # Process larger books first, so a short work embedded in a collection is
    # compared against the full collection, including its unsupervised prefix.
    covered = set()
    for _, r in records(p.data, "pg-test"):
        covered.update(signature(r["text"]))
    texts = {}
    for part in sorted({ref.split("/")[0] for ref in selected}):
        for ref, r in records(p.data, part):
            if ref not in selected:
                continue
            texts[ref] = r["text"]
    counts = {}
    for ref in sorted(texts, key=lambda k: -len(texts[k])):
        text = texts.pop(ref)
        goal, group = selected[ref]
        ids = p.tok.tokenize_segment(text)
        if len(ids) < goal:
            p.stats["too_short"] += 1
            continue
        sig = signature(text)
        if len(sig & covered) > .06 * len(sig):
            p.stats["similar_text"] += 1
            continue
        covered.update(sig)
        counts[goal] = counts.get(goal, 0) + 1
        split = SPLITS[min((counts[goal] - 1) // (3 if goal >= 524288 else 5), 2)]
        start = p.rng.randrange(len(ids) - goal + 1)
        p.emit(split, [ref], ids[start:start+goal], [(goal//2, goal, "continuation")],
               group, offset=start)


def build(p):
    if p.task == "book":
        books(p)
    else:
        bundles(p)
