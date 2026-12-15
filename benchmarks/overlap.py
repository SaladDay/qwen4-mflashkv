"""Read intervals from a 40-step CUDA Graph replay captured with Nsight Systems."""

import csv
import gzip
from pathlib import Path
import sqlite3
import sys

OPS = ("issue", "finish", "complete")


def require(ok, where):
    if not ok:
        raise ValueError(where)


def extract(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        data = db.execute("""
            SELECT start,end,s.value
              FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
             WHERE graphNodeId IS NOT NULL ORDER BY start, end""").fetchall()
    origin = data[0][0]
    # Keep relative nanoseconds. All other kernels contribute to the compute union.
    with gzip.open(path.with_suffix(".csv.gz"), "wt") as file:
        w = csv.writer(file)
        for a, b, name in data:
            tag = name if name in (*OPS, "qsa_tail_and_pages") else ""
            w.writerow((a - origin, b - origin, tag))


def windows(path):
    calls, tails, busy = [], [], []
    with gzip.open(path, "rt") as file:
        prev = -1
        for start, end, name in csv.reader(file):
            a, b = int(start), int(end)
            require(prev <= a < b, path)
            prev = a
            if name in OPS:
                calls.append((a, b, name))
                continue
            if name == "qsa_tail_and_pages":
                tails.append((a, b))
            if busy and a <= busy[-1][1]:
                busy[-1][1] = max(busy[-1][1], b)
            else:
                busy.append([a, b])
    require(len(tails) == 400 and len(calls) == 6 * len(tails), path)
    cursor = 0
    for i, (tail_start, tail_end) in enumerate(tails):
        group = calls[6 * i : 6 * i + 6]
        require(tuple(k[2] for k in group) == OPS * 2, (path, i))
        start, end = group[0][0], group[2][1]
        require(start < end <= tail_start and tail_end <= group[3][0], (path, i))
        while cursor < len(busy) and busy[cursor][1] <= start:
            cursor += 1
        overlap = 0
        last = start
        j = cursor
        while j < len(busy) and busy[j][0] < end:
            a, b = busy[j]
            last = min(b, end)
            overlap += last - max(a, start)
            j += 1
        span = end - start
        require(0 <= end - last <= span - overlap <= span, (path, i))
        yield (51 + i // 10, 3 + 4 * (i % 10), span, overlap, end - last)


def summarize(path):
    rows = list(windows(path))
    total, covered, tail = (sum(r[i] for r in rows) for i in (2, 3, 4))
    return dict(read_ms=total / 40e6, overlap_pct=100 * covered / total,
                uncovered_ms=(total - covered) / 40e6, trailing_ms=tail / 40e6)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        path = Path(name)
        if path.suffix == ".sqlite":
            extract(path)
            path = path.with_suffix(".csv.gz")
        print(path, summarize(path))
