"""Compute repetition and paired outcomes without exposing messages or patches."""
import argparse
import json
from pathlib import Path
import statistics

from tasks import manifest

ARMS = ("original", "native", "distill", "index", "mixer")


def aliases():
    table = {}
    return lambda key: table.setdefault(key, len(table))


def generation(r):
    return [r["prompt"], r["completion"], int(r["finish"] == "length"), r["period"],
            r["duplicate"], r["lookups"], r["misses"]]


def portable(record, scenario, arm):
    cmd, output = aliases(), aliases()
    if scenario == "swe":
        tools = [[cmd(x), output(y), code] for x, y, code in record["tools"]]
        steps = record["turns"]
        if record["n_calls"] != len(steps) or len(steps) != len(tools) + record["format_errors"]:
            raise ValueError("Incomplete agent event log")
        # mini-swe-agent excludes malformed replies from its assistant history.
        if record["assistant_turns"] != len(tools):
            raise ValueError("Missing action")
        if record["error"] or record["resolved"] != (record["grade_reason"] == "pass"):
            raise ValueError("Inconsistent grade")
        item = dict(id=record["instance_id"], pass_tests=record["resolved"],
                    grade=record["grade_reason"].split(":")[0], status=record["exit_status"],
                    patched=bool(record["diff"].strip()), format_errors=record["format_errors"], tools=tools)
    else:
        steps = record["steps"]
        tools = [[cmd(x), output(y), t["turn"]] for t in steps for x, y in t.get("tools", [])]
        if len(tools) != sum(len(c) for turn in record["actions"] for c in turn):
            raise ValueError("Incomplete tool trace")
        item = dict(id=record["id"], pass_tests=record["valid"], status=record["error"] or "pass",
                    format_errors=sum(t.get("format_error", False) for t in steps), tools=tools)
        if "overflow" in record:
            item["overflow"] = record["overflow"]
    return dict(item, arm=arm, generations=list(map(generation, steps)))


def text_period(text):
    """Find three adjacent copies of a longer string, spanning at least 384 characters."""
    n = len(text)
    if n < 384:
        return 0
    positions = {}
    for i in range(n - 127):
        offsets = positions.setdefault(text[i:i + 64], [])
        for start in reversed(offsets):
            period = i - start
            if i + 2 * period > n:
                break
            end = start + max(384, 3 * period)
            if period >= 64 and end <= n and text[i:end] == text[start:end - period]:
                return period
        offsets.append(i)
    return 0


def text_cycles(messages):
    hits = []
    for i, msg in enumerate(messages):
        for key in ("reasoning_content", "content"):
            period = text_period(msg.get(key) or "")
            if period:
                hits.append([i, "reasoning" if key == "reasoning_content" else "reply", period])
    return hits


def loop(tools):
    """Three consecutive copies of a sequence of one to four actions and their results."""
    for p in range(1, 5):
        for start in range(len(tools) - 3 * p + 1):
            if tools[start:start + 3 * p] == 3 * tools[start:start + p]:
                return True
    return False


def metrics(rows):
    calls = [g for r in rows for g in r["generations"]]
    peaks = [max(g[0] for g in r["generations"]) for r in rows]
    return dict(
        tasks=len(rows),
        passed=sum(r["pass_tests"] for r in rows),
        calls=len(calls),
        tools=sum(len(r["tools"]) for r in rows),
        malformed=sum(r["format_errors"] for r in rows),
        capped=sum(g[2] for g in calls),
        tool_cycles=sum(loop(r["tools"]) for r in rows),
        text_cycles=sum(len({x[0] for x in r["text_cycles"]}) for r in rows),
        sessions_with_text_cycles=sum(bool(r["text_cycles"]) for r in rows),
        token_cycles=sum(bool(g[3]) for g in calls),
        sessions_with_token_cycles=sum(any(g[3] for g in r["generations"]) for r in rows),
        median_peak=statistics.median(peaks),
        max_peak=max(peaks),
        at_least_32k=sum(k >= 32768 for k in peaks),
        paged_sessions=sum(any(g[6] for g in r["generations"]) for r in rows),
        input_tokens=sum(g[0] for g in calls),
        output_tokens=sum(g[1] for g in calls),
    )


def paired(rows, suite, arms=("original", "distill")):
    first, second = arms
    if first == second:
        raise ValueError("Choose two different models")
    # The inert and reference patches test the task environment once, on any arm.
    controls, selected = {}, []
    for row in rows:
        if suite == "swe" and "control" in row:
            check = row["control"]
            if not check or controls.setdefault(row["id"], check) != check:
                raise ValueError("Missing or inconsistent controls")
        if row["arm"] in arms:
            selected.append(row)
    keys = ([r["instance_id"] for r in manifest()] if suite == "swe"
            else [f"multi_turn_long_context_{i}" for i in range(200)])
    data = {(r["arm"], r["id"]): r for r in selected}
    if len(selected) != 2 * len(keys) or len(data) != len(selected):
        raise ValueError("Incomplete or duplicate episodes")
    left, right = [[data[arm, key] for key in keys] for arm in arms]
    out = {}
    for arm, records in zip(arms, (left, right)):
        report = metrics(records)
        if suite == "swe":
            submitted = [r for r in records if r["status"] == "Submitted"]
            report.update(
                command_cycles=sum(loop([t[0] for t in r["tools"]]) for r in records),
                submitted=len(submitted),
                submitted_and_passed=sum(r["pass_tests"] for r in submitted),
                limit=sum(r["status"] == "LimitsExceeded" for r in records),
                format_exit=sum(r["status"] == "RepeatedFormatError" for r in records),
                patched=sum(r["patched"] for r in records),
            )
        else:
            report["step_limit"] = sum(r["status"] == "step_limit" for r in records)
            report["context_limit"] = sum(r["status"] == "context_limit" for r in records)
        out[arm] = report
    for name, a, b in (("both", True, True), (first + "_only", True, False),
                       (second + "_only", False, True), ("neither", False, False)):
        out[name] = sum(x["pass_tests"] == a and y["pass_tests"] == b for x, y in zip(left, right))
    if controls:
        if controls.keys() != set(keys):
            raise ValueError("Incomplete task controls")
        ok = [controls[k][0].startswith("test_failed_rc_") and controls[k][1] == "pass" for k in keys]
        out["verified_controls"] = {
            "n": sum(ok),
            first: sum(v["pass_tests"] for v, matched in zip(left, ok) if matched),
            second: sum(v["pass_tests"] for v, matched in zip(right, ok) if matched),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--pair", nargs=2, choices=ARMS, default=("original", "distill"))
    args = parser.parse_args()
    root = args.root
    for suite in ("swe", "bfcl"):
        result = root / (suite + ".jsonl")
        if result.exists():
            data = list(map(json.loads, result.read_text().splitlines()))
        elif (root / suite).is_dir():
            data = [json.loads(p.read_text()) for p in (root / suite).glob("*/*/score.json")]
        else:
            continue
        print(suite, json.dumps(paired(data, suite, args.pair), indent=2))
