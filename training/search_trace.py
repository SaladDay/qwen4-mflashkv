"""Convert complete OpenSeeker traces into Qwen4 tool turns, without executing tools."""

import json
import re
import unicodedata


def normalize(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).casefold())


def conversation(row):
    history = row["trajectory"]
    if row["trajectory correctness"] != "Correct" or len(history) < 23 or len(history) % 2 != 1:
        return
    gold = normalize(row["answer"])
    final = re.fullmatch(r"\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*",
                         history[-1]["content"], re.S)
    if (not final or history[1]["content"] != row["question"] or len(gold) < 3
            or re.search(r"【\s*\d+\s*†|\bsearch result 0\b", final[2], re.I)
            or gold not in normalize(final[2]) or history[-1]["role"] != "assistant"):
        return
    spec = re.search(r"<tools>(\s*\{.+?)</tools>", history[0]["content"], re.S)
    if not spec:
        return
    tools = [{"type": "function", "function": json.loads(line)}
             for line in spec[1].strip().splitlines()]
    names = {t["function"]["name"] for t in tools}
    turns = [history[1]]
    for action, result in zip(history[2:-1:2], history[3:-1:2], strict=True):
        req = re.fullmatch(r"\s*<think>(.*?)</think>\s*<tool_calls_begin>\s*"
                           r"<tool_call>(.*?)</tool_call>\s*</tool_calls_end>\s*", action["content"], re.S)
        response = re.fullmatch(r"\s*<tool_response>(.*?)</tool_response>\s*", result["content"], re.S)
        if (not req or not response or len(response[1].strip()) < 32
                or action["role"] != "assistant" or result["role"] != "user"):
            return
        call = json.loads(req[2])
        if call["name"] not in names or not isinstance(call["arguments"], dict):
            return
        turns.append(dict(role="assistant", reasoning_content=req[1], content="",
                          tool_calls=[dict(type="function", function=call)]))
        turns.append(dict(role="tool", content=response[1]))
    turns.append(dict(role="assistant", reasoning_content=final[1], content=final[2]))
    return turns, tools, "high", row["question"]
