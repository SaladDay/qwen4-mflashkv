"""BFCL v4 multi-turn long-context episodes. Run in a fresh, offline, unprivileged sandbox."""
import ast
import hashlib
import json
import sys

from bfcl_eval.constants.default_prompts import MAXIMUM_STEP_LIMIT
from bfcl_eval.constants.enums import ModelStyle
from bfcl_eval.constants.eval_config import PROMPT_PATH
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils as simulator
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
from bfcl_eval.model_handler.utils import convert_to_tool, convert_to_function_call
from bfcl_eval.utils import populate_test_cases_with_predefined_functions


CATEGORY = "multi_turn_long_context"
FILE = f"BFCL_v4_{CATEGORY}.json"


def method_call(source):
    """Restrict the BFCL executor to public simulator methods with literal arguments."""
    call = ast.parse(source, mode="eval").body
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id.endswith("_instance")
            and not call.func.attr.startswith("_")):
        raise ValueError("Unknown simulator action")
    instance = vars(simulator)[call.func.value.id]
    fn = getattr(instance, call.func.attr)
    args = [ast.literal_eval(a) for a in call.args]
    kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    if None in kwargs or len(kwargs) != len(call.keywords):
        raise ValueError("Invalid keywords")
    return fn(*args, **kwargs)


simulator.eval = method_call


def load():
    entries = list(map(json.loads, (PROMPT_PATH / FILE).read_text().splitlines()))
    answers = {x["id"]: x["ground_truth"] for x in map(json.loads, (PROMPT_PATH / "possible_answer" / FILE).read_text().splitlines())}
    if len(entries) != 200 or len(answers) != 200 or {e["id"] for e in entries} != answers.keys():
        raise ValueError("Invalid BFCL split")
    return populate_test_cases_with_predefined_functions(entries), answers


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def play(entry, complete, truth):
    tools = convert_to_tool(entry["function"], GORILLA_TO_OPENAPI, ModelStyle.OSSMODEL)
    run_id = entry["id"]
    history, actions, steps = [], [], []
    log = dict(id=run_id, steps=steps, actions=actions, valid=False)
    for i, turn in enumerate(entry["question"]):
        history.extend(turn)
        actions.append([])
        for j in range(MAXIMUM_STEP_LIMIT + 1):
            response = complete(dict(messages=history, tools=tools))
            if "overflow" in response:
                return dict(log, error="context_limit", overflow=response["overflow"])
            message = response.pop("message")
            calls = message.get("tool_calls", [])
            steps.append(dict(response, turn=i))
            history.append(message)
            if any(not c["name"].isidentifier() or any(not k.isidentifier() for k in c["arguments"])
                   for c in calls):
                steps[-1]["format_error"] = True
                break
            predicted = convert_to_function_call([{c["name"]: c["arguments"]} for c in calls])
            if not predicted:
                break
            actions[-1].append(predicted)
            outputs, _ = simulator.execute_multi_turn_func_call(
                predicted, entry["initial_config"], entry["involved_classes"], "live", run_id, long_context=True
            )
            steps[-1]["tools"] = [[digest(x), digest(y)] for x, y in zip(predicted, outputs, strict=True)]
            history.extend(dict(role="tool", content=y) for y in outputs)
        else:
            return dict(log, error="step_limit")
    grade = multi_turn_checker(actions, truth, entry, CATEGORY, "score")
    return dict(log, valid=grade["valid"], error=grade.get("error_type", ""))


def request(data):
    print("@bf " + json.dumps(data), flush=True)
    return json.loads(input())


if __name__ == "__main__":
    entries, answers = load()
    for line in sys.stdin:
        index = int(line)
        entry = entries[index]
        result = play(entry, request, answers[entry["id"]])
        print("@bf " + json.dumps(dict(result=result)), flush=True)
