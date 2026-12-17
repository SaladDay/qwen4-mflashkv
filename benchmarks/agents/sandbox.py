"""Transport and observation hooks for the unchanged SWE runner inside a single-task sandbox."""
import hashlib
import json
import sys

import run_swebench_eval_v2 as swe
from litellm import ModelResponse
from minisweagent.exceptions import FormatError


def send(**data):
    print("@swe " + json.dumps(data), flush=True)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class LocalModel(swe.LitellmTextbasedModel):
    replay = dict(input=0)
    call = 0

    def _query(self, messages, **kwargs):
        send(messages=messages)
        result = json.loads(input())
        prompt, completion = result["prompt"], result["completion"]
        self.call += 1
        if self.replay["input"] < prompt <= 65536:
            visible = [{k: v for k, v in m.items() if k in ("role", "content", "reasoning_content")} for m in messages]
            self.replay.update(input=prompt, call=self.call, messages=visible)
        return ModelResponse(
            model=self.config.model_name,
            choices=[dict(index=0, message=result["message"], finish_reason=result["finish"])],
            usage=dict(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion),
        )

    def _parse_actions(self, response):
        try:
            return super()._parse_actions(response)
        except FormatError:
            send(format_error=True)
            raise


class LoggedEnv(swe.LocalEnvironment):
    def execute(self, action, *args, **kwargs):
        self.last = digest(action.get("command", "").strip())
        return super().execute(action, *args, **kwargs)

    def _check_finished(self, output):
        send(tool=[self.last, digest(output.get("output", "")), output["returncode"]])
        return super()._check_finished(output)


if __name__ == "__main__":
    task = json.loads(input())
    if sys.argv[1] == "grade":
        send(grade=swe.grade_diff(task["row"], task["diff"], "check"))
    else:
        swe.LitellmTextbasedModel = LocalModel
        swe.LocalEnvironment = LoggedEnv
        swe.grade_diff = lambda *_: dict(resolved=False, grade_reason="pending", grade_dt=0.)
        cfg = swe.get_config_from_spec("benchmarks/swebench_backticks")
        result = swe.run_one_instance(task, "local", "trial", cfg)
        send(result=dict(result, replay=LocalModel.replay))
