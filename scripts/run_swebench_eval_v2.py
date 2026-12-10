#!/usr/bin/env python3
"""Official SWE-bench Verified (N=100) runner using mini-swe-agent v2.4.6 + preflight_verify_v2."""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import threading
import time

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["PATH"] = "/opt/sglang/bin:" + os.environ.get("PATH", "")

sys.path.insert(0, "/swe_local/mswe_env")
sys.path.insert(0, "/swe_local")

from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
from preflight_verify_v2 import build_test_cmd, parse_test_patch_files

WT_ROOT = "/dev/shm/saladday_mswe_wt"


def build_agent_env_vars(row: dict, wt: str) -> dict:
    repo = row["repo"]
    if repo in ("django/django", "sympy/sympy"):
        py_path = f"{wt}:/swe_local/site"
    elif repo == "pylint-dev/pylint":
        py_path = f"{wt}:/swe_local/site_old:/swe_local/site"
    else:
        py_path = (
            f"{wt}/src:{wt}:/swe_local/site_old:/swe_local/site"
            if os.path.isdir(f"{wt}/src")
            else f"{wt}:/swe_local/site_old:/swe_local/site"
        )
    return {
        "PATH": "/opt/sglang/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "PYTHONPATH": py_path,
        "PYTHONWARNINGS": "ignore",
        "PAGER": "cat",
        "MANPAGER": "cat",
        "LESS": "-R",
        "PIP_PROGRESS_BAR": "off",
        "TQDM_DISABLE": "1",
    }


def extract_usage(messages: list[dict]) -> dict:
    sum_ptok = 0
    sum_ctok = 0
    max_ptok = 0
    turns = 0
    for m in messages:
        if m.get("role") != "assistant":
            continue
        turns += 1
        resp = m.get("extra", {}).get("response")
        if resp is None:
            continue
        usage = resp.get("usage") if isinstance(resp, dict) else getattr(resp, "usage", None)
        if usage is None:
            continue
        pt = usage.get("prompt_tokens", 0) if isinstance(usage, dict) else getattr(usage, "prompt_tokens", 0)
        ct = usage.get("completion_tokens", 0) if isinstance(usage, dict) else getattr(usage, "completion_tokens", 0)
        pt = int(pt or 0)
        ct = int(ct or 0)
        sum_ptok += pt
        sum_ctok += ct
        if pt > max_ptok:
            max_ptok = pt
    return {
        "assistant_turns": turns,
        "sum_prompt_tokens": sum_ptok,
        "sum_completion_tokens": sum_ctok,
        "max_prompt_tokens": max_ptok,
    }


def grade_diff(row: dict, diff_text: str, tag: str) -> dict:
    iid = row["instance_id"]
    if not diff_text.strip():
        return {"resolved": False, "grade_reason": "empty_diff", "grade_dt": 0.0}

    grade_wt = os.path.join(WT_ROOT, f"grade_{tag}_{iid}")
    t0 = time.time()
    try:
        shutil.rmtree(grade_wt, ignore_errors=True)
        shutil.copytree(f"/swe_local/snapshots/{iid}", grade_wt, symlinks=True)

        m_file = os.path.join(grade_wt, "__model.diff")
        with open(m_file, "w") as f:
            f.write(diff_text)
        ap_m = subprocess.run(
            ["git", "-C", grade_wt, "apply", "--whitespace=nowarn", "__model.diff"],
            capture_output=True,
            text=True,
        )
        if ap_m.returncode != 0:
            return {
                "resolved": False,
                "grade_reason": f"model_apply_fail:{ap_m.stderr[:200]}",
                "grade_dt": round(time.time() - t0, 2),
            }

        for tf in parse_test_patch_files(row["test_patch"]):
            chk = subprocess.run(
                ["git", "-C", grade_wt, "ls-files", "--error-unmatch", tf],
                capture_output=True,
            )
            if chk.returncode == 0:
                subprocess.run(["git", "-C", grade_wt, "checkout", "--", tf], capture_output=True)
            else:
                tf_abs = os.path.join(grade_wt, tf)
                if os.path.exists(tf_abs):
                    os.remove(tf_abs)

        t_file = os.path.join(grade_wt, "__test.diff")
        with open(t_file, "w") as f:
            f.write(row["test_patch"])
        ap_t = subprocess.run(
            ["git", "-C", grade_wt, "apply", "--whitespace=nowarn", "__test.diff"],
            capture_output=True,
            text=True,
        )
        if ap_t.returncode != 0:
            return {
                "resolved": False,
                "grade_reason": f"test_apply_fail:{ap_t.stderr[:200]}",
                "grade_dt": round(time.time() - t0, 2),
            }

        cmd, extra_env = build_test_cmd(row, grade_wt)
        env = os.environ.copy()
        env.update(extra_env)
        r_test = subprocess.run(cmd, cwd=grade_wt, env=env, capture_output=True, text=True, timeout=60)
        resolved = (r_test.returncode == 0)
        return {
            "resolved": resolved,
            "grade_reason": "pass" if resolved else f"test_failed_rc_{r_test.returncode}",
            "grade_tail": "" if resolved else (r_test.stdout + "\n" + r_test.stderr)[-400:],
            "grade_dt": round(time.time() - t0, 2),
        }
    except subprocess.TimeoutExpired:
        return {"resolved": False, "grade_reason": "grade_timeout_60s", "grade_dt": round(time.time() - t0, 2)}
    except Exception as e:
        return {"resolved": False, "grade_reason": f"grade_exc:{repr(e)[:180]}", "grade_dt": round(time.time() - t0, 2)}
    finally:
        shutil.rmtree(grade_wt, ignore_errors=True)


def run_one_instance(row: dict, endpoint: str, tag: str, base_cfg: dict) -> dict:
    iid = row["instance_id"]
    wt = os.path.join(WT_ROOT, f"{tag}_{iid}")
    agent_cfg = dict(base_cfg.get("agent", {}))
    agent_cfg["step_limit"] = 30
    agent_cfg["cost_limit"] = 0.0
    model_cfg = dict(base_cfg.get("model", {}))

    t0 = time.time()
    diff_text = ""
    submission = ""
    exit_status = ""
    err_str = ""
    n_calls = 0
    usage = {"assistant_turns": 0, "sum_prompt_tokens": 0, "sum_completion_tokens": 0, "max_prompt_tokens": 0}

    try:
        shutil.rmtree(wt, ignore_errors=True)
        shutil.copytree(f"/swe_local/snapshots/{iid}", wt, symlinks=True)

        model_kwargs = {
            "api_base": f"{endpoint}/v1",
            "api_key": "dummy",
            "temperature": 0.0,
            "max_tokens": 6144,
            "drop_params": True,
            "timeout": 300,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
        }
        model_extra = {}
        if "observation_template" in model_cfg:
            model_extra["observation_template"] = model_cfg["observation_template"]
        if "format_error_template" in model_cfg:
            model_extra["format_error_template"] = model_cfg["format_error_template"]

        model = LitellmTextbasedModel(
            model_name="openai//model",
            model_kwargs=model_kwargs,
            cost_tracking="ignore_errors",
            **model_extra,
        )
        env = LocalEnvironment(cwd=wt, env=build_agent_env_vars(row, wt), timeout=45)
        agent = DefaultAgent(model, env, **agent_cfg)

        out = agent.run(row["problem_statement"])
        exit_status = str(out.get("exit_status", ""))
        submission = str(out.get("submission", "") or "")
        n_calls = int(agent.n_calls)
        usage = extract_usage(agent.messages)

        try:
            diff_text = subprocess.check_output(["git", "-C", wt, "diff", "HEAD"], text=True)
        except Exception:
            diff_text = subprocess.check_output(["git", "-C", wt, "diff"], text=True)
        if not diff_text.strip() and "diff --git" in submission:
            idx = submission.find("diff --git")
            diff_text = submission[idx:]
    except Exception as e:
        err_str = repr(e)[:300]
        exit_status = exit_status or type(e).__name__
    finally:
        agent_dt = round(time.time() - t0, 2)
        shutil.rmtree(wt, ignore_errors=True)

    g = grade_diff(row, diff_text, tag)
    return {
        "instance_id": iid,
        "repo": row["repo"],
        "endpoint": endpoint,
        "resolved": g["resolved"],
        "grade_reason": g["grade_reason"],
        "grade_tail": g.get("grade_tail", ""),
        "exit_status": exit_status,
        "error": err_str,
        "n_calls": n_calls,
        "diff_bytes": len(diff_text),
        "diff": diff_text,
        "agent_dt_s": agent_dt,
        "grade_dt_s": g["grade_dt"],
        **usage,
    }


def read_telemetry(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--endpoints", required=True, help="Comma-separated base URLs")
    ap.add_argument("--workers-per-endpoint", type=int, required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--telemetry-in", default="")
    ap.add_argument("--telemetry-samples-jsonl", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    os.makedirs(WT_ROOT, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)

    rows = [json.loads(l) for l in open("/swe_local/golden_verified_100.jsonl")]
    if args.limit > 0:
        rows = rows[: args.limit]
    endpoints = [e.strip().rstrip("/") for e in args.endpoints.split(",") if e.strip()]
    base_cfg = get_config_from_spec("benchmarks/swebench_backticks")

    results_by_id = {}
    if not args.fresh and os.path.exists(args.out_json):
        try:
            prev = json.load(open(args.out_json))
            for item in prev.get("instances", []):
                results_by_id[item["instance_id"]] = item
            print(f"[{args.tag}] Resuming from {len(results_by_id)} completed instances", flush=True)
        except Exception as e:
            print(f"[{args.tag}] Could not resume: {e}", flush=True)

    pending_rows = [r for r in rows if r["instance_id"] not in results_by_id]
    shards = [[] for _ in endpoints]
    for idx, r in enumerate(pending_rows):
        ep_idx = idx % len(endpoints)
        shards[ep_idx].append((r, endpoints[ep_idx]))

    tel_start = read_telemetry(args.telemetry_in) if args.telemetry_in else None
    tel_state = {
        "max_peak_live_tokens": tel_start.get("peak_live_tokens", 0) if tel_start else 0,
        "max_peak_live_reqs": tel_start.get("peak_live_reqs", 0) if tel_start else 0,
        "max_cur_live_tokens": tel_start.get("cur_live_tokens", 0) if tel_start else 0,
        "max_cur_live_reqs": tel_start.get("cur_live_reqs", 0) if tel_start else 0,
        "n_samples": 0,
    }
    stop_tel = threading.Event()

    def poll_telemetry():
        while not stop_tel.is_set():
            snap = read_telemetry(args.telemetry_in)
            if snap:
                tel_state["n_samples"] += 1
                tel_state["max_peak_live_tokens"] = max(tel_state["max_peak_live_tokens"], snap.get("peak_live_tokens", 0))
                tel_state["max_peak_live_reqs"] = max(tel_state["max_peak_live_reqs"], snap.get("peak_live_reqs", 0))
                tel_state["max_cur_live_tokens"] = max(tel_state["max_cur_live_tokens"], snap.get("cur_live_tokens", 0))
                tel_state["max_cur_live_reqs"] = max(tel_state["max_cur_live_reqs"], snap.get("cur_live_reqs", 0))
                if args.telemetry_samples_jsonl:
                    with open(args.telemetry_samples_jsonl, "a") as sf:
                        sf.write(json.dumps(snap) + "\n")
            stop_tel.wait(5.0)

    tel_thread = None
    if args.telemetry_in:
        tel_thread = threading.Thread(target=poll_telemetry, daemon=True)
        tel_thread.start()

    lock = threading.Lock()
    t_run_start = time.time()

    def build_summary_payload(final: bool = False) -> dict:
        ordered = [results_by_id[r["instance_id"]] for r in rows if r["instance_id"] in results_by_id]
        n_done = len(ordered)
        n_res = sum(1 for x in ordered if x["resolved"])
        n_submitted = sum(1 for x in ordered if x["diff_bytes"] > 0)
        payload = {
            "tag": args.tag,
            "endpoints": endpoints,
            "workers_per_endpoint": args.workers_per_endpoint,
            "total_target": len(rows),
            "completed": n_done,
            "resolved": n_res,
            "pass_rate": round(n_res / n_done, 4) if n_done else 0.0,
            "non_empty_diffs": n_submitted,
            "elapsed_wall_s": round(time.time() - t_run_start, 2),
            "final": final,
            "instances": ordered,
        }
        if args.telemetry_in:
            tel_end = read_telemetry(args.telemetry_in)
            tel_info = {
                "telemetry_start": tel_start,
                "telemetry_end": tel_end,
                "polled_summary": dict(tel_state),
            }
            if tel_start and tel_end and "stats" in tel_start and "stats" in tel_end:
                s0, s1 = tel_start["stats"], tel_end["stats"]
                tel_info["delta"] = {
                    k: s1.get(k, 0) - s0.get(k, 0)
                    for k in ("lookups", "hits", "misses", "evictions", "flushes", "spans")
                }
                tel_info["delta"]["registered_reqs"] = tel_end.get("total_registered_reqs", 0) - tel_start.get("total_registered_reqs", 0)
                dl = tel_info["delta"]["lookups"]
                dh = tel_info["delta"]["hits"]
                tel_info["delta"]["hit_rate"] = round(dh / dl, 6) if dl > 0 else 0.0
            payload["nvme_telemetry"] = tel_info
        return payload

    def save_ckpt(final: bool = False):
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(build_summary_payload(final=final), f, indent=2)
        os.replace(tmp, args.out_json)

    def worker_fn(item):
        row, ep = item
        res = run_one_instance(row, ep, args.tag, base_cfg)
        with lock:
            results_by_id[res["instance_id"]] = res
            n_done = len(results_by_id)
            n_res = sum(1 for x in results_by_id.values() if x["resolved"])
            save_ckpt(final=False)
            print(
                f"[{args.tag}] [{n_done}/{len(rows)}] {res['instance_id']} ({res['repo']}) "
                f"resolved={res['resolved']} ({res['grade_reason']}) steps={res['n_calls']} "
                f"exit={res['exit_status']} diff={res['diff_bytes']}B "
                f"agent={res['agent_dt_s']}s grade={res['grade_dt_s']}s "
                f"max_ptok={res['max_prompt_tokens']} | cum_pass={n_res}/{n_done}",
                flush=True,
            )

    save_ckpt(final=False)
    print(f"[{args.tag}] Starting {len(pending_rows)} remaining tasks across {endpoints} (workers/ep={args.workers_per_endpoint})", flush=True)

    executors = [concurrent.futures.ThreadPoolExecutor(max_workers=args.workers_per_endpoint) for _ in shards]
    futs = []
    for ex, shard in zip(executors, shards):
        for item in shard:
            futs.append(ex.submit(worker_fn, item))
    for fut in concurrent.futures.as_completed(futs):
        fut.result()
    for ex in executors:
        ex.shutdown(wait=True)

    if tel_thread is not None:
        stop_tel.set()
        tel_thread.join(timeout=2.0)

    with lock:
        save_ckpt(final=True)
    final_p = build_summary_payload(final=True)
    print(f"[{args.tag}] DONE: {final_p['resolved']}/{final_p['completed']} resolved in {final_p['elapsed_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
