"""Run one model, one task at a time. A fresh networkless sandbox executes each SWE attempt and grade."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

from scores import ARMS, portable, text_cycles
from tasks import tasks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMAGE = (HERE / "image.txt").read_text().strip()


@contextmanager
def worker(cmd):
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def send(data):
            proc.stdin.write(json.dumps(data) + "\n")
            proc.stdin.flush()

        def receive(marker):
            for line in proc.stdout:
                if line.startswith(marker):
                    return json.loads(line[len(marker):])
                print(line.rstrip(), file=sys.stderr)
            raise RuntimeError(f"Worker stopped with exit code {proc.wait()}")

        try:
            yield send, receive
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Worker did not finish cleanly")


def container(mounts, script, *args):
    cmd = ["docker", "run", "--rm", "-i", "--pull", "never", "--network", "none", "--read-only",
           "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
           "--cpus", "3", "--memory", "5g", "--memory-swap", "5g", "--pids-limit", "256", "--shm-size", "2g",
           "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=1g", "-e", "HOME=/tmp", "-e", "BFCL_PROJECT_ROOT=/tmp",
           "-e", "PYTHONPATH=/swe_local:/pkg", "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1",
           "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "MSWEA_SILENT_STARTUP=1", "-w", "/tmp"]
    for src, dest in [*mounts, (HERE / script, "/agent.py")]:
        cmd.extend(["-v", f"{src.resolve(strict=True)}:{dest}:ro"])
    return cmd + ["--entrypoint", "python3", IMAGE, "-B", "-u", "/agent.py", *args]


def swe(row, root, query, controls):
    task = {k: row[k] for k in ("instance_id", "repo", "problem_statement")}
    folders = ["mswe_env", "site", "site_old", "snapshots/" + row["instance_id"]]
    files = ["run_swebench_eval_v2.py", "preflight_verify_v2.py"]
    mounts = [(root / k, "/swe_local/" + k) for k in folders]
    mounts.extend((ROOT / "scripts" / k, "/swe_local/" + k) for k in files)
    with worker(container(mounts, "sandbox.py", "agent")) as (send, receive):
        send(task)
        steps, tools, errors = [], [], 0
        while True:
            event = receive("@swe ")
            if "result" in event:
                result = event["result"]
                break
            if "messages" in event:
                reply = query(event)
                send(reply)
                steps.append(reply)
            elif "tool" in event:
                tools.append(event["tool"])
            elif event.get("format_error"):
                errors += 1
    if result["error"] or result["instance_id"] != row["instance_id"]:
        raise RuntimeError(result["error"] or "Unexpected task ID")

    def grade(diff):
        with worker(container(mounts, "sandbox.py", "grade")) as (send, receive):
            send(dict(row={k: v for k, v in row.items() if k != "patch"}, diff=diff))
            return receive("@swe ")["grade"]

    result.update(grade(result["diff"]), turns=steps, tools=tools, format_errors=errors)
    if controls:
        # Add an empty untracked-by-tests file so the grader actually runs the unmodified tests.
        inert = "diff --git a/.swe_baseline b/.swe_baseline\nnew file mode 100644\nindex 0000000..e69de29\n"
        result["control"] = [grade(diff)["grade_reason"].split(":")[0] for diff in (inert, row["patch"])]
    return result


def bfcl(index, root, query):
    with worker(container([(root, "/pkg")], "bf_session.py")) as (send, receive):
        send(index)
        while True:
            event = receive("@bf ")
            if "result" in event:
                return event["result"]
            send(query(event))


def main(args):
    if not os.getuid() or "SHARED_PARTITION" in os.environ:
        raise ValueError("Run as a non-root Docker user without a storage target")
    os.umask(0o077)
    rows = tasks(args.data / "verified.jsonl") if args.suite == "swe" else range(200)
    selected = range(args.start, len(rows), args.stride)[:args.limit]
    if args.start < 0 or args.stride < 1 or not selected:
        raise ValueError("Empty or invalid shard")
    options = ["--shared-reads"] if args.shared_reads else []
    with worker(["bash", ROOT / "runtime/run.sh", "--agent", args.arm, *options]) as (send, receive):
        if receive("@q4 ") != {"ready": args.arm}:
            raise RuntimeError("Unexpected model")

        def query(req):
            send(req)
            response = receive("@q4 ")
            if "overflow" in response:
                if args.suite == "bfcl":
                    return response
                raise ValueError(f"Input too long: {response['overflow']} tokens")
            messages.append(response["message"])
            return response

        for i in selected:
            messages = []
            path = args.out / args.suite / args.arm / str(i)
            path.mkdir(parents=True)
            result = (swe(rows[i], args.data, query, args.controls) if args.suite == "swe"
                      else bfcl(i, args.data, query))
            row = portable(result, args.suite, args.arm)
            row["text_cycles"] = text_cycles(messages)
            if "control" in result:
                row["control"] = result["control"]
            (path / "score.json").write_text(json.dumps(row) + "\n")
            if args.trace and args.suite == "swe":
                (path / "prompt.json").write_text(json.dumps(result["replay"]))
            print(row["id"], row["pass_tests"], row["status"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=("swe", "bfcl"))
    p.add_argument("arm", choices=ARMS)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--controls", action="store_true", help="Test inert and reference patches in fresh sandboxes")
    p.add_argument("--trace", action="store_true", help="Keep the longest eligible SWE prompt privately")
    p.add_argument("--shared-reads", action="store_true", help="Enable feedback on the L−3 read volume")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--limit", type=int)
    main(p.parse_args())
