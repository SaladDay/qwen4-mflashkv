"""Restore the historical SWE subset from local SWE-bench Verified data and Git mirrors."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile


def manifest():
    return list(map(json.loads, Path(__file__).with_name("swe100.jsonl").read_text().splitlines()))


def tasks(path):
    index = {r["instance_id"]: r for r in map(json.loads, path.read_text().splitlines())}
    selected = []
    for spec in manifest():
        row = index[spec["instance_id"]]
        if any(row[k] != spec[k] for k in ("base_commit", "repo")):
            raise ValueError(row["instance_id"])
        for key, expected in spec["hashes"].items():
            if hashlib.sha256(str(row[key]).encode()).hexdigest() != expected:
                raise ValueError((row["instance_id"], key))
        selected.append(row)
    return selected


def restore(root):
    for row, spec in zip(tasks(root / "verified.jsonl"), manifest(), strict=True):
        repo = root / "repos" / (row["repo"].replace("/", "_") + ".git")
        dest = root / "snapshots" / row["instance_id"]
        if not dest.exists():
            dest.mkdir(parents=True)
            cmd = ["git", "--git-dir", repo, "archive", "--format=tar", row["base_commit"]]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
                with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
                    archive.extractall(dest, filter="data")
                if proc.wait():
                    raise RuntimeError(repo)
            subprocess.run(["git", "init", "-q"], cwd=dest, check=True)
            subprocess.run(["git", "add", "-A"], cwd=dest, check=True)
            subprocess.run(["git", "-c", "user.email=eval@local", "-c", "user.name=Eval",
                            "commit", "-qm", "base"], cwd=dest, check=True)
        tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=dest, text=True)
        if tree.strip() != spec["tree"]:
            raise ValueError(f"Snapshot differs for {dest.name}")


if __name__ == "__main__":
    restore(Path(sys.argv[1]))
