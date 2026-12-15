"""Fetch only the pinned source files. Run on the host with Python 3.11+ and curl."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess


def fetch(folder, name, source):
    path = folder / (name + Path(source["url"]).suffix)
    done = path.is_file()
    current = path if done else path.with_suffix(path.suffix + ".part")
    if not done and (not current.exists() or current.stat().st_size < source["bytes"]):
        subprocess.run(["curl", "--fail", "--location", "--retry", "4", "--continue-at", "-",
                        "--output", str(current), source["url"]], check=True)
    with current.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != source["sha256"]:
            raise ValueError(f"Checksum mismatch. Inspect {current} before retrying.")
    if not done:
        current.rename(path)
    print("Verified", path, flush=True)


if __name__ == "__main__":
    sources = json.loads(Path(__file__).with_name("datasets.json").read_text())
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--only", nargs="+", choices=sources)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    for key in args.only or sources:
        fetch(args.folder, key, sources[key])
