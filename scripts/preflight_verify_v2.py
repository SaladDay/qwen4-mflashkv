"""The selected tests used by the 100-issue local replay. This omits the full upstream suite."""
import json
import os
import re

def parse_django_target(t: str):
    # Case 1: "test_method (app.tests.ClassName)" or "Docstring... (app.tests.ClassName)"
    m = re.match(r"^(.*?)\s+\(([A-Za-z_][A-Za-z0-9_.]*)\)$", t.strip())
    if not m:
        return None
    head, mod_cls = m.group(1).strip(), m.group(2).strip()
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", head):
        return mod_cls if mod_cls.endswith("." + head) else f"{mod_cls}.{head}"
    # Docstring format: return ClassName path directly (runs class tests)
    return mod_cls

def parse_test_patch_files(test_patch: str):
    files = []
    for line in test_patch.splitlines():
        if line.startswith("+++ b/"):
            p = line[6:].strip()
            if p not in files:
                files.append(p)
    return files

def build_test_cmd(row, wt_dir):
    repo = row["repo"]
    f2p = json.loads(row["FAIL_TO_PASS"]) if isinstance(row["FAIL_TO_PASS"], str) else row["FAIL_TO_PASS"]
    p2p = json.loads(row["PASS_TO_PASS"]) if isinstance(row["PASS_TO_PASS"], str) else row["PASS_TO_PASS"]

    if repo == "django/django":
        targets = []
        seen = set()
        for t in f2p + p2p[:30]:
            lbl = parse_django_target(t)
            if lbl and lbl not in seen:
                seen.add(lbl)
                targets.append(lbl)
        return ["/opt/sglang/bin/python3", "./tests/runtests.py", "--verbosity", "1", "--settings=test_sqlite", "--parallel", "1"] + targets[:35], {
            "PYTHONPATH": f"{wt_dir}:/swe_local/site"
        }
    elif repo == "sympy/sympy":
        files = [f for f in parse_test_patch_files(row["test_patch"]) if f.endswith(".py")]
        clean_names = [n.split("[")[0] for n in (f2p + p2p[:15]) if n]
        cmd = ["/opt/sglang/bin/python3", "-m", "pytest", "-q", "-p", "no:cacheprovider"] + files
        if clean_names and len(clean_names) <= 25:
            cmd += ["-k", " or ".join(dict.fromkeys(clean_names))]
        return cmd, {"PYTHONPATH": f"{wt_dir}:/swe_local/site", "PYTHONWARNINGS": "ignore"}
    elif repo == "pylint-dev/pylint":
        targets = [t for t in f2p + p2p[:25]]
        return ["/opt/sglang/bin/python3", "-m", "pytest", "-q", "-p", "no:cacheprovider"] + targets, {
            "PYTHONPATH": f"{wt_dir}:/swe_local/site_old:/swe_local/site", "PYTHONWARNINGS": "ignore"
        }
    else:
        targets = [t for t in f2p + p2p[:25]]
        extra_py = f"{wt_dir}/src:{wt_dir}:/swe_local/site_old:/swe_local/site" if os.path.isdir(f"{wt_dir}/src") else f"{wt_dir}:/swe_local/site_old:/swe_local/site"
        return ["/opt/sglang/bin/python3", "-m", "pytest", "-q", "-p", "no:cacheprovider"] + targets, {
            "PYTHONPATH": extra_py, "PYTHONWARNINGS": "ignore"
        }
