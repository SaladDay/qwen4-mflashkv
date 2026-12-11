#!/usr/bin/env python3
"""Host-side NUMA-0 parallel orchestrator for Unified MFlashKV / TriFlashKV
benchmark suites on multi-GPU RTX 5090 nodes (GPUs 0, 1).

Safety & Hardware Hygiene:
  - Leaves higher-indexed GPUs completely untouched.
  - Pins each worker to disjoint NUMA-0 CPU cores via taskset:
      w0 (GPU 0): 16-23,80-87
      w1 (GPU 1): 24-31,88-95
  - Reuses the base worker container (GPU 0) without disturbing MFLASH_BASE_BUNDLE.
  - Spawns isolated temporary containers via /var/tmp/${MFLASH_CONTAINER_PREFIX}_unified_b{wid}
    and cleans them + temporary .bin files in finally:.
  - Serializes timed decode under /nvme_tmp/locks/unified_decode_gate.lock so SSD
    bandwidth remains uncontended during timed_decode.
"""
import argparse
import copy
import fcntl
import json
import os
import subprocess
import sys
import threading
import time

CONTAINER_PREFIX = os.environ.get("MFLASH_CONTAINER_PREFIX", "mflashkv")
BASE_BUNDLE = os.environ.get("MFLASH_BASE_BUNDLE", "/var/tmp/qwen4_bundle")
BASE_CFG = os.path.join(BASE_BUNDLE, "config.json")
BASE_ROOTFS = os.path.join(BASE_BUNDLE, "rootfs")
WORK_HOST_DIR = os.environ.get("MFLASH_WORK_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NVME_HOST_DIR = os.environ.get("MFLASH_NVME_DIR", "/var/tmp/mflashkv_nvme")

STAGING_JSON_HOST = os.path.join(WORK_HOST_DIR, "results/unified_staging_cells.json")
STAGING_JSON_CONT = "/work/results/unified_staging_cells.json"
MATRIX_JSON_HOST = os.path.join(WORK_HOST_DIR, "results/unified_matrix_results.json")
EFF_JSON_HOST = os.path.join(WORK_HOST_DIR, "results/unified_efficiency_results.json")
CELL_LOG_DIR = os.path.join(NVME_HOST_DIR, "unified_bench_logs")
GATE_LOCK_CONT = "/nvme_tmp/locks/unified_decode_gate.lock"
ACTIVE_FLAG_CONT = "/nvme_tmp/locks/active_unified_nvme_decoder"

NUMA0_CPUSETS = {
    0: "16-23,80-87",
    1: "24-31,88-95",
}

CPU_BASES = {
    0: 80,
    1: 88,
}

PREFILL_LOCK_CONT = "/nvme_tmp/locks/prefill_nvme.lock"

WORKER_SPECS = [
    {"wid": 0, "gpu": "0", "cname": f"{CONTAINER_PREFIX}-w0", "reuse_existing": True},
    {"wid": 1, "gpu": "1", "cname": f"{CONTAINER_PREFIX}-w1", "reuse_existing": False},
]

def _worker_env_args(wid: int) -> list[str]:
    return [
        "--env", f"MFLASH_WORKER_ID={wid}",
        "--env", f"MFLASH_CPU_BASE={CPU_BASES[wid]}",
        "--env", "OMP_NUM_THREADS=4",
        "--env", "MKL_NUM_THREADS=4",
        "--env", "OPENBLAS_NUM_THREADS=4",
        "--env", "TORCH_NUM_THREADS=4",
    ]

MATRIX_CTXS = [16384, 32768, 65536, 131072, 262144, 524288, 1048064]
MATRIX_BSS = [1, 2, 4, 8, 16, 32, 64]
SWEEP_32K_BSS = [1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64]


def canonical_key(profile: str, dram_gib: float, ctx: int, bs: int) -> str:
    d_tag = f"{dram_gib:g}"
    return f"{profile}_d{d_tag}_{ctx}x{bs}"


def load_staging() -> dict:
    if not os.path.exists(STAGING_JSON_HOST):
        return {}
    try:
        with open(STAGING_JSON_HOST) as f:
            return json.load(f).get("cells", {})
    except Exception:
        return {}


def save_staging_cell(key: str, payload: dict):
    os.makedirs(os.path.dirname(STAGING_JSON_HOST), exist_ok=True)
    lock_p = STAGING_JSON_HOST + ".lock"
    with open(lock_p, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        data = {"cells": {}}
        if os.path.exists(STAGING_JSON_HOST):
            try:
                with open(STAGING_JSON_HOST) as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                pass
        data.setdefault("cells", {})[key] = payload
        tmp = STAGING_JSON_HOST + f".tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, STAGING_JSON_HOST)
        fcntl.flock(lf, fcntl.LOCK_UN)


def ensure_worker_container(w: dict):
    wid = w["wid"]
    gpu = w["gpu"]
    cname = w["cname"]
    if w["reuse_existing"]:
        chk = subprocess.run(
            ["sudo", "-n", "nvidia-container-runtime", "exec", "--user", "1650:1650", cname, "nvidia-smi", "-L"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True,
        )
        print(f"[setup w{wid}] reuse {cname} (GPU {gpu}, cpus={NUMA0_CPUSETS[wid]}) -> {chk.stdout.strip()}", flush=True)
        return

    bdir = f"/var/tmp/{CONTAINER_PREFIX}_unified_b{wid}"
    subprocess.run(
        ["sudo", "-n", "nvidia-container-runtime", "delete", "-f", cname],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(["sudo", "-n", "rm", "-rf", bdir], check=True)
    subprocess.run(["sudo", "-n", "mkdir", "-p", bdir], check=True)

    raw_cfg = subprocess.check_output(["sudo", "-n", "cat", BASE_CFG], text=True)
    cfg = json.loads(raw_cfg)
    cfg2 = copy.deepcopy(cfg)
    cfg2["root"]["path"] = BASE_ROOTFS
    env = [
        e for e in cfg2["process"]["env"]
        if not e.startswith((
            "NVIDIA_VISIBLE_DEVICES=", "MFLASH_WORKER_ID=", "MFLASH_CPU_BASE=",
            "OMP_NUM_THREADS=", "MKL_NUM_THREADS=", "OPENBLAS_NUM_THREADS=", "TORCH_NUM_THREADS=",
        ))
    ]
    env.append(f"NVIDIA_VISIBLE_DEVICES={gpu}")
    env.append(f"MFLASH_WORKER_ID={wid}")
    env.append(f"MFLASH_CPU_BASE={CPU_BASES[wid]}")
    env.append("OMP_NUM_THREADS=4")
    env.append("MKL_NUM_THREADS=4")
    env.append("OPENBLAS_NUM_THREADS=4")
    env.append("TORCH_NUM_THREADS=4")
    cfg2["process"]["env"] = env
    subprocess.run(
        ["sudo", "-n", "tee", os.path.join(bdir, "config.json")],
        input=json.dumps(cfg2, indent=2), text=True, stdout=subprocess.DEVNULL, check=True,
    )
    subprocess.run(
        ["sudo", "-n", "nvidia-container-runtime", "run", "-d", "--bundle", bdir, cname],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    chk = subprocess.run(
        ["sudo", "-n", "nvidia-container-runtime", "exec", "--user", "1650:1650", cname, "nvidia-smi", "-L"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True,
    )
    print(f"[setup w{wid}] spawned {cname} (GPU {gpu}, cpus={NUMA0_CPUSETS[wid]}) -> {chk.stdout.strip()}", flush=True)


def cleanup_worker(w: dict):
    wid = w["wid"]
    cname = w["cname"]
    ssd_host = os.path.join(NVME_HOST_DIR, f"unified_w{wid}.bin")
    if os.path.exists(ssd_host):
        try:
            os.remove(ssd_host)
            print(f"[cleanup w{wid}] removed {ssd_host}", flush=True)
        except OSError as exc:
            print(f"[cleanup w{wid}] warn {ssd_host}: {exc}", flush=True)
    if not w["reuse_existing"]:
        subprocess.run(
            ["sudo", "-n", "nvidia-container-runtime", "delete", "-f", cname],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        bdir = f"/var/tmp/{CONTAINER_PREFIX}_unified_b{wid}"
        subprocess.run(["sudo", "-n", "rm", "-rf", bdir], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[cleanup w{wid}] deleted {cname} and {bdir}", flush=True)


def hbm_ladder_for_cell(profile: str, ctx: int, bs: int, dram_gib: float) -> list[tuple[int, bool]]:
    """Return [(hbm_slots, pool4x), ...] attempts in priority order."""
    live_toks = ctx * bs
    if dram_gib <= 0.1:
        if bs <= 32 and live_toks <= 2162688:
            return [(624640, False), (320000, False), (160000, False), (64000, False)]
        return [(320000, False), (160000, False), (64000, False)]

    if profile == "approx-int4":
        if live_toks > 2500000:
            # Try standard 320B first if <=4.5M and ctx<=262K, then fall back to Pool-4x (45B/tok)
            attempts = []
            if live_toks <= 4500000:
                attempts.extend([(160000, False), (64000, False)])
            if ctx <= 262144:
                attempts.extend([(200000, True), (120000, True), (64000, True)])
            return attempts if attempts else [(64000, False)]
        if bs <= 32 and live_toks <= 2162688:
            return [(624640, False), (260000, False), (160000, False), (64000, False)]
        return [(200000, False), (120000, False), (64000, False)]

    # exact / approx-fp8
    if bs <= 32 and live_toks <= 2162688:
        return [(624640, False), (320000, False), (160000, False), (64000, False)]
    if bs in (40, 48) or (live_toks > 2162688 and bs <= 16):
        return [(320000, False), (160000, False), (64000, False)]
    return [(160000, False), (64000, False)]


def run_single_cell(wid: int, cname: str, profile: str, dram_gib: float, ctx: int, bs: int, policy: str = "clock", max_gap_p2: int = 1) -> dict:
    key = canonical_key(profile, dram_gib, ctx, bs)
    existing = load_staging().get(key)
    if existing and existing.get("status") in ("OK", "CUDA_OOM"):
        print(f"[w{wid}] SKIP {key} ({existing['status']})", flush=True)
        return existing

    ssd_cont = f"/nvme_tmp/unified_w{wid}.bin"
    ssd_host = os.path.join(NVME_HOST_DIR, f"unified_w{wid}.bin")
    ladder = hbm_ladder_for_cell(profile, ctx, bs, dram_gib)
    log_path = os.path.join(CELL_LOG_DIR, f"{key}.log")
    cpuset = NUMA0_CPUSETS[wid]

    t0 = time.time()
    print(f"[w{wid}] START {key} ladder={ladder}", flush=True)
    with open(log_path, "w") as lf:
        for idx, (hbm_slots, use_p4x) in enumerate(ladder):
            is_last = (idx == len(ladder) - 1)
            cmd = [
                "sudo", "-n", "nvidia-container-runtime", "exec",
                "--user", "1650:1650",
            ] + _worker_env_args(wid) + [
                cname,
                "taskset", "-c", cpuset,
                "python3", "-u", "/work/bench/bench_unified_engine.py",
                "--profile", profile,
                "--dram-gib", str(dram_gib),
                "--policy", policy,
                "--max-gap-p2", str(max_gap_p2),
                "--ctx", str(ctx),
                "--bs", str(bs),
                "--hbm-slots", str(hbm_slots),
                "--ssd-path", ssd_cont,
                "--out-json", STAGING_JSON_CONT,
                "--json-section", "cells",
                "--cell-key", key,
                "--gate-lock", GATE_LOCK_CONT,
                "--active-decoder-flag", ACTIVE_FLAG_CONT,
                "--prefill-lock", PREFILL_LOCK_CONT,
            ]
            if use_p4x:
                cmd.append("--pool4x")
            if is_last:
                cmd.append("--record-oom")
            lf.write(f"\n=== TRY hbm_slots={hbm_slots} pool4x={use_p4x} (last={is_last}) ===\n")
            lf.flush()
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
            if proc.returncode == 0:
                break
            if proc.returncode == 42:
                continue
            break

    rec = load_staging().get(key, {"status": "UNKNOWN"})
    dt = time.time() - t0
    print(
        f"[w{wid}] DONE  {key} in {dt:.1f}s status={rec.get('status')} "
        f"tot={rec.get('total_tps', '-')} route={rec.get('active_route', '-')} "
        f"p4x={rec.get('pool4x', False)} vram={rec.get('vram_used_mib', '-')}",
        flush=True,
    )
    time.sleep(2.0)
    return rec


def run_column_task(wid: int, cname: str, profile: str, dram_gib: float, ctx: int, bs_list: list[int], stop_on_oom: bool = True, max_gap_p2: int = 1):
    oom_bs = None
    for bs in bs_list:
        key = canonical_key(profile, dram_gib, ctx, bs)
        if oom_bs is not None and stop_on_oom:
            if key not in load_staging():
                save_staging_cell(key, {
                    "cell_key": key,
                    "seq_len": ctx,
                    "bs": bs,
                    "dram_gib": dram_gib,
                    "profile": profile,
                    "pool4x": False,
                    "status": "CUDA_OOM",
                    "inferred_from_smaller_oom": oom_bs,
                    "live_kv_tokens": bs * ctx,
                    "qsa_kv_gb": (bs * ctx * 10240) / 1e9,
                })
            continue
        rec = run_single_cell(wid, cname, profile, dram_gib, ctx, bs, max_gap_p2=max_gap_p2)
        if rec.get("status") == "CUDA_OOM" and stop_on_oom:
            oom_bs = bs


def run_batch_sweep_if_small(wid: int, cname: str, profile: str, dram_gib: float, ctxs: list[int], bss: list[int], hbm_slots: int, policy: str = "clock", max_gap_p2: int = 1):
    """Run a list of small/safe cells in a single SGLang process to avoid repeated 110s model reloads."""
    pending = []
    cells = load_staging()
    for c in ctxs:
        for b in bss:
            k = canonical_key(profile, dram_gib, c, b)
            if cells.get(k, {}).get("status") != "OK":
                pending.append((c, b, k))
    if not pending:
        return

    ssd_cont = f"/nvme_tmp/unified_w{wid}.bin"
    log_path = os.path.join(CELL_LOG_DIR, f"batch_{profile}_d{dram_gib:g}_{ctxs[0]}x{bss[0]}.log")
    cpuset = NUMA0_CPUSETS[wid]
    # Run in temp section and promote each cell under canonical_key
    tmp_sec = f"batch_{wid}"
    cmd = [
        "sudo", "-n", "nvidia-container-runtime", "exec",
        "--user", "1650:1650",
    ] + _worker_env_args(wid) + [
        cname,
        "taskset", "-c", cpuset,
        "python3", "-u", "/work/bench/bench_unified_engine.py",
        "--profile", profile,
        "--dram-gib", str(dram_gib),
        "--policy", policy,
        "--max-gap-p2", str(max_gap_p2),
        "--ctx-list", ",".join(str(x) for x in sorted(set(c for c, _, _ in pending))),
        "--bs-list", ",".join(str(x) for x in sorted(set(b for _, b, _ in pending))),
        "--hbm-slots", str(hbm_slots),
        "--ssd-path", ssd_cont,
        "--out-json", STAGING_JSON_CONT,
        "--json-section", tmp_sec,
        "--gate-lock", GATE_LOCK_CONT,
        "--active-decoder-flag", ACTIVE_FLAG_CONT,
        "--prefill-lock", PREFILL_LOCK_CONT,
    ]
    print(f"[w{wid}] BATCH {profile} d={dram_gib}G ctxs={ctxs} bss={bss} hbm={hbm_slots}", flush=True)
    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)

    with open(STAGING_JSON_HOST) as f:
        st_data = json.load(f)
    batch_map = st_data.get(tmp_sec, {})
    for c, b, k in pending:
        raw_k = f"{c}x{b}"
        if raw_k in batch_map:
            rec = batch_map[raw_k]
            rec["cell_key"] = k
            save_staging_cell(k, rec)
    if proc.returncode != 0:
        print(f"[w{wid}] WARN batch exited rc={proc.returncode}, falling back to single-cell for any missing", flush=True)
        for c, b, k in pending:
            if load_staging().get(k, {}).get("status") != "OK":
                run_single_cell(wid, cname, profile, dram_gib, c, b, policy=policy, max_gap_p2=max_gap_p2)


def export_final_jsons():
    """Assemble results/unified_matrix_results.json and results/unified_efficiency_results.json
    matching the pure 2-tier (dram_gib=0.0) schema consumed by scripts/plot_unified_results.py.
    """
    cells = load_staging()

    matrix_out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dram_gib": 0.0,
        "unified_exact": {},
        "unified_approx": {},
    }
    for prof_key, prof_name in [("unified_exact", "exact"), ("unified_approx", "approx-fp8")]:
        for c in MATRIX_CTXS:
            for b in MATRIX_BSS:
                sk = canonical_key(prof_name, 0.0, c, b)
                if sk in cells:
                    matrix_out[prof_key][f"{c}x{b}"] = cells[sk]

    eff_out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dram_gib": 0.0,
        "unified_exact_0g": {"w2_32k_concurrency": [], "w3_bs1_ctx": []},
        "unified_approx_0g": {"w2_32k_concurrency": [], "w3_bs1_ctx": []},
    }
    for eff_key, prof_name, dgib in [
        ("unified_exact_0g", "exact", 0.0),
        ("unified_approx_0g", "approx-fp8", 0.0),
    ]:
        for b in SWEEP_32K_BSS:
            sk = canonical_key(prof_name, dgib, 32768, b)
            if sk in cells:
                eff_out[eff_key]["w2_32k_concurrency"].append(cells[sk])
        for c in MATRIX_CTXS:
            sk = canonical_key(prof_name, dgib, c, 1)
            if sk in cells:
                eff_out[eff_key]["w3_bs1_ctx"].append(cells[sk])

    for path, obj in [(MATRIX_JSON_HOST, matrix_out), (EFF_JSON_HOST, eff_out)]:
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, path)
        print(f"Exported {path}", flush=True)


def run_phase_b_gate():
    """Phase B Step 1: Parallel Parity + v10 Floor + approx-int4 NIAH Gate across GPUs 0-3."""
    os.makedirs(NVME_HOST_DIR, exist_ok=True)
    os.makedirs(os.path.join(NVME_HOST_DIR, "locks"), exist_ok=True)
    os.makedirs(CELL_LOG_DIR, exist_ok=True)
    gate_json_cont = "/work/results/unified_parity_gate.json"
    gate_json_host = os.path.join(WORK_HOST_DIR, "results/unified_parity_gate.json")
    active_flag = os.path.join(NVME_HOST_DIR, "locks", "active_unified_nvme_decoder")
    if os.path.exists(active_flag):
        os.remove(active_flag)

    def _exec(wid: int, cname: str, extra_args: list[str], log_name: str):
        ssd_cont = f"/nvme_tmp/unified_gate_w{wid}.bin"
        cmd = [
            "sudo", "-n", "nvidia-container-runtime", "exec", "--user", "1650:1650",
        ] + _worker_env_args(wid) + [
            cname, "taskset", "-c", NUMA0_CPUSETS[wid],
            "python3", "-u", "/work/bench/bench_unified_engine.py",
            "--ssd-path", ssd_cont,
            "--out-json", gate_json_cont,
        ] + extra_args
        log_p = os.path.join(CELL_LOG_DIR, log_name)
        print(f"[gate w{wid}] START {log_name}", flush=True)
        with open(log_p, "w") as lf:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
        print(f"[gate w{wid}] DONE  {log_name} rc={proc.returncode}", flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Gate step {log_name} failed rc={proc.returncode} (see {log_p})")
        time.sleep(2.0)

    try:
        for w in WORKER_SPECS:
            ensure_worker_container(w)

        def gw0():
            _exec(0, WORKER_SPECS[0]["cname"], ["--profile", "exact", "--parity-check", "--parity-mode", "cg", "--dram-gib", "0.0", "--use-exact-la"], "gate_cg_v0_la.log")
            _exec(0, WORKER_SPECS[0]["cname"], ["--profile", "exact", "--parity-check", "--parity-mode", "shadow"], "gate_shadow.log")
            _exec(0, WORKER_SPECS[0]["cname"], ["--profile", "exact", "--dram-gib", "0.0", "--ctx", "32768", "--bs", "32", "--hbm-slots", "624640", "--cell-key", "floor_exact_32Kx32_v0", "--gate-lock", GATE_LOCK_CONT, "--active-decoder-flag", ACTIVE_FLAG_CONT, "--prefill-lock", PREFILL_LOCK_CONT], "gate_floor_32k_v0.log")
            _exec(0, WORKER_SPECS[0]["cname"], ["--profile", "exact", "--dram-gib", "0.0", "--ctx", "1048064", "--bs", "1", "--hbm-slots", "624640", "--cell-key", "floor_exact_1Mx1_v0", "--gate-lock", GATE_LOCK_CONT, "--active-decoder-flag", ACTIVE_FLAG_CONT, "--prefill-lock", PREFILL_LOCK_CONT], "gate_floor_1m_exact_v0.log")

        def gw1():
            time.sleep(25.0)
            _exec(1, WORKER_SPECS[1]["cname"], ["--profile", "approx-fp8", "--dram-gib", "0.0", "--ctx", "32768", "--bs", "32", "--hbm-slots", "624640", "--max-gap-p2", "1", "--cell-key", "floor_approx_32Kx32_v0_gap1", "--gate-lock", GATE_LOCK_CONT, "--active-decoder-flag", ACTIVE_FLAG_CONT, "--prefill-lock", PREFILL_LOCK_CONT], "gate_approx_32k_v0_gap1.log")
            _exec(1, WORKER_SPECS[1]["cname"], ["--profile", "approx-fp8", "--dram-gib", "0.0", "--ctx", "32768", "--bs", "32", "--hbm-slots", "624640", "--max-gap-p2", "0", "--cell-key", "floor_approx_32Kx32_v0_gap0", "--gate-lock", GATE_LOCK_CONT, "--active-decoder-flag", ACTIVE_FLAG_CONT, "--prefill-lock", PREFILL_LOCK_CONT], "gate_approx_32k_v0_gap0.log")
            _exec(1, WORKER_SPECS[1]["cname"], ["--profile", "approx-fp8", "--dram-gib", "0.0", "--ctx", "1048064", "--bs", "1", "--hbm-slots", "624640", "--max-gap-p2", "1", "--cell-key", "floor_approx_1Mx1_v0", "--gate-lock", GATE_LOCK_CONT, "--active-decoder-flag", ACTIVE_FLAG_CONT, "--prefill-lock", PREFILL_LOCK_CONT], "gate_floor_1m_approx_v0.log")
            _exec(1, WORKER_SPECS[1]["cname"], ["--profile", "approx-fp8", "--dram-gib", "0.0", "--parity-check"], "gate_approx_niah.log")

        errs = []
        def _wrap(fn):
            try:
                fn()
            except Exception as exc:
                errs.append(repr(exc))

        threads = [threading.Thread(target=_wrap, args=(fn,)) for fn in (gw0, gw1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errs:
            raise RuntimeError(f"Parity/Floor gate failures: {errs}")
        print(f"=== PARITY & FLOOR GATE COMPLETED -> {gate_json_host} ===", flush=True)
    finally:
        for w in WORKER_SPECS:
            gate_bin = os.path.join(NVME_HOST_DIR, f"unified_gate_w{w['wid']}.bin")
            if os.path.exists(gate_bin):
                try:
                    os.remove(gate_bin)
                except OSError:
                    pass
            cleanup_worker(w)
        if os.path.exists(active_flag):
            try:
                os.remove(active_flag)
            except OSError:
                pass


def run_suite_jobs(mode: str, approx_gap_p2: int = 1):
    os.makedirs(NVME_HOST_DIR, exist_ok=True)
    os.makedirs(os.path.join(NVME_HOST_DIR, "locks"), exist_ok=True)
    os.makedirs(CELL_LOG_DIR, exist_ok=True)
    active_flag = os.path.join(NVME_HOST_DIR, "locks", "active_unified_nvme_decoder")
    if os.path.exists(active_flag):
        os.remove(active_flag)

    try:
        for w in WORKER_SPECS:
            ensure_worker_container(w)

        if mode in ("matrix", "all"):
            # Run Suite 1 (7x7 Exact + Approx @ 0.0 GiB Pure 2-Tier) across 2 GPUs (staggered 25s) in parallel!
            def job_w0():
                run_batch_sweep_if_small(0, WORKER_SPECS[0]["cname"], "exact", 0.0, [16384, 32768, 65536, 131072, 262144, 524288, 1048064], [1], 624640)
                run_batch_sweep_if_small(0, WORKER_SPECS[0]["cname"], "exact", 0.0, [16384], [2, 4, 8, 16, 32], 624640)
                run_column_task(0, WORKER_SPECS[0]["cname"], "exact", 0.0, 16384, [64])
                run_batch_sweep_if_small(0, WORKER_SPECS[0]["cname"], "exact", 0.0, [32768], [2, 4, 8, 16, 32], 624640)
                run_column_task(0, WORKER_SPECS[0]["cname"], "exact", 0.0, 32768, [64])
                run_column_task(0, WORKER_SPECS[0]["cname"], "exact", 0.0, 65536, [2, 4, 8, 16, 32, 64])
                run_column_task(0, WORKER_SPECS[0]["cname"], "exact", 0.0, 131072, [2, 4, 8, 16, 32, 64])
                run_column_task(0, WORKER_SPECS[0]["cname"], "exact", 0.0, 262144, [2, 4, 8, 16, 32])
                run_column_task(0, WORKER_SPECS[0]["cname"], "exact", 0.0, 524288, [2, 4, 8, 16])
                run_column_task(0, WORKER_SPECS[0]["cname"], "exact", 0.0, 1048064, [2, 4, 8])

            def job_w1():
                time.sleep(25.0)
                run_batch_sweep_if_small(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, [16384, 32768, 65536, 131072, 262144, 524288, 1048064], [1], 624640, max_gap_p2=approx_gap_p2)
                run_batch_sweep_if_small(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, [16384], [2, 4, 8, 16, 32], 624640, max_gap_p2=approx_gap_p2)
                run_column_task(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, 16384, [64], max_gap_p2=approx_gap_p2)
                run_batch_sweep_if_small(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, [32768], [2, 4, 8, 16, 32], 624640, max_gap_p2=approx_gap_p2)
                run_column_task(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, 32768, [64], max_gap_p2=approx_gap_p2)
                run_column_task(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, 65536, [2, 4, 8, 16, 32, 64], max_gap_p2=approx_gap_p2)
                run_column_task(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, 131072, [2, 4, 8, 16, 32, 64], max_gap_p2=approx_gap_p2)
                run_column_task(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, 262144, [2, 4, 8, 16, 32], max_gap_p2=approx_gap_p2)
                run_column_task(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, 524288, [2, 4, 8, 16], max_gap_p2=approx_gap_p2)
                run_column_task(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, 1048064, [2, 4, 8], max_gap_p2=approx_gap_p2)

            threads = [threading.Thread(target=fn) for fn in (job_w0, job_w1)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            export_final_jsons()

        if mode in ("efficiency", "all"):
            # Run Suite 2 extra 32K concurrency points ([12, 20, 24, 40, 48, 56]) @ 0.0 GiB across 2 GPUs!
            def eff_w0():
                run_batch_sweep_if_small(0, WORKER_SPECS[0]["cname"], "exact", 0.0, [32768], [12, 20, 24], 624640)
                run_column_task(0, WORKER_SPECS[0]["cname"], "exact", 0.0, 32768, [40, 48, 56], stop_on_oom=True)

            def eff_w1():
                if mode == "efficiency":
                    time.sleep(25.0)
                run_batch_sweep_if_small(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, [32768], [12, 20, 24], 624640, max_gap_p2=approx_gap_p2)
                run_column_task(1, WORKER_SPECS[1]["cname"], "approx-fp8", 0.0, 32768, [40, 48, 56], stop_on_oom=True, max_gap_p2=approx_gap_p2)

            threads = [threading.Thread(target=fn) for fn in (eff_w0, eff_w1)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            export_final_jsons()

    finally:
        for w in WORKER_SPECS:
            cleanup_worker(w)
        if os.path.exists(active_flag):
            try:
                os.remove(active_flag)
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Unified MFlashKV / TriFlashKV 4-GPU Orchestrator")
    parser.add_argument("--mode", choices=["parity", "matrix", "efficiency", "all", "export"], required=True)
    parser.add_argument("--approx-gap-p2", type=int, default=1)
    args = parser.parse_args()

    if args.mode == "export":
        export_final_jsons()
    elif args.mode == "parity":
        run_phase_b_gate()
    else:
        run_suite_jobs(args.mode, approx_gap_p2=args.approx_gap_p2)


if __name__ == "__main__":
    main()
