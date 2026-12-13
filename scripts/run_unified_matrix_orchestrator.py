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
NGRAM_SSD_CONT = "/nvme_tmp/ple_table/qwen4_ngram_fp8.bin"
NGRAM_CACHE_MIB = 512
DEFAULT_DRAM_KV_GIB = 7.5
HEAVY_DISK_LOCK = threading.Lock()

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
MATRIX_BSS = [1, 2, 4, 8, 16, 32, 64, 96]
MATRIX_1M_EXTRA_BSS = [10, 12]
SWEEP_32K_BSS = [1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 72, 80, 96]


def canonical_key(dram_gib: float, ctx: int, bs: int, no_lookahead: bool = False) -> str:
    d_tag = f"{dram_gib:g}"
    la_tag = "_m0" if no_lookahead else ""
    return f"unified_d{d_tag}{la_tag}_{ctx}x{bs}"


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


def hbm_ladder_for_cell(ctx: int, bs: int) -> list[int]:
    """Return [hbm_slots, ...] attempts for unified 3-tier FP8 engine."""
    live_toks = ctx * bs
    if live_toks <= 1_050_000:
        return [680960, 624640, 320000]
    if live_toks <= 4_500_000:
        return [480000, 448000, 384000, 320000, 160000, 65536]
    return [160000, 96000, 65536, 32768]


def _unlink_worker_ssd(ssd_host: str, wid: int, reason: str):
    if os.path.exists(ssd_host):
        try:
            os.remove(ssd_host)
            print(f"[disk w{wid}] unlinked {ssd_host} ({reason})", flush=True)
        except OSError as exc:
            print(f"[disk w{wid}] warn unlink {ssd_host}: {exc}", flush=True)


def run_single_cell(
    wid: int,
    cname: str,
    dram_gib: float,
    ctx: int,
    bs: int,
    max_gap: int = 1,
    no_lookahead: bool = False,
    ngram_ssd_path: str = NGRAM_SSD_CONT,
    ngram_cache_mib: int = NGRAM_CACHE_MIB,
) -> dict:
    key = canonical_key(dram_gib, ctx, bs, no_lookahead=no_lookahead)
    existing = load_staging().get(key)
    if existing and existing.get("status") in ("OK", "CUDA_OOM"):
        print(f"[w{wid}] SKIP {key} ({existing['status']})", flush=True)
        return existing

    ssd_cont = f"/nvme_tmp/unified_w{wid}.bin"
    ssd_host = os.path.join(NVME_HOST_DIR, f"unified_w{wid}.bin")
    ladder = hbm_ladder_for_cell(ctx, bs)
    log_path = os.path.join(CELL_LOG_DIR, f"{key}.log")
    cpuset = NUMA0_CPUSETS[wid]
    live_toks = ctx * bs
    heavy_disk = live_toks >= 8_000_000
    unlink_after = live_toks >= 4_194_304

    t0 = time.time()
    print(f"[w{wid}] START {key} ladder={ladder}", flush=True)

    def _run_attempts():
        with open(log_path, "w") as lf:
            for idx, hbm_slots in enumerate(ladder):
                is_last = (idx == len(ladder) - 1)
                cmd = [
                    "sudo", "-n", "nvidia-container-runtime", "exec",
                    "--user", "1650:1650",
                ] + _worker_env_args(wid) + [
                    cname,
                    "taskset", "-c", cpuset,
                    "python3", "-u", "/work/scripts/bench_unified_engine.py",
                    "--dram-gib", str(dram_gib),
                    "--max-gap", str(max_gap),
                    "--ctx", str(ctx),
                    "--bs", str(bs),
                    "--hbm-slots", str(hbm_slots),
                    "--ngram-ssd-path", ngram_ssd_path,
                    "--ngram-cache-mib", str(ngram_cache_mib),
                    "--ssd-path", ssd_cont,
                    "--out-json", STAGING_JSON_CONT,
                    "--json-section", "cells",
                    "--cell-key", key,
                    "--gate-lock", GATE_LOCK_CONT,
                    "--active-decoder-flag", ACTIVE_FLAG_CONT,
                    "--prefill-lock", PREFILL_LOCK_CONT,
                ]
                if no_lookahead:
                    cmd.append("--no-lookahead")
                if is_last:
                    cmd.append("--record-oom")
                lf.write(f"\n=== TRY hbm_slots={hbm_slots} (last={is_last}) ===\n")
                lf.flush()
                proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
                if proc.returncode == 0:
                    break
                if proc.returncode == 42:
                    continue
                break

    if heavy_disk:
        with HEAVY_DISK_LOCK:
            try:
                _run_attempts()
            finally:
                _unlink_worker_ssd(ssd_host, wid, f"live_toks={live_toks}")
    else:
        try:
            _run_attempts()
        finally:
            if unlink_after:
                _unlink_worker_ssd(ssd_host, wid, f"live_toks={live_toks}")

    rec = load_staging().get(key, {"status": "UNKNOWN"})
    dt = time.time() - t0
    print(
        f"[w{wid}] DONE  {key} in {dt:.1f}s status={rec.get('status')} "
        f"tot={rec.get('total_tps', '-')} tier={rec.get('active_tier', '-')} "
        f"vram={rec.get('vram_used_mib', '-')} rss={rec.get('host_rss_gib', '-')}",
        flush=True,
    )
    time.sleep(2.0)
    return rec


def run_column_task(
    wid: int,
    cname: str,
    dram_gib: float,
    ctx: int,
    bs_list: list[int],
    stop_on_oom: bool = True,
    max_gap: int = 1,
    no_lookahead: bool = False,
    ngram_ssd_path: str = NGRAM_SSD_CONT,
    ngram_cache_mib: int = NGRAM_CACHE_MIB,
):
    oom_bs = None
    bs8_ok = False
    for bs in bs_list:
        key = canonical_key(dram_gib, ctx, bs, no_lookahead=no_lookahead)
        if oom_bs is not None and stop_on_oom:
            if key not in load_staging():
                save_staging_cell(key, {
                    "cell_key": key,
                    "seq_len": ctx,
                    "bs": bs,
                    "dram_gib": dram_gib,
                    "use_lookahead": not no_lookahead,
                    "status": "CUDA_OOM",
                    "inferred_from_smaller_oom": oom_bs,
                    "live_kv_tokens": bs * ctx,
                    "qsa_kv_gb": (bs * ctx * 10240) / 1e9,
                })
            continue
        rec = run_single_cell(
            wid, cname, dram_gib, ctx, bs,
            max_gap=max_gap, no_lookahead=no_lookahead,
            ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib,
        )
        if bs == 8 and rec.get("status") == "OK":
            bs8_ok = True
        if rec.get("status") == "CUDA_OOM":
            if ctx == 1048064 and bs == 16 and bs8_ok:
                for pbs in MATRIX_1M_EXTRA_BSS:
                    prec = run_single_cell(
                        wid, cname, dram_gib, ctx, pbs,
                        max_gap=max_gap, no_lookahead=no_lookahead,
                        ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib,
                    )
                    if prec.get("status") == "CUDA_OOM":
                        break
            if stop_on_oom:
                oom_bs = bs


def run_batch_sweep_if_small(
    wid: int,
    cname: str,
    dram_gib: float,
    ctxs: list[int],
    bss: list[int],
    hbm_slots: int,
    max_gap: int = 1,
    no_lookahead: bool = False,
    ngram_ssd_path: str = NGRAM_SSD_CONT,
    ngram_cache_mib: int = NGRAM_CACHE_MIB,
):
    """Run a list of small/safe cells in a single SGLang process to avoid repeated 110s model reloads."""
    pending = []
    cells = load_staging()
    for c in ctxs:
        for b in bss:
            k = canonical_key(dram_gib, c, b, no_lookahead=no_lookahead)
            if cells.get(k, {}).get("status") != "OK":
                pending.append((c, b, k))
    if not pending:
        return

    ssd_cont = f"/nvme_tmp/unified_w{wid}.bin"
    la_tag = "m0" if no_lookahead else "m3"
    log_path = os.path.join(CELL_LOG_DIR, f"batch_d{dram_gib:g}_{la_tag}_{ctxs[0]}x{bss[0]}.log")
    cpuset = NUMA0_CPUSETS[wid]
    tmp_sec = f"batch_{wid}"
    cmd = [
        "sudo", "-n", "nvidia-container-runtime", "exec",
        "--user", "1650:1650",
    ] + _worker_env_args(wid) + [
        cname,
        "taskset", "-c", cpuset,
        "python3", "-u", "/work/scripts/bench_unified_engine.py",
        "--dram-gib", str(dram_gib),
        "--max-gap", str(max_gap),
        "--ctx-list", ",".join(str(x) for x in sorted(set(c for c, _, _ in pending))),
        "--bs-list", ",".join(str(x) for x in sorted(set(b for _, b, _ in pending))),
        "--hbm-slots", str(hbm_slots),
        "--ngram-ssd-path", ngram_ssd_path,
        "--ngram-cache-mib", str(ngram_cache_mib),
        "--ssd-path", ssd_cont,
        "--out-json", STAGING_JSON_CONT,
        "--json-section", tmp_sec,
        "--gate-lock", GATE_LOCK_CONT,
        "--active-decoder-flag", ACTIVE_FLAG_CONT,
        "--prefill-lock", PREFILL_LOCK_CONT,
    ]
    if no_lookahead:
        cmd.append("--no-lookahead")
    print(f"[w{wid}] BATCH d={dram_gib}G la={not no_lookahead} ctxs={ctxs} bss={bss} hbm={hbm_slots}", flush=True)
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
                run_single_cell(
                    wid, cname, dram_gib, c, b,
                    max_gap=max_gap, no_lookahead=no_lookahead,
                    ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib,
                )


def export_final_jsons(dram_kv_gib: float = DEFAULT_DRAM_KV_GIB, ngram_cache_mib: int = NGRAM_CACHE_MIB):
    """Assemble results/unified_matrix_results.json and results/unified_efficiency_results.json."""
    cells = load_staging()
    total_dram_gib = round(dram_kv_gib + ngram_cache_mib / 1024.0, 2)

    matrix_out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dram_gib": total_dram_gib,
        "dram_kv_gib": dram_kv_gib,
        "ngram_cache_mib": ngram_cache_mib,
        "unified": {},
    }
    for c in MATRIX_CTXS:
        bss_for_c = sorted(set(MATRIX_BSS + (MATRIX_1M_EXTRA_BSS if c == 1048064 else [])))
        for b in bss_for_c:
            sk = canonical_key(dram_kv_gib, c, b)
            if sk in cells:
                matrix_out["unified"][f"{c}x{b}"] = cells[sk]

    eff_out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dram_gib": total_dram_gib,
        "dram_kv_gib": dram_kv_gib,
        "ngram_cache_mib": ngram_cache_mib,
        "unified_8g": {"w2_32k_concurrency": [], "w3_bs1_ctx": []},
    }
    for b in SWEEP_32K_BSS:
        sk = canonical_key(dram_kv_gib, 32768, b)
        if sk in cells:
            eff_out["unified_8g"]["w2_32k_concurrency"].append(cells[sk])
    for c in MATRIX_CTXS:
        sk = canonical_key(dram_kv_gib, c, 1)
        if sk in cells:
            eff_out["unified_8g"]["w3_bs1_ctx"].append(cells[sk])

    for path, obj in [(MATRIX_JSON_HOST, matrix_out), (EFF_JSON_HOST, eff_out)]:
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, path)
        print(f"Exported {path}", flush=True)


def run_phase_b_gate(
    dram_kv_gib: float = DEFAULT_DRAM_KV_GIB,
    ngram_ssd_path: str = NGRAM_SSD_CONT,
    ngram_cache_mib: int = NGRAM_CACHE_MIB,
    max_gap: int = 1,
):
    """Gate: Unified Floors, Spillover, 8.39M Smoke & NIAH across GPUs 0-1."""
    os.makedirs(NVME_HOST_DIR, exist_ok=True)
    os.makedirs(os.path.join(NVME_HOST_DIR, "locks"), exist_ok=True)
    os.makedirs(CELL_LOG_DIR, exist_ok=True)
    gate_json_cont = "/work/results/unified_parity_gate.json"
    gate_json_host = os.path.join(WORK_HOST_DIR, "results/unified_parity_gate.json")
    active_flag = os.path.join(NVME_HOST_DIR, "locks", "active_unified_nvme_decoder")
    if os.path.exists(active_flag):
        os.remove(active_flag)

    def _exec(
        wid: int,
        cname: str,
        extra_args: list[str],
        log_name: str,
        heavy_disk: bool = False,
        use_ngram: bool = True,
        ladder: list[int] | None = None,
        skip_if_key: str = "",
    ):
        if skip_if_key and os.path.exists(gate_json_host):
            try:
                with open(gate_json_host) as f:
                    gd = json.load(f)
                entry = gd.get(skip_if_key)
                valid_skip = False
                if isinstance(entry, dict):
                    if skip_if_key.startswith("niah_"):
                        dets = entry.get("details") or []
                        valid_skip = (
                            bool(entry.get("all_passed", False))
                            and entry.get("timeout_failures", 1) == 0
                            and len(dets) > 0
                            and all(
                                d.get("ok") is True
                                and d.get("timeout_flag", 1) == 0
                                and (
                                    not use_ngram
                                    or (d.get("ngram_attached", 0) == 1 and d.get("ngram_timeout_flag", 1) == 0)
                                )
                                for d in dets
                            )
                        )
                    else:
                        st_e = entry.get("stats") or {}
                        cold_e = entry.get("cold_stats")
                        cold_ok = isinstance(cold_e, dict) and (
                            cold_e.get("timeout_flag", 1) == 0
                            and (
                                not use_ngram
                                or (
                                    isinstance(cold_e.get("ngram"), dict)
                                    and cold_e["ngram"].get("attached", 0) == 1
                                    and cold_e["ngram"].get("timeout_flag", 1) == 0
                                )
                            )
                        )
                        valid_skip = (
                            entry.get("status") == "OK"
                            and cold_ok
                            and st_e.get("timeout_flag", 1) == 0
                            and (
                                not use_ngram
                                or (
                                    isinstance(st_e.get("ngram"), dict)
                                    and st_e["ngram"].get("attached", 0) == 1
                                    and st_e["ngram"].get("timeout_flag", 1) == 0
                                )
                            )
                        )
                if valid_skip:
                    print(f"[gate w{wid}] SKIP {log_name} ({skip_if_key} validated)", flush=True)
                    return
            except Exception:
                pass
        ssd_cont = f"/nvme_tmp/unified_gate_w{wid}.bin"
        ssd_host = os.path.join(NVME_HOST_DIR, f"unified_gate_w{wid}.bin")
        attempts = ladder if ladder is not None else [None]
        log_p = os.path.join(CELL_LOG_DIR, log_name)
        print(f"[gate w{wid}] START {log_name} attempts={attempts}", flush=True)

        def _do():
            rc = 1
            with open(log_p, "w") as lf:
                for hbm_s in attempts:
                    cmd = [
                        "sudo", "-n", "nvidia-container-runtime", "exec", "--user", "1650:1650",
                    ] + _worker_env_args(wid) + [
                        cname, "taskset", "-c", NUMA0_CPUSETS[wid],
                        "python3", "-u", "/work/scripts/bench_unified_engine.py",
                        "--ssd-path", ssd_cont,
                        "--ngram-ssd-path", ngram_ssd_path if use_ngram else "",
                        "--ngram-cache-mib", str(ngram_cache_mib),
                        "--out-json", gate_json_cont,
                    ] + extra_args
                    if hbm_s is not None:
                        cmd.extend(["--hbm-slots", str(hbm_s)])
                    lf.write(f"\n=== GATE TRY hbm_slots={hbm_s} use_ngram={use_ngram} ===\n")
                    lf.flush()
                    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
                    rc = proc.returncode
                    if rc == 0:
                        break
                    if rc == 42 and ladder is not None:
                        continue
                    break
            print(f"[gate w{wid}] DONE  {log_name} rc={rc}", flush=True)
            if rc != 0:
                raise RuntimeError(f"Gate step {log_name} failed rc={rc} (see {log_p})")

        if heavy_disk:
            with HEAVY_DISK_LOCK:
                try:
                    _do()
                finally:
                    _unlink_worker_ssd(ssd_host, wid, f"gate {log_name}")
        else:
            _do()
        time.sleep(2.0)

    try:
        for w in WORKER_SPECS:
            ensure_worker_container(w)

        def gw0():
            _exec(0, WORKER_SPECS[0]["cname"], ["--dram-gib", str(dram_kv_gib), "--ctx", "32768", "--bs", "32", "--max-gap", str(max_gap), "--cell-key", "floor_32Kx32_8g", "--gate-lock", GATE_LOCK_CONT, "--active-decoder-flag", ACTIVE_FLAG_CONT, "--prefill-lock", PREFILL_LOCK_CONT], "gate_32kx32_8g.log", ladder=hbm_ladder_for_cell(32768, 32))
            _exec(0, WORKER_SPECS[0]["cname"], ["--dram-gib", str(dram_kv_gib), "--ctx", "1048064", "--bs", "1", "--max-gap", str(max_gap), "--cell-key", "floor_1Mx1_8g", "--gate-lock", GATE_LOCK_CONT, "--active-decoder-flag", ACTIVE_FLAG_CONT, "--prefill-lock", PREFILL_LOCK_CONT], "gate_1mx1_8g.log", ladder=hbm_ladder_for_cell(1048064, 1))
            _exec(0, WORKER_SPECS[0]["cname"], ["--dram-gib", "0", "--no-lookahead", "--ctx", "32768", "--bs", "64", "--max-gap", str(max_gap), "--cell-key", "spill_32Kx64_0g_m0", "--gate-lock", GATE_LOCK_CONT, "--active-decoder-flag", ACTIVE_FLAG_CONT, "--prefill-lock", PREFILL_LOCK_CONT], "gate_32kx64_0g_m0.log", ladder=hbm_ladder_for_cell(32768, 64))

        def gw1():
            time.sleep(25.0)
            _exec(1, WORKER_SPECS[1]["cname"], ["--dram-gib", str(dram_kv_gib), "--ctx", "32768", "--bs", "64", "--max-gap", str(max_gap), "--cell-key", "spill_32Kx64_8g", "--gate-lock", GATE_LOCK_CONT, "--active-decoder-flag", ACTIVE_FLAG_CONT, "--prefill-lock", PREFILL_LOCK_CONT], "gate_32kx64_8g.log", ladder=hbm_ladder_for_cell(32768, 64))
            _exec(1, WORKER_SPECS[1]["cname"], ["--dram-gib", str(dram_kv_gib), "--ctx", "1048064", "--bs", "8", "--max-gap", str(max_gap), "--cell-key", "smoke_1Mx8_8g", "--gate-lock", GATE_LOCK_CONT, "--active-decoder-flag", ACTIVE_FLAG_CONT, "--prefill-lock", PREFILL_LOCK_CONT], "gate_1mx8_8g.log", heavy_disk=True, ladder=hbm_ladder_for_cell(1048064, 8))
            _exec(1, WORKER_SPECS[1]["cname"], ["--dram-gib", str(dram_kv_gib), "--max-gap", str(max_gap), "--parity-check", "--niah-ctxs", "262144,1048064"], "gate_niah_8g.log")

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


def run_suite_jobs(
    mode: str,
    max_gap: int = 1,
    dram_kv_gib: float = DEFAULT_DRAM_KV_GIB,
    no_lookahead: bool = False,
    ngram_ssd_path: str = NGRAM_SSD_CONT,
    ngram_cache_mib: int = NGRAM_CACHE_MIB,
    first_rung_hbm: int = 680960,
):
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
            def job_w0():
                run_batch_sweep_if_small(0, WORKER_SPECS[0]["cname"], dram_kv_gib, [16384, 32768, 65536, 131072, 262144, 524288], [1], first_rung_hbm, max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)
                run_column_task(0, WORKER_SPECS[0]["cname"], dram_kv_gib, 1048064, [1], max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)
                run_batch_sweep_if_small(0, WORKER_SPECS[0]["cname"], dram_kv_gib, [16384], [2, 4, 8, 16, 32], first_rung_hbm, max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)
                run_column_task(0, WORKER_SPECS[0]["cname"], dram_kv_gib, 16384, [64, 96], max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)
                run_column_task(0, WORKER_SPECS[0]["cname"], dram_kv_gib, 131072, [2, 4, 8, 16, 32, 64, 96], max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)
                run_column_task(0, WORKER_SPECS[0]["cname"], dram_kv_gib, 524288, [2, 4, 8, 16, 32, 64], max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)

            def job_w1():
                time.sleep(25.0)
                run_batch_sweep_if_small(1, WORKER_SPECS[1]["cname"], dram_kv_gib, [32768], [2, 4, 8, 16, 32], first_rung_hbm, max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)
                run_column_task(1, WORKER_SPECS[1]["cname"], dram_kv_gib, 32768, [64, 96], max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)
                run_column_task(1, WORKER_SPECS[1]["cname"], dram_kv_gib, 65536, [2, 4, 8, 16, 32, 64, 96], max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)
                run_column_task(1, WORKER_SPECS[1]["cname"], dram_kv_gib, 262144, [2, 4, 8, 16, 32, 64, 96], max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)
                run_column_task(1, WORKER_SPECS[1]["cname"], dram_kv_gib, 1048064, [2, 4, 8, 16, 32], max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)

            threads = [threading.Thread(target=fn) for fn in (job_w0, job_w1)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            export_final_jsons(dram_kv_gib=dram_kv_gib, ngram_cache_mib=ngram_cache_mib)

        if mode in ("efficiency", "all"):
            def eff_w0():
                run_batch_sweep_if_small(0, WORKER_SPECS[0]["cname"], dram_kv_gib, [32768], [12, 20, 24], first_rung_hbm, max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)
                run_column_task(0, WORKER_SPECS[0]["cname"], dram_kv_gib, 32768, [40, 48], stop_on_oom=True, max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)

            def eff_w1():
                if mode == "efficiency":
                    time.sleep(25.0)
                run_column_task(1, WORKER_SPECS[1]["cname"], dram_kv_gib, 32768, [56, 72, 80], stop_on_oom=True, max_gap=max_gap, no_lookahead=no_lookahead, ngram_ssd_path=ngram_ssd_path, ngram_cache_mib=ngram_cache_mib)

            threads = [threading.Thread(target=fn) for fn in (eff_w0, eff_w1)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            export_final_jsons(dram_kv_gib=dram_kv_gib, ngram_cache_mib=ngram_cache_mib)

    finally:
        for w in WORKER_SPECS:
            cleanup_worker(w)
        if os.path.exists(active_flag):
            try:
                os.remove(active_flag)
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Unified MFlashKV Orchestrator (ABI v2)")
    parser.add_argument("--mode", choices=["parity", "matrix", "efficiency", "all", "export"], required=True)
    parser.add_argument("--max-gap", type=int, default=1)
    parser.add_argument("--dram-kv-gib", type=float, default=DEFAULT_DRAM_KV_GIB)
    parser.add_argument("--no-lookahead", action="store_true")
    parser.add_argument("--ngram-ssd-path", type=str, default=NGRAM_SSD_CONT)
    parser.add_argument("--ngram-cache-mib", type=int, default=NGRAM_CACHE_MIB)
    parser.add_argument("--first-rung-hbm", type=int, default=680960)
    args = parser.parse_args()

    if args.mode == "export":
        export_final_jsons(dram_kv_gib=args.dram_kv_gib, ngram_cache_mib=args.ngram_cache_mib)
    elif args.mode == "parity":
        run_phase_b_gate(
            dram_kv_gib=args.dram_kv_gib,
            ngram_ssd_path=args.ngram_ssd_path,
            ngram_cache_mib=args.ngram_cache_mib,
            max_gap=args.max_gap,
        )
    else:
        run_suite_jobs(
            args.mode,
            max_gap=args.max_gap,
            dram_kv_gib=args.dram_kv_gib,
            no_lookahead=bool(args.no_lookahead),
            ngram_ssd_path=args.ngram_ssd_path,
            ngram_cache_mib=args.ngram_cache_mib,
            first_rung_hbm=args.first_rung_hbm,
        )


if __name__ == "__main__":
    main()
