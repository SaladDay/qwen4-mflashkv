#!/usr/bin/env python3
"""Host-side NUMA-0 parallel runner for Unified MFlashKV DRAM Cache Budget Ablation.

Sweeps Workload A (32K x 64, 21.5 GB KV, primary SSD spill) and Workload B
(32K x 32, 10.7 GB KV, working-set knee) across:
  dram_kv_gib in [0.0, 1.0, 2.0, 4.0, 8.0] x lookahead in [True (m=3), False (m=0)]

Uses disjoint NUMA-0 GPU workers (GPUs 0, 1), keeps the 20.48 GB N-gram table
with 512 MiB cache active, serializes timed decode via unified_decode_gate.lock,
and exports results/dram_budget_ablation.json.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import run_unified_matrix_orchestrator as orch

DRAM_BUDGETS = [0.0, 1.0, 2.0, 4.0, 8.0]
STAGING_CONT = "/work/results/dram_ablation_staging.json"
STAGING_HOST = os.path.join(orch.WORK_HOST_DIR, "results/dram_ablation_staging.json")
OUT_HOST = os.path.join(orch.WORK_HOST_DIR, "results/dram_budget_ablation.json")
ABLATION_LOG_DIR = os.path.join(orch.CELL_LOG_DIR, "dram_ablation")

TIER_NAMES = {
    0: "CACHE_IDLE",
    1: "CACHE_RESIDENT_L1",
    2: "CACHE_RESIDENT_L1_L2",
    3: "CACHE_SPILL_NVME",
}


def cell_key(workload: str, dram_gib: float, req_lookahead: bool) -> str:
    m_tag = "m3" if req_lookahead else "m0"
    return f"{workload}_d{dram_gib:g}_{m_tag}"


def build_jobs() -> list[dict]:
    jobs = []
    # Workload A: 32K x 64 (hbm_slots=480000)
    for dram in DRAM_BUDGETS:
        for req_la in (True, False):
            jobs.append({
                "key": cell_key("wA_32768x64", dram, req_la),
                "workload": "workload_a_32kx64",
                "ctx": 32768,
                "bs": 64,
                "hbm_ladder": [480000, 448000],
                "dram_kv_gib": float(dram),
                "requested_lookahead": bool(req_la),
            })
    # Workload B: 32K x 32 (hbm_slots=680960)
    for dram in DRAM_BUDGETS:
        for req_la in (True, False):
            jobs.append({
                "key": cell_key("wB_32768x32", dram, req_la),
                "workload": "workload_b_32kx32",
                "ctx": 32768,
                "bs": 32,
                "hbm_ladder": [680960, 624640],
                "dram_kv_gib": float(dram),
                "requested_lookahead": bool(req_la),
            })
    return jobs


def load_staging() -> dict:
    if not os.path.exists(STAGING_HOST):
        return {}
    try:
        with open(STAGING_HOST) as f:
            return json.load(f).get("cells", {})
    except Exception:
        return {}


def run_job(wid: int, cname: str, job: dict) -> dict:
    key = job["key"]
    existing = load_staging().get(key)
    if existing and existing.get("status") == "OK":
        print(f"[w{wid}] SKIP {key} (OK)", flush=True)
        return existing

    ssd_cont = f"/nvme_tmp/ablation_w{wid}.bin"
    log_path = os.path.join(ABLATION_LOG_DIR, f"{key}.log")
    cpuset = orch.NUMA0_CPUSETS[wid]
    t0 = time.time()
    print(f"[w{wid}] START {key} ctx={job['ctx']} bs={job['bs']} dram={job['dram_kv_gib']} la={job['requested_lookahead']}", flush=True)

    with open(log_path, "w") as lf:
        for idx, hbm_slots in enumerate(job["hbm_ladder"]):
            is_last = (idx == len(job["hbm_ladder"]) - 1)
            cmd = [
                "sudo", "-n", "nvidia-container-runtime", "exec",
                "--user", "1650:1650",
            ] + orch._worker_env_args(wid) + [
                cname,
                "taskset", "-c", cpuset,
                "python3", "-u", "/work/scripts/bench_unified_engine.py",
                "--dram-gib", str(job["dram_kv_gib"]),
                "--ctx", str(job["ctx"]),
                "--bs", str(job["bs"]),
                "--hbm-slots", str(hbm_slots),
                "--residency-bias", "0.35",
                "--max-gap", "1",
                "--ngram-ssd-path", orch.NGRAM_SSD_CONT,
                "--ngram-cache-mib", str(orch.NGRAM_CACHE_MIB),
                "--ssd-path", ssd_cont,
                "--out-json", STAGING_CONT,
                "--json-section", "cells",
                "--cell-key", key,
                "--gate-lock", orch.GATE_LOCK_CONT,
                "--active-decoder-flag", orch.ACTIVE_FLAG_CONT,
                "--prefill-lock", orch.PREFILL_LOCK_CONT,
            ]
            if not job["requested_lookahead"]:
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

    rec = load_staging().get(key, {"status": "UNKNOWN"})
    dt = time.time() - t0
    st = rec.get("stats", {}) if isinstance(rec.get("stats"), dict) else {}
    print(
        f"[w{wid}] DONE  {key} in {dt:.1f}s status={rec.get('status')} "
        f"tot={rec.get('total_tps', '-')} mb={st.get('mb_per_step', '-')} "
        f"tier={rec.get('active_tier', '-')} la={rec.get('use_lookahead', '-')} "
        f"to={st.get('timeout_flag', '-')}",
        flush=True,
    )
    time.sleep(1.5)
    return rec


def _last_tried_hbm_slots(key: str, default_slots: int) -> int:
    log_path = os.path.join(ABLATION_LOG_DIR, f"{key}.log")
    if not os.path.exists(log_path):
        return default_slots
    last = default_slots
    try:
        with open(log_path) as f:
            for line in f:
                if line.startswith("=== TRY hbm_slots="):
                    last = int(line.split("hbm_slots=", 1)[1].split()[0])
    except Exception:
        pass
    return last


def normalize_record(job: dict, raw: dict) -> dict:
    st = raw.get("stats", {}) or {}
    ng = st.get("ngram") or {}
    tier = int(raw.get("active_tier", st.get("active_tier", 0)))
    bypass_steps = int(st.get("gpu_bypass_steps", 0))
    nvme_misses = int(st.get("nvme_misses", 0))
    if tier == 3 and bypass_steps > 0 and nvme_misses == 0:
        fastpath = "CACHE_SPILL_NVME_BYPASS"
    else:
        fastpath = TIER_NAMES.get(tier, f"UNKNOWN_{tier}")

    knobs = raw.get("knobs", {}) or {}
    used_hbm = _last_tried_hbm_slots(job["key"], int(job["hbm_ladder"][0]))
    return {
        "cell_key": job["key"],
        "workload": job["workload"],
        "ctx": int(raw.get("seq_len", job["ctx"])),
        "bs": int(raw.get("bs", job["bs"])),
        "live_kv_gb": round(float(raw.get("qsa_kv_gb", (job["ctx"] * job["bs"] * 10240) / 1e9)), 4),
        "dram_kv_gib": float(job["dram_kv_gib"]),
        "ngram_cache_mib": int(ng.get("cache_budget_mib", orch.NGRAM_CACHE_MIB)),
        "requested_lookahead": bool(job["requested_lookahead"]),
        "use_lookahead": bool(raw.get("use_lookahead", job["requested_lookahead"])),
        "lookahead_m": int(raw.get("lookahead_m", 3 if job["requested_lookahead"] else 0)),
        "residency_bias": float(knobs.get("residency_bias", 0.35)),
        "configured_residency_bias": float(knobs.get("configured_residency_bias", 0.35)),
        "hbm_slots": int(raw.get("hbm_slots", used_hbm)),
        "total_tps": float(raw["total_tps"]),
        "single_user_tps": float(raw["single_user_tps"]),
        "step_p50_ms": float(raw["step_p50_ms"]),
        "step_mean_ms": float(raw["step_mean_ms"]),
        "prefill_s": float(raw.get("prefill_s", 0.0)),
        "mb_per_step": float(st["mb_per_step"]),
        "hbm_hits": int(st["hbm_hits"]),
        "dram_hits": int(st["dram_hits"]),
        "nvme_misses": nvme_misses,
        "hit_rate": float(st["hit_rate"]),
        "dram_hit_rate": float(st["dram_hit_rate"]),
        "nvme_miss_rate": float(st["nvme_miss_rate"]),
        "decode_steps": int(st.get("decode_steps", 40)),
        "gpu_bypass_steps": bypass_steps,
        "evictions": int(st.get("evictions", 0)),
        "io_wait_ms_avg": float(st.get("io_wait_ms_avg", 0.0)),
        "uva_wait_ms_avg": float(st.get("uva_wait_ms_avg", 0.0)),
        "active_tier": tier,
        "cache_fastpath": fastpath,
        "vram_used_mib": int(raw["vram_used_mib"]),
        "host_rss_gib": float(raw["host_rss_gib"]),
        "timeout_flag": int(st["timeout_flag"]),
        "ngram_timeout_flag": int(ng.get("timeout_flag", 0)),
        "ngram_hit_rate": float(ng.get("hit_rate", 0.0)) if ng else None,
        "status": raw["status"],
    }


def export_ablation_json(jobs: list[dict]):
    staging = load_staging()
    records = []
    errors = []
    for job in jobs:
        raw = staging.get(job["key"])
        if not raw or raw.get("status") != "OK":
            errors.append((job["key"], None if not raw else raw.get("status")))
            continue
        rec = normalize_record(job, raw)
        assert rec["timeout_flag"] == 0, f"timeout_flag != 0 in {job['key']}"
        assert rec["ngram_timeout_flag"] == 0, f"ngram_timeout_flag != 0 in {job['key']}"
        records.append(rec)

    if errors:
        raise RuntimeError(f"Incomplete/failed ablation cells: {errors}")

    def _collect(workload: str, req_la: bool) -> list[dict]:
        rows = [r for r in records if r["workload"] == workload and r["requested_lookahead"] == req_la]
        return sorted(rows, key=lambda r: r["dram_kv_gib"])

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ngram_cache_mib": int(orch.NGRAM_CACHE_MIB),
        "dram_budgets_gib": DRAM_BUDGETS,
        "configured_residency_bias": 0.35,
        "workload_a_32kx64": {
            "ctx": 32768,
            "bs": 64,
            "live_kv_gb": round((32768 * 64 * 10240) / 1e9, 4),
            "hbm_slots_target": 480000,
            "lookahead_m3": _collect("workload_a_32kx64", True),
            "no_lookahead_m0": _collect("workload_a_32kx64", False),
        },
        "workload_b_32kx32": {
            "ctx": 32768,
            "bs": 32,
            "live_kv_gb": round((32768 * 32 * 10240) / 1e9, 4),
            "hbm_slots_target": 680960,
            "lookahead_m3": _collect("workload_b_32kx32", True),
            "no_lookahead_m0": _collect("workload_b_32kx32", False),
        },
        "records": records,
    }
    os.makedirs(os.path.dirname(OUT_HOST), exist_ok=True)
    with open(OUT_HOST, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Exported {OUT_HOST} ({len(records)} OK cells)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Unified MFlashKV DRAM Cache Budget Ablation")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    jobs = build_jobs()
    if args.export_only:
        export_ablation_json(jobs)
        return

    os.makedirs(orch.NVME_HOST_DIR, exist_ok=True)
    os.makedirs(os.path.join(orch.NVME_HOST_DIR, "locks"), exist_ok=True)
    os.makedirs(ABLATION_LOG_DIR, exist_ok=True)
    active_flag = os.path.join(orch.NVME_HOST_DIR, "locks", "active_unified_nvme_decoder")
    if os.path.exists(active_flag):
        os.remove(active_flag)

    # Split 20 jobs evenly across GPU 0 and GPU 1:
    # Each GPU runs alternating Workload A (bs=64) and Workload B (bs=32) cells
    w0_jobs = jobs[0::2]
    w1_jobs = jobs[1::2]
    errs = []

    try:
        for w in orch.WORKER_SPECS:
            orch.ensure_worker_container(w)

        def _run_list(wid: int, cname: str, my_jobs: list[dict], delay_s: float = 0.0):
            try:
                if delay_s > 0:
                    time.sleep(delay_s)
                for j in my_jobs:
                    run_job(wid, cname, j)
            except Exception as exc:
                errs.append((wid, repr(exc)))
            finally:
                orch._unlink_worker_ssd(os.path.join(orch.NVME_HOST_DIR, f"ablation_w{wid}.bin"), wid, "ablation done")

        t0 = threading.Thread(target=_run_list, args=(0, orch.WORKER_SPECS[0]["cname"], w0_jobs, 0.0))
        t1 = threading.Thread(target=_run_list, args=(1, orch.WORKER_SPECS[1]["cname"], w1_jobs, 20.0))
        t0.start()
        t1.start()
        t0.join()
        t1.join()
        if errs:
            raise RuntimeError(f"Ablation worker failures: {errs}")
        export_ablation_json(jobs)
    finally:
        for w in orch.WORKER_SPECS:
            orch._unlink_worker_ssd(os.path.join(orch.NVME_HOST_DIR, f"ablation_w{w['wid']}.bin"), w["wid"], "finally")
            orch.cleanup_worker(w)
        if os.path.exists(active_flag):
            try:
                os.remove(active_flag)
            except OSError:
                pass


if __name__ == "__main__":
    main()
