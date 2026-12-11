#!/usr/bin/env python3
"""Host-side 4-GPU NUMA-0 parallel orchestrator for Strictly Lossless (--exact)
7x7 matrix + 32K OOM boundary sweeps (GPUs 0, 1, 2, 3).

Safety:
  - Leaves GPUs 4..7 untouched.
  - Reuses the base worker container (GPU 0) without disturbing MFLASH_BASE_BUNDLE.
  - Spawns isolated temporary containers via /var/tmp/${MFLASH_CONTAINER_PREFIX}_exact_b{1,2,3}
    and cleans them up in finally:.
"""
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
OUT_JSON_HOST = os.path.join(WORK_HOST_DIR, "results/exact_matrix_results.json")
OUT_JSON_CONT = "/work/results/exact_matrix_results.json"
CELL_LOG_DIR = os.path.join(NVME_HOST_DIR, "exact_matrix_logs")

# Worker specs: (ctx, bs_list, victim_gib, use_lookahead, suffix, stop_on_oom)
WORKERS = [
    {
        "wid": 0,
        "gpu": "0",
        "cname": f"{CONTAINER_PREFIX}-exact-w0",
        "reuse_existing": True,
        "ssd_cont": "/nvme_tmp/exact_m_w0.bin",
        "ssd_host": os.path.join(NVME_HOST_DIR, "exact_m_w0.bin"),
        "tasks": [
            (16384, [2, 4, 8, 16, 32, 64], 24.0, False, "", True),
            (65536, [2, 4, 8, 16, 32, 64], 24.0, False, "", True),
            (32768, [72, 80, 88], 24.0, False, "", True),
            (524288, [2, 4], 24.0, False, "", True),
        ],
    },
    {
        "wid": 1,
        "gpu": "1",
        "cname": f"{CONTAINER_PREFIX}-exact-w1",
        "reuse_existing": False,
        "ssd_cont": "/nvme_tmp/exact_m_w1.bin",
        "ssd_host": os.path.join(NVME_HOST_DIR, "exact_m_w1.bin"),
        "tasks": [
            (131072, [2, 4, 8, 16, 32, 64], 24.0, False, "", True),
            (524288, [8, 16], 24.0, False, "", True),
        ],
    },
    {
        "wid": 2,
        "gpu": "2",
        "cname": f"{CONTAINER_PREFIX}-exact-w2",
        "reuse_existing": False,
        "ssd_cont": "/nvme_tmp/exact_m_w2.bin",
        "ssd_host": os.path.join(NVME_HOST_DIR, "exact_m_w2.bin"),
        "tasks": [
            (262144, [2, 4, 8, 16, 32], 24.0, False, "", True),
            (1048064, [2], 24.0, False, "", True),
        ],
    },
    {
        "wid": 3,
        "gpu": "3",
        "cname": f"{CONTAINER_PREFIX}-exact-w3",
        "reuse_existing": False,
        "ssd_cont": "/nvme_tmp/exact_m_w3.bin",
        "ssd_host": os.path.join(NVME_HOST_DIR, "exact_m_w3.bin"),
        "tasks": [
            (1048064, [4, 8], 24.0, False, "", True),
            (32768, [40, 48, 56], 4.0, True, "_v4", True),
            (32768, [40, 48, 56], 0.0, True, "_v0", True),
        ],
    },
]


def load_cells_map() -> dict:
    if not os.path.exists(OUT_JSON_HOST):
        return {}
    try:
        with open(OUT_JSON_HOST) as f:
            return json.load(f).get("cells", {})
    except Exception:
        return {}


def save_inferred_oom(cell_key: str, ctx: int, bs: int, vgib: float, use_la: bool, failed_bs: int):
    lock_path = OUT_JSON_HOST + ".lock"
    os.makedirs(os.path.dirname(OUT_JSON_HOST), exist_ok=True)
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        data = {"cells": {}}
        if os.path.exists(OUT_JSON_HOST):
            try:
                loaded = json.load(open(OUT_JSON_HOST))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {"cells": {}}
        data.setdefault("cells", {})[cell_key] = {
            "cell_key": cell_key,
            "seq_len": ctx,
            "bs": bs,
            "victim_gib": vgib,
            "use_lookahead": use_la,
            "status": "CUDA_OOM",
            "inferred_from_smaller_oom": failed_bs,
            "live_kv_tokens": bs * ctx,
            "qsa_kv_gb": (bs * ctx * 10240) / 1e9,
        }
        tmp = OUT_JSON_HOST + ".tmp.orch"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, OUT_JSON_HOST)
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
        print(f"[setup w{wid}] reuse {cname} (GPU {gpu}) -> {chk.stdout.strip()}", flush=True)
        return

    bdir = f"/var/tmp/{CONTAINER_PREFIX}_exact_b{wid}"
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
    env = [e for e in cfg2["process"]["env"] if not e.startswith(("NVIDIA_VISIBLE_DEVICES=", "MFLASH_WORKER_ID="))]
    env.append(f"NVIDIA_VISIBLE_DEVICES={gpu}")
    env.append(f"MFLASH_WORKER_ID={wid}")
    cfg2["process"]["env"] = env
    cfg_json = json.dumps(cfg2, indent=2)

    proc_w = subprocess.run(
        ["sudo", "-n", "tee", os.path.join(bdir, "config.json")],
        input=cfg_json, text=True, stdout=subprocess.DEVNULL, check=True,
    )
    del proc_w
    subprocess.run(
        ["sudo", "-n", "nvidia-container-runtime", "run", "-d", "--bundle", bdir, cname],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    chk = subprocess.run(
        ["sudo", "-n", "nvidia-container-runtime", "exec", "--user", "1650:1650", cname, "nvidia-smi", "-L"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True,
    )
    print(f"[setup w{wid}] spawned {cname} (GPU {gpu}) -> {chk.stdout.strip()}", flush=True)


def cleanup_worker(w: dict):
    wid = w["wid"]
    cname = w["cname"]
    if os.path.exists(w["ssd_host"]):
        try:
            os.remove(w["ssd_host"])
            print(f"[cleanup w{wid}] removed {w['ssd_host']}", flush=True)
        except OSError as exc:
            print(f"[cleanup w{wid}] warn {w['ssd_host']}: {exc}", flush=True)
    if not w["reuse_existing"]:
        subprocess.run(
            ["sudo", "-n", "nvidia-container-runtime", "delete", "-f", cname],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        bdir = f"/var/tmp/{CONTAINER_PREFIX}_exact_b{wid}"
        subprocess.run(["sudo", "-n", "rm", "-rf", bdir], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[cleanup w{wid}] deleted {cname} and {bdir}", flush=True)


def hbm_ladder(ctx: int, bs: int, vgib: float) -> list[int]:
    if vgib <= 0.1:
        return [320000, 240000] if bs >= 40 else [624640, 320000]
    if bs <= 32 and bs * ctx <= 2162688:
        return [624640, 320000, 160000, 64000]
    if bs in (40, 48) or (bs * ctx > 2162688 and bs <= 16):
        return [320000, 160000, 64000]
    return [160000, 64000]


def run_worker(w: dict):
    wid = w["wid"]
    cname = w["cname"]
    for ctx, bs_list, vgib, use_la, suffix, stop_on_oom in w["tasks"]:
        oom_at_bs = None
        for bs in bs_list:
            cell_key = f"{ctx}x{bs}{suffix}"
            cells = load_cells_map()
            existing = cells.get(cell_key)
            if existing and existing.get("status") in ("OK", "CUDA_OOM"):
                print(f"[w{wid}] SKIP {cell_key} (already {existing['status']})", flush=True)
                if existing["status"] == "CUDA_OOM":
                    oom_at_bs = bs
                    if stop_on_oom:
                        break
                continue

            if oom_at_bs is not None and stop_on_oom:
                print(f"[w{wid}] MARK OOM {cell_key} (inferred from {oom_at_bs})", flush=True)
                save_inferred_oom(cell_key, ctx, bs, vgib, use_la, oom_at_bs)
                continue

            ladder = hbm_ladder(ctx, bs, vgib)
            log_path = os.path.join(CELL_LOG_DIR, f"{cell_key}.log")
            t0 = time.time()
            final_status = "UNKNOWN"
            print(f"[w{wid}] START {cell_key} v={vgib} la={use_la} ladder={ladder}", flush=True)

            with open(log_path, "w") as lf:
                for idx, hbm_slots in enumerate(ladder):
                    is_last = (idx == len(ladder) - 1)
                    cmd = [
                        "sudo", "-n", "nvidia-container-runtime", "exec",
                        "--user", "1650:1650",
                        "--env", f"MFLASH_WORKER_ID={wid}",
                        cname,
                        "python3", "-u", "/work/bench/bench_exact_matrix_cell.py",
                        "--ctx", str(ctx),
                        "--bs", str(bs),
                        "--victim-gib", str(vgib),
                        "--hbm-slots", str(hbm_slots),
                        "--ssd-path", w["ssd_cont"],
                        "--out-json", OUT_JSON_CONT,
                        "--cell-key", cell_key,
                    ]
                    if use_la:
                        cmd.append("--use-lookahead")
                    if is_last:
                        cmd.append("--record-oom")
                    lf.write(f"\n=== TRY hbm_slots={hbm_slots} (last={is_last}) ===\n")
                    lf.flush()
                    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
                    if proc.returncode == 0:
                        final_status = "OK"
                        break
                    if proc.returncode == 42:
                        final_status = "CUDA_OOM"
                        continue
                    final_status = f"ERR_RC{proc.returncode}"
                    break

            dt = time.time() - t0
            rec = load_cells_map().get(cell_key, {})
            final_status = rec.get("status", final_status)
            print(
                f"[w{wid}] DONE  {cell_key} in {dt:.1f}s status={final_status} "
                f"tot={rec.get('total_tps', '-')} mode={rec.get('stats', {}).get('mode', '-')} "
                f"hbm={rec.get('hbm_slots', '-')} vram={rec.get('vram_used_mib', '-')}",
                flush=True,
            )
            if final_status == "CUDA_OOM" and stop_on_oom:
                oom_at_bs = bs

        # Backfill any skipped higher bs in this task as inferred CUDA_OOM
        if oom_at_bs is not None and stop_on_oom:
            for bs in bs_list:
                if bs > oom_at_bs:
                    cell_key = f"{ctx}x{bs}{suffix}"
                    cells = load_cells_map()
                    if cell_key not in cells:
                        save_inferred_oom(cell_key, ctx, bs, vgib, use_la, oom_at_bs)


def main():
    os.makedirs(NVME_HOST_DIR, exist_ok=True)
    os.makedirs(os.path.join(NVME_HOST_DIR, "locks"), exist_ok=True)
    os.makedirs(CELL_LOG_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON_HOST), exist_ok=True)

    active_flag = os.path.join(NVME_HOST_DIR, "locks", "active_nvme_decoder")
    if os.path.exists(active_flag):
        os.remove(active_flag)

    try:
        for w in WORKERS:
            ensure_worker_container(w)

        threads = [threading.Thread(target=run_worker, args=(w,), daemon=False) for w in WORKERS]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        lock_path = OUT_JSON_HOST + ".lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            data = {"cells": {}}
            if os.path.exists(OUT_JSON_HOST):
                data = json.load(open(OUT_JSON_HOST))
            data["orchestrator_completed"] = True
            data["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            tmp = OUT_JSON_HOST + ".tmp.done"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, OUT_JSON_HOST)
            fcntl.flock(lf, fcntl.LOCK_UN)
    finally:
        for w in WORKERS:
            cleanup_worker(w)
        if os.path.exists(active_flag):
            try:
                os.remove(active_flag)
            except OSError:
                pass

    print("=== ALL_EXACT_MATRIX_DONE ===", flush=True)


if __name__ == "__main__":
    main()
