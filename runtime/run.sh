#!/usr/bin/env bash
# Run one command in the pinned image. No storage device is exposed by default.
set -euo pipefail
root=$(realpath "$(dirname "$0")/..")
image=lmsysorg/sglang:v1.0.0-cu130
sg=/sgl-workspace/sglang/python/sglang
gpu=${GPU:-0}
model=$(realpath "${MODEL:?Set MODEL to the NVFP4 checkpoint directory}")
work=$(realpath "${WORK:?Set WORK to a private, writable experiment directory}")
test -f "$model/config.json" && test -d "$work" || exit 1
test "$#" -gt 0
device=()
if [[ "$1" == --agent ]]; then
  # Paired quality tests use a mapped store. Never attach an NVMe target.
  [[ $# == 2 || ( $# == 3 && "$3" == --shared-reads && "$2" != original ) ]] || exit 1
  [[ "$2" =~ ^(original|native|distill|index|mixer)$ && -z "${SHARED_PARTITION:-}" && "$gpu" != cpu ]] || exit 1
  test -f "$work/pages.so"
  image=$(cat "$root/benchmarks/agents/image.txt")
  device+=(-i --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges
           -e MFLASHKV_LIB_PATH=/work/pages.so)
  set -- python3 -u -B /bench/benchmarks/agents/motor.py "${@:2}"
fi
rt=$(mktemp -d)
trap 'rm -rf -- "$rt"' EXIT
docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
  -v "$model:/model:ro" -v "$rt:/overrides" -v "$root/runtime/prepare.py:/prepare.py:ro" \
  --entrypoint python3 "$image" -B /prepare.py

if [[ "$gpu" != cpu ]]; then
  device+=(--gpus "\"device=$gpu\"" -e LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libcuda.so.1)
fi
if [[ "${MFLASHKV_TUNED_FP8:-0}" == 1 ]]; then
  # SGLang dispatches by GPU name and tensor shape. Large matrices keep its default.
  device+=(-e MFLASHKV_TUNED_FP8=1)
  for file in "$root"/runtime/tiles/*.json; do
    device+=(-v "$file:$sg/kernels/ops/gemm/configs/${file##*/}:ro")
  done
fi
if [[ -n "${SHARED_PARTITION:-}" ]]; then
  # This path is a confirmation of the already active target. It is never opened by the container.
  part=$(realpath "$SHARED_PARTITION")
  lib=$(realpath "${LOCAL_LIB:?Select an explicit Local build for the scratch partition}")
  [[ "$gpu" != cpu && -b "$part" && -f "$lib" && -c /dev/mflashkv_target ]] || exit 1
  [[ "$(cat /sys/module/mflashkv_target/parameters/shared)" == "$part" ]] || exit 1
  layout=$(lsblk -nrpo TYPE,MOUNTPOINTS "$part")
  [[ "$layout" =~ ^part[[:space:]]*$ ]] || exit 1
  exec 9>/run/lock/qwen4-mflashkv.lock
  flock -n 9
  echo "Raw writes enabled on $part. Existing data will be lost." >&2
  device+=(--device=/dev/mflashkv_target:/dev/mflashkv_target:rw --cap-add SYS_RAWIO --cap-add SYS_ADMIN
           -v "$lib:/local.so:ro" -e MFLASHKV_LIB_PATH=/local.so)
fi
mkdir -p "$work/home-$gpu"
docker run --rm --network none --read-only "${device[@]}" \
  --tmpfs /tmp:rw,exec,nosuid,nodev,size=6g --shm-size=36g --ulimit memlock=-1:-1 \
  -w /bench -v "$root:/bench:ro" -v "$work:/work" -v "$work/home-$gpu:/home/user" \
  -v "$model:/model:ro" -v "$rt/config.json:/model/config.json:ro" \
  -v "$rt/qwen4_exp.py:$sg/srt/arg_groups/model_overrides/qwen4_exp.py:ro" \
  -v "$rt/hc_mix.py:$sg/kernels/ops/gemm/hc_mix.py:ro" \
  -v "$rt/moe_wna16_marlin.cuh:$sg/kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh:ro" \
  -v "$root/runtime/exp/bridge.py:/opt/sglang/lib/python3.12/site-packages/flashinfer/experimental/qsa_nvfp4/backend.py:ro" \
  -e HOME=/home/user -e PYTHONPATH=/bench/runtime/exp:/bench/scripts:/bench/training:/bench/benchmarks \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e QWEN4_MODEL_PATH=/model -e NO_VISION=1 \
  -e MFLASHKV_ADAPTER_PATH="${ADAPTER:-/bench/cache/qwen4-l3.safetensors}" \
  -e MFLASHKV_OUT_JSON="/work/${RESULT:-result.json}" -e MFLASHKV_MOE_RUNNER_BACKEND=marlin \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,pinned_max_round_threshold_mb:1024 \
  -e OMP_NUM_THREADS=8 --entrypoint "$1" "$image" "${@:2}"
