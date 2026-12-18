# Serve requests on one GPU

The [local server](../scripts/serve.py) loads Qwen4 once. Clients submit text over a Unix socket. While one batch runs, other clients may queue. At the next batch boundary the worker takes up to `--batch` requests. Each row has its own prompt length, output cap and EOS. A completed row holds its slot until the batch ends.

This is a single-user worker. A long prefill can delay every queued request. There is no token-level admission, streaming, tenant isolation, network interface or uptime guarantee. Use a separate private work directory per worker. One worker owns the GPU and the storage queue.

## Start in GPU memory

Follow [runtime setup](README.md#start-without-a-storage-target) with the original model. The work directory must be private, mode 0700. Start with four requests of up to 65,536 prompt tokens each.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
args=(--batch 4 --context 65536 --chunk 8192 --max-new 64 --wait-ms 5
      --fp8-linear /work/linear.safetensors)
bash runtime/run.sh python3 -B -u scripts/serve.py --mode hbm "${args[@]}"
```

Wait for `READY`. The server binds the socket before loading weights to prevent two workers from using the same path. From a second terminal with the same `WORK`, run this standard-library client on the host.

```bash
python3 - <<'PY'
from concurrent.futures import ThreadPoolExecutor
import json, os, socket

def ask(prompt):
    request = json.dumps(dict(prompt=prompt, max_tokens=32))
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(180)
        s.connect(os.path.join(os.environ["WORK"], "qwen4.sock"))
        s.sendall(request.encode() + b"\n")
        with s.makefile("rb") as replies:
            return json.loads(replies.readline())

with ThreadPoolExecutor(3) as pool:
    for response in pool.map(ask, [
        "What is the capital of Peru?",
        "Give three prime numbers.",
        "Translate good morning to Korean.",
    ]):
        print(response)
PY
```

Each connection accepts one newline-delimited JSON request. Send a nonempty `prompt` and optionally an integer `max_tokens` between one and the configured cap. The input limit counts the chat template. Replies contain `text`, `prompt_tokens`, `completion_tokens`, `finish_reason` and `batch_size`. A stop token is excluded from both the text and the count.

| Response | Meaning |
| --- | --- |
| `invalid_request` | Invalid input, a line over 8 MiB or an incomplete request after 15 seconds |
| `context_length_exceeded` | The prompt would exceed the input limit. It is never truncated |
| `busy` | The worker has twice the batch limit in open requests |
| `shutting_down` | The worker is draining requests after SIGINT or SIGTERM |

On shutdown the worker closes admission, completes accepted batches and releases its queue. A client disconnect does not cancel a running batch. A model or storage error terminates the worker. Check that it has exited before removing a stale socket or restarting. Always check that the NVMe queue has closed before detaching the target.

## Use MFlashKV

> [!CAUTION]
> Stop the first worker. Local SSD runs overwrite raw blocks. Follow the [disposable partition procedure](README.md#attach-one-disposable-partition) before starting this worker. Do not share its partition or GPU with other processes.

Use the same `args` and [install the Index weights](README.md#index-checkpoints) alongside the original base. The GPU pool holds 256 MiB of KV. A batch that needs more will fetch pages from the SSD. The worker captures all batch sizes through the configured maximum. Changing the limit or context requires a restart.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local.so"
unset ADAPTER
bash runtime/run.sh python3 -B -u scripts/serve.py \
  --mode offload_m3_v2 --bonus .15 --hbm-slots 65536 "${args[@]}" \
  --adaptation /work/index.safetensors
```

For [Distill](README.md#distill-and-native-controls), replace the update path with `/work/distill.safetensors`. For the **Native** control, keep the original base, set `ADAPTER=native:residual` and omit `--adaptation`. For [Aligned](README.md#earlier-aligned-checkpoint), keep `ADAPTER` unset and use `--adaptation /work/joint.safetensors` with `--bonus 0` or `--bonus .075`. The [earlier worker](../results/joint/README.md#serving) used Shared with `--adaptation /work/shared.safetensors --bonus .15`. Supply each option once.

To keep the original selector, start a fresh worker with the pinned base directory, `--mode offload_m0_v2` and no `--adaptation`. Unset `ADAPTER`. The current query can retrieve any page selected by the native sparse index. This waits for reads at attention. The worker still uses the FP8 linear file. This setting preserves the selection rule, without promising bitwise agreement with a different execution backend.

To reduce host memory in `offload_m3_v2` mode, add `--ssd-ngram`. This writes **20,480,458,752 extra bytes** after the build’s full KV address space on each start. A 15 GiB build therefore needs at least 36,586,586,112 bytes on the dedicated scratch partition. The table shares the KV queue. Check the [memory and prefill measurements](../results/joint/READS.md) before choosing placement. With the default host placement, there is no extra storage reservation.

For a standalone model directory, set `MODEL` and `ADAPTER` as shown under [model export](README.md#write-a-complete-checkpoint). Omit the inline `ADAPTER` setting and the `--adaptation` option. Stop the target when finished. Check the [mixed-length service run](../results/joint/ONLINE.md#does-the-exported-model-work-on-the-ssd) for the tested limits.

## Test the request queue

The queue tests require Python 3.11 or newer. They use a local temporary directory and a fake worker. They cover overload, draining and worker failure.

```bash
PYTHONPATH=scripts python3 -B tests/test_serve.py
```
