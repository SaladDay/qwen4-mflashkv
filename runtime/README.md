# Reproduce the RTX 5090 runtime

The runner replays **fixed text batches** in SGLang. Each request keeps its row from prefill to the final token. Continuous batching, request migration, tensor parallelism and multimodal inference are outside this release.

| Component | Measured configuration |
|---|---|
| GPU | One GeForce RTX 5090, 32 GB, SM120, 575 W limit |
| Host | Linux 5.15.0-94-generic, NVIDIA 580.105.08, CUDA 13.0.88 |
| SSD | HWE6AP443T8L00LN, 4 KiB logical sectors, 160 GiB scratch partition |
| SGLang | `lmsysorg/sglang:v1.0.0-cu130`, image ID `sha256:e48aa4d5616bcd0c6e817a91625b0664148b389be8d542fc987021ac8a0a2475` |
| Inference | NVFP4 experts via Marlin, 71 row-wise FP8 projections, FP8 QSA KV, host text embeddings, greedy decode |
| Transport | [MFlashKV Shared NVMe and CUDA PureLRU](https://github.com/MiniMax-AI/MFlashKV/pull/27), queue depth 1,024, DRAM slots |

## Start without a storage target

Run commands from this repository's root with Bash, Docker and the NVIDIA Container Toolkit. Use the [original NVFP4 files](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53). Keep the working directory outside the checkout. The wrapper runs the image offline and mounts the model and repository read-only. The model includes Python tokenizer code. Check its origin and hashes before loading.

```bash
unset SHARED_PARTITION LOCAL_LIB
export GPU=0
export MODEL=/path/to/Qwen4-35B-A3B-NVFP4
export WORK=/path/to/new-private-directory
mkdir -m 700 "$WORK"
docker pull lmsysorg/sglang:v1.0.0-cu130
docker image inspect --format '{{.Id}}' lmsysorg/sglang:v1.0.0-cu130
(cd "$MODEL" && sha256sum -c -) < runtime/model.sha256
echo "d0b450a6bb4b3e7557096e116890d03ab1c2739982ccac35cfe685df1535b384  cache/qwen4-l3.safetensors" | sha256sum -c
GPU=cpu bash runtime/run.sh python3 -B scripts/linear_fp8.py /model /work/linear.safetensors
```

The export is a one-time CPU operation. The loader verifies each source BF16 matrix against the digest stored in the export. The FP8 weights and scales occupy about 1.5 GiB on disk. Omit `--fp8-linear` to use the original BF16 projections. The router, indexer and recurrent state keep their original formats.

[prepare.py](prepare.py) makes three small SGLang source overrides and the Qwen4Exp config alias in a temporary directory. Two launch bounds leave one SM available for the GPU storage path. The same overrides apply to GPU-only baselines. [exp/](exp/) supplies the paged sparse QSA kernel from [FlashInfer](https://github.com/flashinfer-ai/flashinfer/commit/4dccc37c68803818aa5b4bc2a765532fbe58d5a7) for the image's FlashInfer 0.7.4. See [NOTICE](NOTICE) for provenance.

Run the [GPU-only check](../benchmarks/README.md#first-run) before configuring a target. [Predictor training](../training/README.md) also works without any raw device access.

## Build the Local backend

Use one checkout of MFlashKV for the driver, CUDA transport and LRU library. Match the kernel headers to the running kernel. You need a 4 KiB system page size, NVMe BTF, `bpftool` and one available native poll queue. Read the [pinned Shared requirements](https://github.com/MiniMax-AI/MFlashKV/blob/752f8fef93dd637f163ed78709604aada715d284/target/README.md#shared-mode) before changing driver settings. The host-wide `nvme.poll_queues` parameter affects other controllers too.

```bash
git clone https://github.com/MiniMax-AI/MFlashKV.git ../MFlashKV
export MFLASHKV_ROOT="$(realpath ../MFlashKV)"
git -C "$MFLASHKV_ROOT" fetch origin refs/pull/27/head
git -C "$MFLASHKV_ROOT" checkout --detach 752f8fef93dd637f163ed78709604aada715d284
make -C "$MFLASHKV_ROOT" cuda-local lru-cuda ARCH=sm_120 DEPTH=1024
make -C "$MFLASHKV_ROOT" target TRANSPORT=local SHARED=1
make build/test_selected
CUDA_VISIBLE_DEVICES="$GPU" ./build/test_selected
make local
make local LOCAL_PAGES=2228224
make local LOCAL_PAGES=3276800
```

Each complete four-token page occupies 4 KiB **per QSA layer**. The build reserves the same number of page addresses for each of ten layers. `--hbm-slots` sets a separate, much smaller GPU pool across all ten layers. A batch also needs per-request address space for output and allocator padding.

| `LOCAL_PAGES` per layer | Library suffix | Minimum scratch space for KV | Example |
|---:|---|---:|---|
| 393,216 (default) | `_local.so` | 15 GiB | 8 × 32K |
| 2,228,224 | `_local_2228224.so` | 85 GiB | 32 × 256K or 8 × 1M |
| 3,276,800 | `_local_3276800.so` | 125 GiB | 48 × 256K |

Optional `--ssd-ngram` puts the 160,003,584 × 128 FP8 table after the entire KV address space. Allow another **20,480,458,752 bytes** (19.07 GiB). Each 4 KiB read contains 32 rows. The default keeps this table in host memory. Its placement is independent of KV paging.

## Attach one disposable partition

> [!CAUTION]
> The following tests overwrite raw blocks. Use only an **existing, unmounted, expendable NVMe partition** reserved for this process. Never use a boot, swap, filesystem, RAID or LVM volume. Confirm the device, identifiers, start alignment, available space and absence of other users. The target ignores scratch file paths. There is no rollback of written data.

The [upstream driver](https://github.com/MiniMax-AI/MFlashKV/blob/752f8fef93dd637f163ed78709604aada715d284/README.md#shared-local-ssd) keeps the Linux NVMe driver attached. The GPU issues and completes I/O on a reserved queue. Payloads pass through host DMA slots. This is **GPU-managed I/O with DRAM staging**, without a second host KV cache. It does not require SSD peer DMA into GPU memory.

```bash
# Set SCRATCH to the approved partition on this host before proceeding.
: "${SCRATCH:?Select a dedicated disposable partition}"
export SHARED_PARTITION="$(realpath "$SCRATCH")"
lsblk -p -o NAME,TYPE,SIZE,START,LOG-SEC,FSTYPE,MOUNTPOINTS "$SHARED_PARTITION"
sudo insmod "$MFLASHKV_ROOT/target/mflashkv_target.ko" shared="$SHARED_PARTITION"
sudo "$MFLASHKV_ROOT/target/target_ctl" query 0 1
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local.so"
```

Verify an idle target 0, QID 1, depth 1,024. The wrapper checks the partition against the active module before exposing `/dev/mflashkv_target`. Only these runs request raw I/O and admin capabilities. Keep the link exclusive across all clients. The wrapper's advisory lock only coordinates other invocations of this wrapper.

```bash
for c in resident spill pressure l19 32k
do
  bash runtime/run.sh python3 -B scripts/test_cuda_graph_parity.py --case "$c"
done
```

For the optional [capacity test](../scripts/test_local_capacity.py), use the 85 or 125 GiB build. The [N-gram test](../scripts/test_ssd_embedding.py) needs the table space in addition to KV. Both intentionally reject one out-of-range operation at the end. Use a fresh `RESULT` filename for each test. The [benchmark guide](../benchmarks/README.md) lists the workload commands.

For a placement comparison, run the SSD check in the [benchmark guide](../benchmarks/README.md#first-run) twice with `benchmarks/memory.py` in place of `scripts/bench_fullcard_sglang.py`. Add `--ssd-ngram` only to the second command. Each result has a companion `.memory.jsonl` with active pinned bytes and process RSS before and after the sweep. These measurements are outside the decode timer.

After all clients have closed their links, verify that the queue is idle and stop the target. Keep other polling clients off the controller until STOP completes.

```bash
sudo "$MFLASHKV_ROOT/target/target_ctl" query 0 1
sudo "$MFLASHKV_ROOT/target/target_ctl" stop 0
sudo rmmod mflashkv_target
unset SHARED_PARTITION LOCAL_LIB
```
