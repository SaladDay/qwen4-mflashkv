# Reproduce the RTX 5090 runtime

Use the pinned Qwen4 NVFP4 base and the [65 MiB Index update](#index-checkpoints). The [benchmark runner](../benchmarks/PERFORMANCE.md) replays fixed text batches. A [local worker](SERVE.md) accepts new requests at batch boundaries. Both run on one GPU. The [Native control](../benchmarks/JOINT.md#run-native-on-the-original-weights) uses the same runtime with the original weights.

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
unset SHARED_PARTITION LOCAL_LIB ADAPTER
export GPU=0
export MODEL=/path/to/Qwen4-35B-A3B-NVFP4
export WORK=/path/to/new-private-directory
mkdir -m 700 "$WORK"
docker pull lmsysorg/sglang:v1.0.0-cu130
docker image inspect --format '{{.Id}}' lmsysorg/sglang:v1.0.0-cu130
(cd "$MODEL" && sha256sum -c -) < runtime/model.sha256
echo "d0b450a6bb4b3e7557096e116890d03ab1c2739982ccac35cfe685df1535b384  cache/qwen4-l3.safetensors" | sha256sum -c
echo "6f63e29d2e24d4bb748136c7674bb8ac8cf1e17f4982fee1a55962881d7433d6  cache/qwen4-early.safetensors" | sha256sum -c
GPU=cpu bash runtime/run.sh python3 -B scripts/linear_fp8.py /model /work/linear.safetensors
```

The export is a one-time CPU operation. The loader verifies each source BF16 matrix against the digest stored in the export. The FP8 weights and scales occupy about 1.5 GiB on disk. Omit `--fp8-linear` to use the original BF16 projections. The router, indexer and recurrent state keep their original formats.

[prepare.py](prepare.py) makes three small SGLang source overrides and the Qwen4Exp config alias in a temporary directory. Two launch bounds leave one SM available for the GPU storage path. The same overrides apply to GPU-only baselines. [exp/](exp/) supplies the paged sparse QSA kernel from [FlashInfer](https://github.com/flashinfer-ai/flashinfer/commit/4dccc37c68803818aa5b4bc2a765532fbe58d5a7) for the image's FlashInfer 0.7.4. See [NOTICE](NOTICE) for provenance.

Run the [GPU-only check](../benchmarks/README.md#first-run) before configuring a target. [Predictor training](../training/README.md) also works without any raw device access.

## Install the jointly trained model

### Index checkpoints

**Index** is the recommended model. It updates the query rows of Qwen4's ten sparse indexers and keeps the keys and mixers unchanged. The [training comparison](../results/adaptation/README.md) uses the same page budget and early read rule for Index, Index + Mixer, Distill and Native. Each trained update is complete relative to the base. Apply one file only.

```bash
curl --fail --location --output "$WORK/index.safetensors" \
  https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.4.0/qwen4-index.safetensors
echo "df76e046e5f693fbac02a12783dfd8d4deded80e07896b4dc251bb7050a2b55d  $WORK/index.safetensors" | sha256sum -c
```

Keep `MODEL` pointed at the pinned base. Unset `ADAPTER` and use `--mode offload_m3_v2 --adaptation /work/index.safetensors`. Pass `--residency-bonus .15` for the matrix benchmark or `--bonus .15` for generation and quality. The bonus applies only to early reads. The [full model export](#write-a-complete-checkpoint) also accepts the same file.

For the [v0.4 performance study](../benchmarks/PERFORMANCE.md) use the **same Index checkpoint** as v0.3.0. The SHA256 is unchanged. You can enable the faster FP8 kernels on an RTX 5090 by setting `MFLASHKV_TUNED_FP8=1` before invoking `runtime/run.sh`. The [new read policy](../results/system/README.md) is opt-in with `--shared-reads`. It uses the GPU's measured page misses to adjust the preference for cached pages at L−3. This can change generated text. For equal-length long prompts, `--layer-prefill` reuses the GPU pool across groups of layers. See the [memory requirements](../benchmarks/PERFORMANCE.md#one-gpu-and-one-shared-nvme-queue) before running it.

**Index + Mixer** additionally updates the attention input mixers in the same ten layers. To reproduce that ablation use `/work/mixer.safetensors` instead.

```bash
curl --fail --location --output "$WORK/mixer.safetensors" \
  https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.3.0/qwen4-mixer.safetensors
echo "c73feb89b37e13cc14e4338ab8302c9d3a153d7f54a4513a3a054233ba9c8772  $WORK/mixer.safetensors" | sha256sum -c
```

We [rebuilt both complete models](../results/adaptation/training/export.json) with the converter below. For each export we compared all 124,267 tensors in 11 shards byte for byte against the pinned base or its specified replacement. Only the intended ten queries and, for Index + Mixer, ten mixer matrices differ. Each checkpoint contains 43.64 GiB of tensor data.

### Distill and Native controls

**Distill** replaces the attention input mixers and index queries in Qwen4’s ten sparse attention layers. Each file contains all changes relative to the pinned base. Apply just one. [Training and generation checks](../results/joint/ONLINE.md)

```bash
curl --fail --location --output "$WORK/distill.safetensors" \
  https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-distill.safetensors
echo "f909474bc55082389e52db4900c78ee3526ac092cfcda32a333666e0e2b5957f  $WORK/distill.safetensors" | sha256sum -c
```

The v0.2.0 benchmark examples use `/work/distill.safetensors`. To run Index with the same settings, change the update path and use fresh output names.

For **Native**, use the same settings and base with `ADAPTER=native:residual` and omit `--adaptation`. This control uses the original index weights at both L−3 and L. Set the bonus to zero for the no-bonus control.

### Earlier Aligned checkpoint

One of eight Aligned answers in the 4,096-token NVMe check entered a loop after 2,181 tokens. The earlier Shared checkpoint repeated long passages more often, even with the bonus removed. Its published throughput figures do not describe Aligned. [Read the generation checks](../results/joint/READS.md#did-the-model-finish-the-briefings) before choosing a model.

The Aligned file contains **all 330 modified Qwen4 tensors**, stored as full BF16 values. It replaces the residual mixers in attention and MoE at all 40 layers and updates the query rows of ten existing index projections. All other tensors come from the pinned NVFP4 base.

```bash
curl --fail --location --output "$WORK/joint.safetensors" \
  https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-mflashkv.safetensors
echo "da7ed1bea5f2d908a36fcece304072fd5d2ef949629e3127948745a8dfdb06d0  $WORK/joint.safetensors" | sha256sum -c
```

### Available checkpoints

The [initial manifest](../results/joint/models.json) and [adaptation manifest](../results/adaptation/models.json) list the checkpoint hashes, trained parameter counts and model variants. Apply one file to the exact base. Each includes every change since the base, including any earlier fine-tuning.

| File | Use | Additional parameters |
| --- | --- | ---: |
| [qwen4-index.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.4.0/qwen4-index.safetensors) | Index · native queries trained on teacher page probabilities | 0 |
| [qwen4-mixer.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.3.0/qwen4-mixer.safetensors) | Index + Mixer · same objective plus next-token distillation into the backbone | 0 |
| [qwen4-distill.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-distill.safetensors) | Distill · teacher KL on generated answers | 0 |
| [qwen4-replay.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-replay.safetensors) | Replay · teacher KL and next-token loss on generated answers | 0 |
| [qwen4-response.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-response.safetensors) | Response · answer training from the original model | 0 |
| [qwen4-recovery.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-recovery.safetensors) | Recovery · answer training after Online | 0 |
| [qwen4-online.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-online.safetensors) | Online · attention inputs and index queries trained on live rollouts | 0 |
| [qwen4-mflashkv.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-mflashkv.safetensors) | Aligned · shared index with relative scores and isolated gradients | 0 |
| [qwen4-long-training.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-long-training.safetensors) | Shared · longer training with a cold-page loss | 0 |
| [qwen4-independent.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-independent.safetensors) | Independent · separate heads, joint gradients | 23,592,960 |
| [qwen4-relative.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-relative.safetensors) | Relative · separate heads, isolated gradients | 23,592,960 |
| [qwen4-first-pass.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-first-pass.safetensors) | Shared · first pass only | 0 |
| [qwen4-moe-input.safetensors](https://github.com/SaladDay/qwen4-mflashkv/releases/download/v0.2.0/qwen4-moe-input.safetensors) | Shared · L−3 MoE input | 0 |

The earlier **Aligned** command saves `joint.safetensors`. Set `--residency-bonus 0` for the matrix runner or `--bonus 0` for the service and quality tests. The [generation checks](../results/joint/READS.md) compare the two settings at 1M.

For **Aligned** use `--mode offload_m3_v2 --adaptation /work/joint.safetensors` in the [joint benchmark](../benchmarks/JOINT.md). For **Distill** use `/work/distill.safetensors` and a bonus of 0.15. The same checkpoint in `--mode hbm` loads the trained Qwen4 weights and keeps the original sparse selector. Omitting `--adaptation` in HBM mode evaluates the weights in `MODEL`. For the original baseline, use the unmodified base directory. With SSD and L−3, omitting it while `ADAPTER` is unset loads the bundled separate predictor heads.

### Write a complete checkpoint

Keep the exported `mflashkv/NOTICE` with the model. It identifies the joint update for benchmark logging when no update file is passed. A separately supplied L−3 selector is recorded by name or file digest. Verify the model contents separately. The ID in a notice is a provenance label.

The seven standalone PPL records under [export](../results/joint/export/) originally logged a null `adaptation_sha256` because no update file was passed. We filled that field from the corresponding export manifests. All measured values are unchanged.

To obtain a standalone **Index** directory, run the converter against the **original** base files, outside the SGLang config override. Allow 46 GiB of free space. The output path must be new. The script verifies each base shard and all tokenizer files against [model.sha256](model.sha256) before writing.

```bash
docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
  -v "$PWD:/bench:ro" -v "$MODEL:/base:ro" -v "$WORK:/work" \
  --entrypoint python3 lmsysorg/sglang:v1.0.0-cu130 \
  -B /bench/scripts/materialize_qwen4.py /base /work/index.safetensors /work/Qwen4-MFlashKV
```

The new directory has all 11 shards, the original tensor names and shapes, the tokenizer, the base license and a modification notice. It works without the update file at runtime. Keep a durable copy of the resulting directory. [Index tensor audit](../results/adaptation/training/export.json) · [Distill inference checks](../results/joint/ONLINE.md#standalone-model-check)

```bash
export MODEL="$WORK/Qwen4-MFlashKV"
export ADAPTER="native:residual"
```

Omit `--adaptation` when using this directory. The selector above tells the runtime which earlier activation to pass through Qwen4's existing query weights. Keep the same FP8 export as in the base run. The 71 projections were frozen. For the MoE input ablation use `ADAPTER=native:moe`. For GPU-only inference the exported model uses Qwen4's ordinary index without an extra prediction pass. Scheduling GPU-issued NVMe reads requires the supplied runtime.

To return to the original comparison, point `MODEL` at the base model and unset `ADAPTER`. For the independent-head controls, download the corresponding [release file](https://github.com/SaladDay/qwen4-mflashkv/releases/tag/v0.2.0) and set `--adaptation` to its in-container path. Their materialized directories contain an additional `mflashkv/heads.safetensors` file. Set `ADAPTER=/model/mflashkv/heads.safetensors` in that case.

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
make local LOCAL_PAGES=4194304
```

Each complete four-token page occupies 4 KiB **per QSA layer**. The build reserves the same number of page addresses for each of ten layers. `--hbm-slots` sets a separate, much smaller GPU pool across all ten layers. A batch also needs per-request address space for output and allocator padding.

| `LOCAL_PAGES` per layer | Library suffix | Minimum scratch space for KV | Example |
|---:|---|---:|---|
| 393,216 (default) | `_local.so` | 15 GiB | 8 × 32K |
| 2,228,224 | `_local_2228224.so` | 85 GiB | 32 × 256K or 8 × 1M |
| 3,276,800 | `_local_3276800.so` | 125 GiB | 48 × 256K |
| 4,194,304 | `_local_4194304.so` | 160 GiB | 56 × 256K |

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

To test the asynchronous prefill path on the active scratch target, run the following with the 15 GiB build. It writes two disjoint requests, checks shuffled reads and a wrapped GPU window, and verifies rejection of an invalid page.

```bash
RESULT=streaming.json bash runtime/run.sh python3 -B scripts/test_streaming_prefill.py
```

For the optional [capacity test](../scripts/test_local_capacity.py), use the 85, 125 or 160 GiB build. The [N-gram test](../scripts/test_ssd_embedding.py) needs the table space in addition to KV. Both intentionally reject one out-of-range operation at the end. Use a fresh `RESULT` filename for each test. The [benchmark guide](../benchmarks/README.md) lists the workload commands.

For an n-gram placement comparison with the L−3 head, run the SSD check in the [benchmark guide](../benchmarks/README.md#first-run) twice with `benchmarks/memory.py` in place of `scripts/bench_fullcard_sglang.py`. Add `--ssd-ngram` only to the second command. Each result has a companion `.memory.jsonl` with active pinned bytes and process RSS before and after the sweep. These measurements are outside the decode timer.

> [!WARNING]
> Check host memory on each NUMA node allowed by the client. Keep other large jobs off those nodes. In one test the kernel killed a client when a node ran out of memory even though the machine still had free RAM. A lost queue can leave DMA outstanding. If the target reports `state=3` (faulted), stop using the controller. Do not force an unload, rebind or reset. The [Shared driver requires a host reboot](https://github.com/MiniMax-AI/MFlashKV/blob/752f8fef93dd637f163ed78709604aada715d284/target/README.md#shared-mode) before reuse.

After all clients have closed their links, verify that the queue is idle and stop the target. Keep other polling clients off the controller until STOP completes.

```bash
sudo "$MFLASHKV_ROOT/target/target_ctl" query 0 1 | grep -F "qid=1 state=0 depth=1024" &&
  sudo "$MFLASHKV_ROOT/target/target_ctl" stop 0 &&
  sudo rmmod mflashkv_target &&
  unset SHARED_PARTITION LOCAL_LIB
```
