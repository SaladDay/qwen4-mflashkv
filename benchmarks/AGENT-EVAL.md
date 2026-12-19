# Agent evaluation

[Index v0.4](../results/system/TASKS.md) · [Earlier paired results](../results/agents/README.md) · [Selected issues and checksums](agents/swe100.jsonl) · [Scoring](agents/scores.py)

We compare the same software issues and tool episodes with one attempt per model. Compare Original with Native to measure the combined effects of page selection, cache preference, prefetch and final ranking. Compare the trained variants with Native to hold the read policy fixed.

| Setting | `original` | `native` | `distill`, `index`, `mixer` |
| --- | --- | --- | --- |
| Weights | Pinned Qwen4 NVFP4 | Same base | Same base plus one update |
| Selection | On demand | L−3, then rerank | L−3, then rerank |
| Residency bonus | 0 | 0.15 | 0.15 |

All arms use greedy decoding with thinking enabled, a 131,072-token input ceiling, 6,144 new tokens per call, an 8,192-token prefill chunk and 71 FP8 projections. We render the complete conversation again at each step. A worker serves one episode at a time. The GPU holds 26,214 KV pages (about 102 MiB), the equivalent of a 2 GiB pool shared by 20 active requests. The store has 49,152 pages per layer. It uses [mapped host memory](test-pages.patch) in place of the disk so multiple workers can evaluate independently. The same CUDA code handles selection, residency and attention. Timings from this build do not measure SSD performance.

## Prepare a worker

Use Linux, Python 3.12, Docker with GPU support and an unprivileged account with Docker access. Start at the repository root. Follow the [base setup](../runtime/README.md#start-without-a-storage-target) and [install Distill](../runtime/README.md#install-the-jointly-trained-model). Use the original model directory in `MODEL`. Keep `distill.safetensors` and `linear.safetensors` in a private `WORK`. Give each worker a separate GPU and writable cache. Use a dedicated machine for untrusted code. Never point the simulator at a directory containing credentials. The sandbox has resource limits and no network or device mounts. Docker alone does not provide a separate kernel.

For the [pinned MFlashKV checkout](../runtime/README.md#build-the-local-backend) only build the two CUDA libraries. Leave the NVMe target detached. Agent quality runs use the same Qwen4 distribution as the earlier SWE trial, pinned by [image digest](agents/image.txt). This image already recognizes SM120. The physical benchmarks use the main runtime image.

```bash
unset SHARED_PARTITION LOCAL_LIB ADAPTER
export GPU=0
ag=benchmarks/agents
image=$(cat "$ag/image.txt")
docker pull "$image"
make -C "$MFLASHKV_ROOT" cuda-local lru-cuda ARCH=sm_120 DEPTH=1024
diag=$(mktemp -d)
cp -R src Makefile "$diag/"
patch -d "$diag" -p1 <benchmarks/test-pages.patch
make -C "$diag" local LOCAL_PAGES=49152 MFLASHKV_ROOT="$MFLASHKV_ROOT"
test ! -e "$WORK/pages.so"
cp "$diag/build/libmflashkv_qwen4_local_49152.so" "$WORK/pages.so"
export DATA=/path/to/new-agent-data
export RUNS=/path/to/new-agent-runs
mkdir -m 700 "$DATA" "$RUNS"
```

## SWE-bench Verified

Use the public [Verified test split](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified). Export the original columns as JSON Lines, preserving the two test lists as their original strings. The [loader](agents/tasks.py) checks the base commit, question, test patch and test identifiers against the previous 100 cases. These are a historical, unevenly distributed subset. They cover 65 Django, 28 SymPy, five Pylint and two Requests issues.

```bash
python3 -m pip install datasets
python3 - <<'PY'
from datasets import load_dataset
import json, os
from pathlib import Path
examples = load_dataset("SWE-bench/SWE-bench_Verified", split="test")
with (Path(os.environ["DATA"]) / "verified.jsonl").open("x") as out:
    for row in examples:
        print(json.dumps(row), file=out)
PY
for repo in django/django sympy/sympy pylint-dev/pylint psf/requests; do
  git clone --bare "https://github.com/$repo.git" "$DATA/repos/${repo/\//_}.git"
done
python3 "$ag/tasks.py" "$DATA"
for env in site site_old mswe_env; do
  python3 -m pip install --target "$DATA/$env" --no-deps -r "$ag/$env.txt"
done
python3 "$ag/evaluate.py" swe original "$DATA" "$RUNS" --controls
python3 "$ag/evaluate.py" swe distill "$DATA" "$RUNS" --trace
```

We reuse the [runner](../scripts/run_swebench_eval_v2.py) and [selected tests](../scripts/preflight_verify_v2.py) with [mini-swe-agent](https://mini-swe-agent.com/) 2.4.6 and the bundled `benchmarks/swebench_backticks` configuration. The [adapter](agents/sandbox.py) sends model calls over a pipe, records actions and defers grading to a fresh sandbox. The agent can access its own repository and dependencies. It receives the issue description without the gold patch, test patch or grading labels. Each attempt allows 30 model calls. Commands time out at 45 seconds. Tests time out at 60 seconds. Candidate patches are evaluated on a clean copy after restoring the files affected by the test patch. Even if the agent runs out of steps, its working diff can still pass. Report passes with an explicit submission separately. The result is a local selected-test pass rate. The official SWE-bench harness runs a different evaluation.

## BFCL v4 long context

Use all 200 cases of [BFCL](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) `multi_turn_long_context` from [bfcl-eval 2026.3.23](https://pypi.org/project/bfcl-eval/2026.3.23/). The subdirectory mounted in the simulator should contain only the dependencies below.

```bash
python3 -m pip install --target "$DATA/bfcl" --no-deps bfcl-eval==2026.3.23 \
  tree_sitter==0.21.3 tree-sitter-java==0.21.0 tree-sitter-javascript==0.21.4 \
  mpmath==1.3.0 tenacity==9.1.2 filelock==3.20.0
python3 "$ag/evaluate.py" bfcl original "$DATA/bfcl" "$RUNS"
python3 "$ag/evaluate.py" bfcl distill "$DATA/bfcl" "$RUNS"
python3 "$ag/scores.py" "$RUNS"
```

The [model adapter](agents/motor.py) uses Qwen4’s chat template, SGLang’s reasoning parser and the native `Qwen4Detector` with the tool schema for that episode. The [simulator](agents/bf_session.py) accepts public method calls with literal arguments. It runs the package's long-context environments, checks each turn's state and returned values, and counts the entire episode as one task. A response without a parsed call advances to the next user turn. The simulator stops the episode after more than 20 tool steps in a turn. The log counts malformed calls and unclosed reasoning blocks. We retain an earlier tokenizer-only run in the results because the two parsers disagree on the type of some arguments. The earlier adapter prepended the prompt’s opening think marker to the generated IDs and called `parse_assistant_response_ids` in the pinned model’s `encoding_qwen4.py`. In that trial a truncated, unparseable reply stayed in the history as raw text. This is a custom model integration with the BFCL checker. Only the selected split is evaluated.

For parallel execution, start one process per GPU with distinct `GPU` values. For three workers use `--stride 3` and assign `--start 0`, `--start 1` and `--start 2` to different workers. The reported trials assigned the next unused episode as each GPU became free. Partial results never count as a complete pair.

## Hold the read policy fixed

The commands above reproduce the initial pair. For the additional trials, keep the same pinned base, linear projections, tasks, parsers and limits. Native requires no update. Place the two [verified updates](../runtime/README.md#index-checkpoints) at `$WORK/index.safetensors` and `$WORK/mixer.safetensors`. Run each arm once, using a fresh output directory for any repeat.

```bash
for arm in native index mixer; do
  python3 "$ag/evaluate.py" swe "$arm" "$DATA" "$RUNS"
  python3 "$ag/evaluate.py" bfcl "$arm" "$DATA/bfcl" "$RUNS"
done
python3 "$ag/scores.py" "$RUNS" --pair native index
python3 "$ag/scores.py" "$RUNS" --pair native mixer
python3 "$ag/scores.py" "$RUNS" --pair index mixer
```

Use `results/agents` in place of `"$RUNS"` to recompute the published pairs without generating answers. The default is Original versus Distill. The SWE environment checks from `--controls` apply to every model pair. They are matched by issue ID. SWE grades the final diff even when the agent hits its call limit. `submitted_and_passed` requires an explicit submission as well.

## Replay real session inputs on NVMe

The optional `--trace` keeps private model inputs, including tool output and reasoning. Keep the run directory private. The [packer](agents/pack_trace.py) selects issues 21 through 84 in the fixed list and takes the first longest actual input at or below 65,536 tokens from each. It verifies the token lengths against the model log. This replays one call per session in a single batch, without running the tools. Both systems receive the same Distill histories.

```bash
test -z "${SHARED_PARTITION:-}"
docker run --rm --read-only --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/bench:ro" -v "$MODEL:/model:ro" -v "$RUNS:/runs:ro" -v "$WORK:/work" \
  --tmpfs /tmp:rw,size=1g -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e QWEN4_MODEL_PATH=/model \
  --entrypoint python3 "$image" -B /bench/benchmarks/agents/pack_trace.py /runs /work/real64.jsonl.gz
```

Follow the [physical storage setup](../runtime/README.md#attach-one-disposable-partition) only on a dedicated scratch partition. **Raw I/O destroys existing data.** Stop all other GPU and storage work on that machine first. Use the standard, unpatched Local library.

```bash
export LOCAL_LIB="$PWD/build/libmflashkv_qwen4_local_2228224.so"
replay=(python3 -B -u benchmarks/complete.py --inputs /work/real64.jsonl.gz
        --context 65536 --batch 64 --chunk 8192 --max-new 256 --hbm-slots 917504
        --fp8-linear /work/linear.safetensors)
RESULT=agent-original.json bash runtime/run.sh "${replay[@]}" --mode offload_m0_v2
RESULT=agent-distill.json bash runtime/run.sh "${replay[@]}" --mode offload_m3_v2 \
  --adaptation /work/distill.safetensors --bonus .15
```

For Native, use the Distill replay command with `ADAPTER=native:residual`, omit `--adaptation` and keep `--bonus .15`. For Index and Index + Mixer keep `ADAPTER` unset and substitute the corresponding update. Give each run a distinct `RESULT`. Use the same packed input file throughout. Follow the [shutdown steps](../runtime/README.md) after the final run. Count active history as the sum of actual input lengths times 10 KiB. For decode throughput, remove the first token produced by prefill from each nonempty response, sum the tokens before EOS and divide by the batch's `decode_s`. Finished requests hold their slots. The denominator includes the time until the final request stops or reaches the 256-token limit.
