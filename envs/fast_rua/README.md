# Fast-RUA-4B on LIBERO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This draft trains the [Fast-RUA](https://github.com/roboterax/Fast-RUA) planner through LIBERO episodes. The included tests run on CPU. The public training path still needs an end-to-end run.

## Supported Scope

- **RLinf version:** [806a80a57902ef9cd1a00e63d84a02912c6a96b3](https://github.com/RLinf/RLinf/commit/806a80a57902ef9cd1a00e63d84a02912c6a96b3) in the earlier GPU run. The recorded environment used PyTorch 2.12, Transformers 5.8.1 and SGLang 0.5.19 on ROCm. These versions describe that run, not a tested install matrix.
- **Upstream:** The adapter targets the [public LIBERO CLI](https://github.com/roboterax/Fast-RUA/blob/76cde4285fe89b47512dc12028fde914704b1dfa/examples/eval/eval_libero.sh). Supply a trusted Fast-RUA-4B-SFT checkpoint with its Qwen3.5 processor and chat template. The checkpoint revision and prompt parity with the earlier run remain unverified.
- **Capabilities:** A single-node entry point launches the agent loop and actor directly. It uses built-in GRPO and Qwen support, so no custom registry or `RLINF_EXT_MODULE` is required. The harness executes tools; LIBERO success gives reward 1 and failure gives 0. Missing verdicts discard the group.
- **Limitations:** Held-out evaluation uses a separate harness process. Checkpoint export, hardware control and multi-node routing remain out of scope. The earlier implementation used a different launcher and a ROCm vision projection workaround discussed in [RLinf#2126](https://github.com/RLinf/RLinf/pull/2126). This package leaves core and Transformers unchanged.

## Directory Layout

- `configs/grpo.yaml`: three updates, 32 groups of eight per update, 30 turns per episode and a 65,536-token context.
- `fast_rua/`: input generation, training driver, actor sampling, session adapter, renderer and episode service.
- `tests/test_recipe.py`: offline contracts.

## Install

Install RLinf first. From the pinned RLinf checkout, use the agentic installer on a supported platform:

```bash
bash requirements/install.sh agentic --engine sglang
```

Activate that environment. Verify that the platform provides compatible PyTorch, SGLang, `sglang-router`, `torch_memory_saver`, Ray and Qwen3.5 support before training. The installer alone has not been validated on ROCm. From the Hub root:

```bash
cd envs/fast_rua
python -m pip install -r requirements.txt
python -m pip check
```

Separately, follow [Fast-RUA setup](https://github.com/roboterax/Fast-RUA/tree/76cde4285fe89b47512dc12028fde914704b1dfa/harness/scripts/setup) for the harness and LIBERO Python environments, simulator assets and EGL libraries. Start a compatible SAM3 service with separately obtained weights. Use an isolated, disposable simulation environment without credentials or access to physical robots. Model-generated tools execute code.

## Usage

Run both terminals from `envs/fast_rua` on the same host and network namespace. In the harness environment set `FAST_RUA_ROOT` to the absolute upstream checkout, `RUA_HARNESS_LIBERO_PYTHON` to the simulator interpreter and `SAM3_URL` to the service URL. Export `RUA_HARNESS_LIBERO_ENV` and `RUA_HARNESS_EGL_DEVICE` if needed.

```bash
export PYTHONPATH="$FAST_RUA_ROOT/harness/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
python -m rua_harness.benches.run --help
python -m fast_rua.episode
```

In the RLinf environment export `RUA_MODEL` as the absolute checkpoint directory. Choose disjoint actor and rollout ranges visible to Ray. This example reserves a separate device for SAM3. Use a fresh absolute output directory outside the checkout. Start Ray with these variables available to all workers.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RUA_ACTORS=4-7 RUA_ROLLOUTS=0-1
export RUA_OUTPUT="$HOME/fast-rua-$(date +%s)"
python -m fast_rua.train --cfg job --resolve
python -m fast_rua.train
```

Leave loopback ports 18790–18792 free. Stop the episode service after training. It deletes temporary episode records. The trainer keeps the state list and diagnostics under `RUA_OUTPUT`.

## Record and replay held-out episodes

Run from `envs/fast_rua` with `omegaconf` installed. The split checks all 1,400 training IDs from `fast_rua.inputs.states()`. It reserves initial states 35–49 for the same 40 tasks, giving 600 pairs under the [LIBERO protocol](https://github.com/roboterax/Fast-RUA/blob/76cde4285fe89b47512dc12028fde914704b1dfa/harness/src/rua_harness/benches/libero/protocol.py).

To record one pair, use the isolated harness environment from the setup above. Set `EVAL_API_BASE` to your trusted model's Chat Completions base URL ending in `/v1`. Set `EVAL_OUT` to a fresh directory per checkpoint. The training service still accepts only trials 0–34.

The harness requires a nonempty API key even when a local server skips authentication. The example uses a placeholder for that server and disables the default key file. If your endpoint requires authentication, remove the `OPENAI_API_KEY=local-eval` prefix and set `OPENAI_API_KEY` in the harness environment. Keep keys out of the command and recording directory.

```bash
python -m fast_rua.evaluate split > held-out.jsonl
OPENAI_API_KEY=local-eval python -m fast_rua.evaluate record --task libero_goal_t0 --seed 35 --out "$EVAL_OUT" \
  --set "api_base=$EVAL_API_BASE" --set api_key_file= --set model=fast-rua-4b-sft \
  --set api=openai --set responses=false --set stream=false --set "sam3_url=$SAM3_URL"
```

Set `EPISODE` to the directory printed by `record`. The command exits with status 1 for harness errors or missing verdicts. With a valid verdict and no harness errors, it exits with status 0 even if the task failed.

Keep the files together and private. Each line in `requests.jsonl` contains a full request with the original images and tool definitions. Repeated images can consume substantial disk space. Only `record` enables this trace. The following commands replay from turn 2 into `replay.jsonl` and summarize the entire run. For a single-turn episode, omit `--from-turn 2`.

```bash
python -m fast_rua.evaluate replay "$EPISODE" --from-turn 2 > replay.jsonl
python -m fast_rua.evaluate summarize "$EVAL_OUT"
```

Replay starts at the selected turn (default 1). It pairs each recorded request with the assistant's calls and arguments, tool responses by ID from `transcript.json`, and the final verdict from `result.json`. Replay runs offline without calling the model, executing tools or restoring simulator state. A failed final request can have a null assistant reply.

The summary also accepts ordinary saved harness runs. Only error-free records at the expected initial state with matching boolean values in `result.json` for `success` and `verdict.success` count toward `success_rate_valid`. With no valid verdicts it returns `null`. Check the counts for task failures, missing verdicts, harness errors and unrecorded states. Duplicate or out-of-split records raise an error.

## Verification and Results

For CPU tests alone, install `pytest` and `omegaconf` in a separate environment, then run from the project directory:

```bash
python -B -m pytest -q -p no:cacheprovider tests
```

CPU tests check the held-out split against the shuffled list of 1,400 training states (trials 0–34) and audit synthetic records, including tool call IDs, missing replies and replay from a later turn. They also check OmegaConf resolution, queue depth, tool parsing, turn deltas and the CLI/result boundary. Live evaluation, Hydra composition and Ray remain untested.

For a GPU smoke test, inspect `updates.*.jsonl` for eight groups per rank and changed finite parameter samples on four ranks per update. Compare TensorBoard gradient norms and synchronized versions against `versions.*.jsonl`, which records the first observed generation per version per worker. Expect finite positive norms and generation on versions 1 and 2. The last sync may have no subsequent generation. The optimizer horizon is 60 steps, but the runner stops at three, before the first save at five.

An earlier native-scheduling smoke run generated on versions 1–3. The historical checkpoint used fixed-order scheduling and separate held-out evaluation. Neither run tested this package. A longer historical run hit a GPU memory access fault; long-run stability remains open.
