# 在 RLinf 上用 LIBERO 训练 Fast-RUA-4B

[English](README.md) | [简体中文](README.zh-CN.md)

这份配方用 LIBERO 的任务成败训练 [Fast-RUA](https://github.com/roboterax/Fast-RUA) 规划器。离线测试已通过，公开包还没跑过端到端训练。

## 支持范围

- **RLinf 版本**：历史 GPU 运行使用 [806a80a57902ef9cd1a00e63d84a02912c6a96b3](https://github.com/RLinf/RLinf/commit/806a80a57902ef9cd1a00e63d84a02912c6a96b3)，ROCm 环境包含 PyTorch 2.12、Transformers 5.8.1 和 SGLang 0.5.19。全新安装的兼容性待验证。
- **上游依赖**：按 [Fast-RUA 公开入口](https://github.com/roboterax/Fast-RUA/blob/76cde4285fe89b47512dc12028fde914704b1dfa/examples/eval/eval_libero.sh) 调用 LIBERO。需自备可信的 Fast-RUA-4B-SFT 权重、Qwen3.5 处理器与对话模板。权重版本和提示词尚未与历史训练逐项核对。
- **接入方式**：单机入口直接启动智能体和训练进程，沿用 RLinf 内置的 Qwen 支持和 GRPO，无需设置 `RLINF_EXT_MODULE`。工具由 Fast-RUA 执行，LIBERO 判成功得 1，失败得 0，缺判定则整组丢弃。
- **限制**：留出集评测单独启动 Fast-RUA 评测进程。暂不支持权重导出、真机控制和跨节点路由。历史运行用过不同的启动器和 [RLinf#2126](https://github.com/RLinf/RLinf/pull/2126) 讨论的视觉投影替代实现。此包不改 RLinf 和 Transformers。

## 目录结构

- `configs/grpo.yaml`：更新三步，每步 32 组，每组 8 条；单条最多 30 轮，上下文上限 65,536 个 token。
- `fast_rua/`：初态生成、训练入口、参数采样、会话适配、提示词渲染和仿真服务。
- `tests/test_recipe.py`：离线测试。

## 安装

在支持的平台上，先到上述版本的 RLinf 仓库运行：

```bash
bash requirements/install.sh agentic --engine sglang
```

激活训练环境，确认 PyTorch、SGLang、`sglang-router`、`torch_memory_saver`、Ray 和 Qwen3.5 支持相互兼容。该安装命令在 ROCm 上尚未复验。回到 Hub 根目录运行：

```bash
cd envs/fast_rua
python -m pip install -r requirements.txt
python -m pip check
```

按 [Fast-RUA 安装说明](https://github.com/roboterax/Fast-RUA/tree/76cde4285fe89b47512dc12028fde914704b1dfa/harness/scripts/setup) 分开准备工具运行环境和 LIBERO 解释器，安装仿真资产与 EGL 库。另行取得 SAM3 权重并启动兼容服务。模型生成的工具会执行代码，仿真环境应隔离、可销毁，不带凭据也不连接真机。

## 使用方式

在同一主机、同一网络命名空间打开两个终端，工作目录均为 `envs/fast_rua`。在工具环境导出 `FAST_RUA_ROOT`（Fast-RUA 仓库绝对路径）、`RUA_HARNESS_LIBERO_PYTHON`（仿真解释器）和 `SAM3_URL`（服务地址）。按需设置 `RUA_HARNESS_LIBERO_ENV` 和 `RUA_HARNESS_EGL_DEVICE`。

```bash
export PYTHONPATH="$FAST_RUA_ROOT/harness/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
python -m rua_harness.benches.run --help
python -m fast_rua.episode
```

在训练环境导出 `RUA_MODEL`（权重目录绝对路径），为训练和采样分配互不重叠的设备，为 SAM3 单独留卡。输出目录须在仓库外，启动前不能已存在。确保所有 Ray 进程能读取这些变量。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RUA_ACTORS=4-7 RUA_ROLLOUTS=0-1
export RUA_OUTPUT="$HOME/fast-rua-$(date +%s)"
python -m fast_rua.train --cfg job --resolve
python -m fast_rua.train
```

预留本机端口 18790–18792。训练结束后停止仿真服务。服务会删除单条轨迹的临时记录，训练进程在 `RUA_OUTPUT` 保留初态清单与诊断文件。

## 记录和回放留出集中的回合

在前文配置的工具运行环境中安装 `omegaconf`，进入 `envs/fast_rua` 目录运行以下命令。脚本先核对 `fast_rua.inputs.states()` 生成的 1,400 个训练初态，再按 [LIBERO 协议](https://github.com/roboterax/Fast-RUA/blob/76cde4285fe89b47512dc12028fde914704b1dfa/harness/src/rua_harness/benches/libero/protocol.py) 为相同的 40 个任务各留出编号 35–49 的初态，共 600 条。

要记录其中一条，将 `EVAL_API_BASE` 设为可信模型服务的 Chat Completions 基础地址，以 `/v1` 结尾。每个检查点单独指定一个新的 `EVAL_OUT` 目录。训练服务仍只接受编号 0–34 的初态。

即使本地服务无需认证，工具运行环境也要求 API 密钥非空。示例为这类服务设置占位值，并禁用默认密钥文件。若服务需要认证，请移除命令前的 `OPENAI_API_KEY=local-eval`，在工具运行环境中设置 `OPENAI_API_KEY`。请勿将密钥写入命令或回合记录目录。

```bash
python -m fast_rua.evaluate split > held-out.jsonl
OPENAI_API_KEY=local-eval python -m fast_rua.evaluate record --task libero_goal_t0 --seed 35 --out "$EVAL_OUT" \
  --set "api_base=$EVAL_API_BASE" --set api_key_file= --set model=fast-rua-4b-sft \
  --set api=openai --set responses=false --set stream=false --set "sam3_url=$SAM3_URL"
```

将 `EPISODE` 设为 `record` 输出的回合目录。若评测程序出错或缺少判定，命令以状态码 1 退出。程序运行正常且判定有效时，即使任务失败，命令也以状态码 0 退出。

请将文件保存在一起并限制访问。只有 `record` 会写入 `requests.jsonl`，每行都包含当时的完整请求、图片和工具定义。多轮请求反复保存图片，可能占用大量空间。以下命令从第 2 轮开始回放，将结果写入 `replay.jsonl`，再汇总整个评测目录。如果回合只有一轮，省略 `--from-turn 2`。

```bash
python -m fast_rua.evaluate replay "$EPISODE" --from-turn 2 > replay.jsonl
python -m fast_rua.evaluate summarize "$EVAL_OUT"
```

回放从指定轮次开始，默认为第 1 轮。脚本从 `transcript.json` 读取助手的工具调用和参数，按调用 ID 匹配工具返回结果，最后从 `result.json` 读取终局判定。离线回放不会调用模型、重新执行工具或恢复仿真状态。最后一次请求若失败，助手回复可能为空。

汇总也支持普通评测目录。只有初态正确、运行无报错且 `result.json` 中 `success` 和 `verdict.success` 两个布尔值一致的记录才计入 `success_rate_valid`。没有有效判定时返回 `null`。请分别查看任务失败、缺少判定、运行错误和缺少记录的初态数。重复或超出留出集的记录会报错。

## 验证与结果

只跑 CPU 测试时，在独立环境安装 `pytest` 和 `omegaconf`，进入配方目录执行：

```bash
python -B -m pytest -q -p no:cacheprovider tests
```

CPU 测试核对留出集和 1,400 个训练初态（trial 0–34），用合成记录验证汇总、工具调用 ID、缺失回复和从中间轮次回放。其余测试覆盖 OmegaConf 插值、队列深度、工具解析、增量渲染、命令和判定读取。未运行在线评测、Hydra 组合或 Ray。

实机复测时，检查 `updates.*.jsonl` 中每步四个 rank 是否各消费八组、参数采样值是否有限且有变化。将 TensorBoard 中的梯度范数和同步版本与 `versions.*.jsonl` 对照，后者记录各进程首次见到每个版本的生成响应。梯度范数应为有限正数，版本 1、2 应有生成；最后一次同步后可能没有生成窗口。优化器按 60 步配置，默认三步结束，尚未到第五步保存点。

历史原生调度复测看到版本 1–3 的生成响应。历史权重来自另一次固定顺序训练，单独做过留出集评测。两次都没用本包。较长训练曾发生 GPU 访存故障，长期稳定性仍待验证。
