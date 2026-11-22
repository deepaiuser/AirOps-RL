# AirOps-RL

[English](README.en.md)

AirOps-RL 是一个面向多轮工具调用的 Agent 后训练项目。它接入 τ²-bench 航空工具环境，用 Qwen3-4B 学习查询订单、完成授权后的业务写入，以及处理用户拒绝和分阶段提出的需求。

## 方法与实现

- **基于失败轨迹造数。** 对照对话、工具参数、支付记录和数据库终态，定位支付 ID 未查证、付费行李件数误算及组合操作漏执行。第二轮 GRPO 使用 100 道任务，其中 40 道保持既有能力，60 道针对已知弱点，包含 18 对行李额度对照题。参考调用在数据库快照上回放核验。
- **两阶段逐动作 SFT。** 将 280 条核验通过的对话转换成 1,269 条动作样本。保留完整历史，屏蔽提示词和历史消息的损失，只监督当前 Agent 动作。难度 rubric 考察取证跨度、参数推导和操作依赖。第二阶段从第一阶段 LoRA 继续，提高中等及困难样本占比。
- **用户模拟与逐题奖励。** DeepSeek 用户模拟器按剧本澄清、授权、拒绝或终止。每题的评分检查点（match points）定义应核对的工具结果、写入、支付记录或答案。AI 裁判返回条件是否满足和证据，程序汇总权重。训练环境拦截超出授权范围的写入，并记录尝试供判分。
- **双 GPU 异步 rollout。** 一张卡运行 vLLM，另一张卡更新 LoRA。AsyncIO 并发推进每批 5 题、每题 4 条轨迹。每批导出当前 LoRA 并动态加载到 vLLM，复用采样端返回的 token ID 和旧策略 log probability。在 4 条同题轨迹内计算相对优势，各题都没有有效训练信号时跳过更新。检查点保存适配器、优化器和数据进度。

## 训练配置

基础模型是 [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B)。SFT 和 GRPO 均使用 rank-16 LoRA，生成采用 no-thinking 模式。

| 阶段 | 初始化 | 数据与训练参数 |
|---|---|---|
| SFT 第一阶段 | Qwen3-4B | 800 条逐动作样本（560 简单、240 中等），3 个 epoch，学习率 `1e-4` |
| SFT 第二阶段 | 第一阶段 LoRA | 450 条逐动作样本（225 简单、180 中等、45 困难），3 个 epoch，学习率 `5e-5` |
| GRPO 第一轮 | 第二阶段 SFT LoRA | 100 道任务，1 个 epoch，每题采样 4 条轨迹，每 5 题尝试一次更新 |
| GRPO 第二轮 | 第一轮 GRPO LoRA | 100 道任务（40 道保持既有能力、60 道定向任务），打乱后训练 1 个 epoch，每题采样 4 条轨迹，每 5 题尝试一次更新并保存断点 |

SFT 使用 149 条验证动作计算验证损失。两个阶段的训练样本数按各阶段使用的记录统计，其中部分动作会在两阶段复用。第二轮 GRPO 将 vLLM 采样与 LoRA 更新分别放在两张 GPU 上，每批并发调度 20 条轨迹。

## 本地实验结果

同一套 150 道自建冻结测试题的数据库终态通过数如下。各阶段使用过不同版本的 Agent 政策，这组数字用于报告各次实测成绩。

| 模型 | 通过数 | 通过率 |
|---|---:|---:|
| Qwen3-4B Base | 69/150 | 46.0% |
| SFT 第一阶段 | 119/150 | 79.3% |
| SFT 第二阶段 | 127/150 | 84.7% |
| 第二轮 GRPO | 132/150 | 88.0% |

第二轮 GRPO 的组合题通过 24/30。这些结果来自项目自建测试集，采用数据库终态通过率。

## 已知局限与改进方向

- **训练数据规模较小。** SFT 样本来自 280 条核验通过的对话，两轮 GRPO 各使用 100 道任务。复杂组合和边界场景的覆盖仍有限，后续可以补充经过回放核验的多样化任务，并用独立测试集验证泛化表现。
- **行李付费件数仍是主要失误。** 第二轮 GRPO 的 18 道未通过题中，14 道最后一次行李调用的 `nonfree_baggages` 与答案键不同。后续可逐题核对会员等级、舱位变更、整单额度和已有付费件数，继续构造定向对照任务。
- **训练增益需要控制变量验证。** 早期模型与第二轮 GRPO 的历史评测使用了不同版本的 Agent 政策。要量化训练的独立增益，需要固定政策、用户模拟器、解码参数和评分规则后重跑，并核对逐题改善与退步。
- **终态评分与过程评分各有用途。** 上表只统计数据库终态。报价是否有工具依据、写入前是否取得明确授权等过程质量需结合对话与工具事件单独核验。LLM 裁判也可能误判，例如混淆已有付费件数和本次新增费用。

## 数据与权重发布范围

本仓库公开实现代码、配置和聚合实验结果。项目自建 SFT 和 GRPO 训练数据、150 道冻结测试题及答案键、数据库快照副本、运行轨迹和模型权重均留在本地。目前无法直接使用公开仓库复现上述私有题集的分数。运行代码时，可独立获取下文列出的公开上游环境和数据，并准备自己的训练或评测样本。

## 使用代码

推荐在 Linux、Python 3.12 和支持 BF16 的 CUDA 环境中运行。推理服务与训练依赖可以装在各自的虚拟环境。

```bash
git clone https://github.com/sierra-research/tau2-bench.git external/tau2-official
git -C external/tau2-official checkout c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4
python -m pip install -e external/tau2-official
export TAU2_DATA_DIR="$PWD/external/tau2-official/data"
```

独立准备 [AReaL-tau2-data](https://huggingface.co/datasets/inclusionAI/AReaL-tau2-data) 并放到 `data/AReaL-tau2-data/`。保留其原有目录结构。使用兼容的 OpenAI 接口提供模型服务，`AIRLINE_API_BASE` 指向其 `/v1`。以下命令以公开任务和手动用户模式检查环境接入。

```bash
export AIRLINE_API_BASE=http://127.0.0.1:8000/v1
python scripts/tau2_airline.py --task-id airline_1 --model YOUR_SERVED_MODEL
```

### SFT

训练入口为 `sft/train_lora.py`。安装训练依赖前先根据显卡和 CUDA 环境准备 PyTorch，再安装 `sft/requirements.txt`。SFT 数据目录需要 `airline_tools.json`、`stage1_train.jsonl`、`stage2_train.jsonl` 和 `validation.jsonl`。每条动作样本包含 `action_id`、消息数组 `prompt`，以及仅含一条 assistant 消息的 `completion`。

```bash
python sft/train_lora.py --stage 1 --model Qwen/Qwen3-4B --data data/sft --preflight
python sft/train_lora.py --stage 1 --model Qwen/Qwen3-4B --data data/sft --output runs/sft
python sft/train_lora.py --stage 2 --model Qwen/Qwen3-4B --data data/sft --output runs/sft
```

`scripts/score_airline_sft_actions.py` 和 `scripts/prepare_airline_sft_curriculum.py` 提供动作难度打标与数据配比的实现，可参考其中的输入约定接入自己的轨迹。

### GRPO

自备训练 JSONL。每题需要唯一 `id`、相对于公开数据集目录的 `db_path`、初始用户消息 `opening`、`checks` 和 `phases`。写入授权阶段以 `write_check` 引用检查项下标，并提供转入该阶段的提案条件及用户确认文本。检查项可以核验读取结果、写入结果、支付变更、报价或答案。可选的 `judge_checkpoints` 将一个或多个底层条件组织成计分点。具体字段由 `scripts/airline_grpo_reward.py` 校验。

```bash
MODEL=Qwen/Qwen3-4B
ADAPTER=runs/sft/stage2/adapter
python scripts/train_airline_grpo.py --data data/grpo/train.jsonl --adapter "$ADAPTER" --check-data
```

使用 DeepSeek 角色时，在运行环境中配置 `DEEPSEEK_API_KEY`。异步训练需要另行启动 vLLM，并在服务进程设置 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`，启用 LoRA，允许 rank 16，把服务绑定到 `127.0.0.1`。服务和训练进程需要看到同一个适配器快照路径。

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
  vllm serve "$MODEL" --host 127.0.0.1 --port 8001 \
  --enable-lora --max-lora-rank 16 --max-model-len 16384 --generation-config vllm
```

在另一个终端运行训练。首次从 SFT2 启动时使用其 adapter，继续下一轮时将 `--adapter` 指向上一轮最终 adapter。

```bash
CUDA_VISIBLE_DEVICES=1 python -u scripts/train_airline_grpo.py \
  --model Qwen/Qwen3-4B --adapter runs/sft/stage2/adapter \
  --data data/grpo/train.jsonl --output runs/grpo \
  --vllm-url http://127.0.0.1:8001/v1 --deepseek-roles \
  --epochs 1 --lora-rank 16 --group-size 4 --tasks-per-update 5 --save-steps 5
```

中断后保留相同参数和输出目录，追加 `--resume` 从已保存的断点恢复。最终适配器保存到 `runs/grpo/adapter`。如需独立评测，将自备题集及答案键写入 `data/airline_custom_eval_v1/cases.jsonl` 和 `oracles.jsonl`，再运行 `scripts/run_deepseek_custom_eval.py --help` 查看模型、输出及并发参数。自建题集的参考调用可用 `scripts/verify_airline_custom_eval.py` 中的回放函数核验。
