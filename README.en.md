# AirOps-RL

[简体中文](README.md)

AirOps-RL explores post-training for multi-turn, tool-using agents in the τ²-bench airline environment. It uses [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) as the base model, with two stages of LoRA supervised fine-tuning (SFT) followed by two rounds of Group Relative Policy Optimization (GRPO).

## Approach

- **Training data from failure analysis.** Compare the user's request, tool arguments, and final database state to identify errors such as incorrect paid baggage counts. Design paired tasks around these failures and replay reference calls to verify writes and payment changes.
- **Action-level SFT curriculum.** Convert 280 verified dialogues into 1,269 action examples. Retain the dialogue and tool history as context and compute loss on the current assistant action. Label difficulty by evidence retrieval, parameter derivation, and dependencies between operations.
- **User simulation and per-task rewards.** Use DeepSeek as a user simulator and an LLM judge. Define task-specific scoring checkpoints for authorization, tool results, payments, and final state. The program aggregates the judge's condition-level verdicts into a trajectory reward.
- **Asynchronous vLLM rollouts.** Use AsyncIO to run 20 concurrent trajectories per batch across five tasks. One GPU runs inference and another updates the LoRA adapter. The trainer loads its current adapter into vLLM for each rollout batch and reuses the token log probabilities returned by the server.

## Training configuration

All training stages use rank-16 LoRA. Generation uses no-thinking mode.

| Stage | Initialization | Training configuration |
|---|---|---|
| SFT Stage 1 | Qwen3-4B | 800 actions (560 easy, 240 medium), 3 epochs, learning rate `1e-4` |
| SFT Stage 2 | Stage 1 adapter | 450 actions (225 easy, 180 medium, 45 hard), 3 epochs, learning rate `5e-5` |
| GRPO Round 1 | SFT Stage 2 adapter | 100 tasks, 1 epoch, 4 rollouts per task, one attempted update per 5 tasks |
| GRPO Round 2 | GRPO Round 1 adapter | 100 shuffled tasks (40 for retaining skills and 60 targeting failure modes), 1 epoch, 4 rollouts per task, one attempted update and checkpoint per 5 tasks |

SFT uses 149 held-out actions for validation loss. Some training actions are reused across the two SFT stages. A GRPO batch can skip the optimizer update when it has no usable within-task reward variation.

## Results and limitations

Final database-state pass rates on the project's own frozen 150-task evaluation set:

| Model | Tasks passed | Pass rate |
|---|---:|---:|
| Qwen3-4B Base | 69/150 | 46.0% |
| SFT Stage 1 | 119/150 | 79.3% |
| SFT Stage 2 | 127/150 | 84.7% |
| GRPO Round 2 | 132/150 | 88.0% |

- **Limited training data.** SFT draws from 280 verified dialogues, and each GRPO round uses 100 tasks. More verified and diverse training scenarios could improve coverage of complex workflows and edge cases. That improvement remains to be measured on held-out tasks.
- **Evaluation settings varied.** The historical runs used different agent policy versions. The table reports observed scores. Isolating the effect of training requires a rerun with a fixed policy, user simulator, decoding configuration, and scorer.
- **Baggage calculation remains a weakness.** In the final run, 14 of the 18 failed tasks had a mismatch in the last baggage call's `nonfree_baggages` field. Final-state scoring also leaves process quality, such as authorization and quote accuracy, to separate checks.

## Release scope and usage

This repository contains the implementation and aggregate results. The custom SFT and GRPO datasets, the frozen evaluation set and answer keys, local database snapshots, rollout traces, and model adapters are not distributed. The reported benchmark scores cannot be reproduced directly from this repository alone.

To run the code with your own data, use Python 3.12, a BF16-capable CUDA environment, the [τ²-bench environment](https://github.com/sierra-research/tau2-bench), and the [public AReaL-tau2-data dependency](https://huggingface.co/datasets/inclusionAI/AReaL-tau2-data). See the [setup and command examples](README.md#使用代码).

| Entry point | Purpose |
|---|---|
| `scripts/tau2_airline.py` | Run an airline task with a compatible model API |
| `sft/train_lora.py` | Validate token boundaries and train the two-stage LoRA SFT curriculum |
| `scripts/train_airline_grpo.py` | Validate custom task JSONL, run GRPO, and resume from checkpoints |
| `scripts/run_deepseek_custom_eval.py` | Run concurrent evaluation with a user-supplied task set and answer keys |
