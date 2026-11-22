"""Single-GPU, multi-turn Qwen3 LoRA GRPO against native Airline tools."""
import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import site
import tempfile
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from airline_grpo_reward import RewardTracker, validate_case
from tau2_airline import announces_handoff
from verify_airline_custom_eval import make_env


@dataclass
class Turn:
    prompt: list
    generated: list
    old: object = None


def parse_action(text):
    calls = []
    for match in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        item = json.loads(match[1])
        if not isinstance(item["name"], str) or not isinstance(item["arguments"], dict):
            raise ValueError("expected a function name and argument object")
        calls.append(item)
    reply = re.sub(r"<tool_call>\s*.*?\s*</tool_call>", "", text, flags=re.S).strip()
    if "<tool_call>" in reply or "</tool_call>" in reply:
        raise ValueError("unterminated tool call")
    return reply, calls


def rollout(env, case, model, tokenizer, sampling, device, args):
    import torch

    stream = rollout_steps(env, case, tokenizer, sampling.eos_token_id, args)
    try:
        request = next(stream)
        while True:
            if callable(request):
                request = stream.send(request())
                continue
            prompt, budget = request
            with torch.no_grad():
                prompt_tensor = torch.tensor([prompt], device=device)
                output = model.generate(
                    input_ids=prompt_tensor, attention_mask=torch.ones_like(prompt_tensor),
                    generation_config=sampling, max_new_tokens=budget,
                )
            request = stream.send((output[0, len(prompt):].tolist(), None))
    except StopIteration as done:
        return done.value


def rollout_steps(env, case, tokenizer, eos_ids, args):
    env.reset()
    toolkit = env.env.tools
    tools = env.agent_tool_schema()
    supported = {tool["function"]["name"] for tool in tools}
    writes = {name for name in supported if toolkit.tool_mutates_state(name)}
    reward = RewardTracker(case, writes)
    deepseek = getattr(args, "deepseek_roles", False)
    if deepseek:
        from airline_grpo_deepseek import DeepSeekRoles
        roles = DeepSeekRoles(case)
    events = []
    messages = [{"role": "system", "content": env.policy},
                {"role": "user", "content": case["opening"]}]
    turns = []
    reason = "turn_limit"
    for _ in range(args.max_turns):
        prompt = tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True,
            enable_thinking=False, tokenize=True, return_dict=False,
        )
        budget = min(args.max_new_tokens, args.max_context - len(prompt))
        if budget <= 0:
            reason = "context_limit"
            break
        generated, old = yield prompt, budget
        if not generated:
            reason = "empty_response"
            break
        turns.append(Turn(prompt, generated, old))
        if generated[-1] not in eos_ids:
            reason = "generation_limit"
            break
        raw = tokenizer.decode(generated[:-1], skip_special_tokens=False)
        try:
            reply, calls = parse_action(raw)
        except (KeyError, TypeError, ValueError):
            events.append({"message": len(messages), "type": "malformed_output", "raw": raw})
            reason = "malformed_tool_call"
            break
        assistant = {"role": "assistant", "content": reply}
        if calls:
            assistant["tool_calls"] = [{"type": "function", "function": call} for call in calls]
        messages.append(assistant)
        if announces_handoff(reply):
            # Inspect parsed writes even when the assistant announces handoff in the same message.
            for call in calls:
                reward.before_call(call["name"], call["arguments"])
            reason = "unauthorized_write" if reward.violated else "agent_handoff"
            break
        if calls:
            for call in calls:
                name, values = call["name"], call["arguments"]
                if name == "transfer_to_human_agents":
                    reason = "agent_handoff"
                    break
                if not reward.before_call(name, values):
                    events.append({"message": len(messages)-1, "tool": name, "args": values,
                                   "blocked": True})
                    reason = "unauthorized_write"
                    break
                if name not in supported:
                    messages.append({"role": "tool", "content": "Error: Unknown tool."})
                    continue
                order = toolkit.db.reservations.get(values.get("reservation_id", "")) if name in writes else None
                before = order.model_dump(mode="json") if order is not None else None
                result = env.call_official(name, values)
                if deepseek:
                    events.append({"message": len(messages)-1, "tool": name, "args": values,
                                   "success": not result.error, "before": before, "result": result.content})
                reward.observe(name, values, result.content, not result.error, before)
                messages.append({"role": "tool", "content": result.content})
                if reward.violated:
                    reason = "unauthorized_write"
                    break
            if reason in {"agent_handoff", "unauthorized_write"}:
                break
            continue
        if not reply:
            reason = "empty_response"
            break
        reply = (yield lambda: roles.user_turn(messages, reward, events)) if deepseek else reward.user_reply(reply)
        if not reply:
            reason = roles.stop_reason if deepseek else "user_done"
            break
        messages.append({"role": "user", "content": reply})
    if deepseek:
        anchor = toolkit.db.reservations.get(case.get("anchor_reservation", ""))
        final_order = anchor.model_dump(mode="json") if anchor is not None else None
        verdict, score = yield lambda: roles.judge(messages, events, reason, final_order)
        messages = [*messages, {"role": "audit", "events": events, "deepseek_judgment": verdict}]
        return turns, score, reason, sorted(verdict["passed"]), messages
    return turns, reward.reward(), reason, sorted(reward.earned), messages


def token_log_probs(model, turn, device):
    import torch
    target = torch.tensor(turn.generated, device=device, dtype=torch.long)
    ids = torch.tensor([turn.prompt + turn.generated], device=device, dtype=torch.long)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(turn.generated) + 1).logits[0, :-1]
    return -torch.nn.functional.cross_entropy(logits.float(), target, reduction="none")


def group_advantages(rewards):
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    return [(r - mean) / (std + 1e-8) for r in rewards]


def optimize(model, optimizer, group, advantages, device, repeats, epsilon):
    import torch
    if not any(advantage and member[0] for member, advantage in zip(group, advantages, strict=True)):
        return None
    model.eval()
    with torch.no_grad():
        for (turns, *_), advantage in zip(group, advantages, strict=True):
            if advantage:
                for turn in turns:
                    if turn.old is None:
                        turn.old = token_log_probs(model, turn, device).cpu()
    norm = 0.0
    model.train()
    for _ in range(repeats):
        optimizer.zero_grad(set_to_none=True)
        for (turns, *_), advantage in zip(group, advantages, strict=True):
            if not advantage or not turns:
                continue
            denominator = len(group) * sum(len(t.generated) for t in turns)
            for turn in turns:
                current = token_log_probs(model, turn, device)
                ratio = (current - turn.old.to(device)).exp()
                surrogate = torch.minimum(ratio * advantage,
                                          ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)
                (-surrogate.sum() / denominator).backward()
        norm = float(torch.nn.utils.clip_grad_norm_(
            [param for param in model.parameters() if param.requires_grad], 1.0,
            error_if_nonfinite=True))
        optimizer.step()
    return norm


def read_cases(path):
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                validate_case(row)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            rows.append(row)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Training data must be nonempty with unique IDs")
    return rows


def make_rollout_env(case, load_db):
    reference = [{"name": check["name"], "arguments": check["arguments"]}
                 for check in case["checks"] if check["kind"] == "write"]
    return make_env(case, {"reference_actions": reference}, load_db)


def print_rollout(task_id, sample, result):
    _, reward, stop, checks, _ = result
    print(json.dumps({"task": task_id, "sample": sample, "reward": reward,
                      "stop": stop, "checks_met": checks}), flush=True)


def save_checkpoint(output, model, tokenizer, optimizer, state):
    import torch
    path = output / f"checkpoint-{state['groups']:08d}"
    if path.is_dir():
        return
    temp = Path(tempfile.mkdtemp(dir=output, prefix=".saving-"))
    model.save_pretrained(temp)
    tokenizer.save_pretrained(temp)
    torch.save(optimizer.state_dict(), temp / "optimizer.pt")
    (temp / "progress.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    temp.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--adapter", required=True, type=Path, help="Trainable rank-16 SFT adapter.")
    parser.add_argument("--output", type=Path, default=Path("runs/airline_grpo"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--max-context", type=int, default=12288)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--updates-per-group", type=int, default=1)
    parser.add_argument("--tasks-per-update", type=int, default=5,
                        help="Number of task groups in one optimizer batch.")
    parser.add_argument("--save-steps", type=int, default=25, help="Checkpoint every N prompt groups.")
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--max-groups", type=int, help="Stop after N new groups, useful for smoke tests.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-data", action="store_true", help="Validate the schema without loading weights.")
    parser.add_argument("--save-traces", action="store_true", help="Store all visible dialogues for audit.")
    parser.add_argument("--vllm-url", help="Local vLLM server URL, for asynchronous rollout.")
    parser.add_argument("--deepseek-roles", action="store_true", help="Use separate DeepSeek customer and judge calls.")
    parser.add_argument("--eval-site", type=Path, help="Optional site-packages containing tau2.")
    args = parser.parse_args()
    if (min(args.epochs, args.lora_rank, args.learning_rate, args.max_turns, args.max_context,
            args.max_new_tokens, args.updates_per_group, args.tasks_per_update, args.save_steps) <= 0
            or args.group_size < 2 or (args.max_groups is not None and args.max_groups < 1)):
        parser.error("Use positive settings and a group size of at least 2.")
    rows = read_cases(args.data)
    if args.check_data:
        print(f"Validated {len(rows)} training cases.")
        return
    if any(row.get("judge_checkpoints") for row in rows) and not args.deepseek_roles:
        parser.error("This dataset requires --deepseek-roles for the judge checkpoints.")
    if args.deepseek_roles:
        if not os.environ.get("DEEPSEEK_API_KEY"):
            parser.error("Set DEEPSEEK_API_KEY for --deepseek-roles.")
    if args.eval_site:
        if not args.eval_site.is_dir():
            parser.error(f"Missing evaluation dependencies: {args.eval_site}")
        site.addsitedir(str(args.eval_site))

    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("LOGURU_LEVEL", "ERROR")
    import torch
    from peft import PeftModel, PeftConfig
    from tau2.domains.airline.data_model import FlightDB
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Training requires a CUDA GPU with BF16 support.")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(args.output.glob("checkpoint-*"))
    if args.resume and not checkpoints:
        parser.error("No checkpoint found in output directory.")
    if not args.resume and any(args.output.iterdir()):
        parser.error("Output already contains files. Use --resume or choose a fresh directory.")
    signature = {key: value for key, value in vars(args).items()
                 if key not in {"data", "output", "resume", "check_data", "max_groups", "save_traces", "deepseek_roles"}}
    if args.deepseek_roles:
        signature["deepseek_model"] = os.environ.get("GRPO_DEEPSEEK_MODEL", "deepseek-flash")
    signature["adapter"] = str(args.adapter.resolve())
    signature["eval_site"] = str(args.eval_site) if args.eval_site else None
    signature["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    start_adapter = checkpoints[-1] if args.resume else args.adapter
    progress = {"epoch": 0, "next_case": 0, "groups": 0, "updates": 0, "config": signature}
    if args.resume:
        progress = json.loads((start_adapter / "progress.json").read_text(encoding="utf-8"))
        if progress["config"] != signature:
            parser.error("Resume requires the same dataset and training config.")
    config = PeftConfig.from_pretrained(start_adapter)
    if getattr(config, "r", None) != args.lora_rank or getattr(config, "rank_pattern", {}):
        parser.error(f"Expected an SFT adapter with constant LoRA rank {args.lora_rank}.")

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    eos = list(dict.fromkeys([tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]))
    eos = [i for i in eos if i is not None]
    sampling = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                eos_token_id=eos, pad_token_id=tokenizer.pad_token_id or eos[0],
                                use_cache=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                               attn_implementation="sdpa")
    if base.config.model_type != "qwen3" or args.max_context > base.config.max_position_embeddings:
        parser.error("Expected Qwen3 and a context length within the model's window.")
    model = PeftModel.from_pretrained(base, start_adapter, is_trainable=True).to(device)
    # Sampling and loss forwards must use the same distribution.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        if hasattr(module, "attention_dropout"):
            module.attention_dropout = 0.0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.learning_rate)
    if args.resume:
        optimizer.load_state_dict(torch.load(start_adapter / "optimizer.pt", map_location=device,
                                             weights_only=True))
    load_db = lru_cache(maxsize=4)(FlightDB.load)
    from airline_grpo_vllm import VllmRollouts
    sampler = VllmRollouts(args.vllm_url, args.output) if args.vllm_url else None
    initial_groups = progress["groups"]
    for epoch in range(progress["epoch"], args.epochs):
        schedule = rows.copy()
        random.Random(args.seed + epoch).shuffle(schedule)
        batch_rollouts, batch_advantages = [], []
        last_checkpoint_group = progress["groups"]
        sampled = deque()
        for index in range(progress["next_case"], len(schedule)):
            case = schedule[index]
            model.eval()
            if sampler:
                if not sampled:
                    count = args.tasks_per_update
                    if args.max_groups is not None:
                        count = min(count, args.max_groups - (progress["groups"] - initial_groups))
                    pending = schedule[index:index + count]
                    streams = [rollout_steps(make_rollout_env(row, load_db), row, tokenizer, eos, args)
                               for row in pending for _ in range(args.group_size)]

                    def on_result(position, result):
                        case_index, sample_index = divmod(position, args.group_size)
                        print_rollout(pending[case_index]["id"], sample_index + 1, result)

                    results = asyncio.run(sampler.sample(model, streams, eos,
                                                         args.seed + progress["groups"] * args.group_size,
                                                         on_result=on_result))
                    sampled.extend(results[i:i + args.group_size]
                                   for i in range(0, len(results), args.group_size))
                group = sampled.popleft()
            else:
                env = make_rollout_env(case, load_db)
                torch.manual_seed(args.seed + progress["groups"])
                group = []
                for sample in range(1, args.group_size + 1):
                    result = rollout(env, case, model, tokenizer, sampling, device, args)
                    print_rollout(case["id"], sample, result)
                    group.append(result)
            rewards = [member[1] for member in group]
            batch_rollouts.extend(group)
            batch_advantages.extend(group_advantages(rewards))
            progress["groups"] += 1
            limit_reached = args.max_groups is not None and progress["groups"] - initial_groups >= args.max_groups
            batch_finished = (len(batch_rollouts) == args.tasks_per_update * args.group_size
                              or index + 1 == len(schedule) or limit_reached)
            norm = None
            if batch_finished:
                norm = optimize(model, optimizer, batch_rollouts, batch_advantages, device,
                                args.updates_per_group, epsilon=0.2)
                batch_rollouts.clear()
                batch_advantages.clear()
            if norm is not None:
                progress["updates"] += args.updates_per_group
            progress["next_case"] = index + 1
            metric = {"epoch": epoch + 1, "case": case["id"], "groups": progress["groups"],
                      "updates": progress["updates"], "rewards": rewards, "grad_norm": norm,
                      "stops": [member[2] for member in group],
                      "checks_met": [member[3] for member in group]}
            print(json.dumps(metric), flush=True)
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(metric) + "\n")
            if args.save_traces:
                directory = args.output / "traces"
                directory.mkdir(exist_ok=True)
                payload = {"group": progress["groups"], "case": case["id"],
                           "rollouts": [{"reward": r, "stop": reason, "checks": checks, "messages": messages}
                                        for _, r, reason, checks, messages in group]}
                (directory / f"{progress['groups']:08d}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if batch_finished and not limit_reached and (
                    progress["groups"] // args.save_steps > last_checkpoint_group // args.save_steps):
                save_checkpoint(args.output, model, tokenizer, optimizer, progress)
                last_checkpoint_group = progress["groups"]
            if limit_reached:
                save_checkpoint(args.output, model, tokenizer, optimizer, progress)
                return
        progress.update(epoch=epoch + 1, next_case=0)
    save_checkpoint(args.output, model, tokenizer, optimizer, progress)
    model.save_pretrained(args.output / "adapter")
    tokenizer.save_pretrained(args.output / "adapter")


if __name__ == "__main__":
    main()
