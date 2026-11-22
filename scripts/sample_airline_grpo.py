"""Sample Airline GRPO trajectories without updating model weights."""
import argparse
import asyncio
import json
import os
import site
from functools import lru_cache
from pathlib import Path

from train_airline_grpo import print_rollout, read_cases, rollout, rollout_steps
from airline_grpo_vllm import VllmRollouts
from verify_airline_custom_eval import make_env

TASKS = ("airline_grpo_001", "airline_grpo_027", "airline_grpo_047",
         "airline_grpo_085", "airline_grpo_090")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter")
    source.add_argument("--served-model", help="Use an already deployed vLLM model without loading an adapter.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--eval-site", type=Path)
    parser.add_argument("--task-id", action="append", help="Select a task; repeat for multiple tasks.")
    parser.add_argument("--deepseek-roles", action="store_true")
    parser.add_argument("--vllm-url", help="Use a local vLLM sampling server.")
    args = parser.parse_args()
    if args.served_model and not args.vllm_url:
        parser.error("--served-model requires --vllm-url.")
    if args.deepseek_roles and not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("Set DEEPSEEK_API_KEY for --deepseek-roles.")
    if args.eval_site:
        if not args.eval_site.is_dir():
            parser.error(f"Missing evaluation dependencies directory: {args.eval_site}")
        site.addsitedir(str(args.eval_site))

    cases = {row["id"]: row for row in read_cases(args.data)}
    selected = args.task_id or TASKS
    if missing := set(selected) - cases.keys():
        parser.error(f"Missing tasks: {sorted(missing)}")
    if any(cases[task].get("judge_checkpoints") for task in selected) and not args.deepseek_roles:
        parser.error("These tasks require --deepseek-roles for the judge checkpoints.")

    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("LOGURU_LEVEL", "ERROR")
    import torch
    from tau2.domains.airline.data_model import FlightDB
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    eos = list(dict.fromkeys(i for i in (tokenizer.eos_token_id,
                    tokenizer.convert_tokens_to_ids("<|im_end|>")) if i is not None))
    sampling = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                eos_token_id=eos, pad_token_id=tokenizer.pad_token_id or eos[0],
                                use_cache=True)
    if not args.vllm_url:
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                   attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False).to(device).eval()
    args.max_turns, args.max_context, args.max_new_tokens = 20, 12288, 512
    load_db = lru_cache(maxsize=4)(FlightDB.load)
    args.output.mkdir(parents=True, exist_ok=True)
    sampler = VllmRollouts(args.vllm_url, args.output) if args.vllm_url else None
    report = []
    for index, task_id in enumerate(selected):
        case = cases[task_id]
        writes = [{"name": c["name"], "arguments": c["arguments"]}
                  for c in case["checks"] if c["kind"] == "write"]
        target = args.output / f"{task_id}.json"
        if target.is_file():
            saved = json.loads(target.read_text(encoding="utf-8"))
            if saved["case"] != case or len(saved["rollouts"]) != 4:
                raise ValueError(f"Existing result has different task or incomplete samples: {target}")
            results = saved["rollouts"]
        else:
            seed = 20261121 + index * 4
            answer = {"reference_actions": writes}
            if sampler:
                streams = [rollout_steps(make_env(case, answer, load_db), case, tokenizer, eos, args)
                           for _ in range(4)]
                method = sampler.sample_served if args.served_model else sampler.sample_adapter
                model_source = args.served_model or Path(args.adapter).resolve()
                sampled = asyncio.run(method(
                    model_source, streams, eos, seed,
                    on_result=lambda i, result: print_rollout(task_id, i + 1, result)))
            else:
                env = make_env(case, answer, load_db)
                sampled = []
                for sample in range(4):
                    torch.manual_seed(seed + sample)
                    result = rollout(env, case, model, tokenizer, sampling, device, args)
                    print_rollout(task_id, sample + 1, result)
                    sampled.append(result)
            results = [{"sample": i, "reward": reward, "stop": stop, "checks_met": earned,
                        "messages": messages}
                       for i, (_, reward, stop, earned, messages) in enumerate(sampled, start=1)]
            partial = target.with_suffix(".json.tmp")
            partial.write_text(json.dumps({"case": case, "rollouts": results},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
            partial.replace(target)
        rewards = [r["reward"] for r in results]
        report.append({"task": task_id, "group": case["group"], "rewards": rewards,
                       "mixed_rewards": len(set(rewards)) > 1})
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
