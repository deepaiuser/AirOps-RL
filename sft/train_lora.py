"""Train the two-stage Airline curriculum with completion-only LoRA on Qwen3-4B."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "Qwen/Qwen3-4B"


def encode(tokenizer, row, tools):
    prompt, completion = row["prompt"], row["completion"]
    if len(completion) != 1 or completion[0]["role"] != "assistant":
        raise ValueError(f"{row['action_id']}: expected exactly one assistant completion")
    options = {"tools": tools, "enable_thinking": False, "tokenize": False}
    prefix = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, **options)
    full = tokenizer.apply_chat_template(prompt + completion, add_generation_prompt=False, **options)
    if not full.startswith(prefix) or len(full) == len(prefix):
        raise ValueError(f"{row['action_id']}: tokenizer template has no matching completion boundary")
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    start = len(prefix_ids)
    if full_ids[:start] != prefix_ids or len(full_ids) == start:
        raise ValueError(f"{row['action_id']}: token boundary does not match rendered prompt")
    if completion[0].get("tool_calls"):
        target = full[len(prefix):]
        if target.count("<tool_call>") != len(completion[0]["tool_calls"]):
            raise ValueError(f"{row['action_id']}: a target tool call was lost during rendering")
    return {"input_ids": full_ids, "labels": [-100] * start + full_ids[start:]}


def load_encoded(path, tokenizer, tools, max_length):
    records = []
    lengths = []
    too_long = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            encoded = encode(tokenizer, row, tools)
            length = len(encoded["input_ids"])
            lengths.append(length)
            if length > max_length:
                too_long.append((row["action_id"], length))
            else:
                records.append(encoded)
    if not lengths:
        raise ValueError(f"{path}: no records")
    lengths.sort()
    p95 = lengths[math.ceil(len(lengths) * 0.95) - 1]
    print(f"{path.name}: {len(lengths)} examples, p95={p95}, max={lengths[-1]}, "
          f"over limit={len(too_long)}", flush=True)
    if too_long:
        raise ValueError(f"Increase --max-length to preserve tool and authorization history. "
                         f"Longest sample is {lengths[-1]} tokens. Examples: {too_long[:3]}")
    return records


def collate(rows, pad_token, torch):
    width = max(len(row["input_ids"]) for row in rows)
    ids, labels, masks = [], [], []
    for row in rows:
        length = len(row["input_ids"])
        pad = width - length
        ids.append(row["input_ids"] + [pad_token] * pad)
        labels.append(row["labels"] + [-100] * pad)
        masks.append([1] * length + [0] * pad)
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(masks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--stage", choices=("1", "2"), required=True)
    parser.add_argument("--max-length", type=int, default=12288)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--grad-accumulation", type=int, default=8)
    parser.add_argument("--save-steps", type=int, default=25, help="Optimizer updates between checkpoints.")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--preflight", action="store_true", help="Check token boundaries and lengths without loading weights.")
    parser.add_argument("--resume", action="store_true", help="Resume the latest checkpoint within this stage.")
    args = parser.parse_args()
    if min(args.epochs, args.max_length, args.grad_accumulation, args.save_steps) <= 0:
        parser.error("--epochs, --max-length, --grad-accumulation and --save-steps must be positive")
    if args.max_steps == 0 or args.max_steps < -1 or (args.eval_limit is not None and args.eval_limit < 1):
        parser.error("invalid training or validation limit")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tools = json.loads((args.data / "airline_tools.json").read_text(encoding="utf-8"))
    train = load_encoded(args.data / f"stage{args.stage}_train.jsonl", tokenizer, tools, args.max_length)
    validation = load_encoded(args.data / "validation.jsonl", tokenizer, tools, args.max_length)
    if args.preflight:
        return
    if args.eval_limit is not None:
        validation = validation[:args.eval_limit]

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("This configuration requires a CUDA GPU with BF16 support.")
    stage_path = args.output / f"stage{args.stage}"
    checkpoint = get_last_checkpoint(str(stage_path)) if stage_path.is_dir() else None
    if args.resume and checkpoint is None:
        parser.error(f"No checkpoint found in {stage_path}")
    if not args.resume and stage_path.exists() and any(stage_path.iterdir()):
        parser.error(f"{stage_path} already contains output; use --resume or another --output.")
    previous = args.output / "stage1" / "adapter"
    if args.stage == "2" and not (previous / "adapter_config.json").is_file():
        parser.error(f"Stage 2 needs the Stage 1 adapter at {previous}.")

    set_seed(20261121)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                attn_implementation="sdpa")
    if args.stage == "1":
        config = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                            "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, config)
    else:
        model = PeftModel.from_pretrained(model, previous, is_trainable=True)
    model.config.use_cache = False
    model.print_trainable_parameters()

    arguments = TrainingArguments(
        output_dir=str(stage_path), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accumulation,
        learning_rate=1e-4 if args.stage == "1" else 5e-5,
        warmup_steps=5 if args.max_steps < 0 else 0, lr_scheduler_type="cosine",
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", logging_steps=5, eval_strategy="epoch",
        prediction_loss_only=True, save_strategy="steps", save_steps=args.save_steps, save_total_limit=2,
        report_to="none", seed=20261121, remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=arguments, train_dataset=train, eval_dataset=validation,
                      processing_class=tokenizer,
                      data_collator=lambda rows: collate(rows, tokenizer.pad_token_id, torch))
    trainer.train(resume_from_checkpoint=checkpoint if args.resume else None)
    adapter = stage_path / "adapter"
    trainer.save_model(str(adapter))
    trainer.save_state()
    print(f"Saved LoRA adapter to {adapter}", flush=True)


if __name__ == "__main__":
    main()
