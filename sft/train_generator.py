"""Fine-tune a skill generator on prompt and response pairs."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

IGNORE_INDEX = -100


class SFTDataset:
    def __init__(self, rows: Iterable[dict[str, Any]], tokenizer: Any, max_length: int):
        self.examples = [_tokenize_example(row, tokenizer, max_length) for row in rows]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]


class SFTDataCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, examples: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_length = max(len(example["input_ids"]) for example in examples)
        input_ids = []
        attention_mask = []
        labels = []
        for example in examples:
            padding_length = max_length - len(example["input_ids"])
            input_ids.append(example["input_ids"] + [self.pad_token_id] * padding_length)
            attention_mask.append([1] * len(example["input_ids"]) + [0] * padding_length)
            labels.append(example["labels"] + [IGNORE_INDEX] * padding_length)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT training for skill generator.")
    parser.add_argument("--data", required=True, help="Path to skill generator SFT JSONL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--valid-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument(
        "--save-strategy",
        choices=("steps", "epoch", "no"),
        default="steps",
        help='"epoch" saves at each epoch end, inside the training loop.',
    )
    parser.add_argument(
        "--save-only-model",
        action="store_true",
        help="Skip optimizer/scheduler/rng state in checkpoints (no resume, much less IO).",
    )
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--fsdp", default="", help='e.g. "full_shard auto_wrap" to shard params/grads/optimizer across GPUs.')
    parser.add_argument("--fsdp-layer-cls", default="", help="Transformer block class to wrap, e.g. Qwen2DecoderLayer.")
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    rows = _load_jsonl(args.data)
    train_rows, valid_rows = _split_by_question_id(rows, args.valid_ratio, args.seed)

    print(f"[sft-skill-generator] data={args.data} train={len(train_rows)} valid={len(valid_rows)}", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {"trust_remote_code": args.trust_remote_code}
    model_kwargs["torch_dtype"] = _get_torch_dtype("bfloat16")
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False} if args.fsdp else None
        )
        model.config.use_cache = False

    train_dataset = SFTDataset(train_rows, tokenizer, args.max_length)
    valid_dataset = SFTDataset(valid_rows, tokenizer, args.max_length)
    data_collator = SFTDataCollator(tokenizer.pad_token_id)

    fsdp_kwargs: dict[str, Any] = {}
    if args.fsdp:
        fsdp_config: dict[str, Any] = {"state_dict_type": "FULL_STATE_DICT"}
        if args.fsdp_layer_cls:
            fsdp_config["transformer_layer_cls_to_wrap"] = [args.fsdp_layer_cls]
        fsdp_kwargs = {"fsdp": args.fsdp, "fsdp_config": fsdp_config}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_only_model=args.save_only_model,
        save_total_limit=args.save_total_limit,
        max_grad_norm=args.max_grad_norm,
        bf16=True,
        report_to=[],
        remove_unused_columns=False,
        seed=args.seed,
        **fsdp_kwargs,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=data_collator,
    )
    trainer.train()
    if trainer.is_world_process_zero():
        _promote_final_checkpoint(args.output_dir, trainer.state.global_step)
        tokenizer.save_pretrained(args.output_dir)
        print(f"[sft-skill-generator] saved={args.output_dir}", flush=True)
    _destroy_distributed_process_group()


def _promote_final_checkpoint(output_dir: str, global_step: int) -> None:
    checkpoint_dir = Path(output_dir) / f"checkpoint-{global_step}"
    weights = list(checkpoint_dir.glob("model*.safetensors"))
    if not weights:
        raise RuntimeError(
            f"no model weights in {checkpoint_dir}; use --save-strategy epoch so the "
            "final step is checkpointed inside the training loop"
        )
    for source in sorted(checkpoint_dir.iterdir()):
        if source.name.startswith("model") or source.name in ("config.json", "generation_config.json"):
            source.replace(Path(output_dir) / source.name)
    print(f"[sft-skill-generator] promoted {checkpoint_dir.name} -> {output_dir}", flush=True)


def _load_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _split_by_question_id(
    rows: list[dict[str, Any]], valid_ratio: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["question_id"]].append(row)

    question_ids = list(grouped.keys())
    random.Random(seed).shuffle(question_ids)
    valid_count = max(1, min(len(question_ids) - 1, int(len(question_ids) * valid_ratio)))

    valid_ids = set(question_ids[:valid_count])
    train_rows = [r for qid in question_ids if qid not in valid_ids for r in grouped[qid]]
    valid_rows = [r for qid in question_ids if qid in valid_ids for r in grouped[qid]]
    return train_rows, valid_rows


def _tokenize_example(row: dict[str, Any], tokenizer: Any, max_length: int) -> dict[str, list[int]]:
    prompt = str(row["prompt"])
    response = str(row["response"])
    prompt_text, full_text = _format_training_text(prompt, response, tokenizer)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids):]
    if len(full_ids) > max_length:
        full_ids = full_ids[-max_length:]
        labels = labels[-max_length:]
    return {"input_ids": full_ids, "labels": labels}


def _format_training_text(prompt: str, response: str, tokenizer: Any) -> tuple[str, str]:
    user_message = {"role": "user", "content": prompt}
    assistant_message = {"role": "assistant", "content": response}
    if getattr(tokenizer, "chat_template", None):
        prompt_text = tokenizer.apply_chat_template(
            [user_message], tokenize=False, add_generation_prompt=True
        )
        full_text = tokenizer.apply_chat_template(
            [user_message, assistant_message], tokenize=False, add_generation_prompt=False
        )
        if full_text.startswith(prompt_text):
            return prompt_text, full_text
    prompt_text = prompt.rstrip() + "\n"
    eos_token = tokenizer.eos_token or ""
    return prompt_text, prompt_text + response + eos_token


def _get_torch_dtype(name: str):
    import torch
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def _destroy_distributed_process_group() -> None:
    try:
        import torch.distributed as dist
    except ImportError:
        return
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
