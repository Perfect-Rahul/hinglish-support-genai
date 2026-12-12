#!/usr/bin/env python3
"""LoRA fine-tuning with plain transformers Trainer + peft (made for a free Colab T4).

    python train_lora.py --base-model Qwen/Qwen3-1.7B --output-dir outputs/qwen3-1.7b-lora

Saves to --output-dir:
    adapter/              LoRA adapter + tokenizer (what predict.py and the Hub upload use)
    log_history.json      Trainer log history (train loss, eval loss, lr per step)
    loss_curve.png        train + validation loss
    train_summary.json    settings, trainable parameter count, wall time

T4 notes: fp16=True, bf16=False (T4 has no bf16). The base weights are loaded in
fp16 but the LoRA weights are kept in fp32 - otherwise the fp16 GradScaler
raises "Attempting to unscale FP16 gradients".
"""
import argparse
import json
import math
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import build_messages, end_of_turn, format_prompt, read_jsonl, target_json  # noqa: E402

TRAIN_SEED = 6173
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


_ANSWER_SUFFIX = {}


def answer_suffix(tokenizer, row):
    """What the chat template puts after the answer text (e.g. '<|im_end|>\\n').

    Worked out once from the template's own rendering of a full conversation, so
    training sees exactly the token sequence the model is expected to generate.
    """
    key = tokenizer.name_or_path
    if key not in _ANSWER_SUFFIX:
        suffix = end_of_turn(tokenizer)
        try:
            prompt = format_prompt(tokenizer, row["input"])
            answer = target_json(row["output"])
            full = tokenizer.apply_chat_template(
                build_messages(row["input"]) + [{"role": "assistant", "content": answer}],
                tokenize=False, enable_thinking=False)
            if full.startswith(prompt + answer):
                suffix = full[len(prompt + answer):]
        except Exception:
            pass
        _ANSWER_SUFFIX[key] = suffix
        print(f"answer suffix from chat template: {suffix!r}")
    return _ANSWER_SUFFIX[key]


def encode(tokenizer, row, max_len):
    """input_ids for prompt + answer; labels are -100 on every prompt token."""
    prompt = format_prompt(tokenizer, row["input"])
    answer = target_json(row["output"]) + answer_suffix(tokenizer, row)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    truncated = len(p_ids) + len(a_ids) > max_len
    if truncated:  # never cut the answer or the system prompt; drop the end of the user message
        keep_tail = tokenizer(format_prompt(tokenizer, "")[-40:], add_special_tokens=False)["input_ids"]
        p_ids = p_ids[:max_len - len(a_ids) - len(keep_tail)] + keep_tail
    return {"input_ids": p_ids + a_ids, "labels": [-100] * len(p_ids) + a_ids, "truncated": truncated}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        width = max(len(b["input_ids"]) for b in batch)
        ids, labels, mask = [], [], []
        for b in batch:
            pad = width - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            mask.append([1] * len(b["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}


def plot_losses(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    train = [(h["step"], h["loss"]) for h in history if "loss" in h and "step" in h]
    val = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(7, 4))
    if train:
        ax.plot(*zip(*train), label="train loss", linewidth=1.2)
    if val:
        ax.plot(*zip(*val), "o-", label="validation loss", linewidth=1.5)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy (answer tokens only)")
    ax.set_title("LoRA fine-tuning loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--output-dir", default="outputs/qwen3-1.7b-lora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=640)
    ap.add_argument("--eval-steps", type=int, default=40)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=TRAIN_SEED)
    ap.add_argument("--limit-train", type=int, default=None, help="debug: use only N training rows")
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=-1, help="debug: stop after N steps")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model

    set_seed(args.seed)
    use_cuda = torch.cuda.is_available()
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base_model,
                                                 dtype=torch.float16 if use_cuda else torch.float32)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg, autocast_adapter_dtype=True)
    for p in model.parameters():  # belt and braces: trainable (LoRA) weights in fp32
        if p.requires_grad:
            p.data = p.data.float()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_trainable:,} / {n_total:,} ({100 * n_trainable / n_total:.3f}%)")

    train_rows = read_jsonl(args.train)[:args.limit_train]
    val_rows = read_jsonl(args.val)[:args.limit_val]
    train_ds = [encode(tokenizer, r, args.max_len) for r in train_rows]
    val_ds = [encode(tokenizer, r, args.max_len) for r in val_rows]
    lens = sorted(len(x["input_ids"]) for x in train_ds)
    print(f"train rows {len(train_ds)}, val rows {len(val_ds)}; tokens/row median {lens[len(lens) // 2]}, "
          f"max {lens[-1]}; answer tokens/row ~{sum(sum(l != -100 for l in x['labels']) for x in train_ds) / len(train_ds):.0f}; "
          f"truncated rows: {sum(x['truncated'] for x in train_ds + val_ds)}")
    for x in train_ds + val_ds:
        x.pop("truncated")

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    targs = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(args.warmup_frac * total_steps)),
        weight_decay=0.0,
        logging_steps=5,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="no",
        fp16=use_cuda,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        optim="adamw_torch",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=Collator(tokenizer.pad_token_id))
    t0 = time.time()
    trainer.train()
    final_eval = trainer.evaluate()
    wall = time.time() - t0

    adapter_dir = os.path.join(args.output_dir, "adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    history = trainer.state.log_history
    with open(os.path.join(args.output_dir, "log_history.json"), "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)
    plot_losses(history, os.path.join(args.output_dir, "loss_curve.png"))
    summary = {
        "base_model": args.base_model, "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "max_len": args.max_len,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "targets": LORA_TARGETS},
        "trainable_params": n_trainable, "total_params": n_total, "train_rows": len(train_ds),
        "val_rows": len(val_ds), "optimizer_steps": trainer.state.global_step,
        "final_eval_loss": final_eval.get("eval_loss"), "wall_time_sec": round(wall, 1),
        "fp16": use_cuda, "device": torch.cuda.get_device_name(0) if use_cuda else "cpu",
    }
    with open(os.path.join(args.output_dir, "train_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"adapter saved to {adapter_dir}; loss curve at {os.path.join(args.output_dir, 'loss_curve.png')}")


if __name__ == "__main__":
    main()
