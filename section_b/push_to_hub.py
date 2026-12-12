#!/usr/bin/env python3
"""Upload the LoRA adapter (plus loss curve, reports and a model card) to the Hugging Face Hub.

    HF_TOKEN=... HF_REPO_ID=user/qwen3-1.7b-hinglish-complaints-lora \
    python push_to_hub.py --run-dir outputs/qwen3-1.7b-lora \
        --base-report outputs/base/preds.report.json --ft-report outputs/ft/preds.report.json
"""
import argparse
import json
import os
import shutil
import tempfile

from results_table import load_rows, table


def model_card(repo_id, summary, results_md):
    base = summary.get("base_model", "Qwen/Qwen3-1.7B")
    lora = summary.get("lora", {})
    return f"""---
base_model: {base}
library_name: peft
license: apache-2.0
language:
- en
- hi
tags:
- lora
- peft
- hinglish
- information-extraction
- customer-support
pipeline_tag: text-generation
---

# {repo_id.split('/')[-1]}

LoRA adapter for **{base}** that turns an Indian e-commerce / food / grocery / pharmacy
customer message (English or Roman-script Hinglish) into JSON:

```json
{{"intent": "...", "sentiment": "...", "order_id": "...", "product_name": "...", "city": "...", "amount_inr": 0}}
```

intent: late_delivery, missing_item, damaged_item, wrong_item, refund_status, payment_issue,
cancel_order, other. sentiment: positive, neutral, negative. Missing fields are null.

## Usage

```bash
python predict.py --model-dir {repo_id} --input test.jsonl --output preds.jsonl
```

`predict.py` (in the project repo) reads `adapter_config.json`, loads the base model, applies
this adapter, merges it and decodes greedily with the same system prompt used in training.

## Training

- Data: 1,620 synthetic training rows (procedurally generated, about 40% Hinglish), 210 validation rows.
- LoRA r={lora.get('r')}, alpha={lora.get('alpha')}, dropout={lora.get('dropout')}, targets: {', '.join(lora.get('targets', []))}
- Epochs {summary.get('epochs')}, lr {summary.get('lr')}, cosine schedule, effective batch {summary.get('batch_size', 0) * summary.get('grad_accum', 0)}, max length {summary.get('max_len')}
- fp16 on a {summary.get('device')}, seed {summary.get('seed')}; prompt tokens masked out of the loss
- Trainable parameters: {summary.get('trainable_params', 0):,}
- Final validation loss: {summary.get('final_eval_loss')}

![loss curve](loss_curve.png)

## Results (210-row held-out synthetic test set)

{results_md}

The test set is synthetic and comes from the same generator as the training data (with some
templates, products and cities held out), so these numbers are optimistic for real traffic.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="outputs/qwen3-1.7b-lora", help="train_lora.py --output-dir")
    ap.add_argument("--repo-id", default=os.environ.get("HF_REPO_ID"))
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--base-report", default=None)
    ap.add_argument("--ft-report", default=None)
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()
    if not args.repo_id or not args.token:
        raise SystemExit("set HF_REPO_ID and HF_TOKEN (env or --repo-id/--token)")

    from huggingface_hub import HfApi

    with open(os.path.join(args.run_dir, "train_summary.json"), encoding="utf-8") as fh:
        summary = json.load(fh)
    rows = []
    if args.base_report:
        rows.append(("Qwen3-1.7B base (no fine-tuning)", args.base_report))
    if args.ft_report:
        rows.append(("Qwen3-1.7B + this LoRA", args.ft_report))
    results_md = table(load_rows(rows)) if rows else "(not evaluated)"

    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(os.path.join(args.run_dir, "adapter"), tmp, dirs_exist_ok=True)
        for name in ("loss_curve.png", "log_history.json", "train_summary.json"):
            src = os.path.join(args.run_dir, name)
            if os.path.exists(src):
                shutil.copy(src, tmp)
        for label, path in (("base", args.base_report), ("finetuned", args.ft_report)):
            if path:
                shutil.copy(path, os.path.join(tmp, f"eval_{label}.json"))
        with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(model_card(args.repo_id, summary, results_md))

        api = HfApi(token=args.token)
        api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(folder_path=tmp, repo_id=args.repo_id, repo_type="model",
                          commit_message="Upload LoRA adapter, loss curve and eval reports")
    print(f"uploaded to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
