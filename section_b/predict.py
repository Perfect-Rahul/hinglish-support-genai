#!/usr/bin/env python3
"""Run a base model, a merged model or a LoRA adapter over a JSONL file.

    python predict.py --model-dir <folder or HF repo id> --input test.jsonl --output preds.jsonl

Input rows look like {"id": ..., "input": ..., "output": {...}} ("output" is
optional and ignored). The output file gets exactly one line per input row, in
the same order: {"id": ..., "output": {...}}. If generation or parsing fails for
a row, that row still gets a line with an all-null output (intent "other",
sentiment "neutral").

A sidecar file <output>.raw.jsonl keeps the raw generation and whether it was
valid JSON; evaluate.py reads it for the valid-JSON metric.

If --model-dir contains adapter_config.json it is treated as a PEFT/LoRA
adapter: the base model named in that config (or --base-model) is loaded and
the adapter applied on top. Otherwise --model-dir is loaded as a full model.
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import fallback_output, format_prompt, normalize_output, parse_generation, read_jsonl, end_of_turn  # noqa: E402


def find_adapter_config(model_dir):
    """Path to adapter_config.json (local or downloaded from the Hub), or None."""
    local = os.path.join(model_dir, "adapter_config.json")
    if os.path.isdir(model_dir):
        return local if os.path.isfile(local) else None
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(model_dir, "adapter_config.json")
    except Exception:
        return None


def load_model(model_dir, base_override=None, device="cpu"):
    dtype = torch.float16 if device == "cuda" else torch.float32
    adapter_cfg = find_adapter_config(model_dir)
    if adapter_cfg:
        with open(adapter_cfg, encoding="utf-8") as fh:
            base_name = base_override or json.load(fh)["base_model_name_or_path"]
        print(f"[predict] LoRA adapter detected; base model = {base_name}", file=sys.stderr)
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_dir)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(base_name)
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(base_name, dtype=dtype)
        model = PeftModel.from_pretrained(base, model_dir)
        model = model.merge_and_unload()  # plain model again, no adapter overhead at inference
    else:
        name = base_override or model_dir
        print(f"[predict] loading full model {name}", file=sys.stderr)
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    tokenizer.padding_side = "left"  # decoder-only batched generation needs left padding
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.to(device).eval()
    return model, tokenizer


@torch.no_grad()
def generate_batch(model, tokenizer, texts, max_new_tokens, device):
    prompts = [format_prompt(tokenizer, t) for t in texts]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    stop_ids = list({tokenizer.convert_tokens_to_ids(end_of_turn(tokenizer)), tokenizer.eos_token_id} - {None})
    out = model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        temperature=None, top_p=None, top_k=None,
        eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = out[:, enc["input_ids"].shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def main():
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, help="local folder or Hugging Face repo id")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-model", default=None, help="override the base model of a LoRA adapter")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--raw-output", default=None, help="default: <output>.raw.jsonl")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (debugging)")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows = read_jsonl(args.input)
    if args.limit:
        rows = rows[:args.limit]
    ids = [str(r.get("id", i)) for i, r in enumerate(rows)]
    texts = [str(r.get("input", "")) for r in rows]
    raws = [None] * len(rows)

    model, tokenizer = load_model(args.model_dir, args.base_model, device)
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))  # similar lengths per batch
    t0 = time.time()
    for start in range(0, len(order), args.batch_size):
        idx = order[start:start + args.batch_size]
        try:
            outs = generate_batch(model, tokenizer, [texts[i] for i in idx], args.max_new_tokens, device)
            for i, o in zip(idx, outs):
                raws[i] = o
        except Exception as exc:  # e.g. OOM: retry one by one, never drop a row
            print(f"[predict] batch failed ({exc!r}); retrying rows one by one", file=sys.stderr)
            if device == "cuda":
                torch.cuda.empty_cache()
            for i in idx:
                try:
                    raws[i] = generate_batch(model, tokenizer, [texts[i]], args.max_new_tokens, device)[0]
                except Exception as exc2:
                    print(f"[predict] row {ids[i]} failed: {exc2!r}", file=sys.stderr)
        done = min(start + args.batch_size, len(order))
        print(f"[predict] {done}/{len(order)} rows, {time.time() - t0:.0f}s", file=sys.stderr)

    raw_path = args.raw_output or args.output + ".raw.jsonl"
    for path in (args.output, raw_path):
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
    n_valid = 0
    with open(args.output, "w", encoding="utf-8", newline="\n") as f_out, \
            open(raw_path, "w", encoding="utf-8", newline="\n") as f_raw:
        for rid, raw in zip(ids, raws):
            obj, info = parse_generation(raw)
            output = normalize_output(obj) if info["parsed"] else fallback_output()
            n_valid += info["strict"]
            f_out.write(json.dumps({"id": rid, "output": output}, ensure_ascii=False) + "\n")
            f_raw.write(json.dumps({"id": rid, "raw": raw, **info}, ensure_ascii=False) + "\n")
    print(f"[predict] wrote {len(ids)} rows to {args.output} (strict valid JSON: {n_valid}/{len(ids)}); "
          f"raw generations in {raw_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
