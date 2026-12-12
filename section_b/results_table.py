#!/usr/bin/env python3
"""Print the README results table from evaluate.py reports.

    python results_table.py --row "Qwen3-1.7B base" outputs/base/preds.report.json \
                            --row "Qwen3-1.7B + LoRA" outputs/ft/preds.report.json
"""
import argparse
import json

FIELD_ORDER = ["intent", "sentiment", "order_id", "product_name", "city", "amount_inr"]


def table(rows):
    lines = ["| Model | Valid JSON (strict) | Parseable JSON | Field micro-F1 | Exact match |",
             "|---|---|---|---|---|"]
    for name, rep in rows:
        lines.append(f"| {name} | {rep.get('valid_json_strict', float('nan')):.3f} | "
                     f"{rep.get('parseable_json', float('nan')):.3f} | {rep['field_micro_f1']:.3f} | "
                     f"{rep['exact_match']:.3f} |")
    lines += ["", "| Model | " + " | ".join(FIELD_ORDER) + " |", "|---|" + "---|" * len(FIELD_ORDER)]
    for name, rep in rows:
        lines.append(f"| {name} (field accuracy) | " +
                     " | ".join(f"{rep['fields'][f]['accuracy']:.3f}" for f in FIELD_ORDER) + " |")
    return "\n".join(lines)


def load_rows(pairs):
    rows = []
    for name, path in pairs:
        with open(path, encoding="utf-8") as fh:
            rows.append((name, json.load(fh)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", nargs=2, action="append", metavar=("NAME", "REPORT_JSON"), required=True)
    args = ap.parse_args()
    print(table(load_rows(args.row)))


if __name__ == "__main__":
    main()
