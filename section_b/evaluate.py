#!/usr/bin/env python3
"""Score predictions against gold labels.

    python evaluate.py --gold data/test.jsonl --pred preds.jsonl [--dump-errors 5]

Metrics (see README for the exact definitions):
  valid JSON (strict)   share of raw generations that are a JSON object as-is
  parseable             share where a JSON object could be recovered (fences / light repair)
  field micro-F1        over the 6 fields; TP = pred non-null and correct, FP = pred non-null
                        and wrong, FN = gold non-null and pred wrong or null
  per-field accuracy    null == null counts as correct
  exact match           all 6 fields correct

The valid-JSON numbers come from the <pred>.raw.jsonl sidecar written by predict.py.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIELDS, fallback_output, field_match, normalize_output, read_jsonl  # noqa: E402


def score(gold_rows, pred_by_id, raw_by_id=None):
    tp = fp = fn = 0
    per_field = {f: {"tp": 0, "fp": 0, "fn": 0, "correct": 0} for f in FIELDS}
    exact, missing_preds, errors = 0, 0, []
    for g in gold_rows:
        gid = str(g["id"])
        gold = g["output"]
        if gid in pred_by_id:
            pred = normalize_output(pred_by_id[gid])
        else:
            missing_preds += 1
            pred = fallback_output()
        wrong = []
        for f in FIELDS:
            ok = field_match(f, gold.get(f), pred.get(f))
            pf = per_field[f]
            g_has, p_has = gold.get(f) is not None, pred.get(f) is not None
            if ok:
                pf["correct"] += 1
                if p_has:
                    pf["tp"] += 1
            else:
                wrong.append(f)
                if p_has:
                    pf["fp"] += 1
                if g_has:
                    pf["fn"] += 1
        if not wrong:
            exact += 1
        else:
            errors.append({"id": gid, "input": g.get("input"), "gold": gold, "pred": pred, "wrong_fields": wrong,
                           "raw": (raw_by_id or {}).get(gid, {}).get("raw")})
    n = len(gold_rows)
    report = {"n": n, "missing_predictions": missing_preds, "fields": {}}
    for f, c in per_field.items():
        tp += c["tp"]; fp += c["fp"]; fn += c["fn"]
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        report["fields"][f] = {"accuracy": c["correct"] / n if n else 0.0, "precision": p, "recall": r,
                               "f1": 2 * p * r / (p + r) if p + r else 0.0, **c}
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    report.update({
        "field_micro_precision": precision, "field_micro_recall": recall,
        "field_micro_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "exact_match": exact / n if n else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
    })
    if raw_by_id is not None:
        ids = [str(g["id"]) for g in gold_rows]
        report["valid_json_strict"] = sum(bool(raw_by_id.get(i, {}).get("strict")) for i in ids) / n if n else 0.0
        report["parseable_json"] = sum(bool(raw_by_id.get(i, {}).get("parsed")) for i in ids) / n if n else 0.0
    return report, errors


def print_report(report, label):
    print(f"\n=== {label} (n={report['n']}) ===")
    if "valid_json_strict" in report:
        print(f"valid JSON (strict)     {report['valid_json_strict']:.3f}")
        print(f"parseable JSON          {report['parseable_json']:.3f}")
    else:
        print("valid JSON              n/a (no .raw.jsonl sidecar found)")
    print(f"field micro-F1          {report['field_micro_f1']:.3f}  "
          f"(P {report['field_micro_precision']:.3f} / R {report['field_micro_recall']:.3f})")
    print(f"exact match             {report['exact_match']:.3f}")
    print("per field:              accuracy   F1")
    for f, m in report["fields"].items():
        print(f"  {f:21s} {m['accuracy']:.3f}     {m['f1']:.3f}")
    if report["missing_predictions"]:
        print(f"WARNING: {report['missing_predictions']} gold rows had no prediction (scored as fallback)")


def main():
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--raw", default=None, help="raw sidecar from predict.py (default: <pred>.raw.jsonl)")
    ap.add_argument("--report", default=None, help="JSON report path (default: <pred>.report.json)")
    ap.add_argument("--dump-errors", type=int, default=0, metavar="N", help="print N wrong examples")
    ap.add_argument("--errors-seed", type=int, default=None,
                    help="sample the dumped errors with this seed instead of taking the first N")
    ap.add_argument("--label", default=None, help="name shown in the printout")
    args = ap.parse_args()

    gold_rows = read_jsonl(args.gold)
    pred_rows = read_jsonl(args.pred)
    pred_by_id = {str(r["id"]): r.get("output") for r in pred_rows}
    raw_path = args.raw or args.pred + ".raw.jsonl"
    raw_by_id = {str(r["id"]): r for r in read_jsonl(raw_path)} if os.path.exists(raw_path) else None

    report, errors = score(gold_rows, pred_by_id, raw_by_id)
    report["gold"], report["pred"] = args.gold, args.pred
    print_report(report, args.label or args.pred)

    report_path = args.report or os.path.splitext(args.pred)[0] + ".report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nreport written to {report_path}")

    if args.dump_errors:
        picked = errors[:]
        if args.errors_seed is not None:
            random.Random(args.errors_seed).shuffle(picked)
        print(f"\n--- {min(args.dump_errors, len(picked))} of {len(errors)} wrong rows ---")
        for e in picked[:args.dump_errors]:
            print(f"\n[{e['id']}] wrong: {', '.join(e['wrong_fields'])}")
            print(f"input: {e['input']}")
            for f in e["wrong_fields"]:
                print(f"  {f:13s} gold={json.dumps(e['gold'].get(f), ensure_ascii=False)}  "
                      f"pred={json.dumps(e['pred'].get(f), ensure_ascii=False)}")
            if e.get("raw") is not None:
                print(f"  raw: {e['raw'][:300]!r}")


if __name__ == "__main__":
    main()
