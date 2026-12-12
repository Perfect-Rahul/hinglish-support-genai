#!/usr/bin/env python3
"""Draw the 100-row hand-check sample (70 train / 15 val / 15 test) into a CSV.

    python scripts/sample_hand_check.py [--out data/hand_check_sample.csv]

Columns: id, split, input, output_json, verdict, note. If the CSV already
exists, verdicts and notes for ids that are still in the sample are kept, so
re-running after a regeneration does not wipe the review.
"""
import argparse
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_SEED = 70951 + 4 * 7919  # derived from the dataset master seed
PER_SPLIT = {"train": 70, "val": 15, "test": 15}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "data" / "hand_check_sample.csv"))
    args = ap.parse_args()

    previous = {}
    if Path(args.out).exists():
        with open(args.out, encoding="utf-8", newline="") as fh:
            previous = {r["id"]: r for r in csv.DictReader(fh)}

    rng = random.Random(SAMPLE_SEED)
    picked = []
    for split, k in PER_SPLIT.items():
        with open(Path(args.data_dir) / f"{split}.jsonl", encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
        for r in sorted(rng.sample(rows, k), key=lambda r: r["id"]):
            picked.append((split, r))

    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "split", "input", "output_json", "verdict", "note"])
        w.writeheader()
        for split, r in picked:
            old = previous.get(r["id"], {})
            same = old.get("input") == r["input"]
            w.writerow({"id": r["id"], "split": split, "input": r["input"],
                        "output_json": json.dumps(r["output"], ensure_ascii=False),
                        "verdict": old.get("verdict", "") if same else "",
                        "note": old.get("note", "") if same else ""})
    print(f"wrote {len(picked)} rows to {args.out}")


if __name__ == "__main__":
    main()
