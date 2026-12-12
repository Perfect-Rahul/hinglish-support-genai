#!/usr/bin/env python3
"""Check the dataset files and print the statistics quoted in the README.

    python scripts/validate_dataset.py [--data-dir data] [--json stats.json]

Checks: JSONL parses, exact keys {"id","input","output"}, exact output fields,
labels from the allowed sets, amount is a number or null, unique ids, 30-120
words per input, labelled strings occur in the input, no exact or near
duplicates across splits. Exits non-zero on any hard error.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import FIELDS, INTENTS, SENTIMENTS  # noqa: E402

SPLITS = ["train", "val", "test"]
MIN_ROWS = {"train": 1500, "val": 200, "test": 200}
# Roman-script Hindi function words; a message with >= 3 of these is counted as Hinglish.
HINDI_MARKERS = set("""hai hain h nahi nhi nai kya kia kab tak mera meri mere mujhe ka ki ke ko se mein aur bhi abhi
kar karo kr kro kiya diya gaya gayi aaya aayi aayega hua hui ho tha thi raha rahi wala wali kuch bata batao do dijiye
kyun kyu kaise yaar bhai bhaiya paise liye sirf phir baar toh hoon hum aap log lagta jagah wapas kat gaye ji""".split())


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def shingles(text, k=3):
    t = norm(text).split()
    return {" ".join(t[i:i + k]) for i in range(max(1, len(t) - k + 1))}


def is_hinglish(text):
    toks = re.findall(r"[a-z]+", text.lower())
    return sum(t in HINDI_MARKERS for t in toks) >= 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--json", default=None, help="also write the stats to this file")
    ap.add_argument("--near-dup", type=float, default=0.8, help="3-gram Jaccard threshold")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    errors, stats, all_rows = [], {}, []
    for split in SPLITS:
        path = Path(args.data_dir) / f"{split}.jsonl"
        rows = []
        with open(path, encoding="utf-8") as fh:
            for ln, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    errors.append(f"{split}:{ln} bad JSON: {exc}")
        meta_path = Path(args.data_dir) / "meta" / f"{split}.meta.jsonl"
        meta = {}
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as fh:
                meta = {m["id"]: m for m in map(json.loads, filter(str.strip, fh))}

        wc, hinglish, gen_hi = [], 0, 0
        intents, sents, nulls = Counter(), Counter(), Counter()
        for r in rows:
            rid = r.get("id")
            if set(r) != {"id", "input", "output"}:
                errors.append(f"{rid}: keys {sorted(r)}")
                continue
            out, text = r["output"], r["input"]
            if list(out) != FIELDS:
                errors.append(f"{rid}: output fields {list(out)}")
            if out.get("intent") not in INTENTS:
                errors.append(f"{rid}: bad intent {out.get('intent')}")
            if out.get("sentiment") not in SENTIMENTS:
                errors.append(f"{rid}: bad sentiment {out.get('sentiment')}")
            amt = out.get("amount_inr")
            if amt is not None and (isinstance(amt, bool) or not isinstance(amt, (int, float))):
                errors.append(f"{rid}: amount_inr not a number: {amt!r}")
            for f in ("order_id", "product_name", "city"):
                v = out.get(f)
                if v is not None and (not isinstance(v, str) or v.lower() not in text.lower()):
                    errors.append(f"{rid}: {f}={v!r} not found in input")
            if amt is not None:
                digits = re.sub(r"(?<=\d),(?=\d)", "", text)
                target = f"{amt:.2f}" if isinstance(amt, float) else str(amt)
                if target not in digits:
                    errors.append(f"{rid}: amount {amt} not found in input")
            n = len(text.split())
            wc.append(n)
            if not 30 <= n <= 120:
                errors.append(f"{rid}: {n} words")
            hinglish += is_hinglish(text)
            gen_hi += meta.get(rid, {}).get("lang") == "hi"
            intents[out["intent"]] += 1
            sents[out["sentiment"]] += 1
            for f in FIELDS[2:]:
                nulls[f] += out[f] is None
            all_rows.append((split, rid, text))
        n = len(rows)
        if n < MIN_ROWS[split]:
            errors.append(f"{split}: only {n} rows (need {MIN_ROWS[split]})")
        stats[split] = {
            "rows": n,
            "words_min": min(wc), "words_max": max(wc), "words_mean": round(sum(wc) / n, 1),
            "hinglish_share_heuristic": round(hinglish / n, 3),
            "hinglish_share_generator": round(gen_hi / n, 3) if meta else None,
            "intent": dict(sorted(intents.items())), "sentiment": dict(sorted(sents.items())),
            "null_rate": {f: round(nulls[f] / n, 3) for f in FIELDS[2:]},
        }
        if meta:
            stats[split]["held_out_core_rows"] = sum(m.get("held_out_core", False) for m in meta.values())
            stats[split]["test_only_product_rows"] = sum(m.get("test_only_product", False) for m in meta.values())
            stats[split]["test_only_city_rows"] = sum(m.get("test_only_city", False) for m in meta.values())

    ids = Counter(rid for _, rid, _ in all_rows)
    errors += [f"duplicate id {i}" for i, c in ids.items() if c > 1]
    seen = {}
    for split, rid, text in all_rows:
        key = norm(text)
        if key in seen:
            errors.append(f"exact duplicate: {rid} == {seen[key]}")
        seen[key] = rid
    sh = [(split, rid, shingles(text)) for split, rid, text in all_rows]
    near, max_cross = 0, 0.0
    for i in range(len(sh)):
        for j in range(i + 1, len(sh)):
            a, b = sh[i][2], sh[j][2]
            jac = len(a & b) / len(a | b)
            if sh[i][0] != sh[j][0]:
                max_cross = max(max_cross, jac)
            if jac >= args.near_dup:
                near += 1
                errors.append(f"near duplicate ({jac:.2f}): {sh[i][1]} ~ {sh[j][1]}")
    stats["max_cross_split_jaccard"] = round(max_cross, 3)
    stats["near_duplicate_pairs"] = near

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    if errors:
        print(f"\n{len(errors)} problem(s):")
        for e in errors[:50]:
            print("  " + e)
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
