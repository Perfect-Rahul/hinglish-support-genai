"""Tests for JSON repair, output normalisation and the evaluation metrics."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import field_match, normalize_output, parse_amount, parse_generation  # noqa: E402
from evaluate import score  # noqa: E402

GOLD = {"intent": "wrong_item", "sentiment": "negative", "order_id": "SM-48213",
        "product_name": "Kanda Poha 1kg", "city": "Nagpur", "amount_inr": 1249}


@pytest.mark.parametrize("raw,strict", [
    (json.dumps(GOLD), True),
    ("  " + json.dumps(GOLD) + "\n", True),
    ("<think>\n\n</think>\n\n" + json.dumps(GOLD), True),
    ("```json\n" + json.dumps(GOLD) + "\n```", False),
    ("Sure! Here is the JSON: " + json.dumps(GOLD) + " Hope this helps.", False),
    (json.dumps(GOLD)[:-1] + ",}", False),                       # trailing comma
    (json.dumps(GOLD)[:-1], False),                              # missing closing brace
    (str({**GOLD, "order_id": None}), False),                    # python dict repr
])
def test_parse_generation_recovers_objects(raw, strict):
    obj, info = parse_generation(raw)
    assert info["parsed"] and info["strict"] == strict
    assert obj["intent"] == "wrong_item"


@pytest.mark.parametrize("raw", [None, "", "no json here", "{{{", "[1, 2, 3]"])
def test_parse_generation_failures(raw):
    obj, info = parse_generation(raw)
    assert not info["strict"]
    assert obj is None or isinstance(obj, dict)


def test_braces_inside_strings_do_not_confuse_extraction():
    raw = 'x {"intent": "other", "product_name": "box {small}", "city": null} y'
    obj, info = parse_generation(raw)
    assert info["parsed"] and obj["product_name"] == "box {small}"


@pytest.mark.parametrize("value,expected", [
    (1249, 1249), (1249.0, 1249), (899.5, 899.5), ("₹1,249", 1249), ("Rs. 899.50", 899.5),
    ("899/-", 899), ("INR 1,05,990", 105990), ("1249 rupees", 1249), (None, None), ("null", None),
    ("", None), (True, None), ("abc", None),
])
def test_parse_amount(value, expected):
    assert parse_amount(value) == expected


def test_normalize_output_fixes_labels_keys_and_types():
    out = normalize_output({"Intent": "Wrong Item", "sentiment": "angry", "order id": "#SM-48213",
                            "product": " Kanda  Poha 1kg ", "city": "N/A", "amount": "₹1,249", "extra": 1})
    assert out == {"intent": "wrong_item", "sentiment": "neutral", "order_id": "SM-48213",
                   "product_name": "Kanda Poha 1kg", "city": None, "amount_inr": 1249}
    assert list(out) == ["intent", "sentiment", "order_id", "product_name", "city", "amount_inr"]


def test_normalize_output_handles_garbage():
    for obj in (None, [], "text", {}):
        out = normalize_output(obj)
        assert out["intent"] == "other" and out["sentiment"] == "neutral"
        assert all(out[k] is None for k in ("order_id", "product_name", "city", "amount_inr"))


def test_field_match_rules():
    assert field_match("city", "Nagpur", " nagpur ")
    assert field_match("product_name", "Kanda Poha 1kg", "kanda poha 1kg.")
    assert field_match("order_id", "SM-48213", "#sm-48213")
    assert field_match("amount_inr", 1249, 1249.9)
    assert not field_match("amount_inr", 1249, 1251)
    assert field_match("amount_inr", None, None)
    assert not field_match("amount_inr", None, 0)
    assert not field_match("city", None, "Nagpur")


def test_score_counts_tp_fp_fn():
    gold = [{"id": "a", "output": GOLD},
            {"id": "b", "output": {**GOLD, "city": None, "amount_inr": None}}]
    preds = {
        "a": dict(GOLD),                                              # 6 TP
        "b": {**GOLD, "intent": "damaged_item", "city": "Pune", "order_id": None},
        # b: intent wrong (FP+FN), sentiment TP, order_id missed (FN), product TP,
        #    city predicted but gold null (FP), amount: gold null, pred 1249 (FP)
    }
    report, errors = score(gold, preds)
    assert report["tp"] == 6 + 2
    assert report["fp"] == 3
    assert report["fn"] == 2
    assert report["exact_match"] == 0.5
    assert [e["id"] for e in errors] == ["b"]
    p, r = 8 / 11, 8 / 10
    assert report["field_micro_f1"] == pytest.approx(2 * p * r / (p + r))
    assert report["fields"]["city"]["accuracy"] == 0.5


def test_missing_prediction_is_scored_as_fallback():
    report, _ = score([{"id": "a", "output": GOLD}], {})
    assert report["missing_predictions"] == 1 and report["exact_match"] == 0.0


def test_evaluate_cli_end_to_end(tmp_path):
    gold = [{"id": f"r{i}", "input": "x", "output": GOLD} for i in range(4)]
    preds = [{"id": f"r{i}", "output": GOLD if i < 3 else {**GOLD, "city": "Pune"}} for i in range(4)]
    raws = [{"id": f"r{i}", "raw": "...", "strict": i < 2, "parsed": True, "repaired": False} for i in range(4)]
    for name, rows in (("gold.jsonl", gold), ("p.jsonl", preds), ("p.jsonl.raw.jsonl", raws)):
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    res = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), "--gold", str(tmp_path / "gold.jsonl"),
                          "--pred", str(tmp_path / "p.jsonl"), "--dump-errors", "2"],
                         capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    report = json.loads((tmp_path / "p.report.json").read_text(encoding="utf-8"))
    assert report["valid_json_strict"] == 0.5 and report["exact_match"] == 0.75
    assert "[r3] wrong: city" in res.stdout
