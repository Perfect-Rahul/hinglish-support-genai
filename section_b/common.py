"""Shared bits used by training, base-model evaluation and predict.py.

Keeping the prompt, chat formatting, JSON parsing and normalisation in one
place guarantees the base model and the fine-tuned model see exactly the same
input and are scored by exactly the same rules.
"""
import ast
import json
import re

INTENTS = ["late_delivery", "missing_item", "damaged_item", "wrong_item",
           "refund_status", "payment_issue", "cancel_order", "other"]
SENTIMENTS = ["positive", "neutral", "negative"]
FIELDS = ["intent", "sentiment", "order_id", "product_name", "city", "amount_inr"]
STRING_FIELDS = ["order_id", "product_name", "city"]

SYSTEM_PROMPT = """You read customer messages sent to Indian shopping, grocery, food and pharmacy apps. Messages are in English or Roman-script Hinglish.
Reply with one JSON object and nothing else, using exactly these keys:
"intent": late_delivery | missing_item | damaged_item | wrong_item | refund_status | payment_issue | cancel_order | other
"sentiment": positive | neutral | negative
"order_id": order id as written (drop a leading #), else null
"product_name": product as written in the message (for wrong_item: the product that was ordered), else null
"city": customer's city, else null
"amount_inr": order value, amount charged or refund expected, as a number (ignore delivery fees, coupons, cashback), else null
Rules: late_delivery = order not received yet; missing_item = order came but an item was not in it; damaged_item = right product but broken, spoilt or expired; wrong_item = a different product, size or colour came; refund_status = asking about a refund for a return or cancellation; payment_issue = failed payment, double charge or wrong charge; cancel_order = asks to cancel (even if the reason is a delay).
Use null for anything the message does not say."""


def build_messages(text):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text.strip()}]


def format_prompt(tokenizer, text):
    """Chat-formatted prompt ending with the assistant turn opener.

    enable_thinking=False makes Qwen3 emit an empty <think></think> block so the
    model answers directly; other chat templates simply ignore the argument.
    """
    messages = build_messages(text)
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except Exception:  # templates without a system role (older Gemma): fold it into the user turn
        merged = [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + text.strip()}]
        return tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)


def target_json(output):
    """Canonical training target: compact JSON, fixed key order."""
    return json.dumps({k: output.get(k) for k in FIELDS}, ensure_ascii=False)


def end_of_turn(tokenizer):
    vocab = tokenizer.get_vocab()
    for tok in ("<|im_end|>", "<end_of_turn>", "<|eot_id|>"):
        if tok in vocab:
            return tok
    return tokenizer.eos_token


# ----------------------------------------------------------------------------- parsing
def _first_object(text):
    """Return the first balanced {...} substring (string-aware), or the unclosed tail."""
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]  # truncated generation; repair will try to close it


def _repair(candidate):
    s = candidate.strip()
    s = re.sub(r",\s*([}\]])", r"\1", s)                       # trailing commas
    s = re.sub(r"\bNone\b", "null", s)
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    if s.count('"') % 2 == 1:                                   # cut inside a string
        s += '"'
    s += "}" * max(0, s.count("{") - s.count("}"))
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def parse_generation(raw):
    """Parse a model generation.

    Returns (obj_or_None, info) where info has:
      strict   - the text (after stripping whitespace and any <think> block) is a JSON object as-is
      parsed   - some JSON object was recovered (fences stripped / first object / light repair)
      repaired - repair beyond fence stripping was needed
    """
    info = {"strict": False, "parsed": False, "repaired": False}
    if not isinstance(raw, str):
        return None, info
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            info.update(strict=True, parsed=True)
            return obj, info
    except (json.JSONDecodeError, ValueError):
        pass
    text = re.sub(r"```(?:json|JSON)?", "", text)
    candidate = _first_object(text)
    if candidate is None:
        return None, info
    for attempt, repaired in ((candidate, False), (_repair(candidate), True)):
        try:
            obj = json.loads(attempt)
            if isinstance(obj, dict):
                info.update(parsed=True, repaired=repaired)
                return obj, info
        except (json.JSONDecodeError, ValueError):
            continue
    try:  # single-quoted python dict
        obj = ast.literal_eval(_repair(candidate).replace("null", "None").replace("true", "True").replace("false", "False"))
        if isinstance(obj, dict):
            info.update(parsed=True, repaired=True)
            return obj, info
    except Exception:  # literal_eval can raise ValueError, SyntaxError, TypeError, RecursionError...
        pass
    return None, info


# ----------------------------------------------------------------------------- normalisation
NULL_STRINGS = {"", "null", "none", "n/a", "na", "nil", "unknown", "not mentioned", "not provided", "-"}
KEY_ALIASES = {
    "intent": ["intent", "category", "issue", "issue_type"],
    "sentiment": ["sentiment", "tone", "emotion"],
    "order_id": ["order_id", "orderid", "order id", "order_no", "order_number", "order"],
    "product_name": ["product_name", "product", "item", "item_name", "productname"],
    "city": ["city", "location", "customer_city"],
    "amount_inr": ["amount_inr", "amount", "amount_in_inr", "amountinr", "price", "value"],
}


def parse_amount(value):
    """Coerce 1249 / '₹1,249' / 'Rs. 899.50' / '899/-' to int or float; None if impossible."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    else:
        s = str(value).strip().lower()
        if s in NULL_STRINGS:
            return None
        s = re.sub(r"(?<=\d),(?=\d)", "", s)
        m = re.search(r"\d+(?:\.\d+)?", s)
        if not m:
            return None
        num = float(m.group(0))
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return int(num) if num.is_integer() else round(num, 2)


def _clean_str(value, field):
    if value is None or isinstance(value, (bool, dict, list)):
        return None
    s = re.sub(r"\s+", " ", str(value)).strip().strip('"').strip()
    if s.lower() in NULL_STRINGS:
        return None
    if field == "order_id":
        s = s.lstrip("#").strip()
    return s or None


def _label(value, allowed, fallback):
    if not isinstance(value, str):
        return fallback
    s = value.strip().lower().replace("-", "_").replace(" ", "_")
    return s if s in allowed else fallback


def normalize_output(obj):
    """Map any parsed object onto the exact output schema (missing keys -> null)."""
    obj = obj if isinstance(obj, dict) else {}
    lowered = {re.sub(r"\s+", " ", str(k)).strip().lower(): v for k, v in obj.items()}

    def get(field):
        for alias in KEY_ALIASES[field]:
            if alias in lowered:
                return lowered[alias]
        return None

    out = {
        "intent": _label(get("intent"), INTENTS, "other"),
        "sentiment": _label(get("sentiment"), SENTIMENTS, "neutral"),
    }
    for f in STRING_FIELDS:
        out[f] = _clean_str(get(f), f)
    out["amount_inr"] = parse_amount(get("amount_inr"))
    return out


def fallback_output():
    return normalize_output({})


# ----------------------------------------------------------------------------- comparison
def norm_str(value):
    if value is None:
        return None
    s = re.sub(r"\s+", " ", str(value)).strip().lower().lstrip("#").strip(" .,;:!?\"'")
    return s or None


def field_match(field, gold, pred):
    """True when pred equals gold under the evaluation rules (null == null counts)."""
    if field == "amount_inr":
        g, p = parse_amount(gold), parse_amount(pred)
        if g is None or p is None:
            return g is None and p is None
        return abs(g - p) <= 1.0
    if field in STRING_FIELDS:
        return norm_str(gold) == norm_str(pred)
    return (gold or "").strip().lower() == (pred or "").strip().lower()


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
