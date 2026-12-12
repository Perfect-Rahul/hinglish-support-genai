#!/usr/bin/env python3
"""Procedural generator for the Hinglish order-complaint dataset.

No LLM is involved. Each message is assembled from hand-written phrase banks
(scripts/phrase_banks.py): an intent-specific core sentence, carrier sentences
for the labelled fields, an optional tone sentence, asks, fillers and
distractors, followed by a noise pass (WhatsApp-style lowercasing, dropped
punctuation, abbreviations, typos, emojis). Labels are known by construction,
because every labelled value is inserted into a protected segment that the noise
pass never edits (only lowercasing can touch it).

Usage (from section_b/):
    python scripts/generate_dataset.py            # writes data/{train,val,test}.jsonl
    python scripts/generate_dataset.py --out-dir /tmp/x
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phrase_banks as B  # noqa: E402

MASTER_SEED = 70951
SEED_STRIDE = 7919  # split i uses MASTER_SEED + i * SEED_STRIDE
SPLITS = [("train", "tr", 1620), ("val", "va", 210), ("test", "te", 210)]

INTENTS = ["late_delivery", "missing_item", "damaged_item", "wrong_item",
           "refund_status", "payment_issue", "cancel_order", "other"]
INTENT_SHARE = {"late_delivery": .14, "missing_item": .13, "damaged_item": .13, "wrong_item": .13,
                "refund_status": .13, "payment_issue": .12, "cancel_order": .11, "other": .11}
# P(negative), P(neutral), P(positive) per intent
SENTIMENT_PRIOR = {
    "late_delivery": (.64, .25, .11), "missing_item": (.63, .23, .14), "damaged_item": (.70, .18, .12),
    "wrong_item": (.66, .22, .12), "refund_status": (.48, .33, .19), "payment_issue": (.62, .29, .09),
    "cancel_order": (.30, .55, .15), "other": (.30, .40, .30),
}
# P(field is present in the message) per intent
FIELD_PROBS = {
    "late_delivery": dict(order=.84, product=.93, city=.66, amount=.64),
    "missing_item": dict(order=.84, product=.92, city=.64, amount=.64),
    "damaged_item": dict(order=.84, product=.93, city=.64, amount=.66),
    "wrong_item": dict(order=.84, product=.92, city=.64, amount=.64),
    "refund_status": dict(order=.84, product=.78, city=.64, amount=.92),
    "payment_issue": dict(order=.80, product=.60, city=.64, amount=.95),
    "cancel_order": dict(order=.84, product=.88, city=.64, amount=.58),
    "other": dict(order=.60, product=.62, city=.66, amount=.40),
}
HINGLISH_SHARE = 0.40
WORDS_MIN, WORDS_MAX = 30, 120
LABEL_SLOTS = ("product", "order", "city", "amount")
FIELD_KEYS = {"order": "order_id", "product": "product_name", "city": "city", "amount": "amount_inr"}
PROTECTED = {"app", "wrong", "name", "locality", "ticket", "utr", "pin", "fee"}
SLOT_RE = re.compile(r"\{(\w+)\}")
ALNUM = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def split_seed(i):
    return MASTER_SEED + i * SEED_STRIDE


# ----------------------------------------------------------------------------- templates
class Core:
    def __init__(self, raw, intent, lang, idx):
        sent, tags, text = raw.split("|", 2)
        self.sent, self.text, self.intent, self.lang, self.idx = sent, text, intent, lang, idx
        self.key = f"{intent}/{lang}/{idx:02d}"
        self.cats, self.dkinds, self.forbid = None, None, set()
        for tag in filter(None, (t.strip() for t in tags.split(","))):
            if tag.startswith("c="):
                self.cats = set(tag[2:].split("+"))
            elif tag.startswith("d="):
                self.dkinds = set(tag[2:].split("+"))
            else:
                self.forbid.add({"np": "product", "no": "order", "na": "amount", "nc": "city"}[tag])
        self.slots = set(SLOT_RE.findall(text)) & set(LABEL_SLOTS)
        self.held_out = False


def load_cores():
    cores = {}
    hold_rng = random.Random(MASTER_SEED)
    for intent, by_lang in B.CORES.items():
        for lang, raws in by_lang.items():
            pool = [Core(r, intent, lang, i) for i, r in enumerate(raws)]
            # Hold out ~15% of core templates for the test split only, while
            # keeping at least one core of every sentiment type for training.
            n_hold = max(2, round(0.15 * len(pool)))
            order = list(range(len(pool)))
            hold_rng.shuffle(order)
            held = 0
            for i in order:
                if held == n_hold:
                    break
                same = [c for c in pool if c.sent == pool[i].sent and not c.held_out]
                if len(same) > 1:
                    pool[i].held_out = True
                    held += 1
            cores[(intent, lang)] = pool
    return cores


def held_out_products():
    rng = random.Random(MASTER_SEED + 11)
    held = set()
    for cat, items in B.PRODUCTS.items():
        names = [p.split("|")[0] for p in items]
        held.update(rng.sample(names, 2))
    return held


CORES = load_cores()
TEST_ONLY_PRODUCTS = held_out_products()


# ----------------------------------------------------------------------------- slot values
def inr_commas(n):
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups + [tail])


def make_price(rng, lo, hi):
    v = rng.randint(lo, hi)
    if hi >= 1000:
        v = max(lo, (v // 100) * 100 + rng.choice([99, 49, 0, 90]))
    else:
        v = max(lo, (v // 10) * 10 + rng.choice([9, 0, 5, 9]))
    if hi < 2500 and rng.random() < 0.08:  # paise only on cheaper items
        return round(v + rng.choice([0.5, 0.25, 0.75, 0.4]), 2)
    return v


def fmt_amount(rng, v, lang):
    is_float = isinstance(v, float) and not float(v).is_integer()
    n = f"{v:.2f}" if is_float else str(int(v))
    c = inr_commas(int(v)) + (n[-3:] if is_float else "")
    styles = ["₹{c}", "₹ {n}", "₹{n}", "Rs. {n}", "Rs {c}", "rs.{n}", "{n} rupees", "{c} rupees", "INR {c}", "INR {n}"]
    if not is_float:
        styles += ["{n}/-", "Rs {n}/-", "₹{c}/-", "Rs.{n}.00"]
    if lang == "hi":
        styles += ["{n} rupaye", "{n} rs", "{c} rs", "₹{c}"]
    return rng.choice(styles).format(n=n, c=c)


def make_order(rng, style, code):
    if style == "hash_dash":
        core, hash_p = f"{code}-{rng.randint(10000, 99999)}", .6
    elif style == "ord_digits":
        core, hash_p = f"ORD{rng.randint(1000000, 9999999)}", .1
    elif style == "ordno":
        core, hash_p = str(rng.randint(10000, 999999)), .3
    elif style == "code_year":
        core, hash_p = f"{code}-{rng.randint(21, 26)}-{rng.randint(0, 9999):04d}", .1
    elif style == "od_long":
        core, hash_p = "OD" + str(rng.randint(10 ** 8, 10 ** 12 - 1)), .0
    elif style == "slash":
        core, hash_p = f"{code}/{rng.randint(1000, 9999)}/{rng.randint(100, 9999)}", .0
    elif style == "dash_groups":
        core, hash_p = "-".join(str(rng.randint(1000, 9999)) for _ in range(3)), .2
    elif style == "hash_alnum":
        while True:
            core = "".join(rng.choice(ALNUM) for _ in range(6))
            if re.search(r"\d", core) and re.search(r"[A-Z]", core):
                break
        hash_p = .8
    else:  # alnum
        core, hash_p = code + "".join(rng.choice(ALNUM) for _ in range(6)), .0
    written = ("#" if rng.random() < hash_p else "") + core
    return written, core


def pick_product(rng, cat, split, exclude=None, near_price=None):
    """Returns (name, min price, max price, damage kind)."""
    items = [(p.split("|") + [cat])[:4] for p in B.PRODUCTS[cat]]
    if split != "test":
        items = [p for p in items if p[0] not in TEST_ONLY_PRODUCTS]
    elif rng.random() < 0.3:
        held = [p for p in items if p[0] in TEST_ONLY_PRODUCTS]
        items = held or items
    items = [p for p in items if p[0] != exclude]
    if near_price:  # wrong-item swaps look more believable within a similar price band
        close = [p for p in items if near_price / 4 <= (int(p[1]) + int(p[2])) / 2 <= near_price * 4]
        items = close or items
    name, lo, hi, kind = rng.choice(items)
    return name, int(lo), int(hi), kind


def pick_city(rng, split):
    if split == "test" and rng.random() < 0.25:
        return rng.choice(sorted(B.TEST_ONLY_CITIES))
    return rng.choice([c for c in B.CITIES if c not in B.TEST_ONLY_CITIES])


# ----------------------------------------------------------------------------- rendering
def render(template, slots):
    """Split a template into [text, kind] segments; kind marks protected slots."""
    segs, pos = [], 0
    for m in SLOT_RE.finditer(template):
        if m.start() > pos:
            segs.append([template[pos:m.start()], None])
        name = m.group(1)
        kind = name if name in LABEL_SLOTS else ("protect" if name in PROTECTED else None)
        segs.append([str(slots[name]), kind])
        pos = m.end()
    if pos < len(template):
        segs.append([template[pos:], None])
    return segs


def choose_core(rng, intent, lang, sentiment, present, cat, split, dkind):
    pool = CORES[(intent, lang)]
    allowed = {"neutral": {"U"}, "negative": {"U", "N"}, "positive": {"U", "P"}}[sentiment]

    def ok(c, ignore_forbid=False):
        return (c.sent in allowed and (c.cats is None or cat in c.cats)
                and (c.dkinds is None or dkind in c.dkinds)
                and c.slots <= {f for f in LABEL_SLOTS if present[f]}
                and (ignore_forbid or not (c.forbid & {f for f in LABEL_SLOTS if present[f]})))

    if split == "test" and rng.random() < 0.35:
        base = [c for c in pool if c.held_out]
    elif split == "test":
        base = pool
    else:
        base = [c for c in pool if not c.held_out]
    cands = [c for c in base if ok(c)] or [c for c in base if ok(c, True)]
    if not cands and split == "test":
        cands = [c for c in pool if ok(c)] or [c for c in pool if ok(c, True)]
    weights = []
    for c in cands:
        w = {"U": 1.0, "N": 1.6, "P": 2.2}[c.sent]
        if present["product"] and "product" in c.slots:
            w *= 3.0
        weights.append(w)
    core = rng.choices(cands, weights)[0]
    for f in core.forbid:  # template cannot carry this field -> make it absent
        present[f] = False
    return core


def pick_line(rng, bank, lang, slots):
    lines = [l for l in bank[lang] if "{locality}" not in l or slots.get("locality")]
    return render(rng.choice(lines), slots)


def genderize(text, gender):
    for male, female in B.HI_GENDER:
        src, dst = (female, male) if gender == "m" else (male, female)
        text = re.sub(r"\b" + src + r"\b", dst, text, flags=re.IGNORECASE)
    return text


# ----------------------------------------------------------------------------- noise
def typo(rng, word):
    if len(word) < 4 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(["swap", "drop", "double"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "drop":
        return word[:i] + word[i + 1:]
    return word[:i] + word[i] + word[i:]


def noisy_text(rng, text, lang, style):
    if style == "clean":
        return text
    abbrev_p, typo_budget = (0.15, 1) if style == "light" else (0.45, 2)
    out = []
    for tok in re.split(r"(\s+)", text):
        bare = tok.strip(".,!?").lower()
        if bare in B.ABBREV[lang] and rng.random() < abbrev_p:
            rep = rng.choice(B.ABBREV[lang][bare])
            tok = tok.lower().replace(bare, rep, 1)
        elif typo_budget and tok.isalpha() and rng.random() < 0.05:
            tok = typo(rng, tok)
            typo_budget -= 1
        out.append(tok)
    text = "".join(out)
    if style == "whatsapp":
        text = re.sub(r"[.,](?=\s|$)", lambda m: "" if rng.random() < 0.7 else m.group(0), text)
        text = re.sub(r"\b(please|pls|plz)\b", lambda m: m.group(0) + ("e" * rng.randint(2, 4) if m.group(0) == "please" and rng.random() < .2 else ""), text)
    return text


def apply_noise(rng, parts, lang, style, sentiment):
    lower = style == "whatsapp" or (style == "light" and rng.random() < 0.25)
    for part in parts:
        for seg in part:
            if seg[1] is None:
                seg[0] = noisy_text(rng, seg[0], lang, style)
            if lower and seg[1] != "order":
                seg[0] = seg[0].lower()
    if sentiment == "negative" and style != "clean" and rng.random() < 0.35:
        last = parts[-1][-1]
        if last[1] is None:
            last[0] = re.sub(r"[.!?]*$", rng.choice(["!!", "!!!", "??", "?!"]), last[0])
    emoji_p = {"clean": 0.08, "light": 0.3, "whatsapp": 0.6}[style]
    if rng.random() < emoji_p:
        e = rng.choice(B.EMOJI[sentiment])
        if e:
            parts.append([[e * rng.choice([1, 1, 2, 3]), None]])
    return lower


# ----------------------------------------------------------------------------- message
def target_length(rng):
    """Word-count target: mostly short chat messages, a tail of long rants."""
    r = rng.random()
    if r < 0.30:
        return rng.randint(WORDS_MIN + 2, 42)
    if r < 0.70:
        return rng.randint(43, 65)
    if r < 0.90:
        return rng.randint(66, 90)
    return rng.randint(91, 112)


def words(parts):
    return len(" ".join("".join(s[0] for s in p) for p in parts).split())


def compose(rng, split, lang, intent, sentiment):
    app, app_cat, id_style, code = rng.choice(B.APPS)
    cat = app_cat if app_cat != "mixed" else rng.choice(B.CATEGORIES)
    present = {f: rng.random() < FIELD_PROBS[intent][f] for f in LABEL_SLOTS}
    product, lo, hi, dkind = pick_product(rng, cat, split)
    core = choose_core(rng, intent, lang, sentiment, present, cat, split, dkind)
    wrong = pick_product(rng, cat, split, exclude=product, near_price=(lo + hi) / 2)[0]
    amount = make_price(rng, lo, hi)
    order_written, order_label = make_order(rng, id_style, code)
    city = pick_city(rng, split)
    damage = rng.choice(B.DAMAGE[lang][dkind])
    gender = rng.choice("mf")
    day, day2 = rng.sample(B.DAYS_TEXT[lang], 2)
    slots = {
        "product": product, "wrong": wrong, "order": order_written, "city": city, "app": app,
        "amount": fmt_amount(rng, amount, lang),
        "locality": rng.choice(B.LOCALITIES[city]) if city in B.LOCALITIES else None,
        "day": day, "day2": day2, "days": rng.randint(3, 15),
        "spouse": "husband" if gender == "f" else "wife",
        "mere_spouse": "Mere husband" if gender == "f" else "Meri wife",
        "eta": rng.choice([10, 15, 20, 30]), "late_mins": rng.choice([45, 55, 70, 90]),
        "n_items": rng.randint(4, 9), "n_missing": rng.randint(1, 3),
        "damage": damage, "damage_cap": damage[0].upper() + damage[1:],
        "damaged_adj": rng.choice(B.DAMAGED_ADJ[lang][dkind]), "name": rng.choice(B.NAMES[gender]),
        "pin": f"{rng.randint(11, 85)}{rng.randint(0, 9999):04d}",
        "ticket": rng.choice([f"CMP{rng.randint(100000, 999999)}", f"TKT-{rng.randint(1000, 99999)}"]),
        "utr": str(rng.randint(10 ** 11, 10 ** 12 - 1)),
    }
    slots["n_got"] = slots["n_items"] - rng.randint(1, 2)
    fee = rng.choice([20, 25, 30, 35, 40, 49, 50, 75, 99, 100])
    slots["fee"] = fmt_amount(rng, fee, lang) if fee * 2 < amount else None

    core_part = render(core.text, slots)
    carriers = []
    for f in ("order", "product", "city", "amount"):
        if not present[f] or f in core.slots:
            continue
        if f == "order":
            carriers.append(pick_line(rng, B.ORDER_CARRIERS, lang, slots))
        elif f == "city":
            carriers.append(pick_line(rng, B.CITY_CARRIERS, lang, slots))
        elif f == "product":
            carriers.append(pick_line(rng, B.PRODUCT_CARRIERS.get(intent, B.PRODUCT_CARRIERS["default"]), lang, slots))
        else:
            carriers.append(pick_line(rng, B.AMOUNT_CARRIERS.get(intent, B.AMOUNT_CARRIERS["default"]), lang, slots))
    rng.shuffle(carriers)
    keep_ids = {id(core_part)} | {id(c) for c in carriers}  # never trimmed for length

    body = []
    if carriers and rng.random() < 0.35:
        body.append(carriers.pop())
    body.append(core_part)
    need_tone = core.sent == "U" and sentiment != "neutral"
    tone = None
    if need_tone or rng.random() < 0.5:
        tone = pick_line(rng, B.TONE[sentiment], lang, slots)
    tone_early = tone is not None and rng.random() < 0.5
    if tone_early:
        body.append(tone)
    body.extend(carriers)

    extras = []
    pin_p = 0.18 if present["city"] else 0.08
    if rng.random() < pin_p:
        extras.append(pick_line(rng, B.PINCODE_LINES, lang, slots))
    if rng.random() < (0.12 if present["order"] else 0.06):
        extras.append(pick_line(rng, B.TICKET_LINES, lang, slots))
    if intent in ("payment_issue", "refund_status") and rng.random() < 0.3:
        extras.append(pick_line(rng, B.UTR_LINES, lang, slots))
    if present["amount"] and slots["fee"] and rng.random() < 0.15:
        extras.append(pick_line(rng, B.FEE_LINES, lang, slots))
    rng.shuffle(extras)
    body.extend(extras)
    if rng.random() < 0.75:
        ask = pick_line(rng, B.ASKS[intent], lang, slots)
        if lang == "en" and rng.random() < 0.15:
            ask.append([" " + rng.choice(B.CODE_MIX_EN), None])
        body.append(ask)

    fillers, used_groups = [], set()
    for line in rng.sample(B.FILLERS[lang], len(B.FILLERS[lang])):
        group, text_ = line.split("|", 1)
        if group in used_groups or (group == "pay" and intent == "payment_issue"):
            continue
        used_groups.add(group)
        fillers.append(render(text_, slots))
    n_fill = rng.choices([0, 1, 2], [55, 30, 15])[0]
    for _ in range(n_fill):
        body.insert(rng.randint(1, len(body)), fillers.pop())
    spare_tones = [render(t, slots) for t in B.TONE[sentiment][lang]
                   if tone is None or render(t, slots) != tone]
    rng.shuffle(spare_tones)
    if tone is not None and not tone_early:
        body.append(tone)
    if sentiment == "positive" and core.sent == "U":
        # a calm core plus one "thanks" reads as neutral; positive rows get a second clear signal
        second = [t for t in B.TONE["positive"][lang] if render(t, slots) != tone]
        body.append(render(rng.choice(second), slots))

    greeting = None
    if rng.random() < 0.5:
        g = render(rng.choice(B.GREETINGS[lang]), slots)
        if not g[-1][0].endswith((",", "!")):
            g[-1][0] += rng.choice([",", "!", "", " -"])
        greeting = g
    signoff = render(rng.choice(B.SIGNOFFS[lang]), slots) if rng.random() < 0.25 else None

    def assemble():
        return ([greeting] if greeting else []) + body + ([signoff] if signoff else [])

    target = target_length(rng)
    while words(assemble()) < target:  # pad with fillers, then extra tone lines
        if fillers:
            body.insert(rng.randint(1, len(body)), fillers.pop())
        elif spare_tones:
            body.append(spare_tones.pop())
        else:
            break
    while words(assemble()) > WORDS_MAX:
        removable = [i for i, p in enumerate(body) if id(p) not in keep_ids and p is not tone]
        if signoff:
            signoff = None
        elif greeting:
            greeting = None
        elif removable:
            body.pop(removable[-1])
        else:
            break

    parts = [[list(s) for s in p] for p in assemble()]
    if lang == "hi":
        for p in parts:
            for s in p:
                if s[1] is None:
                    s[0] = genderize(s[0], gender)
    style = rng.choices(["clean", "light", "whatsapp"], [40, 37, 23])[0]
    apply_noise(rng, parts, lang, style, sentiment)
    sep = " - " if style == "whatsapp" and rng.random() < 0.15 else " "
    text = sep.join("".join(s[0] for s in p).strip() for p in parts)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"(?:\s-){2,}\s", " - ", text)
    if lang == "hi":  # "{day} tak" with day="Monday ko" -> "Monday ko hi" (same word count, no RNG use)
        text = re.sub(r"\b(ko|pehle) tak\b", r"\1 hi", text, flags=re.IGNORECASE)

    product_text = None
    for p in parts:
        for s in p:
            if s[1] == "product":
                product_text = s[0]
    output = {
        "intent": intent,
        "sentiment": sentiment,
        "order_id": order_label if present["order"] else None,
        "product_name": product_text if present["product"] else None,
        "city": city if present["city"] else None,
        "amount_inr": (int(amount) if float(amount).is_integer() else float(amount)) if present["amount"] else None,
    }
    meta = {"lang": lang, "style": style, "core": core.key, "held_out_core": core.held_out,
            "test_only_product": present["product"] and product in TEST_ONLY_PRODUCTS,
            "test_only_city": present["city"] and city in B.TEST_ONLY_CITIES, "app": app, "category": cat}
    check_row(text, output)
    return text, output, meta


def check_row(text, out):
    low = text.lower()
    if out["order_id"] is not None:
        assert out["order_id"] in text, (out["order_id"], text)
    if out["product_name"] is not None:
        assert out["product_name"] in text, (out["product_name"], text)
    if out["city"] is not None:
        assert out["city"].lower() in low, (out["city"], text)
    if out["amount_inr"] is not None:
        a = out["amount_inr"]
        digits = re.sub(r"(?<=\d),(?=\d)", "", text)
        target = f"{a:.2f}" if isinstance(a, float) else str(a)
        assert target in digits, (a, text)
    n = len(text.split())
    assert WORDS_MIN <= n <= WORDS_MAX, (n, text)


# ----------------------------------------------------------------------------- dedupe
def norm_text(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def shingles(text, k=3):
    toks = norm_text(text).split()
    return {" ".join(toks[i:i + k]) for i in range(max(1, len(toks) - k + 1))}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


# ----------------------------------------------------------------------------- main
def quota_list(rng, n, shares):
    keys = list(shares)
    counts = {k: int(round(n * shares[k])) for k in keys}
    while sum(counts.values()) > n:
        counts[max(counts, key=counts.get)] -= 1
    while sum(counts.values()) < n:
        counts[min(counts, key=counts.get)] += 1
    out = [k for k in keys for _ in range(counts[k])]
    rng.shuffle(out)
    return out


def generate(out_dir, near_dup_threshold=0.8):
    out_dir = Path(out_dir)
    (out_dir / "meta").mkdir(parents=True, exist_ok=True)
    seen_norm, seen_shingles = set(), []
    stats = {"rejected_exact": 0, "rejected_near": 0}
    for i, (split, tag, n) in enumerate(SPLITS, start=1):
        rng = random.Random(split_seed(i))
        intents = quota_list(rng, n, INTENT_SHARE)
        langs = quota_list(rng, n, {"hi": HINGLISH_SHARE, "en": 1 - HINGLISH_SHARE})
        rows, metas = [], []
        for j in range(n):
            intent, lang = intents[j], langs[j]
            sentiment = rng.choices(["negative", "neutral", "positive"], SENTIMENT_PRIOR[intent])[0]
            for _attempt in range(200):
                try:
                    text, output, meta = compose(rng, split, lang, intent, sentiment)
                except AssertionError:  # e.g. noise pushed it past 120 words; draw again
                    stats["rejected_check"] = stats.get("rejected_check", 0) + 1
                    continue
                key = norm_text(text)
                if key in seen_norm:
                    stats["rejected_exact"] += 1
                    continue
                sh = shingles(text)
                if any(jaccard(sh, o) >= near_dup_threshold for o in seen_shingles):
                    stats["rejected_near"] += 1
                    continue
                break
            else:
                raise RuntimeError("could not produce a unique row")
            seen_norm.add(key)
            seen_shingles.append(sh)
            rid = f"hgx-{tag}-{j + 1:05d}"
            rows.append({"id": rid, "input": text, "output": output})
            metas.append({"id": rid, **meta})
        with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(out_dir / "meta" / f"{split}.meta.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for m in metas:
                fh.write(json.dumps(m, ensure_ascii=False) + "\n")
        print(f"{split:5s}: {len(rows)} rows -> {out_dir / (split + '.jsonl')}")
    print(f"dedupe: rejected {stats['rejected_exact']} exact and {stats['rejected_near']} near duplicates")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "data"))
    args = ap.parse_args()
    generate(args.out_dir)


if __name__ == "__main__":
    main()
