"""Saathi Mart refund rules as pure functions (no I/O), so they can be unit-tested.

Rules (from the brief):
  * perishable items: refundable within 48 h of delivered_at; others within 7 days (to as_of)
  * coupon discount is shared across items in proportion to their price
  * delivery fee is refunded only when the whole order is refunded
  * Gold with tier_valid_until on or after as_of -> instant wallet refund
  * claim > Rs 5,000, or a 4th refund for the same customer in the 30 days before as_of -> escalate
"""
from __future__ import annotations

from datetime import datetime, timedelta

from servers.common import money, parse_ts, tier_active

PERISHABLE_WINDOW_H = 48
OTHER_WINDOW_H = 7 * 24
ESCALATE_ABOVE_INR = 5000
ESCALATE_PRIOR_REFUNDS = 3          # 3 already in the window -> this would be the 4th
REFUND_LOOKBACK = timedelta(days=30)
NOT_REFUNDABLE_STATUS = {"cancelled", "canceled", "refunded", "out_for_delivery", "pending", "in_transit"}


def _hours(delta: timedelta) -> float:
    return round(delta.total_seconds() / 3600, 2)


def match_items(items: list[dict], wanted: list | None) -> tuple[list[tuple[dict, int]], list[str]]:
    """Resolve claimed items (sku strings, names, or {"sku"/"name", "qty"} dicts) to order lines.

    Returns ([(line, qty_claimed)], [unmatched descriptions]). None/empty -> every line, full qty.
    """
    if not wanted:
        return [(it, int(it["qty"])) for it in items], []
    out, unmatched = [], []
    for w in wanted:
        if isinstance(w, dict):
            key = str(w.get("sku") or w.get("name") or w.get("item") or "").strip()
            qty = w.get("qty", w.get("quantity"))
        else:
            key, qty = str(w).strip(), None
        k = key.lower()
        line = next((it for it in items if it["sku"].lower() == k), None)
        if line is None and k:
            line = next((it for it in items if k in it["name"].lower() or it["name"].lower() in k), None)
        if line is None:
            unmatched.append(key)
            continue
        try:
            q = int(qty) if qty is not None else int(line["qty"])
        except (TypeError, ValueError):
            q = int(line["qty"])
        q = max(1, min(q, int(line["qty"])))
        prev = next((p for p in out if p[0]["sku"] == line["sku"]), None)
        if prev:
            out.remove(prev)
            q = min(int(line["qty"]), prev[1] + q)
        out.append((line, q))
    return out, unmatched


def item_eligibility(line: dict, delivered_at: datetime | None, as_of: datetime, status: str) -> dict:
    perishable = int(line.get("perishable") or 0) == 1
    window = PERISHABLE_WINDOW_H if perishable else OTHER_WINDOW_H
    res = {"sku": line["sku"], "name": line["name"], "perishable": perishable, "window_hours": window}
    if (status or "").lower() in NOT_REFUNDABLE_STATUS or delivered_at is None:
        res.update(eligible=False, reason=f"order status is '{status}' (not a delivered order)")
        return res
    elapsed = as_of - delivered_at
    deadline = delivered_at + timedelta(hours=window)
    res.update(hours_since_delivery=_hours(elapsed), deadline=deadline.isoformat())
    if elapsed.total_seconds() < 0:
        res.update(eligible=False, reason="as_of is before the delivery time")
    elif elapsed <= timedelta(hours=window):
        res.update(eligible=True, reason=f"within the {window} h window")
    else:
        res.update(eligible=False, reason=f"claim is {_hours(elapsed)} h after delivery; window is {window} h")
    return res


def eligibility(order: dict, items: list[dict], as_of: datetime, wanted: list | None = None) -> dict:
    delivered = parse_ts(order.get("delivered_at"))
    chosen, unmatched = match_items(items, wanted)
    per_item = [item_eligibility(line, delivered, as_of, order.get("status", "")) for line, _ in chosen]
    return {
        "order_id": order["order_id"], "status": order.get("status"), "delivered_at": order.get("delivered_at"),
        "as_of": as_of.isoformat(), "items": per_item, "unmatched_items": unmatched,
        "any_eligible": any(i["eligible"] for i in per_item),
        "all_eligible": bool(per_item) and all(i["eligible"] for i in per_item),
    }


def refund_amount(order: dict, items: list[dict], customer: dict | None, as_of: datetime,
                  wanted: list | None = None, whole_order: bool = False) -> dict:
    """Refund for the claimed lines that are inside their window."""
    subtotal = sum(float(i["unit_price_inr"]) * int(i["qty"]) for i in items)
    coupon = float(order.get("coupon_inr") or 0)
    fee = float(order.get("delivery_fee_inr") or 0)
    delivered = parse_ts(order.get("delivered_at"))
    chosen, unmatched = match_items(items, None if whole_order else wanted)

    lines, total, excluded = [], 0.0, []
    for line, q in chosen:
        el = item_eligibility(line, delivered, as_of, order.get("status", ""))
        line_value = float(line["unit_price_inr"]) * int(line["qty"])
        share = coupon * line_value / subtotal if subtotal else 0.0
        per_unit_net = (line_value - share) / int(line["qty"])
        amt = per_unit_net * q
        row = {"sku": line["sku"], "name": line["name"], "qty_claimed": q, "qty_ordered": int(line["qty"]),
               "line_value_inr": money(line_value), "coupon_share_inr": money(share * q / int(line["qty"])),
               "eligible": el["eligible"], "reason": el["reason"]}
        if el["eligible"]:
            row["refund_inr"] = money(amt)
            total += amt
        else:
            row["refund_inr"] = 0.0
            excluded.append(line["sku"])
        lines.append(row)

    full_claim = whole_order or (
        not unmatched and len(chosen) == len(items) and all(q == int(l["qty"]) for l, q in chosen))
    whole_refunded = full_claim and not excluded and bool(chosen)
    fee_refund = fee if whole_refunded else 0.0
    total += fee_refund

    gold = bool(customer) and str(customer.get("tier", "")).lower() == "gold" \
        and tier_active(customer.get("tier_valid_until"), as_of)
    return {
        "order_id": order["order_id"], "as_of": as_of.isoformat(), "order_subtotal_inr": money(subtotal),
        "coupon_inr": money(coupon), "delivery_fee_inr": money(fee), "lines": lines,
        "unmatched_items": unmatched, "excluded_ineligible_skus": excluded,
        "whole_order_refund": whole_refunded, "delivery_fee_refunded_inr": money(fee_refund),
        "refund_amount_inr": money(total), "refund_eligible": total > 0,
        "refund_method": "instant_wallet" if gold else "original_payment_5_7_working_days",
        "gold_active": gold,
    }


def escalation(prior_refunds: list[dict], claim_amount: float, as_of: datetime) -> dict:
    """prior_refunds: this customer's refunds (refund_id, created_at, amount_inr)."""
    start = as_of - REFUND_LOOKBACK
    in_window = []
    for r in prior_refunds:
        created = parse_ts(r.get("created_at"))
        if created is not None and start <= created < as_of:
            in_window.append(r)
    reasons = []
    if float(claim_amount or 0) > ESCALATE_ABOVE_INR:
        reasons.append(f"claim of Rs {money(claim_amount)} is above Rs {ESCALATE_ABOVE_INR}")
    if len(in_window) >= ESCALATE_PRIOR_REFUNDS:
        reasons.append(f"customer already has {len(in_window)} refunds in the 30 days before as_of; "
                       f"this would be refund #{len(in_window) + 1}")
    return {
        "escalate": bool(reasons), "reasons": reasons, "claim_amount_inr": money(claim_amount or 0),
        "window_start": start.isoformat(), "as_of": as_of.isoformat(),
        "refunds_in_window": len(in_window),
        "refund_ids_in_window": [r["refund_id"] for r in sorted(in_window, key=lambda r: r["created_at"])],
    }
