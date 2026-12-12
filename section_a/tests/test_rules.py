"""Unit tests for the refund rules (pure functions, no DB)."""
from datetime import datetime

import pytest

from servers import rules
from servers.common import IST, tier_active

AS_OF = datetime(2026, 12, 1, 10, 0, tzinfo=IST)


def order(delivered="2026-11-30T19:40:00+05:30", coupon=50, fee=25, status="delivered"):
    return {"order_id": "O1", "delivered_at": delivered, "status": status, "coupon_inr": coupon,
            "delivery_fee_inr": fee}


ITEMS = [
    {"sku": "A", "name": "Strawberries 200g", "perishable": 1, "qty": 2, "unit_price_inr": 110},
    {"sku": "B", "name": "Malai Dahi 400g", "perishable": 1, "qty": 1, "unit_price_inr": 60},
    {"sku": "C", "name": "Toor Dal 1kg", "perishable": 0, "qty": 1, "unit_price_inr": 165},
    {"sku": "D", "name": "Thick Poha 1kg", "perishable": 0, "qty": 1, "unit_price_inr": 75},
]


def test_perishable_window_boundary():
    line = ITEMS[0]
    at_48 = rules.item_eligibility(line, datetime(2026, 11, 29, 10, 0, tzinfo=IST), AS_OF, "delivered")
    just_over = rules.item_eligibility(line, datetime(2026, 11, 29, 9, 59, tzinfo=IST), AS_OF, "delivered")
    assert at_48["eligible"] is True
    assert just_over["eligible"] is False


def test_non_perishable_seven_days():
    line = ITEMS[2]
    assert rules.item_eligibility(line, datetime(2026, 11, 24, 10, 0, tzinfo=IST), AS_OF, "delivered")["eligible"]
    assert not rules.item_eligibility(line, datetime(2026, 11, 24, 9, 0, tzinfo=IST), AS_OF, "delivered")["eligible"]


def test_coupon_shared_pro_rata():
    r = rules.refund_amount(order(), ITEMS, {"tier": "standard"}, AS_OF, [{"sku": "A", "qty": 2}])
    # 220 - 50 * 220/520 = 198.85
    assert r["refund_amount_inr"] == pytest.approx(198.85, abs=0.01)
    assert r["delivery_fee_refunded_inr"] == 0


def test_partial_quantity():
    r = rules.refund_amount(order(), ITEMS, None, AS_OF, [{"sku": "A", "qty": 1}])
    assert r["refund_amount_inr"] == pytest.approx(198.85 / 2, abs=0.01)


def test_whole_order_includes_delivery_fee():
    r = rules.refund_amount(order(), ITEMS, None, AS_OF, None, whole_order=True)
    assert r["whole_order_refund"] is True
    assert r["refund_amount_inr"] == pytest.approx(520 - 50 + 25, abs=0.01)


def test_whole_order_with_ineligible_line_drops_fee():
    late = order(delivered="2026-11-28T09:00:00+05:30")   # perishables now out of window
    r = rules.refund_amount(late, ITEMS, None, AS_OF, None, whole_order=True)
    assert r["whole_order_refund"] is False
    assert r["delivery_fee_refunded_inr"] == 0
    assert set(r["excluded_ineligible_skus"]) == {"A", "B"}


def test_cancelled_order_not_refundable():
    r = rules.eligibility(order(status="cancelled", delivered=None), ITEMS, AS_OF)
    assert r["any_eligible"] is False


def test_gold_needs_valid_membership():
    gold_ok = rules.refund_amount(order(), ITEMS, {"tier": "gold", "tier_valid_until": "2026-12-01"}, AS_OF, ["A"])
    gold_old = rules.refund_amount(order(), ITEMS, {"tier": "gold", "tier_valid_until": "2026-11-30"}, AS_OF, ["A"])
    assert gold_ok["refund_method"] == "instant_wallet"           # valid on the same day counts
    assert gold_old["refund_method"] != "instant_wallet"
    assert tier_active("2026-12-01T09:00:00+05:30", AS_OF) is False


def test_escalation_amount_and_count():
    prior = [{"refund_id": f"R{i}", "created_at": d} for i, d in
             enumerate(["2026-11-05T10:00:00+05:30", "2026-11-20T10:00:00+05:30", "2026-11-30T10:00:00+05:30"])]
    assert rules.escalation([], 5000, AS_OF)["escalate"] is False           # not *above* 5,000
    assert rules.escalation([], 5000.01, AS_OF)["escalate"] is True
    assert rules.escalation(prior[:2], 100, AS_OF)["escalate"] is False      # this would be the 3rd
    assert rules.escalation(prior, 100, AS_OF)["escalate"] is True           # 4th in 30 days
    old = [{"refund_id": "R9", "created_at": "2026-10-31T09:00:00+05:30"}] + prior[:2]
    assert rules.escalation(old, 100, AS_OF)["refunds_in_window"] == 2


def test_item_matching_by_name_and_sku():
    got, missing = rules.match_items(ITEMS, ["strawberries", {"sku": "C", "qty": 5}, "ghee"])
    assert [(l["sku"], q) for l, q in got] == [("A", 2), ("C", 1)]
    assert missing == ["ghee"]
