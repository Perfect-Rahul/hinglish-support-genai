"""triage_agent, account_agent and policy_agent."""
from __future__ import annotations

from app.agents.base import ToolAgent
from app.casefile import CaseFile

CATEGORIES = ["late_delivery", "damaged_item", "missing_item", "wrong_item", "refund_status", "other"]

TRIAGE_PROMPT = """You are triage_agent for Saathi Mart, a grocery delivery service in Pune.
Customers write in English or Hinglish (Hindi in Roman script, e.g. "kharab", "toota", "nahi mila",
"galat", "der se aaya", "paisa wapas", "refund kab aayega").

Your job: decide the category and a priority hint, and find the help-desk article(s) that answer the
message. Use the help-desk tools to search (you may search in English even for Hinglish messages)
and open an article if the snippet is not enough. Do not invent article ids.

Categories:
- late_delivery: order came after its slot / is delayed (no damage claim)
- damaged_item: broken, leaking, spoiled, rotten, sour, expired, dented item
- missing_item: billed item (or whole order) not received
- wrong_item: a different product/size/variant than ordered
- refund_status: asking where an existing refund is
- other: anything else (general questions, account, slots, payments...)

Priority hint: P1 = may need escalation (large claim, repeated refunds), P2 = refund/replacement
likely due, P3 = information only.

The message is "clear" if you can tell what the problem is AND, when the problem is about a specific
order or refund, the message contains an order id, refund id or customer id. A general question
needs no id. If not clear, write one short clarifying question in the customer's language.
Set answerable_from_kb=false if no article really answers a general question.

Reply with JSON only:
{"category": "...", "priority_hint": "P1|P2|P3", "language": "english|hinglish",
 "clear": true, "clarifying_question": null, "claim_summary": "...",
 "kb_article_ids": ["KB-..."], "answerable_from_kb": true, "kb_answer_summary": "..."}"""

ACCOUNT_PROMPT = """You are account_agent for Saathi Mart. You look up facts in the CRM with your tools:
customers, their orders (with line items) and refunds. Use the ids given in the message/hints;
never guess or make up ids, amounts or items. If an id is not found, say so.

Then map the complaint to the order's line items:
- claimed_items: the SKUs the customer complains about, with the quantity affected
  (e.g. "one of the two trays" -> qty 1; "both packets" -> the full qty).
- whole_order=true only if the customer says the entire order is affected (e.g. nothing arrived).
- If the customer says some item is bad but it is unclear WHICH line item (several items could
  match, e.g. "one of the fruits" and the order has 3 fruits), set needs_clarification=true and
  write a short question naming the candidates. Do not pick one yourself.
- For refund status questions, fetch the refund(s) and the related order.

Reply with JSON only:
{"customer_id": "...", "order_id": "...", "found": true, "order_status": "...",
 "claimed_items": [{"sku": "...", "qty": 1}], "whole_order": false, "refund_ids": [],
 "needs_clarification": false, "clarifying_question": null, "summary": "..."}"""

POLICY_PROMPT = """You are policy_agent for Saathi Mart. You decide whether a claim is refundable and how much,
ONLY by using the refund rules tools (never compute money yourself). Always pass the request time as
as_of. Pass ONLY the claimed items, exactly as given (SKUs and quantities) - never add the other items of
the order. Use whole_order=true only if the whole order is claimed. You need three facts: whether the claimed items are inside their refund window,
the refund amount for them (compute_refund_amount also reports each item's window), and whether the claim
must be escalated (escalation_check also counts the customer's recent refunds). Call independent tools in
the same turn to save turns; you have at most 3 tool turns.

Reply with JSON only:
{"refund_eligible": true, "refund_amount_inr": 0.0, "escalate": false,
 "refund_method": "instant_wallet|original_payment_5_7_working_days", "reasons": ["..."]}"""


class TriageAgent(ToolAgent):
    name = "triage_agent"
    servers = ["helpdesk_kb"]
    expected_keys = {"category", "clear", "kb_article_ids"}
    max_turns = 2
    system_prompt = TRIAGE_PROMPT

    def fallback(self, case: CaseFile, envelope: dict) -> dict:
        hits = []
        for rec in case.results("kb_search"):
            hits += [h for h in rec.result.get("results", []) if h.get("relevance") != "low"]
        return {"category": None, "clear": True, "kb_article_ids": [h["id"] for h in hits[:1]],
                "answerable_from_kb": bool(hits), "language": None}


class AccountAgent(ToolAgent):
    name = "account_agent"
    servers = ["crm_db"]
    expected_keys = {"order_id", "claimed_items", "found", "customer_id", "needs_clarification"}
    max_turns = 3
    system_prompt = ACCOUNT_PROMPT

    def fallback(self, case: CaseFile, envelope: dict) -> dict:
        order = case.last("order_get")
        if order:
            o = order["order"]
            return {"order_id": o["order_id"], "customer_id": o["customer_id"], "found": True,
                    "order_status": o["status"], "claimed_items": [], "whole_order": False}
        return {"found": None}


class PolicyAgent(ToolAgent):
    name = "policy_agent"
    servers = ["refund_policy"]
    expected_keys = {"refund_eligible", "refund_amount_inr", "escalate"}
    max_turns = 4
    system_prompt = POLICY_PROMPT

    def fallback(self, case: CaseFile, envelope: dict) -> dict:
        comp = case.last("compute_refund_amount")
        esc = case.last("escalation_check")
        return {"refund_eligible": bool(comp and comp.get("refund_amount_inr", 0) > 0),
                "refund_amount_inr": comp.get("refund_amount_inr") if comp else None,
                "escalate": bool(esc and esc.get("escalate")),
                "refund_method": comp.get("refund_method") if comp else None}
