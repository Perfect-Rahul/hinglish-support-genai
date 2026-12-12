"""A scripted 'small model' that skips the refund tools must still get the right money.

This copies what llama3.2 3B did in our runs: the account agent claims every line of the order
with qty 1, and the policy agent answers from the prompt with a made-up amount and no tool call.
The orchestrator has to throw away both and get the amount and escalation from the rules tools.
"""
import asyncio
import json
from pathlib import Path

from app.config import load_settings
from app.llm import LLM
from app.run import read_cases, run_all

ROOT = Path(__file__).resolve().parents[1]


def _reply(content=None, tool_calls=None):
    return {"content": json.dumps(content) if isinstance(content, dict) else (content or ""),
            "tool_calls": tool_calls or []}


async def lazy_chat(self, case, messages, tools=None, max_tokens=700):
    case.spend()
    system = messages[0]["content"]
    try:
        to = json.loads(messages[1]["content"]).get("to")
    except (ValueError, AttributeError):
        to = None
    if system.startswith("You are the orchestrator"):
        return _reply({"steps": [{"agent": "triage_agent"}, {"agent": "account_agent"},
                                 {"agent": "policy_agent"}]})
    if to == "triage_agent":
        return _reply({"category": "damaged_item", "priority_hint": "P2", "language": "english", "clear": True,
                       "kb_article_ids": ["KB-002"], "answerable_from_kb": True})
    if to == "account_agent":
        seen = [m for m in messages if m.get("role") == "tool"]
        if not seen and tools:
            oid = case.id_hints()["order_ids"][0]
            return _reply(tool_calls=[{"id": "c1", "name": "order_get",
                                       "arguments": json.dumps({"order_id": oid}), "raw": None}])
        order = json.loads(seen[-1]["content"])["order"]
        return _reply({"order_id": order["order_id"], "customer_id": order["customer_id"], "found": True,
                       "claimed_items": [{"sku": i["sku"], "qty": 1} for i in order["items"]],
                       "whole_order": False})
    if to == "policy_agent":
        return _reply({"refund_eligible": True, "refund_amount_inr": 200.0, "escalate": False})
    return _reply("We are sorry about this. Your refund has been noted. - Team Saathi Mart")


def test_guardrails_recover_amount_and_escalation(tmp_path, monkeypatch):
    monkeypatch.setattr(LLM, "chat", lazy_chat)
    cases = [c for c in read_cases(ROOT / "data" / "cases.jsonl") if c["case_id"] in ("sm-q01", "sm-q09")]
    results = asyncio.run(run_all(cases, tmp_path, load_settings(), quiet=True))
    for case, res in zip(cases, results):
        want = case["expected"]["final_answer"]
        got = res["final_answer"]
        assert res["status"] == "answered", res
        assert got["refund_amount_inr"] == want["refund_amount_inr"], (case["case_id"], got)
        assert got["priority"] == want["priority"], (case["case_id"], got)
        trace = [json.loads(l) for l in (tmp_path / "traces" / f"{case['case_id']}.jsonl").read_text().splitlines()]
        revisions = [l["args"].get("revision", "") for l in trace if l["event"] == "plan"]
        assert any(r.startswith("policy guardrail") for r in revisions)
