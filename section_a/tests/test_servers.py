"""End-to-end checks of the three MCP servers over stdio (no LLM needed)."""
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]
ENV = {"DATA_DB": str(ROOT / "data" / "saathi_mart.db"), "DOCS_DIR": str(ROOT / "data" / "docs"),
       "PYTHONPATH": str(ROOT)}


async def _call(module: str, tool: str, args: dict) -> dict:
    params = StdioServerParameters(command=sys.executable, args=["-m", module], env=ENV, cwd=str(ROOT))
    async with Client(params) as c:
        r = await c.call_tool(tool, args)
        return json.loads("".join(x.text for x in r.content))


def call(module, tool, args):
    return asyncio.run(_call(module, tool, args))


def test_tools_are_listed():
    async def names(module):
        params = StdioServerParameters(command=sys.executable, args=["-m", module], env=ENV, cwd=str(ROOT))
        async with Client(params) as c:
            return {t.name for t in (await c.list_tools()).tools}
    assert asyncio.run(names("servers.helpdesk_kb")) == {"kb_search", "kb_get_article"}
    assert asyncio.run(names("servers.crm_db")) == {"customer_get", "orders_list", "order_get", "refunds_list"}
    assert asyncio.run(names("servers.refund_policy")) == {"check_refund_eligibility", "compute_refund_amount",
                                                          "escalation_check"}


def test_crm_order_and_missing_order():
    got = call("servers.crm_db", "order_get", {"order_id": "o5172"})
    assert got["found"] and got["order"]["order_id"] == "O5172" and len(got["order"]["items"]) == 4
    assert call("servers.crm_db", "order_get", {"order_id": "O9137"})["found"] is False


def test_policy_amount_matches_case_q01():
    got = call("servers.refund_policy", "compute_refund_amount",
               {"order_id": "O5172", "items": [{"sku": "SM-FR-305", "qty": 2}], "as_of": "2026-12-01T10:00:00+05:30"})
    assert got["refund_amount_inr"] == 198.85


def test_escalation_fourth_refund():
    got = call("servers.refund_policy", "escalation_check",
               {"claim_amount_inr": 90, "customer_id": "C1140", "as_of": "2026-12-01T10:00:00+05:30"})
    assert got["escalate"] is True and got["refunds_in_window"] == 3


def test_kb_hinglish_query_finds_missing_article():
    got = call("servers.helpdesk_kb", "kb_search", {"query": "pura order nahi mila, item missing hai"})
    assert {"KB-003", "KB-026"} & {h["id"] for h in got["results"]}
