"""The batch must survive a dead LLM and flaky tools: every case still gets a result line and a trace."""
import asyncio
import json
from pathlib import Path

from app.config import load_settings
from app.llm import LLM
from app.run import read_cases, run_all

ROOT = Path(__file__).resolve().parents[1]
VALID = {"answered", "abstained", "needs_clarification"}


def test_dead_llm_and_flaky_tool(tmp_path, monkeypatch):
    async def broken_chat(self, case, messages, tools=None, max_tokens=700):
        case.spend()
        raise RuntimeError("LLM endpoint unreachable")

    monkeypatch.setattr(LLM, "chat", broken_chat)
    monkeypatch.setenv("FLAKY_TOOLS", "order_get:1")
    cases = read_cases(ROOT / "data" / "cases.jsonl")[:4]
    cases.append({"case_id": "bad-input", "_bad": "invalid JSON on line 99"})
    results = asyncio.run(run_all(cases, tmp_path, load_settings(), quiet=True))

    assert [r["case_id"] for r in results] == [c["case_id"] for c in cases]
    for r in results:
        assert r["status"] in VALID
        assert set(r["final_answer"]) == {"category", "priority", "refund_eligible", "refund_amount_inr",
                                          "kb_article_ids", "reply_draft"}
        assert len(r["final_answer"]["reply_draft"].split()) <= 100
    for c in cases[:4]:
        lines = [json.loads(l) for l in (tmp_path / "traces" / f"{c['case_id']}.jsonl").read_text().splitlines()]
        events = [l["event"] for l in lines]
        assert "plan" in events and "error" in events and events[-1] == "final"
        assert [l["step"] for l in lines] == list(range(1, len(lines) + 1))
        assert all(set(l) == {"step", "agent", "event", "tool", "args", "status", "latency_ms"} for l in lines)
        assert lines[-1]["args"]["llm_calls"] <= 10
