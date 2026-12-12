"""Tool-using agent loop shared by the three sub-agents.

The agent sees the MCP tools of its own servers and decides which to call. Each turn is one LLM
call; tool results go back to the model. The loop stops when the model answers with JSON, when the
agent's turn limit is reached, or when the case budget runs out - in the last two cases the agent
returns `fallback()` built from the tool results it already has, so no extra LLM call is wasted.
"""
from __future__ import annotations

import json
from typing import Any

from app.casefile import BudgetExceeded, CaseFile
from app.llm import LLM, parse_json, text_tool_calls
from app.mcp_hub import MCPHub


class ToolAgent:
    name = "agent"
    servers: list[str] = []
    max_turns = 3
    system_prompt = ""
    expected_keys: set[str] = set()   # a final answer must contain at least one of these

    def __init__(self, llm: LLM, hub: MCPHub):
        self.llm = llm
        self.hub = hub

    def fallback(self, case: CaseFile, envelope: dict) -> dict:
        return {}

    async def run(self, case: CaseFile, envelope: dict, reserve: int = 1) -> dict:
        tools = self.hub.openai_tools(self.servers)
        known = {t["function"]["name"] for t in tools}
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": json.dumps(envelope, ensure_ascii=False, default=str)},
        ]
        for turn in range(self.max_turns):
            if case.remaining() - reserve <= 0:
                break
            final_turn = turn == self.max_turns - 1 or case.remaining() - reserve == 1
            if final_turn:
                messages.append({"role": "user", "content": "Tool budget used. Reply now with the final JSON only."})
            try:
                reply = await self.llm.chat(case, messages, tools=None if final_turn else tools)
            except BudgetExceeded:
                break
            calls = reply["tool_calls"] or ([] if final_turn else text_tool_calls(reply["content"], known))
            if calls and not final_turn:
                native = bool(reply["tool_calls"])
                if native:
                    messages.append({"role": "assistant", "content": reply["content"] or None, "tool_calls": [
                        {**(c.get("raw") or {}), "id": c["id"], "type": "function",
                         "function": {**((c.get("raw") or {}).get("function") or {}), "name": c["name"],
                                      "arguments": c["arguments"]}} for c in calls]})
                else:
                    messages.append({"role": "assistant", "content": reply["content"]})
                for c in calls[:4]:
                    ok, res = await self.hub.call(case, self.name, c["name"], c["arguments"])
                    body = json.dumps(res, ensure_ascii=False, default=str)[:5000]
                    if native:
                        messages.append({"role": "tool", "tool_call_id": c["id"], "content": body})
                    else:
                        messages.append({"role": "user", "content": f"Result of {c['name']}: {body}"})
                continue
            data = parse_json(reply["content"])
            if data is not None and (not self.expected_keys or self.expected_keys & set(data)):
                return data
            if final_turn:
                break
            messages.append({"role": "assistant", "content": reply["content"]})
            hint = ""
            if data and (data.get("name") or data.get("tool")):
                hint = f" '{data.get('name') or data.get('tool')}' is not one of your tools: {sorted(known)}."
            messages.append({"role": "user", "content": "That is not the final answer format." + hint +
                             " Call a real tool, or reply with the final JSON object only."})
        out = self.fallback(case, envelope)
        out["_fallback"] = True
        return out
