"""Starts the three stdio MCP servers once per run and routes tool calls to them.

Tool discovery is dynamic (list_tools); agents get OpenAI-style tool specs built from the MCP
schemas and decide on their own which tool to call. The hub only adds plumbing: the case's as_of
is filled in when a tool accepts it and the model left it out, failed calls are retried with
backoff, and every call/result goes to the case trace.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack
from typing import Any

from mcp import Client, StdioServerParameters

from app.casefile import CaseFile, ToolRecord
from app.config import ROOT, Settings

SERVERS = {
    "helpdesk_kb": "servers.helpdesk_kb",
    "crm_db": "servers.crm_db",
    "refund_policy": "servers.refund_policy",
}


class ToolFailure(RuntimeError):
    pass


class MCPHub:
    def __init__(self, settings: Settings):
        self.s = settings
        self.stack = AsyncExitStack()
        self.clients: dict[str, Client] = {}
        self.tools: dict[str, dict] = {}      # tool name -> {"server", "schema", "description"}
        # FLAKY_TOOLS="order_get:1,kb_search:2" makes the first N attempts of a tool fail (per case),
        # to demo/test the retry + abstain path without breaking a server.
        self.flaky = {}
        for part in filter(None, os.environ.get("FLAKY_TOOLS", "").split(",")):
            name, _, n = part.partition(":")
            self.flaky[name.strip()] = int(n or 1)
        self._flaky_seen: dict[tuple[str, str], int] = {}

    async def __aenter__(self) -> "MCPHub":
        env = {"DATA_DB": self.s.data_db, "DOCS_DIR": self.s.docs_dir, "PYTHONPATH": str(ROOT),
               "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        for name, module in SERVERS.items():
            params = StdioServerParameters(command=sys.executable, args=["-m", module], env=env, cwd=str(ROOT))
            client = await self.stack.enter_async_context(Client(params, read_timeout_seconds=self.s.tool_timeout_s))
            self.clients[name] = client
            listed = await client.list_tools()
            for t in listed.tools:
                schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {}
                self.tools[t.name] = {"server": name, "schema": schema, "description": t.description or ""}
        return self

    async def __aexit__(self, *exc) -> None:
        await self.stack.aclose()

    def openai_tools(self, servers: list[str]) -> list[dict]:
        out = []
        for name, meta in self.tools.items():
            if meta["server"] in servers:
                schema = {k: v for k, v in meta["schema"].items() if k != "title"}
                out.append({"type": "function", "function": {
                    "name": name, "description": meta["description"][:600], "parameters": schema}})
        return out

    async def call(self, case: CaseFile, agent: str, tool: str, args: Any) -> tuple[bool, dict]:
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                args = {}
        args = {k: v for k, v in dict(args or {}).items()
                if v is not None and not (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a"))}
        meta = self.tools.get(tool)
        if meta is None:
            res = {"error": f"unknown tool '{tool}'. Available: {sorted(self.tools)}"}
            case.trace.log(agent, "tool_call", tool, args, status="error")
            case.tools.append(ToolRecord(agent, tool, args, False, res))
            return False, res
        props = (meta["schema"] or {}).get("properties", {})
        if "as_of" in props and not args.get("as_of"):
            args["as_of"] = case.as_of
        args = {k: v for k, v in args.items() if k in props or not props}

        case.trace.log(agent, "tool_call", tool, args)
        last_err = ""
        for attempt in range(1 + self.s.tool_retries):
            t0 = time.perf_counter()
            try:
                key = (case.case_id, tool)
                if self.flaky.get(tool, 0) > self._flaky_seen.get(key, 0):
                    self._flaky_seen[key] = self._flaky_seen.get(key, 0) + 1
                    raise ToolFailure("injected failure (FLAKY_TOOLS)")
                result = await asyncio.wait_for(self.clients[meta["server"]].call_tool(tool, args),
                                                timeout=self.s.tool_timeout_s)
                text = "".join(getattr(c, "text", "") for c in (result.content or []))
                if getattr(result, "is_error", False):
                    raise ToolFailure(text or "tool returned an error")
                data = getattr(result, "structured_content", None) or _as_json(text)
                if isinstance(data, dict) and set(data) == {"result"} and isinstance(data["result"], dict):
                    data = data["result"]
                ms = (time.perf_counter() - t0) * 1000
                case.trace.log(agent, "tool_result", tool, {"attempt": attempt + 1, "result": _preview(data)},
                               status="ok", latency_ms=ms)
                case.tools.append(ToolRecord(agent, tool, args, True, data))
                return True, data
            except Exception as e:  # noqa: BLE001 - one bad call must not kill the run
                last_err = f"{type(e).__name__}: {e}"
                ms = (time.perf_counter() - t0) * 1000
                case.trace.log(agent, "tool_result", tool, {"attempt": attempt + 1, "error": last_err},
                               status="error", latency_ms=ms)
                if attempt < self.s.tool_retries:
                    await asyncio.sleep(0.3 * (2 ** attempt))
        res = {"error": f"tool {tool} failed after {1 + self.s.tool_retries} attempts: {last_err}"}
        case.trace.log(agent, "error", tool, {"error": res["error"]}, status="error")
        case.tools.append(ToolRecord(agent, tool, args, False, res))
        return False, res


def _as_json(text: str) -> dict:
    try:
        val = json.loads(text)
        return val if isinstance(val, dict) else {"result": val}
    except (json.JSONDecodeError, TypeError):
        return {"text": text}


def _preview(data: Any, limit: int = 1500) -> Any:
    s = json.dumps(data, ensure_ascii=False, default=str)
    return data if len(s) <= limit else s[:limit] + "...<truncated>"
