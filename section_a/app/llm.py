"""Thin OpenAI-compatible chat client with a hard per-case call budget.

Works with OpenAI, Groq, OpenRouter, Together, vLLM, LM Studio or Ollama (/v1) - anything that
speaks /chat/completions. If the server rejects the `tools` field, we fall back to describing the
tools in the prompt and parsing a JSON tool call out of the text.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any

from openai import APIStatusError, AsyncOpenAI

from app.casefile import CaseFile
from app.config import Settings


class LLM:
    def __init__(self, settings: Settings):
        self.s = settings
        self.client = AsyncOpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key,
                                  timeout=settings.llm_timeout_s, max_retries=0)
        self.native_tools = True
        # Free tiers (e.g. Gemini, Groq) cap requests per minute: LLM_MIN_INTERVAL_S spaces calls out.
        self.min_interval = float(os.environ.get("LLM_MIN_INTERVAL_S", "0") or 0)
        self.reasoning_effort = os.environ.get("LLM_REASONING_EFFORT", "").strip() or None
        self._last_call = 0.0
        self._lock = asyncio.Lock()

    async def _pace(self) -> None:
        if self.min_interval <= 0:
            return
        async with self._lock:
            wait = self._last_call + self.min_interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()

    async def chat(self, case: CaseFile, messages: list[dict], tools: list[dict] | None = None,
                   max_tokens: int = 700) -> dict:
        """One budgeted LLM call. Returns {"content": str, "tool_calls": [...] }."""
        case.spend()
        kwargs: dict[str, Any] = dict(model=self.s.llm_model, messages=messages,
                                      temperature=self.s.temperature, max_tokens=max_tokens)
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if tools and self.native_tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        elif tools:
            kwargs["messages"] = _inline_tools(messages, tools)
        last_err: Exception | None = None
        for attempt in range(6):  # transport retries (429/5xx/network) do not consume extra budget
            try:
                await self._pace()
                resp = await self.client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                # keep the raw tool_call objects: some providers (Gemini 3) attach a signature that must be
                # sent back unchanged on the next turn
                calls = [{"id": c.id or f"call_{i}", "name": c.function.name,
                          "arguments": c.function.arguments or "{}",
                          "raw": c.model_dump(exclude_none=True)} for i, c in enumerate(msg.tool_calls or [])]
                return {"content": msg.content or "", "tool_calls": calls}
            except APIStatusError as e:
                last_err = e
                body = str(getattr(e, "message", "") or e).lower()
                if e.status_code == 400 and "reasoning" in body and "reasoning_effort" in kwargs:
                    kwargs.pop("reasoning_effort")
                    self.reasoning_effort = None
                    continue
                if e.status_code == 400 and "tools" in kwargs and "tool" in body:  # provider without tool support
                    self.native_tools = False
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    kwargs["messages"] = _inline_tools(messages, tools or [])
                    continue
                if e.status_code in (408, 409, 429) or e.status_code >= 500:
                    retry_after = None
                    try:
                        retry_after = float(e.response.headers.get("retry-after"))
                    except (AttributeError, TypeError, ValueError):
                        pass
                    await asyncio.sleep(min(60.0, retry_after or (2.0 * 2 ** attempt)))
                    continue
                raise
            except Exception as e:  # network / timeout
                last_err = e
                await asyncio.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"LLM call failed: {last_err}")


def _inline_tools(messages: list[dict], tools: list[dict]) -> list[dict]:
    spec = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
             "parameters": t["function"].get("parameters", {})} for t in tools]
    extra = ("You can call tools. To call one, reply with ONLY a JSON object like "
             '{"tool": "<name>", "arguments": {...}}. Available tools:\n' + json.dumps(spec, ensure_ascii=False))
    out = [dict(m) for m in messages]
    out[0] = {"role": "system", "content": out[0]["content"] + "\n\n" + extra}
    return out


def parse_json(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply (handles ```json fences and chatter)."""
    if not text:
        return None
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    chunk = t[start:i + 1]
                    for candidate in (chunk, re.sub(r",\s*([}\]])", r"\1", chunk)):
                        try:
                            val = json.loads(candidate)
                            if isinstance(val, dict):
                                return val
                        except json.JSONDecodeError:
                            pass
                    break
        start = t.find("{", start + 1)
    return None


def text_tool_calls(content: str, known: set[str]) -> list[dict]:
    """Some small models print the tool call as JSON text instead of using the tools API."""
    data = parse_json(content)
    if not data:
        return []
    name = data.get("tool") or data.get("name") or data.get("function")
    if isinstance(name, dict):
        name = name.get("name")
    if name not in known:
        return []
    args = data.get("arguments", data.get("parameters", data.get("args", {})))
    if isinstance(args, str):
        args = parse_json(args) or {}
    return [{"id": "text_call_0", "name": name, "arguments": json.dumps(args or {})}]
