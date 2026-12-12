"""Per-case state: trace writer, shared notes, inter-agent messages, tool results, LLM budget."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

IST = timezone(timedelta(hours=5, minutes=30))
ID_RE = re.compile(r"\b([A-Za-z]{1,4}-?\d{3,})\b")


class BudgetExceeded(RuntimeError):
    pass


class Trace:
    """One JSONL line per step: step, agent, event, tool, args, status, latency_ms."""

    EVENTS = {"plan", "delegate", "tool_call", "tool_result", "final", "error"}

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.step = 0

    def log(self, agent: str, event: str, tool: str | None = None, args: Any = None,
            status: str = "ok", latency_ms: float | int = 0) -> None:
        assert event in self.EVENTS, event
        self.step += 1
        line = {"step": self.step, "agent": agent, "event": event, "tool": tool, "args": args,
                "status": status, "latency_ms": int(round(latency_ms))}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")


@dataclass
class ToolRecord:
    agent: str
    tool: str
    args: dict
    ok: bool
    result: dict


@dataclass
class CaseFile:
    case_id: str
    text: str
    as_of: str
    as_of_given: bool
    trace: Trace
    max_llm_calls: int = 10
    llm_calls: int = 0
    notes: list[dict] = field(default_factory=list)       # shared notes, visible to every agent
    messages: list[dict] = field(default_factory=list)    # {from, to, goal, inputs} envelopes
    tools: list[ToolRecord] = field(default_factory=list)
    agents_called: list[str] = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)

    @classmethod
    def create(cls, case_id: str, payload: dict, trace_dir: Path, max_llm_calls: int) -> "CaseFile":
        as_of = (payload or {}).get("as_of")
        given = bool(as_of and str(as_of).strip())
        if not given:
            as_of = datetime.now(IST).replace(microsecond=0).isoformat()
        return cls(case_id=case_id, text=str((payload or {}).get("text") or ""), as_of=str(as_of),
                   as_of_given=given, trace=Trace(trace_dir / f"{safe_name(case_id)}.jsonl"),
                   max_llm_calls=max_llm_calls)

    # ---- budget -----------------------------------------------------------
    def remaining(self) -> int:
        return self.max_llm_calls - self.llm_calls

    def spend(self) -> None:
        if self.llm_calls >= self.max_llm_calls:
            raise BudgetExceeded(f"LLM budget of {self.max_llm_calls} calls used up")
        self.llm_calls += 1

    # ---- notes ------------------------------------------------------------
    def note(self, agent: str, key: str, value: Any) -> None:
        self.notes.append({"agent": agent, "key": key, "value": value})

    def notes_view(self) -> list[dict]:
        return self.notes[-12:]

    # ---- tool results -----------------------------------------------------
    def results(self, tool: str, ok_only: bool = True) -> list[ToolRecord]:
        return [t for t in self.tools if t.tool == tool and (t.ok or not ok_only)]

    def last(self, tool: str, pred=None) -> dict | None:
        for t in reversed(self.tools):
            if t.tool == tool and t.ok and t.result.get("found", True) and (pred is None or pred(t)):
                return t.result
        return None

    def id_hints(self) -> dict:
        found = {"order_ids": [], "customer_ids": [], "refund_ids": [], "other_ids": []}
        for raw in ID_RE.findall(self.text):
            tok = raw.upper()
            key = {"O": "order_ids", "C": "customer_ids", "R": "refund_ids"}.get(tok[0], "other_ids")
            if len(re.sub(r"\D", "", tok)) < 3:
                continue
            if tok not in found[key]:
                found[key].append(tok)
        return {k: v for k, v in found.items() if v}


def safe_name(case_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(case_id)) or "case"
