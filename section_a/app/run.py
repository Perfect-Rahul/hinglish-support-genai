"""Batch runner.

    python -m app.run --input cases.jsonl --output out/

Writes out/results.jsonl (one line per case, same order as the input), out/traces/<case_id>.jsonl
and out/notes/<case_id>.json (shared notes + inter-agent messages).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from app.agents.orchestrator import Orchestrator
from app.casefile import CaseFile, safe_name
from app.config import Settings, load_settings
from app.llm import LLM
from app.mcp_hub import MCPHub


def read_cases(path: Path) -> list[dict]:
    cases = []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError("not an object")
        except Exception as e:  # noqa: BLE001
            obj = {"case_id": f"line-{n}", "_bad": f"invalid JSON on line {n}: {e}"}
        obj.setdefault("case_id", f"line-{n}")
        cases.append(obj)
    return cases


def _abstain(case_id: str, reason: str) -> dict:
    return {"case_id": case_id, "status": "abstained", "reason": reason,
            "final_answer": {"category": "other", "priority": "P3", "refund_eligible": False,
                             "refund_amount_inr": None, "kb_article_ids": [],
                             "reply_draft": f"Sorry, I can't answer this reliably right now: {reason}."},
            "citations": []}


async def run_all(cases: list[dict], out_dir: Path, settings: Settings, concurrency: int = 1,
                  quiet: bool = False) -> list[dict]:
    traces, notes = out_dir / "traces", out_dir / "notes"
    traces.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)
    results: list[dict | None] = [None] * len(cases)
    llm = LLM(settings)
    try:
        async with MCPHub(settings) as hub:
            orch = Orchestrator(llm, hub)
            sem = asyncio.Semaphore(max(1, concurrency))

            async def one(i: int, raw: dict) -> None:
                cid = str(raw.get("case_id"))
                async with sem:
                    t0 = time.perf_counter()
                    if raw.get("_bad"):
                        results[i] = _abstain(cid, raw["_bad"])
                        return
                    case = CaseFile.create(cid, raw.get("input") or {}, traces, settings.max_llm_calls)
                    results[i] = await orch.handle(case)
                    (notes / f"{safe_name(cid)}.json").write_text(json.dumps(
                        {"case_id": cid, "as_of": case.as_of, "notes": case.notes, "messages": case.messages},
                        ensure_ascii=False, indent=1, default=str), encoding="utf-8")
                    if not quiet:
                        r = results[i]
                        print(f"[{i + 1}/{len(cases)}] {cid}: {r['status']} {r['final_answer']['category']} "
                              f"{r['final_answer']['priority']} amt={r['final_answer']['refund_amount_inr']} "
                              f"llm={case.llm_calls} {time.perf_counter() - t0:.1f}s", file=sys.stderr)

            await asyncio.gather(*(one(i, c) for i, c in enumerate(cases)))
    except Exception as e:  # noqa: BLE001 - e.g. a server failed to start
        print(f"run error: {type(e).__name__}: {e}", file=sys.stderr)
    return [r or _abstain(str(c.get("case_id")), "system error before this case could run")
            for r, c in zip(results, cases)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Saathi Mart multi-agent support runner")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--concurrency", type=int, default=1, help="cases processed in parallel")
    ap.add_argument("--only", nargs="*", help="run only these case ids")
    a = ap.parse_args(argv)

    settings = load_settings()
    cases = read_cases(Path(a.input))
    if a.only:
        cases = [c for c in cases if str(c.get("case_id")) in set(a.only)]
    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"model={settings.llm_model} base_url={settings.llm_base_url} cases={len(cases)}", file=sys.stderr)
    results = asyncio.run(run_all(cases, out_dir, settings, a.concurrency))
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out_dir / 'results.jsonl'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
