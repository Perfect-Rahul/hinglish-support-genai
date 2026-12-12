"""Run the 20 labelled cases and score them.

    python -m eval.run_eval                       # runs the system, then scores
    python -m eval.run_eval --score-only          # re-score an existing eval/out/

Metrics (all in [0, 1]):
  answer_accuracy       status matches; for expected 'answered' cases category, priority,
                        refund_eligible and refund_amount_inr (+-1 rupee) must match too
  correct_abstained     of the cases whose expected status is abstained / needs_clarification,
                        the share where the system returned exactly that status
  sub_agent_accuracy    expected sub-agents were all delegated to (from the trace)
  tool_choice_accuracy  expected tools were all called (from the trace); a list inside the
                        expected tools means "any one of these"
  citation_accuracy     expected citations all present (list = any one of these); also reports
                        citation precision for information
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.casefile import safe_name  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.run import read_cases, run_all  # noqa: E402

FIELDS = ("category", "priority", "refund_eligible", "refund_amount_inr")


def _trace(out_dir: Path, case_id: str) -> list[dict]:
    p = out_dir / "traces" / f"{safe_name(case_id)}.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _covers(expected: list, got: set[str]) -> tuple[int, int]:
    hit = 0
    for e in expected:
        options = e if isinstance(e, list) else [e]
        hit += any(o in got for o in options)
    return hit, len(expected)


def _field_ok(f: str, exp, got) -> bool:
    if f == "refund_amount_inr":
        if exp is None or got is None:
            return exp is None and got is None
        return abs(float(exp) - float(got)) <= 1.0
    return exp == got


def score(cases: list[dict], results: dict[str, dict], out_dir: Path) -> dict:
    per_case, n_ans, n_abs, abs_ok, ans_ok = [], 0, 0, 0, 0
    sub_ok = tool_ok = cit_ok = 0
    cit_prec_num = cit_prec_den = 0
    field_hits = {f: [0, 0] for f in FIELDS}
    for c in cases:
        exp = c["expected"]
        r = results.get(c["case_id"], {})
        trace = _trace(out_dir, c["case_id"])
        status_ok = r.get("status") == exp["status"]
        detail = {"case_id": c["case_id"], "expected_status": exp["status"], "status": r.get("status")}
        if exp["status"] == "answered":
            n_ans += 1
            fa = r.get("final_answer", {})
            fields = {f: _field_ok(f, exp["final_answer"].get(f), fa.get(f)) for f in FIELDS
                      if f in exp["final_answer"]}
            for f, ok in fields.items():
                field_hits[f][0] += ok
                field_hits[f][1] += 1
            correct = status_ok and all(fields.values())
            detail["fields"] = {f: {"expected": exp["final_answer"].get(f), "got": fa.get(f)} for f in fields}
        else:
            n_abs += 1
            correct = status_ok
            abs_ok += status_ok
        ans_ok += correct
        agents = {t["args"]["to"] for t in trace if t["event"] == "delegate" and t["agent"] == "orchestrator"
                  and isinstance(t.get("args"), dict) and "to" in t["args"]}
        tools = {t["tool"] for t in trace if t["event"] == "tool_call" and t.get("tool")}
        s_hit, s_n = _covers(exp.get("sub_agents", []), agents)
        t_hit, t_n = _covers(exp.get("tools", []), tools)
        cits = set(r.get("citations", []))
        c_hit, c_n = _covers(exp.get("citations", []), cits)
        sub_ok += s_hit == s_n
        tool_ok += t_hit == t_n
        cit_ok += c_hit == c_n
        flat = {o for e in exp.get("citations", []) for o in (e if isinstance(e, list) else [e])}
        cit_prec_num += len(cits & flat)
        cit_prec_den += len(cits)
        detail.update(correct=correct, sub_agents_called=sorted(agents), sub_agents_ok=s_hit == s_n,
                      tools_called=sorted(tools), tools_ok=t_hit == t_n, citations=sorted(cits),
                      citations_ok=c_hit == c_n, llm_calls=next((t["args"].get("llm_calls") for t in trace
                                                                  if t["event"] == "final"), None))
        per_case.append(detail)
    n = len(cases) or 1
    return {
        "n_cases": len(cases),
        "answer_accuracy": round(ans_ok / n, 3),
        "correct_abstained": round(abs_ok / n_abs, 3) if n_abs else None,
        "correct_abstained_count": f"{abs_ok}/{n_abs}",
        "sub_agent_accuracy": round(sub_ok / n, 3),
        "tool_choice_accuracy": round(tool_ok / n, 3),
        "citation_accuracy": round(cit_ok / n, 3),
        "citation_precision": round(cit_prec_num / cit_prec_den, 3) if cit_prec_den else None,
        "field_accuracy_on_answered": {f: round(h / t, 3) if t else None for f, (h, t) in field_hits.items()},
        "per_case": per_case,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(ROOT / "data" / "cases.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "out"))
    ap.add_argument("--results", default=str(ROOT / "eval" / "results.json"))
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--concurrency", type=int, default=1)
    a = ap.parse_args()

    settings = load_settings()
    cases = read_cases(Path(a.cases))
    out_dir = Path(a.out)
    if not a.score_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        res = asyncio.run(run_all(cases, out_dir, settings, a.concurrency))
        with (out_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
            for r in res:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    results = {}
    for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            results[r["case_id"]] = r
    report = score(cases, results, out_dir)
    report = {"model": settings.llm_model, "llm_base_url": settings.llm_base_url,
              "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **report}
    Path(a.results).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k not in ("per_case",)}
    print(json.dumps(summary, indent=2))
    print(f"saved {a.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
