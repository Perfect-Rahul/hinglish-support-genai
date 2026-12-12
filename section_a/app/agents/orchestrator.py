"""Orchestrator: plan -> delegate to sub-agents -> combine -> reply.

Division of labour:
  * the LLM decides the plan, the category, which tools to call and with what arguments, which
    order lines the complaint is about, and writes the reply;
  * money and eligibility always come from the refund_policy tool results recorded in the case
    file (never from model text), and the final status/priority follow the definitions in the brief.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from app.agents.subagents import CATEGORIES, AccountAgent, PolicyAgent, TriageAgent
from app.casefile import BudgetExceeded, CaseFile
from app.llm import LLM, parse_json
from app.mcp_hub import MCPHub

ORDER_CATS = {"late_delivery", "damaged_item", "missing_item", "wrong_item", "refund_status"}
REFUND_CATS = {"damaged_item", "missing_item", "wrong_item"}
MAX_REPLY_WORDS = 100

PLAN_PROMPT = """You are the orchestrator of Saathi Mart's support desk (grocery delivery in Pune).
Messages come in English or Hinglish. You coordinate three sub-agents:
- triage_agent: finds the category and priority and the right help-desk article
- account_agent: looks up the customer, orders, order items and refunds in the CRM
- policy_agent: applies the refund rules (time windows, refund amount, escalation)
Read the message and plan which sub-agents to use, in order, with a one-line goal for each.
Categories: late_delivery, damaged_item, missing_item, wrong_item, refund_status, other.
Reply with JSON only:
{"steps": [{"agent": "triage_agent", "goal": "..."}], "expected_category": "...",
 "needs_account_lookup": true, "needs_refund_decision": true}"""

REPLY_PROMPT = """You are Saathi Mart customer support writing the reply yourself. Use ONLY the facts given.
If refund_eligible is true the refund is already approved: state the amount and refund_timeline (never ask
the customer to contact support). If escalated_to_senior_team is true, say a senior executive will review
the claim within 24 hours instead of confirming the refund. If refund_eligible is false, explain why using
rule_notes. Do not promise anything that is not in the facts, do not invent amounts, dates or ids.
Write in the customer's language (if language is hinglish, reply in simple Roman-script Hinglish).
At most 80 words, friendly and plain, no subject line. End with "- Team Saathi Mart"."""


def _words(text: str, limit: int = MAX_REPLY_WORDS) -> str:
    w = text.split()
    return text.strip() if len(w) <= limit else " ".join(w[:limit]).rstrip(",;:") + "..."


def _inr(x: float | None) -> str:
    if x is None:
        return "-"
    return f"Rs {x:,.2f}".replace(".00", "")


class Orchestrator:
    name = "orchestrator"

    def __init__(self, llm: LLM, hub: MCPHub):
        self.llm = llm
        self.hub = hub
        self.triage = TriageAgent(llm, hub)
        self.account = AccountAgent(llm, hub)
        self.policy = PolicyAgent(llm, hub)

    # ------------------------------------------------------------------ entry
    async def handle(self, case: CaseFile) -> dict:
        try:
            return await self._handle(case)
        except Exception as e:  # noqa: BLE001 - never crash the run because of one case
            case.trace.log(self.name, "error", args={"error": f"{type(e).__name__}: {e}"}, status="error")
            return self._finish(case, "abstained", {}, reason=f"internal error, not guessing: {type(e).__name__}")

    async def _handle(self, case: CaseFile) -> dict:
        hints = case.id_hints()
        case.note(self.name, "id_hints", hints)
        case.note(self.name, "as_of", {"value": case.as_of, "given": case.as_of_given})
        if not case.text.strip():
            return self._finish(case, "needs_clarification", {"language": "english"},
                                question="Could you tell us what went wrong with your order, and the order ID?")

        plan = await self._plan(case, hints)
        steps = [s.get("agent") for s in plan.get("steps", []) if isinstance(s, dict)]
        goals = {s.get("agent"): s.get("goal") for s in plan.get("steps", []) if isinstance(s, dict)}

        # ---- 1. triage ------------------------------------------------------
        needs_acc_guess = "account_agent" in steps or bool(hints)
        needs_pol_guess = "policy_agent" in steps
        tri = await self._delegate(case, self.triage, goals.get("triage_agent") or
                                   "Find the category, priority hint and the help article for this message.",
                                   {"message": case.text, "as_of": case.as_of, "id_hints": hints},
                                   reserve=1 + (2 if needs_acc_guess else 0) + (2 if needs_pol_guess else 0))
        category = tri.get("category") if tri.get("category") in CATEGORIES else None
        category = category or (plan.get("expected_category") if plan.get("expected_category") in CATEGORIES
                                else "other")
        guarded = _category_guard(case.text, category)
        if guarded != category:
            case.note(self.name, "category_corrected", {"from": category, "to": guarded})
            case.trace.log(self.name, "plan", args={"revision": f"category {category} -> {guarded}",
                                                     "why": "message explicitly reports a missing/damaged item"})
            category = guarded
        lang = "hinglish" if str(tri.get("language", "")).lower().startswith("hing") else (
            "hinglish" if _looks_hinglish(case.text) else "english")
        facts: dict[str, Any] = {"category": category, "language": lang}
        case.note("triage_agent", "category", category)

        has_ids = bool(hints.get("order_ids") or hints.get("refund_ids") or hints.get("customer_ids"))
        if category in ORDER_CATS and not has_ids:
            q = tri.get("clarifying_question") if tri.get("clear") is False else None
            return self._finish(case, "needs_clarification", facts, question=q or _ask_order_id(lang))
        if tri.get("clear") is False and not has_ids:
            return self._finish(case, "needs_clarification", facts,
                                question=tri.get("clarifying_question") or _ask_order_id(lang))

        kb_ids = self._kb_ids(case, tri)
        facts["kb_article_ids"] = kb_ids
        facts["kb_summary"] = tri.get("kb_answer_summary") or self._kb_snippet(case, kb_ids)

        # ---- 2. account lookup ----------------------------------------------
        needs_account = category in ORDER_CATS or has_ids or bool(plan.get("needs_account_lookup") and has_ids)
        acc: dict = {}
        if needs_account:
            if "account_agent" not in steps:
                case.trace.log(self.name, "plan", args={"revision": "add account_agent",
                                                         "why": f"category {category} needs CRM facts"})
            acc = await self._delegate(case, self.account, goals.get("account_agent") or
                                       "Look up the order/customer/refund and map the complaint to order lines.",
                                       {"message": case.text, "as_of": case.as_of, "id_hints": hints,
                                        "category": category, "triage": tri.get("claim_summary")},
                                       reserve=1 + (2 if category in REFUND_CATS else 0))
            orders = self._orders_found(case)
            wanted = hints.get("order_ids", [])
            if wanted and not any(o in orders for o in wanted) and not self._explicit_missing(case, wanted) \
                    and case.remaining() >= 3:
                case.trace.log(self.name, "plan", args={"revision": "re-delegate account_agent",
                                                         "why": f"order details for {wanted} were not fetched"})
                acc2 = await self._delegate(case, self.account,
                                            f"Fetch order {', '.join(wanted)} with its line items (order_get), then "
                                            "map the complaint to its lines.",
                                            {"message": case.text, "as_of": case.as_of, "id_hints": hints,
                                             "category": category}, reserve=1 + (1 if category in REFUND_CATS else 0))
                acc = {**acc, **{k: v for k, v in acc2.items() if v not in (None, "", []) and not k.startswith("_")}}
                orders = self._orders_found(case)
            refunds = self._refunds_found(case)
            crm_calls = [t for t in case.tools if self.hub.tools.get(t.tool, {}).get("server") == "crm_db"]
            if crm_calls and not any(t.ok for t in crm_calls):
                return self._finish(case, "abstained", facts,
                                    reason="the order system did not respond after retries, so I can't check this")
            if not orders and not refunds:
                missing = ", ".join(hints.get("order_ids", []) + hints.get("refund_ids", [])
                                    + hints.get("customer_ids", [])) or "the order"
                return self._finish(case, "abstained", facts,
                                    reason=f"no record found for {missing}; not guessing")
            focus = self._focus_order(acc, orders, refunds, hints)
            facts["order_id"] = focus
            facts["order"] = orders.get(focus)
            case.note("account_agent", "focus_order", focus)
            if acc.get("needs_clarification") and category in REFUND_CATS:
                return self._finish(case, "needs_clarification", facts,
                                    question=acc.get("clarifying_question") or _ask_item(lang))
            if category in REFUND_CATS and facts.get("order"):
                claimed, whole = _resolve_claim(case.text, acc, facts["order"].get("items", []))
                case.note(self.name, "claim", {"items": claimed, "whole_order": whole})
                if not claimed and not whole:
                    return self._finish(case, "needs_clarification", facts, question=_ask_item(lang, facts["order"]))
                acc = {**acc, "claimed_items": claimed, "whole_order": whole}
            if category == "refund_status":
                rel = [r for r in refunds.values()
                       if r["refund_id"] in hints.get("refund_ids", []) or r["order_id"] == focus]
                facts["refunds"] = rel or list(refunds.values())[:3]

        elif category == "other":
            if not kb_ids or tri.get("answerable_from_kb") is False:
                return self._finish(case, "abstained", facts,
                                    reason="our help articles do not cover this question; not guessing")

        # ---- 3. refund decision -----------------------------------------------
        if category in REFUND_CATS and facts.get("order_id"):
            if "policy_agent" not in steps:
                case.trace.log(self.name, "plan", args={"revision": "add policy_agent",
                                                         "why": f"{category} claim needs a refund decision"})
            order = facts.get("order") or {}
            await self._delegate(case, self.policy, goals.get("policy_agent") or
                                 "Decide eligibility, refund amount and escalation for the claimed items.",
                                 {"order_id": facts["order_id"], "customer_id": order.get("customer_id"),
                                  "as_of": case.as_of, "claimed_items": acc.get("claimed_items") or [],
                                  "whole_order": bool(acc.get("whole_order")),
                                  "order_items": [{k: i[k] for k in ("sku", "name", "perishable", "qty")}
                                                  for i in order.get("items", [])],
                                  "message": case.text}, reserve=1)
            await self._policy_guardrail(case, facts["order_id"], order.get("customer_id"),
                                         acc.get("claimed_items") or [], bool(acc.get("whole_order")))
            if any(not t.ok for t in case.tools if self.hub.tools.get(t.tool, {}).get("server") == "refund_policy") \
                    and not case.last("compute_refund_amount") and not case.last("check_refund_eligibility"):
                return self._finish(case, "abstained", facts,
                                    reason="the refund rules service failed after retries; not guessing")
            facts.update(self._decision(case, facts["order_id"], acc.get("claimed_items") or [],
                                        bool(acc.get("whole_order")), order.get("items", [])))
        else:
            facts.update({"refund_eligible": False, "refund_amount_inr": None, "escalate": False})

        return await self._answer(case, facts)

    # ---------------------------------------------------------------- planning
    async def _plan(self, case: CaseFile, hints: dict) -> dict:
        t0 = time.perf_counter()
        default = {"steps": [{"agent": "triage_agent"}, {"agent": "account_agent"}, {"agent": "policy_agent"}],
                   "needs_account_lookup": True, "needs_refund_decision": True}
        try:
            reply = await self.llm.chat(case, [
                {"role": "system", "content": PLAN_PROMPT},
                {"role": "user", "content": json.dumps({"message": case.text, "as_of": case.as_of,
                                                         "id_hints": hints}, ensure_ascii=False)}],
                max_tokens=350)
            plan = parse_json(reply["content"]) or {}
            status = "ok" if plan.get("steps") else "fallback"
        except Exception as e:  # noqa: BLE001
            plan, status = {}, "error"
            case.trace.log(self.name, "error", args={"error": f"plan failed: {e}"}, status="error")
        if not plan.get("steps"):
            plan = {**default, **{k: v for k, v in plan.items() if k != "steps"}}
        order = {"triage_agent": 0, "account_agent": 1, "policy_agent": 2}
        steps = [s for s in plan["steps"] if isinstance(s, dict) and s.get("agent") in order]
        if not any(s["agent"] == "triage_agent" for s in steps):
            steps.insert(0, {"agent": "triage_agent", "goal": "categorise and find the help article"})
        plan["steps"] = sorted(steps, key=lambda s: order[s["agent"]])
        case.trace.log(self.name, "plan", args=plan, status=status, latency_ms=(time.perf_counter() - t0) * 1000)
        case.note(self.name, "plan", [s["agent"] for s in plan["steps"]])
        return plan

    async def _delegate(self, case: CaseFile, agent, goal: str, inputs: dict, reserve: int) -> dict:
        envelope = {"from": self.name, "to": agent.name, "goal": goal,
                    "inputs": {**inputs, "shared_notes": case.notes_view()}}
        case.messages.append(envelope)
        case.agents_called.append(agent.name)
        case.trace.log(self.name, "delegate", args=envelope)
        t0 = time.perf_counter()
        try:
            out = await agent.run(case, envelope, reserve=reserve)
            status = "fallback" if out.get("_fallback") else "ok"
        except BudgetExceeded:
            out, status = agent.fallback(case, envelope), "budget"
        except Exception as e:  # noqa: BLE001
            case.trace.log(agent.name, "error", args={"error": f"{type(e).__name__}: {e}"}, status="error")
            out, status = agent.fallback(case, envelope), "error"
        reply = {"from": agent.name, "to": self.name, "goal": "result", "inputs": out}
        case.messages.append(reply)
        case.trace.log(agent.name, "delegate", args=reply, status=status,
                       latency_ms=(time.perf_counter() - t0) * 1000)
        case.note(agent.name, "result", {k: v for k, v in out.items() if not k.startswith("_")})
        return out

    # ------------------------------------------------------------ facts from tools
    def _orders_found(self, case: CaseFile) -> dict:
        found = {}
        for rec in case.tools:
            if not rec.ok or not rec.result.get("found"):
                continue
            if rec.tool == "order_get":
                found[rec.result["order"]["order_id"]] = rec.result["order"]
            elif rec.tool == "orders_list":
                for o in rec.result.get("orders", []):
                    found.setdefault(o["order_id"], o)
        return found

    def _explicit_missing(self, case: CaseFile, ids: list[str]) -> bool:
        """True if a CRM tool explicitly answered 'not found' for one of these ids."""
        for rec in case.tools:
            if rec.ok and rec.result.get("found") is False:
                blob = json.dumps(rec.args).upper()
                if any(i.upper() in blob for i in ids):
                    return True
        return False

    def _refunds_found(self, case: CaseFile) -> dict:
        out = {}
        for rec in case.results("refunds_list"):
            for r in rec.result.get("refunds", []) if rec.result.get("found") else []:
                out[r["refund_id"]] = r
        return out

    def _focus_order(self, acc: dict, orders: dict, refunds: dict, hints: dict) -> str | None:
        cand = str(acc.get("order_id") or "").upper()
        if cand in orders:
            return cand
        for oid in hints.get("order_ids", []):
            if oid in orders:
                return oid
        for rid in hints.get("refund_ids", []):
            if rid in refunds:
                return refunds[rid]["order_id"]
        if len(orders) == 1:
            return next(iter(orders))
        return next(iter(orders), None) if orders else (next(iter(refunds.values()))["order_id"] if refunds else None)

    async def _policy_guardrail(self, case: CaseFile, order_id: str, customer_id: str | None,
                                claimed: list[dict], whole: bool) -> None:
        """Apply the rules tools ourselves if policy_agent came back without them.

        Small models (llama3.2 3B in our runs) sometimes answer the policy step from the prompt
        alone, with no tool call. Money must come from compute_refund_amount, so when no result
        covers the claimed lines, the orchestrator calls it with the resolved claim; when a refund
        is due and escalation_check was skipped, it calls that too. Both calls are traced like any
        other and logged with a plan revision.
        """
        same = (lambda t: str(t.result.get("order_id", "")).upper() == order_id.upper())
        want = {str(c["sku"]) for c in claimed}

        def covering() -> dict | None:
            for t in reversed(case.tools):
                if t.tool != "compute_refund_amount" or not t.ok or not t.result.get("found") or not same(t):
                    continue
                skus = {l["sku"] for l in t.result.get("lines", [])}
                if (whole and (t.result.get("whole_order_refund") or not want)) or (want and want <= skus):
                    return t.result
            return None

        comp = covering()
        if comp is None:
            case.trace.log(self.name, "plan", args={"revision": "policy guardrail: compute_refund_amount",
                                                     "why": "policy_agent returned without a refund computation "
                                                            "for the claimed lines"})
            args: dict[str, Any] = {"order_id": order_id, "whole_order": whole}
            if claimed and not whole:
                args["items"] = [{"sku": c["sku"], "qty": int(c["qty"])} for c in claimed]
            await self.hub.call(case, self.name, "compute_refund_amount", args)
            comp = covering()
        if comp and float(comp.get("refund_amount_inr") or 0) > 0 and not case.last("escalation_check"):
            case.trace.log(self.name, "plan", args={"revision": "policy guardrail: escalation_check",
                                                     "why": "a refund is due but escalation was not checked"})
            esc_args: dict[str, Any] = {"claim_amount_inr": comp["refund_amount_inr"], "order_id": order_id}
            if customer_id:
                esc_args["customer_id"] = customer_id
            await self.hub.call(case, self.name, "escalation_check", esc_args)

    def _decision(self, case: CaseFile, order_id: str, claimed: list[dict], whole: bool,
                  order_items: list[dict]) -> dict:
        """Read eligibility/amount from the refund_policy tool results for exactly the claimed lines.

        If the model asked compute_refund_amount about more lines than the customer claimed, we keep
        only the claimed lines from that result (per-unit amount x claimed qty); the delivery fee is
        only kept when the tool itself reported a whole-order refund.
        """
        same = (lambda t: str(t.result.get("order_id", "")).upper() == order_id.upper())
        comps = [t.result for t in case.tools if t.tool == "compute_refund_amount" and t.ok
                 and t.result.get("found") and same(t)]
        elig = case.last("check_refund_eligibility", same)
        esc = case.last("escalation_check")
        want = {c["sku"]: int(c["qty"]) for c in claimed}
        all_full = bool(order_items) and all(want.get(i["sku"]) == int(i["qty"]) for i in order_items)
        amount, method, reasons, eligible = None, None, [], False
        comp = None
        for c in reversed(comps):
            skus = {l["sku"] for l in c.get("lines", [])}
            if (whole or all_full) and c.get("whole_order_refund"):
                comp = c
                break
            if want and set(want) <= skus:
                comp = c
                break
        if comp is None and comps and (whole or all_full):
            comp = comps[-1]
        if comp is not None:
            method = comp.get("refund_method")
            if (whole or all_full) and (comp.get("whole_order_refund") or not want):
                amount = comp.get("refund_amount_inr")
                lines = comp.get("lines", [])
            else:
                lines = [l for l in comp.get("lines", []) if l["sku"] in want] if want else comp.get("lines", [])
                total = 0.0
                for l in lines:
                    if l.get("eligible") and l.get("qty_claimed"):
                        q = min(want.get(l["sku"], l["qty_claimed"]), l.get("qty_ordered", l["qty_claimed"]))
                        total += float(l["refund_inr"]) / int(l["qty_claimed"]) * q
                amount = round(total + 1e-9, 2)
            reasons = [f"{l['name']}: {l['reason']}" for l in lines]
            eligible = bool(amount and amount > 0)
        elif elig:
            items = [i for i in elig.get("items", []) if not want or i["sku"] in want]
            eligible = any(i.get("eligible") for i in items)
            reasons = [f"{i['name']}: {i['reason']}" for i in items]
        else:
            reasons = ["refund rules were not applied"]
        if not eligible:
            amount = None
        escalate = False
        if eligible:
            if amount is not None and amount > 5000:
                escalate = True
            if esc and int(esc.get("refunds_in_window", 0)) >= 3:
                escalate = True
        refund_ids = esc.get("refund_ids_in_window", []) if (escalate and esc and
                                                            int(esc.get("refunds_in_window", 0)) >= 3) else []
        return {"refund_eligible": eligible, "refund_amount_inr": amount, "escalate": escalate,
                "refund_method": method, "reasons": reasons[:4], "escalation_refund_ids": refund_ids}

    def _kb_ids(self, case: CaseFile, tri: dict) -> list[str]:
        seen, ranked = set(), []
        for rec in case.tools:
            if not rec.ok:
                continue
            if rec.tool == "kb_search":
                for h in rec.result.get("results", []):
                    seen.add(h["id"])
                    if h.get("relevance") in ("high", "medium"):
                        ranked.append(h["id"])
            elif rec.tool == "kb_get_article" and rec.result.get("found"):
                seen.add(rec.result["id"])
        chosen = []
        for k in tri.get("kb_article_ids") or []:
            m = re.search(r"KB-?(\d+)", str(k).upper())
            kid = f"KB-{int(m.group(1)):03d}" if m else str(k)
            if kid in seen and kid not in chosen:
                chosen.append(kid)
        if not chosen and ranked and tri.get("answerable_from_kb") is not False:
            chosen = [ranked[0]]
        return chosen[:3]

    def _kb_snippet(self, case: CaseFile, kb_ids: list[str]) -> str:
        for rec in case.tools:
            if rec.ok and rec.tool == "kb_get_article" and rec.result.get("id") in kb_ids:
                return rec.result.get("text", "")[:500]
            if rec.ok and rec.tool == "kb_search":
                for h in rec.result.get("results", []):
                    if h["id"] in kb_ids:
                        return h.get("snippet", "")
        return ""

    # ------------------------------------------------------------------ output
    async def _answer(self, case: CaseFile, facts: dict) -> dict:
        priority = "P1" if facts.get("escalate") else "P2" if facts.get("refund_eligible") else "P3"
        facts["priority"] = priority
        order = facts.get("order") or {}
        brief = {
            "customer_message": case.text, "language": facts["language"], "category": facts["category"],
            "order_id": facts.get("order_id"), "delivered_at": order.get("delivered_at"),
            "order_status": order.get("status"), "refund_eligible": facts.get("refund_eligible"),
            "refund_amount_inr": facts.get("refund_amount_inr"),
            "refund_timeline": ("instant credit to Saathi Wallet" if facts.get("refund_method") == "instant_wallet"
                                else "5-7 working days to the original payment method")
            if facts.get("refund_eligible") else None,
            "escalated_to_senior_team": facts.get("escalate"), "rule_notes": facts.get("reasons"),
            "refunds_on_record": facts.get("refunds"), "help_article": facts.get("kb_summary"),
        }
        reply = None
        if case.remaining() > 0:
            t0 = time.perf_counter()
            try:
                out = await self.llm.chat(case, [{"role": "system", "content": REPLY_PROMPT},
                                                 {"role": "user", "content": json.dumps(brief, ensure_ascii=False,
                                                                                        default=str)}],
                                          max_tokens=220)
                reply = re.sub(r"<think>.*?</think>", "", out["content"], flags=re.S).strip().strip('"') or None
            except Exception as e:  # noqa: BLE001
                case.trace.log(self.name, "error", args={"error": f"reply draft failed: {e}"}, status="error",
                               latency_ms=(time.perf_counter() - t0) * 1000)
        facts["reply"] = reply or _template_reply(facts)
        return self._finish(case, "answered", facts)

    def _finish(self, case: CaseFile, status: str, facts: dict, reason: str | None = None,
                question: str | None = None) -> dict:
        lang = facts.get("language", "english")
        if status == "answered":
            reply = facts["reply"]
        elif status == "needs_clarification":
            reply = question or _ask_order_id(lang)
        else:
            reply = (f"Sorry, abhi main iska sahi jawab nahi de sakta: {reason}. Team aapko jaldi update karegi."
                     if lang == "hinglish" else
                     f"Sorry, I can't answer this reliably right now: {reason}. A support executive will follow up.")
            reply += " - Team Saathi Mart"
        answered = status == "answered"
        final_answer = {
            "category": facts.get("category", "other"),
            "priority": facts.get("priority", "P3") if answered else "P3",
            "refund_eligible": bool(facts.get("refund_eligible")) if answered else False,
            "refund_amount_inr": facts.get("refund_amount_inr") if answered else None,
            "kb_article_ids": facts.get("kb_article_ids", []) if answered else [],
            "reply_draft": _words(reply),
        }
        citations = []
        if answered:
            citations += final_answer["kb_article_ids"]
            if facts.get("order_id"):
                citations.append(f"orders:{facts['order_id']}")
            for r in facts.get("refunds") or []:
                citations.append(f"refunds:{r['refund_id']}")
            for rid in facts.get("escalation_refund_ids") or []:
                citations.append(f"refunds:{rid}")
        citations = list(dict.fromkeys(citations))
        result = {"case_id": case.case_id, "status": status, "final_answer": final_answer, "citations": citations}
        if reason:
            result["reason"] = reason
        case.trace.log(self.name, "final", args={"status": status, "final_answer": final_answer,
                                                  "citations": citations, "reason": reason,
                                                  "llm_calls": case.llm_calls,
                                                  "agents_called": case.agents_called},
                       latency_ms=(time.perf_counter() - case.started) * 1000)
        return result


# --------------------------------------------------------------------- helpers
HINGLISH_WORDS = set("hai hain nahi nhi mera meri mere kya kab kar karo kuch abhi bhi tha thi aaya mila wapas paisa "
                     "kharab toota bhaiya yaar chahiye dikha raha rahi gaye hua kyun".split())


MISSING_CUE = re.compile(r"\bmissing\b|nahi\s+mila|nhi\s+mila|kuch\s+bhi\s+nahi|never\s+(got|received)|"
                         r"did\s*n[o']?t\s+(get|receive)|not\s+(received|delivered)|\bgayab\b", re.I)
DAMAGE_CUE = re.compile(r"\b(broken|damaged|leak(ing|ed)?|rotten|spoil(ed|t)|squashed|crushed|torn|dent(ed)?|sour|"
                        r"toota|tuta|tooti|kharab|sad(a|i)\s+hu(a|i)|gal\s+gay)", re.I)
LATE_CUE = re.compile(r"\blate\b|\bdelay|\bslot\b|der\s+se|came\s+at|arrived\s+at|abhi\s+tak\s+nahi\s+aaya", re.I)


def _category_guard(text: str, category: str) -> str:
    """Correct an obvious mislabel by a small model; the model's label stands in every other case."""
    if category in ("late_delivery", "other"):
        if MISSING_CUE.search(text) and not (category == "late_delivery" and LATE_CUE.search(text)):
            return "missing_item"
        if DAMAGE_CUE.search(text) and not (category == "late_delivery" and LATE_CUE.search(text)):
            return "damaged_item"
    return category


def _looks_hinglish(text: str) -> bool:
    toks = re.findall(r"[a-z]+", text.lower())
    return sum(t in HINGLISH_WORDS for t in toks) >= 2


def _ask_order_id(lang: str) -> str:
    if lang == "hinglish":
        return ("Sorry for the trouble! Kripya apna order ID (jaise O1234) aur kaunse item me problem hai, "
                "yeh bata dijiye taaki hum turant check kar sakein. - Team Saathi Mart")
    return ("Sorry about that! Could you share your order ID (for example O1234) and which item had the problem, "
            "so we can check it right away? - Team Saathi Mart")


def _ask_item(lang: str, order: dict | None = None) -> str:
    names = ", ".join(i["name"] for i in (order or {}).get("items", [])[:6])
    if lang == "hinglish":
        return (f"Kaunsa item affected tha aur kitni quantity? " + (f"Order me yeh items hain: {names}. " if names else "")
                + "- Team Saathi Mart")
    return ("Could you tell us which item was affected and how many units? "
            + (f"Your order has: {names}. " if names else "") + "- Team Saathi Mart")


# ---- mapping the complaint to order lines -------------------------------------
PRODUCT_WORDS = {
    "tamatar": "tomato", "pyaz": "onion", "pyaaz": "onion", "kanda": "onion", "aloo": "potato", "batata": "potato",
    "ande": "eggs", "anda": "eggs", "anday": "eggs", "doodh": "milk", "dudh": "milk", "chawal": "rice",
    "machli": "fish", "machhi": "fish", "murgi": "chicken", "kela": "banana", "kele": "banana",
    "santra": "orange", "santre": "orange", "anar": "pomegranate", "amrood": "guava", "angoor": "grapes",
    "gobi": "cauliflower", "matar": "peas", "nimbu": "lemon", "dhaniya": "coriander", "kothimbir": "coriander",
    "mirchi": "chilli", "tel": "oil", "cheeni": "sugar", "chai": "tea", "makhan": "butter", "kaju": "cashews",
    "badam": "almonds", "sabun": "soap", "botal": "bottle", "kukar": "cooker",
}
GENERIC = {"fresh", "farm", "pack", "packet", "box", "bag", "pcs", "medium", "the", "and", "with", "set",
           "one", "two", "both", "item", "items", "order", "piece"}
WHOLE_RE = re.compile(r"\b(whole|entire|full|complete|pura|poora|pure|sara|saara|poori|puri)\s+order\b|"
                      r"nothing\s+(arrived|came|was\s+delivered)|kuch\s+bhi\s+nahi\s+(mila|aaya)|"
                      r"(didn'?t|did\s+not|never)\s+(get|receive)\s+(my|the|any)\s+(order|items)|"
                      r"order\s+(hi\s+)?(nahi|nhi)\s+(mila|aaya|pahuncha)", re.I)


VAGUE_RE = re.compile(r"\b(one of (the|my)|some of (the|my)|koi|kisi|ek|kuch)\b.{0,30}\b(fruits?|vegetables?|veggies|"
                      r"sabzi(yan|yaan)?|items?|cheez(ein|en)?|saman|products?|things?)\b", re.I)


ONE_UNIT_RE = re.compile(r"\b(one of the (two|2|three|3)|one|ek|1)\s+(\w+\s+)?(trays?|packets?|packs?|pouch(es)?|"
                         r"bottles?|boxes|box|pieces?|pcs|units?|bunch(es)?|cups?|tins?|bags?)\b", re.I)


def _stem(w: str) -> str:
    w = PRODUCT_WORDS.get(w, w)
    if w.endswith("ies") and len(w) > 5:
        return w[:-3] + "y"
    for suf in ("es", "s"):
        if w.endswith(suf) and len(w) > 4:
            return w[: -len(suf)]
    return w


def _name_tokens(name: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z]+", name.lower()) if len(w) >= 3} - {_stem(g) for g in GENERIC}


def _guess_items(text: str, items: list[dict]) -> list[dict]:
    """Which order lines does the message name? (fallback when the model gives no usable mapping)"""
    toks = {_stem(t) for t in re.findall(r"[a-z]+", text.lower()) if len(t) >= 3} - {_stem(g) for g in GENERIC}
    names = {i["sku"]: _name_tokens(i["name"]) for i in items}
    score = {s: len(n & toks) for s, n in names.items()}
    chosen = set()
    for t in toks:
        owners = [s for s, n in names.items() if t in n]
        if owners:
            chosen.add(max(owners, key=lambda s: score[s]))
    out = [{"sku": i["sku"], "qty": int(i["qty"])} for i in items if i["sku"] in chosen]
    if len(out) == 1 and out[0]["qty"] > 1 and ONE_UNIT_RE.search(text):
        out[0]["qty"] = 1          # "one of the two trays", "ek packet missing"
    return out


def _resolve_claim(text: str, acc: dict, items: list[dict]) -> tuple[list[dict], bool]:
    """Validate the account agent's claimed_items against the real order lines."""
    by_sku = {i["sku"].upper(): i for i in items}
    claimed: list[dict] = []
    for c in acc.get("claimed_items") or []:
        if isinstance(c, str):
            c = {"sku": c}
        if not isinstance(c, dict):
            continue
        key = str(c.get("sku") or c.get("name") or "").strip()
        line = by_sku.get(key.upper()) or next(
            (i for i in items if key and (key.lower() in i["name"].lower() or i["name"].lower() in key.lower())), None)
        if not line or any(x["sku"] == line["sku"] for x in claimed):
            continue
        try:
            q = int(c.get("qty") or c.get("quantity") or line["qty"])
        except (TypeError, ValueError):
            q = int(line["qty"])
        claimed.append({"sku": line["sku"], "qty": max(1, min(q, int(line["qty"])))})
    whole = bool(acc.get("whole_order")) or bool(WHOLE_RE.search(text))
    guess = _guess_items(text, items)
    if not whole and not guess and VAGUE_RE.search(text):
        return [], False          # "one of the fruits" and no line is named -> ask, don't pick one
    if whole:
        return [{"sku": i["sku"], "qty": int(i["qty"])} for i in items], True
    llm_all = len(items) > 1 and len(claimed) == len(items)
    if guess and (not claimed or (llm_all and len(guess) < len(items))):
        claimed = guess           # the model's mapping was unusable, so its quantities are not trusted either
    return claimed, False


def _template_reply(f: dict) -> str:
    oid = f.get("order_id")
    if f.get("category") == "refund_status" and f.get("refunds"):
        r = f["refunds"][0]
        return (f"Your refund {r['refund_id']} of {_inr(r['amount_inr'])} for order {r['order_id']} was created on "
                f"{str(r['created_at'])[:10]}. Bank/UPI refunds take 5-7 working days. - Team Saathi Mart")
    if f.get("escalate"):
        return (f"Thanks for reporting this on order {oid}. Your claim of {_inr(f.get('refund_amount_inr'))} has been "
                f"passed to a senior executive, who will get back to you within 24 hours. - Team Saathi Mart")
    if f.get("refund_eligible"):
        how = "instantly to your Saathi Wallet" if f.get("refund_method") == "instant_wallet" else \
            "to your original payment method within 5-7 working days"
        return (f"Sorry about the trouble with order {oid}. We are refunding {_inr(f.get('refund_amount_inr'))} "
                f"{how}. - Team Saathi Mart")
    if f.get("category") in REFUND_CATS:
        return (f"Sorry about order {oid}. This claim is outside the refund window "
                f"({'; '.join(f.get('reasons') or [])}), so we can't refund it. - Team Saathi Mart")
    if f.get("category") == "late_delivery":
        return f"We're sorry order {oid} reached you late. We've shared this with the delivery hub. - Team Saathi Mart"
    return (f.get("kb_summary") or "Thanks for writing to us.")[:400] + " - Team Saathi Mart"
