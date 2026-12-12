# Section A - Saathi Mart support desk (multi-agent + MCP)

Saathi Mart is a made-up grocery delivery company in Pune. This folder contains a small multi-agent
system that reads a customer message (English or Hinglish), looks up the order, applies the refund
rules, picks a help article and drafts a reply. When the message is unclear it asks a question; when
the facts are not available it abstains instead of guessing.

```
                          cases.jsonl
                              |
                      +---------------+        one LLM call: plan
                      |  orchestrator  |------------------------------+
                      +---------------+                               |
        {from,to,goal,inputs} |  shared notes per case                |
         +--------------------+--------------------+                  |
         v                    v                    v                  v
  +-------------+     +---------------+     +--------------+     reply draft
  | triage_agent |     | account_agent |     | policy_agent |     (one LLM call)
  +-------------+     +---------------+     +--------------+
         | MCP stdio          | MCP stdio          | MCP stdio
  +-------------+     +---------------+     +---------------+
  | helpdesk_kb  |     |    crm_db     |     | refund_policy |
  | kb_search    |     | customer_get  |     | check_refund_ |
  | kb_get_      |     | orders_list   |     |  eligibility  |
  |  article     |     | order_get     |     | compute_      |
  +------+------+     | refunds_list  |     |  refund_amount|
         |            +-------+-------+     | escalation_   |
     DOCS_DIR                 |             |  check        |
   (KB-*.md)              DATA_DB (SQLite) -+---------------+
```

## Install

Python 3.11.

```bash
cd section_a
python3.11 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                         # then fill in the LLM settings
```

`.env` (or real environment variables):

| variable | meaning | default |
|---|---|---|
| `LLM_BASE_URL` | any OpenAI-compatible `/v1` endpoint | `http://localhost:11434/v1` (Ollama) |
| `LLM_API_KEY` | key for that endpoint | `not-needed` |
| `LLM_MODEL` | model name | `llama3.2:3b` |
| `DATA_DB` | SQLite file | `data/saathi_mart.db` |
| `DOCS_DIR` | folder with `KB-*.md` | `data/docs` |
| `LLM_MIN_INTERVAL_S` | optional pause between LLM requests, for free-tier rate limits | `0` |
| `LLM_REASONING_EFFORT` | optional `reasoning_effort` passed through (e.g. `none` for Gemini 2.5 Flash) | unset |

## Run

```bash
python -m app.run --input data/cases.jsonl --output out/
```

Writes `out/results.jsonl` (one line per case, input order), `out/traces/<case_id>.jsonl`
and `out/notes/<case_id>.json` (the shared notes and every `{from, to, goal, inputs}` message).
Extra keys in the input (like `expected` in our eval file) are ignored. Optional flags:
`--only sm-q01 sm-q09`, `--concurrency 4` (cases in parallel; the per-case LLM budget is unchanged).

To use your own data, point `DATA_DB` and `DOCS_DIR` at it; nothing about Saathi Mart's catalogue is
hard-coded (the servers read whatever is in the four tables and the docs folder).

## Evaluate and test

```bash
make eval      # = python -m eval.run_eval  -> eval/results.json (+ eval/out/ traces)
make score     # re-score eval/out/ without calling the LLM again
make test      # pytest, no LLM needed: rules, the three MCP servers over stdio, a dead-LLM +
               # flaky-tool batch, and a scripted 'lazy small model' for the policy guardrail
```

`eval/results.json` holds answer accuracy, correct abstained answers, sub-agent accuracy, tool-choice
accuracy and citation accuracy, plus per-field accuracy and a per-case breakdown.
How each metric is computed is in the docstring of [eval/run_eval.py](eval/run_eval.py).

### Results

Full run on the 20 cases in [data/cases.jsonl](data/cases.jsonl), 12 Dec 2026, model
`gemini-3.1-flash-lite` through Gemini's OpenAI-compatible endpoint (`LLM_REASONING_EFFORT=none`).
The output is committed: [eval/results.json](eval/results.json), and every trace, note file and result
line under [eval/out/](eval/out/).

| Metric | Score |
|---|---|
| Answer accuracy (status + category + priority + eligibility + amount all right) | **1.00** (20/20) |
| Correct abstained / needs_clarification | **1.00** (4/4) |
| Sub-agent accuracy (the expected agents were called) | **1.00** |
| Tool-choice accuracy (each expected tool, or one of its allowed alternatives, was called) | **1.00** |
| Citation accuracy (every expected citation present) | **1.00** |
| Citation precision (share of given citations that were expected) | 0.86 |

* Per field on the 16 answered cases: category, priority, refund_eligible and refund_amount_inr are all 1.00.
* LLM calls per case: 7.55 on average, 10 at most (q09, q17, q19), so no case hit the cap early.
* 87 MCP calls, 0 tool errors, 0 retries. The policy guardrail (see below) never fired: Gemini
  always called the rules tools itself.
* About 33 s per case. Most of that is the 4 s gap between calls (`LLM_MIN_INTERVAL_S=4`), which
  keeps the free tier under its rate limit.
* Precision is below 1 because triage sometimes cites a second, related article (for example KB-001
  refund windows next to KB-002 damaged items) or the Hinglish twin of the same article (KB-012).
  We kept that rather than cut citations to one.

20 cases is a small set, and we wrote the expected answers ourselves, so read 1.00 as "passes its
own test set", not as a production accuracy figure.

#### Second run: llama3.2 3B on a laptop CPU (Ollama)

Same 20 cases and the same code, with `llama3.2:3b` served locally by Ollama on CPU. The output is
in [eval/results_llama3.2-3b.json](eval/results_llama3.2-3b.json) and
[eval/out_llama3.2-3b/](eval/out_llama3.2-3b/).

| Metric | llama3.2 3B | gemini-3.1-flash-lite |
|---|---|---|
| Answer accuracy | 0.75 (15/20) | 1.00 (20/20) |
| Correct abstained / needs_clarification | 1.00 (4/4) | 1.00 (4/4) |
| Sub-agent accuracy | 1.00 | 1.00 |
| Tool-choice accuracy | 0.90 | 1.00 |
| Citation accuracy | 0.90 | 1.00 |
| Citation precision | 0.66 | 0.86 |

What went wrong in the 5 failed cases:

* **Category:** q07, q10 and q19 were labelled `wrong_item` instead of `damaged_item`. q10 still
  got the right amount.
* **Which item, and how many:** q01 and q07 claimed one unit where the customer said "both" (in
  q01 the model's own summary says "2 x 200g"). q03 added a floor cleaner the customer never
  mentioned. q19 claimed only the dahi, which is out of its window, and missed the copper bottle.
* The money itself never came from the model. Wherever an amount was given, it is a
  `compute_refund_amount` result for the lines that were claimed, so the errors are in what was
  claimed, not in the arithmetic.

The policy guardrail fired in 11 of 20 cases: `compute_refund_amount` in 6, `escalation_check` in 10.
In the run before it existed, the first three cases we looked at all ended with no amount.

There were 6 tool errors, all from the model calling a tool without a required argument (for example
`escalation_check` with no `claim_amount_inr`). Each case still finished.

Averages: 8.25 LLM calls per case (10 at most, so nothing went over the cap), about 160 s per case on CPU.

We did not add more rules aimed at these five cases. That would only fit the eval set, not make the
system better. A 3B model is fine for trying the pipeline offline; use a larger model for real
answers.

## How a case is handled

1. **Plan** (LLM call 1). The orchestrator reads the message and returns a plan: which sub-agents, in
   what order, with a goal each. It is logged as a `plan` event. If a later step turns out to need an
   agent the plan skipped (say, a damaged-item claim with no `policy_agent`), the orchestrator adds it
   and logs a second `plan` event with the reason.
2. **triage_agent** gets the `helpdesk_kb` tools and decides the category, a priority hint, the
   language, whether the message is clear, and which article answers it.
3. **account_agent** gets the `crm_db` tools. It looks up whatever IDs the message contains and maps
   the complaint to order lines (`claimed_items`, with quantities), or says it cannot tell which line.
4. **policy_agent** gets the `refund_policy` tools and checks eligibility, the amount and escalation
   for exactly the claimed lines.
5. **Reply** (last LLM call). The orchestrator combines everything and writes a reply of at most 100 words.

Agents only see their own server's tools, and they choose the tool and its arguments themselves.
Nothing maps a case type to a tool, with one stated exception: the policy guardrail described under
"Fallback for small models" below. Each sub-agent runs a normal tool-calling loop. Small models that
print a tool call as JSON text instead of using the tools API are handled too.

### Rules (refund_policy server, [servers/rules.py](servers/rules.py))

* Perishable items: refundable for 48 h after `delivered_at`; other items: 7 days. Both are counted
  up to `as_of`, and the boundary counts as inside.
* The coupon is spread over all lines in proportion to line value, so refund = (line value minus
  coupon share) / qty x claimed qty.
* The delivery fee is added only when the whole order is refunded, meaning every line is claimed
  and every line is still inside its window.
* An active Gold member (`tier_valid_until` on or after `as_of`; a bare date counts for that whole
  day) gets `instant_wallet`. Everyone else gets the original payment method in 5-7 working days.
* Escalate when the claim is above Rs 5,000, or when the customer already has 3 refunds in the
  30 days before `as_of`, so this one would be the 4th.

### How the final answer is built

* `refund_amount_inr` and `refund_eligible` are read from the `compute_refund_amount` /
  `check_refund_eligibility` results recorded in the case file, never from model text. If the model
  asked the tool about more lines than the customer claimed, only the claimed lines are kept from
  that result.
* `priority`: P1 if escalated, P2 if a refund is due, P3 otherwise (information only, out of window,
  late delivery, refund status). These follow the definitions in the brief.
* `status`:
  * `needs_clarification` when there is no order, refund or customer ID for an order-specific problem,
    or when the affected item can't be told apart ("one of the fruits" in an order with three fruits).
  * `abstained` when an ID is not in the CRM, when a general question is not covered by any article,
    when a tool still fails after retries, or when the budget runs out before the facts are known.
* `citations`: the chosen KB article IDs, `orders:<id>` for the order the claim is about,
  `refunds:<id>` for refund-status questions, and the refunds that triggered a 4th-refund escalation.

### Reliability

* **Tool errors**: every MCP call is retried twice with backoff (0.3 s, 0.6 s). A call that still fails
  is logged as an `error` event, and the agent gets the error text so it can react. If the step was
  essential, the case abstains with a reason. The run continues either way. Try it with
  `FLAKY_TOOLS=order_get:1 python -m app.run ...`, which makes the first attempt of a tool fail in
  every case.
* **LLM budget**: hard cap of 10 calls per case (`MAX_LLM_CALLS`), enforced in the client. Turn limits:
  plan 1, triage 2, account 3, policy 4, reply 1 (the 10-call cap still wins: if it is reached the reply falls back to a template). When an agent runs out of turns, it returns a summary
  built from the tool results it already has instead of spending another call. If the reply call
  can't run, a template reply built from the same facts is used.
  Network-level retries of a failed HTTP request (429/5xx) are not counted as separate calls.
* **One bad case never stops the batch.** Every case is wrapped, and an exception becomes
  `abstained` with the reason.
* `as_of` drives every time window. The current IST time is used only when `as_of` is missing, and
  the hub passes the case's `as_of` to any tool that accepts it if the model leaves it out.

### Fallback for small models (stated plainly)

With small local models (we tested llama3.2 3B), the account agent sometimes fails to map the complaint
to SKUs. When the model gives no usable `claimed_items`, or claims every line of a multi-line order,
the orchestrator matches product words in the message against the order's item names. A small
Hinglish lexicon covers words like tamatar, palak, ande and doodh, and phrases like "pura order" or
"one of the two trays" adjust the claim. When the model's mapping is thrown away, its quantities
are too. This only feeds the claim that `policy_agent` sends to the rules tools. It never decides
money or eligibility.

The second problem we saw with llama3.2 3B: `policy_agent` sometimes answers from the prompt alone,
with a made-up amount and no tool call. So after the policy step the orchestrator checks the case
file. If no `compute_refund_amount` result covers the claimed lines, it calls that tool itself with
the resolved claim. If a refund is due and `escalation_check` was skipped, it calls that too. Both
calls go through the same hub (retries, trace) and are preceded by a `plan` event whose revision
starts with `policy guardrail`, so they are easy to spot in a trace. The model's own numbers are
never used. [tests/test_small_model_guardrails.py](tests/test_small_model_guardrails.py) replays
this behaviour with a scripted model, and it fails if the guardrail is switched off.

## Traces

`out/traces/<case_id>.jsonl`, one line per step:

```json
{"step": 8, "agent": "account_agent", "event": "tool_call", "tool": "order_get", "args": {"order_id": "O5172"}, "status": "ok", "latency_ms": 0}
{"step": 9, "agent": "account_agent", "event": "tool_result", "tool": "order_get", "args": {"attempt": 1, "result": {"found": true, "...": "..."}}, "status": "ok", "latency_ms": 49}
```

Events: `plan`, `delegate` (orchestrator to agent with the JSON message; the agent's reply comes back as
a `delegate` from the agent), `tool_call`, `tool_result`, `final` (also holds `llm_calls`), `error`.

## Data ([data/](data/))

Generated by `python scripts/generate_data.py` with seed 58213. The script rebuilds both the DB and the docs.

| file | content |
|---|---|
| `saathi_mart.db` | 140 customers, 340 orders, 1,312 order lines, 54 refunds (1,846 rows). Statuses: delivered, delivered_late, cancelled, refunded. Gold, silver and standard tiers, some Gold memberships expired. |
| `docs/KB-001.md ... KB-034.md` | 34 help articles, 9 of them in Roman-script Hinglish: refund windows, damaged/missing/wrong items, coupons, delivery fee, Gold, escalation, slots, Pune service areas and more. |
| `cases.jsonl` | 20 eval cases with expected answers: 16 answerable, 2 unclear (needs_clarification) and 2 that cannot be answered (abstained). |

The catalogue is Pune-flavoured on purpose: Mahabaleshwar strawberries, Nagpur oranges, Solapur
pomegranates, Indrayani rice, Kolhapuri jaggery, surmai and bhakarwadi. A hand-written set of
"anchor" orders backs the eval cases. Everything else is seeded filler, so the CRM looks like a
real, messy store.

| case | what it tests | expected |
|---|---|---|
| q01 | damaged perishable inside 48 h, with a coupon | P2, Rs 198.85 |
| q02 | Hinglish, perishable at 61.75 h | P3, not eligible |
| q03 | Hinglish, damaged cooker inside 7 days, coupon | P2, Rs 2,311.58 |
| q04 | non-perishable after 9 days | P3, not eligible |
| q05 | Hinglish, whole order missing (delivery fee back) | P2, Rs 261 |
| q06 | wrong item, active Gold (instant wallet) | P2, Rs 633.67 |
| q07 | expired Gold claims an instant refund | P2, Rs 178.69 (normal timeline) |
| q08 | bulk order claim above Rs 5,000 | P1, Rs 5,832.17 |
| q09 | Hinglish, 4th refund in 30 days | P1, Rs 90 |
| q10 | 3rd refund in 30 days (no escalation), one of two trays | P2, Rs 86.46 |
| q11 | Hinglish, refund status by refund ID | P3, cites `refunds:R0752` |
| q12 | late delivery | P3, no refund |
| q13 | Hinglish, no order ID | needs_clarification |
| q14 | "one of the fruits", order has three fruits | needs_clarification |
| q15 | order ID not in the CRM | abstained |
| q16 | GST invoice question, not in the KB | abstained |
| q17 | Hinglish, 1 of 2 packets missing, coupon | P2, Rs 153.42 |
| q18 | perishable at 47 h (boundary) | P2, Rs 520 |
| q19 | two items, one out of window and one inside | P2, Rs 856.47 |
| q20 | general question with no `as_of` | P3, KB-015 |

All expected amounts were checked against `servers/rules.py` (see `tests/`).

## Layout

```
app/            run.py (CLI), config, llm client (budget), mcp_hub (stdio clients, retries),
                casefile (trace, notes, messages), agents/ (orchestrator + 3 sub-agents)
servers/        helpdesk_kb.py, crm_db.py, refund_policy.py (MCP stdio servers), rules.py, common.py
scripts/        generate_data.py, kb_articles.py
data/           saathi_mart.db, docs/, cases.jsonl
eval/           run_eval.py, results.json + out/ (Gemini run: results + traces),
                results_llama3.2-3b.json + out_llama3.2-3b/ (local llama3.2 run)
tests/          test_rules.py, test_servers.py, test_robustness.py, test_small_model_guardrails.py
```

## Known limits

* Category and clarity come from the model, so a weak model mislabels more. The money doesn't
  change, since it always comes from the rules server.
* With a small model, the claim (which lines, how many units) is the weak point; see the llama3.2
  run above. The amount is always computed by the rules server, but only for the lines that were claimed.
* The hub retries every failed tool call, including argument-validation errors (a required
  argument missing). Those will fail again the same way, so they should go straight back to the model.
* `kb_search` is BM25 with a small Hinglish lexicon, not embeddings. That's fine for 34 articles,
  but a larger KB would want a multilingual embedding model.
* Late delivery never earns a refund, because the rules in the brief don't define one. The reply
  apologises and cites the late-delivery article.
* For `refund_status`, `refund_amount_inr` is `null`: no new refund is decided. The existing refund's
  amount and date are in the reply and the citations.
