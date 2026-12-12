# Hinglish support GenAI - home assignment

Rahul Panwar. All companies and data here are made up.

| folder | what | start here |
|---|---|---|
| [section_a/](section_a/) | Saathi Mart support desk: an orchestrator with 3 sub-agents (triage, account, policy) and 3 MCP stdio servers I built (helpdesk_kb, crm_db, refund_policy), SQLite + Markdown data, 20 labelled eval cases, traces | [section_a/README.md](section_a/README.md) |
| [section_b/](section_b/) | Hinglish order-complaint extraction: synthetic dataset (train/val/test), LoRA fine-tune of Qwen3-1.7B on a T4, `predict.py`, evaluation, `scratch.py` (masked SDPA from scratch), `answers.md` | [section_b/README.md](section_b/README.md) |

Section C (system design for Brahmaputra Logistics) is submitted separately as a Word file.

Quick start:

```bash
# Section A
cd section_a && pip install -r requirements.txt && cp .env.example .env   # set LLM_* in .env
python -m app.run --input data/cases.jsonl --output out/
make eval        # writes eval/results.json
make test

# Section B
cd section_b && pip install -r requirements.txt
python predict.py --model-dir <hf-repo-or-folder> --input data/test.jsonl --output preds.jsonl
python evaluate.py --gold data/test.jsonl --pred preds.jsonl
pytest -q tests/
```

Both sections use Python 3.11 with exact versions pinned in each `requirements.txt`. Model weights are
on Hugging Face, not in this repository.
