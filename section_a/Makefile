PYTHON ?= python

.PHONY: install data run eval score test clean

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) scripts/generate_data.py

run:
	$(PYTHON) -m app.run --input data/cases.jsonl --output out/

eval:
	$(PYTHON) -m eval.run_eval --cases data/cases.jsonl --out eval/out --results eval/results.json

score:
	$(PYTHON) -m eval.run_eval --score-only --cases data/cases.jsonl --out eval/out --results eval/results.json

test:
	$(PYTHON) -m pytest -q

clean:
	rm -rf out .pytest_cache
