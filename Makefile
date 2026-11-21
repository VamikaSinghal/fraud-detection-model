.PHONY: setup data synth splits train evaluate attack calibrate drift explain fairness narrate model-card trust serve test lint all

setup:
	uv venv --python 3.11
	uv pip install -e ".[dev,serve,llm]"

data:
	kaggle datasets download -d ealaxi/paysim1 -p data/raw --unzip

synth:
	uv run python -m fraud_detection.synth --rows 300000

splits:
	uv run python -m fraud_detection.data $(if $(INPUT),--input $(INPUT),)

train:
	uv run fraud-train $(TRAIN_ARGS)

evaluate:
	uv run fraud-evaluate

# ---- trustworthy-ML layer -------------------------------------------------
attack:
	uv run fraud-attack --harden

calibrate:
	uv run fraud-calibrate

drift:
	uv run fraud-drift

explain:
	uv run fraud-explain --global

fairness:
	uv run fraud-fairness

narrate:
	uv run fraud-narrate $(INPUT) --out reports/case_notes.json $(if $(LLM),--llm,)

model-card:
	uv run fraud-model-card

trust: attack calibrate drift explain fairness model-card

serve:
	uv run uvicorn fraud_detection.api:app --reload --port 8000

test:
	uv run pytest -q

lint:
	uv run ruff check src tests

all: splits train evaluate trust
