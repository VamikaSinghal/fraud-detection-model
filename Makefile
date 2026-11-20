.PHONY: setup data synth splits train evaluate test lint all

setup:
	uv venv --python 3.11
	uv pip install -e ".[dev]"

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

test:
	uv run pytest

lint:
	uv run ruff check src tests

all: splits train evaluate
