.PHONY: setup data train evaluate predict test lint all

setup:
	uv venv --python 3.11
	uv pip install -e ".[dev]"

data:
	kaggle datasets download -d ealaxi/paysim1 -p data/raw --unzip

train:
	uv run fraud-train

evaluate:
	uv run fraud-evaluate

test:
	uv run pytest

lint:
	uv run ruff check src tests

all: train evaluate
