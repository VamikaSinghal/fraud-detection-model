.PHONY: setup real benchmark benchmark-smoke defense defense-smoke opsim opsim-smoke redteam redteam-smoke benchmark-data data synth splits train evaluate attack calibrate drift explain fairness conformal monitor safety-evals ablation uncertainty experiments thresholds tune validate runs ood counterfactual privacy release replay feedback poison datasheet policy stability lineage scorecard threat-model bench confidence site narrate model-card report trust serve demo docker test lint all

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

conformal:
	uv run fraud-conformal

monitor:
	uv run fraud-monitor --reference $(BATCH)

safety-evals:
	uv run fraud-safety-evals

ablation:
	uv run fraud-ablation

uncertainty:
	uv run fraud-uncertainty

ood:
	uv run fraud-ood

counterfactual:
	uv run fraud-counterfactual

privacy:
	uv run fraud-privacy $(PRIVACY_ARGS)

feedback:
	uv run fraud-feedback $(FEEDBACK_ARGS)

poison:
	uv run fraud-poison $(POISON_ARGS)

replay:
	uv run fraud-replay

release:
	uv run fraud-release $(or $(CHALLENGER),models/hardened.joblib) $(if $(PROMOTE),--promote,)

experiments:
	uv run fraud-experiments

tune:
	uv run fraud-tune $(TUNE_ARGS)

stability:
	uv run fraud-stability

policy:
	uv run fraud-policy

thresholds:
	uv run fraud-thresholds

validate:
	uv run fraud-validate $(INPUT) --require-label

runs:
	uv run fraud-runs

narrate:
	uv run fraud-narrate $(INPUT) --out reports/case_notes.json $(if $(LLM),--llm,)

datasheet:
	uv run fraud-datasheet

confidence:
	uv run fraud-confidence $(CONFIDENCE_ARGS)

scorecard:
	uv run fraud-scorecard

lineage:
	uv run fraud-lineage $(if $(STRICT),--strict,)

threat-model:
	uv run fraud-threat-model

bench:
	uv run fraud-bench

model-card:
	uv run fraud-model-card

report:
	uv run fraud-report

site:
	uv run fraud-site
	@echo "open site/index.html"

trust: attack calibrate drift explain fairness conformal safety-evals stability uncertainty ood counterfactual privacy replay thresholds policy scorecard confidence datasheet lineage model-card threat-model report site

serve:
	uv run uvicorn fraud_detection.api:app --reload --port 8000

demo:
	uv run streamlit run src/fraud_detection/dashboard.py

docker:
	docker build -t fraud-api .
	@echo "run: docker run -p 8000:8000 fraud-api"

test:
	uv run pytest -q

lint:
	uv run ruff check src tests

all: splits train evaluate trust

# ---- multi-dataset benchmark (docs/dataset_provenance.md) --------------------
benchmark-data:
	uv run fraud-benchmark download

benchmark: benchmark-data
	uv run fraud-benchmark run benchmarks/configs/benchmark.toml

benchmark-smoke:
	uv run fraud-benchmark run benchmarks/configs/smoke.toml

# ---- unified defense evaluation (docs/defense_comparison.md) ------------------------------
# baf_base has seeds 0-7 only (disjoint blocks), so its confirmation stops at seeds 3 and 4; the sweep leaves out
# ulb_creditcard, where no deferral defense ever acts, and the rounds experiment skips attack-inert data.
defense: benchmark-data
	uv run fraud-defense run defenses/configs/defense.toml --phase screen
	uv run fraud-defense run defenses/configs/defense.toml --phase confirm --only handbook_sim synthetic_paysim ulb_creditcard
	uv run fraud-defense run defenses/configs/defense.toml --phase confirm --only baf_base --seeds 3 4
	uv run fraud-defense sweep defenses/configs/defense.toml --only baf_base handbook_sim synthetic_paysim
	uv run fraud-defense rounds defenses/configs/defense.toml --only baf_base --seeds 3 4 5 6 7
	uv run fraud-defense rounds defenses/configs/defense.toml --only handbook_sim synthetic_paysim
	uv run fraud-defense report defense-v2

defense-smoke:
	uv run fraud-defense run defenses/configs/smoke.toml
	uv run fraud-defense report defense-smoke --docs defenses/results/defense-smoke

# ---- operations simulator (docs/operations_simulation.md); needs the saved bundles (train calibrate conformal ood uncertainty)
opsim:
	uv run fraud-opsim run --config opsim/configs/full.toml --workers 3
	uv run fraud-opsim report --config opsim/configs/full.toml

opsim-smoke:
	uv run fraud-opsim run --config opsim/configs/smoke.toml
	uv run fraud-opsim report --config opsim/configs/smoke.toml

# ---- red-team study (docs/red_team_report.md); needs the saved bundles (train calibrate ood, attack --harden)
redteam:
	uv run fraud-redteam run --config redteam/configs/redteam.toml
	uv run fraud-redteam report --name redteam-v2

redteam-smoke:
	uv run fraud-redteam run --config redteam/configs/smoke.toml

# the whole pipeline on the real PaySim file (needs ~/.kaggle/kaggle.json); hours, not minutes, on 6M rows
real: data splits train tune evaluate trust replay feedback poison
	@echo "real-data run complete; REPORT.md, MODEL_CARD.md and THREAT_MODEL.md are regenerated"
