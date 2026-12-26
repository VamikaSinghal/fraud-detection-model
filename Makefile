.PHONY: setup real benchmark benchmark-smoke benchmark-data data synth splits train evaluate attack calibrate drift explain fairness conformal monitor safety-evals ablation uncertainty experiments thresholds tune validate runs ood counterfactual privacy release replay feedback poison datasheet policy stability lineage scorecard threat-model bench confidence site narrate model-card report trust serve demo docker test lint all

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
	@for f in models/best.joblib models/ensemble.joblib models/monitor_reference.json; do \
		[ -f $$f ] || { echo "missing $$f, which the image copies: run make train evaluate trust, then make monitor (see the Dockerfile header)"; exit 1; }; \
	done
	docker build -t fraud-api .
	@echo "run: docker run -p 127.0.0.1:8000:8000 -e FRAUD_API_KEY=<secret> fraud-api"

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

# the whole pipeline on the PaySim file (itself synthetic; needs ~/.kaggle/kaggle.json, or the open paysim_mirror
# copy as in proposal 4 of docs/dataset_research.md); hours, not minutes, on 6M rows. Its first step, `data`, calls
# the Kaggle CLI: with the copy extracted to config.RAW_CSV, run the steps after it. Either way it uses every row, so
# it spends the holdout (steps 355-743) that proposal 4 keeps for one evaluation of the frozen pipeline.
real: data splits tune train evaluate trust replay feedback poison
	@echo "PaySim run complete; REPORT.md, MODEL_CARD.md and THREAT_MODEL.md are regenerated"

# ---- reproduce the committed synthetic-data numbers (docs/reproducibility_audit.md) ----------------------------
# One order that regenerates every report from an empty checkout, about 20 minutes. It differs from the quick start
# in three ways, each of which changes the numbers otherwise:
# - tune runs BEFORE train (fraud-train applies models/tuned_params.json only if it exists when training starts);
# - the candidate models are named, so a machine where xgboost can load (Linux, or macOS with libomp) trains the
#   same three models as one where it cannot; without this xgboost wins validation and becomes models/best.joblib;
# - the documents are written after every study they quote (and after a first lineage pass, which they also
#   quote), so the closing strict lineage check passes.
# The steps must run one after another: they read and rewrite the same files (calibrate, conformal and ood each
# rewrite models/best.joblib), and the grouped lines below hand several goals to one sub-make, which `make -j` would
# otherwise run at the same time. GNU make before 4.4 has no per-target form of .NOTPARALLEL, so this line makes
# every target of this Makefile, and the sub-makes that re-read it, serial under -j. Added after independent
# verification of the audit; like the rest of this target it was checked by reading, not by running make.
.NOTPARALLEL:
.PHONY: reproduce
REPRODUCE_MODELS = logistic_regression random_forest hist_gradient_boosting
reproduce:
	$(MAKE) synth
	$(MAKE) splits INPUT=data/raw/synthetic.csv
	$(MAKE) tune
	$(MAKE) train TRAIN_ARGS="--models $(REPRODUCE_MODELS)"
	$(MAKE) evaluate ablation experiments
	$(MAKE) attack calibrate drift explain fairness conformal safety-evals stability uncertainty ood
	$(MAKE) counterfactual privacy replay thresholds policy scorecard confidence datasheet
	$(MAKE) release feedback poison bench
	$(MAKE) lineage model-card threat-model report site
	$(MAKE) lineage STRICT=1
