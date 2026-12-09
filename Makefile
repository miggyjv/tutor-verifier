# Everything runs from a terminal with OPENROUTER_API_KEY in .env (cp .env.example .env).
# Long jobs write to logs/; run them in the background with   nohup make experiments &   or inside tmux.
SHELL := /bin/bash
PY ?= .venv/bin/python
# pipefail: a failing command fails the target even when its output goes through tee
LOG = set -o pipefail && mkdir -p logs && $(PY) -u

.PHONY: setup test demo data data-hard preflight plan experiments hard-plan hard fermat-data fermat-plan fermat-dev fermat-test fermat-report ablation rewrites report pointing train-fidelity serve docker

setup:                       ## virtualenv with everything needed to run, train and test
	python3 -m venv .venv
	.venv/bin/pip install -q -e ".[deploy,data,experiments,dev]"
	@test -f .env || (cp .env.example .env && echo "Created .env: add your OPENROUTER_API_KEY")

test:                        ## offline tests, no key needed
	$(PY) -m pytest -q

demo:                        ## one offline tutor turn
	$(PY) -m controller.cli demo

data:                        ## public datasets into data/raw/
	$(LOG) -m data.download 2>&1 | tee logs/data.log

data-hard:                   ## hard mode: ProcessBench MATH / OlympiadBench / Omni-MATH and their answer keys
	.venv/bin/pip install -q "math-verify[antlr4_13_2]"
	$(LOG) -m data.download hard 2>&1 | tee logs/data_hard.log
	$(PY) -m data.hard

hard-plan:                   ## hard mode: what will run and its cost; spends nothing
	$(PY) -m experiments.run_hard --plan

hard:                        ## hard mode: pipeline, 27B and Opus on competition problems; resumable
	$(LOG) -m experiments.run_hard 2>&1 | tee logs/hard.log

fermat-data:                 ## FERMAT (handwritten): download and audit; free
	.venv/bin/pip install -q "datasets>=2.19" pillow
	$(LOG) -m data.fermat download 2>&1 | tee logs/fermat_data.log
	$(PY) -m data.fermat audit | tee -a logs/fermat_data.log

fermat-plan:                 ## FERMAT: cost of every phase; spends nothing
	$(PY) -m experiments.fermat plan

fermat-dev:                  ## FERMAT: reading, rewrites, fidelity labels + retraining, every config on dev, choices frozen
	$(LOG) -m experiments.fermat dev 2>&1 | tee logs/fermat_dev.log

fermat-test:                 ## FERMAT: the frozen plan on the test split, once; then the report
	$(LOG) -m experiments.fermat test 2>&1 | tee logs/fermat_test.log

fermat-report:               ## FERMAT: rebuild the report from what has run
	$(PY) -m experiments.fermat score

pointing:                    ## free: how long the pointed spans are and how much lies inside the labelled step
	$(PY) -m experiments.pointing

preflight:                   ## ~$0.05: data sizes, model ids, the key, the bundle, two real turns
	$(LOG) -m experiments.preflight 2>&1 | tee logs/preflight.log

plan:                        ## estimated cost of the full suite; spends nothing
	$(PY) -m experiments.run_all --plan

experiments: preflight       ## the full suite under TV_BUDGET_USD (default $20); resumable
	$(LOG) -m experiments.run_all 2>&1 | tee logs/experiments.log

ablation:                    ## one split: make ablation SPLIT=pb_held [CONFIGS=single_opus]
	$(LOG) -m experiments.ablation run --split $(or $(SPLIT),test) $(if $(CONFIGS),--configs $(CONFIGS)) 2>&1 | tee -a logs/ablation.log
	$(PY) -m experiments.ablation score --split $(or $(SPLIT),test)

rewrites:                    ## one source: make rewrites SOURCE=annotation
	$(LOG) -m experiments.rewrites run --source $(or $(SOURCE),injected) 2>&1 | tee -a logs/rewrites.log
	$(PY) -m experiments.rewrites score --source $(or $(SOURCE),injected)

report:                      ## rebuild the summary tables from scored runs
	$(PY) -m experiments.ablation report
	$(PY) -m experiments.rewrites report

train-fidelity:              ## retrain the fidelity bundle on CPU and install it (needs data/fidelity/raw)
	$(LOG) -m fidelity_verifier.train.run --no-nli --install 2>&1 | tee logs/train_fidelity.log

serve:                       ## the HTTP API on :8000
	$(PY) -m controller.cli serve

docker:                      ## build and run the API container
	docker compose -f deployment/docker-compose.yml up --build
