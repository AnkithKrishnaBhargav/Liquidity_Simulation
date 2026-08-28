# Task runner for liquidity-sim.
# Targets: setup, test, run-demo, dashboard
# Requires GNU Make. On Windows without Make, run the equivalent commands
# from README.md (venv python -m pip / pytest / scripts / streamlit).

.DEFAULT_GOAL := help

ifeq ($(OS),Windows_NT)
  PY      := python
  VENV_PY := .venv/Scripts/python.exe
else
  PY      := python3
  VENV_PY := .venv/bin/python
endif

.PHONY: help setup test run-demo dashboard

help:
	@echo "make setup      create .venv and install requirements.txt"
	@echo "make test       run the full pytest suite (tests/)"
	@echo "make run-demo   CLI sim: config/default_scenario.yaml -> data/runs/demo"
	@echo "make dashboard  launch Streamlit (src/dashboard/app.py)"

setup:
	$(PY) -m venv .venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -r requirements.txt
	$(VENV_PY) -c "import torch, gymnasium, stable_baselines3, ray; print('cuda:', torch.cuda.is_available())"

test:
	$(VENV_PY) -m pytest tests/ -q

run-demo:
	$(VENV_PY) scripts/run_simulation.py --config config/default_scenario.yaml --run-id demo

dashboard:
	$(VENV_PY) -m streamlit run src/dashboard/app.py
