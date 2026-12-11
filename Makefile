JC_VENV ?= $(HOME)/.venvs/john-connor
PYTHON ?= $(JC_VENV)/bin/python

.PHONY: setup verify test factory lint format typecheck sast

setup: ## Create the offline environment from the local cache only
	./scripts/bootstrap_offline.sh

verify: ## Run the complete verification gate
	./scripts/verify.sh

test:
	$(PYTHON) -m pytest -q

factory:
	$(PYTHON) -m pytest -q tests/factory tests/offline

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format .

typecheck:
	$(PYTHON) -m mypy src

sast:
	$(PYTHON) -m bandit -q -r src
