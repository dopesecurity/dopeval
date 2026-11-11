#------ Main Targets ------#

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@echo "Available targets:"
	@awk 'BEGIN {FS = ":.*?## "}; \
	       /^[a-zA-Z_-]+:.*?## / {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

.PHONY: install
install: ## Install runtime and dev dependencies from the lockfile
	@uv sync --locked --group dev

.PHONY: format
format: ## Apply safe Ruff fixes, then format the code
	@uv run ruff check --fix .
	@uv run ruff format .

.PHONY: format-check
format-check: ## Check Ruff formatting without modifying files
	@uv run ruff format --check .

.PHONY: lint
lint: ## Run Ruff lint checks without modifying files
	@uv run ruff check .

.PHONY: typecheck
typecheck: ## Run strict mypy checks
	@uv run mypy src/dopeval

.PHONY: unit-tests
unit-tests: ## Run all tests
	@uv run pytest -q

.PHONY: build
build: ## Build the wheel and source distribution
	@uv build --clear

.PHONY: package-smoke
package-smoke: build ## Install the wheel in isolation and run the offline example
	@set -eu; \
	tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT INT TERM; \
	set -- dist/*.whl; \
	test "$$#" -eq 1; \
	wheel=$$(cd "$$(dirname "$$1")" && pwd)/$$(basename "$$1"); \
	cp -R example "$$tmp/example"; \
	uv venv --python "$$(uv run python -c 'import sys; print(sys.executable)')" "$$tmp/.venv" >/dev/null; \
	uv pip install --python "$$tmp/.venv/bin/python" "$$wheel" >/dev/null; \
	cd "$$tmp"; \
	PYTHONPATH= "$$tmp/.venv/bin/dopeval" example inspect --tests; \
	PYTHONPATH= "$$tmp/.venv/bin/python" -m dopeval example eval

.PHONY: check
check: format-check lint typecheck unit-tests package-smoke ## Run all non-mutating verification checks

.PHONY: clean
clean: ## Delete environments, caches, and build artifacts
	rm -rf .venv build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name "__pycache__" -exec rm -rf {} + > /dev/null 2>&1 || true
