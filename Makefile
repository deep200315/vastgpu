.PHONY: install check format format-check lint typecheck test test-live test-counts coverage secrets

install:
	uv sync --python 3.12

# Everything ENGINEERING.md section 12 asks for; must pass from a fresh clone in a clean shell.
check: format-check lint typecheck coverage secrets

format:
	uv run ruff format .

format-check:
	uv run ruff format --check .

lint:
	uv run ruff check .

typecheck:
	uv run mypy

# unit, integration, e2e and contract tests against the fake vastai and ssh; never the network.
test:
	uv run pytest -q

# The owner only: read-only calls to the real vast.ai with the owner's own login (free).
test-live:
	uv run pytest -q -m live --live

test-counts:
	@for m in unit integration e2e live contract; do \
		printf '%-12s %s\n' "$$m" "$$(uv run pytest -q --co -m $$m --live 2>/dev/null | tail -1)"; \
	done

# The tests with branch coverage of src/vastgpu/core; fails under 80% (pyproject.toml).
coverage:
	uv run pytest -q --cov --cov-report=term

# No secret in any tracked file; reviewed exceptions live in .secrets.baseline.
secrets:
	git ls-files -z | xargs -0 uv run detect-secrets-hook --baseline .secrets.baseline
