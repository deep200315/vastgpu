.PHONY: install lint typecheck test

install:
	uv sync --python 3.12

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest -q
