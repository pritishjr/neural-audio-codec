.PHONY: lint test train export

lint:
	uv run ruff check src runtime scripts tests
	uv run mypy src runtime scripts

test:
	uv run pytest

train:
	uv run python scripts/train.py $(ARGS)

export:
	uv run python scripts/export.py $(ARGS)
