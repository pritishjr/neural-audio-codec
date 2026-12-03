.PHONY: lint test test-runtime train export

lint:
	uv run ruff check src runtime scripts tests app.py
	uv run mypy src runtime scripts app.py

test:
	uv run pytest

test-runtime:
	uv run pytest tests/unit/test_runtime_isolation.py tests/unit/test_packetizer.py tests/network/

train:
	uv run python scripts/train.py $(ARGS)

export:
	uv run python scripts/export.py $(ARGS)
