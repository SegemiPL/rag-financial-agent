.PHONY: sync test lint check qdrant-up qdrant-down setup-qdrant validate-5090 score-5090

sync:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check .

check:
	bash scripts/check_services.sh

qdrant-up:
	docker compose up -d qdrant

qdrant-down:
	docker compose down

setup-qdrant:
	uv run python scripts/qdrant_setup.py

validate-5090:
	uv run python scripts/validate_5090.py run

score-5090:
	uv run python scripts/score_5090.py
