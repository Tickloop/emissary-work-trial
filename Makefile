.PHONY: run test

run:
	- docker compose up -d 
	- sleep 5
	- uv run python main.py

test:
	uv run pytest tests/ -v

check:
	- uv run ruff check migrations/
	- uv run ruff check src/core 
	- uv run ruff check src/models 
	- uv run ruff check src/repositories 
	- uv run ruff check src/routes 
	- uv run ruff check src/schemas