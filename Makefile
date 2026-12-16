.PHONY: install test cov lint fix

install:        ## core + deep learning + figure dependencies
	uv sync --all-extras

test:           ## unit tests (fast, no patient data)
	uv run pytest -m "not slow"

cov:            ## tests + coverage report in htmlcov/index.html
	uv run pytest -m "not slow" --cov --cov-report=term-missing --cov-report=html

lint:           ## ruff lint
	uv run ruff check .

fix:            ## let ruff fix what it can
	uv run ruff check --fix .
