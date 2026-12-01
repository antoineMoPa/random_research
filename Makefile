PYTHON ?= .venv/bin/python
WEB_PORT ?= 8000
NOTEBOOK_PORT ?= 8888
NOTEBOOK_ARGS ?=

.PHONY: serve notebooks
serve:
	@$(PYTHON) scripts/serve.py --web-port $(WEB_PORT) --notebook-port $(NOTEBOOK_PORT)

notebooks:
	@$(PYTHON) scripts/build_notebooks.py $(NOTEBOOK_ARGS)
