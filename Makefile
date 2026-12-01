PYTHON ?= .venv/bin/python
WEB_PORT ?= 8000
NOTEBOOK_PORT ?= 8888

.PHONY: serve
serve:
	@$(PYTHON) scripts/serve.py --web-port $(WEB_PORT) --notebook-port $(NOTEBOOK_PORT)
