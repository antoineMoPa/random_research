# Random research

[Research pages](index.html) · [Notebook experiments](experiments/index.html)

Use Python 3.13:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-repro.txt
make serve
```

Open the localhost URLs printed by the server. Jupyter needs no token; both servers bind to `127.0.0.1`.

Refresh the experiment catalog without running notebooks:

```sh
.venv/bin/python scripts/build_notebooks.py --catalog-only
```


