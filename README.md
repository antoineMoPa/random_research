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

Experiment 30 has a [browser model executor](radiance-fields-experiments/executor-30/index.html). Serve the repository over HTTP (for example with `make serve`), enter a description, and drag the resulting radiance field to rotate it. The first run downloads the MiniLM text encoder from Hugging Face and loads approximately 30 MB of experiment weights; WebGL 2 is required. To regenerate the browser weights from the local experiment 30 checkpoint, run `.venv/bin/python radiance-fields-experiments/executor-30/export.py`.
