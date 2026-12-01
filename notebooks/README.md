# Notebook publishing

For a fresh checkout, create the Python environment and install both notebooks’ dependencies:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r notebooks/requirements-neural-sdf-multi-object.txt
```

Run `make notebooks` from the repository root to execute unfinished notebooks, export HTML to `pages/notebooks/`, and refresh the website’s Notebooks section. Checkpoint directories are excluded.

A notebook is unfinished if a nonempty code cell has neither an execution count nor outputs, or has a saved error. If execution is needed, the whole notebook runs in a fresh kernel using the Makefile’s Python environment, with the notebook folder as its working directory. Successful execution saves its outputs back into the `.ipynb`; execution failures leave that file and its previous HTML intact.

Existing saved results are trusted on the first build. The generated `.build-state.json` then tracks code hashes so later code edits trigger recomputation. Saved outputs are always re-exported, including results from interactive Jupyter sessions.

To rerun all notebooks explicitly:

```sh
make notebooks NOTEBOOK_ARGS=--force
```

HTML exports contain embedded figures, research-home links, and notebook downloads. They are ready for the repository’s GitHub Pages workflow. Run `make serve` to preview them locally; publishing does not provide a live Python kernel.

