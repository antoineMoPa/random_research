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

## Model viewer weights

Install Git LFS, then run these commands in the repository to download the
viewer weights. Run `git lfs install` before adding new viewer exports so the
push hook uploads the weight objects.

```sh
git lfs install
git lfs pull
```

For the first LFS deployment, set **Settings → Pages → Build and deployment →
Source** to **GitHub Actions** before pushing the migration to `main`. The
**Deploy GitHub Pages** workflow downloads the weights and includes the full
binaries in the site artifact. You can also run the workflow manually from
`main`.
