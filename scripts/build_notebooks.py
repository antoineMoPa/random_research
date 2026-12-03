"""Execute unfinished Python notebooks and publish saved outputs as static HTML."""

import argparse
import hashlib
from html import escape, unescape
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


START = "    <!-- notebooks:start -->"
END = "    <!-- notebooks:end -->"


def code_hash(notebook):
    sources = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    return hashlib.sha256(json.dumps(sources, ensure_ascii=False).encode()).hexdigest()


def needs_execution(notebook, previous_hash, force=False):
    cells = [cell for cell in notebook.cells if cell.cell_type == "code" and cell.source.strip()
             and "skip-execution" not in cell.metadata.get("tags", [])]
    return bool(cells) and (force or (previous_hash is not None and previous_hash != code_hash(notebook))
        or any(cell.execution_count is None and not cell.outputs for cell in cells)
        or any(output.output_type == "error" for cell in cells for output in cell.outputs))


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
        file.write(text)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def notebook_title(notebook, fallback):
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            for line in cell.source.splitlines():
                if line.startswith("# "):
                    return line[2:].strip()
    return fallback


def relative_url(target, directory):
    return quote(Path(os.path.relpath(target, directory)).as_posix())


def rewrite_notebook_links(html, source, output, root):
    """Keep links to existing local notebook resources valid after HTML export."""
    def replace(match):
        url = urlsplit(unescape(match.group(2)))
        if url.scheme or url.netloc or not url.path or url.path.startswith('/'):
            return match.group(0)
        target = (source.parent / unquote(url.path)).resolve()
        if not target.is_file() or not target.is_relative_to(root.resolve()):
            return match.group(0)
        destination = urlunsplit(('', '', relative_url(target, output.parent.resolve()), url.query, url.fragment))
        return f'href={match.group(1)}{escape(destination, quote=True)}{match.group(1)}'
    return re.sub(r"href=([\"'])(.*?)\1", replace, html)


def update_index(root, entries):
    index = root / "index.html"
    text = index.read_text(encoding="utf-8")
    lines = [START, '    <section aria-labelledby="notebooks-title">',
             '      <h2 id="notebooks-title">Notebooks</h2>',
             '      <p>Saved code, plots, and results. Download a notebook to run it in Jupyter.</p>',
             "      <ul>"]
    for title, source, output in sorted(entries):
        lines.append(f'        <li><a href="{relative_url(output, root)}">{escape(title)}</a>'
                     f' (<a href="{relative_url(source, root)}" download>.ipynb</a>)</li>')
    lines += ["      </ul>", "    </section>", END]
    section = "\n".join(lines)
    if START in text and END in text:
        start, end = text.index(START), text.index(END) + len(END)
        text = text[:start] + section + text[end:]
    elif START in text or END in text:
        raise ValueError("The notebook section in index.html has an incomplete marker pair.")
    else:
        anchor = '    <section aria-labelledby="graveyard-title">'
        if anchor not in text:
            raise ValueError("Cannot locate the notebook-section insertion point in index.html.")
        text = text.replace(anchor, section + "\n" + anchor, 1)
    atomic_write(index, text)


def build(root, force=False, timeout=3600):
    sources = root / "notebooks"
    destination = root / "pages/notebooks"
    state_path = destination / ".build-state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    paths = sorted(path for path in sources.rglob("*.ipynb")
                   if not any(part.startswith(".") for part in path.relative_to(sources).parts))
    if not paths:
        raise ValueError(f"No notebooks found in {sources}")
    exporter = HTMLExporter(embed_images=True, exclude_input_prompt=True, exclude_output_prompt=True)
    entries, next_state = [], {}
    for path in paths:
        original = path.read_bytes()
        notebook = nbformat.reads(original.decode("utf-8"), as_version=4)
        relative = path.relative_to(sources)
        key = relative.as_posix()
        digest = code_hash(notebook)
        if needs_execution(notebook, state.get(key), force):
            print(f"Executing: {relative}", flush=True)
            # A fresh kernel in this Python environment reconstructs all dependent state.
            NotebookClient(notebook, timeout=timeout, kernel_name="python3").execute(cwd=str(path.parent))
            if path.read_bytes() != original:
                raise RuntimeError(f"{path} changed during execution; refusing to overwrite your edits.")
            atomic_write(path, nbformat.writes(notebook))
        else:
            print(f"Using saved outputs: {relative}", flush=True)
        output = destination / relative.with_suffix(".html")
        title = notebook_title(notebook, path.stem)
        html, _resources = exporter.from_notebook_node(notebook,
            resources={"metadata": {"name": path.stem, "path": str(path.parent)}})
        html = rewrite_notebook_links(html, path, output, root)
        navigation = (f'<nav aria-label="Research navigation" style="padding:16px 24px;font:14px system-ui;line-height:1.6">'
                      f'<a href="{relative_url(root / "index.html", output.parent)}">Research home</a> · '
                      f'<a href="{relative_url(path, output.parent)}" download>Download notebook</a>'
                      ' · Static export of saved results</nav>')
        html = re.sub(r"(<body\b[^>]*>)", lambda match: match.group(1) + navigation, html, count=1)
        atomic_write(output, html)
        next_state[key] = digest
        # Keep successful work cached even if a later notebook fails.
        state[key] = digest
        atomic_write(state_path, json.dumps(state, indent=2) + "\n")
        entries.append((title, path, output))
        print(f"Exported: {output.relative_to(root)}", flush=True)
    update_index(root, entries)
    atomic_write(state_path, json.dumps(next_state, indent=2) + "\n")
    print(f"Built {len(entries)} notebook page(s); updated index.html.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--force", action="store_true", help="Execute every notebook, including completed ones.")
    parser.add_argument("--timeout", type=int, default=3600, help="Execution timeout per cell, in seconds.")
    args = parser.parse_args()
    build(args.root.resolve(), args.force, args.timeout)


if __name__ == "__main__":
    main()
