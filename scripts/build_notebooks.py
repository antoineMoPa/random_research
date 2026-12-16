"""Execute unfinished Python notebooks and publish saved outputs as static HTML."""

import argparse
import base64
import hashlib
from html import escape, unescape
from io import BytesIO
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from PIL import Image, features


START = "    <!-- notebooks:start -->"
END = "    <!-- notebooks:end -->"
EMBEDDED_PNG = re.compile(
    r"""(<img\b[^>]*?\s+src=["'])data:image/png;base64,([A-Za-z0-9+/=\s]+)(?=["'])""",
    re.IGNORECASE,
)


def compress_embedded_pngs(html):
    """Use lossless WebP for figures when it reduces the HTML size."""
    if not features.check("webp"):
        return html

    def replace(match):
        with Image.open(BytesIO(base64.b64decode(match[2]))) as png:
            if (png.mode not in ("RGB", "RGBA") or png.info.get("icc_profile")
                    or getattr(png, "is_animated", False) or max(png.size) > 16383):
                return match[0]
            encoded = BytesIO()
            png.save(encoded, format="WEBP", lossless=True, exact=True)
        uri = "data:image/webp;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")
        replacement = match[1] + uri
        return replacement if len(replacement) < len(match[0]) else match[0]

    return EMBEDDED_PNG.sub(replace, html)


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
        attribute, delimiter, value = match.groups()
        url = urlsplit(unescape(value))
        if url.scheme or url.netloc or not url.path or url.path.startswith('/'):
            return match.group(0)
        target = (source.parent / unquote(url.path)).resolve()
        if not target.is_file() or not target.is_relative_to(root.resolve()):
            return match.group(0)
        destination = urlunsplit(('', '', relative_url(target, output.parent.resolve()), url.query, url.fragment))
        return f'{attribute}={delimiter}{escape(destination, quote=True)}{delimiter}'
    html = re.sub(r"(href)=([\"'])(.*?)\2", replace, html)
    return re.sub(r"<img\b[^>]*>", lambda tag: re.sub(
        r"(src)=([\"'])(.*?)\2", replace, tag.group()), html)


def entry_order(entry):
    title, source, _output = entry
    if source.parent.name == 'radiance-fields-experiments' and source.stem.isdecimal():
        return (1, int(source.stem), title)
    return (0, title, source.as_posix())


def notebook_targets(root):
    """Numbered experiments keep every generated file under their data/ folder."""
    sources = root / 'notebooks'
    targets = []
    for path in sorted(sources.rglob('*.ipynb')):
        relative = path.relative_to(sources)
        if any(part.startswith('.') for part in relative.parts):
            continue
        targets.append((path, root/'pages/notebooks'/relative.with_suffix('.html'),
                        root/'pages/notebooks/.build-state.json', relative.as_posix()))
    experiments = root / 'radiance-fields-experiments'
    numbered = list(experiments.glob('*.ipynb'))
    if any(not path.stem.isdecimal() or int(path.stem)<1 for path in numbered):
        raise ValueError('Radiance experiments must use positive numbered notebook filenames')
    for path in sorted(numbered, key=lambda item:int(item.stem)):
        targets.append((path, experiments/'data'/str(int(path.stem))/'index.html',
                        experiments/'data/build-state.json', path.name))
    return targets


def report_index(folder, filename, title):
    """Include saved reports even when the numbered notebook has been retired."""
    data = folder / 'data'
    reports = sorted((page for page in data.glob(f'*/{filename}') if page.parent.name.isdecimal()),
                     key=lambda page: int(page.parent.name), reverse=True)
    if not reports:
        return None
    index = data / 'index.html'
    lines = ['<!doctype html><html lang="en"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             f'<title>{title}</title>',
             '<style>body{background:#f1f1f1}main{max-width:1024px;margin:auto}</style>',
             '<main><a href="../../index.html">Research home</a>',
             f'<h1>{title}</h1>', '<ul>']
    for page in reports:
        number = int(page.parent.name)
        links = [f'<a href="{relative_url(page, data)}">Experiment {number}</a>']
        for suffix, label in [('py', 'Python script'), ('ipynb', 'Notebook')]:
            source = folder / f'{number:06}.{suffix}'
            if source.is_file():
                links.append(f'<a href="{relative_url(source, data)}">{label}</a>')
        lines.append('  <li>' + ' · '.join(links) + '</li>')
    atomic_write(index, '\n'.join([*lines, '</ul></main></html>', '']))
    return index


def update_index(root, entries):
    catalog = root / 'experiments/index.html'
    radiance = root / 'radiance-fields-experiments'
    viewer = radiance / 'model-viewer/index.html'
    viewer_available = viewer.is_file()
    studies = []
    for label, folder in [('Object count 1', 'object-sweep'), ('Object count 2', 'object-sweep-2'),
                          ('Object count 3', 'object-sweep-3'), ('Learning rates and steps', 'training-sweep'),
                          ('90.9M hyperparameter sweep', 'sweep-111'),
                          ('Model sizes', 'sweep')]:
        page = radiance / 'data' / folder / 'index.html'
        if page.is_file():
            studies.append((label, page))

    def study_links(directory):
        return ' · '.join(f'<a href="{relative_url(page, directory)}">{label}</a>' for label, page in studies)

    collections = [('3D latent experiments', root / '3d-latents-experiments/index.html')]
    for folder, filename, title in [
        ('radiance-fields-experiments', 'index.html', 'Radiance field experiments'),
        ('image-radiance-fields-experiments', 'standard_report_format.html', 'Image-to-radiance-field experiments'),
    ]:
        collections.append((title, report_index(root / folder, filename, title)))
    collections = [(title, path) for title, path in collections if path and path.is_file()]
    sdf = [entry for entry in entries if entry[1].stem.startswith('neural-sdf')]
    hover = root / 'pages/3d_games_and_rendering_research/neural-sdf.html'
    lines = ['<!doctype html>', '<html lang="en">', '<head>',
             '  <meta charset="utf-8">', '  <meta name="viewport" content="width=device-width, initial-scale=1">',
             '  <title>3D object autoencoders · Random research</title>',
             '  <style>body{color-scheme:light dark;font:1rem/1.55 system-ui,sans-serif;max-width:64rem;margin:3rem auto;padding:0 1rem}h1{line-height:1.2}li{margin:.6rem 0}small{opacity:.75}</style>',
             '</head>', '<body><main>', '  <nav><a href="../index.html">Research home</a></nav>',
             '  <h1>3D object autoencoders</h1>',
             '  <p>Open saved results or download a notebook to run locally. Numbered versions are listed in order.</p>']
    for title, path in collections:
        lines.append(f'  <p><a href="{relative_url(path, catalog.parent)}">{title}</a></p>')
    groups = [('Radiance fields', True), ('Neural SDF', False), ('Other notebooks', False)]
    legacy_titles = {'neural-radiance-cycle.ipynb': 'Radiance cycle · original three-object baseline'}
    for heading, numbered in groups:
        group = [entry for entry in sorted(entries, key=entry_order)
                 if (entry[1].parent.name == 'radiance-fields-experiments') == numbered
                 and (entry in sdf) == (heading == 'Neural SDF')]
        if not group:
            continue
        anchor = ' id="neural-sdf"' if heading == 'Neural SDF' else ''
        lines.append(f'  <section{anchor}><h2>{heading}</h2>')
        if heading == 'Neural SDF' and hover.is_file():
            lines.append(f'    <p><a href="{relative_url(hover, catalog.parent)}">Neural SDF for the hover van</a></p>')
        if numbered:
            if viewer_available:
                lines.append(f'    <p><a href="{relative_url(viewer, catalog.parent)}">Open the radiance model viewer</a></p>')
            if studies:
                lines.append('    <p>' + study_links(catalog.parent) + '</p>')
        lines.append('    <ul>')
        for title, source, output in group:
            title = legacy_titles.get(source.name, title)
            result_target = output if output.exists() else source
            pending = '' if output.exists() else ' · results pending'
            lines.append(f'      <li><a href="{relative_url(result_target,catalog.parent)}">{escape(title)}</a>{pending} '
                         f'<small>(<a href="{relative_url(source,catalog.parent)}" download>notebook</a>)</small></li>')
        if numbered:
            for script in sorted(radiance.glob('[0-9]*.py')):
                if not script.stem.isdecimal():
                    continue
                number = int(script.stem)
                report = script.parent / 'data' / str(number) / 'index.html'
                if report.is_file():
                    title = f'Experiment {number}'
                    if 101 <= number <= 111:
                        count = 8192 if number >= 105 else 4096
                        title += f' · {count:,} objects · 1,024-value radiance latent'
                        title += {101: ' · 12 passes', 102: ' · 9 passes',
                                  103: ' · 92 MB · 9 passes', 104: ' · 92 MB · 25% more steps',
                                  105: ' · 92 MB · 7,759 field steps',
                                  106: ' · 92 MB · 1.10× base learning rates',
                                  107: ' · 92 MB · 1.21× base learning rates',
                                  108: ' · 92 MB · 1.331× base learning rates',
                                  109: ' · 92 MB · 106 rates, 50% more steps',
                                  110: ' · 1.5× model size',
                                  111: ' · 2× model size'}[number]
                    lines.append(f'      <li><a href="{relative_url(report, catalog.parent)}">{title}</a>'
                                 f' · <a href="{relative_url(script, catalog.parent)}">Python script</a></li>')
        lines += ['    </ul>', '  </section>']
    archive = root/'pages/graveyard/neural-radiance-cycle.html'
    if archive.exists():
        lines += ['  <section><h2>Archived notebook</h2>',
                  f'    <p><a href="{relative_url(archive,catalog.parent)}">Six-object radiance cycle</a> · <a href="{relative_url(root/"graveyard/radiance-cycle-six-objects/neural-radiance-cycle.ipynb",catalog.parent)}" download>notebook</a></p>', '  </section>']
    options = root/'pages/experiments/baseline-options.html'
    if options.exists():lines.append(f'  <p><a href="{relative_url(options,catalog.parent)}">Archived baseline options</a></p>')
    lines += ['</main></body>', '</html>']
    atomic_write(catalog,'\n'.join(lines)+'\n')

    index = root / 'index.html'
    text = index.read_text(encoding='utf-8')
    section_lines = [START, '    <section aria-labelledby="notebooks-title">',
                     '      <h2 id="notebooks-title">3D object autoencoders</h2>', '      <ul>']
    links = [(title, relative_url(path, root)) for title, path in collections]
    if sdf:
        links.append(('Neural signed distance fields (SDF)', 'experiments/index.html#neural-sdf'))
    links.append(('All experiments and saved results', 'experiments/index.html'))
    if viewer_available:
        links.append(('Radiance model viewer', relative_url(viewer, root)))
    for title, href in links:
        section_lines.append(f'        <li><a href="{href}">{title}</a></li>')
    if studies:
        section_lines.append(f'        <li>Radiance field studies · {study_links(root)}</li>')
    section_lines.append('      </ul>')
    section = '\n'.join([*section_lines, '    </section>', END])
    if START in text and END in text:
        start, end = text.index(START), text.index(END) + len(END)
        text = text[:start] + section + text[end:]
    elif START in text or END in text:
        raise ValueError('The notebook section in index.html has an incomplete marker pair.')
    else:
        anchor = '    <section aria-labelledby="graveyard-title">'
        if anchor not in text:
            raise ValueError('Cannot locate the notebook-section insertion point in index.html.')
        text = text.replace(anchor,section+'\n'+anchor,1)
    atomic_write(index,text)


def notebook_navigation(root, path, output):
    return (f'<nav aria-label="Research navigation" style="padding:16px 24px;font:14px system-ui;line-height:1.6">'
            f'<a href="{relative_url(root / "index.html", output.parent)}">Research home</a> · '
            f'<a href="{relative_url(root / "experiments/index.html", output.parent)}">All experiments</a> · '
            f'<a href="{relative_url(path, output.parent)}" download>Download notebook</a>'
            ' · Static export of saved results</nav>')


def refresh_catalog(root):
    """Refresh navigation from saved files without executing or changing notebooks."""
    entries = []
    for source, output, _state, _key in notebook_targets(root):
        n = nbformat.read(source,4)
        entries.append((notebook_title(n,source.stem),source,output))
        if output.exists():
            html = output.read_bytes().decode('utf-8')
            navigation = notebook_navigation(root,source,output)
            if re.search(r'<nav aria-label="Research navigation".*?</nav>',html,re.S):
                html = re.sub(r'<nav aria-label="Research navigation".*?</nav>',lambda _m:navigation,html,count=1,flags=re.S)
            else:
                html = re.sub(r'(<body\b[^>]*>)',lambda m:m.group(1)+navigation,html,count=1)
            atomic_write(output,html)
    update_index(root,entries)
    print(f'Updated experiment catalog ({len(entries)} notebooks); no execution.')


def build(root, force=False, timeout=3600, only=()):
    targets = notebook_targets(root)
    if not targets:
        raise ValueError(f"No notebooks found in {root}")
    states, next_states = {}, {}
    for _path, _output, state_path, _key in targets:
        if state_path not in states:
            states[state_path] = json.loads(state_path.read_text()) if state_path.exists() else {}
            next_states[state_path] = {}
    selected = [(root / path).resolve() for path in only]
    exporter = HTMLExporter(embed_images=True, exclude_input_prompt=True, exclude_output_prompt=True)
    entries = []
    for path, output, state_path, key in targets:
        state = states[state_path]
        original = path.read_bytes()
        notebook = nbformat.reads(original.decode("utf-8"), as_version=4)
        relative = (path.relative_to(root / 'notebooks') if path.is_relative_to(root / 'notebooks')
                    else path.relative_to(root))
        if selected and not any(path.resolve() == choice or path.resolve().is_relative_to(choice) for choice in selected):
            if key in state:
                next_states[state_path][key] = state[key]
            entries.append((notebook_title(notebook, path.stem), path, output))
            continue
        digest = code_hash(notebook)
        experiment = notebook.metadata.get('radiance_experiment', {})
        locked = experiment.get('locked', False)
        incomplete = experiment.get('status') in ('deadline', 'failed')
        if locked and needs_execution(notebook, None):
            raise ValueError(f'Locked experiment has missing or failed saved outputs: {relative}')
        if not locked and not incomplete and needs_execution(notebook, state.get(key), force):
            print(f"Executing: {relative}", flush=True)
            # A fresh kernel in this Python environment reconstructs all dependent state.
            NotebookClient(notebook, timeout=timeout, kernel_name="python3").execute(cwd=str(path.parent))
            if path.read_bytes() != original:
                raise RuntimeError(f"{path} changed during execution; refusing to overwrite your edits.")
            atomic_write(path, nbformat.writes(notebook))
        else:
            print(f"Using saved outputs: {relative}", flush=True)
        title = notebook_title(notebook, path.stem)
        exporter.embed_images = not any(
            'full-pipeline-preview' in cell.metadata.get('tags', []) for cell in notebook.cells
        )
        html, _resources = exporter.from_notebook_node(notebook,
            resources={"metadata": {"name": path.stem, "path": str(path.parent)}})
        if path.parent == root / 'radiance-fields-experiments':
            html = compress_embedded_pngs(html)
        html = rewrite_notebook_links(html, path, output, root)
        navigation = notebook_navigation(root,path,output)
        html = re.sub(r"(<body\b[^>]*>)", lambda match: match.group(1) + navigation, html, count=1)
        atomic_write(output, html)
        next_states[state_path][key] = digest
        # Keep successful work cached even if a later notebook fails.
        state[key] = digest
        atomic_write(state_path, json.dumps(state, indent=2) + "\n")
        entries.append((title, path, output))
        print(f"Exported: {output.relative_to(root)}", flush=True)
    update_index(root, entries)
    for state_path, next_state in next_states.items():
        atomic_write(state_path, json.dumps(next_state, indent=2) + "\n")
    print(f"Built {len(entries)} notebook page(s); updated index.html.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--force", action="store_true", help="Execute every notebook, including completed ones.")
    parser.add_argument("--timeout", type=int, default=3600, help="Execution timeout per cell, in seconds.")
    parser.add_argument('--only', action='append', default=[], metavar='PATH',
                        help='Build only this notebook or directory; repeat to select more. Keep other existing index entries.')
    parser.add_argument('--catalog-only', action='store_true', help='Refresh the experiment catalog and navigation without execution.')
    args = parser.parse_args()
    if args.catalog_only:
        refresh_catalog(args.root.resolve())
        return
    build(args.root.resolve(), args.force, args.timeout, only=args.only)


if __name__ == "__main__":
    main()
