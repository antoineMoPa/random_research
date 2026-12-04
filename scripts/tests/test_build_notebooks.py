"""Exercise notebook execution, cached outputs, exports, and failure preservation."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import nbformat


SCRIPT = Path(__file__).resolve().parents[1] / "build_notebooks.py"


class NotebookBuildTest(unittest.TestCase):
    def test_execute_cache_edit_force_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "notebooks"
            sources.mkdir()
            (root / "index.html").write_text('<main>\n    <section aria-labelledby="graveyard-title">Old</section>\n</main>')
            path = sources / "example.ipynb"
            code = ("from pathlib import Path\nimport sys\n"
                    "counter = Path('runs.txt')\n"
                    "counter.write_text(str(int(counter.read_text())+1) if counter.exists() else '1')\n"
                    "print(sys.executable)\nprint('computed output')")
            notebook = nbformat.v4.new_notebook(cells=[
                nbformat.v4.new_markdown_cell("# Example notebook"),
                nbformat.v4.new_code_cell(code),
                nbformat.v4.new_code_cell("   "),
            ])
            nbformat.write(notebook, path)
            # A precomputed nested notebook must not execute again on first adoption.
            nested = sources / "nested/saved.ipynb"
            nested.parent.mkdir()
            nbformat.write(nbformat.v4.new_notebook(cells=[
                nbformat.v4.new_markdown_cell("# Already computed"),
                nbformat.v4.new_code_cell("raise RuntimeError('do not execute cached code')", execution_count=1,
                    outputs=[nbformat.v4.new_output("stream", name="stdout", text="saved result\n")]),
            ]), nested)
            checkpoint = sources / ".ipynb_checkpoints/broken.ipynb"
            checkpoint.parent.mkdir()
            checkpoint.write_text("not valid JSON")

            def run(*flags, success=True):
                result = subprocess.run([sys.executable, str(SCRIPT), "--root", str(root), *flags],
                                        capture_output=True, text=True, timeout=45)
                self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
                return result.stdout

            run()
            self.assertEqual((sources / "runs.txt").read_text(), "1")
            rendered = root / "pages/notebooks/example.html"
            html = rendered.read_text()
            self.assertIn("computed output", html)
            self.assertIn("Research home", html)
            self.assertIn('href="../../index.html"', html)
            self.assertIn('href="../../notebooks/example.ipynb"', html)
            self.assertIn('href="../../experiments/index.html"',html)
            catalog=(root/'experiments/index.html').read_text()
            self.assertIn('href="../pages/notebooks/example.html"',catalog)
            self.assertIn('href="../notebooks/example.ipynb"',catalog)
            self.assertIn(sys.executable, html)
            self.assertIn('href="../../../index.html"', (root / "pages/notebooks/nested/saved.html").read_text())
            saved = nbformat.read(path, as_version=4)
            self.assertIsNotNone(saved.cells[1].execution_count)
            self.assertIsNone(saved.cells[2].execution_count)
            self.assertIn("Using saved outputs", run())
            self.assertEqual((sources / "runs.txt").read_text(), "1")
            self.assertEqual((root / "index.html").read_text().count('id="notebooks-title"'), 1)
            self.assertNotIn(".ipynb_checkpoints", (root / "index.html").read_text())
            # Editing code while retaining old counts must invalidate the cached execution.
            saved.cells[1].source += "\nprint('new code')"
            nbformat.write(saved, path)
            self.assertIn("Executing: example.ipynb", run())
            self.assertEqual((sources / "runs.txt").read_text(), "2")
            # Only the successful notebook remains for a deliberate force run.
            nested.unlink()
            run("--force")
            self.assertEqual((sources / "runs.txt").read_text(), "3")
            failed = nbformat.read(path, as_version=4)
            failed.cells[1].source += "\nraise RuntimeError('expected failure')"
            nbformat.write(failed, path)
            original, previous_html = path.read_bytes(), rendered.read_bytes()
            run(success=False)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(rendered.read_bytes(), previous_html)


class NotebookResourceLinksTest(unittest.TestCase):
    def test_local_report_link_survives_export_to_another_directory(self):
        import runpy
        rewrite = runpy.run_path(str(SCRIPT))['rewrite_notebook_links']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'notebooks/nested/example.ipynb'
            source.parent.mkdir(parents=True)
            report = source.parent / 'model details.html'
            report.write_text('<h1>Model details</h1>')
            output = root / 'pages/notebooks/nested/example.html'
            html = ('<a href="model%20details.html?view=full&amp;x=1#sizes">Open model details</a>'
                    '<a href="https://example.com/report.html">External</a>'
                    '<a href="#section">Jump</a><a href="missing.html">Missing</a>')
            result = rewrite(html, source, output, root)
            self.assertIn('href="../../../notebooks/nested/model%20details.html?view=full&amp;x=1#sizes"', result)
            self.assertIn('href="https://example.com/report.html"', result)
            self.assertIn('href="#section"', result)
            self.assertIn('href="missing.html"', result)


class NumberedExperimentsTest(unittest.TestCase):
    def test_numeric_order_data_exports_and_locked_outputs(self):
        import runpy
        helpers = runpy.run_path(str(SCRIPT))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'radiance-fields-experiments'
            folder.mkdir()
            (root/'index.html').write_text('<main>\n    <section aria-labelledby="graveyard-title">Old</section>\n</main>')
            for number in (10, 2, 1):
                notebook = nbformat.v4.new_notebook(cells=[
                    nbformat.v4.new_markdown_cell(f'# Experiment {number}'),
                    nbformat.v4.new_code_cell("raise RuntimeError('locked results must never execute')",
                        execution_count=1, outputs=[nbformat.v4.new_output('stream',name='stdout',text='locked result\n')]),
                ])
                notebook.metadata['radiance_experiment'] = dict(number=number, locked=True)
                nbformat.write(notebook, folder/f'{number}.ipynb')
            hidden = folder/'data/not-a-version.ipynb'
            hidden.parent.mkdir(); hidden.write_text('not valid JSON')
            legacy = root/'notebooks/old.ipynb'
            legacy.parent.mkdir()
            nbformat.write(nbformat.v4.new_notebook(cells=[
                nbformat.v4.new_markdown_cell('# Legacy'),
                nbformat.v4.new_code_cell("raise RuntimeError('unselected notebook must not execute')", execution_count=1,
                    outputs=[nbformat.v4.new_output('stream',name='stdout',text='old output')]),
            ]),legacy)
            old_page=root/'pages/notebooks/old.html';old_page.parent.mkdir(parents=True)
            old_page.write_text('unchanged old page')
            old_cache=root/'pages/notebooks/.build-state.json'
            old_cache.write_text('{"old.ipynb":"stale-but-preserved"}')
            targets = helpers['notebook_targets'](root)
            self.assertEqual([path.name for path,*_rest in targets if path.parent==folder], ['1.ipynb','2.ipynb','10.ipynb'])
            helpers['build'](root,force=True,only=('radiance-fields-experiments',))
            self.assertEqual(old_page.read_text(),'unchanged old page')
            self.assertIn('stale-but-preserved',old_cache.read_text())
            home=(root/'index.html').read_text()
            self.assertIn('href="experiments/index.html"',home)
            self.assertNotIn('data/1/index.html',home)
            index=(root/'experiments/index.html').read_text()
            self.assertLess(index.index('data/1/index.html'),index.index('data/2/index.html'))
            self.assertLess(index.index('data/2/index.html'),index.index('data/10/index.html'))
            self.assertTrue((folder/'data/build-state.json').exists())
            for number in (1,2,10):
                output=folder/f'data/{number}/index.html'
                self.assertIn('locked result',output.read_text())
                self.assertIn(f'href="../../{number}.ipynb"',output.read_text())
            self.assertEqual({p.name for p in folder.iterdir()},{'1.ipynb','2.ipynb','10.ipynb','data'})


class CatalogRefreshTest(unittest.TestCase):
    def test_catalog_only_preserves_sources_and_cache_and_lists_drafts(self):
        import runpy
        helpers=runpy.run_path(str(SCRIPT))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'notebooks';folder.mkdir()
            (root/'index.html').write_text('    <section aria-labelledby="graveyard-title">Old</section>')
            p=folder/'pending.ipynb'
            nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Pending'),nbformat.v4.new_code_cell("raise RuntimeError('must never execute')")]),p)
            output=root/'pages/notebooks/saved.html';output.parent.mkdir(parents=True);output.write_bytes(b'<body><h1>Saved output</h1><pre>\rprogress</pre></body>')
            saved=folder/'saved.ipynb';nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Saved')]),saved)
            cache=output.parent/'.build-state.json';cache.write_text('{"saved.ipynb":"old-hash"}')
            original=p.read_bytes();helpers['refresh_catalog'](root)
            self.assertEqual(original,p.read_bytes());self.assertEqual(cache.read_text(),'{"saved.ipynb":"old-hash"}')
            html=(root/'experiments/index.html').read_text()
            self.assertIn('results pending',html);self.assertIn('../notebooks/pending.ipynb',html)
            self.assertIn('../pages/notebooks/saved.html',html)
            self.assertIn('All experiments',output.read_text())
            self.assertIn(b'<pre>\rprogress</pre>',output.read_bytes())
            self.assertNotIn('pending.ipynb',(root/'index.html').read_text())


class IncompleteExperimentsTest(unittest.TestCase):
    def test_deadline_version_never_restarts_in_a_forced_build(self):
        import runpy
        helpers=runpy.run_path(str(SCRIPT))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'radiance-fields-experiments';folder.mkdir()
            (root/'index.html').write_text('    <section aria-labelledby="graveyard-title">Old</section>')
            n=nbformat.v4.new_notebook(cells=[
                nbformat.v4.new_markdown_cell('# Time-limited experiment'),
                nbformat.v4.new_code_cell("raise TimeoutError('do not restart')",execution_count=1,
                    outputs=[nbformat.v4.new_output('error',ename='TimeoutError',evalue='time limit',traceback=['time limit'])]),
                nbformat.v4.new_code_cell("raise RuntimeError('unfinished')"),
            ])
            n.metadata['radiance_experiment']=dict(number=3,locked=False,status='deadline')
            nbformat.write(n,folder/'3.ipynb')
            helpers['build'](root,force=True)
            page=folder/'data/3/index.html'
            self.assertIn('time limit',page.read_text())
            saved=nbformat.read(folder/'3.ipynb',4)
            self.assertIsNone(saved.cells[2].execution_count)


if __name__ == "__main__":
    unittest.main()
