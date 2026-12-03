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


if __name__ == "__main__":
    unittest.main()
