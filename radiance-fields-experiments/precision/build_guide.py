"""Build a movable Typst source and PDF from the selected report and project code.

From radiance-fields-experiments run ../.venv/bin/python -m precision.build_guide OUTPUT_DIR
with Black and Typst available. The resulting .typ compiles by itself.
"""

import argparse
import ast
import base64
import json
import re
from pathlib import Path
import subprocess
import textwrap

import black

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = ROOT / "data/experiment/compact-latent/geometry"
CHAPTERS = [
    ("Camera and integration", "data/radiance_cycle/core", "ray_samples render_field"),
    ("Source features and view synthesis", "novel_view", "pose ViewGenerator"),
    (
        "Shared image and voxel model",
        "compact_latent",
        "offset_cameras ProjectedViewFeatures CompactLatent",
    ),
    (
        "Geometry and label generation",
        "compact_geometry",
        "GeometryLatent depth_target normalized_error auxiliary_loss",
    ),
    ("Observed pixel features", "compact_local_detail", "native_projection LocalDetail render_rgba"),
    (
        "Local codec",
        "compact_cell_detail",
        "CellLatentDetail sparse_cell_payload restore_cell_payload quantize_local_values decode_local_values",
    ),
    ("Frozen input path", "precision/harmonics", "encode"),
    ("Three-scale residual network", "precision/surface", "block Surface"),
    ("Learned feature projection", "precision/projected", "ProjectedSurface"),
    ("Image loss primitives", "000128", "weighted_error color_detail"),
    ("Target masks and detail", "precision/benchmark", "thin_mask"),
    ("Pattern generator and image error", "compact_local_detail", "pattern_field image_detail"),
    ("Projection loss and optimizer", "precision/projected", "losses train"),
    (
        "Coordinate transforms",
        "precision/pose_ensemble",
        "transform_cameras transform world restore check combine",
    ),
    ("Fusion rules", "precision/consensus", "fuse"),
    ("Ensemble and replay", "precision/infer", "surface estimate checked decode"),
    ("Optional view quantization", "novel_view_quantize", "encode_latent decode_latent"),
    ("Untouched panel benchmark", "precision/flat_cases", "objects cases"),
]


def appendix():
    sections = []
    for title, module, names in CHAPTERS:
        src = (ROOT / (module + ".py")).read_text()
        nodes = {
            n.name: n for n in ast.parse(src).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
        }
        parts = []
        for name in names.split():
            node = nodes[name]
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            parts.append("\n".join(src.splitlines()[first - 1 : node.end_lineno]))
        code = black.format_str("\n\n".join(parts), mode=black.Mode(line_length=92))
        compile(code, module, "exec")
        sections.append(
            f'#listing("{title}", "{module}.py")\n' + chr(96) * 3 + "python\n" + code + chr(96) * 3
        )
    return "\n\n".join(sections)


def build(output, typst):
    data = json.loads((GEOMETRY / "detail/precision/selected.json").read_text())
    recipe = json.loads((GEOMETRY / "precision-recipe.json").read_text())
    assert data["decoder"] == "projected" and data["weights"] == recipe["model_files"]
    figures = []
    for index in (1, 0, 2, 4, 5):
        row = data["gallery"][index]
        values = row["source"] + [p for route in row["poses"][:2] for angle in route for p in angle[:3]]
        figures.append(
            "("
            + ",".join("bytes((" + ",".join(map(str, base64.b64decode(p))) + "))" for p in values)
            + ")"
        )
    template = Path(__file__).with_name("guide.typ").read_text()
    source = template.replace("/* DATA */ ()", "(" + ",\n".join(figures) + ")")
    process = (ROOT / "PROCESS.md").read_text()
    process = "\n".join(
        textwrap.fill(line, width=84, subsequent_indent="   ") for line in process.splitlines()
    )
    source = source.replace("/* PROCESS */", chr(96) * 3 + "\n" + process + "\n" + chr(96) * 3)
    listings = appendix()
    source = source.replace("/* LISTINGS */", listings)
    blocks = re.findall(r"```python\n(.*?)```", source.split('#chapter("APPENDIX', 1)[1], re.S)
    init = blocks[0].split("pipeline = SimpleNamespace")
    program = "\n".join([init[0], *blocks[1:-1], "pipeline = SimpleNamespace" + init[1], blocks[-1]])
    assert 'if __name__ == "__main__":' in program
    compile(program, "projected_demo.py", "exec")
    output.mkdir(exist_ok=True, parents=True)
    target = output / "projected-cells.typ"
    target.write_text(source)
    (output / "projected_demo.py").write_text(program)
    subprocess.run([typst, "compile", "--pdf-standard", "2.0", str(target)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--typst", default="typst")
    args = parser.parse_args()
    build(args.output.resolve(), args.typst)
