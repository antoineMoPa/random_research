"""Local projected viewer. Run ../.venv/bin/python -m precision.viewer from this project."""

import argparse
import json
import mimetypes
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch

from compact_local_detail import DETAIL
from compact_geometry import load_aux, TASK
from compact_latent import load_compact
from precision.infer import estimate, load_cell_model, load_projected, offset_cameras, pipeline

ROOT = Path(__file__).resolve().parents[1]
RUN = DETAIL / "precision"
SIDE = 64
PIXELS = SIDE * SIDE * 3
LIMIT = 12


def inputs(body):
    # Each source is two camera angles followed by bottom-up RGB, all little-endian FP32.
    if not 0 < len(body) <= LIMIT * (PIXELS + 2) * 4 or len(body) % ((PIXELS + 2) * 4):
        raise ValueError("Invalid source count or length")
    rows = np.frombuffer(body, dtype="<f4").reshape(-1, PIXELS + 2)
    if not np.isfinite(rows).all() or (np.abs(rows[:, :2]) > [360, 90]).any():
        raise ValueError("Invalid pose or non-finite value")
    rgb = rows[:, 2:]
    if rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Invalid color")
    return rows[:, :2].tolist(), torch.from_numpy(rgb.copy()).reshape(1, -1, SIDE, SIDE, 3)


class Model:
    def __init__(self, device):
        self.device = device
        recipe = json.loads((DETAIL.parent / "precision-recipe.json").read_text())
        weights = recipe["model_files"]
        for path in (
            DETAIL.parents[1] / "stage-19-inference.pt",
            DETAIL.parent / "mask-shared-decoder.pt",
            DETAIL / "cells-image.pt",
            RUN / "projected.pt",
        ):
            if pipeline.training.digest(path) != weights[path.name]["sha"]:
                raise RuntimeError(f"Selected weights changed: {path.name}")
        self.parent = load_compact(DETAIL.parents[1] / "stage-19-inference.pt", device)
        self.mask = load_aux(self.parent, "mask", device, checkpoint=DETAIL.parent / "mask-shared-decoder.pt")
        self.mask.lift_counts = [1]
        self.net = load_cell_model(DETAIL / "cells-image.pt", device)
        self.decoder = load_projected(RUN / "projected.pt", weights["cells-image.pt"]["sha"], device)
        self.lock = threading.Lock()

    @torch.inference_mode()
    def predict(self, cameras, images):
        images = images.to(self.device)
        bg = images.new_tensor(pipeline.BACKGROUND)
        images = torch.where(
            (pipeline.quantize(images) == pipeline.quantize(bg)).all(-1, keepdim=True), bg, images
        )
        code = self.parent.encode_images(images, cameras).half().float()
        baseline = self.parent.reconstruct(code, True, cameras[0])
        field = estimate(self.parent, self.mask, self.net, self.decoder, images, cameras)
        pair = torch.cat((field, baseline))
        views = [
            pipeline.render_field(pair, *pose, side=64, steps=48, alpha_aware=True)
            for pose in offset_cameras(cameras[0], 12, "rings")
        ]
        atlas = torch.cat([torch.cat(views[i : i + 6], 2) for i in (0, 6)], 1)
        # WebGL interpolates the texture before shading, so upload color mass.
        pair[..., :3] *= pair[..., 3:]
        return b"".join(x.cpu().numpy().astype("<f4", copy=False).tobytes() for x in (code, pair, atlas))


def assets(device, atlas=None):
    viewer = ROOT / "model-viewer"
    files = {"/model-viewer/" + f.name: f for f in viewer.iterdir() if f.suffix in (".js", ".css", ".html")}
    files["/model-viewer/"] = viewer / "index.html"
    files["/data/atlas-photos.html"] = RUN / "atlas/photos.html"
    docs = ["projected-cells.pdf", "projected-cells.typ", "projected_demo.py"]
    for name in docs:
        files["/guide/" + name] = TASK / name
    files["/model-viewer/published/recommended.json"] = viewer / "published/recommended.json"
    # Serve only the inference UI and reports. Never expose the model or arbitrary project files.
    for rel in ("latest.html", "experiment/compact-latent/stage-19-internet-objects.html"):
        files["/data/" + rel] = ROOT / "data" / rel
    gallery = []
    if (RUN / "selected.json").exists():
        for row in json.loads((RUN / "selected.json").read_text())["gallery"]:
            gallery.append({k: row[k] for k in ("name", "group", "source")})
    manifest = dict(
        experiment="baseline",
        projected=True,
        device=device,
        gallery=gallery,
        guide=all((TASK / name).is_file() for name in docs),
        report_url="../data/latest.html",
        config=dict(
            image_only=True,
            image_field="compact-latent",
            image_side=64,
            latent_dim=26624,
            view_count=12,
            view_layout="rings",
        ),
    )
    if atlas:
        manifest.update(atlas=True, mode=atlas["mode"])
        manifest["config"]["image_side"] = 256
        if atlas["gallery"]:
            manifest["gallery"] = atlas["gallery"]
    return files, json.dumps(manifest).encode()


class Handler(BaseHTTPRequestHandler):
    def respond(self, content, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/model-viewer/published/local-weights.json":
            return self.respond(self.server.manifest, "application/json")
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/model-viewer/")
            self.end_headers()
            return
        file = self.server.files.get(path)
        if file is None or not file.is_file():
            return self.send_error(404)
        media = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        self.respond(file.read_bytes(), media)

    def do_POST(self):
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if (
            self.path != "/model-viewer/reconstruct"
            or self.headers.get("Origin") != origin
            or self.headers.get("Host") != origin[7:]
            or self.headers.get("Content-Type") != "application/octet-stream"
        ):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.server.atlas:
                from precision.atlas.local import PIXELS as full_pixels, inputs as read_rgb

                maximum = LIMIT * full_pixels
            else:
                maximum = LIMIT * (PIXELS + 2) * 4
            if not 0 < length <= maximum:
                return self.send_error(413)
            self.connection.settimeout(15)
            body = self.rfile.read(length)
            if len(body) != length:
                return self.send_error(400)
            if self.server.atlas:
                images = read_rgb(body)
            else:
                poses, images = inputs(body)
        except ValueError:
            return self.send_error(400)
        model = self.server.model
        if not model.lock.acquire(blocking=False):
            return self.send_error(429)
        try:
            if self.server.atlas:
                result = self.server.atlas.response(images, self.headers.get("X-Atlas-Views") == "3")
            else:
                result = model.predict(poses, images)
        except RuntimeError:
            self.log_error("Inference failed")
            return self.send_error(500)
        finally:
            model.lock.release()
        self.respond(result, "application/octet-stream")


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = RUN / "atlas/viewer.json"
    selected = json.loads(config.read_text()) if config.is_file() else None
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.files, server.manifest = assets(args.device, selected)
        server.model = Model(args.device)
        server.atlas = None
        if selected:
            from precision.atlas.local import Local

            server.atlas = Local(server.model, selected)
        print(
            f"Atlas-{'128' if selected else '64'} viewer ({args.device}) at http://127.0.0.1:{server.server_port}/model-viewer/",
            flush=True,
        )
        server.serve_forever()
