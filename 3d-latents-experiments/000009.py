"""Train voxel experiment 000009, or rebuild its HTML with --report-only."""
from pathlib import Path
import sys

from dataset import FILLED_VOXELS
from experiment import main

DATA = Path(__file__).resolve().parents[1] / "data" / "3d-latents"
ARCHITECTURE = {
    "width": 448,
    "depth": 4,
    "latent_dim": 1024,
    "spatial_latent": True,
    "local_dim": 16,
}

if __name__ == "__main__":
    options = ["--output", str(DATA / "000009"), "--epochs", "6"]
    options += ["--voxels", str(FILLED_VOXELS), "--no-coarse-supervision"]
    main([*options, *sys.argv[1:]], architecture=ARCHITECTURE)
