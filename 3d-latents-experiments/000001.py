"""Train voxel experiment 000001, or rebuild its HTML with --report-only."""
from pathlib import Path
import sys

from experiment import main

DATA = Path(__file__).resolve().parents[1] / "data" / "3d-latents"
ARCHITECTURE = {
    "width": 448,
    "depth": 4,
    "latent_dim": 256,
}

if __name__ == "__main__":
    options = ["--output", str(DATA / "000001"), "--epochs", "8"]
    main([*options, *sys.argv[1:]], architecture=ARCHITECTURE)
