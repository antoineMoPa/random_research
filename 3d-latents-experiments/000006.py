"""Reproduce Experiment 000006 or rebuild its HTML report with --report-only."""
from pathlib import Path
import sys

from image_to_latent import main

DATA = Path(__file__).resolve().parents[1] / "data" / "3d-latents"

if __name__ == "__main__":
    main(["--output", str(DATA / "000006"), *["--voxel-checkpoint", str(DATA / "000005" / "checkpoint.pt")], *sys.argv[1:]])
