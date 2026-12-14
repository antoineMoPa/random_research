"""Train an image encoder against the wider global and regional codes."""
from pathlib import Path
import sys

from image_to_latent import main

DATA = Path(__file__).resolve().parents[1] / "data" / "3d-latents"

if __name__ == "__main__":
    main(["--output", str(DATA / "000008"),
          "--voxel-checkpoint", str(DATA / "000007" / "checkpoint.pt"), *sys.argv[1:]])
