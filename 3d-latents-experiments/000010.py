"""Train the image encoder for the filled-volume autoencoder."""
from pathlib import Path
import sys

from dataset import FILLED_VOXELS
from image_to_latent import main

DATA = Path(__file__).resolve().parents[1] / "data" / "3d-latents"

# Five stride-two RGB convolution blocks, followed by a dense latent head.
ARCHITECTURE = {
    "image_side": 128,
    "channels": (32, 64, 96, 160, 256),
    "hidden_dim": 512,
}

if __name__ == "__main__":
    main(["--output", str(DATA / "000010"), "--voxels", str(FILLED_VOXELS),
          "--voxel-checkpoint", str(DATA / "000009" / "checkpoint.pt"), *sys.argv[1:]], architecture=ARCHITECTURE)
