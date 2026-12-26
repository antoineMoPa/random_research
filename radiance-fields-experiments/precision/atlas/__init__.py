"""Atlas-128 reconstruction. Only the training and scoring code sees camera labels."""

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT.parent
WORK = PROJECT / "data/experiment/compact-latent/geometry/detail/precision/atlas"
WORK.mkdir(parents=True, exist_ok=True)
SEED = 20261225
