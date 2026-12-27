"""Vary viewing angles on a second, disjoint object bank, then adapt to mesh renders."""

import argparse
import torch
from .common import load, train, SEED
from ..native import keys
from ..scenes import hashes, HOLDOUT
from ..depth import load_depth
from .volume import Scene, point_batch, paired, objective


def run(adapt):
    torch.cuda.set_per_process_memory_fraction(0.39)
    torch.manual_seed(SEED)
    name = "points" if adapt else "surface"
    model = load(Scene(), name, expected=12000 if adapt else 30000).train().requires_grad_(True)
    loss = objective(load_depth())
    if adapt:
        train("surfaceplus", model, loss, 3, 2, 0.00019, read=paired)
    else:
        bank = hashes()[HOLDOUT:]
        assert not set(bank).intersection(keys()) and len(bank) == 12000
        train("points", model, loss, 2, 2, 0.00023, read=point_batch, bank=bank)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adapt", action="store_true")
    run(p.parse_args().adapt)
