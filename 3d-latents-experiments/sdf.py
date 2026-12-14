"""Signed Euclidean distances in voxel units, negative inside occupied cells."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.ndimage import distance_transform_edt


def signed_distance(alpha):
    occupied = alpha >= 128
    if not occupied.any():
        # A fully transparent object has no occupied cell within the volume.
        return np.full(alpha.shape, np.linalg.norm(alpha.shape), dtype=np.float32)
    interior = distance_transform_edt(np.pad(occupied, 1))[1:-1, 1:-1, 1:-1]
    exterior = distance_transform_edt(~occupied)
    return np.where(occupied, .5 - interior, exterior - .5).astype(np.float32)


def cached_distance(directory, alpha):
    directory.mkdir(exist_ok=True, parents=True)
    key = hashlib.sha256(alpha.tobytes()).hexdigest()
    path = directory / f'{key}.npz'
    if path.is_file():
        with np.load(path, allow_pickle=False) as values:
            return values['sdf'].astype(np.float32)
    distance = signed_distance(alpha).astype(np.float16)
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        np.savez_compressed(stream, sdf=distance)
    Path(stream.name).replace(path)
    return distance.astype(np.float32)
