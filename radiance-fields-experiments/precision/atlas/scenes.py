"""Sparse surface sampling and orthographic point rendering for Atlas training."""

import json
import numpy as np
import torch

from . import WORK

BG = (0.068, 0.073, 0.101)
RIG = ((139.0, 35.26438968), (0.0, 0.0), (90.0, 0.0))
HOLDOUT = 64
NTRAIN = 12000


def hashes():
    with (WORK / "sources.jsonl").open() as f:
        ids = [json.loads(line)["source_sha256"] for line in f if line.endswith("\n")]
    assert len(ids) == len(set(ids))
    return ids[: NTRAIN + HOLDOUT]


def load(key):
    with np.load(WORK / "bank" / (key + ".npz")) as data:
        i = data["delta"].cumsum(dtype=np.int32)
        pos = np.stack((i // 16384, (i // 128) % 128, i % 128), -1)
        return np.concatenate((pos.astype("uint8"), data["rgba"]), 1)


def scene(keys, seed):
    if len(keys) == 1:
        return load(keys[0])
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    offset = np.array([np.cos(angle), rng.uniform(-0.4, 0.4), np.sin(angle)]) * 30
    points = []
    for key, shift in zip(keys, (offset, -offset), strict=True):
        p = load(key)
        xyz = p[:, :3].astype("f") - 63.5
        x, z = xyz[:, 0], xyz[:, 2]
        a = rng.uniform(-np.pi, np.pi)
        xyz[:, [0, 2]] = np.stack((x * np.cos(a) - z * np.sin(a), x * np.sin(a) + z * np.cos(a)), 1)
        xyz *= rng.uniform(0.47, 0.69)
        points.append((p, xyz + shift))
    scale = min(1.0, 62 / max(np.abs(xyz).max() for _, xyz in points))
    for p, xyz in points:
        p[:, :3] = np.rint(63.5 + xyz * scale)
    p = np.concatenate([p for p, _ in points])
    _, unique = np.unique(p[:, :3].astype("i") @ np.array([16384, 128, 1], np.int32), return_index=True)
    return p[unique]


def basis(angles):
    a, b = torch.deg2rad(angles).unbind(-1)
    x, z, s, c = a.sin(), a.cos(), b.sin(), b.cos()
    v = torch.stack((z, 0 * z, -x, -x * s, c, -z * s, -x * c, -s, -z * c), -1)
    return v.reshape(*a.shape, 3, 3)


def draw(points, angles, side=128, owner=None, layers=False):
    """Z buffer. Angles [objects, cameras, 2]. Each point stamps a small square footprint."""
    B, V, _ = angles.shape
    xyz = points[:, :3].float() / 63.5 - 1
    rot = basis(angles)
    if owner is None:
        assert B == 1
        proj = (rot[0] @ xyz.T).transpose(1, 2)
        batch = 0
    else:
        proj = (rot[owner] @ xyz[:, None, :, None]).squeeze(-1).transpose(0, 1)
        batch = owner[None] * V
    uv = side * (proj[..., :2] / 2.16 + 0.5) - 0.5
    x, y = uv.unbind(-1)
    idx = torch.arange(V, device=xyz.device)[:, None] + batch
    z = proj[..., 2]
    # A packed depth and point index allows a single atomic minimum per sample.
    n = points.shape[0]
    bits = (n - 1).bit_length()
    dtype = torch.int32 if bits <= 20 else torch.int64
    limit = torch.iinfo(dtype).max
    depth = ((z + 2) * 480).to(dtype) << bits
    depth = depth + torch.arange(n, device=xyz.device, dtype=dtype)
    buffer = torch.full((B * V * side * side,), limit, device=xyz.device, dtype=dtype)
    if layers:
        far = torch.full_like(buffer, -1)
    k = 2 if side == 128 else 3
    left = (x - (k - 1) / 2).round().int()
    low = (y - (k - 1) / 2).round().int()
    base = (idx * side + low) * side + left
    for i in range(k):
        for j in range(k):
            buffer.scatter_reduce_(
                0,
                (base + i * side + j).clamp(0, len(buffer) - 1).long().flatten(),
                depth.flatten(),
                reduce="amin",
            )
            if layers:
                far.scatter_reduce_(
                    0,
                    (base + i * side + j).clamp(0, len(buffer) - 1).long().flatten(),
                    depth.flatten(),
                    reduce="amax",
                )
    val = points[(buffer & ((1 << bits) - 1)).clamp_max(n - 1).long(), 3:].float() / 255
    alpha = val[:, 3:] * (buffer != limit)[:, None]
    image = torch.lerp(val.new_tensor(BG), val[:, :3], alpha).view(B, V, side, side, 3)
    if layers:
        ranges = torch.stack([buffer >> bits, far >> bits], 1).float() / 480 - 2
        valid = (buffer != limit)[:, None]
        return image, torch.cat([ranges.masked_fill(~valid, 0), alpha], 1).view(B, V, side, side, 3)
    return image


def densify(p):
    field = torch.zeros((128**3, 4), device=p.device)
    x, y, z = p[:, :3].long().unbind(1)
    field[x * 16384 + y * 128 + z] = p[:, 3:].float() / 255
    return field.reshape(1, 128, 128, 128, 4)


def cameras(rng, count, standard=False):
    if standard:
        return np.array(RIG[:count], dtype="f")
    yaw = rng.uniform(0, 360, count)
    pitch = rng.uniform(-35, 60, count)
    return np.stack((yaw, pitch), -1).astype("f")
