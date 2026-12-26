"""Normalize independently framed views using plain-background masks and a learned set prior."""

import argparse

import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from . import SEED, WORK
from .native import keys, read
from .scenes import BG
from .report import publish


def boxes(mask):
    # Bottom-up normalized image coordinates in [-1,1]. Ignore isolated speckles.
    n = mask.shape[-1]
    t = torch.arange(n, device=mask.device)

    def extent(m):
        active = m.sum(-1) >= 2
        low = torch.where(active, t, n).amin(-1)
        high = torch.where(active, t + 1, 0).amax(-1)
        return (low + high) / n - 1, (high - low) / n

    x, w = extent(mask.transpose(-2, -1))
    y, h = extent(mask)
    return torch.stack([x, y, torch.maximum(w, h).clamp_min(0.05) / 0.77], -1)


def warp(rgb, params, side=256):
    bg = rgb.new_tensor(BG)
    x = (rgb - bg).movedim(-1, 1)
    c = params[:, :2, None]
    scale = params[:, 2, None, None]
    affine = torch.cat([torch.eye(2, device=rgb.device)[None] * scale, c], 2)
    grid = F.affine_grid(affine, (len(x), 3, side, side), align_corners=False)
    return (F.grid_sample(x, grid, align_corners=False).movedim(1, -1) + bg).clamp(0, 1)


def invert(frame):
    return torch.cat([-frame[:, :2], torch.ones_like(frame[:, 2:])], -1) / frame[:, 2:].clamp_min(0.05)


def compose(first, second):
    return torch.cat([first[:, :2] + first[:, 2:] * second[:, :2], first[:, 2:] * second[:, 2:]], -1)


def prepare():
    start = time.monotonic()
    order = keys()
    cache = np.lib.format.open_memmap(
        WORK / "framing.npy", mode="w+", dtype="uint8", shape=(len(order), 5, 64, 64, 3)
    )
    labels = []
    for i, key in enumerate(order):
        _, _, images, _ = read(key)
        image = torch.from_numpy(images)
        box = boxes(image[..., 3] > 80)
        rgb = image[..., :3].float() / 255
        rgb = torch.where(image[..., 3:] > 0, rgb, rgb.new_tensor(BG))
        down = F.avg_pool2d(warp(rgb, box).movedim(-1, 1), 4).movedim(1, -1)
        cache[i] = (down * 255).round().byte().numpy()
        labels.append(box.numpy())
        if i % 500 == 0:
            print(i, round(time.monotonic() - start, 1), flush=True)
    cache.flush()
    np.save(WORK / "framing-targets.npy", np.stack(labels))


class Framing(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        c = 4
        for d in (32, 48, 64, 96):
            layers.extend(
                [
                    nn.Conv2d(c, d, 3, 2, 1, bias=False),
                    nn.BatchNorm2d(d),
                    nn.SiLU(),
                    nn.Conv2d(d, d, 3, padding=1, bias=False),
                    nn.BatchNorm2d(d),
                    nn.SiLU(),
                ]
            )
            c = d
        self.net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(96 * 16, 256), nn.LayerNorm(256), nn.SiLU())
        self.predict = nn.Sequential(nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 3))

    def forward(self, rgb):
        b, v = rgb.shape[:2]
        z = rgb.flatten(0, 1).movedim(-1, 1)
        x = z - z.new_tensor(BG)[None, :, None, None]
        alpha = (x.abs().amax(1, keepdim=True) * 25).clamp_max(1)
        feat = self.net(torch.cat([x * 3, alpha], 1)).reshape(b, v, -1)
        raw = self.predict(torch.cat([feat, feat.mean(1, keepdim=True).expand_as(feat)], -1)).float()
        return raw.tanh() * x.new_tensor([0.5, 0.5, 0.65]) + x.new_tensor([0.0, 0.0, 0.95])


def train():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    torch.cuda.set_per_process_memory_fraction(0.32)
    data = np.load(WORK / "framing.npy", mmap_mode="r")
    y = np.load(WORK / "framing-targets.npy")
    net = Framing().to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.001, total_steps=6000, pct_start=0.09)
    start = time.monotonic()
    for step in range(6000):
        if step % 500 == 0:
            index = rng.permutation(len(data))
            publish(f"Estimating center and scale from cropped sets · {step:,} of 6,000 updates.")
        k = index[step % 500 * 24 : (step % 500 + 1) * 24]
        count = int(rng.integers(1, 6))
        j = rng.permutation(5)[:count]
        inputs = torch.as_tensor(data[k][:, j], device="cuda").float() / 255
        target = torch.as_tensor(y[k][:, j], device="cuda")
        bg = inputs.new_tensor(BG)
        inputs = (
            (inputs - bg) * (0.75 + 0.5 * torch.rand((len(k), count, 1, 1, 3), device="cuda")) + bg
        ).clamp(0, 1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = net(inputs)
        error = (result - target).abs()
        value = (error * (target[..., 2:] > 0.15)).mean()
        value.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (step + 1) % 100 == 0:
            print(step + 1, error.mean((0, 1)).tolist(), round(time.monotonic() - start, 1), flush=True)
    torch.save(dict(state=net.state_dict()), WORK / "framing.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    if p.parse_args().prepare:
        prepare()
    else:
        train()


def load_framing(device):
    model = Framing()
    model.load_state_dict(torch.load(WORK / "framing.pt", map_location="cpu", weights_only=True)["state"])
    return model.to(device).eval()


def shifted(rgb, index):
    """Vary placement and scale by image, preserving view direction."""
    rng = np.random.default_rng(SEED + 992 + index)
    scale = rng.uniform(0.58, 1.02, len(rgb))
    shift = rng.uniform(-1, 1, (len(rgb), 2)) * (1 - scale[:, None] * 0.84)
    transform = rgb.new_tensor(np.column_stack([shift, scale]))
    return warp(rgb, invert(transform))


def studio_mask(im):
    """Fit smooth illumination at the border of a studio photograph."""
    from scipy import ndimage
    from skimage.color import rgb2lab

    h, w = im.shape[:2]
    y, x = np.mgrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
    design = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)
    lab = rgb2lab(im)
    edge = (abs(x) > 0.91) | (abs(y) > 0.91)
    # Exclude the fractional letterbox boundary in browser-resized images.
    edge &= (abs(x) < 0.99) & (abs(y) < 0.99)
    mat, values = design[edge], lab[edge]
    if len(mat) < 20:
        return None
    keep = np.ones(len(mat), bool)
    for i in range(5):
        coeff = np.linalg.lstsq(mat[keep], values[keep], rcond=None)[0]
        dist = np.linalg.norm(mat @ coeff - values, axis=1)
        keep = dist <= np.quantile(dist, 0.76)
    error = np.linalg.norm(design @ coeff - lab, axis=2)
    if np.median(dist) > 11:
        return None
    threshold = max(8.0, np.quantile(dist, 0.76) * 1.45 + 2.0)
    mask = ndimage.binary_closing(error > threshold, iterations=2)
    labels, n = ndimage.label(mask)
    if not n:
        return None
    sizes = np.bincount(labels.flatten())
    sizes[0] = 0
    mask = sizes[labels] >= max(10, 0.006 * sizes.max())
    if 0.018 < mask.mean() < 0.81:
        return mask
    return None


def plain_background(rgb):
    """Replace a near-uniform border-connected background. Retain internal light surfaces."""
    from scipy import ndimage

    array = rgb.detach().cpu().numpy().copy()
    for square in array:
        # Ignore viewer letterboxing when identifying the original border.
        # Only crop a pair of bands when the other two edges have content.
        im = square
        active = np.max(abs(square - BG), 2) > 0.014
        rows, cols = active.any(1), active.any(0)
        for axis, lines, other in [(0, rows, cols), (1, cols, rows)]:
            if not lines.any() or not (other[0] and other[-1]):
                continue
            start, end = np.flatnonzero(lines)[[0, -1]]
            if start > 0 and end - start > 10 and abs(len(lines) - 1 - end - start) <= 2:
                im = square[start : end + 1] if axis == 0 else square[:, start : end + 1]
                break
        edges = np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]], 0)
        median = np.median(edges, 0)
        if np.max(abs(median - BG)) < 0.016:
            continue
        if np.mean(np.max(abs(edges - median), 1) < 0.055) < 0.7:
            if min(im.shape[:2]) >= 48:
                mask = studio_mask(im)
                if mask is not None:
                    im[~mask] = BG
            continue
        bg = np.max(abs(im - median), 2) < 0.075
        seed = np.zeros_like(bg)
        seed[[0, -1], :] = True
        seed[:, [0, -1]] = True
        connected = ndimage.binary_propagation(seed & bg, mask=bg)
        if connected.mean() < 0.985:
            im[connected] = BG
    return torch.as_tensor(array, device=rgb.device)


@torch.inference_mode()
def normalize(net, images, mode):
    rgb = plain_background(images)
    mask = (rgb - rgb.new_tensor(BG)).abs().amax(-1) > 0.04
    initial = boxes(mask)
    if mode == "box":
        return warp(rgb, initial)
    feature = F.avg_pool2d(warp(rgb, initial).movedim(-1, 1), 4).movedim(1, -1)
    canonical = net(feature[None])[0]
    params = compose(initial, invert(canonical))
    if mode == "selective":
        # The center of the horizontal extent varies less with elevation than
        # the vertical center. Require several sources to support reframing.
        x, y, z = initial.unbind(-1)
        evidence = (
            (x.abs() > 0.11).float() + (y.abs() > 0.22).float() + 0.5 * ((z < 0.67) | (z > 1.33)).float()
        )
        if (evidence > 0).float().mean() < 0.5 or evidence.mean() < 0.64:
            return rgb
    if mode == "auto":
        offset = params[:, :2].square().sum(1).mean().sqrt()
        zoom = (params[:, 2] - 1).abs().mean()
        if offset < 0.085 and zoom < 0.11:
            return rgb
    params[:, 2].clamp_(0.42, 1.75)
    params[:, :2].clamp_(-0.5, 0.5)
    return warp(rgb, params)
