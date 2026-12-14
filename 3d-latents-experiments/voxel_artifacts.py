"""Measure periodic RGB and opacity changes before rendering any predictions."""
import torch
from torch.nn import functional as F

from blocks import mesh2voxel


def edge_stats(pred, target, period=8):
    """Return absolute change totals and counts across boundaries and adjacent edges."""
    totals = torch.zeros(2, 2, 2, dtype=torch.float64, device=pred.device)
    for axis in (2, 3, 4):
        moved = pred.movedim(axis, -1)
        alpha = target[:, 3:4].movedim(axis, -1) >= .5
        occupied = alpha[..., 1:] & alpha[..., :-1]
        delta = moved.diff(dim=-1).abs()
        phase = torch.arange(1, moved.size(-1), device=pred.device) % period
        for j, where in enumerate((phase == 0, (phase == 1) | (phase == period - 1))):
            mask = occupied & where
            totals[0, j, 0] += (delta[:, :3].mean(1, keepdim=True) * mask).sum()
            totals[0, j, 1] += mask.sum()
            totals[1, j, 0] += (delta[:, 3:] * where).sum()
            totals[1, j, 1] += where.sum() * delta[:, 3:].numel() // len(phase)
    return totals.cpu()


def edge_means(totals):
    return 255 * totals[..., 0] / totals[..., 1].clamp_min(1)


def coverage_grid(obj):
    """Align 3³ fine samples with each original center and average premultiplied color."""
    # 189 fine intervals span the same domain as the 63 original intervals.
    fine = mesh2voxel(obj, side=190, samples=2160000)
    fine[:3].mul_(fine[3:])
    avg = F.avg_pool3d(fine, kernel_size=3, stride=3, padding=1)
    avg[:3].div_(avg[3:].clamp_min(1e-6))
    return avg


class PatchContinuity(torch.nn.Module):
    """Optional inference control for existing 64³ RGBA models, applied before rendering."""

    def __init__(self):
        super().__init__()
        # Solve min ||y-x||² + sum_i w_i (y[i-1]-2y[i]+y[i+1])² along each axis.
        # Concentrate the curvature penalty at the two cells straddling each seam.
        eye = torch.eye(64, dtype=torch.float64)
        d2 = eye.diff(n=2, dim=0)
        centers = torch.arange(1, 63) % 8
        weights = eye.new_tensor([16, 4, 1, 0, 0, 1, 4, 16])[centers]
        transform = torch.linalg.solve(eye + d2.T @ (weights[:, None] * d2), eye)
        self.register_buffer('transform', transform.float())

    def forward(self, rgba):
        if rgba.shape[1:] != (4, 64, 64, 64):
            raise ValueError('Expected B×4×64×64×64 RGBA predictions')
        logits = torch.logit(rgba.float(), eps=1e-6)
        for axis in (2, 3, 4):
            lines = logits.movedim(axis, -1)
            logits = F.linear(lines, self.transform).movedim(-1, axis)
        return logits.sigmoid()


def load_filtered_pipeline(device='cpu'):
    """Load 000017 for inference. Accept a batch of RGB images or filled RGBA grids."""
    from blocks import ROOT
    from image_to_latent import load_pipeline

    folder = ROOT / 'data/3d-latents/000017'
    model = load_pipeline(folder / 'image2voxel/checkpoint.pt', folder / 'voxel2voxel/checkpoint.pt', device)

    class FilteredPipeline(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pipeline = model
            self.correction = PatchContinuity().to(device)

        def forward(self, batch):
            if batch.ndim == 4 and batch.shape[1] == 3:
                return self.correction(self.pipeline(batch))
            if batch.shape[1:] == (4, 64, 64, 64):
                return self.correction(self.pipeline.voxel_model(batch))
            raise ValueError('Expected normalized RGB images or filled RGBA voxel grids')

    return FilteredPipeline().eval()
