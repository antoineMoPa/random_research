"""Decode a single connected RGBA volume and compare with independent patch outputs."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from blocks import ROOT, build_standard_report, image2voxel, voxel2voxel
from dataset import FILLED_VOXELS
from image_to_latent import ImageEncoder
from volume_comparison import comparison
from model import VolumeHead, PATCH, PATCH_VALUES, TOKENS, VoxelAutoencoder, reconstruction_loss

OUTPUT = ROOT / 'data/3d-latents/000018'
VOXEL_ARCHITECTURE = dict(width=448, depth=4, latent_dim=1024, spatial_latent=True, tie_transformers=True, volume_head=True)
IMAGE_ARCHITECTURE = dict(image_side=128, channels=(32, 64, 96, 160, 256), hidden_dim=512)


class VoxelModel(VoxelAutoencoder):
    """Declare the layers here and reuse the patch routing and forward operations."""

    def __init__(self, width=448, depth=4, latent_dim=1024, spatial_latent=True, tie_transformers=True, volume_head=True):
        nn.Module.__init__(self)
        self.global_dim = latent_dim
        self.code_dim = latent_dim
        self.local_dim = 0
        self.patch_input = nn.Linear(PATCH_VALUES, width)
        self.encoder_position = nn.Parameter(torch.randn(1, TOKENS, width) * .02)
        self.encoder_blocks = self.blocks(width, depth)
        self.pool_query = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.pool = nn.MultiheadAttention(width, 8, batch_first=True)
        self.to_latent = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))

        self.from_latent = nn.Linear(latent_dim, 8 * width)
        self.decoder_position = nn.Parameter(torch.randn(1, TOKENS, width) * .02)
        self.expand = nn.MultiheadAttention(width, 8, batch_first=True)
        self.decoder_blocks = self.blocks(width, depth)
        self.patch_output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, PATCH_VALUES))
        with torch.no_grad():
            self.patch_output[-1].bias[3 * PATCH ** 3:].fill_(-3)
        self.geometry_encoder = nn.Linear(TOKENS * 5, latent_dim) if spatial_latent else None
        self.spatial_decoder = nn.Linear(latent_dim, TOKENS * 12) if spatial_latent else None
        self.spatial_projection = nn.Linear(12, width) if spatial_latent else None

        # Preserve the initialization of 000017 until replacing the output layer.
        if volume_head:
            self.patch_output = VolumeHead(width, self.channels)
        # The decoder uses blocks 4, 3, 2, 1 by reference. Both paths update them.
        if tie_transformers:
            self.decoder_blocks = nn.Sequential(*reversed(self.encoder_blocks))

    @staticmethod
    def blocks(width, depth):
        return nn.Sequential(*(nn.TransformerEncoderLayer(
            width, 8, dim_feedforward=4 * width, dropout=0, activation='gelu',
            batch_first=True, norm_first=True,
        ) for _ in range(depth)))

class RGBEncoder(ImageEncoder):
    """Declare the dense and convolutional layers for predicting the latent code."""

    def __init__(self, latent_dim, *, image_side=128, channels=(32, 64, 96, 160, 256), hidden_dim=512):
        nn.Module.__init__(self)
        self.image_side = image_side
        layers = []
        for channels_in, channels_out in zip((3, *channels[:-1]), channels):
            layers.extend((nn.Conv2d(channels_in, channels_out, 3, stride=2, padding=1),
                           nn.GroupNorm(8, channels_out), nn.GELU()))
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((4, 4)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * 4 * channels[-1], hidden_dim), nn.GELU(),
                                  nn.Linear(hidden_dim, latent_dim))
        self.register_buffer('latent_mean', torch.zeros(latent_dim))
        self.register_buffer('latent_scale', torch.ones(latent_dim))


def update_voxel_batch(model, optimizer, rgba, *, mixed_precision, coarse_supervision):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=rgba.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
        code = model.encode(rgba)
        logits, coarse = model.decode_logits(code, return_coarse=True)

    # The spatial output selects the full-resolution loss weights from 000009.
    # No auxiliary loss is applied to that output in this experiment.
    loss = reconstruction_loss(logits.float(), rgba, coarse.float(),
                               coarse_supervision=coarse_supervision)
    loss.backward()
    optimizer.step()
    return loss


def update_image_batch(model, optimizer, image, target_code):
    optimizer.zero_grad(set_to_none=True)
    predicted_code = model.standardized_latent(image)
    loss = F.mse_loss(predicted_code, target_code)
    loss.backward()
    optimizer.step()
    return loss


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args(argv)
    voxel_output = args.output / 'voxel2voxel'
    image_output = args.output / 'image2voxel'
    if args.report_only:
        for output in (voxel_output, image_output):
            print(build_standard_report(output))
        comparison(args.output, args.device)
        return

    voxel_checkpoint = voxel_output / 'checkpoint.pt'
    image_checkpoint = image_output / 'checkpoint.pt'
    if not (args.resume and (voxel_output / 'standard_report_format.html').is_file()):
        voxel_checkpoint = voxel2voxel(
            voxels=FILLED_VOXELS, output=voxel_output, architecture=VOXEL_ARCHITECTURE,
            epochs=6, batch_size=4, device=args.device, workers=args.workers,
            no_coarse_supervision=True, model_factory=VoxelModel, train_batch=update_voxel_batch,
            resume=args.resume and voxel_checkpoint.is_file(),
        )
    if not (args.resume and (image_output / 'standard_report_format.html').is_file()):
        image2voxel(
            voxels=FILLED_VOXELS, output=image_output, voxel_checkpoint=voxel_checkpoint,
            architecture=IMAGE_ARCHITECTURE, epochs=20, batch_size=16, device=args.device,
            workers=args.workers, encoder_factory=RGBEncoder, train_batch=update_image_batch,
            resume=args.resume and image_checkpoint.is_file(),
        )
    comparison(args.output, args.device)


if __name__ == '__main__':
    main()
