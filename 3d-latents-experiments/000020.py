"""Train a token at every voxel with shared local attention and global cross-attention."""
import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from blocks import ROOT, build_standard_report, image2voxel, voxel2voxel
from dataset import FILLED_VOXELS
from image_to_latent import ImageEncoder
from volume_comparison import comparison
from model import reconstruction_loss

sys.path.insert(0, str(ROOT / 'scripts'))
from experiment_retention import project_data, publish_experiment, reset_experiment

OUTPUT = project_data('3d-latents') / 'experiment'
VOXEL_ARCHITECTURE = dict(kind='voxel_attention', latent_dim=1024)
IMAGE_ARCHITECTURE = dict(image_side=128, channels=(32, 64, 96, 160, 256), hidden_dim=512)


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
        logits = model.decode_logits(code)

    loss = reconstruction_loss(logits.float(), rgba, fine_rgba=True)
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
    parser.add_argument('--accept', action='store_true', help='Promote the completed reusable experiment after evaluation')
    args = parser.parse_args(argv)
    rolling = args.output.resolve() == OUTPUT.resolve()
    if args.accept and not rolling:
        parser.error('--accept applies to the reusable experiment')
    if args.accept:
        required = [args.output/'report.html'] + [
            args.output/stage/file for stage in ('voxel2voxel', 'image2voxel')
            for file in ('checkpoint.pt', 'scores.json', 'standard_report_format.html')]
        if not all(path.is_file() for path in required):
            parser.error('Evaluate the reusable experiment before accepting it')
        publish_experiment(args.output, 'report.html', accepted=True)
        return
    if rolling and not args.resume and not args.report_only:
        reset_experiment(args.output)
    voxel_output = args.output / 'voxel2voxel'
    image_output = args.output / 'image2voxel'
    if args.report_only:
        for output in (voxel_output, image_output):
            print(build_standard_report(output))
        comparison(args.output, args.device, run='000020')
        return

    voxel_checkpoint = voxel_output / 'checkpoint.pt'
    image_checkpoint = image_output / 'checkpoint.pt'
    if not (args.resume and voxel_checkpoint.is_file() and (voxel_output / 'standard_report_format.html').is_file()):
        voxel_checkpoint = voxel2voxel(
            voxels=FILLED_VOXELS, output=voxel_output, architecture=VOXEL_ARCHITECTURE,
            epochs=6, batch_size=4, device=args.device, workers=args.workers,
            no_coarse_supervision=True, train_batch=update_voxel_batch,
            resume=args.resume and voxel_checkpoint.is_file(),
        )
    if not (args.resume and image_checkpoint.is_file() and (image_output / 'standard_report_format.html').is_file()):
        image2voxel(
            voxels=FILLED_VOXELS, output=image_output, voxel_checkpoint=voxel_checkpoint,
            architecture=IMAGE_ARCHITECTURE, epochs=20, batch_size=16, device=args.device,
            workers=args.workers, encoder_factory=RGBEncoder, train_batch=update_image_batch,
            resume=args.resume and image_checkpoint.is_file(),
        )
    comparison(args.output, args.device, run='000020')
    if rolling:
        publish_experiment(args.output, 'report.html', accepted=False)


if __name__ == '__main__':
    main()
