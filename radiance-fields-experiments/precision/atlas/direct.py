"""End-to-end multi-view 128³ prediction. No coarse model or ground truth at inference."""

import torch
from torch import nn
from torch.nn import functional as F
from .scenes import BG, basis


def conv(c, d, stride=1, dim=3):
    layer = nn.Conv3d if dim == 3 else nn.Conv2d
    return nn.Sequential(layer(c, d, 3, stride, padding=1, bias=False), nn.GroupNorm(4, d), nn.SiLU())


class ImagePyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(conv(8, 16, dim=2), conv(16, 16, dim=2))
        self.reduce = nn.Sequential(conv(16, 24, 2, 2), conv(24, 32, 2, 2), conv(32, 32, 1, 2))
        self.global_maps = nn.Sequential(
            conv(32, 48, 2, 2),
            conv(48, 64, 2, 2),
            conv(64, 64, 1, 2),
            conv(64, 64, 1, 2),
            nn.Conv2d(64, 16, 1),
        )
        self.spatial = nn.Sequential(conv(48, 32, dim=2), nn.Conv2d(32, 12, 1))
        self.details = nn.Conv2d(16, 4, 1)

    def forward(self, x):
        high = x - F.avg_pool2d(x, 5, 1, 2)
        f = self.local(torch.cat([x, high], 1))
        low = self.reduce(f)
        context = F.interpolate(
            self.global_maps(low), size=low.shape[-2:], mode="bilinear", align_corners=False
        )
        planes = self.spatial(torch.cat([low, context], 1))
        return planes.float(), self.details(f).float()


def expand_children(x):
    b, c, h, w, d = x.shape
    return (
        x.view(b, c // 8, 2, 2, 2, h, w, d)
        .permute(0, 1, 5, 2, 6, 3, 7, 4)
        .reshape(b, c // 8, h * 2, w * 2, d * 2)
    )


class Direct(nn.Module):
    """Fuse local rays at 64³ then predict eight independently supervised child samples."""

    def __init__(self):
        super().__init__()
        self.encoder = ImagePyramid()
        self.ray = nn.Sequential(nn.Conv3d(24, 24, 1), nn.SiLU(), nn.Conv3d(24, 16, 1))
        self.hi = nn.Sequential(conv(40, 24), conv(24, 24))
        self.mid = nn.Sequential(conv(24, 32, 2), conv(32, 32))
        self.low = nn.Sequential(conv(32, 48, 2), conv(48, 48))
        self.core = nn.Sequential(conv(48, 64, 2), conv(64, 64), conv(64, 64))
        self.up1 = nn.Sequential(conv(112, 48), conv(48, 32))
        self.up2 = nn.Sequential(conv(64, 32), conv(32, 24))
        self.up3 = nn.Sequential(conv(48, 32), conv(32, 24))
        self.final = nn.Conv3d(24, 8 * 2 + 8, 1)
        nn.init.zeros_(self.final.bias)
        t = torch.linspace(-1, 1, 128)
        t = t.reshape(64, 2).mean(-1)
        self.register_buffer(
            "xyz", torch.stack(torch.meshgrid(t, t, t, indexing="ij"), 0).reshape(3, -1), persistent=False
        )

    def fuse(self, planes, details, x, rot):
        n = len(planes)
        proj = rot @ self.xyz
        grid = (proj[:, :2] / 1.08).transpose(1, 2).unsqueeze(2)

        def sample(im):
            return F.grid_sample(im, grid, align_corners=False).squeeze(-1)

        local = sample(planes)
        small = sample(F.avg_pool2d(x, 4))
        front = rot[:, 2, :, None]
        pos = proj[:, 2:3]
        v = torch.cat([local, small, pos, front.expand(-1, -1, len(pos[0, 0])), sample(details)], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            ray = self.ray(v.view(n, 24, 64, 64, 64).contiguous(memory_format=torch.channels_last_3d))
        lower = small[:, 3:].amin(0)
        extra = torch.cat([small.mean(0), lower, self.xyz], 0).view(1, 8, 64, 64, 64)
        joint = torch.cat([ray.mean(0, keepdim=True).float(), ray.amax(0, keepdim=True).float(), extra], 1)
        return joint.contiguous(memory_format=torch.channels_last_3d), small

    def volume(self, x):
        a = self.hi(x)
        b = self.mid(a)
        c = self.low(b)
        d = self.core(c)

        def join(left, right):
            return torch.cat([left, F.interpolate(right, scale_factor=2, mode="nearest")], 1)

        return self.final(self.up3(join(a, self.up2(join(b, self.up1(join(c, d))))))).float()

    def project_color(self, images, rot, out, small):
        n = len(images)
        children = expand_children(out[:, :16])
        # Learned normal selects measured radiance. Empty projections get no vote.
        normal = out[:, 16:19].reshape(3, -1)
        residual = out[:, 19:22].reshape(3, -1)
        visibility = out[:, 22:23].reshape(1, -1)
        correction = out[:, 23:24].reshape(1, -1)
        facing = rot[:, 2] @ normal
        weights = (facing * 2 + torch.log(small[:, 3] + 0.02)).softmax(0).view(n, 1, 64, 64, 64)
        alpha_support = small[:, 3:4].mean(0).reshape(1, 1, 64, 64, 64)
        # Sample the original high-resolution colors only once, in bounded groups.
        t = torch.linspace(-1, 1, 128, device=out.device)
        xyz = torch.stack(torch.meshgrid(t, t, t, indexing="ij"), 0).reshape(3, -1)
        rgb_mass = opacity = 0
        for start in range(0, n, 3):
            part = slice(start, start + 3)
            rays = (rot[part, :2] @ xyz / 1.08).transpose(1, 2).unsqueeze(2)
            pixel = F.grid_sample(images[part], rays, align_corners=False).view(-1, 4, 128, 128, 128)
            w = F.interpolate(weights[part], scale_factor=2, mode="nearest") * pixel[:, 3:]
            rgb_mass = rgb_mass + (pixel[:, :3] * w).sum(0, keepdim=True)
            opacity = opacity + w.sum(0, keepdim=True)
        confidence = opacity / (opacity + 0.025)
        mix = F.interpolate(visibility.reshape(1, 1, 64, 64, 64), scale_factor=2, mode="nearest")
        gate = (mix + 2).sigmoid() * confidence
        synth = F.interpolate(
            residual.reshape(1, 3, 64, 64, 64), scale_factor=2, mode="trilinear", align_corners=True
        )
        radiance = rgb_mass / opacity.clamp_min(0.01)
        rgb = torch.lerp(synth.sigmoid(), radiance, gate) + 0.12 * children[:, 1:2].tanh()
        support = F.interpolate(alpha_support, scale_factor=2, mode="nearest")
        bias = F.interpolate(correction.reshape(1, 1, 64, 64, 64), scale_factor=2, mode="nearest")
        logits = children[:, :1] + bias - 4.4 + 6 * (support - 1)
        return torch.cat([rgb.clamp(0, 1), logits.sigmoid()], 1).movedim(1, -1)

    def forward(self, rgb, cams):
        x = rgb.movedim(-1, 1)
        mask = ((x - rgb.new_tensor(BG)[None, :, None, None]).abs().amax(1, keepdim=True) * 40).clamp_max(1)
        im = torch.cat([x, mask], 1)
        rot = basis(rgb.new_tensor(cams))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            planes, details = self.encoder(im)
        latent, small = self.fuse(planes, details, im, rot)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            out = self.volume(latent)
        return self.project_color(im, rot, out, small)


def load_direct(path, device="cuda"):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model = Direct()
    model.load_state_dict(saved["state"])
    return model.eval().to(device), saved["step"]
