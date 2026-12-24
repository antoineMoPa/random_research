"""Shared image/voxel latent and a compact decoder with optional generated views."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from novel_view import ViewGenerator, pose, pipeline, OUT
from novel_view_quantize import encode_latent, decode_latent


EXPERIMENT = OUT.parent / "compact-latent"
GLOBAL_SIZE = 2048
WORLD_SIZE = 16 * 16**3
LATENT_SIZE = GLOBAL_SIZE + WORLD_SIZE
GENERATOR_FLAGS = ("pose_film", "geometric", "composite", "source_pose", "pixel_lift")


def offset_cameras(anchor, count=12, layout="rings"):
    """Relative orthographic views, with elevation offsets from the observed camera."""
    if not 1 <= count <= 32:
        raise ValueError("Generated view count must be between 1 and 32")
    yaw, pitch = anchor
    cameras = []
    if layout == 'rings' and count % 2 == 0:
        pattern = [(360 * i / (count // 2), elevation) for elevation in (-30, 30) for i in range(count // 2)]
    elif layout == 'staggered':
        pattern = [(360 * i / count, -30 if i % 2 == 0 else 30) for i in range(count)]
    elif layout == 'orbit':
        pattern = [(360 * i / count, 0) for i in range(count)]
    elif layout == 'near' and count % 2 == 0:
        half=count//2
        pattern = [(90*i/half,0) for i in range(-half,half+1) if i]
    else:
        raise ValueError("Use an even count for rings or near, or choose staggered or orbit")
    for azimuth, elevation in pattern:
        y, p = yaw + azimuth, pitch + elevation
        if p > 90:
            y, p = y + 180, 180 - p
        elif p < -90:
            y, p = y + 180, -180 - p
        cameras.append((y % 360, p))
    return tuple(cameras)


def generator_from_checkpoint(path=OUT / "generator.pt"):
    saved = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    generator = ViewGenerator(**{key: saved.get(key, False) for key in GENERATOR_FLAGS})
    generator.load_state_dict(saved["state"], assign=True)
    return generator


class ProjectedViewFeatures(nn.Module):
    """Shared image encoder and camera-aligned mean/max over a variable view set."""

    def __init__(self, latent_input=False, query=False):
        super().__init__()
        if latent_input:
            self.encoder = nn.Sequential(nn.Conv2d(16, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 16, 3, padding=1), nn.SiLU())
        else:
            self.encoder = nn.Sequential(
                nn.Conv2d(4, 24, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(24, 16, 3, stride=2, padding=1), nn.SiLU(),
            )
        self.camera = nn.Linear(8, 16)
        self.confidence = nn.Conv2d(16, 1, 1)
        if query:
            self.query = nn.Conv3d(32,16,1)
            nn.init.zeros_(self.query.weight)
            nn.init.zeros_(self.query.bias)
        axis = torch.linspace(-1, 1, 16)
        xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
        self.register_buffer("xyz", xyz.reshape(-1, 3), persistent=False)
        self.merge = nn.Sequential(nn.Conv3d(32, 32, 3, padding=1), nn.SiLU(),
                                   nn.Conv3d(32, 32, 1))
        nn.init.zeros_(self.merge[-1].weight)
        nn.init.zeros_(self.merge[-1].bias)

    def forward(self, images, cameras, context):
        batch, views = images.shape[:2]
        coordinates = pose(cameras, images.device)
        features = self.encoder(images.flatten(0, 1).movedim(-1, 1))
        conditions = self.camera(coordinates).repeat(batch, 1)[..., None, None]
        features = features + conditions
        values = torch.cat((features, self.confidence(features)), 1).float()
        sy, cy, sp, cp = coordinates[:, :4].unbind(1)
        right = torch.stack((cy, torch.zeros_like(sy), -sy), -1)
        up = torch.stack((-sy * sp, cp, -cy * sp), -1)
        grid = torch.stack((self.xyz @ right.T, self.xyz @ up.T), -1).transpose(0, 1) / 1.08
        lifted = F.grid_sample(values, grid[:, :, None].repeat(batch, 1, 1, 1), align_corners=False)
        lifted = lifted.reshape(batch, views, 17, 16, 16, 16)
        features, logits = lifted[:, :, :16], lifted[:, :, 16:]
        if hasattr(self,"query"):
            query = self.query(context).float()[:,None]
            logits = logits + (features * query).sum(2,keepdim=True) * .25
        weights = logits.softmax(1)
        return self.merge(torch.cat(((weights * features).sum(1), features.amax(1)), 1))


class CompactLatent(nn.Module):
    """One latent representation for observed RGB, voxel fields and both decoders."""

    def __init__(self, generator, spatial_detail=False, source_detail=False, view_latent_detail=False, latent_channels=16, view_count=12, view_layout="rings", gated_views=False, latent_patch=1, query_views=False):
        super().__init__()
        self.generator = generator
        if latent_patch not in (1,2,4) or not 1 <= latent_channels <= 16:
            raise ValueError("Use 1–16 effective latent channels and a patch side of 1, 2 or 4")
        offset_cameras(pipeline.ISO, view_count, view_layout)
        self.view_count = view_count
        self.view_layout = view_layout
        self.latent_channels = latent_channels
        self.latent_patch = latent_patch
        self.latent_shape = (latent_channels * latent_patch**3, *((16//latent_patch,)*3))
        self.latent_size = GLOBAL_SIZE + latent_channels * 16**3
        if latent_channels != 16 or latent_patch != 1:
            self.latent_compress = nn.Conv3d(16, self.latent_shape[0], latent_patch, stride=latent_patch)
            if latent_patch == 1:
                self.latent_expand = nn.Conv3d(latent_channels, 16, 1)
            else:
                self.latent_expand = nn.ConvTranspose3d(self.latent_shape[0], 16, latent_patch, stride=latent_patch)
        self.spatial_detail = spatial_detail
        self.source_detail = source_detail
        self.view_latent_detail = view_latent_detail
        self.gated_views = gated_views
        self.query_views = query_views
        self.source_weight = nn.Linear(GLOBAL_SIZE + 8, 1)
        nn.init.zeros_(self.source_weight.weight)
        nn.init.zeros_(self.source_weight.bias)
        if source_detail:
            self.source_confidence = nn.Sequential(nn.Conv3d(24, 16, 1), nn.SiLU(), nn.Conv3d(16, 1, 1))
            self.source_residual = nn.Sequential(nn.Conv3d(32, 32, 3, padding=1), nn.SiLU(), nn.Conv3d(32, 16, 1))
            nn.init.zeros_(self.source_residual[-1].weight)
            nn.init.zeros_(self.source_residual[-1].bias)

        self.field_stem = nn.Sequential(
            nn.Conv3d(4, 8, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv3d(8, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv3d(32, 32, 3, padding=1), nn.SiLU(),
        )
        self.field_global = nn.Sequential(nn.AdaptiveAvgPool3d(4), nn.Flatten(),
                                          nn.Linear(2048, GLOBAL_SIZE), nn.LayerNorm(GLOBAL_SIZE), nn.SiLU())
        self.field_world = nn.Conv3d(32, 16, 1)
        nn.init.zeros_(self.field_world.weight)
        nn.init.zeros_(self.field_world.bias)
        self.seed = nn.Sequential(nn.Linear(GLOBAL_SIZE, 32*8**3), nn.SiLU(),
                                  nn.Unflatten(1, (32, 8, 8, 8)),
                                  nn.ConvTranspose3d(32, 32, 4, stride=2, padding=1), nn.SiLU())
        self.latent_volume = nn.Sequential(nn.Conv3d(48, 32, 3, padding=1), nn.SiLU(),
                                           nn.Conv3d(32, 32, 3, padding=1), nn.SiLU())
        self.view_features = ProjectedViewFeatures(query=query_views)
        if view_latent_detail:
            self.view_latent_features = ProjectedViewFeatures(latent_input=True,query=query_views)
        if gated_views:
            if not view_latent_detail:
                raise ValueError("Gated view fusion requires projected view codes")
            self.view_gate = nn.Sequential(nn.Conv3d(96,16,1), nn.SiLU(), nn.Conv3d(16,2,1))
            nn.init.zeros_(self.view_gate[-1].weight)
            nn.init.zeros_(self.view_gate[-1].bias)
        self.upsample = nn.Sequential(
            nn.ConvTranspose3d(32, 16, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv3d(16, 16, 3, padding=1), nn.SiLU(),
            nn.ConvTranspose3d(16, 8, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv3d(8, 4, 3, padding=1),
        )
        with torch.no_grad():
            self.upsample[-1].bias[3] = -3
        if spatial_detail:
            # Each 16³ latent cell retains additional information from its 4³ input patch.
            self.field_patch = nn.Sequential(nn.Conv3d(4, 64, 4, stride=4), nn.SiLU(),
                                             nn.Conv3d(64, 16, 1))
            self.detail_decoder = nn.Sequential(nn.Conv3d(48, 48, 3, padding=1), nn.SiLU(),
                                                 nn.Conv3d(48, 256, 1))
            for layer in (self.field_patch[-1], self.detail_decoder[-1]):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)


    @property
    def image_encoder(self):
        return self.generator.encoder

    def pack(self, features, world):
        if hasattr(self, "latent_compress"):
            world = self.latent_compress(world)
        return torch.cat((features, world.flatten(1)), 1)

    def unpack(self, latent):
        world = latent[:, GLOBAL_SIZE:].reshape(len(latent), *self.latent_shape)
        if hasattr(self, "latent_expand"):
            world = self.latent_expand(world)
        return latent[:, :GLOBAL_SIZE], world

    def encode_images(self, images, cameras):
        """Images are B×N×64×64×3, with N ordered orthographic poses."""
        batch, views = images.shape[:2]
        if images.shape[2:] != (64,64,3) or views != len(cameras) or views < 1:
            raise ValueError("Provide one 64×64 RGB image per source camera")
        coordinates = pose(cameras, images.device).repeat(batch, 1)
        flat = images.flatten(0, 1)
        features = self.generator.encode_source(flat, coordinates)
        world = self.generator.world_features(features, flat, coordinates)
        logits = self.source_weight(torch.cat((features, coordinates), -1)).reshape(batch, views).float()
        weights = logits.softmax(1)
        features = (features.reshape(batch, views, GLOBAL_SIZE) * weights[..., None]).sum(1)
        source_worlds = world.reshape(batch, views, 16, 16, 16, 16)
        world = (source_worlds * weights[..., None,None,None,None]).sum(1)
        if self.source_detail and views > 1:
            camera_features = coordinates[..., None, None, None].expand(-1, -1, 16, 16, 16)
            scores = self.source_confidence(torch.cat((source_worlds.flatten(0, 1), camera_features), 1)).reshape(batch, views, 1, 16, 16, 16)
            spatial_weights = (scores.float() + logits[..., None, None, None, None]).softmax(1)
            pooled = torch.cat(((source_worlds * spatial_weights).sum(1), source_worlds.amax(1)), 1)
            world = world + self.source_residual(pooled)
        return self.pack(features, world)

    def image_code(self, image):
        return self.encode_images(image[:, None], [pipeline.ISO])

    def encode(self, field):
        spatial = self.field_stem(field.movedim(-1, 1))
        global_code = self.field_global(spatial)
        world = self.generator.world_grid(global_code) + self.field_world(spatial)
        if self.spatial_detail:
            world = world + self.field_patch(field.movedim(-1, 1))
        return self.pack(global_code, world)

    def novel_view_codes(self, latent, cameras):
        global_code, world = self.unpack(latent)
        batch, count = len(latent), len(cameras)
        coordinates = pose(cameras, latent.device).repeat(batch, 1)
        expanded_global = global_code[:, None].expand(-1, count, -1).flatten(0, 1)
        expanded_world = world[:, None].expand(-1, count, -1, -1, -1, -1).flatten(0, 1)
        view_latents = self.generator.condition_features(expanded_global, coordinates, expanded_world)
        return view_latents.unflatten(0, (batch, count))

    def render_view_codes(self, view_codes):
        return self.generator.render(view_codes.flatten(0, 1)).unflatten(0, view_codes.shape[:2])

    def novel_views(self, latent, cameras):
        return self.render_view_codes(self.novel_view_codes(latent, cameras))

    def decode(self, latent, candidate_images=None, cameras=None, candidate_latents=None, latent_cameras=None):
        global_code, world = self.unpack(latent)
        volume = self.latent_volume(torch.cat((self.seed(global_code), world), 1))
        rgb = codes = None
        if candidate_images is not None:
            if cameras is None or candidate_images.shape[1] != len(cameras):
                raise ValueError("Generated images must have matching poses")
            rgb = self.view_features(candidate_images,cameras,volume)
        if candidate_latents is not None:
            latent_cameras = cameras if latent_cameras is None else latent_cameras
            if not self.view_latent_detail or latent_cameras is None or candidate_latents.shape[1] != len(latent_cameras):
                raise ValueError("Projected view latents require a compatible decoder and matching poses")
            codes = self.view_latent_features(candidate_latents.movedim(2,-1),latent_cameras,volume)
        if self.gated_views and (rgb is not None or codes is not None):
            rgb = torch.zeros_like(volume) if rgb is None else rgb
            codes = torch.zeros_like(volume) if codes is None else codes
            weights = 2 * self.view_gate(torch.cat((volume,rgb,codes),1)).sigmoid()
            volume = volume + rgb * weights[:,0:1] + codes * weights[:,1:2]
        else:
            if rgb is not None:
                volume = volume + rgb
            if codes is not None:
                volume = volume + codes

        logits = self.upsample(volume).float()
        if self.spatial_detail:
            patches = self.detail_decoder(torch.cat((volume, world), 1))
            # Channel-to-space interleaves 4×4×4 subvoxel positions in each cell.
            detail = patches.reshape(-1, 4, 4, 4, 4, 16, 16, 16).permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(-1, 4, 64, 64, 64)
            logits = logits + detail.float()
        return logits.sigmoid().movedim(1, -1)

    def candidate_cameras(self, anchor=None):
        return offset_cameras(pipeline.ISO if anchor is None else anchor, self.view_count, self.view_layout)

    def reconstruct(self, latent, with_views=False, anchor=None, view_mode="both", view_bits=None, cameras=None):
        if not with_views:
            return self.decode(latent)
        cameras = self.candidate_cameras(anchor) if cameras is None else cameras
        view_codes = self.novel_view_codes(latent, cameras)
        if view_bits in (4, 8):
            with torch.no_grad():
                stored, scale = encode_latent(view_codes.detach().float(), view_bits)
                restored = decode_latent(stored, scale, view_bits).to(view_codes.dtype)
            view_codes = view_codes + (restored - view_codes).detach()
        return self.decode_cached_views(latent, view_codes, cameras, view_mode)

    def decode_cached_views(self, latent, view_codes, cameras, mode="both"):
        if mode not in ("both", "images", "latents"):
            raise ValueError("View mode must be both, images or latents")
        if mode == "latents" and not self.view_latent_detail:
            raise ValueError("Checkpoint has no projected view-latent decoder")
        images = self.render_view_codes(view_codes) if mode != "latents" else None
        codes = view_codes if self.view_latent_detail and mode != "images" else None
        return self.decode(latent, images, cameras, candidate_latents=codes)

    def image_field(self, image):
        return self.reconstruct(self.image_code(image), getattr(self, "with_views", False))


def load_compact(path, device="cuda", with_views=None):
    saved = torch.load(Path(path), weights_only=True, mmap=True, map_location="cpu")
    # The compact checkpoint includes its complete reused generator. The first
    # V7-derived trial used all five flags, before recording them explicitly.
    config = saved.get('generator_config', dict.fromkeys(GENERATOR_FLAGS, True))
    model = CompactLatent(ViewGenerator(**config), spatial_detail=saved.get("spatial_detail", False), source_detail=saved.get("source_detail", False), view_latent_detail=saved.get("view_latent_detail", False), latent_channels=saved.get("latent_channels", 16),
                          view_count=saved.get("view_count", 12), view_layout=saved.get("view_layout", "rings"), gated_views=saved.get("gated_views",False), latent_patch=saved.get("latent_patch",1),
                          query_views=saved.get("query_views",False))
    model.load_state_dict(saved['state'], assign=True)
    model.with_views = saved['with_views'] if with_views is None else with_views
    return model.to(device, dtype=torch.float32).eval().requires_grad_(False)


def export_compact(checkpoint, output):
    """Save the self-contained common-latent model in FP16 for inference."""
    saved = torch.load(Path(checkpoint), weights_only=True, mmap=True, map_location='cpu')
    state = {key: value.half() if value.is_floating_point() else value for key, value in saved['state'].items()}
    pending = Path(output).with_suffix('.pending')
    torch.save(dict(saved, state=state, precision='float16', source_checkpoint=pipeline.training.digest(Path(checkpoint))), pending)
    pending.replace(output)
