"""Mesh loading and reference rendering, copied from the existing SDF notebook.

World coordinates map each asset's longest extent to 1.65 within [-1, 1]^3.
"""
import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector


def normalized_object(spec, mesh, rgba):
    yaw = spec.get('yaw_degrees', 0)
    if yaw:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(yaw), (0, 1, 0)))
    mesh.vertices = (mesh.vertices-mesh.bounds.mean(axis=0)) * (1.65/np.ptp(mesh.vertices,axis=0).max())
    return dict(spec=spec, mesh=mesh, rays=RayMeshIntersector(mesh), rgba=rgba)


def load_object(spec):
    if spec['path'].suffix == '.usda':
        from .usd import read_usd_mesh, linear_rgb_to_srgb, ColorSource
        mesh, _, up_axis = read_usd_mesh(spec['path'])
        provenance = mesh.metadata['color_source']
        if not np.all(np.isin(provenance, [ColorSource.MATERIAL, ColorSource.DISPLAY_COLOR])):
            raise ValueError('USD target contains missing or unsupported material colors')
        rgba = mesh.metadata['rgba_linear'].copy()
        rgba[:, :3] = linear_rgb_to_srgb(rgba[:, :3])
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=np.rint(rgba*255).astype(np.uint8))
        # Explicit world-axis maps preserve handedness and make Y the vertical axis.
        axes = {'Y': np.eye(3), 'Z': np.array([[1,0,0],[0,0,1],[0,-1,0]]),
                'X': np.array([[0,-1,0],[1,0,0],[0,0,1]])}
        mesh.vertices = mesh.vertices @ axes[up_axis].T
        return normalized_object(spec, mesh, mesh.visual.vertex_colors.astype(np.float32)/255)
    scene = trimesh.load_scene(spec['path'], process=False)
    selected = set(spec.get('geometry_names', scene.geometry))
    if not selected or not selected.issubset(scene.geometry):
        raise ValueError(f"Missing selected geometry in {spec['path']}")
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        if name not in selected:
            continue
        geometry = scene.geometry[name]
        visual = geometry.visual  # TextureVisuals.copy() drops custom COLOR_0 data.
        part = geometry.copy()
        if visual.kind == 'vertex':
            rgba = visual.vertex_colors.astype(np.float32) / 255
        else:
            factor = visual.material.baseColorFactor.astype(np.float32) / 255
            rgba = np.broadcast_to(factor, (len(part.vertices), 4)).copy()
            # A GLB can provide COLOR_0 together with a material factor.
            if 'color' in visual.vertex_attributes:
                color = visual.vertex_attributes['color']
                rgba[:, :color.shape[1]] *= color
        rgba[:, :3] = np.where(rgba[:, :3] <= 0.0031308, 12.92*rgba[:, :3], 1.055*rgba[:, :3]**(1/2.4)-0.055)
        part.visual = trimesh.visual.ColorVisuals(mesh=part, vertex_colors=np.round(np.clip(rgba,0,1)*255).astype(np.uint8))
        part.apply_transform(transform)
        parts.append(part)
    mesh = trimesh.util.concatenate(parts)
    if spec['upright'] is not None:
        x,y,z,w = spec['upright']
        mesh.apply_transform(np.linalg.inv(trimesh.transformations.quaternion_matrix([w,x,y,z])))
    return normalized_object(spec, mesh, mesh.visual.vertex_colors.astype(np.float32)/255)


def camera(yaw, pitch):
    a, p = np.deg2rad([yaw, pitch])
    return np.array([np.cos(a), 0, -np.sin(a)]), np.array([-np.sin(a)*np.sin(p), np.cos(p), -np.cos(a)*np.sin(p)]), np.array([-np.sin(a)*np.cos(p), -np.sin(p), -np.cos(a)*np.cos(p)])


def shade_hits(obj, hit, triangle, forward):
    mesh = obj['mesh']
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[triangle], hit)
    normal = (mesh.vertex_normals[mesh.faces[triangle]] * bary[:, :, None]).sum(axis=1)
    normal /= np.maximum(np.sqrt((normal * normal).sum(axis=1, keepdims=True)), 1e-8)
    normal[normal @ (-forward) < 0] *= -1
    light = np.array([-0.4, 0.8, 0.6]) / np.sqrt(1.16)
    halfway = light - forward + 0.0001
    halfway /= np.sqrt(halfway @ halfway)
    diffuse = 0.42 + 0.58 * np.maximum(0, normal @ light)
    specular = 0.18 * np.maximum(0, normal @ halfway) ** 18
    rgba = (obj['rgba'][mesh.faces[triangle]] * bary[:, :, None]).sum(axis=1)
    rgba[:, :3] = np.clip(rgba[:, :3]*diffuse[:, None] + specular[:, None], 0, 1)
    return np.round(rgba*255)/255


def camera_basis(yaw, pitch, roll=0):
    right, up, forward = camera(yaw, pitch)
    if roll:
        angle = np.deg2rad(roll)
        cosine, sine = np.cos(angle), np.sin(angle)
        right, up = cosine * right + sine * up, cosine * up - sine * right
    return np.column_stack((right, up, forward))


def render_mesh(obj, yaw, pitch, side, *, roll=0, camera_transform=None):
    rays = obj['rays']
    basis = camera_basis(yaw, pitch, roll)
    if camera_transform is not None:
        basis = camera_transform @ basis
    right, up, forward = basis.T
    axis = ((np.arange(side) + 0.5)*2/side - 1)*1.08
    u, v = np.meshgrid(axis, axis)
    origins = u.reshape(-1, 1)*right + v.reshape(-1, 1)*up - 3*forward
    triangle, pixel, hit = rays.intersects_id(origins, np.tile(forward, (len(origins), 1)),
        multiple_hits=True, max_hits=64, return_locations=True)
    accumulated = np.zeros((len(origins), 3), dtype=np.float32)
    transmittance = np.ones(len(origins), dtype=np.float32)
    if len(pixel):
        order = np.lexsort((hit @ forward, pixel))
        pixel, hit, triangle = pixel[order], hit[order], triangle[order]
        rgba = shade_hits(obj, hit, triangle, forward)
        _, first, counts = np.unique(pixel, return_index=True, return_counts=True)
        layer = np.arange(len(pixel)) - np.repeat(first, counts)
        for i in range(layer.max()+1):
            rows = np.flatnonzero((layer == i) & (transmittance[pixel] >= 0.01))
            dest = pixel[rows]  # one hit per pixel in this layer
            alpha = rgba[rows, 3]
            accumulated[dest] += (transmittance[dest]*alpha)[:, None]*rgba[rows, :3]
            transmittance[dest] *= 1-alpha
    alpha = 1-transmittance
    rgb = np.divide(accumulated, alpha[:, None], out=np.zeros_like(accumulated), where=alpha[:, None] > 0)
    return np.column_stack((rgb, alpha)).reshape(side, side, 4)
