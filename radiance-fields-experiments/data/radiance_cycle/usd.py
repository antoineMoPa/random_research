"""USD mesh/material adapter adapted from the local Sand3D ingestion scripts.

Kept here so this experiment does not depend on uncommitted acquisition code.
Only authored PreviewSurface or display colors are supported; unsupported
appearance is rejected instead of silently substituting a gray target.
"""
from pxr import Usd
import trimesh
from enum import IntEnum

import numpy as np
from pxr import UsdGeom, UsdShade


class ColorSource(IntEnum):
    FALLBACK = 0
    MATERIAL = 1
    DISPLAY_COLOR = 2
    UNSUPPORTED_SHADER = 3


FALLBACK_RGBA = np.array([0.18, 0.18, 0.18, 1.0])


def linear_rgb_to_srgb(values):
    values = np.clip(values, 0, 1)
    return np.where(values <= 0.0031308, values * 12.92,
                    1.055 * np.power(values, 1 / 2.4) - 0.055)


def material_rgba(material, cache):
    if not material:
        return FALLBACK_RGBA, ColorSource.FALLBACK, []
    key = str(material.GetPath())
    if key in cache:
        return cache[key]
    shader, _, _ = material.ComputeSurfaceSource()
    rgba = FALLBACK_RGBA.copy()
    source, warnings = ColorSource.FALLBACK, []
    if shader:
        kind = shader.GetIdAttr().Get()
        diffuse = shader.GetInput('diffuseColor')
        if kind != 'UsdPreviewSurface' or (diffuse and diffuse.HasConnectedSource()):
            source = ColorSource.UNSUPPORTED_SHADER
            warnings.append(f'Unsupported color shader/texture connection: {shader.GetPath()}')
        elif diffuse and diffuse.Get() is not None:
            rgba[:3] = diffuse.Get()
            source = ColorSource.MATERIAL
        opacity = shader.GetInput('opacity')
        if opacity and opacity.HasConnectedSource():
            warnings.append(f'Unsupported opacity connection: {shader.GetPath()}')
        elif opacity and opacity.Get() is not None:
            rgba[3] = opacity.Get()
    result = (np.clip(rgba, 0, 1), source, warnings)
    cache[key] = result
    return result


def primvar_corners(primvar, triangles, face_ids):
    if not primvar or not primvar.HasAuthoredValue():
        return None
    values = np.asarray(primvar.ComputeFlattened(), dtype=np.float64)
    if values.size == 0:
        return None
    interpolation = str(primvar.GetInterpolation())
    if interpolation == 'constant':
        return np.broadcast_to(values[0], (len(triangles), 3) + values.shape[1:]).copy()
    if interpolation in ('vertex', 'varying'):
        return values[triangles]
    if interpolation == 'uniform':
        return np.repeat(values[face_ids, None], 3, axis=1)
    if interpolation == 'faceVarying':
        return values.reshape((-1, 3) + values.shape[1:])[face_ids]
    raise ValueError(f'Unsupported primvar interpolation: {interpolation}')


def mesh_surface_attributes(mesh, triangles, face_ids, cache):
    """Return (faces, corners, rgba) and per-corner color provenance codes."""
    material, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
    rgba, source, warnings = material_rgba(material, cache)
    warnings = list(warnings)
    colors = np.broadcast_to(rgba, (len(triangles), 3, 4)).copy()
    sources = np.full((len(triangles), 3), source, dtype=np.uint8)
    if source == ColorSource.FALLBACK:
        display = primvar_corners(mesh.GetDisplayColorPrimvar(), triangles, face_ids)
        if display is not None:
            colors[:, :, :3] = display
            sources[:] = ColorSource.DISPLAY_COLOR
        opacity = primvar_corners(mesh.GetDisplayOpacityPrimvar(), triangles, face_ids)
        if opacity is not None:
            colors[:, :, 3] = opacity
    # Material bindings on geometry subsets override the enclosing mesh binding.
    for subset in UsdShade.MaterialBindingAPI(mesh.GetPrim()).GetMaterialBindSubsets():
        subset_material, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
        subset_rgba, subset_source, subset_warnings = material_rgba(subset_material, cache)
        mask = np.isin(face_ids, np.asarray(subset.GetIndicesAttr().Get(), dtype=int))
        colors[mask] = subset_rgba
        sources[mask] = subset_source
        warnings.extend(subset_warnings)
    return np.clip(colors, 0, 1), sources, warnings


def read_usd_mesh(path):
    stage = Usd.Stage.Open(str(path), load=Usd.Stage.LoadAll)
    if stage is None:
        raise ValueError(f'Cannot open USD stage: {path}')
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    vertices, faces, colors, color_sources = [], [], [], []
    material_cache, appearance_warnings = {}, set()
    count = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if mesh.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if not len(counts):
            continue
        if np.any(counts != 3):
            raise ValueError(f'Expected published triangulated meshes: {prim.GetPath()}')
        if len(indices) != len(counts) * 3 or np.any(indices < 0) or np.any(indices >= len(points)):
            raise ValueError(f'Invalid face indices: {prim.GetPath()}')
        face_ids = np.arange(len(counts))
        if mesh.GetHoleIndicesAttr().Get():
            keep = np.ones(len(counts), dtype=bool)
            keep[np.asarray(mesh.GetHoleIndicesAttr().Get(), dtype=int)] = False
            triangles = indices.reshape(-1, 3)[keep]
            face_ids = face_ids[keep]
        else:
            triangles = indices.reshape(-1, 3)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        world = points @ matrix[:3, :3] + matrix[3, :3]
        if not len(triangles):
            continue
        rgba, provenance, warnings = mesh_surface_attributes(mesh, triangles, face_ids, material_cache)
        # Split face corners so material boundaries and face-varying colors stay sharp.
        expanded = world[triangles].reshape(-1, 3)
        vertices.append(expanded)
        faces.append(np.arange(len(expanded)).reshape(-1, 3) + count)
        colors.append(rgba.reshape(-1, 4))
        color_sources.append(provenance.reshape(-1))
        appearance_warnings.update(warnings)
        count += len(expanded)
    if not faces:
        raise ValueError('USD stage has no visible triangle meshes')
    result = trimesh.Trimesh(np.concatenate(vertices), np.concatenate(faces), process=False)
    result.remove_unreferenced_vertices()
    result.metadata['rgba_linear'] = np.concatenate(colors)
    result.metadata['color_source'] = np.concatenate(color_sources)
    result.metadata['appearance_warnings'] = sorted(appearance_warnings)
    default = stage.GetDefaultPrim()
    roots = [p for p in stage.GetPseudoRoot().GetChildren() if p.IsA(UsdGeom.Xform)]
    result.metadata['scene_label'] = str(default.GetName()) if default else str(roots[0].GetName()) if roots else ''
    if not np.isfinite(result.vertices).all() or result.extents.max() <= 0:
        raise ValueError('Mesh has non-finite or degenerate bounds')
    return result, UsdGeom.GetStageMetersPerUnit(stage), str(UsdGeom.GetStageUpAxis(stage))
