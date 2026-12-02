"""Map USD PreviewSurface and display primvars to linear RGBA surface attributes."""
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
