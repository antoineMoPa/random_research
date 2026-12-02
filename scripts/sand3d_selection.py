"""Select source-colored, visibly chromatic geometry for training and QA."""
import numpy as np

from sand3d_materials import ColorSource

MIN_CHANNEL_SPREAD = 12  # sRGB bytes: tolerate tiny differences in near-neutral materials.
MIN_CHROMATIC_FRACTION = .01
MIN_AUTHORED_FRACTION = .99


def color_statistics(rgb, alpha, sources, surface_mask=None, weights=None):
    count = len(rgb)
    visible = np.asarray(alpha) > 0
    if surface_mask is not None:
        visible &= np.asarray(surface_mask, dtype=bool)
    mass = np.ones(count) if weights is None else np.asarray(weights, dtype=float)
    mass = mass * visible
    total = float(mass.sum())
    known = np.isin(sources, [ColorSource.MATERIAL, ColorSource.DISPLAY_COLOR])
    chromatic = np.ptp(np.asarray(rgb, dtype=np.int16), axis=1) >= MIN_CHANNEL_SPREAD
    coverage = float(mass[known].sum() / total) if total else 0.
    fraction = float(mass[known & chromatic].sum() / total) if total else 0.
    reason = ('no_visible_surface' if not total else
              'missing_source_color' if coverage < MIN_AUTHORED_FRACTION else
              'gray_or_negligible_color' if fraction < MIN_CHROMATIC_FRACTION else 'accepted')
    return dict(accepted=reason == 'accepted', reason=reason,
                authored_color_fraction=coverage, chromatic_fraction=fraction)


def selection_policy():
    return dict(min_channel_spread=MIN_CHANNEL_SPREAD,
                min_chromatic_fraction=MIN_CHROMATIC_FRACTION,
                min_authored_fraction=MIN_AUTHORED_FRACTION)
