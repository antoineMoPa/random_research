"""Print the commands to run from radiance-fields-experiments. No checkpoints in Git.

Start with both baseline bundles installed. --atlas also prints Atlas-128
training and data preparation. For an older local pool rerun catalog and
audit --select so all 96 additional evaluation objects are in its manifest.
"""

import argparse
from ..audit import commands as atlas_commands


def commands(atlas=False, ablate=True):
    if atlas:
        yield from atlas_commands("appearance")[:-1]
    prefix = "python -m precision.atlas.views."
    for module in (
        "panel",
        "codec",
        "generator --latent",
        "adapter",
        "volume",
        "expand",
        "expand --adapt",
        "fusion",
        "joint",
    ):
        yield prefix + module
    if ablate:
        for module in ("generator", "warp", "adversarial", "sharpen", "denoise", "detail"):
            yield prefix + module
        for name, model, label, extra in (
            ("latent4500", "latent-4500", "Early latents", "--mix .35"),
            ("latentfull", "latent", "Latents", "--mix .35"),
            ("codes", "latent", "Latent previews", "--adapter adapter"),
            ("rgbfull", "rgb", "Direct RGB", "--mix .35"),
            ("warpfull", "warp", "Reprojection", "--mix .35"),
            ("patch", "warpgan", "Patch critic", "--mix .35"),
            ("surfacefull", "surface", "Shared surface", "--mix .35"),
            ("pointsfull", "points", "Expanded", "--mix .35"),
            ("adapted", "surfaceplus", "Adapted surface", "--mix .35"),
            ("combined", "surfaceplus", "Adapted surface", "--adapter fusion"),
            ("sharp", "surfacesharp", "Sharp surface", "--mix .35"),
            ("diffuse", "diffusion", "Diffusion", "--temperature .85 --mix .35"),
            ("cool", "diffusion", "Low noise", "--temperature .18 --mix .35"),
            ("contrast", "surfacedetail", "Local contrast", "--mix .35"),
        ):
            yield prefix + f"check {name} --generator {model} --label '{label}' {extra}"
    yield prefix + "check controls --codec --oracle"
    yield prefix + "check jointfull --pipeline joint"
    yield prefix + "check heldout --test --pipeline joint --generator latent --adapter adapter --label 'Direct latents' --oracle"
    yield prefix + "stress"
    yield prefix + "collection"
    yield prefix + "sweep"
    yield prefix + "visibility"
    yield prefix + "neighbors"
    yield prefix + "replication"
    yield prefix + "neighbors --replication"
    yield prefix + "check repeat --test --replication --pipeline joint"
    yield prefix + "select"
    yield "python -m precision.atlas.photos"
    yield "python -m precision.viewer"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--atlas", action="store_true")
    p.add_argument("--minimal", action="store_true")
    args = p.parse_args()
    print("\n".join(commands(args.atlas, not args.minimal)))
