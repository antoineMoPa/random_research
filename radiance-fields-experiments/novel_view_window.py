"""Run the novel-view fusion ablations sequentially within a hard deadline."""

import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time

from novel_view import CACHE, OUT, update, write_json

HERE = Path(__file__).resolve().parent


def run(name, script, args, deadline):
    if time.time() >= deadline:
        return False
    logs = CACHE / "logs"
    logs.mkdir(exist_ok=True)
    path = logs / f"{name}.log"
    print("Starting", name, flush=True)
    update(
        f"{name} · started",
        "Running on the host GPU. Results will appear after the canonical and fresh-cohort evaluation.",
    )
    command = [sys.executable, str(HERE / script), *args]
    with path.open("w", buffering=1) as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, MPLCONFIGDIR="/tmp/radiance-gpu-matplotlib"),
        )
        while process.poll() is None:
            if time.time() >= deadline:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                update(
                    name,
                    "The five-hour deadline stopped this run. Completed checkpoints and results are retained.",
                )
                return False
            time.sleep(3)
    if process.returncode:
        lines = path.read_text(errors="replace").splitlines()[-12:]
        print("FAILED", name, process.returncode, "\n".join(lines), flush=True)
        update(
            name,
            "The run stopped with an error. The training log has been retained for diagnosis.",
        )
        return False
    print("Finished", name, flush=True)
    return True


def fusion(deadline, generator_label, steps, spatial_steps, modes, spatial_modes, skip_cache=False, resume_spatial=None, spatial_rate=0.0005, skip_carve=False, spatial_orbit_weight=.15, spatial_full_orbit=False, spatial_diverse_backgrounds=False):
    if not skip_cache or modes:
        if not run(
            f"{generator_label}-candidate-cache",
            "novel_view_fusion.py",
            ["cache"],
            deadline,
        ):
            return
        storage = json.loads((OUT / "candidate-storage.json").read_text())
        shutil.copy2(
            OUT / "candidate-storage.json",
            OUT / f"{generator_label}-candidate-storage.json",
        )
        update(
            "Candidate storage measurements",
            f"Six views per source. Full RGBA cache {storage['rgba_cache_bytes']/1e9:.2f} GB and FP16 latent cache {storage['latent_cache_bytes']/1e9:.2f} GB. Each latent is 2,048 bytes, compared with 16,384 bytes of raw RGBA. Sample lossless WebP mean {storage['sample_mean_lossless_webp_bytes']:.0f} bytes per view.",
        )
    for mode in modes:
        label = f"{generator_label}-fusion-{mode}"
        if run(
            label,
            "novel_view_fusion.py",
            ["fit", "--mode", mode, "--steps", str(steps)],
            deadline,
        ):
            run(
                f"{label}-evaluation",
                "novel_view_fusion.py",
                ["evaluate", "--label", label, "--modes", mode],
                deadline,
            )
    for mode in spatial_modes:
        label = f"{generator_label}-spatial-{mode}"
        options = [mode, "--steps", str(spatial_steps), "--rate", str(spatial_rate), "--orbit-weight", str(spatial_orbit_weight)]
        if spatial_full_orbit:
            options.append("--full-orbit")
        if spatial_diverse_backgrounds:
            options.append("--diverse-backgrounds")
        if resume_spatial:
            previous = Path(resume_spatial) / f"spatial-{mode}.pt"
            if previous.exists(): options += ["--resume", str(previous)]
        if run(
            label,
            "novel_view_spatial.py",
            options,
            deadline,
        ):
            checkpoints=CACHE/'generators';checkpoints.mkdir(exist_ok=True)
            shutil.copy2(OUT/f'spatial-{mode}.pt',checkpoints/f'{generator_label}-spatial-{mode}.pt')
            run(
                f"{label}-evaluation",
                "novel_view_fusion.py",
                ["evaluate", "--label", label, "--spatial", mode],
                deadline,
            )
    if not skip_carve:
        run(f"{generator_label}-silhouette-carving", "novel_view_carve.py", ["--label", generator_label], deadline)


def extras(deadline, label, steps, modes, spatial_modes):
    all_modes = [*modes, *(f"spatial-{m}" for m in spatial_modes)]
    available = [
        m
        for m in all_modes
        if (
            OUT / (f"{m}.pt" if m.startswith("spatial-") else f"fusion-{m}.pt")
        ).is_file()
    ]
    if available:
        run(
            f"{label}-calibration",
            "novel_view_calibrate.py",
            ["--label", f"{label}-calibration", "--modes", *available],
            deadline,
        )
    for mode in ("mean", "spatial-latent"):
        if mode in available:
            run(
                f"{label}-{mode}-quantized",
                "novel_view_quantize.py",
                [mode, "--label", label],
                deadline,
            )
    run(f"{label}-mesh-views", "novel_view_mesh_eval.py", ["--label", label], deadline)
    run(f"{label}-view-noise", "novel_view_noise.py", ["--label", label], deadline)
    run(
        f"{label}-candidate-ensemble",
        "novel_view_ensemble.py",
        ["--label", label],
        deadline,
    )
    for mode in ("control", "rgb", "mean"):
        name = f"{label}-{mode}-direct"
        if run(name, "novel_view_direct.py", [mode, "--steps", str(steps)], deadline):
            run(
                f"{name}-evaluation",
                "novel_view_fusion.py",
                ["evaluate", "--label", name, "--modes", f"{mode}-direct"],
                deadline,
            )
    direct = [
        f"{m}-direct"
        for m in ("control", "rgb", "mean")
        if (OUT / f"fusion-{m}-direct.pt").is_file()
    ]
    if direct:
        run(
            f"{label}-direct-calibration",
            "novel_view_calibrate.py",
            ["--label", f"{label}-direct-calibration", "--modes", *direct],
            deadline,
        )


def generator_phase(args):
    label = args.generator_label
    deadline = args.deadline
    checkpoints = CACHE / "generators"
    checkpoints.mkdir(exist_ok=True)
    parent = checkpoints / f"{label}-parent.pt"
    shutil.copy2(OUT / "generator.pt", parent)
    options = [
        "fit",
        "--resume",
        "--steps",
        str(args.steps),
        "--rate",
        str(args.rate),
        "--detail",
        str(args.detail),
        "--overlap",
        str(args.overlap),
        "--background-recipe",
        args.background_recipe,
    ]
    if args.geometric:
        options.append("--geometric")
    if args.pixel_lift:
        options.append("--pixel-lift")
    if args.identity_every:
        options += ["--identity-every", str(args.identity_every)]
    if args.composite:
        options.append("--composite")
    if args.source_every:
        options += ["--source-pose", "--source-every", str(args.source_every)]
    if args.online_every:
        options += ["--online-every", str(args.online_every)]
    if args.mesh_every:
        options += ["--mesh-every", str(args.mesh_every)]
    if not run(f"{label}-generator", "novel_view.py", options, deadline):
        return
    shutil.copy2(OUT / "generator.pt", checkpoints / f"{label}.pt")
    shutil.copy2(OUT / "generator-training.json", OUT / f"{label}-training.json")
    run(
        f"{label}-generator-evaluation",
        "novel_view_fusion.py",
        ["evaluate", "--label", f"novel-view-{label}"],
        deadline,
    )
    run(f"{label}-view-noise", "novel_view_noise.py", ["--label", label], deadline)
    run(f"{label}-mesh-views", "novel_view_mesh_eval.py", ["--label", label], deadline)
    run(f"{label}-noise-demo", "novel_view_noise_demo.py", ["--label", label, "--checkpoint", str(OUT / "generator.pt")], deadline)
    if args.source_every:
        run(
            f"{label}-source-pose",
            "novel_view_pose_eval.py",
            ["--label", label],
            deadline,
        )


def joint_phase(args):
    mode=args.joint_mode
    label=args.generator_label
    deadline=args.deadline
    if not run(f"{label}-joint-training", "novel_view_joint.py", [mode,"--steps",str(args.steps),"--rate",str(args.rate),"--view-rate",str(args.view_rate),"--view-weight",str(args.view_weight),"--batch-size",str(args.joint_batch_size),"--camera-count",str(args.joint_camera_count),"--orbit-weight",str(args.joint_orbit_weight)], deadline):
        return
    checkpoints=CACHE/"generators";checkpoints.mkdir(exist_ok=True)
    shutil.copy2(OUT/"generator.pt",checkpoints/f"{label}.pt")
    shutil.copy2(OUT/f"spatial-{mode}.pt",checkpoints/f"{label}-spatial-{mode}.pt")
    shutil.copy2(OUT/"generator-training.json",OUT/f"{label}-training.json")
    run(f"{label}-generator-evaluation","novel_view_fusion.py",["evaluate","--label",f"novel-view-{label}"],deadline)
    run(f"{label}-view-noise","novel_view_noise.py",["--label",label],deadline)
    run(f"{label}-mesh-views","novel_view_mesh_eval.py",["--label",label],deadline)
    run(f"{label}-noise-demo","novel_view_noise_demo.py",["--label",label,"--checkpoint",str(OUT/"generator.pt")],deadline)
    run(f"{label}-spatial-{mode}-evaluation","novel_view_fusion.py",["evaluate","--label",f"{label}-spatial-{mode}","--spatial",mode],deadline)
    if mode.startswith("latent"):
        run(f"{label}-quantization","novel_view_quantize.py",[f"spatial-{mode}","--label",label],deadline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument(
        "--phase", choices=("fusion", "extras", "generator", "joint"), default="fusion"
    )
    parser.add_argument("--generator-label", required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--joint-mode", choices=("rgb","latent","latent-attention"), default="latent")
    parser.add_argument("--view-rate",type=float,default=.00003)
    parser.add_argument("--view-weight",type=float,default=.5)
    parser.add_argument("--joint-batch-size",type=int,default=4)
    parser.add_argument("--joint-camera-count",type=int,choices=(4,6,10,14),default=6)
    parser.add_argument("--joint-orbit-weight",type=float,default=.15)
    parser.add_argument("--spatial-steps", type=int, default=3000)
    parser.add_argument("--spatial-rate", type=float, default=.0005)
    parser.add_argument("--spatial-orbit-weight", type=float, default=.15)
    parser.add_argument("--spatial-full-orbit", action="store_true")
    parser.add_argument("--spatial-diverse-backgrounds", action="store_true")
    parser.add_argument("--resume-spatial", type=Path)
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--skip-carve", action="store_true")
    parser.add_argument("--rate", type=float, default=0.0003)
    parser.add_argument("--detail", type=float, default=0.2)
    parser.add_argument("--overlap", type=float, default=0.3)
    parser.add_argument(
        "--background-recipe", choices=("dark", "matched", "diverse"), default="diverse"
    )
    parser.add_argument("--geometric", action="store_true")
    parser.add_argument("--pixel-lift", action="store_true")
    parser.add_argument("--identity-every", type=int, default=0)
    parser.add_argument("--composite", action="store_true")
    parser.add_argument("--online-every", type=int, default=0)
    parser.add_argument("--mesh-every", type=int, default=0)
    parser.add_argument("--source-every", type=int, default=0)
    parser.add_argument(
        "--modes", nargs="*", default=["control", "rgb", "mean", "concat", "attention"]
    )
    parser.add_argument(
        "--spatial-modes", nargs="*", default=["control", "rgb", "latent"]
    )
    args = parser.parse_args()
    if args.phase == "fusion":
        fusion(
            args.deadline,
            args.generator_label,
            args.steps,
            args.spatial_steps,
            args.modes,
            args.spatial_modes,
            args.skip_cache, args.resume_spatial, args.spatial_rate, args.skip_carve,
            args.spatial_orbit_weight, args.spatial_full_orbit, args.spatial_diverse_backgrounds,
        )
    elif args.phase == "extras":
        extras(
            args.deadline,
            args.generator_label,
            args.steps,
            args.modes,
            args.spatial_modes,
        )
    elif args.phase == "joint":
        joint_phase(args)
    else:
        generator_phase(args)
