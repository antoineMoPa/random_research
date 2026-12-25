"""Run the timed depth, silhouette and local-detail experiments without publishing weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from compact_geometry import ROOT, PARENT
from novel_view import pipeline, write_json

WINDOW = ROOT / "window.json"
HERE = Path(__file__).resolve().parent


def state():
    return json.loads(WINDOW.read_text())


def record(phase, status, **fields):
    value = state()
    phases = value.setdefault("phases", {})
    phases.setdefault(phase, {}).update(status=status, time=time.time(), **fields)
    write_json(WINDOW, value)
    print(phase, status, fields, flush=True)


def run(phase, script, *arguments):
    if state().get("phases", {}).get(phase, {}).get("status") == "complete":
        return
    record(phase, "running", arguments=list(map(str,arguments)))
    environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", MPLCONFIGDIR="/tmp/mpl-compact")
    log = ROOT / f"{phase}.log"
    with log.open("a", buffering=1) as output:
        command = [sys.executable, str(HERE / script), *map(str, arguments)]
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=environment)
        record(phase, "running", pid=process.pid, log=log.name)
        code = process.wait()
    if code:
        record(phase, "failed", exit_code=code)
        raise RuntimeError(f"{phase} failed (see {log})")
    record(phase, "complete")


def run_training(phase, script, *arguments, batch):
    try:
        run(phase, script, *arguments, "--batch", batch)
    except RuntimeError:
        log = (ROOT/f"{phase}.log").read_text()
        if "out of memory" in log.lower() and batch > 1:
            run(phase, script, *arguments, "--batch", max(1,batch//2))
        else:
            raise


def wait_until(deadline):
    while time.time() < deadline:
        time.sleep(min(30, deadline-time.time()))


def wait_depth(pid):
    if pid is not None:
        path=Path(f"/proc/{pid}/cmdline")
        while path.exists():
            try:
                arguments=path.read_bytes().split(b"\0")
            except FileNotFoundError:
                break
            if b"aux" not in arguments or b"depth" not in arguments or not any(a.endswith(b"compact_geometry.py") for a in arguments):
                break
            time.sleep(15)
    training=json.loads((ROOT/"depth-training.json").read_text())
    checkpoint=ROOT/"depth.pt"
    if not 75_000_000 <= checkpoint.stat().st_size <= 85_000_000:
        raise RuntimeError("Depth checkpoint is outside the intended ~80 MB size")
    if "end" not in training:
        if time.time()<state()["depth_aux_deadline"]:
            run_training("depth-aux-resume","compact_geometry.py","aux","depth","--resume",
                         "--deadline",state()["depth_aux_deadline"],batch=4)
        else:
            raise RuntimeError("Depth training did not reach a saved completion state")
    training=json.loads((ROOT/"depth-training.json").read_text())
    recipe_path=ROOT/"depth-recipe.json"
    recipe=json.loads(recipe_path.read_text()) if recipe_path.is_file() else dict(kind="depth",parameters=training["parameters"],
                fp16_weight_bytes=2*training["parameters"],seed=20261224,batch_size=6,rate=.00015,
                latent_values=26624,source_plan="1 or 3 posed RGB sources",target="expected first-hit depth and opacity")
    recipe.update(steps_completed=training["steps"],parent_sha256=pipeline.training.digest(PARENT),
                  checkpoint_sha256=pipeline.training.digest(checkpoint))
    image_only=ROOT/"depth-image-only.pt"
    if image_only.is_file():
        recipe["initial_image_only"]=dict(steps=7500,seed=20261224,rate=.00015,batch_size=6,
                                          checkpoint_sha256=pipeline.training.digest(image_only))
    write_json(recipe_path,recipe)
    record("depth-aux","complete",steps=training["steps"],bytes=checkpoint.stat().st_size)


def prune_auxiliary_comparators():
    """Keep the completed trial evidence and only the latest auxiliary weights."""
    if state().get("phases",{}).get("auxiliary-comparator-retention",{}).get("status")=="complete":
        return
    evaluation=json.loads((ROOT/"depth-mask-evaluation.json").read_text())
    removed=[]
    for name,checkpoint_record in evaluation.get("comparison_checkpoints",{}).items():
        if name not in ("depth-image-only","mask-lowres"):
            continue
        path=ROOT/f"{name}.pt"
        if path.is_file() and pipeline.training.digest(path)==checkpoint_record["sha256"]:
            path.unlink()
            removed.append(name)
    record("auxiliary-comparator-retention","complete",removed=removed)


def choose_geometry():
    evaluation=json.loads((ROOT/"depth-mask-evaluation.json").read_text())
    data=evaluation["summary"]
    candidates=["stage19","control","parent-depth","depth","depth-cont","depth-mask","mask-only","depth-shared-code","depth-mask-shared-code","mask-shared-code","control-opacity-only","parent-depth-opacity-only","depth-opacity-only","depth-shared-code-opacity-only"]
    scores={}
    for mode in candidates:
        deltas=[]
        for cohort,counts in data.items():
            for route,values in counts.items():
                base=values["stage19"]
                current=values[mode]
                deltas.append((current["iou"]-base["iou"],current["orbit_iou"]-base["orbit_iou"],
                               base["orbit_rgb_mae"]-current["orbit_rgb_mae"],
                               (base.get("contour_mae",1)-current.get("contour_mae",1))/max(base.get("contour_mae",1),.001)))
        # Retain global geometry on each source-count/cohort route.
        if min(x[0] for x in deltas)<-.007 or min(x[1] for x in deltas)<-.012:
            continue
        scores[mode]=sum(x[0]+.5*x[1]+.5*x[2]+.02*x[3] for x in deltas)/len(deltas)
    best=max(scores.values())
    # Do not add tens of MB for statistically tiny or immaterial improvements.
    # Among practically equivalent routes, retain the smaller checkpoint set.
    selected=min((mode for mode,score in scores.items() if score>=best-.0015),
                 key=lambda mode:evaluation["route_storage"][mode]["checkpoint_bytes"])
    selected_storage=evaluation["route_storage"][selected]
    visibility=evaluation.get("auxiliary_summary",{})
    lift_counts=[]
    if selected=="stage19":
        for count in ("1","3"):
            routes=[cohort[count] for cohort in visibility.values() if count in cohort]
            if routes and all("mask_shared_observed_contour_mae" in v for v in routes):
                contour_gain=sum(v["stage19_mask_observed_contour_mae"]-v["mask_shared_observed_contour_mae"] for v in routes)/len(routes)
                mask_retention=min(v["mask_shared_observed_iou"]-v["stage19_mask_observed_iou"] for v in routes)
                if contour_gain>0 and mask_retention>-.03:
                    lift_counts.append(int(count))
        if lift_counts:
            selected="stage19-mask-lift"
            mask_bytes=evaluation.get("shared_decoder_checkpoints",{}).get("mask",evaluation["auxiliary"]["mask"])["bytes"]
            selected_storage=dict(checkpoint_bytes=evaluation["parent_bytes"]+mask_bytes,latent_values=26624)
    record("geometry-selection","complete",selected=selected,scores=scores,
           storage=selected_storage,tolerance=.0015,mask_lift_counts=lift_counts)
    return selected


def choose_detail(tag, variants):
    evaluation=json.loads((ROOT/"detail"/f"{tag}-evaluation.json").read_text())
    data=evaluation["summary"]
    available=next(iter(data.values()))["1"]
    tested=list(dict.fromkeys((*variants,*(mode+"-color-only" for mode in variants if mode+"-color-only" in available),
                               *(mode+"-calibrated" for mode in variants if mode+"-calibrated" in available),
                               *(mode+"-prior-mask" for mode in variants if mode+"-prior-mask" in available),
                               *(mode for mode in ("stage19",evaluation["geometry"],"direct-texture") if mode in available))))
    if tag=="final":
        variants=tested
    scores={}
    for mode in variants:
        changes=[]
        for cohort,counts in data.items():
            for route,values in counts.items():
                base=values["stage19"]
                current=values[mode]
                changes.append((current["iou"]-base["iou"],current["orbit_iou"]-base["orbit_iou"],
                                (base["view_color_detail"]-current["view_color_detail"])/max(base["view_color_detail"],.001),
                                (base["view_boundary_mae"]-current["view_boundary_mae"])/max(base["view_boundary_mae"],.001),
                                (base["novel_highpass_mae"]-current["novel_highpass_mae"])/max(base["novel_highpass_mae"],.001)))
        if min(x[0] for x in changes)<-.012 or min(x[1] for x in changes)<-.02:
            continue
        scores[mode]=sum(2*x[0]+x[1]+.45*x[2]+.3*x[3]+.25*x[4] for x in changes)/len(changes)
    if not scores:
        scores={mode:-sum(values[mode]["view_color_detail"]+values[mode]["view_boundary_mae"]
                           for cohort in data.values() for values in cohort.values()) for mode in variants}
    selected=max(scores,key=scores.get)
    route_selection={}
    for route in next(iter(data.values())):
        route_scores={}
        for mode in tested:
            changes=[]
            for cohort in data.values():
                values=cohort[route]
                base,current=values["stage19"],values[mode]
                changes.append((current["iou"]-base["iou"],current["orbit_iou"]-base["orbit_iou"],
                                (base["view_color_detail"]-current["view_color_detail"])/max(base["view_color_detail"],.001),
                                (base["view_boundary_mae"]-current["view_boundary_mae"])/max(base["view_boundary_mae"],.001),
                                (base["novel_highpass_mae"]-current["novel_highpass_mae"])/max(base["novel_highpass_mae"],.001)))
            if min(x[0] for x in changes)>=-.012 and min(x[1] for x in changes)>=-.02:
                route_scores[mode]=sum(2*x[0]+x[1]+.45*x[2]+.3*x[3]+.25*x[4] for x in changes)/len(changes)
        route_selection[route]=dict(selected=max(route_scores,key=route_scores.get),scores=route_scores)
    record("detail-selection","complete",selected=selected,scores=scores,route_selection=route_selection)
    return selected


def main(depth_pid):
    window=state()
    if window.get("phases",{}).get("depth-aux",{}).get("status")!="complete":
        wait_depth(depth_pid)
    run("pack-release","raster_cache.py","--release-raw")
    run_training("depth-fusion","compact_geometry.py","fusion","depth","--deadline",
                 window["depth_fusion_deadline"],batch=3)
    run("depth-eval","compact_geometry.py","evaluate","depth")
    wait_until(window["depth_deadline"])
    mask_args=["aux","mask","--deadline",window["mask_deadline"]-1620]
    if (ROOT/"mask.pt").is_file() and state().get("phases",{}).get("mask-aux",{}).get("status")!="complete":
        mask_args.append("--resume")
    run_training("mask-aux","compact_geometry.py",*mask_args,batch=6)
    run_training("mask-fusion","compact_geometry.py","fusion","depth-mask","--deadline",window["mask_deadline"]-420,batch=3)
    run("mask-eval","compact_geometry.py","evaluate","depth-mask")
    prune_auxiliary_comparators()
    geometry=choose_geometry()
    wait_until(window["mask_deadline"])
    # A separate CPU monitor publishes real checkpoint images while CUDA trains.
    with (ROOT/"live-progress.log").open("a",buffering=1) as output:
        subprocess.Popen([sys.executable,str(HERE/"compact_live_progress.py"),"--interval","300"],
                         stdout=output,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",MPLCONFIGDIR="/tmp/mpl-compact"))
    start=window["mask_deadline"]
    run("detail-texture-calibration","compact_local_detail.py","calibrate","--geometry",geometry,"--limit",8)
    variants=[]
    # Pixel reconstruction first; then explicitly encode every 63³ local cell,
    # add randomized fine patterns, and refine the strongest representation.
    plan=(("local-loss",48,None),("pixels",37,None),("cells",62,"pixels"),("cells-patterns",82,"cells"),("cells-stable",132,"cells"))
    for mode,minutes,parent in plan:
        deadline=start+minutes*60
        cell=mode.startswith("cells")
        script="compact_cell_detail.py" if cell else "compact_local_detail.py"
        arguments=[mode] if cell else ["train","--mode",mode]
        arguments+=["--geometry",geometry,"--deadline",deadline]
        if parent:
            arguments+=["--start-from",parent]
        if mode in ("cells-patterns","cells-stable"):
            arguments+=["--channels",8]
        run_training(f"detail-{mode}",script,*arguments,batch=1 if cell else 2)
        variants.append(mode)
        if mode=="pixels" and (ROOT/"detail"/"pixels-cell-prior.pt").is_file():
            variants.append("pixels-cell-prior")
        run(f"eval-{mode}","compact_local_detail.py","evaluate","--geometry",geometry,
            "--variants",*variants,"--limit",8,"--tag",mode)
    best=choose_detail("cells-stable",variants)
    voxel_scores=state()["phases"]["detail-selection"]["route_selection"].get("0",{}).get("scores",{})
    cell_candidates={mode:score for mode,score in voxel_scores.items() if mode in variants and mode.startswith("cells")}
    if cell_candidates:
        best=max(cell_candidates,key=cell_candidates.get)
    refine_mode="cells-refine" if best.startswith("cells") else "refine"
    script="compact_cell_detail.py" if refine_mode.startswith("cells") else "compact_local_detail.py"
    arguments=[refine_mode] if refine_mode.startswith("cells") else ["train","--mode",refine_mode]
    run_training(f"detail-{refine_mode}",script,*arguments,"--geometry",geometry,
                 "--start-from",best,"--deadline",window["detail_deadline"]-720,
                 batch=1 if refine_mode.startswith("cells") else 2)
    variants.append(refine_mode)
    if refine_mode=="cells-refine":
        run("eval-cells-refine","compact_local_detail.py","evaluate","--geometry",geometry,"--variants",*variants,"--limit",8,"--tag","cells-refine")
        run_training("detail-cells-image","compact_cell_detail.py","cells-image","--geometry",geometry,
                     "--start-from",refine_mode,"--deadline",window["detail_deadline"]-1200,batch=1)
        variants.append("cells-image")
    run("detail-final","compact_local_detail.py","evaluate","--geometry",geometry,"--variants",*variants,"--tag","final")
    choose_detail("final",variants)
    wait_until(window["detail_deadline"])
    record("window","complete")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth-pid",type=int)
    args=parser.parse_args()
    main(args.depth_pid)
