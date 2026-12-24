"""Apply the accepted full-orbit quality gate to a novel-view fusion candidate."""

import argparse
import json
from statistics import mean

import torch

from novel_view import OUT, BASELINE, pipeline, update, write_json, append
from novel_view_fusion import evaluation_examples
from novel_view_infer import load_pipeline
from rolling_experiment import shape_assessment
from rolling_orbit import evaluate, summarize, fresh_examples
from opacity_calibration import held_out_examples


@torch.inference_mode()
def gate(mode, label):
    model = load_pipeline(mode=mode)
    record = json.loads((BASELINE / "provenance.json").read_text())
    reference = json.loads((BASELINE / "orbit-scores.json").read_text())
    assert reference["checkpoint_sha256"] == record["checkpoint_sha256"]
    evidence = json.loads((OUT / f"{label}-scores.json").read_text())
    assert evidence["parent"] == record["checkpoint_sha256"]
    assert evidence["generator"] == pipeline.training.digest(OUT / "generator.pt")
    held = evidence["cohorts"]["held_out"]["voxel"]
    candidate = held[mode]
    baseline = held["baseline"]
    initial = dict(
        checks=dict(
            field_iou=True,
            field_rgb=True,
            image_iou=candidate["iou"] >= baseline["iou"] - 0.01,
            image_rgb=candidate["voxel_rgb_mae"] <= baseline["voxel_rgb_mae"] + 0.01,
        )
    )
    rows = {}
    for cohort, factory in (("held_out", held_out_examples), ("fresh", fresh_examples)):
        rows[cohort], _ = evaluate(
            model, evaluation_examples(cohort, factory), None, cohort, "cuda"
        )
    result = dict(
        summary={key: summarize(value) for key, value in rows.items()}, rows=rows
    )
    original_decision = shape_assessment(initial, reference, result)
    raw_mode = mode.removesuffix("-calibrated")
    adapter_digest = pipeline.training.digest(OUT / (f"{raw_mode}.pt" if raw_mode.startswith("spatial-") else f"fusion-{raw_mode}.pt"))
    decision = original_decision
    accepted_folder = BASELINE / "novel-view"
    accepted_path = accepted_folder / "provenance.json"
    if accepted_path.exists():
        accepted = json.loads(accepted_path.read_text())
        if (accepted["generator"], accepted["adapter"], accepted["mode"]) != (evidence["generator"], adapter_digest, mode):
            accepted_reference = {"summary": accepted["gate"]["current_orbit"]}
            accepted_metrics = None
            for path in accepted_folder.glob("*-scores.json"):
                prior = json.loads(path.read_text())
                routes = prior.get("cohorts", {}).get("held_out", {}).get("voxel", {})
                if prior.get("generator") == accepted["generator"] and accepted["mode"] in routes:
                    accepted_metrics = routes[accepted["mode"]]
                    break
            if accepted_metrics is None:
                raise ValueError("The current accepted fusion lacks its matching canonical voxel scores")
            incremental = dict(checks=dict(field_iou=True, field_rgb=True,
                image_iou=candidate["iou"] >= accepted_metrics["iou"] - .01,
                image_rgb=candidate["voxel_rgb_mae"] <= accepted_metrics["voxel_rgb_mae"] + .01))
            decision = shape_assessment(incremental, accepted_reference, result)
            decision["original_parent_gate"] = original_decision
            decision["previous_accepted"] = dict(mode=accepted["mode"],generator=accepted["generator"],adapter=accepted["adapter"])
            decision["passed"] = decision["passed"] and original_decision["passed"]
    decision.update(mode=mode,parent=record["checkpoint_sha256"],generator=evidence["generator"],adapter=adapter_digest)
    write_json(OUT / f"{label}-{mode}-gate.json", decision)
    write_json(OUT / f"{label}-{mode}-orbit.json", result)
    summary = result["summary"]["held_out"]
    text = f"{mode}: clean voxel IoU {summary['clean']['iou']:.1%}, orbit {summary['clean']['orbit_iou']:.1%}, weakest views {summary['clean']['worst_views_iou']:.1%}. "
    text += f"Shape gate {'passed' if decision['passed'] else 'failed'} against {'the previous accepted novel-view fusion and original parent' if decision.get('previous_accepted') else 'the original parent'}. "
    text += f"<a href='../../radiance-fields-experiments/data/experiment/novel-view/{label}-{mode}-gate.json'>Gate details</a>."
    update("Full-orbit robustness and acceptance", text)
    append(
        dict(
            event="diagnostic",
            description=f"Novel-view {mode} full-orbit quality gate",
            checkpoint_sha256=record["checkpoint_sha256"],
            status=text.split("<a")[0],
            metrics=dict(
                image_voxel_iou=summary["clean"]["iou"],
                orbit_iou=summary["clean"]["orbit_iou"],
                worst_views_iou=summary["clean"]["worst_views_iou"],
            ),
            evidence=decision,
        )
    )
    print(text, decision["checks"], decision["shape_gains"], flush=True)


@torch.inference_mode()
def prompts(mode):
    from overnight_gate import teacher, PromptPipeline
    from latent_report import bounded_embeddings
    from run_streamed_radiance_growth import scores
    from radiance_cycle.object_series import ERROR_KEY

    model = PromptPipeline(load_pipeline(mode=mode), teacher()).eval()
    corpus, text, dataset, prompt_set = pipeline.scenes.data.expanded_corpus()
    record = json.loads((BASELINE / "provenance.json").read_text())
    assert pipeline.training.digest(dataset) == record["dataset_sha256"]
    inputs = json.loads((BASELINE.parent / prompt_set).read_text())
    assert inputs["objects"] == [spec["name"] for spec in corpus.specs]
    held = bounded_embeddings(inputs["held_out"], pipeline.training.ROOT)
    result = {}
    for name, vectors in [("canonical", text)] + [
        (f"held_out_{i+1}", value) for i, value in enumerate(held)
    ]:
        measured = scores(model, corpus, vectors)
        result[name] = dict(
            mean_rmse=mean(row[ERROR_KEY] for row in measured.values()),
            objects={key: row[ERROR_KEY] for key, row in measured.items()},
        )
        write_json(
            OUT / f"{mode}-prompt-rmse.json",
            dict(
                prompts=result,
                teacher_experiment=117,
                informational=True,
                generator=pipeline.training.digest(OUT / "generator.pt"),
                parent=record["checkpoint_sha256"],
                mode=mode,
            ),
        )
        print(mode, name, result[name]["mean_rmse"], flush=True)
    update(
        "Informational prompt evaluation",
        f'{mode} canonical prompt RMSE {result["canonical"]["mean_rmse"]:.4f}. All three retained held-out prompt sets evaluated. <a href="../../radiance-fields-experiments/data/experiment/novel-view/{mode}-prompt-rmse.json">Full scores</a>.',
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("gate", "prompts"))
    p.add_argument("--mode", required=True)
    p.add_argument("--label", default="fusion")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.action == "gate":
        gate(a.mode, a.label)
    else:
        prompts(a.mode)
