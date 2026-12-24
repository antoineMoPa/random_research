"""Create the existing canonical image/voxel comparison report for a fusion candidate."""

import argparse
from html import escape
import json
from pathlib import Path
import shutil

import torch

from novel_view import OUT, CACHE, BASELINE, DATA, pipeline, write_json, update
from novel_view_infer import load_pipeline
from novel_view_visual_report import architecture, generator_gallery, publish_latest, accepted_gallery, latent_gallery


def prompt_comparison(mode, digest):
    current_path = OUT / f'{mode}-prompt-rmse.json'
    if not current_path.exists():
        return ''
    current = json.loads(current_path.read_text())
    if current.get('generator') != digest:
        return ''
    parent = json.loads((BASELINE/'prompt-rmse.json').read_text())['prompts']
    accepted_path = BASELINE/'novel-view/provenance.json'
    accepted = {}
    if accepted_path.exists():
        info = json.loads(accepted_path.read_text())
        scores = accepted_path.parent/f'{info["mode"]}-prompt-rmse.json'
        if scores.exists():
            data = json.loads(scores.read_text())
            if data.get('generator') == info['generator']:
                accepted = data['prompts']
    rows = []
    for name, score in current['prompts'].items():
        previous = f'{accepted[name]["mean_rmse"]:.4f}' if name in accepted else '—'
        rows.append(f'<tr><th>{escape(name.replace("_", " "))}</th><td>{parent[name]["mean_rmse"]:.4f}</td><td>{previous}</td><td>{score["mean_rmse"]:.4f}</td></tr>')
    return '<h2>Canonical and held-out prompt RMSE</h2><p>Informational frozen-teacher evaluation. Lower is better.</p><div class="scroll"><table><tr><th>Prompt set</th><th>Original parent</th><th>Accepted fusion</th><th>Candidate fusion</th></tr>'+''.join(rows)+'</table></div>'


@torch.inference_mode()
def main(mode, label):
    model = load_pipeline(mode=mode)
    corpus, _, dataset, prompt_set = pipeline.scenes.data.expanded_corpus()
    reference = json.loads((BASELINE / "provenance.json").read_text())
    assert pipeline.training.digest(dataset) == reference["dataset_sha256"]
    staging = DATA / ".rolling-novel-standard"
    staging.mkdir(exist_ok=True)
    scores, samples = pipeline.evaluate(model, corpus, staging)
    write_json(staging / "voxel-scores.json", scores)
    write_json(staging / "examples.json", samples)
    gate_path = OUT / f"{label}-{mode}-gate.json"
    gate = (
        json.loads(gate_path.read_text()) if gate_path.exists() else {"passed": False}
    )
    record = dict(
        reference,
        baseline="baseline",
        parent_checkpoint_sha256=reference["checkpoint_sha256"],
        generator_checkpoint_sha256=pipeline.training.digest(OUT / "generator.pt"),
        quality_accepted=gate["passed"],
        mode=mode,
        novel_view_label=label,
        fusion_cameras=model.cameras,
        prompt_set=prompt_set,
        color_supervision="Frozen accepted field encoder and decoder with an additional coordinate-conditioned novel-view generator and fusion adapter. The architecture diagram below describes the retained parent model.",
    )
    write_json(staging / "provenance.json", record)
    pipeline.report(
        staging,
        f"Novel-view {mode}",
        record,
        scores,
        samples,
        model.parent.state_dict(),
    )
    page = (
        (staging / "index.html")
        .read_text()
        .replace("../../rolling_experiment.py", "../../../../novel_view_infer.py")
    )
    page = page.replace("../baseline/", "../../../baseline/")
    training = json.loads((OUT / "generator-training.json").read_text())
    training['fusion_cameras'] = model.cameras
    page = page.replace("<main>", "<main><!-- novel-view-architecture -->" + architecture(training, mode, record["generator_checkpoint_sha256"]) + accepted_gallery(staging, "Candidate versus accepted fusion", True) + generator_gallery(label) + latent_gallery(label), 1)
    page = page.replace(
        "</main>",
        prompt_comparison(mode, record['generator_checkpoint_sha256']) + f'<h2>Novel-view fusion experiment</h2><p><a href="../{label}.html">Candidate view comparison and fusion ablation</a>' + (f' · <a href="../{label}-{mode}-gate.json">Acceptance measurements</a>' if gate_path.exists() else "") + "</p></main>",
    )
    (staging / "index.html").write_text(page)
    output = OUT / "standard"
    if output.exists():
        shutil.rmtree(output)
    staging.rename(output)
    archive=OUT/f"{label}-standard"
    shutil.copytree(output,archive,dirs_exist_ok=True)
    publish_latest(label, mode, output)
    update(
        "Standard canonical report",
        f'{mode} candidate evaluated using the existing 24-scene image/voxel report, with original parent field route and mesh novel-view silhouettes. <a href="../../radiance-fields-experiments/data/experiment/novel-view/{label}-standard/index.html">Open standard comparison</a>.',
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True)
    p.add_argument("--label", required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    main(a.mode, a.label)
