"""Select a tested one-photo branch without replacing any baseline checkpoints."""

import json
from statistics import mean
from compact_geometry import write_html
from ..local import CONFIG, digest
from . import ROOT


def signature(config, variant, weight):
    if variant not in ("joint", "fusion"):
        raise ValueError("Unknown Atlas branch")
    return dict(
        variant=variant,
        weight=weight,
        base=config["weights"],
        files={name: digest(ROOT / (name + ".pt")) for name in ("surfaceplus", variant)},
    )


def verified(result, config):
    if not result.get("test") or not result.get("pipeline"):
        raise ValueError("A held-out pipeline comparison is required")
    rows = result["rows"]
    if len(rows) != 48 or len({row["id"] for row in rows}) != 48:
        raise ValueError("Missing held-out subjects")
    spec = signature(config, result["pipeline"], result["weight"])
    if spec != result["signature"]:
        raise ValueError("Models changed since evaluation")
    for key, label, metric, sign in [
        ("views", "Three predicted views", "silhouette", 1),
        ("views", "Three predicted views", "rgb", -1),
        ("fields", "Atlas-128 + views", "native_iou", 1),
        ("fields", "Atlas-128 + views", "native_f1", 1),
        ("fields", "Atlas-128 + views", "native_thin", 1),
        ("fields", "Atlas-128 + views", "rgb", -1),
    ]:
        delta = mean(row[key][label][metric] - row[key]["Atlas-128"][metric] for row in rows)
        if not sign * delta > 0:
            raise ValueError("No improvement on " + key + " " + metric)
    return spec


if __name__ == "__main__":
    from ..report import publish

    config = json.loads(CONFIG.read_text())
    config["view_model"] = verified(json.loads((ROOT / "heldout.json").read_text()), config)
    write_html(CONFIG, json.dumps(config))
    publish(
        "Verified single-image model selected locally. Multiple photos still use the original collection pipeline."
    )
