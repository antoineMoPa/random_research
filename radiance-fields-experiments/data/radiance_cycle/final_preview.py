"""Render a labeled comparison of every stage of the radiance cycle."""

from textwrap import fill

import matplotlib.pyplot as plt
import torch
from torch.nn.functional import normalize

from .core import render_field


def _shape(tensor):
    return " × ".join(map(str, tensor.shape[1:]))


@torch.no_grad()
def final_preview(model, data, path):
    model.eval()
    outputs = model(data["text"])
    predicted_field = outputs["multiview_to_field"]
    physical = render_field(predicted_field, side=model.config.image_side)
    similarities = normalize(outputs["image_to_text"]) @ normalize(data["text"]).T
    scores, matches = similarities.max(dim=1)

    image_columns = [
        ("Mesh target", data["image"]),
        ("Text → image", outputs["text_to_image"]),
        ("Six mesh views", data["multiview"]),
        ("Image → six views", outputs["image_to_multiview"]),
        ("Physical render", physical),
        ("Learned reconstruction", outputs["field_to_image"]),
    ]
    headers = [
        f"Source description\nMiniLM embedding · {_shape(data['text'])}",
        *(f"{title}\n{_shape(tensor)}" for title, tensor in image_columns),
        f"Retrieved description\nOutput embedding · {_shape(outputs['image_to_text'])}",
    ]
    headers[5] += f"\nField · {_shape(predicted_field)}"

    specs = data["specs"]
    fig, axes = plt.subplots(
        len(specs), len(headers), figsize=(22, 1.95 * len(specs) + 1.2),
        width_ratios=[1.65, 1, 1, 1.2, 1.2, 1.15, 1.1, 1.65], squeeze=False,
    )
    fig.suptitle("Radiance cycle · source text to retrieved text", fontsize=20, y=0.997)
    for axis, title in zip(axes[0], headers):
        axis.set_title(title, fontsize=11, fontweight="bold", pad=10)

    for i, (row, spec) in enumerate(zip(axes, specs)):
        for axis in row:
            axis.axis("off")
        row[0].text(
            0, 0.5, f"{spec['name']}\n\n{fill(spec['description'], 31)}",
            va="center", fontsize=10, transform=row[0].transAxes,
        )
        for axis, (_, tensor) in zip(row[1:-1], image_columns):
            axis.imshow(tensor[i].cpu().clamp(0, 1), origin="lower")
        match = specs[int(matches[i])]
        row[-1].text(
            0, 0.5,
            f"{match['name']} · cosine {float(scores[i]):.4f}\n\n{fill(match['description'], 31)}",
            va="center", fontsize=10, transform=row[-1].transAxes,
        )

    fig.subplots_adjust(left=0.025, right=0.985, top=0.962, bottom=0.01,
                        hspace=0.16, wspace=0.14)
    fig.savefig(path, dpi=120)
    plt.close(fig)
