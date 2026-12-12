import importlib.util
from pathlib import Path
from PIL import Image
import torch

spec = importlib.util.spec_from_file_location('experiment', Path(__file__).with_name('experiment.py'))
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def test_catalog_labels_keep_the_same_row_after_normalization():
    external = 'key-' + 'a' * 32
    alias = experiment.normalize_training_name(external)
    assert alias.startswith('mesh-') and external not in alias
    assert experiment.normalize_training_name(alias) == alias
    rows = list(experiment.distinct_training_rows([{'name': 'Cube'}, {'name': 'Mesh', 'source_object': external}]))
    assert rows == [(0, 'cube'), (1, alias)]


def test_gap_stopping_requires_sustained_widening_without_validation_improvement():
    def measurement(seen, validation):
        return dict(seen_iou=seen, validation_iou=validation, gap=seen - validation)

    baseline = measurement(.62, .58)
    widening = [measurement(.66, .58), measurement(.68, .575), measurement(.69, .57)]
    assert not experiment.widening_silhouette_gap([baseline, *widening[:2]])
    assert experiment.widening_silhouette_gap([baseline, *widening])
    assert not experiment.widening_silhouette_gap([baseline, *widening[:2], measurement(.71, .59)])
    assert not experiment.widening_silhouette_gap([baseline, *[measurement(.62, .53)] * 3])


def test_output_and_gradient():
    model = experiment.ImageToField()
    field = model(torch.rand(1, 64, 64, 3))
    assert field.shape == (1, 16, 16, 16, 4)
    field.mean().backward()
    assert model.patch.weight.grad is not None


def test_decoder_attention_preserves_output_and_learns_opacity():
    parent = experiment.ImageToField(monochrome=True).eval()
    child = experiment.ImageToField(monochrome=True, decoder_attention_width=16).eval()
    missing, unexpected = child.load_state_dict(parent.state_dict(), strict=False)
    assert missing and all(key.startswith('decoder_attention.') for key in missing) and not unexpected
    image = torch.rand(1, 64, 64, 3)
    with torch.no_grad():
        assert torch.equal(parent(image), child(image))
    child(image)[..., 3].mean().backward()
    assert child.decoder_attention.decode[-1].weight.grad.abs().sum() > 0

def test_added_capacity_preserves_parent():
    torch.manual_seed(1)
    parent = experiment.ImageToField().eval()
    grown = experiment.ImageToField(adapter=4).eval()
    missing, unexpected = grown.load_state_dict(parent.state_dict(), strict=False)
    assert not unexpected and all(k.startswith('adapter.') for k in missing)
    torch.nn.init.zeros_(grown.adapter[-1].weight)
    torch.nn.init.zeros_(grown.adapter[-1].bias)
    image = torch.rand(1, 64, 64, 3)
    assert torch.allclose(parent(image), grown(image), atol=1e-6)


def test_native_input_and_64_cubed_output_preserve_inherited_features():
    parent = experiment.ImageToField(output_blocks=[(2, 24)], monochrome=True).eval()
    grown = experiment.ImageToField(output_blocks=[(2, 24), (2, 64, 192, True)], monochrome=True).eval()
    missing, unexpected = grown.load_state_dict(parent.state_dict(), strict=False)
    assert not unexpected and all(key.startswith('output_refinements.1.') for key in missing)
    assert grown.input_side == 192 and grown.output_image_sides == (64, 192)
    assert grown.output_opacity_resampling == (False, True)

    native_shapes = []
    with grown.output_refinements[-1].register_forward_pre_hook(
        lambda _, args: native_shapes.append(args[2].shape),
    ), torch.no_grad():
        image = torch.rand(1, 64, 64, 3)
        native = image.repeat_interleave(3, dim=1).repeat_interleave(3, dim=2)
        field = grown(native)
        opacity = parent(image)[..., 3].unsqueeze(1)
        sampled = torch.nn.functional.interpolate(opacity, size=64, mode='trilinear', align_corners=True)
        expected = -torch.expm1(torch.log1p(-sampled[:, 0]) * (23 / 63))

    assert field.shape == (1, 64, 64, 64, 4)
    assert native_shapes == [(1, 4, 192, 192)]
    assert (field[..., :3] == experiment.MONOCHROME_GRAY).all()
    torch.testing.assert_close(field[..., 3], expected)


def test_comparison_displays_bottom_up_renders_upright(tmp_path):
    tile = experiment.COMPARISON_TILE
    pixels = torch.zeros((tile, tile, 3), dtype=torch.uint8)
    pixels[0] = 255
    path = tmp_path / 'comparison.png'
    experiment.save_comparison([('object', [pixels.numpy()] * 7)], path)

    with Image.open(path) as report:
        top = experiment.COMPARISON_HEADER + 20
        for column in range(7):
            x = column * tile + tile // 2
            assert report.getpixel((x, top)) == (0, 0, 0)
            assert report.getpixel((x, top + tile - 1)) == (255, 255, 255)


def test_resolution_changes_record_iou_without_rejecting_the_run():
    parent = {'input_side': 128, 'output_side': 32}
    for input_side, output_side in ((256, 32), (128, 64)):
        recipe = {'input_side': input_side, 'output_side': output_side, 'quality_accepted': False,
                  'quality_gate': 'silhouette_iou'}
        scores = {'silhouette_iou': .55, 'sequence_gate_silhouette_iou': .6}
        assert experiment.record_resolution_comparison(recipe, parent, scores)
        assert recipe['quality_accepted']
        assert recipe['quality_gate'] is None
        assert scores == {'silhouette_iou': .55, 'resolution_comparison': True}
    assert not experiment.record_resolution_comparison(dict(parent), parent, {'silhouette_iou': .55})
