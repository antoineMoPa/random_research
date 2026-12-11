import importlib.util
from pathlib import Path
import torch

spec = importlib.util.spec_from_file_location('experiment', Path(__file__).with_name('experiment.py'))
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)

def test_output_and_gradient():
    model = experiment.ImageToField()
    field = model(torch.rand(1, 64, 64, 3))
    assert field.shape == (1, 16, 16, 16, 4)
    field.mean().backward()
    assert model.patch.weight.grad is not None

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
