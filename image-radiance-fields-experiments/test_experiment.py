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
