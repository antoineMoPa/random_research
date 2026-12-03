"""Architecture inspection must not perturb seeded model training."""
import json
from pathlib import Path
import tempfile
import unittest
import torch
from radiance_cycle.architecture import write_architecture
from radiance_cycle.core import Config, Cycle


class ArchitectureTests(unittest.TestCase):
    def test_report_preserves_the_next_model_initialization(self):
        config = Config(text_dim=12, image_side=4, field_side=4, tokens=4,
                        width=8, heads=2, blocks=1)
        torch.manual_seed(17)
        expected = Cycle(config)
        torch.manual_seed(17)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'architecture.md'
            report = write_architecture(config, path)
            actual = Cycle(config)
            for name, tensor in expected.state_dict().items():
                torch.testing.assert_close(tensor, actual.state_dict()[name], rtol=0, atol=0)
            self.assertEqual(json.loads(path.with_suffix('.json').read_text()), report)
            self.assertEqual(report['cycle']['parameters'],
                             sum(stage['parameters'] for stage in report['stages'].values()))
            self.assertEqual(report['cycle']['parameter_bytes'], report['cycle']['parameters']*4)
            text = path.read_text()
            self.assertIn('Radiance field → image', text)
            self.assertIn('4 contiguous chunks', text)
            self.assertIn('2-head self-attention', text)
