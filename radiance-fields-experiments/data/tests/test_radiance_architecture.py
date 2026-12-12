"""Architecture inspection must not perturb seeded model training."""
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
import torch
from radiance_cycle.architecture import write_architecture
from radiance_cycle.core import Config, Cycle
from radiance_cycle.final_preview import standard_report_format


class ArchitectureTests(unittest.TestCase):
    def test_voxel_decoder_attention_preserves_parent_and_receives_gradients(self):
        config = Config(text_dim=12, image_side=4, field_side=4, tokens=4, width=8, heads=2, blocks=1)
        parent = Cycle(config).eval()
        child = Cycle(replace(config, decoder_attention_width=16)).eval()
        missing, unexpected = child.load_state_dict(parent.state_dict(), strict=False)
        self.assertTrue(missing and all('multiview_to_field.decoder_attention.' in key for key in missing))
        self.assertFalse(unexpected)
        text = torch.rand(1, config.text_dim)
        with torch.no_grad():
            for stage, prediction in parent(text).items():
                torch.testing.assert_close(prediction, child(text)[stage], rtol=0, atol=0)
        child(text)[child.field_key].mean().backward()
        residual = child.stages[child.field_key].decoder_attention.decode[-1]
        self.assertGreater(residual.weight.grad.abs().sum().item(), 0)

    def test_large_pipeline_report_caps_distinct_subjects_and_keeps_retrieval_catalog(self):
        model = torch.nn.Linear(1, 1)
        specs = [{'name': f'Object {i}', 'source_object': f'Subject {i // 2}'} for i in range(61)]
        data = {'specs': specs, 'text': torch.zeros(61, 1),
                'image': torch.zeros(61, 1), 'multiview': torch.zeros(61, 1)}
        shown = []

        def render(_model, inputs, path, *, dpi, rows):
            self.assertEqual(len(inputs['specs']), 61)
            self.assertEqual(len(inputs['text']), 61)
            shown.extend(rows)
            Image.new('RGB', (2, 2)).save(path)
        with tempfile.TemporaryDirectory() as directory, patch('radiance_cycle.final_preview.final_preview', render):
            page = Path(directory) / 'pipeline-preview.html'
            standard_report_format(model, data, page)
            self.assertEqual(len(shown), 20)
            self.assertEqual(len({specs[i]['source_object'] for i in shown}), 20)
            self.assertEqual((shown[0], shown[-1]), (0, 60))
            self.assertTrue(page.with_suffix('.webp').is_file())
            html = page.read_text()
            self.assertIn('Showing 20 distinct subjects from 61 training entries', html)
            self.assertEqual(html.count('loading="lazy" decoding="async"'), 1)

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
