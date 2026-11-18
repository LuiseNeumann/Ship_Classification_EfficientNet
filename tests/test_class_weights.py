import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from cnn.config import CLASSES
from cnn.train import compute_class_weights, main, run_epoch


class ClassWeightTests(unittest.TestCase):
    def test_inverse_frequency_balances_total_class_weight(self):
        counts = torch.tensor([10, 5, 4, 2, 1])
        labels = [name for name, count in zip(CLASSES, counts.tolist()) for _ in range(count)]
        weights = compute_class_weights(labels)
        self.assertTrue(torch.allclose(weights * counts, torch.full((5,), len(labels) / 5)))
        self.assertLess(weights[0], weights[-1])

    def test_missing_or_unknown_classes_are_rejected(self):
        with self.assertRaises(ValueError):
            compute_class_weights(CLASSES[:-1])
        with self.assertRaises(ValueError):
            compute_class_weights([*CLASSES, 'unknown'])

    def test_epoch_loss_uses_correct_weighted_denominator(self):
        logits = torch.tensor([[2., 0., 0., 0., 0.], [0., 1., 0., 0., 0.], [1., 0., 0., 0., 0.]])
        targets = torch.tensor([0, 1, 1])
        criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1., 4., 1., 1., 1.]))
        loader = DataLoader(TensorDataset(logits, targets), batch_size=2)
        loss, accuracy = run_epoch(torch.nn.Identity(), loader, criterion, torch.device('cpu'))
        self.assertAlmostEqual(loss, criterion(logits, targets).item(), places=6)
        self.assertAlmostEqual(accuracy, 2 / 3)

    def test_only_training_loss_is_weighted(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / 'weighted'
            training = SimpleNamespace(dataset=SimpleNamespace(df=pd.DataFrame({'label': CLASSES})))
            args = ['main.py', '--epochs', '1', '--class-weights', '--skip-test', '--output-dir', str(results)]
            with (patch('sys.argv', args),
                  patch('cnn.train.torch.cuda.is_available', return_value=False),
                  patch('cnn.train.make_loader', side_effect=[training, object()]) as loader,
                  patch('cnn.train.create_model', return_value=torch.nn.Linear(1, 5)),
                  patch('cnn.train.run_epoch', side_effect=[(.5, .7), (.3, .8)]) as epoch,
                  patch('cnn.train.plot_history')):
                main()
            self.assertEqual([call.args[0] for call in loader.call_args_list], ['train', 'val'])
            self.assertIsNotNone(epoch.call_args_list[0].args[2].weight)
            self.assertIsNone(epoch.call_args_list[1].args[2].weight)
            config = json.loads((results / 'config.json').read_text())
            self.assertTrue(config['use_class_weights'])
            self.assertTrue((results / 'class_weights.json').is_file())


if __name__ == '__main__':
    unittest.main()
