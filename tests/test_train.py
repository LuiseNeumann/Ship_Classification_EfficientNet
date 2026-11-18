import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from cnn.train import main, run_epoch


class ExperimentTests(unittest.TestCase):
    def test_validation_only_run_preserves_separate_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / 'experiment'
            args = ['main.py', '--epochs', '2', '--output-dir', str(results), '--skip-test']
            with (patch('sys.argv', args),
                  patch('cnn.train.torch.cuda.is_available', return_value=False),
                  patch('cnn.train.make_loader') as loader,
                  patch('cnn.train.create_model', return_value=torch.nn.Linear(1, 5)),
                  patch('cnn.train.run_epoch', side_effect=[(.5, .7), (.3, .8), (.4, .8), (.4, .7)]),
                  patch('cnn.train.plot_history'),
                  patch('cnn.train.predict') as predict,
                  patch('cnn.train.report_metrics') as metrics):
                main()
            self.assertEqual([call.args[0] for call in loader.call_args_list], ['train', 'val'])
            predict.assert_not_called()
            metrics.assert_not_called()
            self.assertTrue((results / 'best_efficientnet_b2.pt').is_file())
            saved = torch.load(results / 'best_efficientnet_b2.pt', weights_only=True)
            self.assertEqual(saved['best_epoch'], 1)
            summary = json.loads((results / 'training_summary.json').read_text())
            self.assertEqual(summary['best_epoch'], 1)
            self.assertEqual(summary['epochs_completed'], 2)
            self.assertEqual(summary['val_accuracy_at_best_loss'], .8)
            self.assertFalse(summary['test_evaluated'])

    def test_existing_experiment_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            marker = results / 'keep.txt'
            marker.write_text('existing results')
            with patch('sys.argv', ['main.py', '--output-dir', str(results)]):
                with self.assertRaises(FileExistsError):
                    main()
            self.assertEqual(marker.read_text(), 'existing results')

    def test_amp_requires_gpu(self):
        with (patch('sys.argv', ['main.py', '--amp']),
              patch('cnn.train.torch.cuda.is_available', return_value=False)):
            with self.assertRaises(SystemExit):
                main()

    def test_scaled_optimizer_step(self):
        model = torch.nn.Linear(2, 5)
        optimizer = torch.optim.Adam(model.parameters())
        scaler = Mock()
        scaler.scale.side_effect = lambda loss: loss
        scaler.step.side_effect = lambda opt: opt.step()
        loader = [(torch.ones(2, 2), torch.tensor([0, 1]))]
        loss, accuracy = run_epoch(model, loader, torch.nn.CrossEntropyLoss(),
                                   torch.device('cpu'), optimizer, scaler=scaler)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertGreaterEqual(accuracy, 0)
        scaler.scale.assert_called_once()
        scaler.step.assert_called_once_with(optimizer)
        scaler.update.assert_called_once()


if __name__ == '__main__':
    unittest.main()
