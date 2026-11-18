import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch

from auswertung.evaluate_checkpoint import evaluate_checkpoint
from cnn.config import CLASSES, Config


class CheckpointEvaluationTests(unittest.TestCase):
    def test_existing_checkpoint_is_evaluated_only_once_without_pretraining(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            model = torch.nn.Linear(1, 5)
            torch.save({'state_dict': model.state_dict(), 'classes': CLASSES,
                        'config': asdict(Config(amp=True, use_class_weights=True))},
                       run / 'best_efficientnet_b2.pt')
            (run / 'training_summary.json').write_text(json.dumps({'test_evaluated': False}))
            loader = SimpleNamespace(dataset=SimpleNamespace(df=pd.DataFrame({'path': ['example.jpg']})))
            with (patch('auswertung.evaluate_checkpoint.torch.cuda.is_available', return_value=False),
                  patch('auswertung.evaluate_checkpoint.create_model', return_value=model) as create,
                  patch('auswertung.evaluate_checkpoint.make_loader', return_value=loader) as make_loader,
                  patch('auswertung.evaluate_checkpoint.predict', return_value=([0], [0])),
                  patch('auswertung.evaluate_checkpoint.report_metrics', return_value={'accuracy': 1.0})):
                self.assertEqual(evaluate_checkpoint(run)['accuracy'], 1.0)
                create.assert_called_once_with(5, .5, pretrained=False, freeze_backbone=False)
                self.assertEqual(make_loader.call_args.args[0], 'test')
                with self.assertRaises(FileExistsError):
                    evaluate_checkpoint(run)
            summary = json.loads((run / 'training_summary.json').read_text())
            self.assertTrue(summary['test_evaluated'])
            predictions = pd.read_csv(run / 'test_predictions.csv')
            self.assertEqual(predictions.loc[0, 'label_pred'], 'cargo')


if __name__ == '__main__':
    unittest.main()
