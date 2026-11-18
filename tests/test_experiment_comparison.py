import json
import tempfile
import unittest
from pathlib import Path

from auswertung.compare_experiments import collect_comparison


class ComparisonTests(unittest.TestCase):
    def test_only_completed_runs_and_selected_checkpoint_accuracy_are_compared(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, accuracy in [('00_baseline', .8), ('02_weighted', .85)]:
                directory = root / name
                directory.mkdir()
                (directory / 'config.json').write_text(json.dumps({
                    'batch_size': 32, 'use_class_weights': name == '02_weighted',
                    'learning_rate': .003,
                }))
                (directory / 'training_summary.json').write_text(json.dumps({
                    'epochs_completed': 2, 'best_epoch': 1, 'best_val_loss': .3,
                    'val_accuracy_at_best_loss': accuracy, 'max_val_accuracy': .99,
                }))
            (root / '01_failed').mkdir()
            (root / 'unrelated.txt').write_text('not an experiment')
            runs = collect_comparison(root)
            self.assertEqual([run['run'] for run in runs], ['00_baseline', '02_weighted'])
            self.assertEqual(runs[0]['val_accuracy'], .8)
            self.assertFalse(runs[0]['amp'])
            self.assertIsNone(runs[0]['delta_previous_percentage_points'])
            self.assertAlmostEqual(runs[1]['delta_previous_percentage_points'], 5)


if __name__ == '__main__':
    unittest.main()
