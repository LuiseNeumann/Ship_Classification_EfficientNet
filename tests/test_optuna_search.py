import argparse
import json
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import Mock, patch

import optuna
import pandas as pd
import torch
from optuna.trial import TrialState

from cnn.config import CLASSES, Config
from optuna_search.search import (finalize_selection, initialize_output, is_better,
                                  run_search, select_best_trial, train_trial)


PARAMETERS = dict(learning_rate=3e-4, dropout=.3, weight_decay=1e-4,
                  batch_size=32, image_size=224, use_class_weights=True, label_smoothing=.05)


class OptunaSearchTests(unittest.TestCase):
    def test_accuracy_is_primary_and_loss_breaks_ties(self):
        self.assertTrue(is_better(.96, .5, .95, .1))
        self.assertFalse(is_better(.94, .1, .95, .5))
        self.assertTrue(is_better(.95, .2, .95, .3))
        self.assertFalse(is_better(.95, .3, .95, .3))

    def test_trial_loads_only_train_val_and_saves_compatible_checkpoint(self):
        trial = Mock(number=0)
        trial.should_prune.return_value = False
        loader = Mock()
        loader.dataset.df = pd.DataFrame({'label': CLASSES})
        # Epoch 2 wins despite a worse loss, epoch 3 breaks the accuracy tie.
        metrics = [(.8, .6), (.2, .8), (.7, .7), (.4, .9), (.6, .8), (.3, .9)]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            with (patch('optuna_search.search.sample_parameters', return_value=PARAMETERS),
                  patch('optuna_search.search.make_loader', return_value=loader) as make_loader,
                  patch('optuna_search.search.create_model', return_value=torch.nn.Linear(1, 5)),
                  patch('optuna_search.search.run_epoch', side_effect=metrics) as epoch,
                  patch('torch.optim.lr_scheduler.CosineAnnealingLR.step'),
                  patch('optuna_search.search.plot_history'),
                  patch('optuna_search.search.evaluate_checkpoint') as evaluate):
                score = train_trial(trial, output, epochs=3, patience=2, seed=42,
                                    num_workers=0, device=torch.device('cpu'))
            self.assertEqual(score, .9)
            self.assertEqual([call.args[0] for call in make_loader.call_args_list], ['train', 'val'])
            evaluate.assert_not_called()
            training_criterion, val_criterion = epoch.call_args_list[0].args[2], epoch.call_args_list[1].args[2]
            self.assertIsNotNone(training_criterion.weight)
            self.assertEqual(training_criterion.label_smoothing, .05)
            self.assertIsNone(val_criterion.weight)
            self.assertEqual(val_criterion.label_smoothing, 0.)
            run = output / 'trials/trial_000'
            saved = torch.load(run / 'best_efficientnet_b2.pt', weights_only=True)
            self.assertEqual(saved['best_epoch'], 3)
            self.assertEqual(set(saved['config']), {field.name for field in fields(Config)})
            Config(**saved['config'])
            summary = json.loads((run / 'training_summary.json').read_text())
            self.assertEqual(summary['val_accuracy_at_selected_checkpoint'], .9)
            self.assertEqual(summary['val_loss_at_selected_checkpoint'], .3)
            self.assertEqual(summary['status'], 'COMPLETE')
            self.assertFalse(summary['test_evaluated'])
            with self.assertRaises(FileExistsError), patch('optuna_search.search.sample_parameters', return_value=PARAMETERS):
                train_trial(trial, output, epochs=3, patience=2, seed=42,
                            num_workers=0, device=torch.device('cpu'))

    def test_pruning_saves_partial_history_and_does_not_evaluate_test(self):
        trial = Mock(number=2)
        trial.should_prune.return_value = True
        parameters = {**PARAMETERS, 'use_class_weights': False}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            with (patch('optuna_search.search.sample_parameters', return_value=parameters),
                  patch('optuna_search.search.make_loader'),
                  patch('optuna_search.search.create_model', return_value=torch.nn.Linear(1, 5)),
                  patch('optuna_search.search.run_epoch', side_effect=[(.5, .7), (.4, .8)]),
                  patch('torch.optim.lr_scheduler.CosineAnnealingLR.step'),
                  patch('optuna_search.search.plot_history'),
                  self.assertRaises(optuna.TrialPruned)):
                train_trial(trial, output, epochs=3, patience=2, seed=42,
                            num_workers=0, device=torch.device('cpu'))
            run = output / 'trials/trial_002'
            self.assertTrue((run / 'training_history.csv').is_file())
            summary = json.loads((run / 'training_summary.json').read_text())
            self.assertEqual(summary['status'], 'PRUNED')
            self.assertFalse(summary['test_evaluated'])

    def test_selection_excludes_pruned_trials_and_freezes_before_test(self):
        study = optuna.create_study(direction='maximize')
        for value, loss in [(.9, .3), (.9, .2)]:
            study.add_trial(optuna.trial.create_trial(
                value=value, user_attrs={'selected_val_loss': loss, 'best_epoch': 2,
                                         'run_dir': f'trials/trial_{len(study.trials):03d}'}))
        study.add_trial(optuna.trial.create_trial(state=TrialState.PRUNED, value=.99))
        self.assertEqual(select_best_trial(study).number, 1)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            run = output / 'trials/trial_001'
            run.mkdir(parents=True)
            (run / 'best_efficientnet_b2.pt').write_bytes(b'test checkpoint')
            self.assertEqual(finalize_selection(study, output, 3), run)
            selection = json.loads((output / 'selection.json').read_text())
            self.assertFalse(selection['test_used_for_selection'])
            self.assertEqual(selection['selected_trial'], 1)
            finalize_selection(study, output, 3)  # idempotent
            with self.assertRaises(ValueError):
                finalize_selection(study, output, 4)

    def test_contract_and_unrelated_files_are_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / 'study_config.json').write_text(json.dumps({'epochs': 30}))
            initialize_output(output, {'epochs': 30})
            with self.assertRaises(ValueError):
                initialize_output(output, {'epochs': 31})
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            marker = output / 'keep.txt'
            marker.write_text('keep')
            with self.assertRaises(FileExistsError):
                initialize_output(output, {'epochs': 30})
            self.assertEqual(marker.read_text(), 'keep')

    def test_resume_budget_and_test_are_not_repeated(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'study'
            args = argparse.Namespace(output_dir=output, study_name='smoke', trials=2,
                                      epochs=1, patience=1, seed=42, num_workers=0,
                                      device='cpu', evaluate_best=True)
            trained, evaluated = [], []

            def fake_train(trial, output, **kwargs):
                trained.append(trial.number)
                run = output / f'trials/trial_{trial.number:03d}'
                run.mkdir(parents=True)
                (run / 'best_efficientnet_b2.pt').write_bytes(b'checkpoint')
                (run / 'training_summary.json').write_text(json.dumps({'test_evaluated': False}))
                trial.set_user_attr('run_dir', str(run.relative_to(output)))
                trial.set_user_attr('selected_val_loss', .2)
                trial.set_user_attr('best_epoch', 1)
                return .9 + trial.number * .01

            def fake_evaluate(run):
                self.assertTrue((output / 'selection.json').is_file())
                evaluated.append(run)
                (run / 'training_summary.json').write_text(json.dumps({'test_evaluated': True}))
                (run / 'metriken_gesamt.json').write_text(json.dumps({'accuracy': .91}))

            with (patch('optuna_search.search.build_contract', return_value={'test': True}),
                  patch('optuna_search.search.train_trial', side_effect=fake_train),
                  patch('optuna_search.search.evaluate_checkpoint', side_effect=fake_evaluate)):
                run_search(args)
                run_search(args)
                args.trials = 3
                with self.assertRaises(ValueError):
                    run_search(args)
            self.assertEqual(trained, [0, 1])
            self.assertEqual(len(evaluated), 1)
            result = json.loads((output / 'final_result.json').read_text())
            self.assertFalse(result['target_reached'])

    def test_interrupt_on_last_trial_does_not_trigger_test_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'study'
            args = argparse.Namespace(output_dir=output, study_name='interrupt', trials=1,
                                      epochs=1, patience=1, seed=42, num_workers=0,
                                      device='cpu', evaluate_best=True)
            with (patch('optuna_search.search.build_contract', return_value={'test': True}),
                  patch('optuna_search.search.train_trial', side_effect=KeyboardInterrupt),
                  patch('optuna_search.search.evaluate_checkpoint') as evaluate):
                run_search(args)
            evaluate.assert_not_called()
            self.assertFalse((output / 'selection.json').exists())


if __name__ == '__main__':
    unittest.main()
