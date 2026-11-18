# Hyperparameter: vor und nach Optuna

**Vor Optuna** bezeichnet hier den bis dahin ausgewählten besten Lauf `03_lower_lr`, nicht den ursprünglichen Ausgangslauf mit Lernrate 0.003. **Nach Optuna** bezeichnet den anhand der Validierung ausgewählten Trial 008 der ersten Studie.

Diese Übersicht bleibt in Git versionierbar. Die einzelnen Trials und alle übrigen Dateien unter `optuna_search/results/` bleiben lokal und werden nicht gepusht.

## Gesuchte Hyperparameter

| Hyperparameter | Vor Optuna: `03_lower_lr` | Nach Optuna: `trial_008` |
|---|---|---|
| Startlernrate | `0.0003` | `0.00016971391568471937` |
| Dropout an allen drei Stellen | `0.5` | `0.4` |
| Weight Decay | `0` (Adam-Standard, keine Gewichtsregularisierung) | `0.00011134097843203769` (AdamW) |
| Batchgröße | `128` | `32` |
| Bildgröße | `224 × 224` | `260 × 260` |
| Klassengewichte im Trainings-Loss | Ein: inverse Trainingshäufigkeit `N / (5 × n_klasse)` | Aus |
| Label Smoothing im Trainings-Loss | `0.0` | `0.0` |

Optuna variierte diese sieben Parameter. Der Weight Decay wird bei AdamW entkoppelt vom Gradientenupdate angewandt; die Optimizer unterscheiden sich daher nicht nur durch den Zahlenwert.

## Zusätzlich geändertes Trainings- und Auswahlverfahren

Diese Einstellungen wurden für die gesamte Optuna-Studie festgelegt, **nicht von Optuna gesucht**.

| Einstellung | Vor Optuna | Nach Optuna |
|---|---|---|
| Optimizer | Adam | AdamW |
| Lernratenverlauf | Konstant | `CosineAnnealingLR`, `T_max=30`, minimale LR = 1 % der Startlernrate |
| Maximale Epochen | `20` | `30` |
| Early-Stopping-Patience | `3` | `6` |
| Checkpoint-Auswahl / Early-Stopping-Monitor | Kleinster Validierungs-Loss | Höchste Validierungs-Accuracy; bei Gleichstand kleinerer Validierungs-Loss |
| DataLoader-Worker | `0` | `4` |
| Hyperparametersuche | Vorherige schrittweise Ablationsreihe | 20 Trials, TPE-Sampler, Median-Pruning |

Die Optuna-Studie endete mit 9 vollständigen und 11 geprunten Trials, ohne fehlgeschlagene Versuche. Jeder Trial startete neu von den ImageNet-Gewichten, nicht vom vorherigen Modell.

## Unverändert

- Modell: EfficientNet-B2 mit Klassifikationskopf `1408 → 256 → 256 → 5`, ReLU und Dropout.
- ImageNet-Pretraining; Backbone vollständig trainierbar.
- Seed `42`; dieselben Split-CSV-Dateien mit 4.376 Trainings-, 938 Validierungs- und 938 Testbildern.
- Trainingsaugmentation: horizontales Spiegeln mit Wahrscheinlichkeit `0.5`.
- Quadratisches Resize und ImageNet-Normierung; keine Zufallsaugmentation in Validierung oder Test.
- Cross-Entropy-Loss; Validierungs-Loss immer ungewichtet und ohne Label Smoothing.
- Training mit AMP/Float16 und GradScaler; Validierung und Test in Float32.
- Adam/AdamW-Standardwerte: `betas=(0.9, 0.999)`, `eps=1e-8`, `amsgrad=False`.

## Resultate der ausgewählten Checkpoints

| Kennzahl | Vor Optuna | Nach Optuna |
|---|---:|---:|
| Ausgewählte Epoche | 3 | 11 |
| Tatsächlich trainierte Epochen | 6 | 17 |
| Validierungs-Accuracy am ausgewählten Checkpoint | 93,28 % | 96,80 % |
| Validierungs-Loss am ausgewählten Checkpoint | 0,19654 | 0,16121 |
| Test-Accuracy | 93,50 % | **95,74 %** |
| Richtige Testvorhersagen | 877 / 938 | **898 / 938** |
| Test-Macro-F1 | 94,31 % | **96,25 %** |

Die Test-Accuracy stieg um **2,24 Prozentpunkte**. Das Ziel von **97 % wurde nicht erreicht**.

**Einordnung:** Mehrere Hyperparameter und das Auswahlverfahren wurden gleichzeitig geändert. Die Verbesserung lässt sich deshalb nicht einer einzelnen Änderung zuschreiben. Die Validierungswerte beziehen sich jeweils auf den tatsächlich ausgewählten Checkpoint, nicht auf einen anderen Höchstwert im Trainingsverlauf. Nur der finale Optuna-Validierungssieger wurde auf dem Testset ausgewertet; der bereits früher verwendete Testsplit ist kein neuer unabhängiger Holdout. Es handelt sich nicht um einen statistisch abgesicherten Mehrseed-Vergleich.

## Lokale Originaldateien

Die Zahlen stammen aus den gespeicherten Konfigurationen, Trainingszusammenfassungen und Metriken:

- Vor Optuna: `auswertung/results/ablation/03_lower_lr/{config,training_summary,metriken_gesamt}.json`; Optimizer-Einstellungen aus `cnn/train.py`.
- Nach Optuna: `optuna_search/results/study_01/trials/trial_008/{config,hyperparameters,training_summary,metriken_gesamt}.json`.
- Auswahl: `optuna_search/results/study_01/selection.json`.
- Neuer Checkpoint: `optuna_search/results/study_01/trials/trial_008/best_efficientnet_b2.pt`.

Diese Originaldateien sind nicht Bestandteil des Git-Pushs. Bisherige Checkpoints und Ergebnisse bleiben lokal erhalten.
