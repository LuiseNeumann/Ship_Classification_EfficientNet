# Optuna-Suche: EfficientNet-B2

Separate Suche mit **20 Trials, maximal 30 Epochen je Trial**, Seed 42 und unveränderten Split-CSV-Dateien. Ziel: 97 % Test-Accuracy, **keine Ergebnisgarantie**. Bisherige Modelle, Ablationen und deren Auswahl bleiben unverändert.

Eine versionierbare Gegenüberstellung der Einstellungen und Resultate steht in [`HYPERPARAMETER_VERGLEICH.md`](HYPERPARAMETER_VERGLEICH.md). Einzelne Trials, Checkpoints, Datenbank, Logs und Locks unter `results/` sind durch `.gitignore` vom Push ausgeschlossen.

## Ergebnis der abgeschlossenen Studie 01

20 Trials abgeschlossen: **9 COMPLETE, 11 PRUNED, 0 FAIL**; insgesamt 235 trainierte Epochen. Laufzeit ungefähr 29 Minuten auf der RTX 4080 SUPER. Die vorherige grobe Schätzung von mehreren Stunden war zu konservativ.

Die ausschließlich anhand der Validation eingefrorene Auswahl ist **Trial 008, Epoche 11** (Early Stopping nach Epoche 17). Trial 012 hatte dieselbe Validierungsgenauigkeit, aber einen höheren zugehörigen Loss; daher gewann Trial 008 gemäß dem vorher definierten Tie-Breaker.

| Kennzahl | Ergebnis |
|---|---:|
| Validierungsgenauigkeit des gewählten Checkpoints | 96.80 % |
| Zugehöriger Validierungs-Loss | 0.16121 |
| Test-Accuracy | **95.74 %** (898 / 938 korrekt) |
| Test-Macro-F1 | **96.25 %** |
| Vorheriger ausgewählter Lauf: Test-Accuracy | 93.50 % (877 / 938) |
| Verbesserung der Test-Accuracy | **+2.24 Prozentpunkte** |

**97 % wurden nicht erreicht.** Bei 938 Testbildern wären mindestens 910 richtige Vorhersagen erforderlich, also 12 mehr als hier. Das ist ein Ergebnisvergleich auf demselben schon früher ausgewerteten Testsplit, kein neuer unabhängiger Holdout oder statistisch abgesicherter Mehrseed-Vergleich. Es wurden nach diesem Testergebnis keine weiteren Trials gestartet und keine anderen Trial-Checkpoints getestet.

Gefundene Parameter: Lernrate **0.0001697139**, Dropout **0.4**, AdamW Weight Decay **0.000111341**, Batchgröße **32**, Bildgröße **260 × 260**, **keine Klassengewichte**, **kein Label Smoothing**. Daraus lässt sich nicht isoliert ableiten, welche einzelne Änderung die Verbesserung verursacht hat.

- Checkpoint: [`results/study_01/trials/trial_008/best_efficientnet_b2.pt`](results/study_01/trials/trial_008/best_efficientnet_b2.pt)
- Eingefrorene Auswahl: [`results/study_01/selection.json`](results/study_01/selection.json)
- Endergebnis: [`results/study_01/final_result.json`](results/study_01/final_result.json)
- Alle Trials: [`results/study_01/trials.csv`](results/study_01/trials.csv)
- Testmetriken und Konfusionsmatrix: [`results/study_01/trials/trial_008/`](results/study_01/trials/trial_008/)
- Vollständiges Protokoll: [`results/study_01.log`](results/study_01.log)

Die Ergebnisdateien sind lokal vorhanden und weiterhin von Git ausgeschlossen. Alte Checkpoints und `auswertung/results/ablation/selection.json` wurden nicht ersetzt; der XAI-Standard bleibt deshalb beim früheren Modell. Für das neue Modell `--checkpoint` explizit auf Trial 008 setzen.

## Start und Fortsetzen

Vom Projektstamm im installierten Environment:

```bash
uv sync --frozen
python -m optuna_search --evaluate-best
```

Ohne aktiviertes Environment: `.venv/bin/python -m optuna_search --evaluate-best`. Alternativ Installation mit `pip install -r requirements.txt`. CUDA wird automatisch verwendet; Training mit AMP, Validierung/Test in Float32. Ohne CUDA ist ein langsamer CPU-Lauf möglich. Bei Bedarf `--num-workers 0` (vor dem ersten Start festlegen).

Derselbe Befehl setzt dieselbe Studie fort. `--trials 20` bedeutet **insgesamt 20 Versuche**, nicht 20 zusätzliche. Für andere Einstellungen einen **neuen** `--output-dir` verwenden. Einstellungen, Quellcode, Softwareversionen und Split-Prüfsummen werden festgehalten und beim Fortsetzen geprüft. Ein Dateilock verhindert parallele Prozesse auf derselben Studie. Unterbrochene Trials werden als fehlgeschlagen behalten; sie werden nicht mitten in einer Epoche fortgesetzt und zählen zum Budget. OOM und nichtendliche Metriken zählen ebenfalls als fehlgeschlagene Trials; sonstige Fehler stoppen den Lauf.

## Suchraum

| Parameter | Bereich |
|---|---|
| Lernrate | 0.00003–0.0008, logarithmisch |
| Dropout (alle drei Stellen) | 0.1–0.6 in 0.1-Schritten |
| AdamW Weight Decay | 0.000001–0.01, logarithmisch |
| Batchgröße | 32 oder 64 |
| Bildgröße | 224 oder 260 Pixel, quadratisch |
| inverse Trainings-Klassengewichte | aus/ein |
| Label Smoothing, nur Training | 0, 0.05 oder 0.1 |

Fix: dieselbe Architektur `1408 → 256 → 256 → 5`, ImageNet-Initialisierung für jeden neuen Trial, vollständig trainierbarer Backbone, horizontales Flip im Training, ImageNet-Normierung. **Keine Fortsetzung alter Modelle.** AdamW statt Adam; CosineAnnealingLR über maximal 30 Epochen bis 1 % der Startlernrate. Kein Warm-up. Diese Entscheidungen sind bewusste Abweichungen von der Ablationsreihe und dem Paper. Batchgröße 128 ist hier nicht enthalten, um auch 260-Pixel-Bilder auf der lokalen 16-GB-GPU sicherer trainieren zu können.

Die ersten beiden Trials sind vorgegebene Startpunkte: LR 0.0003, Weight Decay 0.00001, Batch 64, Klassengewichte ein, Label Smoothing aus; einmal Dropout 0.5/Bildgröße 224, einmal Dropout 0.3/Bildgröße 260. Sie zählen zum Budget und sind **keine exakte Wiederholung** der früheren Baseline.

Danach Optuna `TPESampler` mit Seed 42 und fünf Start-Trials; `MedianPruner` nach fünf abgeschlossenen Start-Trials, ab Epoche 5 und nur bei mindestens drei Vergleichswerten. Gemeldet wird die bis dahin beste Validierungsgenauigkeit. Early Stopping mit Patience 6, wobei eine höhere Accuracy oder bei gleicher Accuracy ein kleinerer Loss als Verbesserung zählt. Die TPE-Zufallsfolge ist bei identischer ununterbrochener serieller Ausführung reproduzierbar; beim Fortsetzen startet sie mit `42 + Anzahl bisher angelegter Trials`, also **nicht bitidentisch** zur ununterbrochenen Folge. Hardware/PyTorch können zusätzlich numerische Abweichungen verursachen.

## Auswahl und Testschutz

- Objective: **maximale Validierungsgenauigkeit**. Innerhalb eines Trials entscheidet bei gleicher Accuracy der kleinere ungewichtete, ungesmoothete Validierungs-Loss; bei vollständigem Gleichstand die frühere Epoche.
- Finale Auswahl nur unter **COMPLETE**-Trials: höchste Accuracy, dann kleinerer zugehöriger Loss, dann frühere Trial-Nummer. `study.best_trial` berücksichtigt nicht alle diese Tie-Breaker; maßgeblich ist `selection.json`.
- Der Checkpoint enthält genau die zugehörige Epoche, nicht eine andere Best-Loss-Epoche. Das frühere Training wählte ausschließlich nach minimalem Validierungs-Loss: Die neue Studie ist eine Optimierung, **keine kontrollierte Einzelfaktor-Ablation**.
- Während der Suche werden ausschließlich `train` und `val` geladen. Die Test-CSV wird nur für ihre Prüfsumme gelesen, nicht für Labels/Vorhersagen/Metriken verwendet.
- Erst nach Ausschöpfen des Trial-Budgets wird die Auswahl in `selection.json` eingefroren. `--evaluate-best` testet ausschließlich diesen gespeicherten Checkpoint, ohne erneutes Training. Ohne diese Option bleibt der Test unberührt; man kann denselben Befehl später um die Option ergänzen.
- Bestehende Testresultate werden nicht überschrieben; nach eingefrorener Auswahl sind keine zusätzlichen Trials im selben Ordner erlaubt. Ein Abbruch vor Budgetende löst keine Testauswertung aus.
- Der Testsatz wurde bereits für frühere Modelle verwendet. Die erneute Auswertung ist **kein neuer unabhängiger Holdout**. Wiederholtes Nachoptimieren nach Sichtung der Testscores würde die Aussagekraft weiter reduzieren. 20 Trials auf derselben Validation bergen außerdem Validierungs-Overfitting; kein Nachweis statistischer Signifikanz und keine Mehrseed-Absicherung.

## Ausgaben

```text
optuna_search/results/study_01/
├── study.sqlite3             # Optuna-Trials, Parameter, Zwischenwerte
├── study_config.json         # Protokoll, Suchraum, Software, Prüfsummen
├── source/                   # unveränderter Quellcode-Snapshot
├── progress.json             # aktueller Sieger und COMPLETE/PRUNED/FAIL-Zähler
├── trials.csv                # Tabelle aller Trials
├── trials/trial_000/          # analog für weitere Trials
│   ├── config.json           # ausschließlich kompatible cnn.config.Config-Felder
│   ├── hyperparameters.json  # zusätzliche Optimizer-/Loss-Einstellungen
│   ├── best_efficientnet_b2.pt
│   ├── training_history.csv  # nach jeder Epoche aktualisiert
│   ├── training_summary.json
│   └── *_kurve.png
├── selection.json            # erst nach Ende der Suche, vor dem Test geschrieben
└── final_result.json         # erst nach Test des Siegers, inklusive Zielvergleich
```

Die Testmetriken, Konfusionsmatrix und Vorhersagen liegen nur im gewählten Trial-Ordner. Pruned/fehlgeschlagene Trials bleiben zur Nachvollziehbarkeit erhalten; ihre Checkpoints werden nicht als Gewinner ausgewählt. `training_summary.json` und der Verlauf zeigen auch während eines laufenden Trials den Fortschritt; `progress.json` wird nach jedem Trial aktualisiert. Der hier gestartete Hintergrundlauf protokolliert zusätzlich nach `optuna_search/results/study_01.log` (neben dem Studienordner, damit der Schutz nichtleerer Ordner erhalten bleibt).

Checkpoints bleiben mit `auswertung.evaluate_checkpoint` und XAI kompatibel. Für XAI den neuen Gewinner **explizit** angeben, z. B. `python -m xai --checkpoint optuna_search/results/study_01/trials/trial_000/best_efficientnet_b2.pt --image PFAD --method all` (Trial-Nummer aus `selection.json`). Die bisherige XAI-Standardauswahl wird nicht geändert.
