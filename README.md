# Schiffsklassifikation mit Modified EfficientNetB2

**Vorlage:** Salem, M. H., Li, Y., Liu, Z., & AbdelTawab, A. M. (2023). *A Transfer Learning and Optimized CNN Based Maritime Vessel Classification System*. Applied Sciences, 13(3), 1912. https://doi.org/10.3390/app13031912

## Ziel und Umfang
Reproduzierbare **Annäherung** an die *Modified EfficientNetB2*-Einzelmodellphase aus dem Paper. Mit PyTorch/torchvision, ImageNet-Pretraining, fünf Schiffsklassen (Cargo, Military, Carrier, Cruise, Tanker), stratifiziertem Train/Val/Test-Split und klassischer Evaluation.

**Nicht enthalten:** PSO-Hyperparameter-Suche, Training der anderen Modelle, Ensemble Learning, MARVEL-Externtest. Deshalb sind die publizierten 98,38 % Ensemble-Accuracy **kein direktes Ziel dieses Einzelmodells**. Das Paper nennt 97,75 % für einen modifizierten EfficientNetB2-Versuch (Tabelle 4), allerdings nicht alle notwendigen Implementierungsdetails.

## Ordner
```
Ship_Classification_EfficientNet/
├── data/
│   ├── DATEN_DOWNLOAD.md
│   ├── raw/                 # Originaldaten (nicht in ZIP enthalten)
│   ├── splits/              # stabile Train/Val/Test CSVs
│   └── prepare_data.py
├── cnn/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── auswertung/
│   ├── evaluate.py
│   └── results/             # automatisch erzeugt
├── models/                  # automatisch gespeicherte Gewichte
├── optuna_search/           # separate Hyperparametersuche, eigene Ergebnisse
├── xai/
│   ├── gradcam/             # bisherige Implementierung und Beispiele
│   ├── vanilla_gradient/
│   ├── smoothgrad/
│   ├── integrated_gradients/
│   ├── layercam/
│   └── overview/            # gemeinsame Übersichten; Einzelresultate je Methode in results/
├── tests/
├── main.py
├── requirements.txt
└── README.md
```

## Schnellstart (lokal)
Voraussetzung: Python 3.10–3.12 empfohlen, ausreichend RAM und wenn möglich eine CUDA-GPU. Bei GPU Installationsanleitung passend zum System auf https://pytorch.org/get-started/locally/ prüfen; nicht alle PyTorch-Installationen enthalten CUDA. Unter Windows PowerShell:
```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
Unter macOS/Linux stattdessen: `source .venv/bin/activate`.

### Startpunkte und generierte Dateien

`python main.py` und der nach Paketinstallation verfügbare Befehl `ship-classification-efficientnet` starten beide direkt `cnn.train.main`. Der zusätzliche dreizeilige Weiterleitungs-Wrapper unter `src/` wurde entfernt; ein zweiter Quellcodeordner ist dafür nicht nötig.

`*.egg-info/` enthält automatisch erzeugte Paketmetadaten, keinen zusätzlichen Modellcode. Diese Dateien werden nicht mehr im Projekt gepflegt und sind in `.gitignore` ausgeschlossen. Bei einer erneuten Installation bzw. einem Paketbau können sie wieder entstehen; die installierte Umgebung besitzt zusätzlich ihre eigenen notwendigen Metadaten unter `.venv/`.

Die einzigen absichtlich leeren Dateien sind die `.gitkeep`-Platzhalter unter `data/raw/`, `data/splits/` und `models/`. Sie sorgen dafür, dass die Ordner auch ohne die ignorierten Daten und Gewichte in Git erhalten bleiben.

1. Datensatz gemäß [`data/DATEN_DOWNLOAD.md`](data/DATEN_DOWNLOAD.md) downloaden und in `data/raw/` ablegen.
2. Vom Projektstamm aus:
```
python data/prepare_data.py
python main.py
```
3. Resultate öffnen unter `auswertung/results/`: `metriken_gesamt.json`, `metriken_pro_klasse.csv`, `classification_report.txt`, `konfusionsmatrix.png`, `konfusionsmatrix.csv`, `loss_kurve.png`, `accuracy_kurve.png`, `training_history.csv`, `test_predictions.csv`. Bester Checkpoint: `models/best_efficientnet_b2.pt`.

### Bei GPU-Speicherproblemen
Im Paper: Batch Size 128. Lokal ggf. weniger verwenden (wissenschaftlich als Abweichung dokumentieren):
```
python main.py --batch-size 16
```
Ohne Internet kann das automatische Laden der ImageNet-Gewichte fehlschlagen. `--no-pretrained` trainiert stattdessen von zufälliger Initialisierung, **ist aber kein Transfer Learning und keine papergetreue Einstellung**.

## Einstellungen einzeln vergleichen

Die Architektur bleibt bei allen Versuchen identisch: `1408 → 256 → 256 → 5` gemäß Tabelle 4. Seed 42, Split-CSV-Dateien, Bildvorverarbeitung, Adam, Dropout 0.5, maximal 20 Epochen und Patience 3 bleiben ebenfalls gleich. Jeder Versuch startet neu von den ImageNet-Gewichten und demselben initialisierten Klassifikationskopf, nicht vom Ergebnis des Vorgängers.

Der ursprüngliche Lauf liegt unverändert unter `auswertung/results/`; eine zusätzliche Sicherung einschließlich Checkpoint liegt unter `auswertung/results/ablation/00_baseline/`. Batchgröße 128 ohne AMP führte auf der lokalen 16-GB-GPU zu einem CUDA-Speicherfehler (`01_batch128/`). Deshalb wird AMP zunächst separat kontrolliert und dann für die folgenden Versuche beibehalten.

Die folgenden Befehle wurden **nacheinander**, jeweils nach Abschluss des vorigen Laufs, ausgeführt:

```bash
python main.py --batch-size 32 --lr 0.003 --amp --skip-test --output-dir auswertung/results/ablation/01a_amp_control_batch32
python main.py --batch-size 128 --lr 0.003 --amp --skip-test --output-dir auswertung/results/ablation/01b_amp_batch128
python main.py --batch-size 128 --lr 0.003 --amp --class-weights --skip-test --output-dir auswertung/results/ablation/02_class_weights
python main.py --batch-size 128 --lr 0.0003 --amp --class-weights --skip-test --output-dir auswertung/results/ablation/03_lower_lr
```

Für Wiederholungen **neue Ordnernamen** verwenden: Ein nicht leerer expliziter `--output-dir` wird nicht überschrieben. Im aktivierten virtuellen Environment funktioniert `python`; unter Linux kann alternativ direkt `.venv/bin/python` verwendet werden.

- `--amp`: Mixed-Precision-Training (Float16-Autocast mit GradScaler) auf CUDA; Validierung und Test bleiben Float32. Das ist eine dokumentierte technische Abweichung, keine im Paper spezifizierte Einstellung.
- `--class-weights`: Gewichte `N / (5 × n_klasse)` ausschließlich aus den **Trainingslabels**. Das ersetzt nicht das im Paper erwähnte Trimmen der Daten. Der Validierungsfehler bleibt für alle Versuche ungewichtet; gewichtete Trainings-Loss-Werte sind nicht direkt mit ungewichteten vergleichbar.
- `--lr 0.0003`: bewusste Abweichung von den `0.003` im Paper, um den Einfluss der Lernrate separat zu untersuchen.
- `--skip-test`: speichert Konfiguration, Verlauf, Kurven, `training_summary.json` und den besten Checkpoint, ohne die Testdaten auszuwerten. Die Testauswertung erfolgt erst für den anhand der Validierung ausgewählten Versuch.

Vergleich der abgeschlossenen Versuche:

```bash
python -m auswertung.compare_experiments
```

Die Tabelle und `auswertung/results/ablation/comparison.json` verwenden die **Validierungsgenauigkeit des nach kleinstem Validierungsfehler ausgewählten Checkpoints**, nicht den höchsten beliebigen Accuracy-Wert im Verlauf. Differenzen beziehen sich auf den unmittelbar vorherigen abgeschlossenen Versuch. Es handelt sich um einen schrittweisen Vergleich mit einem Seed, nicht um einen Nachweis statistischer Signifikanz oder ein vollständiges faktorielles Experiment. Architektur und Paper-Ergebnis werden damit nicht als exakt reproduziert behauptet.

Erst nach der Auswahl anhand dieser Tabelle kann der gewählte Checkpoint ohne erneutes Training auf dem Testset ausgewertet werden: `python -m auswertung.evaluate_checkpoint --run-dir PFAD_ZUM_GEWAEHLTEN_VERSUCH`. Vorhandene Testresultate werden dabei nicht überschrieben. Anschließend keine neuen Einstellungen anhand dieses Testergebnisses auswählen.

### Ergebnis des durchgeführten Vergleichs (Seed 42)

| Versuch | Änderung gegenüber dem Vorgänger | Val-Accuracy am Best-Loss-Checkpoint | Differenz |
|---|---|---:|---:|
| `00_baseline` | Ausgangslauf: Batch 32, Float32, keine Gewichte, LR 0.003 | 88.81 % | – |
| `01a_amp_control_batch32` | nur AMP eingeschaltet | 90.62 % | +1.81 Prozentpunkte |
| `01b_amp_batch128` | nur Batchgröße auf 128 erhöht | 90.83 % | +0.21 Prozentpunkte |
| `02_class_weights` | nur Klassengewichte ergänzt | 91.26 % | +0.43 Prozentpunkte |
| `03_lower_lr` | nur Lernrate auf 0.0003 gesenkt | 93.28 % | +2.03 Prozentpunkte |

Der nach diesen Validierungswerten ausgewählte Versuch `03_lower_lr` erreichte bei der abschließenden Testauswertung **93.50 % Accuracy** und **94.31 % Macro-F1** auf 938 Bildern. Der ursprüngliche Lauf hatte 89.45 % Test-Accuracy; die Verbesserung beträgt **4.05 Prozentpunkte**. Nur der ausgewählte neue Versuch wurde auf dem Testset ausgewertet. Die Auswahl wurde vorher in `auswertung/results/ablation/selection.json` festgehalten.

Sein Checkpoint liegt unter `auswertung/results/ablation/03_lower_lr/best_efficientnet_b2.pt` (beste Loss-Epoche: 3; Early Stopping nach Epoche 6). Der ursprüngliche Checkpoint unter `models/best_efficientnet_b2.pt` wurde nicht ersetzt. Die Unterschiede sind Ergebnisse dieses einen kontrollierten Laufs je Einstellung, keine allgemeine Garantie für dieselbe Verbesserung bei anderen Seeds.

## Separate Optuna-Hyperparametersuche

**Vorher/Nachher-Übersicht:** [`optuna_search/HYPERPARAMETER_VERGLEICH.md`](optuna_search/HYPERPARAMETER_VERGLEICH.md). Diese Zusammenfassung ist versionierbar; die einzelnen Trials und übrigen Optuna-Ausgaben bleiben per `.gitignore` lokal.

Die neue Suche liegt vollständig unter [`optuna_search/`](optuna_search/README.md), mit eigenen Checkpoints und einer SQLite-Studie unter `optuna_search/results/`. Start: `python -m optuna_search --evaluate-best` (nach Installation der neuen Abhängigkeiten). Budget: 20 Trials mit maximal 30 Epochen, Early Stopping und Pruning. Optimiert wird ausschließlich auf der Validation; nur der finale Gewinner wird getestet. Ziel sind 97 % Accuracy, ohne Garantie. Die bisherigen Ergebnisse und `ablation/selection.json` bleiben unverändert. Details zu Suchraum, verändertem Auswahlkriterium, Fortsetzen und Grenzen stehen in der verlinkten Anleitung.

**Abgeschlossenes Ergebnis:** 9 vollständige und 11 geprunte Trials, keine fehlgeschlagenen Versuche. Ausgewählt wurde Trial 008, Epoche 11 mit **96.80 % Validierungsgenauigkeit**. Sein einziger Testlauf ergab **95.74 % Accuracy (898/938)** und **96.25 % Macro-F1**: **+2.24 Prozentpunkte** gegenüber dem bisherigen ausgewählten Modell, aber das 97-%-Ziel wurde nicht erreicht. Der Checkpoint liegt unter `optuna_search/results/study_01/trials/trial_008/best_efficientnet_b2.pt`; Auswahl und Endergebnis unter `optuna_search/results/study_01/{selection,final_result}.json`. Der bereits früher verwendete Testsplit ist kein neuer unabhängiger Holdout; nach diesem Ergebnis wurden keine weiteren Einstellungen ausprobiert. Die bisherige XAI-Standardauswahl bleibt unverändert; den Optuna-Checkpoint dort explizit mit `--checkpoint` angeben.

## XAI: Methodenvergleich

Das gespeicherte Modell ohne neues Training erklären:

```bash
python -m xai --image data/raw/train/images/1010906.jpg --method all
```

Standardmäßig wird der anhand der Validierung ausgewählte Checkpoint verwendet. Grad-CAM liegt einschließlich der bisherigen Beispiele unter `xai/gradcam/`. Ergänzt sind Vanilla Gradient, SmoothGrad, Integrated Gradients und LayerCAM sowie eine frühere Grad-CAM-Schicht als Auflösungskontrolle. Auch bei `--method all` werden die Einzelresultate jeweils unter `xai/<methode>/results/<lauf>/` abgelegt. Die frühere Grad-CAM-Schicht erhält dort den Suffix `_highres`; nur die gemeinsamen Gegenüberstellungen und ihr Index liegen unter `xai/overview/<lauf>/`. Der bisherige Ordner `xai/comparisons/` wurde verlustfrei aufgeteilt. Einzelmethoden sind z. B. mit `--method vanilla_gradient` möglich. Ohne Methodenangabe bzw. mit `python -m xai.gradcam ...` wird weiterhin Grad-CAM verwendet. Eine höhere Auflösung oder schärfere Darstellung beweist keine bessere Erklärung. Quellen, Optionen und Grenzen: [`xai/README.md`](xai/README.md).

## Implementierung und offen gelegte Entscheidungen
| Aspekt | Im Paper 2023 | Dieses Projekt |
|---|---|---|
| Modell | EfficientNetB2 mit drei FC-Schichten, ReLU und Dropout | EfficientNet-B2 mit Klassifikationskopf `1408 → 256 → 256 → 5`, ReLU und Dropout; 256 aus der besten Tabellenvariante (Tab. 4) abgeleitet |
| ImageNet | vortrainierte Gewichte | torchvision EfficientNet_B2_Weights.IMAGENET1K_V1 |
| Bildgröße | 224 × 224 (Abschnitt 4.3) | 224 × 224 (bilineare Resize) |
| Split | 70/15/15 | stratifiziert mit Seed 42 (Split-IDs nicht publiziert) |
| Datenbalance | Klassen mit >900 Samples werden reduziert, weitere Augmentation erwähnt | **kein** Trimmen auf 900 oder synthetische Offline-Bilder; alle 6252 gelabelten Bilder; optionale Trainings-Loss-Gewichtung mit `--class-weights`, ebenfalls eine explizite Abweichung |
| Augmentation | Abb. 3 zeigt horizontales Flip mit p=0.5 | horizontales Flip p=0.5 ausschließlich im Training; identische Zufallsaugmentation wird nicht auf Validation/Test angewandt |
| Normierung | Mittelwert und Standardabweichung nicht konkret genannt | ImageNet mean/std passend zu Pretraining |
| Optimizer | Adam | Adam |
| Learning rate | 0.003 nach PSO | 0.003 fix; PSO nicht implementiert |
| Batch Size | 128 | 128 (anpassbar) |
| Epochen | 20 | max. 20 |
| Early Stopping | Patience 3 | Patience 3, Monitoring Val-Loss (eigene Entscheidung) |
| Dropout | 0.5 | 0.5 an drei Stellen (Interpretation) |
| Freeze-Strategie | als Hyperparameter genannt, optimaler Layer-Umfang fehlt | Backbone standardmäßig vollständig trainierbar, `--freeze-backbone` optional |
| Loss | Cross-entropy | CrossEntropyLoss |
| Test | erst nach Training | genau einmal nach Auswahl des besten Checkpoints auf Validation-Loss |

Das Paper enthält einige Unschärfen (u. a. Fig. 6 bezeichnet ein B2-Modell, zeigt aber teilweise B0; widersprüchliche Zahlen für B0/MobileNet). Dieses Projekt behauptet **keine bitgenaue Replikation**. Training und Metrikwerte sind vor Ausführung unbekannt.

## Zur Interpretation der Metriken
- Gesamt-Accuracy wird über alle Testbilder berechnet.
- Precision/Recall/F1 jeweils pro Klasse sowie macro- und supportgewichtete Mittelwerte.
- Specificity als One-vs-Rest `(TN)/(TN+FP)` je Klasse und macro-Mittelwert.
- `accuracy_ovr` je Klasse ist One-vs-Rest-Accuracy, **nicht** dasselbe wie der in manchen Tabellen im Paper als „Acc“ aufgeführte klassenweise Trefferanteil/Recall. Metrikdefinitionen im Paper sind teils inkonsistent; wir verwenden die üblichen explizit genannten Formeln.
- Confusion Matrix: Zeilen tatsächliche, Spalten vorhergesagte Klasse.
- Für belastbare Vergleichbarkeit: Split-CSV, `config.json`, Seed, Softwarestände und Checkpoint sichern. Identische Resultate zum Paper werden nicht garantiert.

## Literatur
Salem et al. (2023), insb. Abschnitte 3.3, 4.1, 4.3, 4.4; Abbildungen 1 und 6; Tabellen 3–6.
Leonidas & Jie (2021), *Information*, 12, 302, https://doi.org/10.3390/info12080302 (Vorgängerarbeit, anderer Backbone ResNet-152).
