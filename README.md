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

## Implementierung und offen gelegte Entscheidungen
| Aspekt | Im Paper 2023 | Dieses Projekt |
|---|---|---|
| Modell | EfficientNetB2 mit drei FC-Schichten, ReLU und Dropout | EfficientNet-B2 mit Klassifikationskopf `1408 → 256 → 256 → 5`, ReLU und Dropout; 256 aus der besten Tabellenvariante (Tab. 4) abgeleitet |
| ImageNet | vortrainierte Gewichte | torchvision EfficientNet_B2_Weights.IMAGENET1K_V1 |
| Bildgröße | 224 × 224 (Abschnitt 4.3) | 224 × 224 (bilineare Resize) |
| Split | 70/15/15 | stratifiziert mit Seed 42 (Split-IDs nicht publiziert) |
| Datenbalance | Klassen mit >900 Samples werden reduziert, weitere Augmentation erwähnt | **kein** Trimmen auf 900 oder synthetische Offline-Bilder; zunächst alle 6252 gelabelten Bilder; damit eine explizite Abweichung |
| Augmentation | beschrieben, aber ohne vollständig reproduzierbare Detailparameter | horizontales Flip p=0.5 ausschließlich im Training (eigene Entscheidung) |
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
