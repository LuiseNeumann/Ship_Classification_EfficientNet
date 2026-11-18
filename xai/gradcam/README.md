# Grad-CAM für EfficientNet-B2

Grad-CAM erklärt eine **gewählte Klasse** für ein einzelnes Bild. Standardmäßig wird die vorhergesagte Klasse erklärt. Als Zielschicht dient `model.features[-1]`, der letzte räumliche Feature-Block vor dem globalen Pooling. Seine Aktivierungen werden mit den räumlich gemittelten Gradienten des Klassen-Logits gewichtet, aufsummiert, mit ReLU auf positive Beiträge beschränkt und als Heatmap hochskaliert.

## Start

Vom Projektstamm aus, mit aktivierter Python-Umgebung:

```bash
python -m xai.gradcam --image data/raw/train/images/1010906.jpg
```

Unter Linux funktioniert auch `.venv/bin/python -m xai ...` ohne Aktivieren der Umgebung. Standardmäßig wird der in `auswertung/results/ablation/selection.json` ausgewählte Checkpoint geladen, aktuell `03_lower_lr`. Existiert keine Auswahl-Datei, wird `models/best_efficientnet_b2.pt` verwendet. Der verwendete Pfad wird ausgegeben und gespeichert. Ein fehlender ausgewählter Checkpoint führt zu einer Fehlermeldung, nicht zu einem stillen Modellwechsel.

Andere Klasse oder anderes Modell erklären:

```bash
python -m xai.gradcam --image data/raw/train/images/1010906.jpg --target-class tanker --output-dir xai/gradcam/results/new_tanker_example
python -m xai.gradcam --image data/raw/train/images/1010906.jpg --checkpoint models/best_efficientnet_b2.pt --device cpu
```

`--alpha 0.45` steuert die Deckkraft der Heatmap. Ein expliziter Ausgabeordner muss neu oder leer sein; vorhandene Ergebnisse werden nicht überschrieben. Ohne `--output-dir` entsteht ein eindeutig benannter Unterordner in `xai/gradcam/results/`. Die bisherigen Beispiele wurden unverändert aus `xai/results/` hierher verschoben. `python -m xai` bleibt als Einstieg für Grad-CAM nutzbar.

Mit `--layer features.3.1` kann eine frühere Schicht mit 28 × 28 statt 7 × 7 räumlichen Positionen untersucht werden. Das ändert die Erklärung, nicht die Modellgewichte. Die Grad-CAM-Rechenregel wurde beim Verschieben nicht geändert; die gemeinsame Darstellung bietet jetzt zusätzlich eine dokumentierte Perzentilskalierung (`--percentile 100` für die frühere Maximalskalierung) und kennzeichnet leere Karten ausdrücklich. Methodenvergleich und Quellen: [`../README.md`](../README.md).

## Dateien pro Bild

- `grad_cam.png`: Übersicht mit Original, Heatmap und Overlay, einschließlich Vorhersage und erklärter Klasse.
- `original.png`, `heatmap.png`, `overlay.png`: Einzelbilder in der ursprünglichen Bildgröße.
- `heatmap.npy`: auf die Originalgröße interpolierte, normalisierte numerische Heatmap (Werte 0–1).
- `prediction.json`: Checkpoint, Zielschicht, Klassen, Softmax-Scores und Vorverarbeitung; auch eine leere Heatmap wird ausdrücklich vermerkt.

Die Vorverarbeitung entspricht der Validierung: RGB, Resize auf die gespeicherte Bildgröße (hier 224 × 224), Tensor und ImageNet-Normalisierung. Es gibt keine Zufallsaugmentation. Auch bei AMP-trainierten Checkpoints wird Grad-CAM hier mit Float32 und aktiviertem Autograd berechnet. Das Modell läuft im Eval-Modus; es werden weder Gewichte aktualisiert noch neue ImageNet-Gewichte heruntergeladen. Die bisherigen Trainings- und Testresultate bleiben unverändert.

## Interpretation und Grenzen

Warme Farben markieren stärkere **relative positive Beiträge zur erklärten Klasse**, kalte Farben schwächere. Die letzte Feature-Map ist bei 224 × 224 Eingabepixeln nur 7 × 7 groß: Eine hochskalierte Heatmap ist keine pixelgenaue Segmentierung. Karten werden einzeln normalisiert; gleiche Farben in verschiedenen Bildern bedeuten daher nicht gleich starke absolute Evidenz. Grad-CAM beweist weder eine kausale Entscheidungsregel noch eine richtige Klassifikation. Softmax-Scores sind keine kalibrierten Wahrscheinlichkeiten. Die Testdaten nicht anhand dieser Erklärungen zur weiteren Parameterwahl benutzen.

Implementierung nach Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization* (2017): https://arxiv.org/abs/1610.02391
