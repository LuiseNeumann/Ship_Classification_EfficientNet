# XAI: Methoden für feinere Heatmaps

Die bisherige Grad-CAM-Implementierung einschließlich der ursprünglichen Beispiele liegt jetzt vollständig unter **`gradcam/`**. Die Grad-CAM-Rechenregel und die alten Ergebnisdateien wurden beibehalten. Weitere Methoden liegen getrennt daneben:

```text
xai/
├── gradcam/                 # Original-Grad-CAM und frühere Beispiele in results/
├── vanilla_gradient/        # Pixelgradienten des Klassen-Logits
├── smoothgrad/              # Mittelwert verrauschter Pixelgradienten
├── integrated_gradients/    # Attribution relativ zu einer RGB-Referenz
├── layercam/                # räumliche positive Gradienten, frühere Feature-Map
├── common.py                # gemeinsames Laden, Vorverarbeitung und Darstellung
├── input_gradients.py       # RGB-Rücktransformation und korrekte Normalisierungskette
├── cli.py                   # Einzelmethoden und Vergleich
└── overview/                # nur gemeinsame Gegenüberstellungen, nicht versioniert
```

## Recherche und Auswahl

| Methode | Warum sie feinere Karten liefern kann | Grenze / Bedeutung |
|---|---|---|
| **Grad-CAM** [1] | Referenz mit letzter Schicht `features.8`, hier 7 × 7 Positionen | grobe positive Klassen-Evidenz; Hochskalieren erzeugt keine Details |
| **Grad-CAM, frühere Schicht** | Kontrollversuch an `features.3.1`, hier 28 × 28 Positionen | mehr räumliche Details, aber potenziell mehr Hintergrund; nicht automatisch besser |
| **Vanilla Gradient** [2] | Ableitung des Klassen-Logits nach jedem RGB-Eingabepixel; `max_RGB(abs(Gradient))` | lokale absolute Sensitivität, häufig verrauscht; Vorzeichen wird in der Heatmap nicht dargestellt |
| **SmoothGrad** [3] | Mittelt Gradienten von 50 Gauß-verrauschten Kopien; reduziert häufig visuelles Rauschen | absolute Sensitivität des gemittelten Gradienten; Qualität hängt vom Rauschen ab |
| **Integrated Gradients** [4] | Integriert Gradienten zwischen Referenz und Bild und kann lokale Sättigung umgehen | baseline-relative Attribution, nicht garantierte Schärfe; Referenz beeinflusst das Ergebnis |
| **LayerCAM** [5] | Nutzt positive Gradienten **pro räumlicher Position**, nicht deren globalen Mittelwert; hier ebenfalls `features.3.1` (28 × 28) | positive räumliche CAM-Evidenz; Schichtwahl bleibt wichtig |

Die primäre Motivation für LayerCAM ist ausdrücklich die geringe räumliche Auflösung letzter CNN-Schichten [5]. Die Autoren weisen zusätzlich auf mögliche Rasterartefakte direkt vor Downsampling hin; deshalb wird hier ein früherer Block innerhalb der Stufe verwendet. Das ist eine dokumentierte Anpassung für EfficientNet-B2, keine Reproduktion ihrer VGG-/ResNet-Versuche. Es wird **ein LayerCAM-Layer** verwendet, keine hierarchische Mehrschicht-Fusion.

Ein einfaches Ersetzen aller ReLU-Gradienten durch Guided Backprop wird bewusst nicht als Standard ergänzt: EfficientNet nutzt im Backbone überwiegend SiLU. Außerdem zeigen die Sanity-Check-Untersuchungen [6], dass visuell scharfe Karten nicht allein als verlässliche Erklärung gelten dürfen.

**Wichtig:** „präziser“ kann höhere räumliche Auflösung, weniger Rauschen oder höhere Erklärungstreue bedeuten. Das sind verschiedene Ziele. Ohne Objektmasken bzw. Bounding Boxes gibt es hier keine gemessene pixelgenaue Lokalisationsgenauigkeit. Die Bilder erlauben einen qualitativen Vergleich, keinen Nachweis einer überlegenen Methode.

## Bereits erzeugte Vergleiche

- [Kreuzfahrtschiffe: gemeinsame Overlays](overview/methods_example_cruise/comparison.png) und [Heatmaps](overview/methods_example_cruise/comparison_heatmaps.png).
- [Tanker: gemeinsame Overlays](overview/methods_example_tanker/comparison.png) und [Heatmaps](overview/methods_example_tanker/comparison_heatmaps.png).
- Einzelbeispiele: [Grad-CAM](gradcam/results/methods_example_cruise/grad_cam.png), [Vanilla Gradient](vanilla_gradient/results/methods_example_cruise/vanilla_gradient.png), [SmoothGrad](smoothgrad/results/methods_example_cruise/smoothgrad.png), [Integrated Gradients](integrated_gradients/results/methods_example_cruise/integrated_gradients.png), [LayerCAM](layercam/results/methods_example_cruise/layercam.png).

Verwendet wurden jeweils die ersten Einträge der Klassen `cruise` (`1010906.jpg`) und `tanker` (`2778079.jpg`) in der nach Bildpfad sortierten **Validierungs-CSV**; keine Auswahl anhand der Heatmap-Qualität und keine Testbilder. Pro Vergleich bleiben Bild, Checkpoint, Zielklasse und Darstellungsparameter gleich. LayerCAM fokussiert in diesen beiden Beispielen visuell stärker auf einzelne Schiffsteile als die frühere Grad-CAM-Schicht. Vanilla bleibt feiner, aber verrauscht. SmoothGrad verbessert das Bild nicht durchgängig: Beim Tanker wird auch Wasser stärker betont. Das ist keine gemessene Rangliste der Methoden.

Die relative IG-Vollständigkeitsabweichung beträgt mit 256 Schritten etwa **0.79 %** beim Kreuzfahrtschiff und **0.036 %** beim Tanker. Im anfänglichen numerischen Kontrollversuch waren es beim Kreuzfahrtschiff mit 128 Schritten noch 6.34 %. Diese Werte prüfen die Integration, nicht die räumliche Richtigkeit der Karte.

Die alten Beispiele unter `gradcam/results/` sind unverändert erhalten. Insbesondere zeigt das alte `gradcam/results/example_tanker/` weiterhin ein **Kreuzfahrtschiffbild mit Zielklasse tanker**; der neue Vergleich `overview/methods_example_tanker/` verwendet dagegen das tatsächlich als Tanker gelabelte Validierungsbild. Die neuen Einzelresultate dazu liegen in den Methodenordnern unter `results/methods_example_tanker/`, nicht im Übersichtsordner.

## Ausführen

Im Projektstamm, unter Linux mit der vorhandenen Umgebung:

```bash
.venv/bin/python -m xai --image data/raw/train/images/1010906.jpg --method all
```

Das lädt den anhand der Validierung gewählten Checkpoint und berechnet **nacheinander**, mit Fortschrittsanzeige, alle Methoden für dasselbe Bild und dieselbe Zielklasse. Ohne `--target-class` ist das die Vorhersage auf dem unveränderten Bild. Die Zielklasse bleibt auch bei verrauschten Kopien und IG-Zwischenbildern fest.

Einzelmethoden:

```bash
.venv/bin/python -m xai --image data/raw/train/images/1010906.jpg --method vanilla_gradient
.venv/bin/python -m xai --image data/raw/train/images/1010906.jpg --method smoothgrad --samples 50 --noise 0.1
.venv/bin/python -m xai --image data/raw/train/images/1010906.jpg --method integrated_gradients --steps 256 --baseline black
.venv/bin/python -m xai --image data/raw/train/images/1010906.jpg --method layercam
.venv/bin/python -m xai.gradcam --image data/raw/train/images/1010906.jpg
```

Mit `--target-class tanker` kann eine andere Klasse untersucht werden. Das verwandelt ein Kreuzfahrtschiffbild **nicht** in ein Tankerbild; eine positive CAM-Karte kann entsprechend leer sein. `--checkpoint PFAD` wählt explizit ein anderes Modell, `--device cpu` die CPU. `--batch-size 8` steuert nur die Verarbeitung von Rausch-/Integrationskopien, nicht die Trainingseinstellung. Bei wenig Speicher diesen Wert verringern.

### Kontrollierte Schichtwahl

`gradcam_highres` und `layercam` verwenden standardmäßig denselben Block `features.3.1`. So lassen sich zwei Effekte getrennt betrachten:

1. `gradcam` gegenüber `gradcam_highres`: gleiche Grad-CAM-Rechenregel, andere Schicht.
2. `gradcam_highres` gegenüber `layercam`: gleiche Schicht, andere Gewichtung.

Mit `--layer features.8` oder `--layer features.3.1` kann die Schicht für CAM-Methoden explizit gesetzt werden. Bei `--method all --layer ...` gilt diese Vorgabe für **alle drei CAM-Varianten**, die Schichtkontrolle ist dann gegebenenfalls doppelt.

## Was gespeichert wird

Einzelmethoden und Läufe mit `--method all` schreiben die Resultate jeweils in die zugehörigen Methodenordner. Der alte Sammelordner `comparisons/` wurde aufgeteilt; die bisherigen Bild- und Arraydateien wurden dabei unverändert verschoben. Die Namen `methods_example_cruise` und `methods_example_tanker` vermeiden eine Kollision mit den älteren Grad-CAM-Beispielen.

Beispiel für `--method all --run-name mein_vergleich`:

```text
xai/gradcam/results/mein_vergleich/
xai/gradcam/results/mein_vergleich_highres/
xai/vanilla_gradient/results/mein_vergleich/
xai/smoothgrad/results/mein_vergleich/
xai/integrated_gradients/results/mein_vergleich/
xai/layercam/results/mein_vergleich/
xai/overview/mein_vergleich/                 # nur die drei gemeinsamen Übersichtsdateien
```

Ohne `--run-name` wird ein eindeutiger Name aus Bildname, Klasse und Zeitstempel erzeugt. Alle Zielordner werden vor dem ersten Schreiben überprüft; vorhandene Ergebnisse werden nicht überschrieben.

`--output-dir PFAD` bedeutet bei einer **Einzelmethode** weiterhin den genauen Ausgabeordner. Bei **`--method all`** ist es dagegen ein alternativer **Basisordner**: Darunter werden die oben gezeigten Methodenordner und `overview/` angelegt. Der Basisordner darf existieren, solange die konkreten Lauf-Zielordner neu oder leer sind. Beispiel: `--method all --output-dir /tmp/opencode/meine_xai_laeufe --run-name versuch1`.

- `comparison.png`: Gegenüberstellung der Overlays, einschließlich Original.
- `comparison_heatmaps.png`: Gegenüberstellung der Heatmaps.
- `comparison.json`: Methoden, Laufzeiten, Zielklasse und Provenienz.
- Pro Methode: Original, Heatmap, Overlay, Methodenübersicht und `prediction.json`.
- `heatmap.npy`: dargestellte, einzeln skalierte Karte in der Originalbildgröße.
- `attribution.npy` bei Input-Methoden: **vorzeichenbehaftete, unskalierte** RGB-Gradienten bzw. IG-Attributionen, Form `[3, 224, 224]`.

SHA-256-Prüfsummen dokumentieren, dass innerhalb eines Vergleichs dasselbe Bild und derselbe Checkpoint verwendet wurden. RGB-Konvertierung, Bildgröße und Normalisierung entsprechen der Validierung. Input-Gradienten werden nach den **unnormalisierten RGB-Pixeln des verkleinerten Bildes** abgeleitet; die ImageNet-Normalisierung liegt dabei im Rechengraphen. Damit werden Kanal-Skalierungen korrekt berücksichtigt.

Nur `comparison.png`, `comparison_heatmaps.png` und `comparison.json` liegen im gemeinsamen Ordner `overview/<lauf>/`. Die Bilder, Einzelübersichten, Roh-Attributionen und `prediction.json` verbleiben bei der jeweiligen Methode. `comparison.json` verweist mit relativen `result_directory`-Pfaden auf diese Ordner.

## Darstellung und numerische Prüfungen

Die Heatmaps der verschiedenen Methoden messen **nicht dieselbe Größe**. Insbesondere bedeutet ein warmer Pixel bei Vanilla/SmoothGrad eine hohe absolute Sensitivität, nicht zwingend positive Evidenz für die Klasse. Bei IG zeigt die Heatmap die Summe absoluter RGB-Attributionen; negative Beiträge bleiben in `attribution.npy` erhalten. Bei CAMs werden negative Kartenwerte durch ReLU ausgeblendet.

- Standardmäßig wird für die **Darstellung** beim 99. Perzentil gekappt [3]. Das verhindert, dass einzelne Extremwerte den Rest der Karte unsichtbar machen. `--percentile 100` deaktiviert diese Kontrastanpassung. Sie fügt keine räumliche Information hinzu und verändert die gespeicherten Roh-Attributionen nicht.
- Jede Karte wird separat skaliert. Dieselbe Farbe bedeutet zwischen Methoden oder Bildern nicht dieselbe absolute Wichtigkeit. Es wird kein nachträglicher Schärfefilter verwendet.
- SmoothGrad nutzt ein lokales RNG mit `--seed 42`, ohne den globalen Zufallszustand zu ändern. `--noise 0.1` bedeutet Sigma = 10 % der RGB-Wertespanne des konkreten Bildes, vor der Normalisierung. Die Gauß-Störungen werden nicht abgeschnitten. Vorzeichenbehaftete Gradienten werden zuerst gemittelt; erst danach wird der Betrag für die Anzeige gebildet.
- IG verwendet standardmäßig eine schwarze RGB-Referenz und 256 Trapezintervalle. Ein schwarzes Bild ist **nicht** dasselbe wie ein normalisierter Nulltensor. `--baseline mean` verwendet stattdessen das ImageNet-Mittelwertbild.
- IG protokolliert die Vollständigkeitsabweichung: `Summe(signed Attributionen) - (Klassenlogit(Bild) - Klassenlogit(Referenz))`. Bei mehr als 5 % relativer Abweichung erscheint eine Warnung; `--steps` erhöhen und die Referenz kritisch prüfen. Auch eine kleine Abweichung beweist keine gute Lokalisation.
- Leere Karten werden als **„Leere Karte“** markiert; ihr Overlay bleibt das Original, statt eine blaue Fläche als Erklärung erscheinen zu lassen.

Alle Methoden verwenden **Klassen-Logits**, keine Softmax-Ableitung. Die angezeigten Softmax-Scores sind nicht kalibriert. Die Berechnung erfolgt im Eval-Modus und Float32, auch für AMP-trainierte Checkpoints. Es wird nicht neu trainiert; Parameter, vorhandene Parametergradienten und ursprüngliche Train-/Eval-Zustände bleiben erhalten. Testdaten sollten nicht zur nachträglichen Modelloptimierung anhand dieser Erklärungen verwendet werden.

## Quellen

1. Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*: https://arxiv.org/abs/1610.02391
2. Simonyan, Vedaldi & Zisserman (2013/2014), *Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps*, Abschnitt 3.1: https://arxiv.org/html/1312.6034v2
3. Smilkov et al. (2017), *SmoothGrad: removing noise by adding noise*, Abschnitte 2.2 und 3.1–3.2: https://arxiv.org/html/1706.03825v1
4. Sundararajan, Taly & Yan (2017), *Axiomatic Attribution for Deep Networks*, Abschnitte 3 und 5: https://proceedings.mlr.press/v70/sundararajan17a.html ; Volltext: https://arxiv.org/html/1703.01365v2
5. Jiang et al. (2021), *LayerCAM: Exploring Hierarchical Class Activation Maps for Localization*, DOI 10.1109/TIP.2021.3089943; Autorenprojekt und Implementierung: https://github.com/PengtaoJiang/LayerCAM-jittor ; Beschreibung: https://pubmed.ncbi.nlm.nih.gov/34156941/
6. Adebayo et al. (2018), *Sanity Checks for Saliency Maps*: https://arxiv.org/abs/1810.03292
