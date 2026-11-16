# Datensatz herunterladen (Game of Deep Learning: Ship datasets)

Quelle: https://www.kaggle.com/datasets/arpitjain007/game-of-deep-learning-ship-datasets

## Variante A: Browser
1. Kaggle-Link öffnen, einloggen und **Download** wählen.
2. Archiv in `data/raw/` entpacken. Falls ein weiteres `train.zip` enthalten ist, ebenfalls entpacken.
3. Prüfen: Die **gelabelten** Bilder liegen üblicherweise unter `data/raw/train/images/`, ihre Labels in `data/raw/train.csv` (Spalten `image`, `category`).
4. Falls ein zusätzlicher Ordner durch das Entpacken entsteht, Dateien in diese Struktur verschieben. Keine Dateinamen ändern.

Beispiel:
```
data/raw/
  train.csv
  train/
    images/
      1.jpg
      2.jpg
      ...
  test_ApKoW4T.csv      # optional, wird NICHT ausgewertet
```

## Variante B: Kaggle CLI (optional)
1. `pip install kaggle`
2. Kaggle API Zugang einrichten (laut https://www.kaggle.com/docs/api); nicht die Zugangsdaten ins Git-Repository einchecken.
3. Vom Projektstammordner aus:
```
kaggle datasets download -d arpitjain007/game-of-deep-learning-ship-datasets -p data/raw --unzip
```
4. Prüfen, ob `train.csv` sowie Bilder vorhanden sind; ggf. `train.zip` zusätzlich entpacken.

## Wichtig: zwei verschiedene Test-Begriffe
Der ursprüngliche Wettbewerb umfasste ca. **6252 gelabelte Train-Bilder** sowie **2680 Wettbewerb-Testbilder ohne öffentlich mitgelieferte Labels**. Die Wettbewerbs-Testbilder können daher nicht für Accuracy/F1 verwendet werden. Das Paper von 2023 nennt ebenfalls die 6252 gelabelten Bilder und schreibt, dass diese in 70 % Train, 15 % Validation und 15 % Test eingeteilt wurden. Dieses Projekt splittet deshalb die **gelabelten** Bilder reproduzierbar neu.

Bei 6252 gelabelten Bildern ergibt das ungefähr 4376 Train, 938 Validation und 938 Test (genaue Zahlen werden beim Split ausgegeben). Das Paper gibt den exakten Zufalls-Seed und die Bilddatei-IDs der Splits nicht an. Der hier verwendete Seed 42 ist eine Projektentscheidung.

## Alternative: Klassenordner
Wenn du bereits direkt gelabelte Bilder unter `data/raw/cargo/`, `data/raw/military/`, `data/raw/carrier/`, `data/raw/cruise/`, `data/raw/tanker/` hast, wird das ebenfalls unterstützt — sofern `train.csv` nicht vorhanden ist.

## Vorbereitung
```
python data/prepare_data.py
```
Die erzeugten `data/splits/train.csv`, `val.csv`, `test.csv` enthalten Bildpfad und Klasse. Sie bleiben für spätere Experimente konstant. Augmentation findet **nur im Trainings-Loader** statt. Die CSVs können mit `--overwrite` bewusst neu erstellt werden.
