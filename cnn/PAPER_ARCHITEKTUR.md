# Modified EfficientNet-B2: Widerspruch und offene Angaben im Paper

**Quelle:** Salem, M. H., Li, Y., Liu, Z. & AbdelTawab, A. M. (2023).
*A Transfer Learning and Optimized CNN Based Maritime Vessel Classification
System*. Applied Sciences, 13(3), 1912.
[DOI: 10.3390/app13031912](https://doi.org/10.3390/app13031912)

## Abbildung 6 und Tabelle 4 zeigen unterschiedliche Modelle

| Merkmal | [Abbildung 6, S. 13](../applsci-13-01912.pdf#page=13) | [Fließtext und Tabelle 4, S. 12–14](../applsci-13-01912.pdf#page=12) |
|---|---|---|
| **Backbone** | Der gestrichelte Bereich ist als „EfficientNetB0 Architecture“ beschriftet und zeigt in der letzten MBConv-Stufe 320 Kanäle. Die Bildunterschrift nennt dennoch „Modified EfficientNetB2 Architecture“. | § 4.4.1 wählt ausdrücklich **EfficientNet-B2** für die modifizierte Architektur. § 4.4.2 nennt **1408 Merkmale** am Übergang zum Klassifikationskopf. |
| **Klassifikationskopf** | Vier lineare Schichten mit den Ausgangsbreiten `720 → 256 → 64 → 5`. Nach den drei versteckten Schichten sind ReLU und Dropout eingezeichnet. | [Tabelle 4, letzte Zeile](../applsci-13-01912.pdf#page=14): drei lineare Schichten mit `256 → 256 → 5` Ausgängen. Der Absatz darunter bestätigt drei voll verbundene Schichten und nennt ReLU und Dropout. |
| **Ausgabeklassen** | `Linear 5` hat fünf Ausgänge, aber die Zeichnung beschriftet nur vier Klassen; `military` fehlt. | Der Datensatz umfasst fünf Schiffsklassen, darunter `military` (siehe [Schlussfolgerung, S. 18](../applsci-13-01912.pdf#page=18)). |

Der gezeichnete Kopf kommt in keiner Zeile von Tabelle 4 vor. Die dort
berichteten **97,75 %** ordnen die Autoren der dreischichtigen Variante
`256 → 256 → 5` zu. Für dieses Einzelmodell sind § 4.4.2 und Tabelle 4
deshalb die maßgebliche Referenz. Auch die B0-Beschriftung der Abbildung
ist uneindeutig: Sie zeigt `7 × 7 × 1408` vor dem Kopf, während ein
unverändertes `torchvision.efficientnet_b0` dort 1280 Kanäle liefert.
Ob die Autoren genau die Tabellenvariante
trainiert haben oder warum die Abbildung abweicht, lässt sich anhand
des Papers allein nicht unabhängig überprüfen. Die **98,38 %** in
[Tabelle 6, S. 15](../applsci-13-01912.pdf#page=15) stammen aus einem
Ensemble von drei Modellen.

## Was für eine exakte Reproduktion offenbleibt

| Aspekt | Was das Paper angibt und was offenbleibt |
|---|---|
| **Modell und Initialisierung** | ImageNet-Transfer-Learning, B2 und die Breiten des Kopfes sind beschrieben. Die konkrete Version der vortrainierten Gewichte, die Initialisierung des neuen Kopfes und die Platzierung von ReLU und Dropout in der dreischichtigen Variante sind nicht eindeutig dokumentiert. |
| **Eingefrorene Schichten** | Tabelle 2 nennt eingefrorene Schichten als modellabhängigen Hyperparameter. Welche Schichten beim besten B2-Lauf eingefroren waren, ist nicht angegeben. |
| **Datensplits und Klassenbalance** | § 4.1 nennt `70/15/15` sowie das Trimmen von Klassen mit mehr als 900 Bildern. Bild-IDs und Split-Seed fehlen. Auch bleibt offen, welche Bilder entfernt oder durch augmentierte Bilder ersetzt wurden und zu welchem Zeitpunkt das in Bezug auf die Aufteilung geschah. |
| **Bildvorverarbeitung** | § 4.3 nennt `224 × 224` für die Ausgangskonfiguration, zeigt Augmentation und gibt die Normalisierungsformel an. Die konkreten Kanal-Mittelwerte und -Standardabweichungen sowie die vollständige Verarbeitung je Split sind nicht eindeutig angegeben. |
| **Training und Checkpoint-Auswahl** | Das Paper nennt Adam und Cross-Entropy. Tabelle 3 nennt allgemeine optimierte Werte: 20 Epochen, Batchgröße 128, Lernrate `0.003`, Dropout `0.5` und Early-Stopping-Patience 3. § 4.4.2 erwähnt mehrere Lernraten, ohne die konkrete Einstellung dem 97,75-%-Lauf eindeutig zuzuordnen. Das genaue Kriterium für Early Stopping und die Auswahl des getesteten Checkpoints werden nicht angegeben. |

## Umsetzung in diesem Projekt

[`cnn/model.py`](model.py#L12-L27) folgt dem Fließtext und der letzten
Zeile der Tabelle: ein `torchvision.efficientnet_b2` mit
`EfficientNet_B2_Weights.IMAGENET1K_V1` und einem Kopf
`1408 → 256 → 256 → 5`. Der Code setzt Dropout vor die erste lineare
Schicht und ReLU plus Dropout nach die beiden versteckten Schichten.
Beim Optuna-Gewinner blieb der Backbone vollständig trainierbar. Der
Projektsplit ist mit Seed 42 stratifiziert und verwendet alle 6.252
gelabelten Bilder.

Die **95,74 % Testgenauigkeit** des lokalen
[Optuna-Gewinners](../optuna_search/HYPERPARAMETER_VERGLEICH.md)
beziehen sich auf 938 Bilder dieses Projektsplits. Die Implementierung
ist eine dokumentierte Annäherung an die Tabellenvariante. Für einen
direkten Vergleich mit den **97,75 %** aus dem Paper fehlen die exakte
Aufteilung und die vollständige Trainingskonfiguration der Autoren.
