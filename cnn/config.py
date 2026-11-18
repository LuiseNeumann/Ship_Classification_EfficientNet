from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ('cargo', 'military', 'carrier', 'cruise', 'tanker')
ID_TO_CLASS = {1: 'cargo', 2: 'military', 3: 'carrier', 4: 'cruise', 5: 'tanker'}

@dataclass
class Config:
    seed: int = 42
    image_size: int = 224
    batch_size: int = 128  # paper 2023, table 3
    epochs: int = 20
    learning_rate: float = 0.003
    dropout: float = 0.5
    patience: int = 3
    num_workers: int = 0  # cross-platform safe (Windows)
    freeze_backbone: bool = False  # not specified unambiguously in paper
    pretrained: bool = True
    use_class_weights: bool = False
    amp: bool = False  # optional mixed precision to fit larger batches on a local GPU
    device: str = 'auto'
