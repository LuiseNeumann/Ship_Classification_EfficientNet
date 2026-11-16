from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from .config import CLASSES, ROOT

MEAN = (0.485, 0.456, 0.406)  # ImageNet pretrained weights
STD = (0.229, 0.224, 0.225)

class ShipsDataset(Dataset):
    def __init__(self, manifest: Path, augment=False, image_size=224):
        self.df = pd.read_csv(manifest)
        if len(self.df) == 0:
            raise ValueError(f'Empty manifest: {manifest}')
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            *([transforms.RandomHorizontalFlip(p=0.5)] if augment else []),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        path = ROOT / row['path']
        with Image.open(path) as img:
            image = self.transform(img.convert('RGB'))
        return image, CLASSES.index(row['label'])


def make_loader(split, config, shuffle=False, augment=False):
    ds = ShipsDataset(ROOT / 'data' / 'splits' / f'{split}.csv', augment=augment, image_size=config.image_size)
    return DataLoader(ds, batch_size=config.batch_size, shuffle=shuffle,
                      num_workers=config.num_workers, pin_memory=torch.cuda.is_available())
