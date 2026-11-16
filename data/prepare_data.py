"""Create persistent stratified 70/15/15 CSV manifests from labeled Kaggle images.

Accepted sources:
  - data/raw/train.csv with columns image,category and images under data/raw/train/images
  - labeled class folders data/raw/<class>/*.jpg (optional alternative)
Unknown-label competition test images are deliberately excluded.
"""
import argparse
from pathlib import Path
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cnn.config import CLASSES, ID_TO_CLASS

EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def find_image(name, root):
    direct = [root / 'train' / 'images' / name, root / 'train' / name,
              root / 'images' / name, root / name]
    for p in direct:
        if p.is_file():
            return p
    return None


def collect(raw):
    csvs = [raw / 'train.csv', raw / 'train' / 'train.csv']
    csv_file = next((p for p in csvs if p.exists()), None)
    records = []
    if csv_file:
        df = pd.read_csv(csv_file)
        if not {'image', 'category'}.issubset(df.columns):
            raise ValueError(f'{csv_file} must contain image and category columns.')
        for rec in df.itertuples(index=False):
            image_name = str(getattr(rec, 'image'))
            category = int(getattr(rec, 'category'))
            if category not in ID_TO_CLASS:
                raise ValueError(f'Unknown category id: {category}')
            path = find_image(image_name, raw)
            if path is None:
                raise FileNotFoundError(f'Missing labeled image: {image_name} (expected under data/raw/train/images/)')
            records.append({'path': path.relative_to(ROOT).as_posix(), 'label': ID_TO_CLASS[category]})
    else:
        for cls in CLASSES:
            folder = raw / cls
            if folder.is_dir():
                for path in sorted(folder.rglob('*')):
                    if path.suffix.lower() in EXTS:
                        records.append({'path': path.relative_to(ROOT).as_posix(), 'label': cls})
    if not records:
        raise FileNotFoundError('No labeled dataset found. See data/DATEN_DOWNLOAD.md')
    frame = pd.DataFrame(records)
    if frame['path'].duplicated().any():
        raise ValueError('Duplicate image paths in input CSV.')
    print('Original class distribution:')
    print(frame.label.value_counts().reindex(CLASSES, fill_value=0))
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--download', action='store_true', help='Download the public Kaggle dataset if missing')
    args = parser.parse_args()
    out = ROOT / 'data' / 'splits'
    paths = {s: out / f'{s}.csv' for s in ('train', 'val', 'test')}
    if not args.overwrite and any(p.exists() for p in paths.values()):
        raise FileExistsError('Split files exist. Use --overwrite ONLY if you intend to regenerate the split.')
    if args.download:
        from data.download_data import download
        download()
    frame = collect(ROOT / 'data' / 'raw')
    train, rest = train_test_split(frame, test_size=0.30, random_state=args.seed,
                                   stratify=frame['label'])
    val, test = train_test_split(rest, test_size=0.5, random_state=args.seed,
                                 stratify=rest['label'])
    out.mkdir(parents=True, exist_ok=True)
    for name, subset in [('train', train), ('val', val), ('test', test)]:
        subset = subset.sort_values('path').reset_index(drop=True)
        subset.to_csv(paths[name], index=False)
        print(f'{name:5s}: {len(subset):5d} | {subset.label.value_counts().to_dict()}')
    print('Saved split manifests under data/splits/. Retain these for all experiments.')

if __name__ == '__main__':
    main()
