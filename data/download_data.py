"""Download the public Kaggle ship dataset without additional CLI dependencies."""
import argparse
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATASET = 'arpitjain007/game-of-deep-learning-ship-datasets'
URL = f'https://www.kaggle.com/api/v1/datasets/download/{DATASET}'


def extract(archive, destination):
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError(f'Invalid archive path: {member.filename}')
        zipped.extractall(destination)


def download():
    raw = ROOT / 'data' / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    if ((raw / 'train.csv').is_file() or (raw / 'train' / 'train.csv').is_file()) and (raw / 'train' / 'images').is_dir():
        print('Dataset already present in data/raw/.')
        return
    archive = raw / 'ships.zip'
    if not archive.is_file():
        partial = archive.with_suffix('.zip.part')
        print(f'Downloading public dataset: {DATASET}', flush=True)
        try:
            request = urllib.request.Request(URL, headers={'User-Agent': 'ship-classification/0.1'})
            with urllib.request.urlopen(request, timeout=120) as response, partial.open('wb') as output:
                shutil.copyfileobj(response, output)
            if not zipfile.is_zipfile(partial):
                raise RuntimeError('Kaggle did not return a ZIP. See data/DATEN_DOWNLOAD.md for manual download.')
            partial.replace(archive)
        finally:
            partial.unlink(missing_ok=True)
    print('Extracting dataset...', flush=True)
    extract(archive, raw)
    # Some distributions contain a second ZIP for the images/labels.
    for nested in sorted(raw.rglob('*.zip')):
        if nested != archive:
            extract(nested, nested.parent)
    (raw / 'source.json').write_text(json.dumps({
        'dataset': DATASET,
        'url': f'https://www.kaggle.com/datasets/{DATASET}',
        'download_url': URL,
    }, indent=2), encoding='utf-8')
    print('Dataset extracted to data/raw/.')


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    download()
