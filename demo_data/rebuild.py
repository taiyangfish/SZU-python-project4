"""Restore the ten supplied demo cases using package-local recovery files."""
import argparse
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import shutil
from urllib.request import urlopen
from PIL import Image

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Output demo_data directory')
    parser.add_argument('--source-root', type=Path, help='Local dataset with raw/images paths from data.csv')
    parser.add_argument('--download', action='store_true', help='Allow original-URL download for missing images')
    args = parser.parse_args()
    with (ROOT / 'data.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    sources = ROOT / 'restore_sources'
    demo = json.loads((sources / 'cases.json').read_text(encoding='utf-8'))
    if len(rows) != 10 or len(demo['gallery']) != 10:
        raise ValueError('Expected the original ten demo records')
    normalized = lambda value: ' '.join(html.unescape(value).split())
    for row, case in zip(rows, demo['gallery']):
        if row['article_id'] != case['article_id']:
            raise ValueError('CSV order must match the supplied cases')
        if normalized(row['caption'] + ' ' + row['headline']) != case['text']:
            raise ValueError('CSV text differs from the independent reference input')
        if any(row[key] != case[key] for key in ('url', 'image_url')):
            raise ValueError('CSV source URLs differ from the supplied cases')
        if Path(row['image_path']).name != Path(case['image']).name:
            raise ValueError('CSV image filename differs from its case')
        target = args.root / case['image']
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            local = args.source_root / row['image_path'] if args.source_root else None
            if local is not None and local.is_file():
                shutil.copy2(local, target)
            elif args.download:
                with urlopen(row['image_url']) as response:
                    payload = response.read()
                with Image.open(io.BytesIO(payload)) as image:
                    image = image.convert('RGB')
                    image.thumbnail((512, 512))
                    image.save(target, format='JPEG', quality=88)
            else:
                raise FileNotFoundError(f'{target}: restore from --source-root, or explicitly allow --download')
        if digest(target) != row['image_sha256']:
            raise ValueError(f'Image SHA-256 differs from its original source record: {target}')
    # Independent teacher reference and original case metadata, never model outputs.
    args.root.mkdir(parents=True, exist_ok=True)
    for name in ('cases.json', 'reference.npz'):
        shutil.copy2(sources / name, args.root / name)
    print('Restored 10 checked images, original cases.json and independent reference.npz')


if __name__ == '__main__':
    main()
