"""Fetch pinned optional object meshes; raw data remains Git-ignored."""
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen


def main():
    root = Path(__file__).resolve().parents[3]
    assets = json.loads(Path(__file__).with_name('assets.json').read_text())['assets']
    for asset in assets.values():
        destination = root / asset['path']
        if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == asset['source_sha256']:
            print('Verified:', asset['name'])
            continue
        if 'source_url' not in asset:
            raise ValueError(f"Missing or modified repository asset: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix('.download')
        url = asset['source_url'].replace('/blob/', '/resolve/', 1)
        try:
            with urlopen(url, timeout=120) as response, temporary.open('wb') as output:
                shutil.copyfileobj(response, output)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != asset['source_sha256']:
                raise ValueError(f"Downloaded source hash differs: {asset['id']}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        print('Downloaded:', asset['name'])


if __name__ == '__main__':
    main()
