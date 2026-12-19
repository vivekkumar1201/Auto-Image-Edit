"""Fetch just the public ReS images, annotations and task list at a fixed revision."""
import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

REVISION = 'a901a2e64c0de2b4b23e92323d19e6bca278e730'
REPO = 'LiyaoJiang1998/PixelMan'


def verify(path, expected):
    if not path.is_file():
        return False
    b = path.read_bytes()
    return hashlib.sha1(f'blob {len(b)}\0'.encode() + b).hexdigest() == expected


def download(directory, item):
    path = directory / Path(item['path']).name
    if verify(path, item['sha']):
        return
    url = f"https://raw.githubusercontent.com/{REPO}/{REVISION}/{item['path']}"
    with NamedTemporaryFile(dir=directory, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with urlopen(url, timeout=90) as source:
                shutil.copyfileobj(source, handle)
            handle.flush()
            if not verify(temporary, item['sha']):
                raise ValueError(f'Incomplete download: {path.name}')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    req = Request(f'https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1',
                  headers={'User-Agent': 'relocation-studio'})
    with urlopen(req,timeout=45) as response:
        tree = json.load(response)
    if tree['truncated']:
        raise ValueError('Incomplete GitHub file list')
    files = [item for item in tree['tree'] if item['type']=='blob' and item['path'].startswith('datasets/ReS/')]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda item: download(directory,item), files))
    print(f'Verified {len(files)} files from {REVISION}')
