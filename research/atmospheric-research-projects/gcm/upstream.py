"""Obtain/check just the three unchanged Python modules used by the experiment."""
from pathlib import Path
import argparse
import hashlib
import sys
import urllib.request

COMMIT = '0aaaaf819a9c436fee6375aa2f7ea05de9fac78c'
REPO = 'guo568798-rgb/learning-gcm'
BLOBS = {'__init__.py':'a167ec9eeb04bfd18de861875cba5206ea0f71d7',
         'dynamics.py':'1ee1d189803c90cd1872deb3e9d6aaf4babcf7ad',
         'primitive.py':'f459f157e78efe267b1991b09c3e40e7ad04ceaa'}

def gitblob(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()

def validate(root):
    root=Path(root).resolve()
    for name, sha in BLOBS.items():
        actual=gitblob((root/'learning_gcm'/name).read_bytes())
        if actual!=sha:
            raise ValueError(f'{name}: expected {sha}, got {actual}')
    return root

def core_class(root):
    root=validate(root)
    sys.path.insert(0,str(root))
    from learning_gcm import primitive
    if Path(primitive.__file__).resolve() != root/'learning_gcm'/'primitive.py':
        raise RuntimeError('A different core is already loaded.')
    return primitive.PrimitiveCore

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--fetch',action='store_true',help='download missing source from pinned GitHub revision')
    a=p.parse_args()
    if a.fetch:
        target=a.directory/'learning_gcm'
        target.mkdir(parents=True,exist_ok=True)
        for name,sha in BLOBS.items():
            dest=target/name
            if not dest.exists():
                url=f'https://raw.githubusercontent.com/{REPO}/{COMMIT}/learning_gcm/{name}'
                data=urllib.request.urlopen(url,timeout=30).read()
                if gitblob(data)!=sha: raise ValueError(f'Unexpected blob hash for {url}')
                dest.write_bytes(data)
    print(validate(a.directory))
