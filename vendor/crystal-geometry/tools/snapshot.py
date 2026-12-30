"""Export an immutable local revision into a new directory or check an existing copy."""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

source = Path(__file__).resolve().parents[1]
manifest = 'source.json'

def git(*args):
    return subprocess.check_output(['git', '-C', str(source), *args])

def digest(files):
    return {key: hashlib.sha256(data).hexdigest() for key, data in sorted(files.items())}

def inventory(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError('expected a real source directory')
    files = {}
    for path in root.rglob('*'):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f'unexpected path {path}')
        if path.is_file() and path != root / manifest:
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    return digest(files)

def export(revision, target):
    if target.exists() or target.is_symlink():
        raise ValueError('destination exists, use a fresh directory')
    if not re.fullmatch('[0-9a-f]{40}|[0-9a-f]{64}', revision):
        raise ValueError('specify a full commit ID')
    if git('rev-parse', '--verify', revision+'^{commit}').decode().strip() != revision:
        raise ValueError('expected an immutable commit ID')
    files = {}
    for entry in git('ls-tree', '-rz', revision).split(b'\0'):
        if not entry:
            continue
        meta, name = entry.decode().split('\t', 1)
        mode, kind, oid = meta.split()
        if kind != 'blob' or mode != '100644' or name == manifest or '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError(f'unexpected tree entry {name}')
        files[name] = git('cat-file', 'blob', oid)
    if not {'LICENSE', 'CMakeLists.txt','cmake/use.cmake','geometry.cpp','include/crystal_geometry/geometry.hpp'} <= files.keys():
        raise ValueError('missing required source or licence')
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        root = Path(temp) / 'snapshot'
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        record = {'project':'crystal-geometry','revision':revision,'sha256':digest(files)}
        (root / manifest).write_text(json.dumps(record, indent=2, sort_keys=True)+'\n')
        check(root, revision)
        root.rename(target)

def check(root, revision):
    current = inventory(root)
    record = json.loads((root / manifest).read_text())
    if record['project'] != 'crystal-geometry' or revision != record['revision']:
        raise ValueError('incorrect project or revision')
    if current != record['sha256']:
        names = set(current) | set(record['sha256'])
        raise ValueError('snapshot differs at ' + ', '.join(sorted(k for k in names if current.get(k) != record['sha256'].get(k))))
    print(revision, len(current), 'source files verified')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('export','check'))
    parser.add_argument('revision')
    parser.add_argument('target',type=Path)
    args = parser.parse_args()
    if args.action == 'export':
        export(args.revision,args.target)
    else:
        check(args.target,args.revision)
