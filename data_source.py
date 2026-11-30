"""Read the prepared GLOBEM data from either the v6 handoff tarball or an extracted directory.

Directory layout (as used by the Gemma 4 generation scripts, paths relative to ROOT):
  ROOT/globem_prepared/{train,validation,test}_manifest.jsonl  (or all_manifest.jsonl)
  ROOT/<manifest raw_json / factsheet_json paths>               (e.g. globem/globem/...)
"""
import hashlib, json, tarfile
from pathlib import Path

SPLIT_MANIFESTS = ('train_manifest.jsonl', 'validation_manifest.jsonl', 'test_manifest.jsonl')


def _jsonl(lines):
    return [json.loads(l) for l in lines if l.strip()]


class DataSource:
    def __init__(self, path):
        self.path = Path(path)
        if self.path.is_dir():
            self.kind = 'dir'
        elif self.path.is_file() and tarfile.is_tarfile(self.path):
            self.kind = 'tar'
        else:
            raise FileNotFoundError(f'ARCHIVE must be a .tar.gz or prepared data directory: {path}')

    def manifest(self):
        """All rows across splits; split names normalized to train/val/test."""
        if self.kind == 'tar':
            with tarfile.open(self.path, 'r:gz') as t:
                rows = _jsonl(t.extractfile('globem_prepared/all_manifest.jsonl'))
        else:
            prep = self.path / 'globem_prepared'
            allm = prep / 'all_manifest.jsonl'
            if allm.exists():
                rows = _jsonl(allm.read_text().splitlines())
            else:
                missing = [n for n in SPLIT_MANIFESTS if not (prep / n).exists()]
                if missing:
                    raise FileNotFoundError(f'Missing manifests in {prep}: {missing}')
                rows = [r for n in SPLIT_MANIFESTS for r in _jsonl((prep / n).read_text().splitlines())]
        for r in rows:
            r['split'] = r['split'].replace('validation', 'val')
        return rows

    def read_many(self, names):
        """Return {name: parsed JSON} for every requested manifest path; fail on any missing file."""
        names = set(names); data = {}
        if self.kind == 'tar':
            # Sequential read avoids random seeks in a compressed archive.
            with tarfile.open(self.path, 'r:gz') as t:
                for m in t:
                    if m.name in names:
                        data[m.name] = json.load(t.extractfile(m))
        else:
            for n in names:
                p = self.path / n
                if not p.is_file():
                    raise FileNotFoundError(f'Manifest references missing file: {p}')
                data[n] = json.loads(p.read_text())
        missing = names - set(data)
        if missing:
            raise FileNotFoundError(f'{len(missing)} referenced files missing, e.g. {sorted(missing)[:3]}')
        return data

    def digest(self):
        """Tar: file SHA-256. Directory: SHA-256 over manifests and every referenced file."""
        h = hashlib.sha256()
        if self.kind == 'tar':
            with open(self.path, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
            return h.hexdigest()
        rows = self.manifest()
        prep = self.path / 'globem_prepared'
        files = sorted({str(p.relative_to(self.path)) for p in prep.glob('*_manifest.jsonl')}
                       | {r[k] for r in rows for k in ('raw_json', 'factsheet_json')})
        for rel in files:
            h.update(rel.encode() + b'\0' + hashlib.sha256((self.path / rel).read_bytes()).digest())
        return 'dir:' + h.hexdigest()
