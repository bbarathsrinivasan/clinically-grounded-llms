"""Directory and tarball data sources must load identical rows (synthetic data only)."""
import io, json, sys, tarfile, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classifier import load_data
from data_source import DataSource
import experiments.evaluate_reasoner as ev

BANDS = ['Minimal', 'Mild', 'Moderate', 'Severe']


def synthetic(root):
    rows = {'train': [], 'validation': [], 'test': []}
    n = 0
    for split, people in (('train', 4), ('validation', 2), ('test', 2)):
        for p in range(people):
            n += 1; sid = f's{n}'; pid = f'{split}-p{p}'
            raw = f'globem/globem/{sid}_raw.json'; fs = f'globem/globem/{sid}_facts.json'
            (root / raw).write_text(json.dumps({'sample_id': sid, 'label_source': 'measured_phq4',
                                                'phq4_band': BANDS[n % 4]}))
            (root / fs).write_text(json.dumps({'sample_id': sid, 'facts': [
                {'feature': 'sleep', 'type': 'change', 'direction': 'down', 'reliability': 'ok',
                 'salience': 'must', 'statement': f'Sleep fell in {sid}.'},
                {'feature': 'screen', 'type': 'data_gap', 'direction': None, 'reliability': 'low',
                 'salience': 'optional', 'statement': 'Screen data sparse.'}]}))
            rows[split].append({'sample_id': sid, 'participant_id': pid, 'raw_json': raw,
                                'factsheet_json': fs, 'split': split})
    for split, r in rows.items():
        (root / 'globem_prepared' / f'{split}_manifest.jsonl').write_text(
            ''.join(json.dumps(x) + '\n' for x in r))
    return [x for r in rows.values() for x in r]


class DataSourceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); root = Path(self.tmp.name) / 'data'
        (root / 'globem_prepared').mkdir(parents=True); (root / 'globem' / 'globem').mkdir(parents=True)
        allrows = synthetic(root); self.dir = root
        self.tar = Path(self.tmp.name) / 'handoff.tar.gz'
        with tarfile.open(self.tar, 'w:gz') as t:
            blob = ''.join(json.dumps(x) + '\n' for x in allrows).encode()
            info = tarfile.TarInfo('globem_prepared/all_manifest.jsonl'); info.size = len(blob)
            t.addfile(info, io.BytesIO(blob))
            for x in allrows:
                for k in ('raw_json', 'factsheet_json'):
                    t.add(root / x[k], arcname=x[k])

    def tearDown(self):
        self.tmp.cleanup()

    def test_classifier_rows_identical(self):
        for tpl in ('all', 'priority'):
            self.assertEqual(load_data(self.dir, template=tpl), load_data(self.tar, template=tpl))

    def test_reasoner_rows_identical(self):
        for split in ('val', 'test'):
            self.assertEqual(ev.load(self.dir, None, 'all', split), ev.load(self.tar, None, 'all', split))

    def test_leakage_rejected(self):
        m = self.dir / 'globem_prepared' / 'test_manifest.jsonl'
        rows = [json.loads(l) for l in m.read_text().splitlines()]
        rows[0]['participant_id'] = 'train-p0'
        m.write_text(''.join(json.dumps(x) + '\n' for x in rows))
        with self.assertRaises(ValueError):
            ev.load(self.dir, None, 'all', 'val')

    def test_missing_file_and_digest(self):
        d1 = DataSource(self.dir).digest()
        self.assertTrue(d1.startswith('dir:'))
        (self.dir / 'globem' / 'globem' / 's1_raw.json').unlink()
        with self.assertRaises(FileNotFoundError):
            load_data(self.dir, template='all')


if __name__ == '__main__':
    unittest.main()
