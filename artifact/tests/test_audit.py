import tempfile
import unittest
from pathlib import Path
from bp_wsp.audit import discover, coverage, signature, storm_signal


class AuditTests(unittest.TestCase):
    def test_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ['raw.csv', 'nested/data.json', 'outputs/old.csv', 'nested/.ipynb_checkpoints/c.json', 'custom/a.csv']:
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.touch()
            (root / 'alias.csv').symlink_to(root / 'raw.csv')
            self.assertEqual({p.relative_to(root).as_posix() for p in discover(root, root/'custom')}, {'raw.csv', 'nested/data.json'})

    def test_config_hash(self):
        self.assertEqual(signature({'a': 1,'b': 2}), signature({'b': 2,'a': 1}))
        self.assertNotEqual(signature({'threads': 2}), signature({'threads': 4}))

    def test_storm_window(self):
        prefix = 'INFO: '
        good = '{"stormVersion":"2","status":"ACTIVE","topologyStats":[{"window":":all-time","completeLatency":"2","acked":10}]}'
        self.assertEqual(storm_signal(prefix + good), '2')
        self.assertFalse(storm_signal(good.replace(':all-time','600')))
        self.assertFalse(storm_signal(good.replace('"2","acked"', '"0","acked"')))

    def test_match_boundaries(self):
        base = dict(collection='a', host='h', config='c', signal='completeLatency', version='2', group_size=1, eligible=True, run_id='b', source='b.json', peer_active=True)
        pair = dict(base, group_size=2, run_id='p', source='p.json')
        for field, value in [('host','other'), ('config','other'), ('version',''), ('collection','other'), ('eligible',False), ('signal','')]:
            self.assertFalse(coverage([dict(base, **{field:value}),pair])[-1]['verified'])
        self.assertTrue(coverage([base,pair])[-1]['verified'])
        self.assertFalse(coverage([base,dict(pair, group_size=3)])[-1]['verified'])

    def test_offline_cli_and_immutable_sources(self):
        import csv
        import json
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/'outputs'/'audit'
            source = root/'root.tsv'
            source.write_bytes(b'timestamp\tx\n2024-01-01\t1\n2024-01-02\t\n')
            original = source.read_bytes()
            args = [sys.executable,'-m','bp_wsp','audit','--data-root',tmp,'--output-dir',str(out)]
            subprocess.run(args,check=True)
            first = (out/'inventory.csv').read_bytes()
            subprocess.run(args,check=True)
            self.assertEqual(first,(out/'inventory.csv').read_bytes())
            self.assertEqual(source.read_bytes(),original)
            with (out/'inventory.csv').open() as f:
                row, = csv.DictReader(f)
            self.assertEqual(row['count'],'2')
            self.assertEqual(json.loads(row['null_rates'])['x'],0.5)
            self.assertEqual(float(row['interval_seconds']),86400.)
            self.assertIn('NO-GO',(out/'quality_report.md').read_text())
