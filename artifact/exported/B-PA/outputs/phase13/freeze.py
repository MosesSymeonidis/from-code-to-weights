import csv, gzip, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__ == '__main__':
    paths = [p for folder in ('src','tests','datasets','outputs') for p in (ROOT/folder).rglob('*')
             if p.is_file() and HERE not in p.parents and '__pycache__' not in p.parts]
    with (HERE/'preservation.sha256').open('x') as out:
        for p in sorted(paths):
            print(sha(p), ' '+str(p.relative_to(ROOT)),file=out)
    original = HERE.parent/'phase12a'
    with gzip.open(original/'inputs.json.gz','rt') as f:
        models = json.load(f)['models']
    (HERE/'models.json').write_text(json.dumps(models))
    rows = list(csv.DictReader((original/'model_manifest.csv').open()))
    for r in rows:
        if r['family']=='synth':
            assert sha(ROOT/r['source'])==r['sha256']
        r['frozen_bundle_sha256']=sha(HERE/'models.json')
    for pol,mod in zip(('4a','4b','4c'),('verification','capacity_verification','interference_verification')):
        p=ROOT/f'src/bp_wsp/wsp/{mod}.py'
        rows.append(dict(policy=pol,family='python',name='reference_step',source=p.relative_to(ROOT),sha256=sha(p),hash_kind='source file'))
    with (HERE/'model_manifest.csv').open('x') as out:
        w=csv.DictWriter(out,rows[0]); w.writeheader(); w.writerows(rows)
