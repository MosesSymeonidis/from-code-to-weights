"""Export only the eight weighted cases paired in the Phase 11 audit."""
import hashlib
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'phase11'


def main():
    bundle = torch.load(PRIOR/'scenarios.pt',weights_only=True)
    group = next(g for g in bundle['groups']['4c'] if g['n']==g['m']==32)
    checkpoint = next(m for m in bundle['models'] if m['name']=='C-range-1')
    logs = ('t4-compile-f32-batch','t4-eager-f32-batch','xeon-baselines-prepared')
    names = [i['name'] for i in group['items']]
    assert len(names)==len(set(names))==8
    for log in logs:
        sample = [r for r in map(json.loads,(PRIOR/'remote'/f'{log}.jsonl').read_text().splitlines())
                  if r.get('event')=='timing' and (r['policy'],r['n'],r['m'],r['batch'],r['model'])==
                  ('4c',32,32,8,'c' if log.startswith('xeon') else 'C-range-1')]
        assert len(sample)==20 and all(r['cases']==names for r in sample)
    fields = ('name','seed','kind','order','penalty','graph','demand','capacities','eligible','costs','gold')
    cases = [{k:i[k] for k in fields} for i in group['items']]
    payload = dict(cases=cases,arch=checkpoint['arch'],weights=checkpoint['weights'],
                   checkpoint_sha256=checkpoint['sha256'],logs=logs,
                   phase11_bundle_sha256=hashlib.sha256((PRIOR/'scenarios.pt').read_bytes()).hexdigest())
    with (HERE/'scenarios.json').open('x') as output:
        json.dump(payload,output,separators=(',',':'))


if __name__=='__main__':
    main()
