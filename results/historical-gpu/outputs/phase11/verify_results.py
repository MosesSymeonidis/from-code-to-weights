"""Check completeness, sample identity, and frozen checkpoint attribution."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def rows(path):
    return list(map(json.loads,path.read_text().splitlines()))


def main():
    from prepare import model_matrix

    data = torch.load(HERE/'scenarios.pt',weights_only=True)
    assert data['models']==model_matrix()
    assert json.loads((HERE/'checkpoints.json').read_text())==data['models']
    models = {(m['policy'],m['name']):m for m in data['models']}
    shapes = {(policy,g['n'],g['m']):g for policy,groups in data['groups'].items() for g in groups}
    for model in models.values():
        if model['family']=='synth':
            raw = (ROOT/model['source']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==model['sha256']
            assert json.loads(raw)['weights']==model['weights']
    assert (HERE/'conventional.c').read_bytes()==(HERE.parent/'phase10b/conventional.c').read_bytes()

    count = Counter()
    required = {'t4-eager-f32-check','t4-eager-f64-check','t4-eager-f16-check',
                't4-eager-f32-single','t4-eager-f32-batch','t4-eager-f64-single','t4-eager-f64-batch',
                't4-compile-f32-single','t4-compile-f32-batch','t4-compile-f64-single','t4-compile-f64-batch',
                't4-witness','xeon-baselines-prepared',
                't4-eager-f32-single-final-attention','t4-eager-f32-single-final-mlp'}
    assert required<={p.stem for p in (HERE/'remote').glob('*.jsonl')}
    for path in sorted((HERE/'remote').glob('*.jsonl')):
        if any(label in path.name for label in ('pilot','witness','profile')):
            continue
        environment,*log = rows(path)
        assert environment['event']=='environment'
        options = environment.get('options',{})
        if options:
            assert options['device']=='cuda' and 'Tesla T4' in environment['gpu']
        repeats = options.get('repeats',20)
        gates,timings,errors = {},Counter(),set()

        def identity(r):
            return r['policy'],r['model'],r['n'],r['m'],r['batch']

        for row in log:
            policy,model,n,m,batch = key = identity(row)
            fixtures = shapes[policy,n,m]['items'][:batch]
            assert list(row['cases'])==[i['name'] for i in fixtures]
            if 'sha256' in row:
                assert row['sha256']==models[policy,model]['sha256']
            if row['event']=='gate':
                assert key not in gates
                gates[key] = row['failure']
            elif row['event']=='error':
                errors.add(key)
            elif row['event']=='timing':
                assert row['total_ns']>0
                timings[key] += 1
            count[path.stem,row['event']] += 1
        if not options:
            assert all(count==repeats for count in timings.values())
            assert len(timings)==114
            continue
        combinations = set()
        for (policy,name),model in models.items():
            if options.get('model') and options['model']!=name or options.get('policy') and options['policy']!=policy:
                continue
            for (group_policy,n,m),group in shapes.items():
                if policy!=group_policy or model['family']!='synth' and max(n,m)>32:
                    continue
                if options.get('shapes') and f'{n}x{m}' not in options['shapes'].split(','):
                    continue
                suite = options['suite']
                batches = {'single':[1],'correctness':[len(group['items'])],
                           'batch':list(map(int,options['batches'].split(',')))}[suite]
                combinations.update((policy,name,n,m,batch) for batch in batches
                                    if batch<=len(group['items']) and (suite!='batch' or batch>1))
        assert set(gates)|errors==combinations,(path.name,combinations-(set(gates)|errors))
        expected_timing = {key for key,failure in gates.items() if failure is None and key not in errors and
                           options['suite']!='correctness'}
        assert set(timings)==expected_timing, (path.name,set(timings)^expected_timing)
        assert all(value==repeats for value in timings.values())
    for run in ('cpu32-final','cpu64-final'):
        log = rows(HERE/f'{run}.jsonl')[1:]
        assert len(log)==134 and all(r['event']=='gate' and r['failure'] is None for r in log)
    def failure(path):
        return {(r['model'],r['n'],r['m'],r['tested_precision'],r['failure']['tick'])
                for r in rows(path)[1:] if r['failure']}
    cpu = failure(HERE/'cpu-witness.jsonl')
    gpu = failure(HERE/'remote/t4-witness.jsonl')
    assert gpu==cpu,(gpu,cpu)
    assert ('attention',11,32,'float16',10) in gpu
    assert ('C-S2-1',6,2,'float32',5) in gpu
    assert ('C-range-1',33,2,'float32',32) in gpu
    assert not any(key[0]=='C3-1' for key in gpu)
    print('Verified model coefficients, all expected run cells, paired scenario IDs, and raw repeats.')
    for (run,event),n in sorted(count.items()):
        print(run,event,n)


if __name__=='__main__':
    main()
