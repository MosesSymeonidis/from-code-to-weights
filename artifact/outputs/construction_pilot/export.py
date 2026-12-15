"""Verify pilot artifacts and export stage costs and case-level verification to CSV."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def save(path, rows):
    if not rows:
        return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    results=read(HERE/'pilot_results.csv')
    assert len({(r['policy'],r['method']) for r in results})==len(results)==15
    datasets=read(HERE/'dataset_audit.csv')
    assert len({r['graph_key'] for r in datasets})==len(datasets)==576
    manifest=json.loads((HERE/'dataset_manifest.json').read_text())
    for bundle,record in manifest['groups'].items():
        assert hashlib.sha256((HERE/bundle).read_bytes()).hexdigest()==record['sha256']
    stage_rows, case_rows, resource_rows=[],[],[]
    thread_ids=set()
    holdout={p:{x['id'] for x in datasets if x['policy']==p and x['split']=='holdout'} for p in ('4a','4b','4c')}
    for result in results:
        p,m=(result['policy'],result['method'])
        directory=HERE/'logs'/f'{p}_{m}'
        construction=json.loads((directory/'construction.json').read_text())
        scope=defaultdict(Counter)
        hashes=set()
        for i,r in enumerate(construction['rounds'],1):
            artifact=directory/(f'candidate_{i}.json' if i!=1 or not m.startswith('S') else 'architecture.json')
            payload=json.loads(artifact.read_text()) if artifact.exists() else {}
            graph={k:v for k,v in payload.items() if k!='bank'}
            key=digest(payload) if payload else None
            checks=r.get('development',{})
            checks=checks if isinstance(checks,dict) else {}
            stage=r['construction_stage']
            if r['thread_id']:
                assert r['thread_id'] not in thread_ids
                thread_ids.add(r['thread_id'])
            stage_rows.append(dict(policy=p,method=m,round=i,stage=stage,agent_turn_wall_s=r['elapsed_s'],
                                   thread_id=r['thread_id'],exit_code=r['exit_code'],error=r.get('error'),
                                   input_tokens=r['usage'].get('input_tokens'),cached_input_tokens=r['usage'].get('cached_input_tokens'),
                                   output_tokens=r['usage'].get('output_tokens'),reasoning_tokens=r['usage'].get('reasoning_output_tokens'),
                                   graph_hash=digest(graph) if graph else None,artifact_hash=key,
                                   repeats_prior_artifact=int(key in hashes) if key else None,
                                   development_cases=checks.get('cases'),development_exact_cases=checks.get('exact_cases'),
                                   development_ticks=checks.get('ticks'),development_exact_ticks=checks.get('exact_ticks'),
                                   stored_coefficients=checks.get('stored_coefficients')))
            if key:
                hashes.add(key)
            scope[stage].update(seconds=r['elapsed_s'],rounds=1)
            scope[stage].update(r['usage'])
        if (directory/'architecture.json').exists():
            architecture=json.loads((directory/'architecture.json').read_text())
            h=digest(architecture)
            created=construction['rounds'][0]
            built=h==stage_rows[-2]['graph_hash']
            assert built
            bank_stage=construction['rounds'][1]
            reused=stage_rows[-1]['graph_hash']==h
            resource_rows.append(dict(policy=p,method=m,artifact='trial_scaffold',graph_hash=h,
                                      creation_wall_s=created['elapsed_s'],creation_input_tokens=created['usage'].get('input_tokens'),
                                      creation_output_tokens=created['usage'].get('output_tokens'),
                                      reuse_wall_s=bank_stage['elapsed_s'] if reused else None,
                                      reuse_input_tokens=bank_stage['usage'].get('input_tokens') if reused else None,
                                      reuse_output_tokens=bank_stage['usage'].get('output_tokens') if reused else None,
                                      reuse_scope='within-trial numerical stage' if reused else 'no accepted artifact reused this graph'))
        if m=='S2':
            resource_rows.append(dict(policy=p,method=m,artifact='provided positive/gate adapters',graph_hash=None,
                                      creation_wall_s=None,creation_input_tokens=None,creation_output_tokens=None,
                                      reuse_wall_s=None,reuse_input_tokens=None,reuse_output_tokens=None,
                                      reuse_scope='provided prototype runner infrastructure; adapter-level usage unmetered'))
        raw=directory/'holdout_checks.jsonl'
        if raw.exists():
            cases=defaultdict(Counter)
            for line in raw.read_text().splitlines():
                r=json.loads(line)
                cases[r['id']].update(ticks=1,exact_ticks=int(r.get('exact',False)),errors=int('error' in r))
            assert set(cases)==holdout[p]
            assert int(result['exact_holdout_cases'] or 0)==sum(x['ticks']==x['exact_ticks'] for x in cases.values())
            for ident,c in cases.items():
                case_rows.append(dict(policy=p,method=m,scenario_id=ident,ticks=c['ticks'],
                                      exact_ticks=c['exact_ticks'],runtime_errors=c['errors'],
                                      exact_case=int(c['ticks']==c['exact_ticks'])))
        else:
            assert result['holdout_case_executions']=='0'
    save(HERE/'pilot_stage_results.csv',stage_rows)
    save(HERE/'scaffold_creation_reuse.csv',resource_rows)
    save(HERE/'pilot_holdout_cases.csv',case_rows)
    historical=read(HERE/'phase10b_numerical_trials.csv')
    assert len(historical)==55 and sum(int(r['first_pass_candidate_evaluations']) for r in historical)==113
    assert sum(int(r['main_holdout_case_executions']) for r in historical)==8800
    print(f'{len(results)} trials, {len(stage_rows)} rounds, {len(thread_ids)} distinct contexts, '
          f'{len(case_rows)} sealed case checks and {len(historical)} archived numerical trials verified.')


if __name__=='__main__':
    main()
