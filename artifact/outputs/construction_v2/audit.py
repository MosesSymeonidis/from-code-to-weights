"""Read-only verification of the sealed data and completed run exports."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def verify_manifest():
    manifest=json.loads((HERE/'dataset_manifest.json').read_text())
    index=read(HERE/'dataset_audit.csv')
    assert len(index)==1224
    main=[r for r in index if r['split']!='stress']
    assert len({r['graph_key'] for r in main})==1152 and not any(int(r['prior_match']) for r in main)
    keys=defaultdict(Counter)
    for row in index:
        keys[row['cohort'],row['split'],row['policy']][row['id']]+=1
    for name,declared in manifest['groups'].items():
        path=HERE/name
        assert sha256(path.read_bytes()).hexdigest()==declared['sha256']
        split,p=path.name.split('.',1)[0].split('_')
        with gzip.open(path,'rt') as f:
            ids=Counter(r['id'] for r in map(json.loads,f))
        assert sum(ids.values())==declared['scenarios']
        assert keys[path.parent.name,split,p]==ids
    return keys


def verify_run(cohort,keys):
    root=HERE/cohort
    if not (root/'trials.csv').exists():
        return None
    trials,stages=read(root/'trials.csv'),read(root/'stages.csv')
    verification=read(root/'verification.csv') if (root/'verification.csv').exists() else []
    expected=7 if cohort=='pilot' else 75
    assert len(trials)==expected and len(stages)==3*expected
    assert {int(r['randomized_order']) for r in trials}==set(range(1,expected+1))
    assert all(r['candidate_opportunities']=='2' for r in trials)
    if cohort=='final':
        assert Counter((r['policy'],r['method']) for r in trials)==dict.fromkeys(((p,m) for p in ('4a','4b','4c') for m in ('PA','PM','S1','S2','S3')),5)
    thread_ids=[r['thread_id'] for r in stages if r['thread_id']]
    assert len(thread_ids)==len(set(thread_ids))
    by_id={r['trial']:r for r in trials}
    for row in stages:
        folder=root/'logs'/row['trial']
        assert (folder/f"{row['stage']}_prompt.txt").is_file()
        assert (folder/f"{row['stage']}_events.jsonl").is_file()
        if row['thread_id']:
            events=(folder/f"{row['stage']}_events.jsonl").read_text().splitlines()
            for line in events:
                try:
                    event=json.loads(line)
                except ValueError:
                    continue
                if event['type']=='item.completed':
                    assert event['item']['type'] in ('agent_message','reasoning')
    seen=set()
    for row in verification:
        tid,split,dtype=row['trial'],row['panel'],row['dtype']
        policy=by_id[tid]['policy']
        path=root/'logs'/tid/f'{split}_{dtype}.jsonl.gz'
        counts=Counter()
        check_id=set()
        with gzip.open(path,'rt') as f:
            for t in map(json.loads,f):
                check_id.add(t['id'])
                counts.update(ticks=1,exact_ticks=int(t.get('exact',False)),
                              terminal_preserved=int(t.get('terminal_preserved',False)))
        assert check_id==set(keys[cohort,split,policy])
        assert all(int(row[k])==counts[k] for k in counts)
        assert (tid,split,dtype) not in seen
        seen.add((tid,split,dtype))
    assert len(verification)==4*sum(bool(r['selected_stage']) for r in trials)
    for row in trials:
        if row['outcome']=='success':
            assert row['holdout_exact_float64']==row['holdout_exact_float32']=='160'
    print(cohort,len(trials),'trials;',len(stages),'rounds;',len(thread_ids),'unique fresh contexts;',
          len(verification),'private panel/dtype executions;',dict(Counter(r['outcome'] for r in trials)))
    return set(thread_ids)


if __name__=='__main__':
    keys=verify_manifest()
    a=verify_run('pilot',keys)
    b=verify_run('final',keys)
    if a is not None and b is not None:
        assert not a&b
    print('Dataset hashes and available trial traces verified.')
