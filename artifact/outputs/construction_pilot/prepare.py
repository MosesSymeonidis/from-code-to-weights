"""Prepare pilot inputs and recover the historical numerical-trial export."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'phase13'))
from dataset import graphkey, identity, make

POLICIES = ('4a', '4b', '4c')
SHAPES = ((8, 8), (16, 16), (32, 32), (16, 4))
METHODS = ('PA', 'PM', 'S1', 'S2', 'S3')


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def historical():
    phase = HERE.parent/'phase10b'
    trials = list(csv.DictReader((ROOT/'reports/construction_effectiveness_audit/phase10b_trial_telemetry.csv').open()))
    ledger = {(r['policy'],r['strategy'],r['arm'],r['trial']):r
              for r in csv.DictReader((phase/'synthesis_replications.csv').open())}
    rows = []
    for trial in trials:
        original = ledger[tuple(trial[k] for k in ('policy','strategy','arm','trial'))]
        directory = phase/'replication'/trial['run']
        candidates = [json.loads(p.read_text()) for p in directory.glob('candidate-*.json')]
        proposals = int(trial['proposals'])
        assert len(candidates) == proposals+1 and all(c['feedback']['scenarios']==35 for c in candidates)
        holdout = int(original['heldout_scenarios'])
        probes = sum(len(c['counterexamples']) for c in candidates) if trial['arm']=='F3' else 0
        rows.append(dict(trial, outcome=original['success'], selected_iteration=original['selected_iteration'],
                         decision_accuracy=original['decision_accuracy'], transition_accuracy=original['transition_accuracy'],
                         final_accuracy=original['final_accuracy'], terminal_absorption=original['terminal_absorption'],
                         initializations=1, first_pass_candidate_evaluations=len(candidates),
                         first_pass_development_case_executions=35*len(candidates),
                         feedback_trace_case_executions=35*len(candidates), teacher_forced_probes=probes,
                         collection_candidate_dev_rescore_batches=proposals,
                         collection_selected_dev_rescore_batches=1,
                         collection_dev_case_executions=35*(proposals+1),
                         collection_holdout_batches=1, main_holdout_case_executions=160,
                         targeted_holdout_case_executions=holdout-160, collection_timing_probes=30))
    assert len(rows)==55 and sum(r['first_pass_candidate_evaluations'] for r in rows)==113
    assert sum(r['targeted_holdout_case_executions'] for r in rows)==30
    write_csv(HERE/'phase10b_numerical_trials.csv', rows)


def datasets():
    old = set((HERE.parent/'correctness_evaluation/excluded_graphs.txt').read_text().splitlines())
    with gzip.open(HERE.parent/'correctness_evaluation/balanced.jsonl.gz','rt') as stream:
        old.update(identity(json.loads(line))[0] for line in stream)
    used = set(old)
    manifest = {'prior_graph_keys':len(old), 'canonical_graph_overlap':0, 'groups':{}}
    audit=[]
    for split, count in (('development',8), ('holdout',40)):
        for p in POLICIES:
            items=[]
            for n,m in SHAPES:
                base=600000000+int(p[-1],16)*1000000+n*10000+m*100
                if split=='holdout':
                    base+=10000000
                accepted=0
                for i in range(10000):
                    kind=('sparse','dense','trap','mixed')[accepted%4] if n!=m and p=='4a' else 'mixed'
                    case=make(p,n,m,base+i,kind)
                    key, ident=identity(case)
                    if key in used:
                        continue
                    used.add(key);case['id']=ident
                    items.append(case)
                    audit.append(dict(split=split,policy=p,n=n,m=m,seed=base+i,id=ident,graph_key=key))
                    accepted+=1
                    if accepted==count:
                        break
                assert accepted==count
            path=HERE/f'{split}_{p}.jsonl.gz'
            with path.open('wb') as stream, gzip.GzipFile(fileobj=stream,filename='',mode='wb',mtime=0) as archive:
                for item in items:
                    archive.write((json.dumps(item,separators=(',',':'))+'\n').encode())
            manifest['groups'][path.name] = dict(rows=len(items),per_shape=count,shapes=SHAPES,
                                                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert len(used)-len(old)==576 and len({r['seed'] for r in audit})==576
    write_csv(HERE/'dataset_audit.csv',audit)
    (HERE/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    historical()
    datasets()
