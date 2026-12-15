"""Generate sealed pilot/final panel bundles with disjoint ordered graph keys."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'phase13'))
from dataset import make,identity

SHAPES=((8,8),(16,16),(32,32),(16,4))


def stress(row,j):
    p=row['policy']
    n=len(row['order'])
    order=row['order']
    if p=='4a':
        row['kind']='dense-conflict' if j%2 else 'planted-conflict'
    elif p=='4b':
        row['kind']='exact-exhaustion' if j%2 else 'no-feasible-host'
        if j%2==0:
            row['demand'][order[0]]=[16,16]
            row['capacities']=[[min(v,15) for v in pair] for pair in row['capacities']]
    elif j%3==0:
        row['kind']='sole-legal-high-score'
        row['demand']=[[0,0] for _ in range(n)]
        row['eligible']=[[False,True] for _ in range(n)]
        row['graph']=[[False]*n for _ in range(n)]
        row['costs']=[[i,k,1,7 if order[-1] in (i,k) else 0] for i in range(n) for k in range(n) if i!=k]
        row['penalty']=0
    elif j%3==1:
        row['kind']='missing-direction'
        a,b=order[:2]
        row['costs']=[r for r in row['costs'] if r[:3]!=[b,a,0]]
    else:
        row['kind']='equal-score-priority'
        a,b=order[:2]
        row['costs']=[r for r in row['costs'] if r[:3]!=[b,a,0]]+[[b,a,0,0]]
    return row


def main():
    root=HERE.parent
    prior=set((root/'correctness_evaluation/excluded_graphs.txt').read_text().splitlines())
    for path in (root/'correctness_evaluation/balanced.jsonl.gz',):
        with gzip.open(path,'rt') as stream:
            prior.update(identity(r)[0] for r in map(json.loads,stream))
    with (root/'construction_pilot/dataset_audit.csv').open() as stream:
        prior.update(r['graph_key'] for r in csv.DictReader(stream))
    seen=set(prior)
    manifest={'prior_graph_keys':len(prior),'indexed_graph_overlap':0,'groups':{}}
    index=[]
    for cohort_i,cohort in enumerate(('pilot','final')):
        dest=HERE/'sealed'/cohort
        dest.mkdir(parents=True,exist_ok=True)
        for split_i,split in enumerate(('dev','holdout','stress')):
            for policy_i,p in enumerate(('4a','4b','4c')):
                rows=[]
                count={'dev':8,'holdout':40,'stress':3}[split]
                for shape_i,(n,m) in enumerate(SHAPES):
                    accepted=0
                    for i in range(10000):
                        seed=810000000+cohort_i*2000000+split_i*400000+policy_i*100000+shape_i*10000+i
                        c=make(p,n,m,seed,('dense' if accepted%2 else 'trap') if split=='stress' and p=='4a' else 'mixed')
                        if split=='stress':
                            c=stress(c,accepted)
                            if p=='4c' and accepted==0:
                                # Use two hosts so the maximal legal score remains a useful numerical stress case.
                                for field in ('capacities',):
                                    c[field]=c[field][:2]
                        key,ident=identity(c)
                        if split!='stress' and key in seen:
                            continue
                        if split!='stress':
                            seen.add(key)
                        c['id']=ident
                        rows.append(c)
                        index.append(dict(cohort=cohort,split=split,policy=p,n=n,m=len(c['capacities']),kind=c['kind'],id=ident,
                                          graph_key=key,seed=seed,prior_match=int(key in prior)))
                        accepted+=1
                        if accepted==count:
                            break
                    assert accepted==count
                path=dest/f'{split}_{p}.jsonl.gz'
                with path.open('wb') as file,gzip.GzipFile(fileobj=file,filename='',mode='wb',mtime=0) as stream:
                    for r in rows:
                        stream.write((json.dumps(r,separators=(',',':'))+'\n').encode())
                manifest['groups'][str(path.relative_to(HERE))]=dict(scenarios=len(rows),sha256=sha256(path.read_bytes()).hexdigest())
    main_rows=[r for r in index if r['split']!='stress']
    assert len(main_rows)==1152 and len({r['graph_key'] for r in main_rows})==1152
    assert not any(r['prior_match'] for r in main_rows)
    with (HERE/'dataset_audit.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,list(index[0]));writer.writeheader();writer.writerows(index)
    (HERE/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    main()
