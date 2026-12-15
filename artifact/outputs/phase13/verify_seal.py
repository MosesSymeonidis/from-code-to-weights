"""Cross-check additional code-defined fixtures against the already sealed panel."""
import gzip,json
from types import SimpleNamespace
from collections import Counter
from dataset import HERE,SHAPES,identity,fixture,graphkey,sample,sha
from bp_wsp.baselines import order
keys=set((HERE/'archive_graphs.txt').read_text().splitlines())
extra=set()
for r in json.loads((HERE.parent/'phase3/synthetic_scenarios.json').read_text()):
    p=SimpleNamespace(**r['problem']);n,m=len(p.demands),len(p.capacities)
    if (n,m) in SHAPES:
        for o in (range(n),order(p)):extra.add(graphkey(p.conflicts,o,m))
for n,m in ((16,16),(32,32)):
    for q,k in enumerate(('low-pressure','clique','planted','greedy','sparse','equal')*10):
        c=sample('4a',n,m,9740400+n*100+m*10+q,k);extra.add(graphkey(c.problem.conflicts,c.order,m))
for n in (8,32):
    for q,k in enumerate(('equal','random','clique')):
        c=fixture('4b',n,n,909901+q,k);extra.add(graphkey(c.problem.conflicts,c.order,n))
allkeys=keys|extra
seen=set();overlap=[];groups=Counter()
with gzip.open(HERE/'scenarios.jsonl.gz','rt') as f:
    for l in f:
        x=json.loads(l);g,i=identity(x)
        assert i==x['id'] and i not in seen
        if g in allkeys:overlap.append(i)
        seen.add(i);groups[x['policy']]+=1
(HERE/'archive_supplement.txt').write_text('\n'.join(sorted(extra-keys))+'\n')
manifest=json.loads((HERE/'evaluation_dataset_manifest.json').read_text())
assert manifest['scenarios_sha256']==sha(HERE/'scenarios.jsonl.gz') and len(seen)==manifest['unique']
manifest.update(postseal_archive_graphs=len(allkeys),postseal_overlap=overlap,unique_by_policy=groups,postseal_index_sha256=sha(HERE/'archive_supplement.txt'))
(HERE/'evaluation_dataset_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
assert not overlap
