"""Paired Xeon/T4 benchmark. All neural operators and both decoders are archived."""
import gzip,json,random
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch
from bp_wsp.evaluation import native
from bp_wsp.wsp.decode import State
from run_controlled import CPU,GPU,FUSED,measure
HERE=Path(__file__).resolve().parent

class Python(CPU):
    def execute(self,items,args,trace):
        results=[]
        for x,p in zip(items,args):
            order=x['order']
            state=State((-1,)*len(order),0,'running'),tuple(map(tuple,x['capacities']))
            history=[]
            for _ in range(len(order)+int(trace)):
                if state[0].status=='running': state=native(self.policy,p,order,x['penalty'],state)
                s,bal=state
                if trace: history.append((s.placement,s.pointer,s.status,bal))
                elif s.status!='running': break
            results.append(history if trace else (s.placement,s.pointer,s.status,bal))
        return results,0

def record(file,**row):
    with (HERE/file).open('a') as f: print(json.dumps(row,separators=(',',':')),file=f)

def check(e,batch,gold):
    args,_=e.prepare(batch); states,_=e.execute(args,True); host=e.read(states,args[2])
    fast=e.decode(host,batch,True)
    for t,state in enumerate(host[0]):
        expected=[lane[t] for lane in gold]
        a=np.array([s[0] for s in expected]); bal=np.array([s[3] for s in expected])
        ptr=np.array([s[1] for s in expected]); status=np.array([('running','done','dead_end').index(s[2]) for s in expected])
        family=e.record['family']; pairs=[]
        if family=='attention':
            w=state['workloads'].numpy(); ctl=state['control'].numpy()
            pairs=[(w[:,:,3],a+1),(w[:,:,4],(a+1)**2),(ctl[:,0,0],ptr+1),(ctl[:,0,2],status)]
            if e.record['policy']!='4a': pairs.append((state['hosts'].numpy()[:,:,2:4],bal))
        else:
            mat=state['assignment'].numpy()
            if family=='mlp':
                a=np.take_along_axis(a,np.array([x['order'] for x in batch]),1)
                pairs.extend([(state['pointer'].numpy(),np.eye(state['pointer'].shape[1])[ptr]),
                              (state['status'].numpy(),np.eye(3)[status]),(state['remaining'].numpy()[:,:bal.shape[1]],bal)])
            else:
                pairs.extend([(state['balance'].numpy(),bal),(state['dead'].numpy().reshape(-1),status==2)])
            target=np.zeros_like(mat); lane,row=np.nonzero(a>=0);target[lane,row,a[lane,row]]=1
            pairs.append((mat,target))
        passed=np.ones(len(batch),dtype=bool)
        for actual,want in pairs: passed &= (actual==want).reshape(len(batch),-1).all(axis=1)
        for i,x in enumerate(batch):
            if not passed[i] or fast[i][t]!=expected[i]:
                yield dict(id=x['id'],tick=t+1,expected=expected[i],decoded=fast[i][t],registers={k:v[i].tolist() for k,v in state.items()})

def run():
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    torch._dynamo.config.cache_size_limit=256
    torch._dynamo.config.accumulated_cache_size_limit=1024
    groups=defaultdict(list)
    with gzip.open(HERE/'scenarios.jsonl.gz','rt') as f:
        for line in f:
            x=json.loads(line);groups[x['policy'],len(x['order']),len(x['capacities'])].append(x)
    models=json.loads((HERE/'models.json').read_text()); rng=random.Random(1305)
    for (p,n,m),items in sorted(groups.items(),key=lambda k:(k[0]!=('4a',16,16),k[0])):
        py=Python(None,p,'python','original')
        gold=py.execute(items,py.prepare(items)[0],True)[0]
        for backend in ('compiled','eager','torchcpu'):
            FUSED.clear(); device='cpu' if backend=='torchcpu' else 'cuda'
            records=[r for r in models if r['policy']==p]
            if backend!='compiled': records=[r for r in records if r['name'] in ('pruned-A','B-S2-1','C3-1')]
            engines={r['name']:GPU(r,'optimized',None,device,backend=='compiled') for r in records}
            principal=(p,n,m,backend)==('4a',16,16,'compiled')
            for b in ((512,1,8,32,128) if principal else (1,8)):
                candidates={k:e for k,e in engines.items() if b<=8 or k=='pruned-A'}
                for c in range(10 if principal else 1):
                    start=c*512 if principal else 0; batch=items[start:start+b]; target=gold[start:start+b]
                    assert len({x['id'] for x in batch})==b
                    good={'python':py};meta=dict(policy=p,n=n,m=m,batch=b,cohort=c,backend=backend)
                    for name,e in candidates.items():
                        begin=perf_counter_ns()
                        errors=list(check(e,batch,target))
                        val,_=measure(e,batch,'end_to_end')
                        for x,u,v in zip(batch,val,[s[-1] for s in target]):
                            if u!=v: errors.append(dict(id=x['id'],expected=v,decoded=u))
                        for err in errors: record('failures.jsonl',**meta,model=name,**err)
                        record('checks.jsonl',**meta,model=name,ids=[x['id'] for x in batch],errors=len(errors),gate_ns=perf_counter_ns()-begin)
                        if not errors: good[name]=e
                    ready={name:e.prepare(batch)[0] for name,e in good.items()}
                    for rep in range(5 if principal else 2):
                        tasks=[(name,mode) for name in good for mode in ('prepared','end_to_end')];rng.shuffle(tasks)
                        for name,mode in tasks:
                            e=good[name]
                            if device=='cuda': torch.cuda.reset_peak_memory_stats()
                            _,stats=measure(e,batch,mode,ready[name] if mode=='prepared' else None)
                            record('timings.jsonl',**meta,rep=rep,mode=mode,model=name,**stats,peak_cuda_bytes=torch.cuda.max_memory_allocated() if name!='python' and device=='cuda' else None)
            if backend=='compiled':
                for name,e in engines.items():
                    skip=len(items) if principal and name=='pruned-A' else 0
                    for i in range(skip,len(items),8):
                        batch=items[i:i+8]; errors=list(check(e,batch,gold[i:i+8]))
                        for err in errors: record('failures.jsonl',policy=p,n=n,m=m,backend=backend,model=name,**err)
                        record('checks.jsonl',policy=p,n=n,m=m,backend=backend,batch=len(batch),cohort=-1,model=name,ids=[x['id'] for x in batch],errors=len(errors))
        print('finished',p,n,m,flush=True)
if __name__=='__main__':run()
