"""Secondary Xeon measurements and remaining challenge batches."""
import gzip,json,random,tracemalloc
from collections import defaultdict
from time import perf_counter_ns as clock
import numpy as np
from bp_wsp.evaluation import MODELS,decode_for,encode_for
from bp_wsp.problem import Problem,Cost
from bp_wsp.wsp.mlp import PlacementMLP,encode_mlp,read_mlp
from evaluate13 import HERE,Python,GPU,check,measure,record,torch

def np_problem(x):
    rows=lambda k:tuple(map(tuple,x[k]))
    return Problem(rows('demand'),rows('capacities'),rows('eligible'),rows('graph'),
                   interference={(i,j,h):Cost(v,'synthetic','13') for i,j,h,v in x['costs']} if x['policy']=='4c' else None)

def prepare(x,model,mlp):
    p=np_problem(x);o=x['order'];pol=x['policy']; penalty=x['penalty']
    tok=encode_mlp(p,o,penalty,pol,np.float64) if mlp else encode_for(pol,p,o,penalty,np.float64)
    return p,tok

def run_np(x,model,mlp,mode,ready):
    start=clock();p,tok=ready if mode=='prepared' else prepare(x,model,mlp);encoded=clock()
    for _ in x['order']: tok=model.forward(tok)
    computed=clock()
    if mode=='end_to_end':
        s,bal=read_mlp(tok,x['order'],len(p.capacities)) if mlp else decode_for(x['policy'],tok,p)
        result=s.placement,s.pointer,s.status,tuple(map(tuple,bal))
    else: result=tok
    end=clock()
    return result,dict(total_ns=end-start,encoding_ns=encoded-start if mode!='prepared' else 0,compute_ns=computed-encoded,decode_ns=end-computed if mode!='prepared' else 0)

def main():
    groups=defaultdict(list); rng=random.Random(1313)
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    with gzip.open(HERE/'scenarios.jsonl.gz','rt') as f:
        for line in f:
            x=json.loads(line); groups[x['policy'],len(x['order']),len(x['capacities'])].append(x)
    pruned=next(r for r in json.loads((HERE/'models.json').read_text()) if r['name']=='pruned-A')
    for (pol,n,m),items in groups.items():
        py=Python(None,pol,'python','original')
        if n!=m:
            gpu=GPU(pruned,'optimized',None,'cuda',True)
            for i in range(8,len(items),8):
                batch=items[i:i+8];g=py.execute(batch,py.prepare(batch)[0],True)[0]
                meta=dict(policy=pol,n=n,m=m,cohort=100+i,batch=len(batch),backend='compiled')
                errs=list(check(gpu,batch,g))
                for err in errs:record('supp_failures.jsonl',**meta,model='pruned-A',**err)
                record('supp_checks.jsonl',**meta,model='pruned-A',ids=[x['id'] for x in batch],errors=len(errs))
                engines={'python':py} if errs else {'python':py,'pruned-A':gpu}
                for name,e in engines.items():
                    a=e.prepare(batch)[0];measure(e,batch,'end_to_end')
                    for rep in range(2):
                        for mode in ('prepared','end_to_end'):
                            torch.cuda.reset_peak_memory_stats()
                            _,stats=measure(e,batch,mode,a if mode=='prepared' else None)
                            record('supp_timings.jsonl',**meta,model=name,rep=rep,mode=mode,**stats,peak_cuda_bytes=torch.cuda.max_memory_allocated() if name!='python' else None)
        for c,x in enumerate(items[:2]):
            batch=[x];pa=py.prepare(batch)[0];gold=py.execute(batch,pa,False)[0][0]
            meta=dict(policy=pol,n=n,m=m,cohort=c,batch=1,backend='numpy')
            engines={}
            for name,model in [('attention',MODELS[pol]()),('mlp',PlacementMLP(pol))]:
                mlp=name=='mlp';ready=prepare(x,model,mlp);u,_=run_np(x,model,mlp,'end_to_end',ready)
                if u!=gold:
                    record('supp_failures.jsonl',id=x['id'],**meta,model=name,expected=gold,decoded=u)
                else: engines[name]=model,mlp,ready
            for rep in range(2):
                tasks=[(k,mode) for k in ['python',*engines] for mode in ('prepared','end_to_end')];rng.shuffle(tasks)
                for name,mode in tasks:
                    if name=='python': _,stats=measure(py,batch,mode,pa if mode=='prepared' else None)
                    else:
                        model,mlp,ready=engines[name];_,stats=run_np(x,model,mlp,mode,ready)
                    record('supp_timings.jsonl',**meta,model=name,rep=rep,mode=mode,**stats)
            for name,(model,mlp,ready) in engines.items():
                tracemalloc.start();run_np(x,model,mlp,'end_to_end',ready)
                _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
                record('host_memory.jsonl',**meta,id=x['id'],model=name,peak_traced_bytes=peak)
if __name__=='__main__':main()
