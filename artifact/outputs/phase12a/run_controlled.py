"""Matched CUDA, native Python, and sequential C experiment on raw scenarios."""
import argparse
from ctypes import c_int
from dataclasses import make_dataclass
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
import resource
import subprocess
from time import perf_counter_ns as clock

import numpy as np
import torch

from benchmark import decode as strict_decode, load_model
from controlled import C, canonical
from conventional import State, pack_c, problem
from equations import step, pruned
from native_steps import conflict, capacity, weighted
from encoding_variants import Adapter, VARIANTS, SYNTH, PRUNED

HERE = Path(__file__).resolve().parent
MODES = ('prepared','end_to_end','trace')
Static = make_dataclass('Static', SYNTH[:8])
PrunedStatic = make_dataclass('PrunedStatic', PRUNED[:3])
State3 = make_dataclass('State3', SYNTH[-3:])
TOKEN_TYPES = {}
FUSED = {}


def synth_step(model):
    arch = model.arch

    def advance(values,i):
        x = PrunedStatic(*values[:-3]) if arch=='pruned' else Static(*values[:-3])
        y = State3(*values[-3:])
        z = pruned(model,x,y,i) if arch=='pruned' else step(model,x,y,i)
        return (*values[:-3],z.assignment,z.balance,z.dead)
    return torch.vmap(advance)


class GPU:
    def __init__(self,record,variant,tile,device,compile_model):
        self.record,self.name,self.variant,self.tile = record,record['name'],variant,tile
        self.adapter = Adapter(record,VARIANTS[variant],device)
        self.model = load_model(record,device,torch.float32)
        self.device,self.compile_model = device,compile_model

    def sync(self):
        self.adapter.sync()

    def prepare(self,items):
        return self.adapter(items)

    def core(self,keys):
        r = self.record
        key = r['family'],r['arch'],r['policy'],r['name'],keys,self.compile_model
        if key not in FUSED:
            if r['family']=='synth':
                forward = synth_step(self.model)
            else:
                cls = TOKEN_TYPES.setdefault(keys,make_dataclass('Tokens',keys))
                weighted_attention = r['family']=='attention' and r['policy']=='4c'
                model = self.model
                def advance(values):
                    output = model.forward(cls(*values))
                    return (*output,values[4],values[5]) if weighted_attention else output
                forward = torch.vmap(advance)
            FUSED[key] = torch.compile(forward,fullgraph=True,dynamic=False) if self.compile_model else forward
        return FUSED[key]

    def execute(self,args,trace):
        vals,order,keys = args
        b,n = order.shape
        core = self.core(keys)
        tile = self.tile or b
        output = []
        capture = 0
        for lo in range(0,b,tile):
            state = tuple(t[lo:lo+tile] for t in vals)
            history = []
            for tick in range(n if trace else n-1):
                if self.record['family']=='synth':
                    state = core(state,order[lo:lo+tile,tick:tick+1])
                else:
                    state = core(state)
                if trace:
                    start = clock()
                    history.append(state)
                    capture += clock()-start
            output.append(history if trace else [state])
        return output,capture

    def read(self,result,keys):
        fields = {'synth':('assignment','balance','dead'),'mlp':('assignment','remaining','pointer','status'),
                  'attention':('workloads','hosts','control')}[self.record['family']]
        out = [[{k:state[keys.index(k)].cpu() for k in fields} for state in ticks] for ticks in result]
        self.sync()
        return out

    def decode(self,result,items,trace,strict=False):
        n,m = len(items[0]['order']),len(items[0]['capacities'])
        output = [[] for _ in items]
        offset = 0
        family = self.record['family']
        for ticks in result:
            size = len(next(iter(ticks[0].values())))
            group = items[offset:offset+size]
            order = np.asarray([i['order'] for i in group]).argsort(axis=1)
            for state in ticks:
                if strict:
                    data = [strict_decode({k:v[i] for k,v in state.items()},self.record,item,m)
                            for i,item in enumerate(group)]
                else:
                    if family=='attention':
                        assign = state['workloads'][:,:,3].int()-1
                        status = state['control'][:,0,2].int().tolist()
                        balance = (state['hosts'][:,:,2:4].int().tolist() if self.record['policy']!='4a'
                                   else [item['capacities'] for item in group])
                    else:
                        a = state['assignment']
                        assign = (a@torch.arange(1,a.shape[-1]+1,dtype=a.dtype)-1).int()
                        if family=='mlp':
                            assign = torch.gather(assign[:,:n],1,torch.from_numpy(order))
                            status = state['status'].argmax(1).tolist()
                            balance = state['remaining'][:,:m].int().tolist()
                        else:
                            status = [2*int(x[0]) for x in state['dead'].tolist()]
                            balance = state['balance'].int().tolist()
                    data = [canonical(a,b,s==2) for a,b,s in zip(assign.tolist(),balance,status)]
                for i,x in enumerate(data):
                    output[offset+i].append(x)
            offset += size
        return output if trace else [lane[0] for lane in output]


def fast_pack(policy,item):
    n,m = len(item['order']),len(item['capacities'])
    costs = np.full((m,n,n),-1,np.intc) if policy=='4c' else np.empty(0,np.intc)
    if item['costs']:
        i,j,h,v = np.asarray(item['costs'],dtype=np.intc).T
        costs[h,i,j] = v
    args = tuple(np.asarray(item[k],dtype=np.intc) for k in ('graph','demand','eligible'))
    args += costs,np.full(n,-1,np.intc),np.asarray(item['capacities'],dtype=np.intc)
    return tuple((c_int*a.size).from_buffer(a) for a in args)


class CPU:
    tile = None

    def __init__(self,c,policy,name,variant):
        self.c,self.policy,self.name,self.variant = c,policy,name,variant

    def sync(self):
        pass

    def prepare(self,items):
        start = clock()
        if self.name=='python':
            args = [problem(i) for i in items]
        else:
            pack = fast_pack if self.variant=='optimized' else pack_c
            args = [pack(self.policy,i) for i in items]
        return args,{'packing_ns':clock()-start}

    def reset(self,items,args):
        if self.name=='c':
            self.c.reset(items,args)

    def execute(self,items,args,trace):
        output = []
        capture = 0
        p = ('4a','4b','4c').index(self.policy)
        for item,x in zip(items,args):
            order = item['order']
            n,m = len(order),len(item['capacities'])
            snapshots = []
            dead = False
            if self.name=='python':
                state = State((-1,)*n,0,'running')
                remaining = tuple(map(tuple,item['capacities']))
            for tick,i in enumerate([*order,order[-1]] if trace else order):
                if not dead and tick<n:
                    if self.name=='c':
                        dead = self.c.advance(p,n,m,i,item['penalty'],*x)<0
                    elif p==0:
                        state = conflict(x.conflicts,m,order,state)
                    elif p==1:
                        state,remaining = capacity(x,order,(state,remaining))
                    else:
                        (state,remaining),_ = weighted(x,order,item['penalty'],(state,remaining))
                    if self.name=='python':
                        dead = state.status=='dead_end'
                if trace:
                    start = clock()
                    snapshots.append((bytes(x[-2]),bytes(x[-1]),dead) if self.name=='c' else
                                     (state.placement,state.pointer,state.status,remaining))
                    capture += clock()-start
                elif dead:
                    break
            if trace:
                output.append(snapshots)
            elif self.name=='c':
                output.append((x[-2],x[-1],dead))
            else:
                output.append((state.placement,state.pointer,state.status,remaining))
        return output,capture

    def decode(self,result,items,trace,strict=False):
        return self.c.decode(result,trace) if self.name=='c' else result


def ok(value,items,trace):
    expected = [i['gold'] if trace else i['gold'][-1] for i in items]
    return json.loads(json.dumps(value))==expected


def measure(engine,items,mode,ready=None,validate=False):
    gpu = isinstance(engine,GPU)
    trace = mode=='trace'
    engine.sync()
    start = clock()
    args,stats = engine.prepare(items) if ready is None else (ready,{})
    begin = clock()
    if gpu:
        native,capture = engine.execute(args,trace)
    else:
        native,capture = engine.execute(items,args,trace)
    engine.sync()
    stats.update(compute_ns=clock()-begin-capture,trace_capture_ns=capture)
    if mode!='prepared':
        begin = clock()
        host = engine.read(native,args[2]) if gpu else native
        stats['download_ns'] = clock()-begin if gpu else 0
        begin = clock()
        result = engine.decode(host,items,trace,strict=validate)
        stats['decode_ns'] = clock()-begin
    else:
        result = None
    stats['total_ns'] = clock()-start
    if validate and mode=='prepared':
        result = engine.decode(engine.read(native,args[2]) if gpu else native,items,trace,strict=True)
    return result,stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('suite',choices=('gate','baseline','optimized','ablation','compare'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--sizes',default='16,32')
    parser.add_argument('--batches',default='1,8,16,32,64,120,128,256,512')
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--models',default='')
    parser.add_argument('--policies',default='4a,4b,4c')
    parser.add_argument('--warmups',type=int,default=2)
    parser.add_argument('--audit-fixtures',action='store_true')
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--manual-tile',type=int,default=8)
    parser.add_argument('--synth-tile',type=int,default=0)
    parser.add_argument('--modes',default=','.join(MODES))
    opts = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if opts.device=='cuda':
        from torch._inductor import config
        config.compile_threads = 1
        config.triton.cudagraphs = False
        torch._dynamo.config.cache_size_limit = 128
        torch._dynamo.config.accumulated_cache_size_limit = 512
    payload = HERE/'inputs.json.gz'
    with gzip.open(payload,'rt') as stream:
        data = json.load(stream)
    if opts.models:
        data['models'] = [r for r in data['models'] if r['name'] in opts.models.split(',')]
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    c = C(opts.source,opts.output.with_suffix('.so').resolve())
    rng = Random(122214)
    dev = opts.device
    compiled = dev=='cuda' and opts.suite!='gate'
    with opts.output.open('x',buffering=1) as stream,torch.inference_mode():
        def log(**row):
            stream.write(json.dumps(row,separators=(',',':'))+'\n')
        log(event='environment',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(opts).items()},
            options=opts.suite,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,
            gpu=torch.cuda.get_device_name(0) if dev=='cuda' else None,
            payload=hashlib.sha256(payload.read_bytes()).hexdigest())
        if opts.suite=='gate':
            gates(data,log,dev)
            return
        for n in map(int,opts.sizes.split(',')):
            for policy in opts.policies.split(','):
                if opts.audit_fixtures and (policy,n)!=('4c',32):
                    raise ValueError('the audited cohort is weighted 32x32 only')
                group = data['audit'] if opts.audit_fixtures else data['groups'][f'{policy}-{n}']
                for b in map(int,opts.batches.split(',')):
                    items = (group*((b+len(group)-1)//len(group)))[:b]
                    records = [r for r in data['models'] if r['policy']==policy]
                    if opts.suite=='ablation':
                        records = [r for r in records if r['name']=='C-range-1']
                        if not records:
                            continue
                        items = data['audit'][:b] if n==32 and b<=8 else items
                    variants = (list(VARIANTS) if opts.suite=='ablation' else
                                ['original'] if opts.suite=='baseline' else ['original','optimized'] if opts.suite=='compare' else ['optimized'])
                    engines = [GPU(r,v,opts.manual_tile if r['family']!='synth' else opts.synth_tile,
                                   dev,compiled) for r in records for v in
                               (variants+['O7'] if opts.suite in ('optimized','compare') and policy=='4c' and
                                r['family']=='synth' else variants)]
                    if opts.suite!='ablation':
                        engines += [CPU(c,policy,'c',v) for v in (('original','optimized') if opts.suite=='optimized' else variants)]
                        if opts.suite in ('baseline','compare'):
                            engines += [CPU(c,policy,'python','original')]
                    for mode in opts.modes.split(','):
                        eligible = []
                        for engine in engines:
                            tag = dict(n=n,m=n,batch=b,policy=policy,mode=mode,model=engine.name,
                                       variant=engine.variant,tile=engine.tile,
                                       sha256=engine.record['sha256'] if isinstance(engine,GPU) else '')
                            try:
                                if dev=='cuda':
                                    torch.cuda.reset_peak_memory_stats()
                                args = engine.prepare(items)[0] if mode=='prepared' else None
                                got,_ = measure(engine,items,mode,args,validate=True)
                                if not ok(got,items,mode=='trace'):
                                    log(event='mismatch',**tag,observed=got,expected=[i['gold'] if mode=='trace'
                                        else i['gold'][-1] for i in items])
                                    continue
                                for _ in range(opts.warmups):
                                    if isinstance(engine,CPU) and args is not None:
                                        engine.reset(items,args)
                                    measure(engine,items,mode,args)
                                eligible.append((engine,tag,args))
                                del got
                            except (RuntimeError,AssertionError,ValueError) as e:
                                log(event='error',**tag,message=str(e))
                                if dev=='cuda':
                                    torch.cuda.empty_cache()
                        for rep in range(opts.repeats):
                            for engine,tag,args in rng.sample(eligible,len(eligible)):
                                if dev=='cuda':
                                    torch.cuda.reset_peak_memory_stats()
                                try:
                                    if isinstance(engine,CPU) and args is not None:
                                        engine.reset(items,args)
                                    before = torch.cuda.memory_allocated() if dev=='cuda' and isinstance(engine,GPU) else None
                                    _,stats = measure(engine,items,mode,args)
                                    log(event='timing',**tag,rep=rep,**stats,cases=[x['name'] for x in items[:8]],
                                        gpu_baseline_bytes=before,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                        gpu_peak_bytes=torch.cuda.max_memory_allocated() if dev=='cuda' and isinstance(engine,GPU) else None)
                                except (RuntimeError,AssertionError,ValueError) as e:
                                    log(event='error',**tag,rep=rep,message=str(e))
                        del eligible
                    del engines
                    if dev=='cuda':
                        torch.cuda.empty_cache()


def gates(data,log,device):
    for record in data['models']:
        family,policy,name = (record[k] for k in ('family','policy','name'))
        for key,items in data['checks'].items():
            if not key.startswith(policy+'-'):
                continue
            engines = [GPU(record,v,0,device,False) for v in
                       (list(VARIANTS) if name=='C-range-1' else ('original','optimized'))]
            base = engines[0].prepare(items)[0]
            n = len(items[0]['order'])
            for model in engines:
                args,_ = model.prepare(items)
                identical = base[2]==args[2] and torch.equal(base[1],args[1]) and all(
                    torch.equal(a,b) for a,b in zip(base[0],args[0]))
                if not identical:
                    log(event='failure',kind='registers',model=name,policy=policy,n=n,
                        variant=model.variant,cases=[i['name'] for i in items])
                    continue
                for idx,item in enumerate(items):
                    try:
                        isolated = tuple(t[idx:idx+1] for t in args[0]),args[1][idx:idx+1],args[2]
                        result,_ = model.execute(isolated,True)
                        trace = model.decode(model.read(result,args[2]),[item],True,strict=True)
                        passed = ok(trace,[item],True)
                        log(event='gate',model=name,policy=policy,n=n,m=n,variant=model.variant,
                            case=item['name'],pass_=passed,registers=identical,ticks=len(item['gold']),
                            **({} if passed else dict(observed=trace,expected=item['gold'])))
                    except (RuntimeError,AssertionError,ValueError) as e:
                        log(event='failure',model=name,policy=policy,n=n,variant=model.variant,
                            case=item['name'],message=str(e))
        if name in ('C3-1','C1-3','C-range-1'):
            engine = GPU(record,'optimized',0,device,False)
            for item in data['special']:
                n,m = len(item['order']),len(item['capacities'])
                try:
                    args,_ = engine.prepare([item])
                    result,_ = engine.execute(args,True)
                    trace = engine.decode(engine.read(result,args[2]),[item],True,strict=True)
                    passed = ok(trace,[item],True)
                    log(event='witness',model=name,policy=policy,n=n,m=m,variant=engine.variant,
                        case=item['name'],pass_=passed,ticks=len(item['gold']),
                        **({} if passed else dict(observed=trace,expected=item['gold'])))
                except (RuntimeError,AssertionError,ValueError) as e:
                    log(event='failure',model=name,policy=policy,n=n,m=m,variant=engine.variant,
                        case=item['name'],message=str(e))


if __name__=='__main__':
    main()
