"""Matched weighted scheduling contracts over the unchanged C and neural steps."""
from array import array
import argparse
from ctypes import CDLL, POINTER, c_int
from dataclasses import make_dataclass
import hashlib
import json
from pathlib import Path
import platform
from random import Random
import subprocess
from time import perf_counter_ns as clock

import torch

from equations import step
from conventional import pack_c

HERE = Path(__file__).resolve().parent
MODES = ('prepared','end_to_end','trace')
STAGES = ('encoding_ns','packing_ns','upload_ns','compute_ns','download_ns','decode_ns',
          'trace_capture_ns','trace_assembly_ns','overhead_ns')
Static = make_dataclass('Static',('graph','demand','eligible','cost','known','activation','prior','address'))
Registers = make_dataclass('Registers',('assignment','balance','dead'))


def encode(item):
    """Phase 10 weighted layout, using stdlib arrays on the NumPy-free Xeon."""
    n,m = len(item['order']),len(item['capacities'])
    cost = array('f',[0])*(2*m*n*n)
    known = array('f',[0])*len(cost)
    for i,j,h,value in item['costs']:
        first = 2*((h*n+i)*n+j)
        second = 2*((h*n+j)*n+i)+1
        cost[first] = cost[second] = value
        known[first] = known[second] = 1

    def flat(rows):
        return array('f',(value for row in rows for value in row))

    return (
        ((flat(item['graph']),(n,n)),(flat(item['demand']),(n,2)),(flat(item['eligible']),(n,m)),
         (cost,(m,n,n,2)),(known,(m,n,n,2)),(array('f',[item['penalty']]),()),
         (array('f',(j<i for i in range(m) for j in range(m))),(m,m)),
         (array('f',(i==j for i in range(n) for j in range(n))),(n,n))),
        ((array('f',[0])*(n*m),(n,m)),(flat(item['capacities']),(m,2)),(array('f',[0]),(1,))),
    )


def canonical(placement,balance,dead):
    placement = tuple(placement)
    pointer = sum(host>=0 for host in placement)
    status = 'dead_end' if dead else 'done' if pointer==len(placement) else 'running'
    return tuple(placement),pointer,status,tuple(map(tuple,balance))


class C:
    name = 'c'

    def __init__(self,source,library):
        start = clock()
        subprocess.run(['cc','-O3','-shared','-fPIC',str(source),'-o',str(library)],check=True)
        self.compile_ns = clock()-start
        start = clock()
        self.library = CDLL(str(library))
        self.advance = self.library.advance
        self.advance.argtypes = [c_int]*5 + [POINTER(c_int)]*6
        self.advance.restype = c_int
        self.initialize_ns = clock()-start

    def sync(self):
        pass

    def prepare(self,items):
        start = clock()
        args = [pack_c('4c',item) for item in items]
        return args,{'packing_ns':clock()-start}

    def reset(self,items,prepared):
        for item,args in zip(items,prepared):
            args[-2][:] = [-1]*len(item['order'])
            args[-1][:] = [x for row in item['capacities'] for x in row]

    def execute(self,items,args,trace):
        outputs = []
        capture = 0
        for item,buffers in zip(items,args):
            order = item['order']
            n,m = len(order),len(item['capacities'])
            dead = False
            snapshots = []
            for i in (*order,order[-1]) if trace else order:
                if not dead and (not trace or len(snapshots)<n):
                    dead = self.advance(2,n,m,i,item['penalty'],*buffers)<0
                if trace:
                    start = clock()
                    snapshots.append((bytes(buffers[-2]),bytes(buffers[-1]),dead))
                    capture += clock()-start
                elif dead:
                    break
            outputs.append(snapshots if trace else (buffers[-2],buffers[-1],dead))
        return outputs,capture

    def read(self,result,trace):
        return result,0

    def decode(self,result,trace):
        def final(state):
            placement,balance,dead = state
            if isinstance(placement,bytes):
                place,bal = array('i'),array('i')
                place.frombytes(placement)
                bal.frombytes(balance)
                placement,balance = place,bal
            return canonical(placement,zip(balance[::2],balance[1::2]),dead)

        if trace:
            return [[final(tick) for tick in lane] for lane in result]
        return [final(state) for state in result]


class Neural:
    name = 'cuda'

    def __init__(self,arch,weights,device):
        from types import SimpleNamespace
        self.device = device
        self.backend_ns = []
        start = clock()
        model = SimpleNamespace(arch=arch,weights={k:torch.tensor(v,device=device) for k,v in weights.items()})
        self.sync()
        self.initialize_ns = clock()-start

        def advance(static,state,index):
            result = step(model,Static(*static),Registers(*state),index)
            return result.assignment,result.balance,result.dead

        advance = torch.vmap(advance)
        start = clock()
        if device=='cuda':
            from torch._dynamo.backends.registry import lookup_backend
            backend = lookup_backend('inductor')

            def compile_step(graph,inputs):
                begin = clock()
                compiled = backend(graph,inputs)
                self.backend_ns.append(clock()-begin)
                return compiled

            advance = torch.compile(advance,backend=compile_step,fullgraph=True,dynamic=False)
        self.wrapper_ns = clock()-start
        self.advance = advance

    def sync(self):
        if self.device=='cuda':
            torch.cuda.synchronize()

    def prepare(self,items):
        start = clock()
        inputs,states = zip(*(encode(item) for item in items))
        encoded_at = clock()

        def stack(records):
            return tuple(torch.stack([torch.frombuffer(values,dtype=torch.float32).reshape(shape)
                                      for values,shape in field]) for field in zip(*records))

        host_static,host_state = stack(inputs),stack(states)
        order = torch.tensor([(*item['order'],item['order'][-1]) for item in items])
        packed_at = clock()
        args = (tuple(t.to(self.device) for t in host_static),
                tuple(t.to(self.device) for t in host_state),order.to(self.device))
        self.sync()
        return args,dict(encoding_ns=encoded_at-start,packing_ns=packed_at-encoded_at,
                         upload_ns=clock()-packed_at)

    def reset(self,items,prepared):
        pass  # Each step produces new state and leaves the initial tensors intact.

    def execute(self,items,args,trace):
        static,state,order = args
        snapshots = []
        capture = 0
        for tick in range(order.shape[1]-int(not trace)):
            state = self.advance(static,state,order[:,tick:tick+1])
            if trace:
                start = clock()
                snapshots.append(state)
                capture += clock()-start
        return (snapshots if trace else state),capture

    def read(self,result,trace):
        start = clock()
        host = ([tuple(t.cpu() for t in state) for state in result] if trace
                else tuple(t.cpu() for t in result))
        self.sync()
        return host,clock()-start

    def decode(self,result,trace):
        def states(tensors):
            assignment,balance,dead = tensors
            ids = assignment @ torch.arange(1,assignment.shape[-1]+1,dtype=assignment.dtype)-1
            return [canonical(map(int,p),b,bool(d[0])) for p,b,d in
                    zip(ids.tolist(),balance.int().tolist(),dead.tolist())]
        return list(map(states,result)) if trace else states(result)


def measure(engine,items,mode,prepared=None,check=True):
    trace = mode=='trace'
    engine.sync()
    if mode=='prepared':
        engine.reset(items,prepared)
    times = dict.fromkeys(STAGES,0)
    start = clock()
    if mode!='prepared':
        prepared,stages = engine.prepare(items)
        times.update(stages)
    compute_start = clock()
    result,capture = engine.execute(items,prepared,trace)
    engine.sync()
    compute_end = clock()
    times['compute_ns'] = compute_end-compute_start-capture
    times['trace_capture_ns'] = capture
    if mode!='prepared':
        host,download = engine.read(result,trace)
        times['download_ns'] = download if engine.name=='cuda' else 0
        decode_start = clock()
        result = engine.decode(host,trace)
        times['decode_ns'] = clock()-decode_start
        if trace:
            assemble = clock()
            # Both engines expose the same case-major array of canonical ticks.
            result = ([list(lane) for lane in zip(*result)] if engine.name=='cuda'
                      else [list(lane) for lane in result])
            times['trace_assembly_ns'] = clock()-assemble
    times['total_ns'] = clock()-start
    times['overhead_ns'] = times['total_ns']-sum(times[k] for k in STAGES)
    if mode=='prepared' and check:
        host,_ = engine.read(result,False)
        result = engine.decode(host,False)
    return result,times


def gpu_info():
    return subprocess.check_output(
        ['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu',
         '--format=csv,noheader,nounits'],text=True).strip()


def verify(result,items,mode):
    expected = [item['gold'] if mode=='trace' else item['gold'][-1] for item in items]
    if json.loads(json.dumps(result))!=expected:
        raise AssertionError(f'{mode}: placement, pointer, status or balance differs from Phase 11 oracle')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path,default=HERE.parent/'phase11/conventional.c')
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--sizes',default='8,16,32,64,128,256')
    parser.add_argument('--modes',default=','.join(MODES))
    parser.add_argument('--repeats',type=int,default=20)
    parser.add_argument('--warmups',type=int,default=3)
    opts = parser.parse_args()
    modes = opts.modes.split(',')
    assert all(m in MODES for m in modes)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    start = clock()
    raw = (HERE/'scenarios.json').read_bytes()
    data = json.loads(raw)
    load = clock()-start
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    with opts.output.open('x',buffering=1) as file,torch.inference_mode():
        def log(**row):
            file.write(json.dumps(row)+'\n')

        log(event='environment',options={k:str(v) if isinstance(v,Path) else v for k,v in vars(opts).items()},
            device=opts.device,host=platform.node(),cpu=subprocess.check_output(['lscpu'],text=True),
            gpu=gpu_info() if opts.device=='cuda' else None,torch=torch.__version__,cuda=torch.version.cuda,
            fixture_load_ns=load,checkpoint_sha256=data['checkpoint_sha256'],
            fixture_sha256=hashlib.sha256(raw).hexdigest(),
            source_sha256=hashlib.sha256(opts.source.read_bytes()).hexdigest(),
            compiler=subprocess.check_output(['cc','--version'],text=True))
        context_ns = 0
        if opts.device=='cuda':
            from torch._inductor import config
            config.compile_threads = 1
            config.triton.cudagraphs = False
            torch._dynamo.config.cache_size_limit = 16
            start = clock()
            torch.cuda.init()
            torch.cuda.synchronize()
            context_ns = clock()-start
        c = C(opts.source,opts.output.with_suffix('.so').resolve())
        neural = Neural(data['arch'],data['weights'],opts.device)
        log(event='setup',c_compile_ns=c.compile_ns,c_library_load_ns=c.initialize_ns,
            cuda_context_ns=context_ns,neural_model_ns=neural.initialize_ns,compile_wrapper_ns=neural.wrapper_ns,
            cuda_graphs=False)
        rng = Random(120611)
        for batch in map(int,opts.sizes.split(',')):
            assert batch>0 and batch%len(data['cases'])==0
            items = data['cases']*(batch//len(data['cases']))
            engines = [(c,c.prepare(items)),(neural,neural.prepare(items))]
            if opts.device=='cuda':
                torch.cuda.reset_peak_memory_stats()
            for engine,(prepared,stages) in engines:
                before = len(neural.backend_ns)
                result,timing = measure(engine,items,'prepared',prepared)
                verify(result,items,'prepared')
                log(event='first_execution',engine=engine.name,batch=batch,preparation=stages,
                    first_execution_ns=timing['total_ns'],backend_compile_ns=sum(neural.backend_ns[before:]))
                for mode in MODES:
                    result,_ = measure(engine,items,mode,prepared)
                    verify(result,items,mode)
                    log(event='gate',engine=engine.name,batch=batch,mode=mode,
                        compared=batch*(len(items[0]['gold']) if mode=='trace' else 1))
            if opts.device=='cuda':
                log(event='gpu_before_timing',batch=batch,gpu=gpu_info())
            for mode in modes:
                for _ in range(opts.warmups):
                    for engine,(prepared,_) in engines:
                        measure(engine,items,mode,prepared,check=False)
                for rep in range(opts.repeats):
                    for engine,(prepared,_) in rng.sample(engines,len(engines)):
                        _,timing = measure(engine,items,mode,prepared,check=False)
                        log(event='timing',engine=engine.name,batch=batch,mode=mode,rep=rep,**timing)
            if opts.device=='cuda':
                log(event='memory',batch=batch,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),gpu=gpu_info())
            del engines,prepared,result


if __name__=='__main__':
    main()
