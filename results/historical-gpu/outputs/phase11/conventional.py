"""Time the unchanged reference transitions and Phase 10B C kernel sequentially."""
from array import array
from ctypes import CDLL, POINTER, c_int
from dataclasses import dataclass, replace
import argparse
import json
from pathlib import Path
from random import Random
import subprocess
from time import perf_counter_ns
from types import SimpleNamespace

import torch
from native_steps import conflict, capacity, weighted

HERE = Path(__file__).resolve().parent
PTR = POINTER(c_int)


@dataclass(frozen=True)
class State:
    placement: tuple
    pointer: int
    status: str


def problem(item):
    return SimpleNamespace(demands=item['demand'], capacities=item['capacities'],
                           conflicts=item['graph'], eligible=item['eligible'],
                           interference={tuple(k):SimpleNamespace(value=v) for *k,v in item['costs']})


def initial(item):
    return State((-1,)*len(item['order']),0,'running'),item['capacities']


def native_run(policy,item,p):
    order = item['order']
    current,remaining = initial(item)
    trace = []
    for _ in range(len(order)+1):
        if current.status=='running':
            if policy=='4a':
                current = conflict(p.conflicts,len(remaining),order,current)
            elif policy=='4b':
                current,remaining = capacity(p,order,(current,remaining))
            else:
                (current,remaining),_ = weighted(p,order,item['penalty'],(current,remaining))
        trace.append((current.placement,current.pointer,current.status,remaining))
    return trace


def pack_c(policy,item):
    n,m = len(item['order']),len(item['capacities'])
    def flat(rows):
        return array('i',(entry for row in rows for entry in row))
    costs = array('i',[-1])*(m*n*n) if policy=='4c' else array('i')
    for i,j,h,v in item['costs']:
        costs[h*n*n+i*n+j] = v
    buffers = (flat(item['graph']),flat(item['demand']),flat(item['eligible']),costs,
               array('i',[-1])*n,flat(item['capacities']))
    return tuple((c_int*len(a)).from_buffer(a) for a in buffers)


def compiled_run(policy,item,advance,buffers):
    order = item['order']
    n,m = len(order),len(item['capacities'])
    p = ('4a','4b','4c').index(policy)
    state,balance = initial(item)
    trace = []
    for i in (*order,order[-1]):
        if state.status=='running':
            h = advance(p,n,m,i,item['penalty'],*buffers)
            if h<0:
                state = replace(state,status='dead_end')
            else:
                pointer = state.pointer+1
                state = State(state.placement[:i]+(h,)+state.placement[i+1:],
                              pointer,'done' if pointer==n else 'running')
                if p:
                    balance = balance[:h]+(tuple(buffers[-1][2*h:2*h+2]),)+balance[h+1:]
        trace.append((state.placement,state.pointer,state.status,balance))
    return trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=20)
    parser.add_argument('--batches',default='1,4,8')
    opts = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    compiler = ['cc','-O3','-fPIC','-shared',str(HERE/'conventional.c'),'-o',str(HERE/'conventional.so')]
    subprocess.run(compiler,check=True)
    advance = CDLL(str(HERE/'conventional.so')).advance
    advance.argtypes = [c_int]*5+[PTR]*6
    advance.restype = c_int
    data = torch.load(HERE/'scenarios.pt',weights_only=True)
    jobs = [(policy,group,batch) for policy,groups in data['groups'].items() for group in groups
            for batch in map(int,opts.batches.split(',')) if batch<=len(group['items'])]
    Random(611241).shuffle(jobs)
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    with opts.output.open('x',buffering=1) as stream:
        def log(**row):
            stream.write(json.dumps(row)+'\n')
        log(event='environment',compiler=subprocess.check_output(['cc','--version'],text=True))
        rng = Random(611242)
        for policy,group,batch in jobs:
            items = group['items'][:batch]
            funcs = {'python':lambda item:native_run(policy,item,problem(item)),
                     'c':lambda item:compiled_run(policy,item,advance,pack_c(policy,item))}
            prepared = [problem(item) for item in items]
            c_args = [pack_c(policy,item) for item in items]
            initial_balances = [tuple(args[-1]) for args in c_args]
            for run in funcs.values():
                assert all(run(item)==item['gold'] for item in items)
            for rep in range(opts.repeats):
                for engine in rng.sample(list(funcs),len(funcs)):
                    start = perf_counter_ns()
                    for item in items:
                        funcs[engine](item)
                    total = perf_counter_ns()-start
                    start = perf_counter_ns()
                    if engine=='python':
                        for item,p in zip(items,prepared):
                            native_run(policy,item,p)
                    else:
                        for item,args,balances in zip(items,c_args,initial_balances):
                            args[-2][:] = [-1]*len(item['order'])
                            args[-1][:] = balances
                            compiled_run(policy,item,advance,args)
                    prepared_ns = perf_counter_ns()-start
                    log(event='timing',model=engine,policy=policy,n=group['n'],m=group['m'],batch=batch,
                        cases=[item['name'] for item in items],rep=rep,total_ns=total,prepared_ns=prepared_ns)


if __name__=='__main__':
    main()
