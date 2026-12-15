"""Single-device benchmark. Only PyTorch and the standard library are required."""
import argparse
from dataclasses import make_dataclass
import json
from pathlib import Path
from random import Random
import subprocess
from time import perf_counter_ns
from types import SimpleNamespace

import torch

from equations import Capacity, Conflict, HardAttention, MLP, Weighted, pruned, step

HERE = Path(__file__).resolve().parent


def load_model(record, device, dtype):
    def weights(value):
        return {k:weights(v) for k,v in value.items()} if isinstance(value,dict) else torch.tensor(value,device=device,dtype=dtype)
    family, policy = record['family'], record['policy']
    w = weights(record['weights'])
    cls = {'4a':Conflict,'4b':Capacity,'4c':Weighted}[policy] if family=='attention' else MLP
    if family=='synth':
        return SimpleNamespace(arch=record['arch'], weights=w)
    model = cls()
    for name,value in w.items():
        if isinstance(value,dict) and set(value)=={'query','key','value'}:
            head = HardAttention()
            vars(head).update(value)
            value = head
        setattr(model,name,value)
    model.arch = policy
    return model


def make_runner(record, group, batch, device, dtype, backend=None):
    family = record['family']
    model = load_model(record,device,dtype)
    items = group['items'][:batch]

    def pack(records, keys=None):
        keys = tuple(records[0]) if keys is None else keys
        return tuple(torch.stack([r[k] for r in records]).to(device=device,dtype=dtype) for k in keys)

    if family=='synth':
        inputs,states = zip(*(item[family] for item in items))
        input_keys = ('graph','prior','address') if record['arch']=='pruned' else tuple(inputs[0])
        input_type = make_dataclass('Static', input_keys)
        state_type = make_dataclass('Recurrent', tuple(states[0]))
        forward = pruned if record['arch']=='pruned' else step
        def advance(x,s,i):
            result = forward(model,input_type(*x),state_type(*s),i)
            return result.assignment,result.balance,result.dead
        transform = torch.vmap(advance)
        def prepare():
            order = torch.tensor([(*item['order'],item['order'][-1]) for item in items],device=device)
            return pack(inputs,input_keys),pack(states),order
        state_keys = tuple(states[0])
    else:
        states = [item[family] for item in items]
        state_type = make_dataclass('Recurrent', tuple(states[0]))
        state_keys = tuple(states[0])
        weighted_attention = family=='attention' and record['policy']=='4c'
        def advance(s):
            result = model.forward(state_type(*s))
            return (*result,s[4],s[5]) if weighted_attention else result
        transform = torch.vmap(advance)
        def prepare():
            return (pack(states),)
    if backend:
        transform = torch.compile(transform,backend=backend,fullgraph=True,dynamic=False)

    def run(*args, trace=False):
        if family=='synth':
            static,state,order = args
        else:
            (state,) = args
        states = []
        for tick in range(group['n']+int(trace)):
            if family=='synth':
                state = transform(static,state,order[:,tick:tick+1])
            else:
                state = transform(state)
            if trace:
                states.append(state)
        return states if trace else state

    run.state_keys = state_keys
    run.prepare = prepare
    return run,prepare()


def decode(state, model, item, hosts):
    family = model['family']
    n = len(item['order'])
    if family=='attention':
        w,h,c = (state[key] for key in ('workloads','hosts','control'))
        assignment = w[:,3]-1
        assert torch.equal(w[:,4],w[:,3].square())
        pointer,_,status = c[0,:3].tolist()
        pointer -= 1
        balance = h[:,2:4] if model['policy']!='4a' else torch.tensor(item['capacities'])
    else:
        a = state['assignment']
        assert ((a==0)|(a==1)).all() and (a.sum(1)<=1).all()
        assignment = a @ torch.arange(1,a.shape[1]+1,dtype=a.dtype)-1
        if family=='mlp':
            assert not a[n:].any() and not a[:,hosts:].any()
            assignment = assignment[:n][sorted(range(n),key=item['order'].__getitem__)]
            p,s = state['pointer'],state['status']
            assert all(((x==0)|(x==1)).all() and x.sum()==1 for x in (p,s))
            pointer,status = p.argmax().item(),s.argmax().item()
            balance = state['remaining'][:hosts]
        else:
            pointer = int(a.sum())
            dead = state['dead'].item()
            assert dead in (0,1)
            status = 2 if dead else int(pointer==n)
            balance = state['balance']
    assert ((assignment>=-1)&(assignment<hosts)&(assignment==assignment.floor())).all()
    assert pointer==int((assignment>=0).sum()) and status in (0,1,2)
    assert ((balance>=0)&(balance<=16)&(balance==balance.floor())).all()
    return tuple(map(int,assignment.tolist())),int(pointer),('running','done','dead_end')[int(status)],tuple(map(tuple,balance.tolist()))


def check(run, args, model, group, batch):
    states = run(*args,trace=True)
    for tick,packed in enumerate(states):
        host = {key:t.cpu() for key,t in zip(run.state_keys,packed)}
        for i,item in enumerate(group['items'][:batch]):
            try:
                observed = decode({key:t[i] for key,t in host.items()},model,item,group['m'])
            except (ValueError, AssertionError, RuntimeError) as exc:
                return dict(case=item['name'],tick=tick,decode_error=type(exc).__name__+': '+str(exc))
            if observed!=item['gold'][tick]:
                return dict(case=item['name'],tick=tick,observed=observed,expected=item['gold'][tick])
    return None


def synchronize(device):
    if device=='cuda':
        torch.cuda.synchronize()


def gpu_metrics():
    cmd = ['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw',
           '--format=csv,noheader,nounits']
    return subprocess.check_output(cmd,text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--mode', choices=('eager','compile'),default='eager')
    parser.add_argument('--precision',choices=('float32','float64','float16'),default='float32')
    parser.add_argument('--suite',choices=('correctness','single','batch'),default='correctness')
    parser.add_argument('--batches',default='1,4,8')
    parser.add_argument('--shapes',default='')
    parser.add_argument('--policy',default='')
    parser.add_argument('--model',default='')
    parser.add_argument('--repeats',type=int,default=20)
    parser.add_argument('--seed',type=int,default=611240)
    parser.add_argument('--profile',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    opts = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    data = torch.load(HERE/'scenarios.pt',weights_only=True)
    dtype = getattr(torch,opts.precision)
    backend = 'inductor' if opts.mode=='compile' else None
    if backend:
        from torch._inductor import config
        config.compile_threads = 1
    jobs = []
    for model in data['models']:
        policy = model['policy']
        if opts.policy and policy!=opts.policy or opts.model and model['name']!=opts.model:
            continue
        for group in data['groups'][policy]:
            n,m = group['n'],group['m']
            if opts.shapes and f'{n}x{m}' not in opts.shapes.split(','):
                continue
            if model['family']!='synth' and max(n,m)>32:
                continue
            batches = [1] if opts.suite=='single' else [int(v) for v in opts.batches.split(',')]
            batches = [len(group['items'])] if opts.suite=='correctness' else batches
            for batch in batches:
                if batch<=len(group['items']) and (opts.suite!='batch' or batch>1):
                    jobs.append((model,group,batch))
    Random(opts.seed).shuffle(jobs)
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    with opts.output.open('x',buffering=1) as out:
        def log(**row):
            out.write(json.dumps(row)+'\n')


        log(event='environment', options=vars(opts)|{'output':str(opts.output)},torch=torch.__version__,
            cuda=torch.version.cuda,gpu=gpu_metrics() if opts.device=='cuda' else None)
        with torch.inference_mode():
            for model,group,batch in jobs:
                tag = dict(model=model['name'],policy=model['policy'],sha256=model['sha256'],
                           n=group['n'],m=group['m'],batch=batch,cases=[i['name'] for i in group['items'][:batch]])
                try:
                    if backend:
                        torch._dynamo.reset()
                    if opts.device=='cuda':
                        torch.cuda.empty_cache()
                    start = perf_counter_ns()
                    run,args = make_runner(model,group,batch,opts.device,dtype,backend)
                    synchronize(opts.device)
                    setup = perf_counter_ns()-start
                    start = perf_counter_ns()
                    failure = check(run,args,model,group,batch)
                    log(event='gate',**tag,failure=failure,setup_ns=setup,first_trace_ns=perf_counter_ns()-start)
                    if failure or opts.suite=='correctness':
                        continue
                    for _ in range(3):
                        result = run(*args)
                        synchronize(opts.device)
                    if opts.device=='cuda':
                        base_memory = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                    load = gpu_metrics() if opts.device=='cuda' else None
                    for rep in range(opts.repeats):
                        if opts.device=='cuda':
                            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        start = perf_counter_ns()
                        if opts.device=='cuda':
                            events[0].record()
                        result = run(*args)
                        if opts.device=='cuda':
                            events[1].record()
                        synchronize(opts.device)
                        resident = perf_counter_ns()-start
                        stream = events[0].elapsed_time(events[1])*1e6 if opts.device=='cuda' else None
                        start = perf_counter_ns()
                        fresh_args = run.prepare()
                        synchronize(opts.device)
                        upload = perf_counter_ns()-start
                        decoded_at = perf_counter_ns()
                        seen = run(*fresh_args)
                        synchronize(opts.device)
                        output_at = perf_counter_ns()
                        host = {key:t.cpu() for key,t in zip(run.state_keys,seen)}
                        decoded = [decode({k:v[i] for k,v in host.items()},model,item,group['m'])
                                   for i,item in enumerate(group['items'][:batch])]
                        end_to_end = perf_counter_ns()-start
                        assert all(x==item['gold'][-1] for x,item in zip(decoded,group['items']))
                        log(event='timing',**tag,rep=rep,resident_ns=resident,stream_ns=stream,
                            total_ns=end_to_end,peak_bytes=torch.cuda.max_memory_allocated() if opts.device=='cuda' else None,
                            gpu_before=load,upload_ns=upload,prepared_forward_ns=output_at-decoded_at,
                            readout_ns=perf_counter_ns()-output_at,
                            baseline_bytes=base_memory if opts.device=='cuda' else None)
                        del fresh_args,seen
                    if opts.profile:
                        activities = [torch.profiler.ProfilerActivity.CPU]
                        if opts.device=='cuda':
                            activities.append(torch.profiler.ProfilerActivity.CUDA)
                        with torch.profiler.profile(activities=activities,profile_memory=True,record_shapes=True) as profile:
                            run(*args)
                            synchronize(opts.device)
                        prefix = opts.output.stem+f"-{model['policy']}-{model['name']}-{group['n']}x{group['m']}-b{batch}"
                        profile.export_chrome_trace(str(opts.output.with_name(prefix+'.trace.json')))
                except (RuntimeError, AssertionError, NotImplementedError) as exc:
                    log(event='error',**tag,type=type(exc).__name__,message=str(exc))


if __name__=='__main__':
    main()
