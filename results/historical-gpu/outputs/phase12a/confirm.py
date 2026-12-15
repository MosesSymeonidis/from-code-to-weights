"""Focused paired confirmation using the existing Phase 12A timers and engines."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import median

import torch

from run_controlled import C, CPU, GPU, HERE, measure, ok

SEEDS = (12610100, 12620200, 12630300)
KINDS = ('low-pressure','equal','impossible','missing','dense','greedy','sparse','boundary')


def plan():
    groups = {}
    for n in (16,32):
        groups['4a',n,'prepared'] = (('pruned-A',), (64,120,128,256,512))
        groups['4a',n,'end_to_end'] = (('pruned-A',), (120,128,256,512))
        groups['4b',n,'prepared'] = (('B-S2-1',), (128,256,512))
        groups['4c',n,'prepared'] = (('C-range-1','C1-3','C3-1'),
                                    (128,256,512) if n==16 else (64,120,128,256,512))
    return groups


def export():
    from export import case

    groups = {}
    for policy,n,_ in plan():
        groups[f'{policy}-{n}'] = {
            str(seed):[case(policy,n,n,seed+i,kind) for i,kind in enumerate(KINDS)]
            for seed in SEEDS}
    with gzip.open(HERE/'confirmation_inputs.json.gz','xt') as stream:
        json.dump(groups,stream,separators=(',',':'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_c(cpus, items, rng):
    packs = defaultdict(list)
    for _ in range(7):
        for cpu in rng.sample(cpus,len(cpus)):
            args, stats = cpu.prepare(items)
            packs[cpu.variant].append(stats['packing_ns'])
            del args
    variant = min(packs,key=lambda v:median(packs[v]))
    return next(c for c in cpus if c.variant==variant),dict(packs)


def run(source, output, repeats):
    from torch._inductor import config

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    config.compile_threads = 1
    config.triton.cudagraphs = False
    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.accumulated_cache_size_limit = 512
    payload = HERE/'inputs.json.gz'
    cohort = HERE/'confirmation_inputs.json.gz'
    with gzip.open(payload,'rt') as stream:
        models = {r['name']:r for r in json.load(stream)['models']}
    with gzip.open(cohort,'rt') as stream:
        groups = json.load(stream)
    c = C(source,output.with_suffix('.so').resolve())
    rng = Random(12671)
    with output.open('x',buffering=1) as stream, torch.inference_mode():
        def log(event, **row):
            stream.write(json.dumps(dict(event=event,**row),separators=(',',':'))+'\n')
        log('environment',payload=digest(payload),cohort=digest(cohort),
            gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
            seed_repeats=repeats,seeds=SEEDS,models={r['name']:r['sha256'] for r in models.values()
                if r['family']=='synth'})
        for (policy,n,mode),(names,batches) in plan().items():
            for batch in batches:
                gpus = [GPU(models[name],'optimized',0,'cuda',True) for name in names]
                cpus = [CPU(c,policy,'c',v) for v in ('original','optimized')]
                for seed in rng.sample(SEEDS,len(SEEDS)):
                    distinct = groups[f'{policy}-{n}'][str(seed)]
                    items = (distinct*((batch+7)//8))[:batch]
                    tag = dict(policy=policy,n=n,batch=batch,mode=mode,seed=seed)
                    cpu, packs = choose_c(cpus,items,rng)
                    log('selection',**tag,c_variant=cpu.variant,samples_ns=packs)
                    ready = {}
                    for engine in [*cpus,*gpus]:
                        args = engine.prepare(items)[0] if mode=='prepared' else None
                        if engine in gpus or engine is cpu:
                            ready[engine] = args
                        found,_ = measure(engine,items,mode,args,validate=True)
                        assert ok(found,items,False),(tag,engine.name,engine.variant)
                        log('parity',**tag,model=engine.name,variant=engine.variant,passed=True)
                        if engine in ready:
                            for _ in range(2):
                                if args is not None and engine is cpu:
                                    cpu.reset(items,args)
                                measure(engine,items,mode,args)
                    for rep in range(repeats):
                        stats = {}
                        order = rng.sample(list(ready),len(ready))
                        for engine in order:
                            args = ready[engine]
                            if args is not None and engine is cpu:
                                cpu.reset(items,args)
                            _, stats[engine.name] = measure(engine,items,mode,args)
                        log('pair',**tag,rep=rep,c_variant=cpu.variant,order=[e.name for e in order],
                            stats=stats)
                del gpus
                torch.cuda.empty_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--repeats-per-seed',type=int,default=10)
    args = parser.parse_args()
    if args.export:
        export()
    else:
        run(args.source,args.output,args.repeats_per_seed)
