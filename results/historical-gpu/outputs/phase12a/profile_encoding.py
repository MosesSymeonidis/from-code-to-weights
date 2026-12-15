"""Instrument source-level components of the Phase 12 raw weighted adapter."""
from array import array
import argparse
import cProfile
import gzip
import json
from pathlib import Path
from time import perf_counter_ns as clock
import tracemalloc

import numpy as np
import torch

from encoding_variants import Adapter, VARIANTS
from controlled import encode as original
from run_controlled import fast_pack
from conventional import pack_c

HERE = Path(__file__).resolve().parent


def split_encode(item):
    n,m = len(item['order']),len(item['capacities'])
    start = clock()
    cost = array('f',[0])*(2*m*n*n)
    known = array('f',[0])*len(cost)
    allocated = clock()
    for i,j,h,v in item['costs']:
        first = 2*((h*n+i)*n+j)
        second = 2*((h*n+j)*n+i)+1
        cost[first] = cost[second] = v
        known[first] = known[second] = 1
    scattered = clock()
    def flat(rows):
        return array('f',(value for row in rows for value in row))
    inputs = flat(item['graph']),flat(item['demand']),flat(item['eligible']),cost,known,array('f',[item['penalty']])
    raw = clock()
    prior = array('f',(j<i for i in range(m) for j in range(m)))
    address = array('f',(i==j for i in range(n) for j in range(n)))
    structures = clock()
    state = array('f',[0])*(n*m),flat(item['capacities']),array('f',[0])
    return inputs+(prior,address)+state,dict(dense_allocation_ns=allocated-start,python_coo_scatter_ns=scattered-allocated,
        other_raw_fields_ns=raw-scattered,structural_prior_address_ns=structures-raw,initial_state_ns=clock()-structures)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    opts = parser.parse_args()
    torch.set_num_threads(1)
    with gzip.open(HERE/'inputs.json.gz','rt') as stream:
        data = json.load(stream)
    items = data['audit']
    models = [x for x in data['models'] if x['name']=='C-range-1']
    with opts.output.open('x',buffering=1) as out:
        def log(**row):
            out.write(json.dumps(row)+'\n')
        log(event='environment',device=opts.device,numpy=np.__version__)
        for rep in range(20):
            counter = {}
            for item in items:
                values,times = split_encode(item)
                reference = original(item)
                assert list(values)==[a for a,_ in reference[0]+reference[1]]
                for name,dt in times.items():
                    counter[name] = counter.get(name,0)+dt
            log(event='component',rep=rep,**counter)
        p = cProfile.Profile()
        p.enable()
        for item in items:
            original(item)
        p.disable()
        p.dump_stats(str(opts.output.with_suffix('.pstats')))
        for rec in data['models']:
            group = data['groups'][rec['policy']+'-32']
            for variant in ('original','optimized'):
                adapter = Adapter(rec,VARIANTS[variant],opts.device)
                adapter(group)
                tracemalloc.start()
                result,stages = adapter(group)
                _,peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                log(event='host_allocation',model=rec['name'],policy=rec['policy'],variant=variant,peak_bytes=peak)
                del result
        for label,pack in (('original',pack_c),('optimized',fast_pack)):
            for rep in range(20):
                t = clock()
                args = [pack('4c',i) for i in items]
                log(event='c_pack',variant=label,rep=rep,packing_ns=clock()-t)
                del args


if __name__=='__main__':
    main()
