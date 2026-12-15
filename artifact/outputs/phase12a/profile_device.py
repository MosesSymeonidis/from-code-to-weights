"""CUDA-event split of the O7 COO upload and dense-register construction."""
import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import torch

from encoding_variants import vectorized,Adapter

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with gzip.open(HERE/'inputs.json.gz','rt') as stream:
        data = json.load(stream)
    record = next(m for m in data['models'] if m['name']=='C-range-1')
    items = data['audit']
    base = Adapter(record,(),device='cuda')(items)[0]
    axis = {k:t for k,t in zip(base[2],base[0])}
    with args.output.open('x',buffering=1) as out,torch.inference_mode():
        out.write(json.dumps(dict(event='environment',device=torch.cuda.get_device_name(0)))+'\n')
        for rep in range(23):
            _,coords = vectorized(record,items,gpu_scatter=True)
            raw = np.stack(coords)
            start,uploaded,finished = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            torch.cuda.synchronize()
            start.record()
            wall = clock()
            bid,i,j,h,v = torch.as_tensor(raw,device='cuda',dtype=torch.long)
            uploaded.record()
            cost = torch.zeros_like(axis['cost'])
            known = torch.zeros_like(axis['known'])
            cost[bid,h,i,j,0] = cost[bid,h,j,i,1] = v.float()
            known[bid,h,i,j,0] = known[bid,h,j,i,1] = 1
            finished.record()
            torch.cuda.synchronize()
            elapsed = clock()-wall
            assert torch.equal(cost,axis['cost']) and torch.equal(known,axis['known'])
            if rep>=3:
                out.write(json.dumps(dict(event='component',rep=rep-3,
                    o7_coordinate_upload_event_ns=round(start.elapsed_time(uploaded)*1e6),
                    o7_device_construction_event_ns=round(uploaded.elapsed_time(finished)*1e6),
                    o7_probe_wall_ns=elapsed))+'\n')


if __name__=='__main__':
    main()
