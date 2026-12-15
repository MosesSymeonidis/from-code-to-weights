"""Instrument selected numerical kernels on a single recurrent tick."""
from collections import Counter
from contextlib import ExitStack
import cProfile
from functools import wraps
import json
from math import prod
import pstats
from unittest.mock import patch

import numpy as np

from run import OUT, PRIMARY, constructors, encode, encode_for, encode_mlp, fixture, write_csv
from bp_wsp.evaluation import HASHES
from bp_wsp.wsp import capacity, circuits, interference, model
from optimize import counts


def inventory():
    rows = {}
    for policy in PRIMARY:
        for kind,constructor in constructors(policy,all_selected=True).items():
            if kind in ('native','compiled'):
                continue
            network = constructor()
            manual = kind in ('attention','mlp')
            weights = network.circuits.weights if manual else network.weights
            if kind=='attention':
                assert network.circuits.digest()==HASHES[policy]
            rows[f'{policy}/{kind}'] = dict(architecture=(kind if manual else network.arch),
                       arrays={k:list(v.shape) for k,v in weights.items()},
                       stored=sum(v.size for v in weights.values()),
                       nonzero=sum(np.count_nonzero(v) for v in weights.values()),
                       read_only=all(not v.flags.writeable for v in weights.values()))
    (OUT/'matrix_inventory.json').write_text(json.dumps(rows,indent=2))


def profile():
    rows = []
    for policy in PRIMARY:
        for n,m in ((4,4),(8,32),(32,8),(32,32)):
            c = fixture(policy,n,m,338911,'equal')
            for kind,constructor in constructors(policy).items():
                if kind in ('native','compiled'):
                    continue
                network = constructor()
                if kind=='attention':
                    state = encode_for(policy,c.problem,c.order,c.penalty,np.float64)
                    step=lambda: network.forward(state)
                elif kind=='mlp':
                    state = encode_mlp(c.problem,c.order,c.penalty,policy,np.float64)
                    step=lambda: network.forward(state)
                else:
                    inputs,state = encode(c)
                    step=lambda: network.step(inputs,state,c.order[0])
                op = Counter()
                def affine(x,w):
                    op['affine_calls'] += 1
                    op['affine_macs'] += prod(x.shape[:-1])*(w.shape[0]-1)*w.shape[1]
                    op['affine_bias_adds'] += prod(x.shape[:-1])*w.shape[1]
                    return orig_affine(x,w)

                def attention(self,q,s):
                    width=self.query.shape[-1]
                    op['dot_attention_macs'] += len(q)*len(s)*width
                    op['hard_argmax_comparisons'] += len(q)*(len(s)-1)
                    return orig_attention(self,q,s)

                def reduction(x,axis):
                    op['explicit_reduction_terms'] += x.size
                    if kind=='mlp':
                        op['mlp_reduction_macs'] += x.size
                    return original_reduce(x,axis)

                def operation(name):
                    function=getattr(np,name)
                    @wraps(function)
                    def wrapper(*args,**kwargs):
                        value=function(*args,**kwargs)
                        op[f'{name}_array_calls'] += 1
                        op[f'{name}_returned_cells'] += value.size
                        return value
                    return wrapper

                orig_affine=circuits.affine
                orig_attention=circuits.Attention.__call__
                original_reduce=getattr(network,'reduce',None)
                with ExitStack() as stack:
                    for module in (circuits, model, capacity, interference):
                        if hasattr(module,'affine'):
                            stack.enter_context(patch.object(module,'affine',affine))
                    stack.enter_context(patch.object(circuits.Attention,'__call__',attention))
                    for name in ('maximum','stack','column_stack','concatenate','eye'):
                        stack.enter_context(patch.object(np,name,operation(name)))
                    if kind=='mlp':
                        stack.enter_context(patch.object(network,'reduce',reduction))
                    step()
                if kind=='attention' and policy=='4c':
                    op['weighted_sum_attention_macs']=6*m*n*n
                if kind in ('repaired','synthesized'):
                    if network.arch.startswith('prefix'):
                        mul,adds,activ = counts(n,m,False)
                    else:
                        prefix_mul,prefix_add,activ=counts(n,m,False)
                        mul=prefix_mul+3*m
                        adds=prefix_add+2*m*m+2*m
                        activ+=m*m
                    op.update(scalar_multiply=mul,scalar_add_subtract=adds,scalar_relu=activ)
                    op['explicit_reduction_sites'] = 8 if network.arch.startswith('prefix') else 9
                profiler = cProfile.Profile()
                profiler.enable()
                for _ in range(20):
                    step()
                profiler.disable()
                stat = pstats.Stats(profiler)
                rows.append(dict(policy=policy,n=n,m=m,engine=kind,**op,
                    profiling_calls_per_tick=stat.total_calls/20,
                    profiling_primitive_calls_per_tick=stat.prim_calls/20))
    write_csv(OUT/'operation_profile.csv',rows)

if __name__=='__main__':
    inventory()
    profile()
