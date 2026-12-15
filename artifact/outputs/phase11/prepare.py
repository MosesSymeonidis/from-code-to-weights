"""Export frozen operations, coefficients and synthetic scenarios for the T4 runner."""
from hashlib import sha256
from pathlib import Path
import inspect
import json
import sys
import textwrap

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'src'), str(HERE.parent/'phase10b')]
from run import MODELS, encode_for, encode_mlp, sample, oracle
from circuit import encode
from bp_wsp.wsp.circuits import Attention
from bp_wsp.wsp.model import LoopedPlacement
from bp_wsp.wsp.capacity import CapacityPlacement
from bp_wsp.wsp.interference import InterferencePlacement
from bp_wsp.wsp.mlp import PlacementMLP
import optimize


def export_methods():
    """Translate tensor operations mechanically and keep generation auditable."""
    def source(fn, name=None):
        code = textwrap.dedent(inspect.getsource(fn))
        return code.replace('def '+fn.__name__+'(', 'def '+(name or fn.__name__)+'(', 1)

    def methods(cls, names):
        return '\n'.join(source(getattr(cls, name)) for name in names)

    attention = 'class Conflict:\n' + textwrap.indent(methods(LoopedPlacement,
        ('eligibility','debit','select','forward')), '    ')
    capacity = 'class Capacity(Conflict):\n' + textwrap.indent(methods(CapacityPlacement,
        ('resource_block','eligibility','debit')), '    ')
    weighted = 'class Weighted(Capacity):\n' + textwrap.indent(methods(InterferencePlacement,
        ('choose','select')), '    ')
    mlp = 'class MLP:\n' + textwrap.indent(methods(PlacementMLP,
        ('gate','positive','reduce','winner','forward')), '    ')
    attention_code = source(Attention.__call__).replace(
        'return affine(source,self.value)[scores.argmax(axis=1)]',
        'return affine(source,self.value).index_select(0, scores.argmax(dim=1))')
    synth_file = HERE.parent/'phase10b/replication/weighted_assisted_architecture.py'
    tree = synth_file.read_text().split('    def step(',1)[1].split('    def run(',1)[0]
    synth = textwrap.dedent('    def step('+tree)
    synth = synth.replace('x.graph[i]', 'row(x.graph, i)').replace('x.demand[i]', 'row(x.demand, i)')
    synth = synth.replace('x.known[:, i]', 'x.known.index_select(1,i).squeeze(1)')
    synth = synth.replace('x.cost[:, i]', 'x.cost.index_select(1,i).squeeze(1)')
    synth = synth.replace('x.eligible[i]', 'row(x.eligible,i)')
    synth = synth.replace('np.eye(len(a))[i, :, None]', 'row(x.address,i)[:,None]')
    synth = synth.split('    return next_state, dict')[0]+'    return next_state\n'
    pruned = source(optimize.PrunedPrefix.step, 'pruned').replace('x.graph[i]', 'row(x.graph,i)')
    pruned = pruned.replace('x.address[i,:,None]', 'row(x.address,i)[:,None]').replace(',{}','')
    code = '\n\n'.join([attention,capacity,weighted,mlp,
        'class HardAttention:\n'+textwrap.indent(attention_code,'    '), synth, pruned])
    code = code.replace("np.zeros(1,dtype=s.pointer.dtype)", "s.pointer[:1]*0")
    code = code.replace('return replace(s,workloads=new_w,hosts=self.debit(h,choice,flags[:,0],demand),control=new_c)',
                        'return new_w,e,self.debit(h,choice,flags[:,0],demand),new_c')
    code = code.replace('return replace(s,assignment=assignment,remaining=remaining,pointer=pointer,status=status,diagnostics=diagnostics)',
                        'return s.graph,s.demand,remaining,s.allowed,s.costs,s.penalty,s.last,pointer,assignment,status,diagnostics')
    code = code.replace('.copy()', '.clone()').replace('np.full(BOUND,zero,dtype=s.assignment.dtype)',
                                                       'zero.expand(BOUND)')
    (HERE/'equations.py').write_text('from tensor_ops import *\n\n'+code+'\n')


def model_record(policy, family, name, label, path=None):
    if path is not None:
        raw = path.read_bytes()
        checkpoint = json.loads(raw)
        return dict(policy=policy, family=family, name=name, label=label,
                    arch=(json.loads((path.parent/'config.json').read_text())['architecture'] if path.name.startswith('candidate-') else checkpoint.get('architecture','pruned')), weights=checkpoint['weights'],
                    sha256=sha256(raw).hexdigest(), source=str(path.relative_to(ROOT)))
    ref = MODELS[policy]() if family=='attention' else PlacementMLP(policy)
    def extract(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Attention):
            return dict(query=value.query.tolist(), key=value.key.tolist(), value=value.value.tolist())
        if isinstance(value, dict):
            return {k:extract(v) for k,v in value.items()}
        return value
    return dict(policy=policy, family=family, name=name, label=label, arch=policy,
                sha256=ref.circuits.digest(), source=type(ref).__name__,
                weights={k:extract(v) for k,v in vars(ref).items() if k not in ('circuits','arch')})


def model_matrix():
    phase10, phase10b = HERE.parent/'phase10', HERE.parent/'phase10b'
    models = [model_record(p,f,f,f) for p in MODELS for f in ('attention','mlp')]
    for policy, arms in zip(MODELS, (('F3','S2','S3'),('B1','B2','B3'),('C1','C2','C3'))):
        for index, arm in enumerate(arms, 1):
            folder = phase10b/'replication'/f'{arm}-1'
            selected = json.loads((folder/'selected.json').read_text())['candidate']
            models.append(model_record(policy,'synth',f'{arm}-1',f'S{index}',
                                       folder/f'candidate-{selected}.json'))
    for policy, name, checkpoint in (
        ('4a','A-S3v2-3',phase10/'checkpoints/A-S3v2-3.json'),
        ('4a','pruned-A',phase10b/'pruned_A_checkpoint.json'),
        ('4b','B-S2-1',phase10/'checkpoints/B-S2-1.json'),
        ('4c','C-range-1',phase10/'checkpoints/C-range-1.range.json'),
        ('4c','C-S2-1',phase10/'checkpoints/C-S2-1.json')):
        models.append(model_record(policy,'synth',name,'control',checkpoint))
    return models


def tensorize(record):
    return {k:torch.tensor(np.array(v,copy=True),dtype=torch.float32) for k,v in vars(record).items()}


def case_record(case,seed,kind):
    policy = case.policy
    n,m = len(case.order),len(case.problem.capacities)
    p = case.problem
    x,state = encode(case)
    inputs = tensorize(x)
    inputs['address'] = torch.eye(n)
    item = dict(name=case.name, seed=seed, kind=kind, order=case.order, penalty=case.penalty,
                graph=p.conflicts, demand=p.demands, capacities=p.capacities, eligible=p.eligible,
                costs=[[*k,int(v.value)] for k,v in (p.interference or {}).items()],
                gold=oracle(case), synth=(inputs,tensorize(state)))
    if n<=32 and m<=32:
        item['attention'] = tensorize(encode_for(policy,p,case.order,case.penalty,np.float32))
        item['mlp'] = tensorize(encode_mlp(p,case.order,case.penalty,policy,np.float32))
    return item


def bundle(shapes, count):
    groups = {}
    for policy in MODELS:
        groups[policy] = []
        for n,m in shapes:
            items = []
            kinds = ('low-pressure','equal','impossible','missing','dense','greedy','sparse','boundary','barrier')
            for i in range(count if max(n,m)<=32 else min(2,count)):
                seed = 60110000+n*100000+m*1000+i
                kind = kinds[i%len(kinds)]
                case = sample(policy,n,m,seed,kind)
                item = case_record(case,seed,kind)
                items.append(item)
            groups[policy].append(dict(n=n,m=m,items=items))
    return dict(models=model_matrix(),groups=groups)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--shapes', default='4x4,8x8,16x16,32x32,8x32,32x8,64x64')
    args = parser.parse_args()
    export_methods()
    data = bundle([tuple(map(int,s.split('x'))) for s in args.shapes.split(',')],args.count)
    torch.save(data,HERE/'scenarios.pt')
    (HERE/'checkpoints.json').write_text(json.dumps(data['models'],indent=2)+'\n')
