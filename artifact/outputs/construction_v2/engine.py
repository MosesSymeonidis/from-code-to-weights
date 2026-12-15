"""Tool-free construction rounds and trusted NumPy evaluation of inert circuit graphs."""
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from time import monotonic

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = ('PA','PM','S1','S2','S3')
POLICIES = ('4a','4b','4c')
MODEL = 'gpt-6.2-sol'
ROUND_SECONDS = 130
INPUT_LIMIT = 425000
OUTPUT_LIMIT = 12000
STATES = ('A','R','Q','run','done','dead')
CLIENT = Path(shutil.which('codex')).resolve()
NODE_ROOT = CLIENT.parents[5]
SPEC = """Build an explicit fixed-weight recurrent neural circuit for the given policy. Domain: 1..32 workloads/hosts; integer demands and capacities up to 16; directed costs 0..7, penalty 0..16; deterministic, zero-based host priority. No training or procedural solver. Program the graph gates and coefficients yourself.
All static tensors have natural dimensions n,m except PM uses padded n=m=32 with inactive slots. Workloads are presented already in processing order. Inputs: G[n,n] binary conflicts; D[n,2] demands; E[n,m] binary eligibility; C[n,n,m] directed costs, absent entries zero; K[n,n,m] binary cost-known; pen scalar; VN[n], VH[m] binary active workload and host flags; P[m,m] static priority geometry P[h,k]=1 iff k<h; Shift[n,n] forward clock routing Shift[i+1,i]=1; Last[n] one-hot last valid workload. State: A[n,m] binary assignments in processing order; R[m,2] remaining capacities; Q[n] one-hot processing cursor; run,done,dead scalar one-hot flags. Initialize A=0, R=capacity, Q[0]=1, run=1. On success commit assignment, debit for B/C, advance Q via Shift, mark done after last. On no legal host mark dead and preserve A,R,Q. Terminal ticks must preserve all six state tensors exactly. A ignores capacity, costs and E. B also requires sufficient CPU and memory. C also requires E and known costs in both directions for every current resident. C score is the sum of both directions over residents, or pen for an empty host. A/B choose first legal; C minimizes (score,host). VH always masks padded hosts.
Output one JSON object, no prose. Format {"params":{"w":[],"v":[2]},"nodes":[["name","op",...]],"out":{"A":"node","R":"node","Q":"node","run":"node","done":"node","dead":"node"},"bank":{"w":1,"v":[1,-1]}}. Names are case-sensitive and can refer only to previous nodes, input names or parameters. params values are exact shapes (scalar []); bank must contain only those keys with finite numeric literals. Architecture-only round omits bank. For a numerical-only answer return {"bank":{...}}.
Operations (list syntax after node name): ["add",x,y], ["sub",x,y], ["scale",x,scalarParam], ["relu",x], ["sum",x,axis], ["swap",x,axis1,axis2], ["axis",x,axis] inserts a singleton (np.expand_dims), ["matmul",x,y], ["contract","explicit einsum indices e.g. ij,j->i",x,y] and unary equivalent (static linear routing permitted if one operand is a bank parameter or static geometry; dynamic bilinear contract is prohibited outside PA attention). NumPy broadcasting. S2 optionally supports ["positive",x,one] = relu(x)-relu(x-one) for nonnegative bounded integers; ["gate",x,b,M] = x-relu(x-M*b) for 0<=x<=M, binary b. In PA only, ["hard_attention",q,k,v] and ["sum_attention",q,k,v] use q @ k.T with first argmax-then-gather or unnormalized score @ v, respectively; all last two axes are matrix axes. For other methods use fixed geometry or affine/ReLU to gate dynamic quantities. Inline numeric values are allowed for axes only. Declare all numerical coefficients (including gate bounds) in params and bank. Use routing inputs rather than huge literal banks. Keep at most 220 nodes and 4096 stored coefficients. Keep the complete answer below 6000 output tokens per round.
Development cases use n,m, order, demand, capacities, penalty, eligibility and graph. Compact format uses 'graph' and 'eligible' as row-major bit strings, and 'costs' as row-major n*n*m characters, with '-' absent. Workload labels in development inputs are original labels. The encoder reorders by order. Empty costs string outside C. The final holdout and stress cases are private."""
ARITY = dict(add=2,sub=2,scale=2,relu=1,sum=2,swap=3,axis=2,matmul=2,positive=2,gate=3,
             hard_attention=3,sum_attention=3)
AXES = {'sum':1,'swap':2,'axis':1}


def load_cases(split, p):
    with gzip.open(HERE/f'{split}_{p}.jsonl.gz','rt') as src:
        return list(map(json.loads, src))


def compact(row):
    n,m = len(row['order']),len(row['capacities'])
    costs = bytearray(b'-'*(n*n*m)) if row['policy']=='4c' else bytearray()
    for i,j,h,v in row['costs']:
        costs[(i*n+j)*m+h] = 48+v
    bits = lambda matrix: ''.join('1' if b else '0' for line in matrix for b in line)
    return {**{k:row[k] for k in ('order','demand','capacities','penalty')},'id':row['id'][:12],'n':n,'m':m,
            'graph':bits(row['graph']),'eligible':bits(row['eligible']),'costs':costs.decode()}


def reference_text():
    parts=[]
    for file in ('verification','capacity_verification','interference_verification'):
        text=(ROOT/f'src/bp_wsp/wsp/{file}.py').read_text()
        node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='reference_step')
        parts.append(file+'\n'+ast.get_source_segment(text,node))
    return '\n\n'.join(parts)


def call(prompt, directory, name, timeout=ROUND_SECONDS):
    start=monotonic()
    with tempfile.TemporaryDirectory(prefix='pilot-isolated-') as box:
        cmd=['bwrap','--unshare-user','--unshare-pid','--die-with-parent']
        for path in ('/usr','/lib','/lib64','/etc'):
            cmd+=['--ro-bind',path,path]
        cmd+=['--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/pilot','--dir','/pilot/.codex',
              '--ro-bind',str(Path.home()/'.codex/auth.json'),'/pilot/.codex/auth.json','--ro-bind',str(NODE_ROOT),'/agent',
              '--bind',box,'/trial','--chdir','/trial','--setenv','HOME','/pilot','--setenv','CODEX_HOME','/pilot/.codex',
              '--setenv','PATH','/agent/bin:/usr/bin:/bin','--symlink','usr/bin','/bin','/agent/bin/codex',
              '-a','never','exec','--skip-git-repo-check','--ignore-user-config','--ephemeral','--sandbox','read-only',
              '--disable','shell_tool','--disable','unified_exec','--disable','shell_snapshot',
              '--json','--cd','/trial','-m',MODEL,'-c','model_reasoning_effort="low"','-']
        (directory/f'{name}_prompt.txt').write_text(prompt)
        try:
            proc=subprocess.run(cmd,input=prompt,text=True,capture_output=True,timeout=timeout)
            stdout,stderr,exit_code=proc.stdout,proc.stderr,proc.returncode
        except subprocess.TimeoutExpired as err:
            stdout=(err.stdout or b'').decode(errors='replace')
            stderr=(err.stderr or b'').decode(errors='replace')
            exit_code=124
    (directory/f'{name}_events.jsonl').write_text(stdout)
    (directory/f'{name}_stderr.txt').write_text(stderr)
    events=[]
    for line in stdout.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    usage=next((e['usage'] for e in reversed(events) if e['type']=='turn.completed'),{})
    replies=[e['item']['text'] for e in events if e['type']=='item.completed' and e['item']['type']=='agent_message']
    reply=replies[-1] if replies else ''
    info=dict(stage=name,elapsed_s=round(monotonic()-start,3),exit_code=exit_code,usage=usage,
              thread_id=next((e.get('thread_id') for e in events if e['type']=='thread.started'),None))
    return reply,info


def parse(text):
    decoder=json.JSONDecoder()
    for found in re.finditer(r'\{',text):
        try:
            data,_=decoder.raw_decode(text[found.start():])
        except ValueError:
            continue
        if isinstance(data,dict) and ('nodes' in data or 'bank' in data):
            return data
    raise ValueError('no candidate JSON')


def prepare_graph(candidate,method):
    params=candidate['params']
    nodes=candidate['nodes']
    out=candidate['out']
    if set(out)!=set(STATES) or len(nodes)>220 or not isinstance(params,dict):
        raise ValueError('invalid output contract or graph size')
    bank={}
    for key,shape in params.items():
        value=np.asarray(candidate['bank'][key],dtype=np.float64)
        if type(shape)!=list or list(value.shape)!=shape or not np.isfinite(value).all() or np.max(np.abs(value),initial=0)>1e6:
            raise ValueError('invalid coefficient shape, finiteness or bound')
        bank[key]=value
    if set(bank)!=set(candidate['bank']) or sum(x.size for x in bank.values())>4096:
        raise ValueError('invalid coefficient count')
    available=set(STATES)|{'G','D','E','C','K','pen','VN','VH','P','Shift','Last'}
    if available & bank.keys():
        raise ValueError('coefficient shadows input')
    # Only immutable geometry or bank parameters can be an operand in a bilinear contraction.
    fixed=set(bank)|{'P','Shift','Last','VN','VH','pen','G','D','E','C','K'}
    available.update(bank)
    deps={}
    for node in nodes:
        name,op,*args=node
        if name in available or (op not in ARITY and op!='contract'):
            raise ValueError('duplicate name or illegal operation')
        if op.endswith('_attention') and method!='PA' or op in ('positive','gate') and method!='S2':
            raise ValueError('operation outside methodology')
        if op=='contract':
            if len(args) not in (2,3) or not isinstance(args[0],str) or len(args[0].split('->')[-1])>3:
                raise ValueError('invalid contraction arity or output rank')
            refs=args[1:]
        else:
            axes=AXES.get(op,0)
            if len(args)!=ARITY[op] or any(type(x)!=int or abs(x)>5 for x in args[len(args)-axes:]):
                raise ValueError('invalid operation arity or axes')
            refs=args[:len(args)-axes]
        if any(not isinstance(x,str) for x in refs):
            raise ValueError('operands must be named')
        if not set(refs)<=available:
            raise ValueError('unknown graph dependency')
        if op=='scale' and (len(args)!=2 or args[1] not in bank or bank[args[1]].ndim):
            raise ValueError('scale requires a bank scalar')
        if op in ('positive','gate'):
            if args[-1] not in bank or bank[args[-1]].ndim:
                raise ValueError('template bound must be a bank scalar')
        if op=='contract' and (not re.fullmatch(r'[a-z,]+->[a-z]*',args[0]) or len(refs) not in (1,2)):
            raise ValueError('invalid contraction notation')
        if op in ('matmul','contract') and len(refs)>1 and not set(refs)&fixed:
            # Static per-problem policy tensors are allowed as fixed routing coefficients.
            raise ValueError('dynamic bilinear operation')
        if set(refs)<=fixed:
            fixed.add(name)
        deps[name]=(op,refs)
        available.add(name)
    visited=set()
    pending=list(out.values())
    while pending:
        name=pending.pop()
        if name in visited:
            continue
        visited.add(name)
        if name not in available:
            raise ValueError('undefined output')
        pending.extend(deps.get(name,(None,()))[1])
    used={deps[k][0] for k in visited if k in deps}
    if method=='PA' and not used&{'hard_attention','sum_attention'}:
        raise ValueError('no executed attention')
    if method in ('S1','S2','S3'):
        selector=candidate.get('selector')
        if selector not in visited or selector not in deps:
            raise ValueError('selector must name a graph node contributing to outputs')
        if method=='S3':
            pending=[selector]
            upstream=set()
            while pending:
                name=pending.pop()
                if name in upstream:
                    continue
                upstream.add(name)
                pending.extend(deps.get(name,(None,()))[1])
            if candidate.get('selection_family')=='prefix' and 'P' not in upstream:
                raise ValueError('prefix selector must depend on prefix routing geometry P')
            mask=candidate.get('legal_mask')
            if candidate.get('selection_family')=='masked' and (mask not in upstream or mask not in deps):
                raise ValueError('masked selector must depend on a declared computed legal_mask')
    return bank


def inputs(row, method):
    order=np.asarray(row['order'])
    n,m=len(order),len(row['capacities'])
    nn,mm=(32,32) if method=='PM' else (n,m)
    case=dict(G=np.zeros((nn,nn)),D=np.zeros((nn,2)),E=np.zeros((nn,mm)),C=np.zeros((nn,nn,mm)),
              K=np.zeros((nn,nn,mm)),pen=np.asarray(row['penalty'],float),VN=np.zeros(nn),VH=np.zeros(mm),
              P=np.tril(np.ones((mm,mm)),-1),Shift=np.eye(nn,k=-1),Last=np.eye(nn)[n-1])
    case['G'][:n,:n]=np.asarray(row['graph'])[np.ix_(order,order)]
    case['D'][:n]=np.asarray(row['demand'])[order]
    case['E'][:n,:m]=np.asarray(row['eligible'])[order]
    case['VN'][:n]=1;case['VH'][:m]=1
    rank=np.argsort(order)
    for i,j,h,v in row['costs']:
        case['C'][rank[i],rank[j],h]=v
        case['K'][rank[i],rank[j],h]=1
    cap=np.zeros((mm,2));cap[:m]=row['capacities']
    state=dict(A=np.zeros((nn,mm)),R=cap,Q=np.eye(nn)[0],run=np.asarray(1.),done=np.asarray(0.),dead=np.asarray(0.))
    return case,state


def operations():
    r=lambda x:np.maximum(x,np.asarray(0,dtype=np.asarray(x).dtype))
    return dict(add=np.add,sub=np.subtract,scale=np.multiply,relu=r,sum=np.sum,swap=np.swapaxes,
                axis=np.expand_dims,matmul=np.matmul,contract=np.einsum,
                positive=lambda x,c:r(x)-r(x-c),gate=lambda x,b,M:x-r(x-M*b),
                hard_attention=lambda q,k,v:v[np.argmax(q@k.T,axis=-1)],
                sum_attention=lambda q,k,v:(q@k.T)@v)


def reference(row, i, gold, held):
    if not gold['run']:
        return gold
    p=row['policy']
    residents=[np.flatnonzero(gold['A'][:,h]) for h in range(len(row['capacities']))]
    legal=[]
    for h, peers in enumerate(residents):
        if held['G'][i,peers].any() or p!='4a' and (held['D'][i]>gold['R'][h]).any():
            continue
        score=0
        if p=='4c':
            if not held['E'][i,h] or not held['K'][i,peers,h].all() or not held['K'][peers,i,h].all():
                continue
            score=held['C'][i,peers,h].sum()+held['C'][peers,i,h].sum() if len(peers) else held['pen']
        legal.append((score,h))
    nxt={k:v.copy() for k,v in gold.items()}
    if not legal:
        nxt['run'][...]=0;nxt['dead'][...]=1
        return nxt
    _,h=min(legal)
    nxt['A'][i,h]=1
    if p!='4a':
        nxt['R'][h]-=held['D'][i]
    nxt['Q']=held['Shift']@nxt['Q']
    if held['Last'][i]:
        nxt['Q'][...]=0;nxt['run'][...]=0;nxt['done'][...]=1
    return nxt


def execute_graph(candidate, static, state, bank, dtype):
    values={**static,**state,**bank}
    ops=operations()
    for name,op,*args in candidate['nodes']:
        resolved=[values[a] if isinstance(a,str) and not (op=='contract' and j==0) else a for j,a in enumerate(args)]
        if op in ('add','sub','scale'):
            if np.prod(np.broadcast_shapes(*[np.shape(v) for v in resolved]),dtype=object)>300000:
                raise ValueError('oversized broadcast')
        value=ops[op](*resolved)
        if np.size(value)>300000 or not np.isfinite(value).all():
            raise ValueError('invalid intermediate tensor')
        if np.asarray(value).dtype != dtype:
            raise ValueError('operation changed arithmetic dtype')
        values[name]=value
    actual={k:np.asarray(values[v]) for k,v in candidate['out'].items()}
    if any(actual[k].shape!=state[k].shape for k in STATES):
        raise ValueError('output tensor shape mismatch')
    return actual,values


def serialize_state(state, n, m, detailed=False):
    result=dict(
      placement=[int(np.argmax(row)) if np.any(row) else -1 for row in state['A'][:n,:m]],
      remaining=state['R'][:m].tolist(), cursor=np.flatnonzero(state['Q']).tolist(),
      flags=[float(state[k]) for k in ('run','done','dead')])
    if detailed:
        result.update(assignment=state['A'].tolist(),raw_cursor=state['Q'].tolist(),
                      raw_remaining=state['R'].tolist())
    return result


def evaluate(candidate,method,cases,artifact,dtype=np.float64):
    bank={k:v.astype(dtype) for k,v in prepare_graph(candidate,method).items()}
    counts=Counter(cases=len(cases),stored_coefficients=sum(v.size for v in bank.values()))
    first=None
    with gzip.open(artifact,'wt',compresslevel=2) as stream, np.errstate(all='raise'):
        for row in cases:
            static,state=inputs(row,method)
            gold={k:v.copy() for k,v in state.items()}
            static={k:v.astype(dtype) for k,v in static.items()}
            state={k:v.astype(dtype) for k,v in state.items()}
            n,m=len(row['order']),len(row['capacities'])
            exact=True
            for i in range(n+1):
                terminal=not gold['run']
                gold=reference(row,i,gold,static)
                counts['ticks']+=1
                counts['terminal_checks']+=bool(terminal)
                try:
                    actual,_=execute_graph(candidate,static,state,bank,dtype)
                    checks={k:bool(np.array_equal(actual[k],gold[k])) for k in STATES}
                except (ValueError,TypeError,IndexError,KeyError,FloatingPointError) as err:
                    first=first or dict(case=row['id'],tick=i+1,error=str(err),expected=serialize_state(gold,n,m))
                    counts['runtime_errors']+=1
                    exact=False
                    stream.write(json.dumps(dict(id=row['id'],tick=i+1,error=str(err),expected=serialize_state(gold,n,m)))+'\n')
                    break
                ok=all(checks.values())
                exact &= ok
                counts['exact_ticks']+=ok
                preserved=bool(terminal and all(np.array_equal(actual[k],state[k]) for k in STATES))
                counts['terminal_preserved']+=preserved
                want=serialize_state(gold,n,m)
                got=want if ok else serialize_state(actual,n,m,True)
                if not ok and first is None:
                    first=dict(case=row['id'],tick=i+1,wrong=[k for k,v in checks.items() if not v],
                               expected=want,observed=serialize_state(actual,n,m))
                stream.write(json.dumps(dict(id=row['id'],tick=i+1,exact=ok,terminal=bool(terminal),
                                             terminal_preserved=preserved,checks=checks,
                                             expected=want,observed=got),separators=(',',':'))+'\n')
                state=actual
            counts['exact_cases']+=exact
    return dict(counts, first_discrepancy=first)

def save(path, data):
    path.write_text(json.dumps(data,indent=2)+'\n')

