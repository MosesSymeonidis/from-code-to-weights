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
GUIDANCE = {
    'PA':'Jointly construct a programmed attention graph and analytic coefficient bank. At least one hard_attention or sum_attention node must affect the recurrent outputs.',
    'PM':'Jointly construct a padded affine/ReLU graph and analytic coefficient bank. Attention is prohibited. The harness pads all capacity, graph and resource axes to 32.',
    'S1':'First construct a policy-specific affine/ReLU DAG with explicit coefficient slots. In round two fill the frozen slots by direct numerical synthesis. No templates or attention.',
    'S2':'First construct a policy-specific affine/ReLU DAG, including at least one reusable compiled arithmetic template. In round two fill the frozen slots by template-guided numerical synthesis. No attention.',
    'S3':'First construct an architecture-assisted affine/ReLU DAG that builds in policy-specific routing/ranking. In round two fill its numerical slots and optionally revise the graph, disclosing joint work. No attention.',
}
SPEC = """Build an explicit fixed-weight recurrent neural circuit for the given policy. Domain: 1..32 workloads/hosts; integer demands and capacities up to 16; directed costs 0..7, penalty 0..16; deterministic, zero-based host priority. No training or procedural solver. Program the graph gates and coefficients yourself.
All static tensors have natural dimensions n,m except PM uses padded n=m=32 with inactive slots. Workloads are presented already in processing order. Inputs: G[n,n] binary conflicts; D[n,2] demands; E[n,m] binary eligibility; C[n,n,m] directed costs, absent entries zero; K[n,n,m] binary cost-known; pen scalar; VN[n], VH[m] binary active workload and host flags; P[m,m] static priority geometry P[h,k]=1 iff k<h; Shift[n,n] forward clock routing Shift[i+1,i]=1; Last[n] one-hot last valid workload. State: A[n,m] binary assignments in processing order; R[m,2] remaining capacities; Q[n] one-hot processing cursor; run,done,dead scalar one-hot flags. Initialize A=0, R=capacity, Q[0]=1, run=1. On success commit assignment, debit for B/C, advance Q via Shift, mark done after last. On no legal host mark dead and preserve A,R,Q. Terminal ticks must preserve all six state tensors exactly. A ignores capacity, costs and E. B also requires sufficient CPU and memory. C also requires E and known costs in both directions for every current resident. C score is the sum of both directions over residents, or pen for an empty host. A/B choose first legal; C minimizes (score,host). VH always masks padded hosts.
Output one JSON object, no prose. Format {"params":{"w":[],"v":[2]},"nodes":[["name","op",...]],"out":{"A":"node","R":"node","Q":"node","run":"node","done":"node","dead":"node"},"bank":{"w":1,"v":[1,-1]}}. Names are case-sensitive and can refer only to previous nodes, input names or parameters. params values are exact shapes (scalar []); bank must contain only those keys with finite numeric literals. Architecture-only round omits bank. For a numerical-only answer return {"bank":{...}}.
Operations (list syntax after node name): ["add",x,y], ["sub",x,y], ["scale",x,scalarParam], ["relu",x], ["sum",x,axis], ["swap",x,axis1,axis2], ["axis",x,axis] inserts a singleton (np.expand_dims), ["matmul",x,y], ["contract","explicit einsum indices e.g. ij,j->i",x,y] and unary equivalent (static linear routing permitted if one operand is a bank parameter or static geometry; dynamic bilinear contract is prohibited outside PA attention). NumPy broadcasting. S2 only also ["positive",x,one] = relu(x)-relu(x-one) for nonnegative bounded integers; ["gate",x,b,M] = x-relu(x-M*b) for 0<=x<=M, binary b. In PA only, ["hard_attention",q,k,v] and ["sum_attention",q,k,v] use q @ k.T with first argmax-then-gather or unnormalized score @ v, respectively; all last two axes are matrix axes. For other methods use fixed geometry or affine/ReLU to gate dynamic quantities. Inline numeric values are allowed for axes only. Declare all numerical coefficients (including gate bounds) in params and bank. Use routing inputs rather than huge literal banks. Keep at most 220 nodes and 4096 stored coefficients. Keep the complete answer below 6000 output tokens per round.
Development cases use n,m, order, demand, capacities, penalty, eligibility and graph. Compact format uses 'graph' and 'eligible' as row-major bit strings, and 'costs' as row-major n*n*m characters, with '-' absent. Workload labels in development inputs are original labels. The encoder reorders by order. Empty costs string outside C. The final holdout is private."""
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


def call(prompt, directory, name):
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
            proc=subprocess.run(cmd,input=prompt,text=True,capture_output=True,timeout=ROUND_SECONDS)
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
    if method=='S2' and not used&{'gate','positive'}:
        raise ValueError('no executed template')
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
    r=lambda x:np.maximum(x,0)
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


def evaluate(candidate,method,cases,artifact):
    bank=prepare_graph(candidate,method)
    ops=operations()
    counts=Counter(cases=len(cases),stored_coefficients=sum(v.size for v in bank.values()))
    first=None
    with artifact.open('w') as stream, np.errstate(all='raise'):
        for row in cases:
            static,state=inputs(row,method)
            gold={k:v.copy() for k,v in state.items()}
            n=len(row['order'])
            exact=True
            for i in range(n+1):
                terminal=not gold['run']
                gold=reference(row,i,gold,static)
                values={**static,**state,**bank}
                counts['ticks']+=1
                counts['terminal_checks']+=bool(terminal)
                try:
                    for name,op,*args in candidate['nodes']:
                        resolved=[values[a] if isinstance(a,str) and not (op=='contract' and j==0) else a for j,a in enumerate(args)]
                        value=ops[op](*resolved)
                        if np.size(value)>300000 or not np.isfinite(value).all():
                            raise ValueError('invalid intermediate tensor')
                        values[name]=value
                    actual={k:np.asarray(values[v]) for k,v in candidate['out'].items()}
                    if any(actual[k].shape!=gold[k].shape for k in STATES):
                        raise ValueError('output tensor shape mismatch')
                    checks={k:bool(np.array_equal(actual[k],gold[k])) for k in STATES}
                except (ValueError,TypeError,IndexError,KeyError,FloatingPointError) as err:
                    first=first or dict(case=row['id'][:12],tick=i+1,error=str(err))
                    counts['runtime_errors']+=1
                    exact=False
                    stream.write(json.dumps(dict(id=row['id'],tick=i+1,error=str(err)))+'\n')
                    break
                ok=all(checks.values())
                exact &= ok
                counts['exact_ticks']+=ok
                counts['terminal_preserved']+=bool(terminal and all(np.array_equal(actual[k],state[k]) for k in STATES))
                if not ok and first is None:
                    first=dict(case=row['id'][:12],tick=i+1,wrong=[k for k,v in checks.items() if not v],
                               expected_host=np.flatnonzero(gold['A'][min(i,n-1)]).tolist(),
                               observed_host=np.flatnonzero(actual['A'][min(i,n-1)]).tolist())
                stream.write(json.dumps(dict(id=row['id'],tick=i+1,exact=ok,terminal=bool(terminal),checks=checks))+'\n')
                state=actual
            counts['exact_cases']+=exact
    return dict(counts, first_discrepancy=first)


def save(path, data):
    path.write_text(json.dumps(data,indent=2)+'\n')


def trial(policy, method):
    start=monotonic()
    directory=HERE/'logs'/f'{policy}_{method}'
    directory.mkdir(parents=True,exist_ok=False)
    dev=load_cases('development',policy)
    # Send all development inputs; evaluation uses the original uncompressed records.
    development=json.dumps(list(map(compact,dev)),separators=(',',':'))
    base=f'{GUIDANCE[method]}\nPolicy: {policy}.\n{SPEC}\nReference implementation:\n{reference_text()}\nDevelopment inputs:\n{development}'
    records=[]
    candidates=[]
    plans=[]
    scored=0
    best=None
    best_metric=None
    selected=None
    for index in (1,2):
        architecture=method.startswith('S') and index==1
        if index==1:
            prompt=base+('\nRound 1: return the architecture only.' if architecture else '\nRound 1: return a complete circuit.')
        else:
            last=records[-1]
            previous=json.dumps(plans[-1],separators=(',',':')) if plans else 'No valid JSON in previous response.'
            prompt=base+f'\nPrevious work in this trial:\n{previous}\nDevelopment feedback:\n{json.dumps(last.get("development",last.get("error","")))}'
            if method in ('S1','S2') and plans:
                prompt+='\nRound 2: keep the graph fixed. Return only the bank.'
            else:
                prompt+='\nRound 2: return a complete candidate or a bank for the previous graph. Correct any prior defects.'
        reply,info=call(prompt,directory,f'round_{index}')
        info['construction_stage']='architecture' if architecture else 'joint' if method in ('PA','PM') else 'numerical'
        records.append(info)
        usage=info['usage']
        if info['exit_code']!=0 or not usage:
            info['error']='time budget exhausted' if info['exit_code']==124 else 'agent runtime failed'
            continue
        if usage['input_tokens']>INPUT_LIMIT or usage['output_tokens']>OUTPUT_LIMIT//2:
            info['error']='token budget exhausted'
            continue
        try:
            raw=parse(reply)
            if architecture:
                if not {'params','nodes','out'}<=raw.keys():
                    raise ValueError('architecture round requires params, nodes and out')
                if len(raw['nodes'])>220 or len(raw['params'])>4096:
                    raise ValueError('architecture exceeds graph budget')
                raw={k:raw[k] for k in ('params','nodes','out')}
                plans.append(raw)
                save(directory/'architecture.json',raw)
                info['development']='Architecture received; numerical bank pending.'
                continue
            if 'nodes' not in raw and plans:
                raw={**plans[-1],**raw}
            if method in ('S1','S2') and plans:
                if any(raw[k]!=plans[-1][k] for k in ('params','nodes','out')):
                    raise ValueError('frozen architecture revised')
            if method=='S3' and plans and any(raw[k]!=plans[-1][k] for k in ('params','nodes','out')):
                info['construction_stage']='joint_revision'
            if method.startswith('S') and not plans:
                info['construction_stage']='joint_recovery'
            plans.append(raw)
            save(directory/f'candidate_{index}.json',raw)
            scored+=1
            info['development']=evaluate(raw,method,dev,directory/f'development_{index}.jsonl')
            candidates.append(raw)
            stats=info['development']
            metric=(stats.get('exact_cases',0),stats.get('exact_ticks',0))
            if best_metric is None or metric>best_metric:
                best,best_metric,selected=raw,metric,index
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,OverflowError) as err:
            info['error']=str(err)
    construction_elapsed=monotonic()-start
    if best is not None:
        save(directory/'frozen.json',best)
    save(directory/'construction.json',dict(policy=policy,method=method,rounds=records,selected_round=selected,
                                            elapsed_s=round(construction_elapsed,3),candidate_evaluations=scored))
    print(policy,method,'frozen',selected,flush=True)


def holdout_and_summary():
    rows=[]
    for policy in POLICIES:
        cases=load_cases('holdout',policy)
        for method in METHODS:
            directory=HERE/'logs'/f'{policy}_{method}'
            t=json.loads((directory/'construction.json').read_text())
            records=t['rounds']
            totals=Counter()
            stages=Counter()
            per_stage_usage={}
            for r in records:
                totals.update(r['usage'])
                stages[r['construction_stage']]+=r['elapsed_s']
                per_stage_usage.setdefault(r['construction_stage'],Counter()).update(r['usage'])
            stats={}
            t0=monotonic()
            frozen=directory/'frozen.json'
            if frozen.exists():
                stats=evaluate(json.loads(frozen.read_text()),method,cases,directory/'holdout_checks.jsonl')
                save(directory/'holdout_summary.json',stats)
            passed=stats.get('exact_cases')==160
            exhausted=any('budget exhausted' in r.get('error','') for r in records)
            infrastructure=all(r.get('error')=='agent runtime failed' for r in records)
            clocks=round(monotonic()-t0,3) if stats else None
            rows.append(dict(policy=policy,method=method,outcome='success' if passed else 'budget_exhausted' if exhausted
                             else 'infrastructure_failure' if infrastructure else 'construction_failed',
                             construction_wall_s=t['elapsed_s'],agent_execution_wall_s=sum(r['elapsed_s'] for r in records),
                             holdout_verification_s=clocks,total_wall_s=t['elapsed_s']+(clocks or 0),
                             input_tokens=totals.get('input_tokens'),cached_input_tokens=totals.get('cached_input_tokens'),
                             output_tokens=totals.get('output_tokens'),reasoning_tokens=totals.get('reasoning_output_tokens'),
                             usage_rounds=sum(bool(r['usage']) for r in records),
                             architecture_time_s=stages.get('architecture'),numerical_time_s=stages.get('numerical'),
                             joint_time_s=sum(stages[k] for k in ('joint','joint_revision','joint_recovery')) or None,
                             stage_token_usage=json.dumps(per_stage_usage,separators=(',',':')),
                             scaffold_creations=int((directory/'architecture.json').exists()),scaffold_reuses=0,
                             refinement_rounds=int(len(records)>1),construction_rounds=len(records),
                             candidate_evaluations=t['candidate_evaluations'],
                             development_verification_executions=sum('stored_coefficients' in r.get('development',{}) for r in records),
                             development_case_executions=sum(r['development'].get('cases',0) for r in records if isinstance(r.get('development'),dict)),
                             holdout_verification_executions=int(bool(stats)),holdout_case_executions=stats.get('cases',0),
                             exact_holdout_cases=stats.get('exact_cases'),holdout_ticks=stats.get('ticks'),
                             exact_holdout_ticks=stats.get('exact_ticks'),terminal_checks=stats.get('terminal_checks'),
                             terminal_preserved=stats.get('terminal_preserved'),stored_coefficients=stats.get('stored_coefficients'),
                             selected_round=t['selected_round']))
    with (HERE/'pilot_results.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        work=[pool.submit(trial,p,m) for m in METHODS for p in POLICIES]
        for result in work:
            result.result()
    holdout_and_summary()
