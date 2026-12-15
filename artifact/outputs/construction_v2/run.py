"""Pilot gate and frozen, randomized confirmatory construction experiment."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import fcntl
import shutil
from threading import Event
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import monotonic, time

import numpy as np

import engine as e
from progress import Ledger, archive, interruption, load, save

HERE=Path(__file__).resolve().parent
DESIGN=json.loads((HERE/'design.json').read_text())
STOP=Event()
LEDGER=None
POLICIES=('4a','4b','4c')
METHODS=('PA','PM','S1','S2','S3')
GUIDANCE={
 'PA':'Joint analytic construction of typed programmed attention, recurrent state updates and explicit numerical maps. An executed attention node must contribute to an output.',
 'PM':'Joint analytic construction of a programmed affine/ReLU MLP and its numeric constants. Use the padded state geometry. No attention.',
 'S1':'Construct a fixed affine/ReLU graph with explicit numeric slots and pairwise candidate comparison. Use direct numerical proposals on the frozen graph.',
 'S2':'Construct a fixed affine/ReLU graph with the same explicit slots and pairwise candidate comparison requirements as S1. Use the reusable mathematical templates below as synthesis guidance. Operations may be explicitly expanded to equivalent primitive gates.',
 'S3':'Construct an architecture-assisted affine/ReLU graph. For A/B implement first legal via an earlier-legal prefix count, using P, then gate each legal host by absence of an earlier legal host. For C compare ranks only among legal rivals. Compute a binary legal_mask, include it in the competing-rival contribution, and keep illegal low-score rivals from suppressing a legal winner. Graph revisions are permitted before the second bank evaluation.'
}
TEMPLATES='''S2 reusable mathematical templates (free to expand): integer presence b(x)=ReLU(x)-ReLU(x-1) for x>=0; positive difference ReLU(a-b); binary AND ReLU(a+b-1); bounded mask gate(x,b,M)=x-ReLU(x-M*b) for 0<=x<=M and b binary; conditional debit subtract gate(demand,selected,M) from remaining. Named gate/positive use is optional. Prefer explicit expansions for portability. Numerical submissions may include template_notes describing expansions.'''
CONTRACT='''S1/S2: include top-level selector naming your executed (m,m) pairwise ranking/interference comparison tensor, and selection_family:"pair". As an A/B pairwise direct construction, compute host-pair rivalry (candidate h against rival k) with broadcasting; combine legal[k] and earlier-priority P[h,k], then reduce the rivalry tensor over k. Rank C by legal score and host priority using pair contributions. Do not submit a host-vector prefix shortcut for S1/S2.
S3 A/B: selection_family:"prefix", selector naming the executed (m,) earlier-legal prefix count. S3 C: selection_family:"masked", selector naming the executed (m,m) legal-rival-gated comparison tensor, and legal_mask naming an executed (m,) computed binary legality node on the selector's dependency path.
All methods submit one architecture preview and have two complete-candidate submission opportunities. Shape and topology reviews precede freeze. If your preview was invalid, replace it in Candidate 1; if no graph has been validated yet, Candidate 2 can repair it. Once the first valid S1/S2 graph freezes, only the bank can change; PA/PM revise joint constructions and S3 may revise architecture and bank. Every valid complete candidate receives the same 32-case development verifier. Feedback contains counts, the first discrepancy and its input on request by submitting a candidate. Holdout and separate stress cases are never returned.'''


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def canonical(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def read_cases(cohort,split,p):
    with gzip.open(HERE/'sealed'/cohort/f'{split}_{p}.jsonl.gz','rt') as f:
        return list(map(json.loads,f))


def graph(x):
    return {k:x[k] for k in ('params','nodes','out','selector','selection_family','legal_mask') if k in x}


def lint(candidate, method, policy, examples):
    params=candidate['params']
    if not isinstance(params,dict) or len(params)>4096:
        raise ValueError('invalid parameter registry')
    for shape in params.values():
        if not isinstance(shape,list) or len(shape)>3 or any(type(n)!=int or not 1<=n<=64 for n in shape):
            raise ValueError('invalid declared shape')
    if sum(int(np.prod(s)) for s in params.values())>4096:
        raise ValueError('too many declared coefficient scalars')
    sample=dict(candidate,bank=candidate.get('bank',{k:np.zeros(shape).tolist() for k,shape in params.items()}))
    bank=e.prepare_graph(sample,method)
    family=('pair' if method in ('S1','S2') else 'masked' if policy=='4c' else 'prefix') if method.startswith('S') else None
    if family and sample.get('selection_family')!=family:
        raise ValueError(f'selection_family must be {family}')
    for row in examples:
        static,state=e.inputs(row,method)
        _,values=e.execute_graph(sample,static,state,bank,np.float64)
        if family:
            m=len(static['VH'])
            expected=(m,) if family=='prefix' else (m,m)
            if np.shape(values[sample['selector']])!=expected:
                raise ValueError(f'{family} selector shape must be {expected}')
            if family=='masked' and np.shape(values[sample['legal_mask']])!=(m,):
                raise ValueError('legal_mask shape must match hosts')
    return bank


def prompt_base(method,policy,dev):
    sizes=Counter((len(x['order']),len(x['capacities'])) for x in dev)
    policy_guidance=GUIDANCE[method]
    if method=='S3':
        policy_guidance+= ' Implement the '+('masked-rank C branch.' if policy=='4c' else 'prefix A/B branch.')
    small=next(x for x in dev if len(x['order'])==8)
    return (f'Policy {policy}. {policy_guidance}\n'+(TEMPLATES+'\n' if method=='S2' else '')+e.SPEC+'\n'+CONTRACT
            +'\nReference source:\n'+e.reference_text()
            +'\nDevelopment verifier (the complete-candidate submission is the query). Shape counts '
            +str(sorted(sizes.items()))+'\nOne compact development example:\n'+json.dumps(e.compact(small),separators=(',',':')))


def csv_out(path, rows):
    if not rows:
        return
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',newline='') as out:
        w=csv.DictWriter(out,list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)


def trial(cohort, work):
    started=monotonic()
    launch_epoch=time()
    p,m=work['policy'],work['method']
    folder=HERE/cohort/'logs'/work['trial']
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/'construction.json'
    checkpoints = [(stage, load(folder / f'{stage}_record.json')) for stage in DESIGN['rounds']]
    first_bad = next((i for i, (stage, record) in enumerate(checkpoints)
                      if record and interruption(folder, stage, record)), None)
    if done.exists() and first_bad is None:
        return load(done)
    if STOP.is_set():
        return None
    if first_bad is not None:
        legacy = folder / 'interrupted_results'
        if done.exists():
            legacy.mkdir(exist_ok=True)
            for name in ('construction.json', 'frozen.json', 'private_verification.json',
                         'holdout_float64.jsonl.gz', 'holdout_float32.jsonl.gz',
                         'stress_float64.jsonl.gz', 'stress_float32.jsonl.gz'):
                path = folder / name
                if path.exists():
                    path.rename(legacy / name)
        for stage, _ in checkpoints[first_bad:]:
            archive(folder, stage)
    LEDGER.refresh(cohort, work, running=DESIGN['rounds'][0], commit=True)
    dev=read_cases(cohort,'dev',p)
    sizes={}
    for case in dev:
        sizes.setdefault((len(case['order']),len(case['capacities'])),case)
    examples=list(sizes.values())
    by_id={r['id']:r for r in dev}
    base=prompt_base(m,p,dev)
    records=[]
    preview=None
    prior=None
    frozen_graph=None
    best=None
    best_metric=None
    selected=None
    for i,stage in enumerate(DESIGN['rounds']):
        event_file=folder/f'{stage}_record.json'
        record=load(event_file)
        if record:
            records.append(record)
            raw=load(folder/f'{stage}_artifact.json') if record['artifact_hash'] else None
            if raw is not None:
                if i==0:
                    preview=raw
                else:
                    prior=raw
            if 'development' in record:
                if frozen_graph is None:
                    frozen_graph=graph(raw)
                metric=(record['development'].get('exact_cases',0),record['development'].get('exact_ticks',0))
                if best_metric is None or metric>best_metric:
                    best,best_metric,selected=raw,metric,stage
            continue
        if STOP.is_set():
            LEDGER.refresh(cohort, work, reason='Paused after an infrastructure interruption in this cohort', commit=True)
            return None
        archive(folder,stage)
        LEDGER.refresh(cohort, work, running=stage, commit=True)
        previous=None if not records else records[-1]
        if i==0:
            guidance='Submit architecture preview now. PA/PM may include a joint analytic bank; it will receive shape/topology review only. For S1/S2/S3 include architecture without bank. Keep the JSON concise.'
        else:
            guidance=f'Submit complete candidate {i} now. Include graph and bank, or only bank to reuse this trial’s last graph. Correct any pre-freeze architecture errors. Return JSON.'
            if frozen_graph is not None and m in ('S1','S2'):
                guidance+=' The first valid graph is frozen. Preserve it exactly and refine only the bank.'
        feedback={} if previous is None else {k:previous[k] for k in ('error','architecture_review','development') if k in previous}
        if isinstance(feedback.get('development'),dict):
            failure=feedback['development'].get('first_discrepancy')
            if failure and failure['case'] in by_id:
                feedback['first_discrepancy_input']=e.compact(by_id[failure['case']])
        prior_json=prior or preview
        prompt=base+'\n'+guidance+'\nPrevious work from this trial only:\n'+json.dumps(prior_json,separators=(',',':'))+'\nFeedback:\n'+json.dumps(feedback,separators=(',',':'))
        started_at=time()
        reply,r=e.call(prompt,folder,stage,timeout=DESIGN['round_seconds'])
        r.update(start_epoch=started_at,contract_submission=i>0,verification_s=None,lint_s=None,artifact_hash=None,
                 graph_hash=None,revision=None,valid_graph=False,stored_coefficients=None,
                 phase='joint' if m in ('PA','PM') else 'architecture' if i==0 else 'numerical')
        records.append(r)
        usage=r['usage']
        reason=interruption(folder,stage,r)
        if reason:
            r['interruption_reason']=reason
            save(event_file,r)
            STOP.set()
            LEDGER.refresh(cohort,work,commit=True)
            print(cohort,work['trial'],stage,reason,flush=True)
            return None
        if r['exit_code']==124:
            r['error']='timeout'
            save(event_file,r)
            LEDGER.refresh(cohort,work,running=stage,commit=True)
            continue
        if usage['input_tokens']>DESIGN['input_tokens_per_round'] or usage['output_tokens']>DESIGN['output_tokens_per_round']:
            r['error']='token limit exceeded'
            save(event_file,r)
            LEDGER.refresh(cohort,work,running=stage,commit=True)
            continue
        try:
            raw=e.parse(reply)
            if i and 'nodes' not in raw and prior_json:
                raw={**graph(prior_json),**raw}
            if i==0:
                preview=raw
            else:
                prior=raw
            save(folder/f'{stage}_artifact.json',raw)
            g=graph(raw)
            r['graph_hash']=canonical(g)
            r['artifact_hash']=canonical({**g,'bank':raw.get('bank')})
            earlier=[x for x in records[:-1] if x['artifact_hash']]
            if earlier:
                last=earlier[-1]
                r['revision']='none' if last['artifact_hash']==r['artifact_hash'] else 'bank' if last['graph_hash']==r['graph_hash'] else 'graph_and_or_bank'
            if i and m.startswith('S') and (i==1 and (preview is None or graph(preview)!=g) or i==2 and frozen_graph!=g):
                r['phase']='joint'
            if i and 'bank' not in raw:
                raise ValueError('complete candidate requires a coefficient bank')
            t=monotonic()
            try:
                bank=lint(raw,m,p,examples)
                if i and m in ('S1','S2') and frozen_graph is not None and g!=frozen_graph:
                    raise ValueError('fixed graph revised after a complete candidate validated')
            finally:
                r['lint_s']=round(monotonic()-t,5)
            r['valid_graph']=True
            if i==0:
                r['architecture_review']='Valid topology and tensor shapes. Graph can be corrected before Candidate 1 freeze.'
            else:
                if frozen_graph is None:
                    frozen_graph=g
                r['stored_coefficients']=sum(v.size for v in bank.values())
                t=monotonic()
                r['development']=e.evaluate(raw,m,dev,folder/f'{stage}_development.jsonl.gz')
                r['verification_s']=round(monotonic()-t,5)
                metric=(r['development'].get('exact_cases',0),r['development'].get('exact_ticks',0))
                if best_metric is None or metric>best_metric:
                    best,best_metric,selected=raw,metric,stage
        except (ValueError,TypeError,OverflowError,KeyError,IndexError,AttributeError,FloatingPointError) as err:
            r['error']=str(err)
        save(event_file,r)
        LEDGER.refresh(cohort,work,running=stage,commit=True)
    if best is not None:
        save(folder/'frozen.json',best)
    active_seconds=sum(r['elapsed_s']+(r['lint_s'] or 0)+(r['verification_s'] or 0) for r in records)
    resumed=any(load(folder/f'{stage}_record.json')['start_epoch'] < launch_epoch for stage in DESIGN['rounds'])
    outcome=dict(work,rounds=records,selected=selected,
                 construction_wall_s=round(active_seconds if resumed else monotonic()-started,4))
    save(done,outcome)
    LEDGER.refresh(cohort,work,running='private_verification' if selected else None,commit=True)
    print(cohort,work['trial'],'frozen',selected,flush=True)
    return outcome


def verify(cohort, t):
    p,m=t['policy'],t['method']
    folder=HERE/cohort/'logs'/t['trial']
    if not t['selected']:
        return {}
    cached=folder/'private_verification.json'
    if cached.exists():
        return json.loads(cached.read_text())
    candidate=json.loads((folder/'frozen.json').read_text())
    out={}
    for split in ('holdout','stress'):
        cases=read_cases(cohort,split,p)
        for dtype in (np.float64,np.float32):
            name=f'{split}_{np.dtype(dtype).name}'
            checkpoint=folder/f'{name}_summary.json'
            prior=load(checkpoint)
            if prior is not None:
                out[name]=prior
                continue
            LEDGER.refresh(cohort,t,running=name,commit=True)
            start=monotonic()
            out[name]=e.evaluate(candidate,m,cases,folder/f'{name}.jsonl.gz',dtype)
            out[name]['verification_s']=round(monotonic()-start,5)
            save(checkpoint,out[name])
    save(cached,out)
    LEDGER.refresh(cohort,t,commit=True)
    print(cohort,t['trial'],'holdout',
          out['holdout_float64'].get('exact_cases',0),out['holdout_float32'].get('exact_cases',0),flush=True)
    return out


def schedule(cohort):
    cells=DESIGN['pilot_cells'] if cohort=='pilot' else [(p,m) for p in POLICIES for m in METHODS]
    reps=1 if cohort=='pilot' else DESIGN['final_trials_per_cell']
    work=[dict(trial=f'{p}_{m}_{j+1}',policy=p,method=m,replicate=j+1) for p,m in cells for j in range(reps)]
    Random(DESIGN['randomization_seed']+(cohort=='final')).shuffle(work)
    for i,t in enumerate(work,1):
        t['randomized_order']=i
    return work


def execute(cohort):
    out=HERE/cohort
    out.mkdir(exist_ok=True)
    work=schedule(cohort)
    if not (out/'randomized_order.csv').exists():
        csv_out(out/'randomized_order.csv',work)
    for name in ('trials.csv','stages.csv','verification.csv'):
        path=out/name
        archive_path=out/'pre_recovery'/name
        if path.exists() and not archive_path.exists():
            archive_path.parent.mkdir(exist_ok=True)
            shutil.copy2(path,archive_path)
    with ThreadPoolExecutor(max_workers=DESIGN['concurrency']) as pool:
        jobs=[pool.submit(trial,cohort,t) for t in work]
        completed=[f.result() for f in as_completed(jobs)]
    if any(t is None for t in completed):
        return None
    # No holdout reads until every trial in this cohort has frozen or terminated.
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks=list(pool.map(lambda t: verify(cohort,t),completed))
    by_trial=dict(zip((t['trial'] for t in completed),checks))
    rows,stages,verification=[],[],[]
    for t in sorted(completed,key=lambda x:x['randomized_order']):
        key={k:t[k] for k in ('trial','policy','method','replicate','randomized_order')}
        result=by_trial[t['trial']]
        usage=Counter()
        for r in t['rounds']:
            usage.update(r['usage'])
            stages.append(dict(key,stage=r['stage'],phase=r['phase'],thread_id=r['thread_id'],
                               started_epoch=r['start_epoch'],agent_wall_s=r['elapsed_s'],lint_s=r['lint_s'],
                               development_verification_s=r['verification_s'],invalid_submission=r.get('error'),
                               graph_hash=r['graph_hash'],artifact_hash=r['artifact_hash'],revision=r['revision'],
                               valid_graph=r['valid_graph'],stored_coefficients=r['stored_coefficients'],
                               input_tokens=r['usage'].get('input_tokens'),cached_input_tokens=r['usage'].get('cached_input_tokens'),
                               output_tokens=r['usage'].get('output_tokens'),reasoning_tokens=r['usage'].get('reasoning_output_tokens')))
        for name,s in result.items():
            verification.append(dict(key,panel=name.rsplit('_',1)[0],dtype=name.rsplit('_',1)[1],
                                     cases=s['cases'],exact_cases=s.get('exact_cases',0),ticks=s.get('ticks',0),
                                     exact_ticks=s.get('exact_ticks',0),terminal_checks=s.get('terminal_checks',0),
                                     terminal_preserved=s.get('terminal_preserved',0),runtime_errors=s.get('runtime_errors',0),
                                     verification_s=s['verification_s']))
        first=result.get('holdout_float64',{})
        second=result.get('holdout_float32',{})
        n64,n32=first.get('exact_cases'),second.get('exact_cases')
        exhausted=any(r.get('error') in ('timeout','token limit exceeded') for r in t['rounds'])
        final='success' if n64==n32==160 else 'holdout_failed' if result else 'budget_exhausted' if exhausted else 'construction_failed'
        rows.append(dict(key,outcome=final,selected_stage=t['selected'],budget_exhausted=exhausted,
                         construction_wall_s=t['construction_wall_s'],
                         agent_execution_wall_s=round(sum(r['elapsed_s'] for r in t['rounds']),4),
                         development_verification_s=round(sum(r['verification_s'] or 0 for r in t['rounds']),5),
                         private_verification_s=round(sum(s['verification_s'] for s in result.values()),5),
                         architecture_agent_s=sum(r['elapsed_s'] for r in t['rounds'] if r['phase']=='architecture'),
                         numerical_agent_s=sum(r['elapsed_s'] for r in t['rounds'] if r['phase']=='numerical'),
                         joint_agent_s=sum(r['elapsed_s'] for r in t['rounds'] if r['phase']=='joint'),
                         input_tokens=usage.get('input_tokens'),cached_input_tokens=usage.get('cached_input_tokens'),
                         output_tokens=usage.get('output_tokens'),reasoning_tokens=usage.get('reasoning_output_tokens'),
                         usage_rounds=sum(bool(r['usage']) for r in t['rounds']),
                         candidate_opportunities=sum(r['contract_submission'] for r in t['rounds']),
                         development_evaluations=sum('development' in r for r in t['rounds']),
                         invalid_submissions=sum('error' in r for r in t['rounds']),
                         artifact_revisions=sum(r['revision'] in ('bank','graph_and_or_bank') for r in t['rounds']),
                         actual_development_feedback_opportunities=int('development' in t['rounds'][1]),
                         holdout_exact_float64=n64,holdout_exact_float32=n32,
                         stored_coefficients=first.get('stored_coefficients')))
    csv_out(out/'trials.csv',rows)
    csv_out(out/'stages.csv',stages)
    csv_out(out/'verification.csv',verification)
    return rows


def frozen_paths():
    return [HERE/x for x in ('engine.py','run.py','progress.py','validate_primitive.py','design.json','PROTOCOL.md','dataset_manifest.json')]


def gate(rows):
    assert len(rows)==len(DESIGN['pilot_cells'])
    assert all(r['candidate_opportunities']==2 and r['usage_rounds']==3 for r in rows)
    c=[r for r in rows if r['policy']=='4c']
    assert {r['method'] for r in c}==set(METHODS)
    assert all(r['holdout_exact_float64'] is not None and r['holdout_exact_float32'] is not None for r in c)
    s2=next(r for r in c if r['method']=='S2')
    assert s2['development_evaluations']==2 and s2['actual_development_feedback_opportunities']==1
    folder=HERE/'pilot/logs'/s2['trial']
    frozen=folder/'frozen.json'
    bank=load(frozen)
    selected_primitive=not any(node[1] in ('gate','positive') for node in bank['nodes'])
    supplemental=None
    if not selected_primitive:
        # Keep the pilot selection intact and test the identical algebra through primitive gates.
        fixture_dir=HERE/'pilot/primitive_validation'
        supplemental=load(fixture_dir/'validation.json')
        assert supplemental and supplemental['status']=='passed', 'S2 C primitive acceptance check missing'
        assert supplemental['source_sha256']==sha(frozen)
        assert supplemental['primitive_sha256']==sha(fixture_dir/'frozen_primitive_expansion.json')
        for panel,count in (('dev',32),('holdout',160),('stress',12)):
            for dtype in ('float64','float32'):
                check=supplemental['results'][f'{panel}_{dtype}']
                assert check['exact_cases']==check['cases']==count
                assert check['exact_ticks']==check['ticks']
    save(HERE/'pilot_gate.json',dict(status='passed',
         criteria=['all pilot prompts returned telemetry and two complete-candidate opportunities',
                   'all five C cells selected artifacts and reached both dtypes',
                   'S2 C had two valid candidates with development feedback',
                   'S2 C accepted a primitive-only frozen graph'],
         selected_s2_c_was_primitive_only=selected_primitive,
         primitive_check='selected agent circuit' if selected_primitive else 'deterministic expansion of the unchanged selected agent circuit',
         supplemental=supplemental))



if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('cohort',choices=('pilot','final','pilot_then_final','reconcile'))
    args=parser.parse_args()
    with (HERE/'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        LEDGER=Ledger(HERE, DESIGN, {phase:schedule(phase) for phase in ('pilot','final')})
        if args.cohort=='reconcile':
            for phase in ('pilot','final'):
                print(phase,dict(Counter(t['status'] for t in LEDGER.data['trials'].values() if t['cohort']==phase)))
            raise SystemExit(0)
        if args.cohort!='final' and not (HERE/'frozen_protocol.json').exists():
            rows=execute('pilot')
            if rows is None:
                raise SystemExit(75)
            try:
                gate(rows)
            except AssertionError:
                save(HERE/'pilot_gate.json',dict(status='failed',reason='See pilot trial and stage criteria'))
                raise
            save(HERE/'frozen_protocol.json',{p.name:sha(p) for p in frozen_paths()})
        if args.cohort!='pilot':
            assert load(HERE/'pilot_gate.json')['status']=='passed'
            assert load(HERE/'frozen_protocol.json')=={p.name:sha(p) for p in frozen_paths()}
            if execute('final') is None:
                raise SystemExit(75)
