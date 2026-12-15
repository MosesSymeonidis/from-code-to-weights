"""Build Phase 9 tables and figures from the measured CSVs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bp_wsp.evaluation import write_csv
from bp_wsp.wsp.interference import InterferencePlacement
from bp_wsp.wsp.mlp import PlacementMLP

OUT = Path('outputs/phase9')
SIZES = [(32,32),(33,32),(64,16),(64,64),(128,32),(128,128)]
NAMES = {'4a':'Conflict','4b':'Capacity','4c':'Interference'}
PREFIX = ['unchanged_weight','reprogrammed']


def precision_probes():
    rows=[]
    for dtype in (np.float16,np.float32,np.float64):
        for probe,exact,keys in [
            ('packed_priority',[-2113,-2111],None),
            ('host_hit_half_unit',[1024,1024.5],None),
            ('rank_lookup_4096',[4096**2-1,4096**2],[4097,4096]),
        ]:
            if keys and dtype==np.float16:
                continue
            if keys:
                ranks=np.array(keys,dtype=dtype)
                scores=np.column_stack((2*ranks,ranks**2))@np.array([4096,-1],dtype=dtype)
            else:
                scores=np.array(exact,dtype=dtype)
            rows.append(dict(probe=probe,dtype=dtype.__name__,exact_scores=json.dumps(exact),
                             computed_scores=json.dumps(scores.tolist()),actual_argmax=int(scores.argmax()),
                             expected_argmax=1,passes=int(scores.argmax())==1))
    try:
        InterferencePlacement(np.float16)
    except ValueError as exc:
        rows.append(dict(probe='4c_constructor',dtype='float16',passes=False,error=str(exc)))
    assert len(rows)==9
    assert not next(row['passes'] for row in rows
                    if row['probe']=='packed_priority' and row['dtype']=='float16')
    write_csv(OUT/'precision_component_probes.csv',rows)
    mlp=PlacementMLP('4c')
    try:
        mlp.reduce(np.zeros(33),0)
    except ValueError as exc:
        (OUT/'mlp_axis_probe.json').write_text(json.dumps(dict(input_length=33,
            sum_length=len(mlp.ones),rival_shape=mlp.tie.shape,reason=str(exc)),indent=2)+'\n')
    else:
        raise AssertionError('expected MLP axis mismatch')


def figure(data, y, title, filename, xmode='size', log=True):
    fig, axes=plt.subplots(1,3,figsize=(11.6,3.9),sharey=True)
    for ax,(arch,label) in zip(axes,NAMES.items()):
        subset=data[data.arch==arch]
        for method,group in subset.groupby('engine',sort=False):
            if xmode=='hosts':
                group=group[group.n==64].sort_values('m')
                x=group.m
            elif xmode=='workloads':
                group=group[group.m==32].sort_values('n')
                x=group.n
            else:
                group=group.assign(index=[SIZES.index((n,m)) for n,m in zip(group.n,group.m)]).sort_values('index')
                labels=[f'{n}×{m}' for n,m in SIZES]
                x=group['index']
                ax.set_xticks(range(len(labels)),labels,rotation=32)
            if not group.empty:
                style={'Type A':dict(marker='s',markersize=5,zorder=6),
                       'Type B':dict(marker='o',markerfacecolor='none',markersize=8,zorder=5),
                       'Type C':dict(marker='o',linestyle='--',markersize=4,zorder=4)}
                ax.plot(x.to_numpy(),group[y].to_numpy(),label=method.replace('_',' '),
                        **style.get(method,dict(marker='o')))
        if xmode=='workloads':
            ax.set_xticks([32,64,128])
        if xmode=='hosts':
            ax.set_xticks([16,64])
        if log:
            ax.set_yscale('log')
        else:
            ax.set_ylim(0,104)
        ax.set_title(label)
        ax.grid(alpha=.25)
    axes[0].set_ylabel(title)
    axes[1].set_xlabel({'size':'Workloads × hosts','hosts':'Hosts at 64 workloads',
                      'workloads':'Workloads at 32 hosts'}[xmode])
    handles,labels={},{}
    for ax in axes:
        for handle,label in zip(*ax.get_legend_handles_labels()):
            handles[label]=handle
    if handles:
        fig.legend(handles.values(),handles.keys(),ncol=min(len(handles),6),loc='upper center',frameon=False)
    fig.tight_layout(rect=(0,0,1,.88))
    fig.savefig(OUT/f'{filename}.png',dpi=170)
    plt.close(fig)


def load_unchanged():
    unchanged=pd.read_csv(OUT/'unchanged_weight_results.csv')
    if (OUT/'supplement_results.csv').exists() and not unchanged.category.eq('sum_priority').loc[unchanged.n.eq(34)].any():
        supplement=pd.read_csv(OUT/'supplement_results.csv')
        outdated=unchanged.case.isin(['33x2-sum_priority-4c','1x33-host_square-4c'])
        unchanged=pd.concat([unchanged[~outdated],supplement],ignore_index=True)
        unchanged.to_csv(OUT/'unchanged_weight_results.csv',index=False)
        for kind in ('failures','scenarios'):
            canonical=OUT/f'unchanged_weight_{kind}.json'
            previous=json.loads(canonical.read_text())
            extra=json.loads((OUT/f'supplement_{kind}.json').read_text())
            merged=[row for row in previous if row['case'] not in
                    {'33x2-sum_priority-4c','1x33-host_square-4c'}]+extra
            canonical.write_text(json.dumps(merged,indent=2)+'\n')
    return unchanged


def main():
    precision_probes()
    unchanged=load_unchanged()
    rec=pd.read_csv(OUT/'reprogrammed_results.csv')
    full=pd.concat([unchanged,rec],ignore_index=True)
    full.to_csv(OUT/'precision_results.csv',index=False)
    accepted=full[full.accepted].copy()
    keys=['type','arch','dtype','n','m','category']
    grouped=accepted.groupby(keys,sort=False).agg(cases=('case','count'),oracle_steps=('reference_steps','sum'),
        executed_steps=('iterations','sum'),matches=('matches','sum'),violation_steps=('violation_steps','sum'),
        valid_complete=('valid_complete','sum'),final_matches=('final_match','sum'),
        terminal_stable=('terminal_stable','sum'),dead_end_matches=('dead_end_agreement','sum'),
        witnesses=('witness_verified','sum')).reset_index()
    grouped['exact_transition_rate']=grouped.matches/grouped.oracle_steps
    grouped['valid_complete_rate']=grouped.valid_complete/grouped.cases
    grouped['constraint_violation_rate']=grouped.violation_steps/grouped.executed_steps
    grouped.to_csv(OUT/'generalization_results.csv',index=False)
    timing=pd.concat([pd.read_csv(OUT/f'{p}_runtime.csv').assign(cohort=p) for p in PREFIX],ignore_index=True)
    memory=pd.concat([pd.read_csv(OUT/f'{p}_memory.csv').assign(cohort=p) for p in PREFIX],ignore_index=True)
    native=timing[timing.engine=='native'].set_index(['case','arch'])['end_to_end_ns']
    timing['relative_to_native']=[r.end_to_end_ns/native[r.case,r.arch] for r in timing.itertuples()]
    timing.to_csv(OUT/'runtime_results.csv',index=False)
    memory.to_csv(OUT/'memory_results.csv',index=False)
    timed=timing.assign(ms=timing.end_to_end_ns/1e6)
    timed=timed.drop_duplicates(['engine','n','m','arch'])
    figure(timed,'ms','End-to-end time (ms)','time_by_workload','workloads')
    figure(timed,'ms','End-to-end time (ms)','time_by_host','hosts')
    figure(timed[timed.engine!='native'],'relative_to_native','Time / native time','runtime_ratio')
    figure(memory.assign(mib=memory.peak_traced_bytes/(1024**2)).drop_duplicates(['engine','n','m','arch']),
           'mib','Peak traced allocation (MiB)','memory_by_size')
    accuracy=accepted[accepted.seed.notna()].groupby(['type','arch','n','m']).agg(
        steps=('reference_steps','sum'),matches=('matches','sum')).reset_index()
    accuracy=accuracy.assign(pct=100*accuracy.matches/accuracy.steps,engine='Type '+accuracy.type)
    figure(accuracy,'pct','Exact transitions (%)','transition_accuracy',log=False)
    assert (rec.matches==rec.reference_steps).all() and rec.terminal_stable.all()
    assert rec.final_match.all() and not rec.violation_steps.any()
    sweep=unchanged[unchanged.seed.notna()]
    assert len(sweep)==396 and sweep.accepted.sum()==216
    assert sweep[sweep.type=='A'].accepted.sum()==36
    in_envelope=sweep[sweep.accepted & sweep.n.le(33) & sweep.m.le(32)]
    assert (in_envelope.matches==in_envelope.reference_steps).all()
    for case,step in [('34x2-sum_priority-4c',34),('2x33-host_square-4c',1)]:
        original_failures=json.loads((OUT/'unchanged_weight_failures.json').read_text())
        observed=[r for r in original_failures if r['case']==case]
        assert len(observed)==2 and all(r['step']==step for r in observed)
    assert {'float32','float64'}==set(rec.dtype)
    assert len(pd.read_csv(OUT/'mlp_input_probes.csv').query("status=='rejected'"))==15
    (OUT/'experiment_validation.log').write_text(
        'Validated original API acceptance, 33×32 parity, both counterexamples, '
        'supported dtypes, MLP limit and every Type C transition and terminal state.\n')
    (OUT/'accuracy_by_size.csv').write_text(accuracy.drop(columns='engine').to_csv(index=False))
    report(accepted,timing,memory,accuracy)


def report(accepted,timing,memory,accuracy):
    def fmt(arch,n,m):
        rows=accuracy[(accuracy.arch==arch)&(accuracy.n==n)&(accuracy.m==m)]
        return ' / '.join(f'{r.type} {r.matches:,}/{r.steps:,}' for r in rows.itertuples())
    tables=['| Workloads × hosts | Conflict-aware | Capacity-aware | Interference-aware |',
            '|---|---:|---:|---:|']
    for n,m in SIZES:
        tables.append(f'| {n}×{m} | '+' | '.join(fmt(a,n,m) for a in NAMES)+' |')
    perf=['| Size | Variant | Neural time | Native time | Ratio | Neural peak | Encoded state |',
          '|---|---|---:|---:|---:|---:|---:|']
    for r in timing[(timing.arch=='4c')&timing.engine.str.startswith('attention')].itertuples():
        b=memory[(memory.engine==r.engine)&(memory.case==r.case)&(memory.arch==r.arch)].iloc[0]
        perf.append(f'| {r.n}×{r.m} | {r.engine[-1]} | {r.end_to_end_ns/1e6:,.1f} ms | '
                    f'{r.end_to_end_ns/r.relative_to_native/1e6:,.2f} ms | {r.relative_to_native:.1f}× | '
                    f'{b.peak_traced_bytes/2**20:.2f} MiB | {b.state_bytes/2**20:.2f} MiB |')
    m25=timing.query("engine=='mlp' and arch=='4c'").iloc[0]
    mm=memory.query("engine=='mlp' and arch=='4c'").iloc[0]
    base=timing.query("engine=='attention_A' and arch=='4c'").iloc[0]
    last=timing.query("engine=='attention_C' and arch=='4c' and n==128 and m==128").iloc[0]
    ctr=accepted[accepted.seed.notna() & accepted.type.eq('C')]
    dead=ctr[ctr.reference_status.eq('dead_end')]
    planted=ctr[ctr.witness_verified]
    body=f"""# Phase 9 scalability results

The original Phase 4C coefficients support **33 workloads and 32 hosts** uniformly under the original discrete resource and pair-cost contract after widening the external token axes. The public encoder still accepts at most **32×32**. A 34-workload, two-host fixture exposes a weighted priority overflow in both float32 and float64. A two-workload, 33-host fixture shows a corrupted squared-host channel even though the final decoded placement matches. Phase 4A and 4B use the same host-square gate. With at most 32 hosts, their workload axes reached 128 in this experiment.

## Correctness and termination

Each cell counts exact transitions out of oracle transitions across six seeded scenarios and both dtypes. A means original API, B means widened token axes with the original coefficients, and C means separately reprogrammed coefficients. All oversized Type A cases were rejected at encoding. The dedicated adversarial counterexamples are recorded separately. Exactness includes pointer, status, assignment, squared assignment, balances where applicable and all five Phase 4C host diagnostics. A missed step after an early neural stop contributes to the oracle denominator.

{chr(10).join(tables)}

The Type C seeded tests included {len(planted)} runs with independently validated feasibility witnesses. Of those, {int(planted.valid_complete.sum())} completed and {int(planted.dead_end_agreement.sum())} agreed with a native greedy dead end. Across all seeded Type C runs, {len(dead)} matched native dead ends and {int(ctr.violation_steps.sum())} decoded steps violated constraints. Feasibility witnesses and greedy completion measure different things. The resource case can be infeasible under its capacity projection, and the two-workload dead-end fixture has an explicit alternative valid placement.

The fixed rejection and host priority constants explain the large-input failures in exact arithmetic. Float32 and float64 cover the designed 128×128 envelope for Type C. Float16 remains unsupported and rounds distinct priorities and half-unit conflict bonuses into ties. An additional float32 rank lookup probe illustrates the loss of the unit margin at much larger IDs. No result establishes unbounded scaling. The optional 256-workload experiment was omitted after evaluating all prescribed sizes.

## CPU time and memory

Timing uses one unconstrained fixture for each size and variant, three warmed repeats, float64, and single-threaded BLAS. The seeded correctness sweep uses one instance per category and size, and the dtype runs reuse each instance. Peak allocation was traced in a separate run. Failed traces do not contribute to speed comparisons. Values are specific to these inputs and the recorded CPU/runtime environment.

{chr(10).join(perf)}

The 128×128 Type C interference circuit used {last.relative_to_native:.1f}× native time versus {base.relative_to_native:.1f}× at 32×32 under Type A. The dense peer score bank grows as N³ per recurrence. Host-dependent conflict and interference work grows as MN². At the matched 32×32 baseline the padded MLP took {m25.end_to_end_ns/1e6:.1f} ms and peaked at {mm.peak_traced_bytes/2**20:.2f} MiB. Its original 32-slot reductions and rival matrix reject wider axes. Attention can reuse its projection matrices more flexibly, while the measured dense evaluator continues to incur substantial CPU and memory overhead.

## Manuscript recommendation

Include Phase 9 as a bounded scalability result. Report the unchanged-weight generalization at 33×32 and on restricted larger instances together with the 34-workload priority and 33-host square counterexamples. Present exact execution at 128×128 as evidence that the programming method can be applied at a larger fixed domain. Report the Type C hashes and coefficient changes alongside the unchanged-weight results. These data strengthen the claim about expressivity and expose the current evaluator's CPU cost. They support no efficiency extrapolation beyond the tested configurations.

Reproduce from the project root with `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python outputs/phase9/run_phase9.py original`, then run the same command with `reprogrammed` and execute `outputs/phase9/summarize_phase9.py` with `PYTHONPATH=src`. See the archived seed manifests, model hashes, precision probes and regression log.
"""
    (OUT/'phase9_report.md').write_text(body)


if __name__=='__main__':
    main()
