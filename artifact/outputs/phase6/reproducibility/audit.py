"""Recompute the manuscript's quantitative claims from archived artifacts."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean,median
import sys

root=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
out=root/'outputs/phase6'
sys.path.insert(0,str(root/'src'))
import numpy as np
from bp_wsp.evaluation import HASHES, MODELS, paired_interval
from bp_wsp.wsp.interference_verification import cases

archive={}
for phase in ('audit','phase3','phase4a','phase4b','phase4c','phase5'):
    for path in sorted((root/'outputs'/phase).iterdir()):
        if not path.is_file():
            continue
        raw=path.read_bytes()
        archive[str(path.relative_to(root))]=hashlib.sha256(raw).hexdigest()
        if path.suffix=='.json':
            json.loads(raw)
        elif path.suffix=='.csv':
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    assert None not in row,path
        elif path.suffix=='.md':
            raw.decode()
for path in sorted([*root.glob('src/**/*.py'),*root.glob('tests/*.py'),*root.glob('docs/*.md'),
                    root/'BENCHPILOT_LOOPEDWSP_CODEX_PLAN.md',root/'CODEX_FIRST_PROMPT.md',root/'pyproject.toml']):
    contents=path.read_bytes()
    if path.suffix=='.py':
        compile(contents,str(path),'exec')
    archive[str(path.relative_to(root))]=hashlib.sha256(contents).hexdigest()


def rows(phase,name):
    with (root/'outputs'/phase/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


claims=[]
def record(claim,phase,file,selection,value,scope):
    claims.append(dict(claim=claim,artifact=f'outputs/{phase}/{file}',selection=selection,value=value,scope=scope))

manifest=json.loads((root/'outputs/audit/manifest.json').read_text())
for file,digest in manifest['artifacts'].items():
    assert archive[f'outputs/audit/{file}']==digest
assert len(rows('audit','inventory'))==2060
coverage=rows('audit','coverage_matrix')
assert len({r['run_id'] for r in coverage})==926
assert len({(r['run_id'],r['instance']) for r in coverage if r['verified']=='True'})==12
record('BenchPilot trial keys and candidate comparisons','audit','coverage_matrix.csv',
       'Distinct run_id; verified=True deduplicated by (run_id, instance)','926 trial keys; 12 candidates','Audit labels are candidates')
candidate=json.loads((root/'outputs/phase4c/benchpilot_candidate_evidence.json').read_text())
assert len(candidate)==12 and not any(r['admitted'] for r in candidate)
record('Admitted empirical weights','phase4c','benchpilot_candidate_evidence.json','admitted=True','0/12','Targeted candidate review')
assert len(rows('phase3','baseline_results'))==60
record('Phase 3 baseline runs','phase3','baseline_results.csv','all rows','60','15 scenarios × 4 methods')

for phase,field in [('phase4a','matching_steps'),('phase4b','matches'),('phase4c','matches')]:
    data=rows(phase,'correctness_results')+rows(phase,'generalization_results')
    for dtype in sorted({r.get('dtype','float64') for r in data}):
        filtered=[r for r in data if r.get('dtype','float64')==dtype]
        steps=sum(int(r['iterations']) for r in filtered)
        assert all(r['iterations']==r[field] and r['final_match']==r['termination_match']=='True' and
                   int(r['violating_steps'])==0 for r in filtered)
        for file in ('correctness_results','generalization_results'):
            selected=[r for r in rows(phase,file) if r.get('dtype','float64')==dtype]
            record('Earlier circuit regression',phase,f'{file}.csv',f'dtype={dtype}',
                   f'{sum(int(r["iterations"]) for r in selected)} exact steps; {len(selected)} final matches','Earlier split')
        assert steps=={'phase4a':3263,'phase4b':1711,'phase4c':950}[phase]

weights=json.loads((root/'outputs/phase5/frozen_weights.json').read_text())
for arch,constructor in MODELS.items():
    for dtype in ('float32','float64'):
        model=constructor(np.dtype(dtype).type)
        item=weights[f'{arch}/{dtype}']
        assert model.circuits.digest()==item['hash']==HASHES[arch]
        assert model.circuits.count==item['count']
        assert list(model.circuits.weights)==list(item['matrices'])
        assert all(w.shape==tuple(item['matrices'][k]['shape']) and str(w.dtype)==item['matrices'][k]['dtype']
                   and np.array_equal(w,item['matrices'][k]['values']) for k,w in model.circuits.weights.items())
        record('Frozen fixed coefficients','phase5','frozen_weights.json',f'{arch}/{dtype}',
               f'{item["count"]}; SHA-256 {item["hash"]}','Canonical float64 inventory')

registered=root/'outputs/phase5/scenario_manifest.json'
assert hashlib.sha256(registered.read_bytes()).hexdigest()==registered.with_name('registration.sha256').read_text().strip()
spec=json.loads(registered.read_text())['scenarios']
assert len({x['seed'] for x in spec})==1000
assert set(Counter((r['category'],r['n']) for r in spec).values())=={50}
record('Primary design','phase5','scenario_manifest.json','scenarios','1000; 50 per category × size','Related projections and dtypes reuse cases')
assert len(rows('phase5','correctness_results'))==30
held=rows('phase5','generalization_results')
assert len(held)==6000
assert all(x['matches']==x['iterations'] and x['final_match']==x['termination_match']==x['dead_end_match']=='True'
           and x['violating_steps']=='0' for x in held)
assert len({(r['case'],r['architecture'],r['dtype']) for r in held})==6000
for arch in MODELS:
    for dtype in ('float32','float64'):
        for n in (4,8,16,32,None):
            r=[x for x in held if x['architecture']==arch and x['dtype']==dtype and (n is None or int(x['n'])==n)]
            steps=sum(int(x['iterations']) for x in r)
            record('Exact transitions, final states, valid completions and violations','phase5','generalization_results.csv',
                   f'architecture={arch}; dtype={dtype}; N={n or "all"}',
                   f'{steps}/{steps} steps; {len(r)}/{len(r)} final; {sum(x["valid_complete"]=="True" for x in r)}/{len(r)} complete; 0 violations',
                   'Held-out synthetic conditions')
planted=[r for r in held if (r['architecture'],r['dtype'],r['n'],r['category'])==('4c','float64','32','B')]
witness_ids={r['name'] for r in spec if r['witness'] is not None}
assert all(r['case'] in witness_ids for r in planted)
assert len(planted)==50 and sum(r['valid_complete']=='True' for r in planted)==3
record('Avoidable greedy dead ends','phase5','generalization_results.csv',
       '4c; float64; N=32; B; cases matched to scenario_manifest.json witnesses','47/50','All cases independently witness-feasible')
legacy=rows('phase5','feasibility_analysis')
for name,p,order,_ in cases(True):
    if len(order)==32:
        assert any(sum(x[r] for x in p.demands)>sum(x[r] for x in p.capacities) for r in range(2)),name
for condition in dict.fromkeys(r['condition'] for r in legacy if r['source']=='phase4c'):
    r=[x for x in legacy if x['source']=='phase4c' and x['condition']==condition]
    assert len(r)==24
    status=Counter(x['feasibility'] for x in r)
    record('Earlier 32-workload feasibility','phase5','feasibility_analysis.csv',f'source=phase4c; condition={condition}',
           f'{dict(status)}; {sum(x["greedy_status"]=="done" for x in r)}/24 greedy complete','Paired legacy cases; bounds independently checked')

opt=rows('phase5','optimization_results')
validity={}
for method in dict.fromkeys(r['method'] for r in opt):
    r=[x for x in opt if x['method']==method]
    assert len(r)==500
    scored=[float(x['relative_gap']) for x in r if x['relative_gap']]
    assert all(float(x['relative_gap'])==(float(x['objective'])-float(x['optimum']))/max(1,abs(float(x['optimum'])))
               for x in r if x['relative_gap'])
    validity[method]={x['case']:(x['complete'],x['objective'],x['active_hosts'],x['interference']) for x in r}
    record('Optimization completion and conditional gap','phase5','optimization_results.csv',f'method={method}',
           f'{sum(x["complete"]=="True" for x in r)}/500 complete; {sum(x==0 for x in scored)}/{len(scored)} optimal; '
           f'mean gap {mean(scored):.4%}; max {max(scored):.2%}',
           'Exact-optimum subset; blank gaps excluded')
assert validity['native']==validity['circuit']

timing=rows('phase5','efficiency_results')
for arch in MODELS:
    for n in ('4','8','16','32'):
        subset=[r for r in timing if r['architecture']==arch and r['n']==n]
        source={r['case']:r for r in subset if r['engine']=='python'}
        model={r['case']:r for r in subset if r['engine']=='circuit'}
        assert source.keys()==model.keys() and len(source)==6
        assert all(r['paired_state_match']=='True' and int(r['iterations'])==int(n) and int(r['repetitions'])==5 for r in subset)
        ratios=[int(model[k]['e2e_ns'])/int(source[k]['e2e_ns']) for k in sorted(source)]
        lo,hi=paired_interval(ratios)
        values='; '.join(f'{key}={median(int(r[key]) for r in model.values()):g}' for key in
                        ('e2e_ns','compute_ns','encoding_ns','decode_ns','validation_ns','peak_traced_bytes','token_bytes'))
        record('Paired CPU runtime, interval and stage costs','phase5','efficiency_results.csv',f'{arch}; N={n}; join by case',
               f'{median(ratios):.2f}x [95% bootstrap {lo:.2f}, {hi:.2f}]; {values}',
               'Six category A pairs; case medians over five warmed repeats')
precision=[r for r in rows('phase5','precision_results') if r['dtype']=='float16']
assert len(precision)==1 and precision[0]['matches']=='0'
assert tuple(np.array([-2113,-2111],dtype=np.float16))==(-2112,-2112)
record('Float16 score collision','phase5','precision_results.csv','unsupported_priority_probe','0/1','Scalar priority probe, not a complete recurrent run')

with (out/'claims_evidence_matrix.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(claims[0]))
    w.writeheader()
    w.writerows(claims)
(out/'reproducibility'/'source_artifact_hashes.json').write_text(json.dumps(archive,indent=2)+'\n')
print(f'{len(claims)} claim checks recorded. {len(archive)} source and archive artifacts hashed.')
