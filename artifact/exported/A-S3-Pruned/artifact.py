"""Offline inspection, circuit execution and archival replay entry points."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / 'circuits/registry.json'


def read(path):
    return json.loads((ROOT / path).read_text())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def verify_hash(path, expected):
    actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'Frozen SHA-256 mismatch: {path}')


def execute(entry, item):
    verify_hash(entry['implementation'], entry['implementation_sha256'])
    verify_hash(entry['record_file'], entry['record_sha256'])
    if entry.get('digest_kind') == 'file SHA-256':
        verify_hash(entry['original_source'], entry['historical_digest'])
    a = entry['algorithm']
    if entry['method'] == 'S3-Opt':
        sys.path.insert(0, str(ROOT / 'representation_aware_synthesis'))
        import torch
        import batched_pilots as backend
        from check_batched_pilots import banks
        from evaluate_pilots import reference
        from pilot_backend import decode

        torch.set_num_threads(1)
        structured = 'factors' in item
        step = backend.transition(a, structured, *banks(a), integer_commit=True)
        with torch.no_grad():
            states = backend.run(backend.pack([item], a, structured), a, structured, step, trace=True)
        observed = [decode(tuple(t[0] for t in state)) for state in states]
        return observed, reference(item, a, item.get('factors'))

    replay = module('correctness_replay', 'outputs/correctness_evaluation/run.py')
    from numpy_check import case, execute as native_execute, oracle
    record = read(entry['record_file'])[entry['record_index']]
    if item['policy'] != record['policy']:
        raise ValueError(f"Expected policy {record['policy']}")
    example = case(item)
    model = replay.numpy_model(record)
    if entry['digest_kind'] == 'runtime circuit digest':
        assert model.circuits.digest() == entry['historical_digest']
    observed, absorbing = native_execute(example, record['name'], model, full=True)
    if not absorbing:
        raise ValueError('Terminal state was unstable')
    return observed, oracle(example)


def trials():
    with (ROOT / 'outputs/construction_v2/final/trials.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for method in ('PA', 'PM', 'S1', 'S2', 'S3'):
        group = [r for r in rows if r['method'] == method]
        result[method] = dict(trials=len(group), success=sum(r['outcome']=='success' for r in group),
                              median_agent_seconds=statistics.median(float(r['agent_execution_wall_s']) for r in group),
                              median_output_tokens=statistics.median(int(r['output_tokens']) for r in group))
    assert len(rows) == 75
    assert sum(result[m]['success'] for m in ('PA','PM')) == 26
    assert sum(result[m]['success'] for m in ('S1','S2','S3')) == 45
    with (ROOT / 'outputs/phase10b/synthesis_replications.csv').open() as stream:
        numeric = list(csv.DictReader(stream))
    formal = [r for r in numeric if r['arm'] not in ('F1','F2')]
    assert len(formal) == 45 and len(numeric) == 55
    assert all(r['success'] == 'True' for r in numeric)
    return dict(construction=result, numerical=dict(formal=len(formal), exact=len(formal),
                formal_proposals=sum(int(r['proposals']) for r in formal),
                additional_feedback_trials=len(numeric)-len(formal), total_proposals=sum(int(r['proposals']) for r in numeric),
                failed_candidates=sum(int(r['failed_candidates']) for r in numeric)))


def measurement_audit(data):
    counts = Counter()
    paths = data / 's3opt-final'
    with gzip.open(paths / 'canonical-treatment-raw.jsonl.gz', 'rt') as stream:
        for line in stream:
            counts[json.loads(line)['record']['type']] += 1
    assert (counts['timing'], counts['gate']) == (55430,11089)
    with (paths / 'configuration-statistics.jsonl').open() as stream:
        rows = [r for r in map(json.loads, stream) if r['platform']=='T4' and r['baseline']=='frozen-inductor']
    assert Counter(r['configuration'][1] for r in rows) == dict(A=71,B=60,C=68)
    structured = [r for r in rows if r['configuration'][1]=='C' and r['structured']]
    assert len(structured) == 15
    output = dict(timing_records=counts['timing'], gate_records=counts['gate'], configuration_count=len(rows))
    for a in ('A','B'):
        output[f'{a}_resident_over_S3'] = round(statistics.median(
            r['ratios']['resident_ns'][0] for r in rows if r['configuration'][1]==a),2)
    output['structured_C_memory_over_S3'] = round(statistics.median(
        r['ratios']['incremental_cuda_bytes'][0] for r in structured),2)
    assert list(output.values())[-3:] == [1.71,1.54,56.60]
    return output


def figures(source, destination):
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        import pandas as pd
        trials_file = path / 'trials_extended.csv'
        trials = pd.read_csv(ROOT / 'outputs/construction_v2/final/trials.csv')
        trials['uncached_input_tokens'] = trials['input_tokens'] - trials['cached_input_tokens']
        trials.to_csv(trials_file,index=False)
        for folder, script, arguments in (
            ('final','manuscript/plot_final_figures.py',[str(source.resolve() / 's3opt-final')]),
            ('construction','construction_paper_update/plot_construction.py',
             [str(trials_file)]),
        ):
            temp = path / folder
            (temp / 'figures').mkdir(parents=True)
            file = temp / Path(script).name
            shutil.copyfile(ROOT / script,file)
            subprocess.run([sys.executable,str(file),*arguments],cwd=temp,check=True)
            for table in temp.glob('construction_*.csv'):
                shutil.copyfile(table,destination / table.name)
            for plot in (temp / 'figures').glob('*'):
                shutil.copyfile(plot,destination / plot.name)
    publication_tables(source,destination)
    synthesis_figure(destination)
    historical_figures(source,destination)


def publication_tables(source, destination):
    report = module('revised_report', 's3opt-revised/report.py')
    report.HERE = destination
    archive = defaultdict(list)
    with (source / 's3opt-audit/records.jsonl').open() as stream:
        for record in map(json.loads, stream):
            if record['selected']:
                row = record['record']
                if row['suite'] == 'azure' and (row['n'],row['m']) == (64,64):
                    archive[tuple(row[field] for field in report.KEYS)].append(row)
    for filename, designs in (('table3.tex', [('A',32),('B',32),('C',32)]),
                              ('table-supplement-b128.tex', [('B',128)])):
        results = []
        for a,b in designs:
            samples = {m: [report.complete_method(archive['azure',a,64,64,b,c],m)
                           for c in range(5)] for m in report.method_set(a,True)}
            for method, groups in samples.items():
                assert all(len(group)==5 for group in groups)
                metrics = [report.metric(groups,f) for f in report.FIELDS[:3]]
                scaled = [v/d if v is not None else None for v,d in zip(metrics,(1e6,1e6,2**20))]
                ci = None if method=='s3-opt-inductor' else report.paired(groups,samples['s3-opt-inductor'],'end_to_end_ns')
                results.append((a,b,method,scaled,ci))
        report.tex_table(filename,'Matched trace-driven performance','tab:replay',results)
        def numeric_rows(path):
            return [line.strip() for line in path.read_text().splitlines() if line.startswith(('A &','B &','C &'))]
        assert numeric_rows(destination / filename) == numeric_rows(source / 's3opt-final' / filename)


def synthesis_figure(destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with (ROOT / 'outputs/phase10b/synthesis_replications.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['arm'] not in ('F1','F2')]
    fig, axes = plt.subplots(1,3,figsize=(6,2.4),sharey=True,layout='constrained')
    for a,ax in zip('abc',axes):
        groups = [[int(r['coefficient_modifications']) for r in rows if r['policy']=='4'+a and r['strategy']==m]
                  for m in ('S1','S2','S3')]
        assert list(map(len,groups)) == [5,5,5]
        for position, group in enumerate(groups,1):
            offsets = [-.10,-.05,0,.05,.10]
            ax.scatter([position+o for o in offsets],group,s=13,color='black')
            ax.hlines(statistics.median(group),position-.2,position+.2,color='black')
        ax.set_xticks([1,2,3],['S1','S2','S3'])
        ax.set_title(f'Algorithm {a.upper()}')
    axes[0].set_ylabel('Modified coefficients')
    fig.savefig(destination / 'coefficient_modifications.pdf')
    plt.close(fig)



def historical_figures(source, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    field = ROOT / 'outputs/manuscript_evaluation/plot_data/04_neural_comparison_paired_cpu.csv'
    with field.open() as stream:
        samples = list(csv.DictReader(stream))
    fig,ax = plt.subplots(figsize=(3.8,2.4),layout='constrained')
    for offset, baseline, label, marker, expected in (
        (-.12,'attention','PA','o',[1.49,2.04,7.18]),(.12,'mlp','PM','s',[1.24,1.31,3.07]),
    ):
        for index,a in enumerate('abc'):
            ratios = [float(r['speedup']) for r in samples if r['policy']=='4'+a and r['baseline']==baseline]
            assert len(ratios) == (8 if a=='c' else 6)
            median = statistics.median(ratios)
            assert round(median,2) == expected[index]
            ax.scatter([index+offset]*len(ratios),ratios,marker=marker,s=15,color='black',label=label if index==0 else None)
            ax.hlines(median,index+offset-.09,index+offset+.09,color='black')
    ax.set_xticks(range(3),list('ABC'))
    ax.set_ylabel('Baseline / synthesized latency')
    ax.legend(frameon=False)
    fig.savefig(destination / 'cpu_neural_speedup.pdf')
    plt.close(fig)

    subset = defaultdict(list)
    gates = set()
    profiles = {}
    with gzip.open(source / 's3opt-final/canonical-treatment-raw.jsonl.gz','rt') as stream:
        for record in map(json.loads,stream):
            row = record['record']
            if record['platform']!='T4' or not record['closed'] or row.get('suite')!='phase11' or row.get('cohort')!=0:
                continue
            key = tuple(row.get(field) for field in ('algorithm','n','m','batch','method','session'))
            if row['type']=='gate' and row['exact']:
                gates.add(key)
            elif row['type']=='timing' and row['batch']==1:
                subset[key].append(row)
            elif row['type']=='profile' and (row['n'],row['m'],row['batch'])==(32,32,8):
                profiles[row['algorithm'],row['method']] = row['kernel_launches']
    medians = {}
    for key,rows in subset.items():
        a,n,m,_,method,_ = key
        if key in gates and sorted(row['repetition'] for row in rows)==list(range(5)) and n==m:
            medians[a,n,method] = statistics.median(row['end_to_end_ns']/1e6 for row in rows)
    methods = ('python','c','direct','frozen-inductor','s3-opt-inductor')
    labels = ('Python','Optimized C','Direct PyTorch','S3','S3-Opt')
    fig,axes = plt.subplots(3,1,figsize=(3.55,4),sharex=True,layout='constrained')
    for a,ax,expected in zip('ABC',axes,[(10.97,6.66),(11.30,7.68),(33.04,42.44)]):
        assert tuple(round(medians[a,32,m],2) for m in methods[-2:]) == expected
        for method,label,marker in zip(methods,labels,'os^PX'):
            k = ('dense-gather-inductor' if a=='C' else 'plain-inductor') if method=='direct' else method
            ax.plot(range(3),[medians[a,n,k] for n in (8,16,32)],marker=marker,label=label)
        ax.set_yscale('log')
        ax.set_title(f'Algorithm {a}',loc='left',fontsize=8)
    axes[0].legend(ncol=3,fontsize=6,frameon=False)
    axes[-1].set_xticks(range(3),['8×8','16×16','32×32'])
    fig.supylabel('End-to-end latency (ms)')
    fig.savefig(destination / 'single_end_to_end_all.pdf')
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(3.55,2.6),layout='constrained')
    for index,(method,label) in enumerate(zip(
        ('frozen-eager','frozen-inductor','s3-opt-eager','s3-opt-inductor'),
        ('S3 eager','S3 compiled','S3-Opt eager','S3-Opt compiled'),
    )):
        ax.bar([i+(index-1.5)*.19 for i in range(3)],[profiles[a,method] for a in 'ABC'],width=.18,label=label)
    ax.set_yscale('log')
    ax.set_ylabel('GPU kernel launches')
    ax.set_xticks(range(3),list('ABC'))
    ax.legend(ncol=2,fontsize=7,frameon=False)
    fig.savefig(destination / 'compilation.pdf')
    plt.close(fig)


def correctness_records(source):
    base = source / 'outputs/correctness_evaluation'
    result = {}
    for backend in ('numpy','cuda'):
        rows, states, configs = 0,0,set()
        for path in [base / f'{backend}_balanced_raw.jsonl.gz',
                     *sorted((base / 'extension').glob(f'*/{backend}_balanced_raw.jsonl.gz'))]:
            with gzip.open(path,'rt') as stream:
                for r in map(json.loads,stream):
                    assert all(r['checks'].values()) and r['gold']==r['observed']
                    configs.add((r['policy'],r['model']))
                    rows += 1
                    states += len(r['gold'])
        assert (len(configs),rows,states) == (15,4500,88500)
        result[backend] = dict(configurations=len(configs),exact_evaluations=rows,exact_states=states)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('list')
    sub.add_parser('trials')
    entries = read(REGISTRY)
    for name in ('inspect','run','verify'):
        p = sub.add_parser(name)
        p.add_argument('id', choices=list(entries)+(['all'] if name=='verify' else []))
        if name != 'inspect':
            p.add_argument('--input', type=Path, help='JSON scenario instead of the archived default')
    p = sub.add_parser('export', help='Export and verify one self-contained frozen circuit')
    p.add_argument('id', choices=list(entries)+['all'])
    p.add_argument('destination', type=Path)
    for name in ('measurements','figures','correctness-records'):
        p = sub.add_parser(name)
        p.add_argument('research_data', type=Path)
        if name=='figures':
            p.add_argument('destination', type=Path)
    args = parser.parse_args()
    if args.command=='list':
        print('\n'.join(entries))
    elif args.command=='trials':
        print(json.dumps(trials(),indent=2))
    elif args.command=='measurements':
        print(json.dumps(measurement_audit(args.research_data),indent=2))
    elif args.command=='correctness-records':
        print(json.dumps(correctness_records(args.research_data),indent=2))
    elif args.command=='figures':
        figures(args.research_data,args.destination)
    elif args.command=='export':
        exporter = module('circuit_package', 'circuits/package.py')
        if args.id == 'all':
            args.destination.mkdir(parents=True, exist_ok=True)
            existing = [key for key in entries if (args.destination / key).exists()]
            if existing:
                parser.error("Refusing to overwrite: " + ", ".join(existing))
            print(json.dumps([exporter.export_circuit(ROOT, key, args.destination / key)
                              for key in entries], indent=2))
        else:
            print(json.dumps(exporter.export_circuit(ROOT, args.id, args.destination), indent=2))
    elif args.command=='inspect':
        print(json.dumps(entries[args.id],indent=2))
    else:
        for key in entries if args.id=='all' else [args.id]:
            entry = entries[key]
            if args.input:
                item = json.loads(args.input.read_text())
            else:
                item = read(entry['example'])
            observed, expected = execute(entry,item)
            if args.command=='verify':
                if observed != expected:
                    raise SystemExit(f'{key}: trajectory mismatch')
                print(f'{key}: {len(expected)} states exactly matched')
            else:
                print(json.dumps(dict(id=key,observed=observed,reference=expected,exact=observed==expected),indent=2))


if __name__=='__main__':
    main()
