"""Convert cohort results into auditable CSV, compact tables and grayscale PDF figures."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from common import MANIFEST, digest, write_json


def read(path):
    return json.loads(path.read_text())


def export(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def bootstrap(values, count, seed):
    """Pointwise percentile interval. Resample cohorts, then paired rounds within cohort."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, float)
    n, rounds = values.shape
    cohorts = rng.integers(n, size=(count, n, 1))
    indices = rng.integers(rounds, size=(count, n, rounds))
    central = float(np.median(values))
    if n < 2:
        return central, None, None
    samples = np.median(values[cohorts, indices], axis=(1, 2))
    low, high = map(float, np.quantile(samples, [.025, .975]))
    return central, low, high


def collect(results):
    buckets = defaultdict(list)
    for path in sorted(results.glob('*/config.json')):
        cfg = read(path)
        keys = ('source', 'source_sha256', 'device', 'payload_id', 'seed', 'env', 'code',
                'rounds', 'cohorts', 'warmups', 'memory_gib', 'compile_cpu')
        scope = {k: cfg[k] for k in keys}
        buckets[digest(scope)].append((path.parent, cfg, scope))
    return buckets


def aggregate(records, samples):
    groups = defaultdict(list)
    gates, raw, cases = [], [], []
    for root, cfg, scope in records:
        label = {k: cfg[k] for k in ('policy', 'n', 'm', 'batch', 'cohort')}
        label['config_id'] = root.name
        scenario_path = root / 'scenarios.json'
        if scenario_path.exists():
            cases.extend(label | {'lane': i} | row for i, row in enumerate(read(scenario_path)['cases']))
        group = (cfg['policy'], cfg['n'], cfg['m'], cfg['batch'])
        groups[group].append((root, cfg))
        for path in sorted(root.glob('round-*.json')):
            raw.append(label | read(path))
        for name in cfg['engines']:
            label_name = name.replace(':', '-')
            gate, failure = (root / f'{prefix}-{label_name}.json' for prefix in ('gate', 'failure'))
            gate_failure = root / 'correctness-failure.json'
            timing_failure = root / 'performance-failure.json'
            row = read(gate) if gate.exists() else {
                'engine': name, 'status': read(gate_failure)['status'] if gate_failure.exists() else 'pending'}
            if (not failure.exists() and timing_failure.exists()
                    and not (root / 'performance-complete.json').exists()):
                failure = timing_failure
            gates.append(label | row | {'timing_status': read(failure)['status'] if failure.exists() else None})
    output = []
    for group, cohort_data in sorted(groups.items()):
        policy, n, m, batch = group
        expected_rounds = cohort_data[0][1]['rounds']
        # The largest compatible engine selection is a separate suite if selections differ.
        if len({tuple(cfg['engines']) for _, cfg in cohort_data}) != 1:
            raise ValueError(f'Conflicting engine selections for group {group}; use separate result directories')
        if len({cfg['cohort'] for _, cfg in cohort_data}) != len(cohort_data):
            raise ValueError(f'Duplicate cohort records for {group}; use separate result directories')
        engine_names = cohort_data[0][1]['engines']
        matrix = defaultdict(dict)
        for root, cfg in cohort_data:
            if not (root / 'performance-complete.json').exists():
                continue
            for name in engine_names:
                label = name.replace(':', '-')
                gate = root / f'gate-{label}.json'
                if ((root / f'failure-{label}.json').exists() or not gate.exists() or
                        read(gate)['status'] != 'pass'):
                    continue
                paths = [root / f'round-{i}-{label}.json' for i in range(expected_rounds)]
                if all(p.exists() for p in paths):
                    matrix[name][cfg['cohort']] = [read(p) for p in paths]

        for name, cohorts in matrix.items():
            if len(cohorts) != cohort_data[0][1]['cohorts']:
                continue
            summary = dict(policy=policy, n=n, m=m, batch=batch, engine=name, cohorts=len(cohorts),
                           complete_cohort_design=len(cohorts) == cohort_data[0][1]['cohorts'], rounds=expected_rounds)
            seed = int(digest([group, name])[:16], 16)
            for column in ('total_ns', 'prepared_ns', 'pack_ns', 'forward_ns', 'readout_ns',
                           'stream_ns', 'peak_gpu_bytes', 'input_bytes', 'prepared_forward_ns',
                           'prepared_peak_gpu_bytes'):
                values = [[r.get(column) for r in rows] for _, rows in sorted(cohorts.items())]
                if all(v is not None for row in values for v in row):
                    stat, low, high = bootstrap(values, samples, seed)
                    summary.update({column: stat, f'{column}_low': low, f'{column}_high': high})
            throughput = [[1e9 * batch / r['total_ns'] for r in rows] for _, rows in sorted(cohorts.items())]
            stat, low, high = bootstrap(throughput, samples, seed)
            summary.update(throughput=stat, throughput_low=low, throughput_high=high)
            for baseline in ('c', 'torch'):
                baseline_cohorts = matrix.get(baseline, {})
                if len(baseline_cohorts) != cohort_data[0][1]['cohorts']:
                    continue
                paired = [[base['total_ns'] / run['total_ns'] for base, run in zip(baseline_cohorts[i], cohorts[i])]
                          for i in sorted(cohorts.keys() & baseline_cohorts.keys())]
                if paired:
                    label = f'speedup_vs_{baseline}'
                    stat, low, high = bootstrap(paired, samples, seed)
                    summary.update({label: stat, f'{label}_low': low, f'{label}_high': high,
                                    f'{label}_cohorts': len(paired)})
            for key in ('compile_first_tick_ns', 'compiler_backend_ns'):
                observations = [r[key] for rows in cohorts.values() for r in rows if r.get(key) is not None]
                summary[key] = float(np.median(observations)) if observations else None
            output.append(summary)
    return gates, raw, cases, output


def scenario_summary(cases):
    groups = defaultdict(list)
    for row in cases:
        key = tuple(row[k] for k in ('policy', 'n', 'm', 'batch', 'stratum'))
        groups[key].append(row)
    result = []
    for key, rows in sorted(groups.items()):
        selected = [r for r in rows if 'mean_abs_error' in r]
        summary = dict(zip(('policy', 'n', 'm', 'batch', 'stratum'), key))
        summary.update(scenarios=len(rows), success_rate=float(np.mean([r['success'] for r in rows])),
                       mean_executed_steps=float(np.mean([r['steps'] for r in rows])))
        if selected:
            def peak_load(row, field):
                return max(value / capacity for value, capacity in zip(row[field], row['capacity_fraction'])
                           if capacity > 0)

            available = [r for r in selected if any(r['capacity_fraction'])]
            if available:
                summary.update(mean_scaled_offered_load=float(np.mean(
                                   [peak_load(r, 'scaled_offered_fraction') for r in available])),
                               mean_quantized_offered_load=float(np.mean(
                                   [peak_load(r, 'quantized_offered_fraction') for r in available])))
            summary.update(mean_absolute_quantization_error=float(np.mean([r['mean_abs_error'] for r in selected])),
                           max_absolute_quantization_error=max(r['max_abs_error'] for r in selected),
                           clipping=sum(r['clipping'] for r in selected),
                           raw_individually_infeasible=sum(r['raw_individually_infeasible'] for r in selected),
                           quantized_individually_infeasible=sum(r['quantized_individually_infeasible'] for r in selected),
                           raw_feasible_at_first_failure=sum(r.get('raw_can_place_first_failed_arrival', False)
                                                             for r in selected))
        result.append(summary)
    return result


def figures(directory, gates, summary):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'legend.frameon': False})
    plots = (
        ('latency', 'total_ns', 'End-to-end latency (ms)', 1e6, True),
        ('memory', 'peak_gpu_bytes', 'Peak GPU allocation (GiB)', 1024**3, True),
        ('throughput', 'throughput', 'Throughput (scenarios/s)', 1, True),
        ('speedup-c', 'speedup_vs_c', 'Paired speedup over C', 1, True),
        ('speedup-torch', 'speedup_vs_torch', 'Paired speedup over PyTorch', 1, True),
    )
    styles = ('-o', '--s', ':^', '-.D', '-v', '--P')
    for policy, batch in sorted({(r['policy'], r['batch']) for r in gates}):
        rows = [r for r in summary if (r['policy'], r['batch']) == (policy, batch)]
        checks = [r for r in gates if (r['policy'], r['batch']) == (policy, batch)]
        shapes = sorted({(r['n'], r['m']) for r in checks})
        engines = sorted({r['engine'] for r in rows})
        tick_labels = [f'{n}×{m}' for n, m in shapes]
        for name, key, ylabel, divisor, log in plots:
            if not any(key in r for r in rows):
                continue
            fig, ax = plt.subplots(figsize=(3.5, 2.45), layout='constrained')
            for ix, engine in enumerate(engines):
                points = {(r['n'], r['m']): r for r in rows if r['engine'] == engine and key in r}
                if not points:
                    continue
                ys = [points.get(shape, {}).get(key, np.nan) / divisor for shape in shapes]
                shift = .065 * (ix - (len(engines) - 1) / 2)
                xs = np.arange(len(shapes)) + shift
                line, = ax.plot(xs, ys, styles[ix % len(styles)], color=str(.12 + .12*(ix % 6)),
                                linewidth=.9, markersize=3, label=engine)
                for x, shape in zip(xs, shapes):
                    p = points.get(shape, {})
                    if p.get(f'{key}_low') is not None:
                        ax.vlines(x, p[f'{key}_low']/divisor, p[f'{key}_high']/divisor,
                                  color=line.get_color(), linewidth=.6)
            ax.set(xticks=range(len(shapes)), xticklabels=tick_labels, xlabel='Workloads × hosts', ylabel=ylabel)
            ax.set_xlim(-.45, len(shapes)-.55)
            ax.tick_params(axis='x', labelrotation=35)
            if log:
                ax.set_yscale('log')
            ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(.5, 1))
            fig.savefig(directory / f'{policy}-{batch}-{name}.pdf')
            plt.close(fig)

        if rows:
            for engine in engines:
                selected = [next((r for r in rows if r['engine'] == engine and (r['n'], r['m']) == shape), {})
                            for shape in shapes]
                fig, ax = plt.subplots(figsize=(3.5, 2.35), layout='constrained')
                bottom = np.zeros(len(shapes))
                for key, gray, label in [('pack_ns', '.72', 'Pack/upload'), ('forward_ns', '.25', 'Execution'),
                                         ('readout_ns', '.52', 'Readout')]:
                    part = np.array([r.get(key, 0) / 1e6 for r in selected])
                    ax.bar(range(len(shapes)), part, bottom=bottom, color=gray, label=label)
                    bottom += part
                ax.set(xticks=range(len(shapes)), xticklabels=tick_labels, xlabel='Workloads × hosts',
                       ylabel='Median stage latency (ms)')
                ax.tick_params(axis='x', labelrotation=35)
                ax.set_xlim(-.55, len(shapes)-.45)
                ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(.5, 1))
                fig.savefig(directory / f'{policy}-{batch}-{engine}-stages.pdf')
                plt.close(fig)

        check_engines = sorted({r['engine'] for r in checks})
        fig, ax = plt.subplots(figsize=(3.5, .25*len(check_engines) + 1.15), layout='constrained')
        for y, engine in enumerate(check_engines):
            for x, shape in enumerate(shapes):
                states = Counter(r['status'] for r in checks if r['engine'] == engine and (r['n'], r['m']) == shape)
                passed = states.get('pass', 0)
                total = sum(states.values())
                if total:
                    ax.scatter(x, y, marker='o' if passed == total else 'x', color=str(.15 + .65*(1-passed/total)), s=16)
                    ax.annotate(f'{passed}/{total}', (x, y), xytext=(0, 4), textcoords='offset points',
                                ha='center', fontsize=5)
        ax.set(xticks=range(len(shapes)), xticklabels=tick_labels, yticks=range(len(check_engines)),
               yticklabels=check_engines, xlabel='Workloads × hosts', ylim=(-.6, len(check_engines)-.3))
        ax.tick_params(axis='x', labelrotation=35)
        fig.savefig(directory / f'{policy}-{batch}-correctness.pdf')
        plt.close(fig)


def latex(directory, gates, summary):
    def row(*values):
        return ' & '.join(str(v).replace('_', r'\_') for v in values) + r' \\' + '\n'

    statuses = defaultdict(Counter)
    for gate in gates:
        statuses[(gate['policy'], gate['engine'])][gate['status']] += 1
    with (directory / 'correctness.tex').open('w') as stream:
        stream.write(r'\begingroup\small\setlength{\tabcolsep}{3pt}' + '\n')
        stream.write(r'\begin{tabular}{@{}llrrrr@{}}' + '\n')
        stream.write(row('Policy', 'Engine', 'Pass', 'Wrong', 'Guard', 'Other'))
        for (policy, engine), counts in sorted(statuses.items()):
            ok, wrong, guard = counts['pass'], counts['incorrect'], counts['memory_guard']
            stream.write(row(policy, engine, ok, wrong, guard, sum(counts.values())-ok-wrong-guard))
        stream.write(r'\end{tabular}\endgroup' + '\n')

    for policy in sorted({r['policy'] for r in summary}):
        with (directory / f'{policy}-performance.tex').open('w') as stream:
            stream.write(r'\begingroup\small\setlength{\tabcolsep}{3pt}' + '\n')
            stream.write(r'\begin{tabular}{@{}llrr@{}}' + '\n')
            stream.write(row('Shape/batch', 'Engine', 'Latency (ms)', 'vs. C'))
            by_engine = defaultdict(list)
            for record in summary:
                if record['policy'] == policy:
                    by_engine[record['engine']].append((record['n'], record['m'], record['batch']))
            smallest = min(min(shapes) for shapes in by_engine.values())
            largest = {max(shapes) for shapes in by_engine.values()}
            for shape in sorted({smallest} | largest):
                for r in [x for x in summary if x['policy'] == policy and (x['n'], x['m'], x['batch']) == shape]:
                    text = f'{r["total_ns"]/1e6:.3g}'
                    if r['total_ns_low'] is not None:
                        interval = f'[{r["total_ns_low"]/1e6:.3g}, {r["total_ns_high"]/1e6:.3g}]'
                        text = rf'\shortstack[r]{{{text}\\{{{interval}}}}}'
                    speed = f'{r["speedup_vs_c"]:.3g}' if 'speedup_vs_c' in r else '--'
                    stream.write(row(f'{shape[0]}x{shape[1]}/{shape[2]}', r['engine'], text, speed))
            stream.write(r'\end{tabular}\endgroup' + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--bootstrap', type=int, default=MANIFEST['bootstrap'])
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error('Bootstrap count must be positive')
    buckets = collect(args.results)
    if not buckets:
        parser.error('No result configurations found')
    for key, records in buckets.items():
        scope = records[0][2]
        prefix = f'{scope["source"]}-{scope["device"]}-{key[:10]}'
        target = args.output / prefix
        target.mkdir(parents=True, exist_ok=True)
        gates, raw, cases, summary = aggregate(records, args.bootstrap)
        for name, data in zip(('gates', 'raw_timings', 'scenarios', 'performance'), (gates, raw, cases, summary)):
            export(target / f'{name}.csv', data)
        export(target / 'scenario_summary.csv', scenario_summary(cases))
        write_json(target / 'analysis.json', scope | {'bootstrap_resamples': args.bootstrap})
        figures(target, gates, summary)
        latex(target, gates, summary)
        print(f'{target}: {len(gates)} gates, {len(raw)} timings, {len(summary)} performance groups')


if __name__ == '__main__':
    main()
