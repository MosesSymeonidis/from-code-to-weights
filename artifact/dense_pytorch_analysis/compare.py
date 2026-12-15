"""Reproduce the dense-versus-archived analysis using qualified complete cells."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'implementation'))
from analyze import aggregate, bootstrap, collect, export, read
from common import MANIFEST, digest, write_json

ENGINES = ('torch', 'torch-dense', 'C2-1', 'C3-1')
LABEL = dict(zip(ENGINES, ('Direct PyTorch (compact)', 'Direct PyTorch (dense)', 'S2', 'S3')))
COMPARISONS = (('torch-dense', 'torch'), ('C2-1', 'torch-dense'), ('C3-1', 'torch-dense'))
METRICS = ('total_ns', 'prepared_ns', 'prepared_forward_ns', 'pack_ns', 'readout_ns',
           'throughput', 'peak_gpu_bytes', 'input_bytes')


def key(row):
    return row['n'], row['m'], row['batch'], row['engine']


def matched_ratio(numerator, denominator, count, seed):
    """Resample matched cohorts jointly and rounds separately for each session."""
    rng = np.random.default_rng(seed)
    n, rounds = numerator.shape
    cohorts = rng.integers(n, size=(count, n, 1))
    indexes = [rng.integers(rounds, size=(count, n, rounds)) for _ in range(2)]
    top = np.median(numerator[cohorts, indexes[0]], axis=(1, 2))
    bottom = np.median(denominator[cohorts, indexes[1]], axis=(1, 2))
    return float(np.median(numerator) / np.median(denominator)), *map(float, np.quantile(top / bottom, [.025, .975]))


def comparison_rows(raw, qualified, samples):
    index = {(*key(r), r['cohort'], r['round']): r for r in raw}

    def values(cell, engine, metric):
        rows = [[index[(*cell, engine, c, r)] for r in range(MANIFEST['rounds'])]
                for c in range(MANIFEST['cohorts'])]
        if metric == 'throughput':
            return np.array([[1e9 * cell[2] / r['total_ns'] for r in cohort] for cohort in rows])
        return np.array([[r[metric] for r in cohort] for cohort in rows])

    for cell in sorted({k[:3] for k in qualified}):
        for top, bottom in COMPARISONS:
            if not all((*cell, e) in qualified for e in (top, bottom)):
                continue
            for metric in METRICS:
                num, den = (values(cell, e, metric) for e in (top, bottom))
                seed = int(digest([cell, top, bottom, metric])[:16], 16)
                ratio, low, high = matched_ratio(num, den, samples, seed)
                yield dict(zip(('n', 'm', 'batch'), cell)) | dict(
                    numerator=top, denominator=bottom, metric=metric, ratio=ratio, low=low,
                    high=high, method='matched-cohort independent-round hierarchical bootstrap')


def plots(output, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    specs = {'total_ns': ('End-to-end latency (ms)', 1e6),
             'prepared_ns': ('Prepared-input latency (ms)', 1e6),
             'pack_ns': ('Packing and upload (ms)', 1e6),
             'peak_gpu_bytes': ('Peak GPU allocation (MiB)', 2**20)}
    dims = [tuple(d) for d in MANIFEST['dimensions']]
    for batch in MANIFEST['batches']:
        for metric, (label, divisor) in specs.items():
            fig, ax = plt.subplots(figsize=(3.5, 2.45), layout='constrained')
            for j, (engine, marker, gray) in enumerate(zip(ENGINES, ('o', 's', '^', 'D'), ('0.2', '0', '0.48', '0.62'))):
                points = [summary.get((*d, batch, engine)) for d in dims]
                x = np.arange(len(dims)) + (j - 1.5) * .10
                y = np.array([r[metric] / divisor if r else np.nan for r in points])
                bounds = np.array([[r[f'{metric}_{side}'] / divisor if r else np.nan for r in points]
                                   for side in ('low', 'high')])
                err = np.maximum(0, np.array([y - bounds[0], bounds[1] - y]))
                short = ('Compact', 'Dense', 'S2', 'S3')[j]
                ax.errorbar(x, y, yerr=err, marker=marker, markersize=3, label=short,
                            color=gray, linestyle=('-', '--', '-.', ':')[j], linewidth=.8, capsize=1.5)
            ax.set(yscale='log', ylabel=label, title=f'Algorithm C, batch {batch}')
            ax.set_xticks(range(len(dims)), [f'{n}×{m}' for n, m in dims], rotation=42, ha='right')
            ax.grid(axis='y', color='.88', linewidth=.5)
            ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.13), ncol=4, frameon=False,
                      fontsize=7, handlelength=1.5, columnspacing=.8)
            fig.savefig(output / f'{metric}-batch-{batch}.pdf')
            plt.close(fig)


def tables(output, summary, gates):
    for batch in MANIFEST['batches']:
        rows = [r'\begin{tabular}{@{}lrrrr@{}}', r'\hline',
                r'$N\!\times\!M$ & Compact & Dense & S2 & S3 \\', r'\hline']
        for n, m in MANIFEST['dimensions']:
            cells = []
            for engine in ENGINES:
                k = (n, m, batch, engine)
                row = summary.get(k)
                if row:
                    cells.append(f"{row['total_ns'] / 1e6:.3g}")
                elif gates.get(k) == {'memory_guard'}:
                    cells.append(r'\textsc{Mem}')
                else:
                    cells.append('--')
            rows.append(f'${n}\\times{m}$ & ' + ' & '.join(cells) + r' \\')
        rows.extend([r'\hline', r'\end{tabular}'])
        (output / f'latency-batch-{batch}.tex').write_text('\n'.join(rows) + '\n')



def ratio_tables(output, ratios):
    prepared = {(r['n'], r['m'], r['batch'], r['numerator'], r['denominator']): r
                for r in ratios if r['metric'] == 'prepared_forward_ns'}
    for batch in MANIFEST['batches']:
        rows = [r'\begingroup', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
                r'\begin{tabular}{@{}lccc@{}}', r'\hline',
                r'$N\!\times\!M$ & Dense/Compact & S2/Dense & S3/Dense \\', r'\hline']
        for n, m in MANIFEST['dimensions']:
            cells = []
            for top, bottom in COMPARISONS:
                item = prepared.get((n, m, batch, top, bottom))
                if item is None:
                    cells.append('--')
                else:
                    point, low, high = (item[k] for k in ('ratio', 'low', 'high'))
                    cells.append(rf'\shortstack{{{point:.2f} \\ {{\scriptsize [{low:.2f}, {high:.2f}]}}}}')
            rows.append(rf'${n}\times{m}$ & ' + ' & '.join(cells) + r' \\')
        rows.extend([r'\hline', r'\end{tabular}', r'\endgroup'])
        (output / f'prepared-forward-ratios-batch-{batch}.tex').write_text('\n'.join(rows) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('history', type=Path)
    parser.add_argument('dense', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--partial', action='store_true', help='Render available qualified cells during execution')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    old_scopes = list(collect(args.history).values())
    new_scopes = list(collect(args.dense).values())
    if len(old_scopes) != 1 or len(new_scopes) != 1:
        raise ValueError('Each input must contain one execution scope')
    old = [r for r in old_scopes[0] if r[1]['policy'] == 'C']
    new = new_scopes[0]
    archived = {r[0].name: r for r in old}
    for path, cfg, _ in new:
        old_path, old_cfg, _ = archived[cfg['archived_config_id']]
        reference = read(old_path / 'scenarios.json')
        assert digest(reference) == cfg['archived_reference_sha256']
        assert reference == read(path / 'scenarios.json')
        for field in ('n', 'm', 'batch', 'cohort', 'payload_id', 'source_sha256',
                      'seed', 'warmups', 'rounds', 'cohorts', 'memory_gib', 'device'):
            assert cfg[field] == old_cfg[field], field
        assert cfg['engines'] == ['torch-dense'] and cfg['device'] == 'cuda'
        if not args.partial:
            assert (path / 'correctness-complete.json').exists()
            assert (path / 'performance-complete.json').exists()
    if not args.partial:
        assert len(new) == len(old) == 120
        assert len({cfg['archived_config_id'] for _, cfg, _ in new}) == 120

    samples = MANIFEST['bootstrap']
    records = [aggregate(source, samples) for source in (old, new)]
    gates, raw, stats = ([row for record in records for row in record[i] if row['engine'] in ENGINES]
                         for i in (0, 1, 3))
    if not args.partial:
        assert all(g['status'] in {'pass', 'memory_guard'} and g['timing_status'] is None
                   for g in gates if g['engine'] == 'torch-dense')
    for row in stats:
        for column in list(row):
            if column.startswith('speedup_vs_'):
                del row[column]
    for row in [*gates, *raw, *stats]:
        row['session'] = 'extension' if row['engine'] == 'torch-dense' else 'archived'
    summary = {key(r): r for r in stats}
    for cell, row in summary.items():
        cell_raw = [r for r in raw if key(r) == cell]
        for metric in ('compile_first_tick_ns', 'compiler_backend_ns'):
            by_cohort = {}
            for r in sorted(cell_raw, key=lambda x: x['round']):
                if r.get(metric) is not None:
                    by_cohort.setdefault(r['cohort'], [r[metric]])
            if len(by_cohort) == MANIFEST['cohorts']:
                seed = int(digest([cell, metric])[:16], 16)
                central, lo, hi = bootstrap([by_cohort[c] for c in sorted(by_cohort)], samples, seed)
                row.update({metric: central, f'{metric}_low': lo, f'{metric}_high': hi})
    if not args.partial:
        dense_gates = [g for g in gates if g['engine'] == 'torch-dense']
        dense_timings = [r for r in raw if r['engine'] == 'torch-dense']
        passed = {g['config_id'] for g in dense_gates if g['status'] == 'pass'}
        for cfg in passed:
            assert {r['round'] for r in dense_timings if r['config_id'] == cfg} == set(range(5)), cfg
        assert len(dense_timings) == len(passed) * 5
        assert all(r['config_id'] in passed for r in dense_timings)
        assert all(all(r[k] is not None and r[k] > 0 for k in METRICS if k != 'throughput')
                   for r in dense_timings)
        assert all(any(r['config_id'] == cfg and r['compile_first_tick_ns'] is not None
                       and r['compiler_backend_ns'] is not None for r in dense_timings) for cfg in passed)
    ratios = list(comparison_rows(raw, summary, samples))
    statuses = {}
    for g in gates:
        statuses.setdefault(key(g), set()).add(g['timing_status'] or g['status'])
    for filename, rows in (('performance.csv', stats), ('comparisons.csv', ratios),
                           ('raw_timings.csv', raw), ('correctness.csv', gates)):
        export(args.output / filename, rows)
    plots(args.output, summary)
    tables(args.output, summary, statuses)
    ratio_tables(args.output, ratios)
    env_new, env_old = new[0][1]['env'], old[0][1]['env']
    differences = {k: {'archived': env_old.get(k), 'dense': env_new.get(k)}
                   for k in sorted(env_new.keys() | env_old.keys()) if env_new.get(k) != env_old.get(k)}
    metadata = dict(archived_environment=env_old, dense_environment=env_new,
                    compared_cohorts=len(new), bootstrap_samples=samples, confidence_level=.95, environment_differences=differences,
                    completed_cells=dict(Counter(r['engine'] for r in stats)),
                    gate_status=dict(Counter(g['status'] for g in gates if g['engine'] == 'torch-dense')),
                    exclusions=[dict(zip(('n', 'm', 'batch', 'engine'), k)) | {'status': sorted(v)}
                                for k, v in sorted(statuses.items()) if v != {'pass'}])
    write_json(args.output / 'metadata.json', metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
