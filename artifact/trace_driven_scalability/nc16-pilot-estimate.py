"""Summarize the nc16 pilot and quantify runtime extrapolation sensitivity."""
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median
import sys


def main(snapshot):
    logs = snapshot / 'logs'
    phase_wall = {}
    for size in ('small', 'medium'):
        for phase in ('correctness', 'performance'):
            pointer = logs / f'pilot-{size}-{phase}.latest'
            path = logs / (Path(pointer.read_text().strip()).name + '.log')
            minutes, seconds = re.search(r'^real\s+(\d+)m([\d.]+)s', path.read_text(), re.M).groups()
            phase_wall[size, phase] = 60 * int(minutes) + float(seconds)
    results = snapshot / 'results/t4-azure'
    cells = defaultdict(list)
    for path in results.glob('*/round-*.json'):
        config = json.loads((path.parent / 'config.json').read_text())
        if (config['n'], config['m'], config['batch']) not in {(16, 16, 1), (64, 32, 32)}:
            continue
        row = json.loads(path.read_text())
        cells[config['policy'], config['n'], row['engine']].append(row)
    if len(cells) != 20 or any(len(rows) != 25 for rows in cells.values()):
        raise ValueError('The two fully paired pilot subsets must be complete.')
    medium = {}
    for (policy, n, engine), rows in sorted(cells.items()):
        total, prepared, pack = [median(row[key] for row in rows) for key in ('total_ns', 'prepared_ns', 'pack_ns')]
        peak = max(row['peak_gpu_bytes'] or 0 for row in rows)
        print(f'{policy} {n:3} {engine:6} e2e={total/1e6:9.3f} ms  peak={peak/2**20:8.2f} MiB')
        if n == 64:
            # One cohort: five prepared and E2E rounds, extra preparation for the
            # prepared measurement, and three warm-ups.
            recurrent = (5 * total + 8 * (prepared + pack)) / 1e9
            medium[policy, engine] = recurrent

    cells_by_scope = [json.loads(line) for line in (logs / 'matrix.jsonl').read_text().splitlines()]
    constant = scaled = 0.0
    for cell in cells_by_scope:
        n, m, batch = [cell[key] for key in ('n', 'm', 'batch')]
        for engine, planned in cell['estimated_bytes'].items():
            if planned > 8 * 2**30:
                continue
            base = 5 * medium[cell['policy'], engine]
            weighted = cell['policy'] == 'C' and engine in ('C2-1', 'C3-1')
            ticks = n / 64
            work = ticks * batch / 32 * (m / 32) * ((n + m) / 96 if weighted else ticks)
            constant += base * ticks
            scaled += base * max(ticks, work)

    # Residual includes process/import overhead, compilation and correctness.
    # Treat it as fixed in these scenarios. Large-case correctness can grow.
    medium_timing = 5 * sum(medium.values())
    residual_per_cohort = (phase_wall['medium', 'correctness'] +
                           phase_wall['medium', 'performance'] - medium_timing) / 10
    residual = residual_per_cohort * 240
    print('Pilot wall seconds:', {f'{a}-{b}': t for (a, b), t in phase_wall.items()})
    print(f'Fixed two-phase overhead projection: {residual/3600:.2f} hours')
    print(f'Tick-only timing scenario: {(residual+constant)/3600:.2f} total hours')
    print(f'Operation-scaled timing scenario: {(residual+scaled)/3600:.2f} total hours')
    print('These scenarios hold correctness and compile overhead fixed per cohort. '
          'Large cases can exceed both estimates.')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
