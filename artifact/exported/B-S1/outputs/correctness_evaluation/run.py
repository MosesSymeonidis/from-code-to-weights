"""Generate and replay the independent square panel using frozen Phase 13 circuits."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PHASE13 = HERE.parent / 'phase13'
sys.path[:0] = [str(ROOT / 'src'), *(str(HERE.parent / p) for p in
               ('phase13', 'phase10b', 'phase10', 'phase11', 'phase12', 'phase12a'))]


def scenarios(path):
    with gzip.open(path, 'rt') as stream:
        yield from map(json.loads, stream)


def generate():
    from dataset import archives, graphkey, identity, make, sha

    archive = archives()
    for index in ('archive_graphs.txt', 'archive_supplement.txt'):
        archive.update((PHASE13 / index).read_text().splitlines())
    for case in json.loads((HERE.parent / 'phase12/scenarios.json').read_text())['cases']:
        archive.add(graphkey(case['graph'], case['order'], len(case['capacities'])))

    historical = list(scenarios(PHASE13 / 'scenarios.jsonl.gz'))
    archive.update(identity(case)[0] for case in historical)
    manifest = {}
    for panel in ('balanced', 'rectangular', 'legacy_square'):
        path = HERE / f'{panel}.jsonl.gz'
        if panel == 'balanced':
            rows = []
            seen = set()
            rejected = Counter()
            for policy in ('4a', '4b', '4c'):
                for n in (8, 16, 32):
                    ordinal = 0
                    for attempt in range(10000):
                        seed = 913000000 + int(policy[-1], 16)*1000000 + n*10000 + attempt
                        row = make(policy, n, n, seed, 'mixed')
                        graph, key = identity(row)
                        if graph in archive or graph in seen:
                            rejected['archive' if graph in archive else 'within_panel'] += 1
                            continue
                        rows.append(dict(row, id=key, ordinal=ordinal))
                        seen.add(graph)
                        ordinal += 1
                        if ordinal == 100:
                            break
                    assert ordinal == 100, (policy, n)
            assert len(seen) == len({r['id'] for r in rows}) == 900 and not seen & archive
        elif panel == 'rectangular':
            rows = [r for r in historical if len(r['order']) != len(r['capacities'])]
        else:
            rows = [r for r in historical if len(r['order']) == len(r['capacities'])
                    and (r['policy'], len(r['order'])) != ('4a', 16)]
        with path.open('wb') as stream, gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as out:
            for row in rows:
                out.write((json.dumps(row, separators=(',', ':')) + '\n').encode())
        counts = Counter(f"{r['policy']}/{len(r['order'])}x{len(r['capacities'])}/{r['kind']}" for r in rows)
        manifest[panel] = dict(count=len(rows), groups=counts, sha256=sha(path))
    index = HERE / 'excluded_graphs.txt'
    index.write_text(''.join(f'{key}\n' for key in sorted(archive)))
    manifest.update(excluded_graphs=len(archive), archive_intersection=0,
                    excluded_index_sha256=sha(index), rejected=rejected,
                    models_sha256=sha(PHASE13 / 'models.json'))
    (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def numpy_model(record):
    from numpy_check import MODELS, PlacementMLP, PrunedPrefix, load, make_model

    policy, name = record['policy'], record['name']
    if name == 'attention':
        return MODELS[policy]()
    if name == 'mlp':
        return PlacementMLP(policy)
    if name == 'pruned-A':
        model = PrunedPrefix(load('A-S3v2-3'))
        assert {k: v.tolist() for k, v in model.weights.items()} == record['weights']
        return model
    return make_model(record['arch'], record['weights'])


def cuda_traces(engine, batch, gold):
    from benchmark import decode
    args, _ = engine.prepare(batch)
    states, _ = engine.execute(args, True)
    host = engine.read(states, args[2])
    traces = engine.decode(host, batch, True)
    n = len(batch[0]['order'])
    assert len(host) == 1 and len(host[0]) == n + 1
    m = len(batch[0]['capacities'])
    for lane, (item, trace, expected) in enumerate(zip(batch, traces, gold, strict=True)):
        strict = []
        errors = []
        terminal_registers = True
        terminal_diagnostic_updates = 0
        for tick, registers in enumerate(host[0]):
            values = {k: v[lane] for k, v in registers.items()}
            try:
                observed = decode(values, engine.record, item, m)
            except (AssertionError, ValueError, RuntimeError, OverflowError) as exc:
                observed = None
                errors.append(dict(tick=tick+1, error=type(exc).__name__,
                                   registers={k: v.tolist() for k, v in values.items()}))
            strict.append(observed)
            if tick and expected[tick-1][2] != 'running':
                previous = {k: v[lane] for k, v in host[0][tick-1].items()}
                if engine.record['family'] == 'attention' and item['policy'] == '4c':
                    # Weighted attention recomputes diagnostic host columns after termination.
                    terminal_diagnostic_updates += int(not values['hosts'][:, 5:10].equal(previous['hosts'][:, 5:10]))
                    values['hosts'] = values['hosts'][:, :5]
                    previous['hosts'] = previous['hosts'][:, :5]
                terminal_registers &= all(v.equal(previous[k]) for k, v in values.items())
        yield strict, terminal_registers, trace, errors, terminal_diagnostic_updates


def replay(backend, *, records=None, panels=('balanced', 'rectangular', 'legacy_square'), output=HERE):
    if backend == 'numpy':
        from numpy_check import case, execute, oracle
    else:
        import torch
        from evaluate13 import Python
        from run_controlled import FUSED, GPU
        assert torch.cuda.is_available(), 'Compiled replay requires a CUDA device'
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)
        torch._dynamo.config.cache_size_limit = 256
        torch._dynamo.config.accumulated_cache_size_limit = 1024
        info = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)
        (output / 'cuda_environment.json').write_text(json.dumps(info, indent=2) + '\n')

    if records is None:
        records = json.loads((PHASE13 / 'models.json').read_text())
    policies = {record['policy'] for record in records}
    for panel in panels:
        groups = defaultdict(list)
        for item in scenarios(HERE / f'{panel}.jsonl.gz'):
            if item['policy'] not in policies:
                continue
            groups[item['policy'], len(item['order']), len(item['capacities'])].append(item)
        with gzip.open(output / f'{backend}_{panel}_raw.jsonl.gz', 'wt', compresslevel=3) as out:
            for (policy, n, m), items in sorted(groups.items()):
                if backend == 'numpy':
                    cases = list(map(case, items))
                    expected = list(map(oracle, cases))
                else:
                    reference = Python(None, policy, 'python', 'original')
                    expected, _ = reference.execute(items, reference.prepare(items)[0], True)
                for record in records:
                    if record['policy'] != policy:
                        continue
                    name = record['name']
                    if backend == 'numpy':
                        model = numpy_model(record)
                        observed = ((*execute(c, name, model, full=True), None, [], None) for c in cases)
                    else:
                        FUSED.clear()
                        engine = GPU(record, 'optimized', None, 'cuda', True)
                        observed = (result for i in range(0, len(items), 4)
                                    for result in cuda_traces(engine, items[i:i+4], expected[i:i+4]))
                    for item, gold, (trace, stable, fast, errors, diagnostics) in zip(items, expected, observed, strict=True):
                        initial = ((-1,)*n, 0, 'running', tuple(map(tuple, item['capacities'])))
                        def decisions(states):
                            return [None if u is None or v is None else v[0][workload]
                                    if u[0][workload] != v[0][workload] else -1
                                    for workload, u, v in zip((*item['order'], item['order'][-1]),
                                                              [initial, *states], states)]
                        terminal = next(i for i, state in enumerate(gold) if state[2] != 'running')
                        checks = dict(decisions=decisions(trace) == decisions(gold),
                                      intermediate=trace[:terminal] == gold[:terminal],
                                      final=trace[terminal] == gold[terminal],
                                      terminal=bool(stable and all(s == trace[terminal] for s in trace[terminal:])),
                                      full_trace=trace == gold, fast_decoder=fast is None or fast == gold)
                        row = dict(id=item['id'], policy=policy, n=n, m=m, model=name, checks=checks,
                                   gold=gold, observed=trace, fast=fast, decode_errors=errors,
                                   terminal_diagnostic_updates=diagnostics)
                        out.write(json.dumps(row, separators=(',', ':')) + '\n')
                print(backend, panel, policy, n, m, len(items), flush=True)


def summarize():
    records = json.loads((PHASE13 / 'models.json').read_text())
    with (HERE / 'discrepancies.jsonl').open('w') as errors:
        for panel in ('balanced', 'rectangular', 'legacy_square'):
            groups = defaultdict(Counter)
            expected = {(x['policy'], len(x['order']), len(x['capacities']), r['name'], x['id'])
                        for x in scenarios(HERE / f'{panel}.jsonl.gz')
                        for r in records if r['policy'] == x['policy']}
            for backend in ('numpy', 'cuda'):
                path = HERE / f'{backend}_{panel}_raw.jsonl.gz'
                if not path.exists():
                    continue
                seen = set()
                for row in scenarios(path):
                    key = row['policy'], row['n'], row['m'], backend, row['model']
                    pair = (*key[:3], row['model'], row['id'])
                    assert pair in expected and pair not in seen
                    seen.add(pair)
                    totals = groups[key]
                    totals.update(scenarios=1, exact=int(all(row['checks'].values())),
                                  ticks=len(row['gold']),
                                  matched_ticks=sum(a == b for a, b in zip(row['gold'], row['observed'], strict=True)))
                    totals.update({k: int(v) for k, v in row['checks'].items()})
                    if not all(row['checks'].values()):
                        errors.write(json.dumps(dict(row, panel=panel, backend=backend)) + '\n')
                assert seen == expected, (panel, backend, len(seen), len(expected))
            fields = ['policy', 'n', 'm', 'backend', 'model', 'scenarios', 'exact', 'ticks', 'matched_ticks',
                      'decisions', 'intermediate', 'final', 'terminal', 'full_trace', 'fast_decoder']
            with (HERE / f'{panel}_correctness.csv').open('w') as out:
                writer = csv.writer(out)
                writer.writerow(fields)
                for key, totals in sorted(groups.items()):
                    writer.writerow([*key, *(None if k == 'fast_decoder' and key[3] == 'numpy' else totals[k]
                                            for k in fields[5:])])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('generate', 'numpy', 'cuda', 'summarize'))
    command = parser.parse_args().command
    if command in ('numpy', 'cuda'):
        replay(command)
    else:
        {'generate': generate, 'summarize': summarize}[command]()
