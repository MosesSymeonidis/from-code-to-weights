"""Resumable CPU/CUDA experiment. Each cohort runs in a bounded subprocess."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
from random import Random
import signal
import shutil
import subprocess
import sys
from time import perf_counter_ns

from common import HERE, MANIFEST, digest, write_json
from dataset import acquire, fixture, prepare, sha_file


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--sqlite', type=Path)
    source.add_argument('--download', action='store_true')
    source.add_argument('--fixture', action='store_true')
    source.add_argument('--payload', type=Path, help='Exact cached Azure payload from the archived run')
    p.add_argument('--archive-index', type=Path, help='Archived configurations and reference trajectories')
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--output', type=Path, default=Path('results'))
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--mode', choices=['all', 'correctness', 'performance'], default='all')
    p.add_argument('--shapes', default=','.join(f'{n}x{m}' for n, m in MANIFEST['dimensions']))
    p.add_argument('--batches', default=','.join(map(str, MANIFEST['batches'])))
    p.add_argument('--policies', default='B,C')
    p.add_argument('--engines', help='Comma-separated engine names. Python is always included as the oracle.')
    p.add_argument('--cohorts', type=int, default=MANIFEST['cohorts'])
    p.add_argument('--rounds', type=int, default=MANIFEST['rounds'])
    p.add_argument('--warmups', type=int, default=MANIFEST['warmups'])
    p.add_argument('--seed', type=int, default=MANIFEST['seed'])
    p.add_argument('--timeout', type=int, default=7200, help='Per cohort phase, in seconds')
    p.add_argument('--memory-gib', type=float, default=8, help='Upper bound for planned device or host tensor allocations')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--witness', action='store_true')
    p.add_argument('--compile-cpu', action='store_true')
    p.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    return p


def names(policy, device, selected=None):
    records = [v for v in MANIFEST['models'] if v['policy'] == {'B': '4b', 'C': '4c'}[policy]]
    frozen = [v['name'] for v in records if v['label'] != 'control']
    controls = [v['name'] for v in records if v['label'] == 'control']
    default = ['python', 'c', 'torch', *frozen]
    if device == 'cpu':
        default += ['np:' + k for k in frozen + controls]
    if selected == 'torch-dense' and policy == 'C':
        return ['torch-dense']
    if selected:
        chosen = selected.split(',')
        allowed = set(default + controls + ['np:' + k for k in frozen + controls])
        return list(dict.fromkeys(['python', *(k for k in chosen if k in allowed)]))
    return default


def estimates(policy, n, m, b, engine):
    compact = 4 * b * (n*n + 3*n*m + 2*n + 2*m)
    if engine in ('python', 'c'):
        return compact, compact
    if engine == 'torch':
        return compact, compact * 4
    dense = 8*m*n*n if policy == 'C' else 0
    batch = 1 if engine.startswith('np:') else b
    static = dense * batch + 4*(batch*(n*n + 2*n*m + 2*n + 2*m) + m*m + n*n)
    # Reserve recurrent state, vmap/Inductor scratch and per-tick rival matrices.
    scratch = 64 * batch * (n*m + m*m)
    return static, static + scratch



def host_available_bytes(proc=Path('/proc/meminfo'), cgroup=Path('/sys/fs/cgroup')):
    """Use Linux availability and the visible cgroup v2 limit, if one is set."""
    available = int(next(line.split()[1] for line in proc.read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    try:
        cap = (cgroup / 'memory.max').read_text().strip()
        if cap != 'max':
            used = int((cgroup / 'memory.current').read_text())
            available = min(available, max(0, int(cap) - used))
    except FileNotFoundError:
        pass
    return available


def frozen_host_bytes(policy, n, m, lanes):
    return 8 * m * n * n * lanes if policy == 'C' else 0

def identity(path, result):
    write_json(path, result)


def setup_torch():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    from torch._inductor import config
    config.compile_threads = 1
    return torch


def hardware(device):
    import torch
    return dict(python=sys.version.split()[0], torch=torch.__version__, host=platform.node(),
                machine=platform.machine(), platform=platform.platform(),
                cpu=next((line.partition(':')[2].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                          if line.startswith('model name')), platform.processor()),
                cuda=torch.version.cuda if device == 'cuda' else None,
                gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
                gpu_bytes=torch.cuda.get_device_properties(0).total_memory if device == 'cuda' else None,
                cc=subprocess.check_output(['cc', '--version'], text=True).splitlines()[0],
                gpu_driver=subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                          capture_output=True, text=True, check=False).stdout.strip()
                if device == 'cuda' and shutil.which('nvidia-smi') else None)


def inspect_failure(expected, observed):
    for lane, (gold, actual) in enumerate(zip(expected, observed)):
        for tick, (want, got) in enumerate(zip(gold, actual)):
            if want != got:
                return dict(lane=lane, tick=tick + 1, expected=want, observed=got)
        if len(gold) != len(actual):
            return dict(lane=lane, trace_length=len(actual), expected_length=len(gold))
    if len(expected) != len(observed):
        return dict(batch=len(observed), expected_batch=len(expected))
    return None


def classify(exc, compiling):
    message = str(exc).lower()
    if isinstance(exc, MemoryError) or 'out of memory' in message or 'cannot allocate memory' in message:
        return 'oom'
    if type(exc).__name__ == 'Unsupported':
        return 'unsupported_backend'
    if compiling or type(exc).__name__ == 'BackendCompilerFailed':
        return 'compilation_failure'
    return 'runtime_failure'


def worker(spec_path):
    import gc
    from engines import IncorrectState, engine
    from scenarios import generate, penalty_witness, raw_feasibility

    task = json.loads(spec_path.read_text())
    root = spec_path.parent
    c = task['config']
    n, m, batch = c['n'], c['m'], c['batch']
    policy, device = c['policy'], c['device']
    torch = setup_torch()
    sync = torch.cuda.synchronize if device == 'cuda' else lambda: None
    clock = perf_counter_ns
    active = root / 'active.json'
    build_dir = root.parent / '.build'
    cohort = c['cohort']
    if c['witness']:
        items = [penalty_witness(n, m)]
    else:
        payload = json.loads(Path(task['payload']).read_text())
        rows = payload['cohorts'][cohort][:batch]
        items = [generate(lane[:n], m, policy, int(digest([c['seed'], n, m, cohort, i])[:16], 16), catalog=payload['catalog'],
                          case_index=cohort * c['pool_lanes'] + i) for i, lane in enumerate(rows)]

    def create(name, lanes=items):
        native = name.startswith('np:')
        compute = 'cpu' if native or name in ('python', 'c') else device
        compile_step = (device == 'cuda' or c['compile_cpu']) and name not in ('python', 'c') and not native
        return engine(name.removeprefix('np:'), policy, lanes, compute, build_dir=build_dir,
                      compile_step=compile_step, numpy=native), compile_step

    def clean(purge=False):
        gc.collect()
        if device == 'cuda' and purge:
            torch.cuda.empty_cache()

    def gate_path(name):
        return root / f'gate-{name.replace(":", "-")}.json'

    def budget(name):
        size, high = estimates(policy, n, m, batch, name)
        limit = int(c['memory_gib'] * 1024**3)
        if device == 'cpu' and policy == 'C' and name not in ('c', 'python', 'torch') and not name.startswith('np:'):
            high += 8 * batch * m * n * n
        if device == 'cuda' and name not in ('c', 'python') and not name.startswith('np:'):
            free, _ = torch.cuda.mem_get_info()
            reclaimable = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            limit = min(limit, int((free + reclaimable) * .80))
        host_needed = host_limit = 0
        if device == 'cuda' and name not in ('c', 'python', 'torch') and not name.startswith('np:'):
            uncached = sum('encoded_cost' not in vars(item) for item in items)
            host_needed = frozen_host_bytes(policy, n, m, uncached)
            if host_needed:
                host_limit = int(.80 * host_available_bytes())
        return size, high, limit, host_needed, host_limit

    def first_tick(executor, data, compile_step):
        if not compile_step:
            return None
        # The first synchronized call includes graph capture, compiler/cache and one execution.
        sync()
        start = clock()
        executor.first_tick(data)
        sync()
        return clock() - start

    with torch.inference_mode():
        if task['phase'] == 'correctness':
            pending = [name for name in c['engines'] if not gate_path(name).exists()]
            if not pending:
                return
            oracle_path = root / 'scenarios.json'
            if not oracle_path.exists():
                write_json(active, {'engine': 'python', 'phase': task['phase']})
                if gate_path('python').exists() and json.loads(gate_path('python').read_text())['status'] != 'pass':
                    for name in pending:
                        identity(gate_path(name), dict(engine=name, status='oracle_unavailable'))
                    return
                metrics, final, trace_hashes = [], [], []
                for item in items:
                    reference, _ = create('python', [item])
                    (trace,) = reference.trace()
                    outcome = trace[-1]
                    trace_hashes.append(digest(trace))
                    final.append(outcome)
                    metrics.append(item.metrics | raw_feasibility(item, outcome) |
                                   {'success': outcome[2] == 'done', 'steps': outcome[1]})
                write_json(oracle_path, dict(cases=metrics, final=final, trace_hashes=trace_hashes))
            archived = json.loads(oracle_path.read_text())
            expected = archived['trace_hashes']
            if 'archived_config_id' in c:
                for item, case in zip(items, archived['cases'], strict=True):
                    if any(digest(case[k]) != digest(v) for k, v in item.metrics.items()):
                        raise ValueError('Generated scenario metadata differs from archive')

            def compare(lane, observed):
                if digest(observed) == expected[lane]:
                    return None
                if 'archived_config_id' in c:
                    return {'error': 'Archived trace digest mismatch', 'lane': lane,
                            'observed_trace_sha256': digest(observed), 'expected_trace_sha256': expected[lane]}
                reference, _ = create('python', [items[lane]])
                mismatch = inspect_failure(reference.trace(), [observed]) or {'error': 'Trace digest mismatch'}
                return mismatch | {'lane': lane}

            def compare_batch(observed):
                if len(observed) != len(expected):
                    return dict(batch=len(observed), expected_batch=len(expected))
                for lane, trace in enumerate(observed):
                    mismatch = compare(lane, trace)
                    if mismatch:
                        return mismatch
                return None
            for name in pending:
                path = gate_path(name)
                size, peak, cap, host_needed, host_limit = budget(name)
                result = dict(engine=name, planned_input_bytes=size, budget_estimate_bytes=peak,
                              budget_limit_bytes=cap, host_staging_needed_bytes=host_needed,
                              host_staging_limit_bytes=host_limit, compile_first_tick_ns=None)
                write_json(active, {'engine': name, 'phase': task['phase']})
                if name == 'python':
                    result['status'] = 'pass'
                elif peak > cap or host_needed > host_limit:
                    result.update(status='memory_guard', memory_target='device_or_cpu' if peak > cap else 'host_staging')
                else:
                    compiling = False
                    data = None
                    try:
                        if name.startswith('np:'):
                            mismatch = None
                            for lane, item in enumerate(items):
                                instance, _ = create(name, [item])
                                (observed,) = instance.trace()
                                mismatch = compare(lane, observed)
                                if mismatch:
                                    break
                        else:
                            instance, compiling = create(name)
                            data = instance.prepare()
                            result['compile_first_tick_ns'] = first_tick(instance, data, compiling)
                            result['actual_input_bytes'] = instance.input_bytes(data)
                            compiled = compiling
                            compiling = False
                            mismatch = compare_batch(instance.check_trace(data))
                            if compiled:
                                result['compiler_backend_ns'] = instance.compiler_ns()
                            del data
                        result.update(status='incorrect' if mismatch else 'pass', mismatch=mismatch)
                    except IncorrectState as exc:
                        result.update(status='incorrect', error=str(exc))
                    except (RuntimeError, ValueError, MemoryError, subprocess.SubprocessError) as exc:
                        result.update(status=classify(exc, compiling), error=f'{type(exc).__name__}: {exc}'[:6000])
                    finally:
                        data = None
                        clean(purge=True)
                identity(path, result)
        else:
            passed = [name for name in c['engines'] if gate_path(name).exists() and
                      json.loads(gate_path(name).read_text())['status'] == 'pass' and not name.startswith('np:')]
            if not passed or not (root / 'scenarios.json').exists():
                return
            final = json.loads((root / 'scenarios.json').read_text())['final']
            rng = Random(int(digest([c['seed'], policy, n, m, batch, cohort, 'rounds'])[:16], 16))
            warmed = set()
            executors = {}
            for r in range(c['rounds']):
                for position, name in enumerate(rng.sample(passed, len(passed))):
                    label = name.replace(':', '-')
                    path = root / f'round-{r}-{label}.json'
                    if path.exists() or (root / f'failure-{label}.json').exists():
                        continue
                    size, peak, cap, host_needed, host_limit = budget(name)
                    write_json(active, {'engine': name, 'phase': task['phase']})
                    compiling = False
                    resident = result = packed = None
                    purge = False
                    gpu = device == 'cuda' and name not in ('python', 'c')
                    wait = sync if gpu else lambda: None
                    try:
                        if peak > cap or host_needed > host_limit:
                            write_json(root / f'failure-{label}.json', dict(
                                engine=name, status='memory_guard',
                                memory_target='device_or_cpu' if peak > cap else 'host_staging',
                                budget_estimate_bytes=peak, budget_limit_bytes=cap,
                                host_staging_needed_bytes=host_needed, host_staging_limit_bytes=host_limit))
                            continue
                        if name not in executors:
                            executors[name] = create(name)
                        instance, compiled = executors[name]
                        resident = instance.prepare()
                        actual_bytes = instance.input_bytes(resident)
                        compile_ns = None
                        if name not in warmed:
                            compiling = compiled
                            compile_ns = first_tick(instance, resident, compiled)
                            compiling = False
                            for _ in range(c['warmups']):
                                instance.readout(instance.forward(resident))
                                wait()
                            warmed.add(name)
                        compiler_before = instance.compiler_ns() if compiled else None
                        wait()
                        if gpu:
                            torch.cuda.reset_peak_memory_stats()
                        start = clock()
                        result = instance.forward(resident)
                        wait()
                        prepared_forward_ns = clock() - start
                        seen = instance.readout(result)
                        wait()
                        prepared_ns = clock() - start
                        prepared_peak = torch.cuda.max_memory_allocated() if gpu else None
                        del resident, result
                        resident = result = None
                        if gpu:
                            torch.cuda.reset_peak_memory_stats()
                            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        start = clock()
                        packed = instance.prepare()
                        wait()
                        forward_at = clock()
                        if gpu:
                            events[0].record()
                        result = instance.forward(packed)
                        if gpu:
                            events[1].record()
                        wait()
                        read_at = clock()
                        output = instance.readout(result)
                        wait()
                        stop = clock()
                        del packed
                        if compiled and compiler_before != instance.compiler_ns():
                            write_json(root / f'failure-{label}.json', dict(engine=name, status='recompiled_during_timing'))
                            continue
                        if digest(seen) != digest(final) or digest(output) != digest(final):
                            write_json(root / f'failure-{label}.json', dict(engine=name, status='incorrect_timed_output'))
                            continue
                        write_json(path, dict(engine=name, round=r, position=position,
                                             total_ns=stop-start, prepared_ns=prepared_ns,
                                             prepared_forward_ns=prepared_forward_ns,
                                             pack_ns=forward_at-start, forward_ns=read_at-forward_at,
                                             readout_ns=stop-read_at, compile_first_tick_ns=compile_ns,
                                             stream_ns=events[0].elapsed_time(events[1])*1e6 if gpu else None,
                                             compiler_backend_ns=compiler_before if compile_ns is not None else None,
                                             peak_gpu_bytes=torch.cuda.max_memory_allocated() if gpu else None,
                                             prepared_peak_gpu_bytes=prepared_peak, input_bytes=actual_bytes))
                    except (RuntimeError, ValueError, MemoryError, subprocess.SubprocessError) as exc:
                        status = classify(exc, compiling)
                        purge = status == 'oom'
                        write_json(root / f'failure-{label}.json',
                                   dict(engine=name, status=status, error=str(exc)[:6000]))
                    finally:
                        resident = result = packed = None
                        clean(purge=purge)
    active.unlink(missing_ok=True)


def launch(root, spec, phase, timeout, lock_fd):
    if (root / f'{phase}-complete.json').exists():
        return True
    active = root / 'active.json'
    active.unlink(missing_ok=True)
    spec_path = root / f'{phase}-spec.json'
    write_json(spec_path, spec | {'phase': phase})
    with (root / f'{phase}.log').open('ab') as log:
        proc = subprocess.Popen([sys.executable, str(HERE / 'run.py'), '--worker', str(spec_path)],
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock_fd,),
                                env=os.environ | {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                                                  'MKL_NUM_THREADS': '1'})
        try:
            code = proc.wait(timeout)
            status = 'pass' if code == 0 else 'worker_failure'
            if code == -signal.SIGKILL:
                status = 'worker_killed_possible_oom'
        except subprocess.TimeoutExpired:
            signal_group(proc)
            code = proc.returncode
            status = 'timeout'
        except KeyboardInterrupt:
            signal_group(proc)
            raise
    if status != 'pass':
        marker = json.loads(active.read_text()) if active.exists() else {}
        name = marker.get('engine')
        failure = dict(engine=name, status=status, returncode=code)
        target = root / (f'gate-{name.replace(":", "-")}.json' if phase == 'correctness' and name else
                         f'failure-{name.replace(":", "-")}.json' if name else f'{phase}-failure.json')
        if not target.exists():
            write_json(target, failure)
        print(f'{root.name} {phase} {status} {name or ""}', flush=True)
        return False
    write_json(root / f'{phase}-complete.json', {'status': 'complete'})
    return True


def signal_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def main():
    p = parser()
    opts = p.parse_args()
    if opts.worker:
        worker(opts.worker)
        return
    if opts.smoke:
        opts.fixture, opts.shapes, opts.batches = True, '16x16', '1,3'
        opts.cohorts = opts.rounds = 2
        if opts.sqlite or opts.download or opts.witness:
            p.error('--smoke uses labeled fixtures')
    shapes = list(dict.fromkeys(tuple(map(int, cell.lower().split('x'))) for cell in opts.shapes.split(',')))
    batches = list(dict.fromkeys(map(int, opts.batches.split(','))))
    policies = list(dict.fromkeys(opts.policies.split(',')))
    if opts.witness:
        policies, batches, opts.cohorts, opts.mode = ['C'], [1], 1, 'correctness'
    if any(len(s) != 2 or min(s) < 1 for s in shapes) or min(batches) < 1 or not set(policies) <= {'B', 'C'}:
        p.error('Positive NxM dimensions and batches are required, with policies B and/or C')
    if min(opts.cohorts, opts.rounds, opts.warmups, opts.timeout) < 1 or opts.memory_gib <= 0:
        p.error('Cohorts, rounds, warmups, timeout and memory budget must be positive')
    if opts.witness and any(min(s) < 2 for s in shapes):
        p.error('Witness requires at least two workloads and hosts')
    if opts.engines and 'torch-dense' in opts.engines.split(','):
        if opts.engines != 'torch-dense' or policies != ['C']:
            p.error('Select torch-dense alone with --policies C')
        if not (opts.dry_run or (opts.fixture and opts.device == 'cpu')
                or (opts.payload and opts.archive_index)):
            p.error('Azure torch-dense requires --payload and --archive-index')
    elif opts.payload or opts.archive_index:
        p.error('Archived input mode requires torch-dense')
    if opts.engines:
        valid = {name for policy in ('B', 'C') for name in names(policy, 'cpu')} | {
            row['name'] for row in MANIFEST['models']} | {'torch-dense'}
        unknown = set(opts.engines.split(',')) - valid
        if unknown:
            p.error(f'Unknown engines: {sorted(unknown)}')
    if opts.dry_run:
        for policy in policies:
            for n, m in shapes:
                for batch in batches:
                    print(json.dumps(dict(policy=policy, n=n, m=m, batch=batch,
                                          estimated_bytes={k: estimates(policy, n, m, batch, k)[1]
                                                           for k in names(policy, opts.device, opts.engines)})))
        return
    if not (opts.sqlite or opts.download or opts.fixture or opts.witness or opts.payload):
        p.error('Choose --sqlite, --download, --fixture or --witness')
    if opts.device == 'cuda':
        import torch
        if not torch.cuda.is_available():
            p.error('CUDA is unavailable. Run preflight.py --device cuda on the T4 first.')
    env = hardware(opts.device)
    width, lanes = max(shape[0] for shape in shapes), max(batches)
    if not (opts.fixture or opts.witness):
        width = max(width, max(n for n, _ in MANIFEST['dimensions']))
        lanes = max(lanes, max(MANIFEST['batches']))
    payload = (dict(source='synthetic-penalty-witness-v1') if opts.witness else
               fixture(opts.cohorts, lanes, width) if opts.fixture else
               json.loads(opts.payload.read_text()) if opts.payload else
               prepare(opts.sqlite or acquire(opts.data), opts.data, opts.cohorts, lanes, width, opts.offset, spread=True))
    payload_id = digest(payload)
    archive = json.loads(opts.archive_index.read_text()) if opts.archive_index else {}
    cache_path = (opts.payload or (opts.data / f'input-{payload_id}.json')).resolve()
    if not cache_path.exists():
        write_json(cache_path, payload)
    from engines import PHASE11, VENDOR
    sources = [*(HERE / name for name in ('run.py', 'common.py', 'scenarios.py', 'engines.py', 'dataset.py',
                                            'conventional.c', 'EXPERIMENT_MANIFEST.json')),
               *(PHASE11 / name for name in ('equations.py', 'tensor_ops.py', 'native_steps.py')),
               (VENDOR if VENDOR.exists() else HERE.parent / 'outputs/phase10b/replication') /
               'weighted_assisted_architecture.py']
    code = digest({p.name: sha_file(p) for p in sources})
    opts.output.mkdir(parents=True, exist_ok=True)
    count = missing = interrupted = 0
    for policy in policies:
        for n, m in shapes:
            for batch in batches:
                for cohort in range(opts.cohorts):
                    config = dict(n=n, m=m, batch=batch, policy=policy, cohort=cohort, device=opts.device,
                                  source=payload['source'], payload_id=payload_id, pool_lanes=lanes,
                                  pool_width=width, seed=opts.seed, memory_gib=opts.memory_gib,
                                  witness=opts.witness, compile_cpu=opts.compile_cpu, code=code, env=env,
                                  engines=names(policy, opts.device, opts.engines), rounds=opts.rounds,
                                  warmups=opts.warmups, cohorts=opts.cohorts, source_sha256=payload.get('sha256'))
                    reference = None
                    if opts.archive_index:
                        reference = archive[f'{n}x{m}/{batch}/{cohort}']
                        identity_keys = ('n', 'm', 'batch', 'policy', 'cohort', 'source',
                                         'payload_id', 'source_sha256', 'pool_lanes', 'pool_width',
                                         'seed', 'memory_gib', 'rounds', 'warmups', 'cohorts', 'witness')
                        differences = [k for k in identity_keys if config[k] != reference['config'][k]]
                        if differences:
                            raise ValueError(f'Archived design mismatch: {differences}')
                        config.update(archived_config_id=reference['id'],
                                      archived_reference_sha256=digest(reference['scenarios']))
                    key = digest(config)[:24]
                    root = (opts.output / key).resolve()
                    root.mkdir(parents=True, exist_ok=True)
                    spec = dict(config=config, payload=str(cache_path))
                    with (root / '.lock').open('a') as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        write_json(root / 'config.json', config)
                        if reference:
                            write_json(root / 'scenarios.json', reference['scenarios'])
                        if opts.mode != 'performance':
                            interrupted += not launch(root, spec, 'correctness', opts.timeout, lock.fileno())
                        if opts.mode != 'correctness':
                            if (root / 'correctness-complete.json').exists():
                                interrupted += not launch(root, spec, 'performance', opts.timeout, lock.fileno())
                            else:
                                missing += 1
                        count += 1
    print(f'Visited {count} cohort configurations in {opts.output}')
    if missing:
        print(f'{missing} cohort(s) still need correctness with the same configuration.', file=sys.stderr)
    if interrupted:
        print(f'{interrupted} cohort phase(s) interrupted. Repeat the same command to continue.', file=sys.stderr)
    return 2 if missing or interrupted else 0


if __name__ == '__main__':
    sys.exit(main())
