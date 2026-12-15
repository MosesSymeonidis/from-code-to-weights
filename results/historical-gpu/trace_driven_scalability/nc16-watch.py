"""Mirror the detached nc16 run and log completed phase transitions locally."""
from collections import Counter
import fcntl
import json
from pathlib import Path
import subprocess
import time


HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / 'evidence/t4-nc16'
REMOTE = 'msymeo03@10.16.27.33:benchpilot-trace-t4/'
SSH = 'ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10'
STAGES = ('through-64', '128-small-batch', '128-large-batch', '256-small-batch', '256-large-batch')
PHASES = [f'{stage}-{mode}' for stage in STAGES for mode in ('correctness', 'performance')]


def mirror(source, target):
    subprocess.run(['rsync', '-a', '--timeout=30', '--exclude=active.json', '--exclude=.lock',
                    '-e', SSH, REMOTE + source + '/',
                    str(SNAPSHOT / target) + '/'], check=True)


def counters():
    results = SNAPSHOT / 'results/t4-azure'
    return {
        'correctness_complete': len(list(results.glob('*/correctness-complete.json'))),
        'performance_complete': len(list(results.glob('*/performance-complete.json'))),
        'timings': len(list(results.glob('*/round-*.json'))),
        'gates': Counter(json.loads(p.read_text())['status'] for p in results.glob('*/gate-*.json')),
        'timing_failures': Counter(json.loads(p.read_text())['status'] for p in results.glob('*/failure-*.json')),
    }


def record(logs, previous):
    states = {}
    finished = False
    changed = False
    for phase in [*PHASES, 'sweep']:
        pointer = logs / f'{phase}.latest'
        if not pointer.exists():
            continue
        attempt = Path(pointer.read_text().strip()).name
        marker = logs / f'{attempt}.exit'
        if not marker.exists() or not marker.read_text().strip():
            continue
        status = int(marker.read_text())
        states[phase] = status
        if attempt not in previous:
            totals = counters()
            checkpoint = f'- nc16 {attempt} exited {status}. Cumulative Azure counters: `{json.dumps(totals)}`.'
            with (HERE / 'PROGRESS.md').open('a') as progress:
                progress.write(checkpoint + '\n')
            with (SNAPSHOT / 'watch-recorded.txt').open('a') as ledger:
                ledger.write(attempt + '\n')
            previous.add(attempt)
            changed = True
        if phase == 'sweep':
            finished = True
    if changed:
        pending = next((phase for phase in PHASES if states.get(phase) != 0), None)
        next_action = (f'Inspect `logs/{pending}.latest` and the live tmux phase before any restart.'
                       if pending else 'Verify witness and final Azure analysis outputs.')
        path = HERE / 'RESUME_PROMPT.md'
        start, end = '<!-- nc16 phase checkpoint -->', '<!-- end nc16 phase checkpoint -->'
        before, separator, after = path.read_text().partition(start)
        tail = after.partition(end)[2] if separator else ''
        block = f'{start}\n\nLatest mirrored phase statuses: `{json.dumps(states)}`. {next_action}\n\n{end}'
        path.write_text(f'{before.rstrip()}\n\n{block}{tail.rstrip()}\n')
    return finished


def main():
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    with (SNAPSHOT / '.watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = SNAPSHOT / 'watch-recorded.txt'
        previous = set(ledger.read_text().splitlines()) if ledger.exists() else set()
        while True:
            try:
                mirror('logs', 'logs')
                mirror('trace_driven_scalability/results', 'results')
                mirror('trace_driven_scalability/analysis', 'analysis')
                if record(SNAPSHOT / 'logs', previous):
                    return
            except subprocess.CalledProcessError as exc:
                print(f'Mirror retry after exit {exc.returncode}', flush=True)
            time.sleep(60)
            time.sleep(60)


if __name__ == '__main__':
    main()
