"""Atomic trial ledger and recovery of immutable completed rounds."""
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from threading import RLock
from time import time

LOCK = RLock()
RETRY = 'interruption_reason'


def stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def load(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def save(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def interruption(folder, stage, record):
    if record.get(RETRY):
        return record[RETRY]
    if record.get('exit_code', 0) == 124 or (record.get('usage') and not record.get('exit_code')):
        return None
    events = folder / f'{stage}_events.jsonl'
    for line in events.read_text().splitlines() if events.exists() else ():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get('type') in ('error', 'turn.failed'):
            message = str(event.get('message', event.get('error', ''))).lower()
            if any(word in message for word in ('usage limit', 'quota', 'insufficient credits', 'rate limit')):
                return 'Codex usage or rate limit'
    return 'Agent infrastructure error or missing telemetry'


def archive(folder, stage):
    files = [p for p in folder.glob(f'{stage}_*') if p.is_file()]
    if not files:
        return
    root = folder / 'interrupted_attempts'
    root.mkdir(exist_ok=True)
    target = root / str(time_ns())
    target.mkdir()
    for path in files:
        path.rename(target / path.name)


from time import time_ns


class Ledger:
    def __init__(self, root, design, cohorts):
        self.root, self.design = root, design
        self.path = root / 'progress.json'
        self.data = load(self.path) or {'trials': {}}
        for cohort, work in cohorts.items():
            for trial in work:
                key = f"{cohort}/{trial['trial']}"
                old = self.data['trials'].setdefault(key, {})
                old.update(trial, id=key, cohort=cohort, algorithm=trial['policy'][-1].upper(),
                           methodology=trial['method'], trial_number=trial['replicate'],
                           random_seed=design['randomization_seed'] + (cohort == 'final'))
                self.refresh(cohort, trial)
        self.commit()

    def commit(self):
        self.data['phase'] = next((cohort for cohort in ('pilot', 'final')
                                   if any(t['cohort'] == cohort and t['status'] in
                                          ('pending', 'running', 'interrupted')
                                          for t in self.data['trials'].values())), 'finished')
        self.data['updated_at'] = stamp(time())
        save(self.path, self.data)

    def refresh(self, cohort, work, running=None, reason=None, commit=False):
        with LOCK:
            row = self.data['trials'][f"{cohort}/{work['trial']}"]
            folder = self.root / cohort / 'logs' / work['trial']
            rounds = self.design['rounds']
            previous = row.get('status')
            checkpoints = {stage: load(folder / f'{stage}_record.json') for stage in rounds}
            records = [r for r in checkpoints.values() if r is not None]
            attempts = list((folder / 'interrupted_attempts').glob('*/*_prompt.txt'))
            archived = [load(p) for p in (folder / 'interrupted_attempts').glob('*/*_record.json')]
            all_records = records + archived
            first_bad = next((stage for stage, r in checkpoints.items()
                              if r is not None and interruption(folder, stage, r)), None)
            done = load(folder / 'construction.json')
            result = load(folder / 'private_verification.json')
            stage = next((s for s, r in checkpoints.items() if r is None or s == first_bad), 'private_verification')
            status = 'pending'
            if first_bad is not None:
                status, reason = 'interrupted', interruption(folder, first_bad, checkpoints[first_bad])
            elif done and (not done['selected'] or result):
                success = result and all(result[f'holdout_{dtype}'].get('exact_cases') == 160
                                         for dtype in ('float64', 'float32'))
                status, stage = ('completed' if success else 'failed'), 'finished'
                if not success:
                    exhausted = any(r.get('error') in ('timeout', 'token limit exceeded') for r in records)
                    reason = 'holdout mismatch' if result else 'budget exhausted' if exhausted else 'no valid construction'
            elif records or previous in ('running', 'interrupted'):
                status, reason = 'interrupted', reason or 'Runner exited before the next checkpoint'
            if running:
                status, stage = 'running', running
            elif reason and status == 'pending':
                status = 'interrupted'
            usage = Counter()
            for r in all_records:
                usage.update(r.get('usage', {}))
            times = [r['start_epoch'] for r in all_records if 'start_epoch' in r]
            start = row.get('started_at') or (stamp(min(times)) if times else stamp(time()) if running else None)
            end = row.get('completed_at')
            if status in ('completed', 'failed') and not end:
                source = folder / ('private_verification.json' if result else 'construction.json')
                end = stamp(source.stat().st_mtime)
            row.update(status=status, current_stage=stage, started_at=start, completed_at=end,
                       attempts=max(row.get('attempts', 0), int(bool(start)) + len(attempts)),
                       round_attempts=len(list(folder.glob('*_prompt.txt'))) + len(attempts),
                       tokens=dict(usage), agent_execution_s=round(sum(r.get('elapsed_s', 0) for r in all_records), 4),
                       reason=reason, logs=str(folder.relative_to(self.root)),
                       checkpoints={s: str((folder / f'{s}_record.json').relative_to(self.root))
                                    for s, r in checkpoints.items() if r is not None},
                       results=[str((folder / name).relative_to(self.root)) for name in
                                ('construction.json', 'frozen.json', 'private_verification.json')
                                if (folder / name).exists()])
            if commit:
                self.commit()
