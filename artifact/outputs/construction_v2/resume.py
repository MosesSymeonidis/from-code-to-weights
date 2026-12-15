"""Restart the frozen runner after transient service outages."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
from time import sleep

from progress import load, save

ROOT = Path(__file__).resolve().parent


def run():
    delay = 60
    state = ROOT/'resumption.json'
    while True:
        with (ROOT/'run_progress.log').open('a') as log:
            result = subprocess.run([sys.executable,'-B',str(ROOT/'run.py'),'pilot_then_final'],
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode != 75:
            code = result.returncode
            if code == 0:
                for script in ('audit.py','export_details.py','export_cases.py','summarize.py'):
                    code = subprocess.run([sys.executable,'-B',str(ROOT/script)]).returncode
                    if code:
                        break
            save(state, dict(exit_code=code, next_retry=None))
            return code
        ledger=load(ROOT/'progress.json')
        if any('usage or rate limit' in (row['reason'] or '')
               for row in ledger['trials'].values() if row['status']=='interrupted'):
            delay=max(delay,900)
        retry=datetime.now(timezone.utc)+timedelta(seconds=delay)
        save(state,dict(exit_code=75,next_retry=retry.isoformat(),phase=ledger['phase']))
        print(f"Runner checkpointed after a service interruption. Next attempt at {retry.isoformat()}.",flush=True)
        sleep(delay)
        delay=min(delay*2,1800)


if __name__ == '__main__':
    raise SystemExit(run())
