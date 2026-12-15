"""Submit one architecture-only exploratory request using the historical isolation."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'outputs/construction_v2'))
from engine import call, reference_text

GUIDANCE = {
    'A': 'Explore an incremental incompatibility state and packed host indices. Explain initialization, update, first-feasible selection and exact domain.',
    'B': 'Explore incremental incompatibility and residual resource state. Cover exact resource fits and conflicts jointly.',
    'C': 'Explore host-local histograms over the eight residue classes of tx and rx. Retain the exact directional mod-8 costs and activation. Give an exact path for arbitrary incomplete pair observations, and explicit eligibility, feasibility and tie logic.',
}


def run(algorithm, attempt):
    directory = HERE / f'pilot-{algorithm}-architecture-r{attempt}'
    directory.mkdir()
    manifest = json.loads((HERE / 'EXPERIMENT_MANIFEST.json').read_text())
    profile = json.loads((HERE / 'original-profile-r2/profile.json').read_text())
    checkpoint = manifest['original_checkpoints'][algorithm]
    weighted_source = 'outputs/phase10b/replication/weighted_assisted_architecture.py'
    source = weighted_source if algorithm == 'C' else 'outputs/phase10/circuit.py'
    benchmark = [row for row in profile['profiles'] if row['algorithm'] == algorithm]
    prompt = f"""Design an exploratory representation-aware recurrent neural circuit for Algorithm {algorithm}.
This is the architecture stage only. Supply a typed JSON graph specification with shape and dtype of each
persistent state and node, parameter names/shapes without numerical values, initial state, a recurrence,
readout, and supported domains, followed by any exactness invariants. Use symbolic parameter slots in
affine/ReLU arithmetic. List fixed representation operations, mask/routing primitives and any fallback
separately. No gradient training or substitute conventional scheduler. Match reference scheduling state,
status, resource balances, deterministic host choices and absorbing ticks for arbitrary workload order.
Minimize input/intermediate storage and redundant work. {GUIDANCE[algorithm]}

Reference code:
{reference_text()}

Original architecture:
{(ROOT / source).read_text()}

Original coefficient checkpoint:
{(ROOT / checkpoint['path']).read_text()}

Profiling evidence (NumPy FP64, preparation measured separately from fixed-clock loop, readout excluded):
{json.dumps(benchmark)}

Historical Azure uses cost(i,j,h) = (tx[i,h] + rx[j,h]) mod 8 and cost(j,i,h) with i and j swapped.
Both terms are integer sums over prior residents. Preserve the threshold and fallback contracts.
"""
    reply, info = call(prompt, directory, 'architecture')
    result = dict(algorithm=algorithm, host=socket.gethostname(), pid=os.getpid(),
                  status='response_received' if reply and not info['exit_code'] else 'execution_failed',
                  **info)
    if reply:
        (directory / 'architecture_reply.txt').write_text(reply + '\n')
    temporary = directory / 'outcome.tmp'
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(directory / 'outcome.json')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('algorithm', choices=GUIDANCE)
    run(parser.parse_args().algorithm)
