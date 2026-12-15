"""Replay the actual agent proposals by wave. Run from this directory."""
from argparse import ArgumentParser

from experiment import record


def wave(number):
    if 0 <= number <= 3:
        for chain, strategy, mode, arch in [
            ('A-S1','S1','structured','pair-v2'), ('A-S2','S2','structured','pair-v2'),
            ('A-S3','S3','structured','prefix-v2'), ('A-final','S1','final','pair-v2'),
        ]:
            if number == 3 and mode == 'final':
                continue  # Assignment-only feedback has reached its stopping criterion.
            patch, rules = {}, {}
            parent = f'{chain}v2-{number-1}' if number else None
            reason = 'Initialize the explicit terminal-guard variant with all coefficients zero.'
            if number == 1:
                reason = 'Empty-host legal activations and writes were zero. Activate routing and recurrent writes.'
                patch.update(legal=[1,0,0,0,0], pick=[1,-1,-1], retain=[1,1,-1], halt=[0,1,-1])
                if arch.startswith('pair'):
                    patch['rank'] = [1,1,-1,1]
                if strategy == 'S1':
                    patch['write'] = [1,1,-1]
                else:
                    rules['write'] = ['and']
            if number == 2:
                reason = ('Conflict counts stayed zero on occupied conflicting hosts. Implement a binary conjunction and veto.'
                          if mode=='structured' else 'Probe the conflict gate after incomplete final-assignment agreement.')
                patch['legal'] = [1,-1,0,0,0]
                if strategy == 'S1':
                    patch['conflict'] = [1,1,-1]
                else:
                    rules['conflict'] = ['and']
            if number == 3:
                reason = 'Activate the completion hinge and suppress dead-end on a completed schedule.'
                patch.update(complete=[1,1], absorb=[-1])
            record(f'{chain}v2-{number}','4a',strategy,mode,reason,parent=parent,arch=arch,patch=patch,rules=rules)
    elif number == 4:
        record('B-S2-0','4b','S2','structured','Transfer the conflict circuit with resource channels inactive.',
               seed_parent='A-S2v2-3')
    elif number == 5:
        record('B-S2-1','4b','S2','structured','Add a residual deficit hinge and veto. Gate subtraction by the awarded host.',
               parent='B-S2-0',patch={'legal':[1,-1,-1,0,0]},
               rules={'deficit':['at_least'],'subtract':['subtract_if',16]})
    elif number == 6:
        record('C-S2-0','4c','S2','structured','Transfer resource and conflict weights before enabling weighted ranking.',
               seed_parent='B-S2-1')
    elif number == 7:
        record('C-S2-1','4c','S2','structured','Enable both directional sums and missing-direction veto, add idle-host activation. Initially size penalty for up to four workloads.',
               parent='C-S2-0',patch={'legal':[1,-1,-1,-1,-1],'rank':[59,1,-1,1], 'idle':[-1,1]},
               rules={'missing':['at_least'],'gate_cost':['masked',7],'gate_idle':['masked',16]})


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('wave', type=int)
    wave(parser.parse_args().wave)
