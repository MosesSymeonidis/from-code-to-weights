"""Frozen weighted variants under a worst-case legal versus vetoed rival."""
import json

from run import FAILURES, OUT, SIZES, check, load, oracle, repair, sample, write_csv

if __name__=='__main__':
    rows = []
    for n,m in ((5,2),(6,2),(32,2),(33,2),*SIZES):
        case = sample('4c',n,m,176024+n*100+m,'barrier')
        gold = oracle(case)
        assert gold[-2][2]=='done'
        for e,model in (('synthesized',load('C-S2-1')),('repaired',repair())):
            rows.append(dict(policy='4c',n=n,m=m,engine=e,case=case.name,condition='bounded high-cost single legal host',
                             **check(case,e,model,gold,'scale witness')))
    write_csv(OUT/'weighted_scale_witness.csv',rows)
    (OUT/'weighted_scale_failures.json').write_text(json.dumps(list(FAILURES.values()),indent=2))
