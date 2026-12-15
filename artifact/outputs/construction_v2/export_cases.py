"""One row per verified case, circuit, panel and dtype from canonical traces."""
from collections import Counter
import csv
import gzip
import json

from audit import HERE, read


def export(cohort, case_index):
    root=HERE/cohort
    index_path=root/'verification.csv'
    if not index_path.exists():
        return
    cases={(p, split, ident):row for (phase,p,split,ident),row in case_index.items() if phase==cohort}
    columns=('trial','policy','method','replicate','panel','dtype','case_id','kind','n','m','exact',
             'ticks','exact_ticks','terminal_checks','terminal_preserved','runtime_errors','first_wrong_tick',
             'first_wrong_fields')
    with (root/'case_results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,columns)
        writer.writeheader()
        for panel in read(index_path):
            info={k:panel[k] for k in ('trial','policy','method','replicate','panel','dtype')}
            path=root/'logs'/panel['trial']/f"{panel['panel']}_{panel['dtype']}.jsonl.gz"
            observations={}
            prior_terminal={}
            with gzip.open(path,'rt') as traces:
                for tick in map(json.loads,traces):
                    counts, first = observations.setdefault(tick['id'], (Counter(), {}))
                    counts.update(ticks=1,exact_ticks=int(tick.get('exact',False)),
                                  terminal_checks=int(tick.get('terminal',prior_terminal.get(tick['id'],False))),
                                  terminal_preserved=int(tick.get('terminal_preserved',False)),
                                  runtime_errors=int('error' in tick))
                    prior_terminal[tick['id']]=not tick['expected']['flags'][0]
                    if not tick.get('exact',False) and not first:
                        first['first_wrong_tick']=tick['tick']
                        first['first_wrong_fields']='|'.join(k for k,v in tick.get('checks',{}).items() if not v)
            assert len(observations)==int(panel['cases'])
            assert sum(c['ticks']==c['exact_ticks'] for c,_ in observations.values())==int(panel['exact_cases'])
            for field in ('ticks','exact_ticks','terminal_checks','terminal_preserved','runtime_errors'):
                assert sum(c[field] for c,_ in observations.values())==int(panel[field]),field
            for ident,(counts,first) in observations.items():
                manifest=cases[panel['policy'],panel['panel'],ident]
                writer.writerow(dict(info,case_id=ident,kind=manifest['kind'],n=manifest['n'],m=manifest['m'],
                                     exact=int(counts['ticks']==counts['exact_ticks']),**counts,**first))


if __name__ == '__main__':
    case_index = {(r['cohort'],r['policy'],r['split'],r['id']):r for r in read(HERE/'dataset_audit.csv')}
    for phase in ('pilot','final'):
        export(phase,case_index)
