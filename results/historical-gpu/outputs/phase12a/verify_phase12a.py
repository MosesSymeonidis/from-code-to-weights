"""Validate output coverage and evidence links without rerunning benchmarks."""
from collections import Counter
import json
from pathlib import Path

from summarize import read,metrics,model_pairs,ablation

HERE = Path(__file__).resolve().parent
BATCHES = (1,8,16,32,64,120,128,256,512)
MODES = ('prepared','end_to_end','trace')


def main():
    manifest,gates,raw,components,memory,errors = read()
    assert len(manifest)==11
    records = [x for x in gates if x['event']=='gate']
    assert len(records)==576 and all(x['pass_'] and x['registers'] for x in records)
    witnesses = [x for x in gates if x['event']=='witness']
    assert len(witnesses)==54 and sum(not x['pass_'] for x in witnesses)==9
    ext = [x for x in witnesses if x['model']=='C3-1']
    assert len(ext)==18 and all(x['pass_'] for x in ext)
    assert sum(x['variant']=='optimized' for x in memory)==11
    counts = Counter(r['run'] for r in raw)
    expected = {'baseline-final':1020,'paired':1860,'ablation':128,'scale':1800,'wide':720,'audit-paired':180}
    assert all(counts[run]==n for run,n in expected.items()),(counts,expected)
    assert {e['run'] for e in errors}<={'baseline'}
    assert not any(r['event']=='mismatch' for r in gates)
    summary = metrics(raw)
    comparisons = model_pairs(summary)
    assert len([r for r in ablation(summary) if r['repeats']==8])==16
    expected_cells = {(m['policy'],m['name'],n,b,mode) for m in manifest for n in (16,32)
                      for b in BATCHES for mode in MODES}
    measured = {(x['policy'],x['model'],x['n'],x['batch'],x['mode']) for x in summary if x['variant']=='optimized'}
    assert expected_cells<=measured,sorted(expected_cells-measured)[:12]
    assert any(x['run']=='audit-paired' and x['model']=='C-range-1' and x['variant']=='O7'
               for x in comparisons)
    assert len([x for x in components if 'o7_device_construction_event_ns' in x])==20
    print('Verified',len(expected_cells),'optimized neural matrix cells,',len(raw),'raw timing rows,',
          len(records),'in-domain gates and',len(witnesses),'adversarial witnesses.')
    print('Preserved compiler pilot errors:',len(errors))
    for name,n in sorted(counts.items()):
        print(name,n)


if __name__=='__main__':
    main()
