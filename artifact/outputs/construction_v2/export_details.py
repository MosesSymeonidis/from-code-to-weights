"""Export raw round attempts and first verified discrepancies from durable artifacts."""
import csv
import json

from audit import HERE
from progress import interruption, load


def export(path, columns, rows):
    with path.open('w', newline='') as stream:
        writer=csv.DictWriter(stream,columns)
        writer.writeheader()
        writer.writerows(rows)


def cohort_exports(cohort, ledger):
    attempts, discrepancies, circuits = [], [], []
    for trial in ledger.values():
        if trial['cohort'] != cohort:
            continue
        folder = HERE/trial['logs']
        if not folder.is_dir():
            continue
        roots = [folder, *sorted((folder/'interrupted_attempts').glob('*'))]
        for root in roots:
            for path in sorted(root.glob('*_record.json')):
                r=load(path)
                usage=r['usage']
                why=interruption(root,r['stage'],r)
                attempts.append(dict(trial_id=trial['id'], stage=r['stage'], started_epoch=r['start_epoch'],
                                     archived=root!=folder, interruption=why, candidate_error=None if why else r.get('error'),
                                     exit_code=r['exit_code'], thread_id=r['thread_id'], agent_seconds=r['elapsed_s'],
                                     input_tokens=usage.get('input_tokens'), cached_input_tokens=usage.get('cached_input_tokens'),
                                     output_tokens=usage.get('output_tokens'), reasoning_tokens=usage.get('reasoning_output_tokens'),
                                     checkpoint=str(path.relative_to(HERE))))
        selected=load(folder/'construction.json')
        artifact=load(folder/'frozen.json')
        if selected and artifact and selected['selected']:
            record=next(r for r in selected['rounds'] if r['stage']==selected['selected'])
            circuits.append(dict(trial_id=trial['id'],algorithm=trial['algorithm'],methodology=trial['methodology'],
                                 selected_stage=selected['selected'],nodes=len(artifact['nodes']),
                                 stored_coefficients=record['stored_coefficients'],graph_hash=record['graph_hash'],
                                 artifact_hash=record['artifact_hash'],
                                 named_template_nodes=sum(n[1] in ('gate','positive') for n in artifact['nodes']),
                                 attention_nodes=sum(n[1] in ('hard_attention','sum_attention') for n in artifact['nodes']),
                                 selection_family=artifact.get('selection_family'),
                                 artifact=str((folder/'frozen.json').relative_to(HERE))))
        for panel, result in (load(folder/'private_verification.json') or {}).items():
            first=result['first_discrepancy']
            if first:
                discrepancies.append(dict(trial_id=trial['id'],panel=panel,case_id=first['case'],tick=first['tick'],
                                         error=first.get('error'),wrong_fields=json.dumps(first.get('wrong')),
                                         expected=json.dumps(first['expected'],separators=(',',':')),
                                         observed=json.dumps(first.get('observed'),separators=(',',':'))))
    out=HERE/cohort
    if not out.exists():
        return
    export(out/'attempts.csv', ('trial_id','stage','started_epoch','archived','interruption','candidate_error',
                                'exit_code','thread_id','agent_seconds','input_tokens','cached_input_tokens',
                                'output_tokens','reasoning_tokens','checkpoint'),
           sorted(attempts,key=lambda r:r['started_epoch']))
    export(out/'circuits.csv',('trial_id','algorithm','methodology','selected_stage','nodes','stored_coefficients',
                               'graph_hash','artifact_hash','named_template_nodes','attention_nodes',
                               'selection_family','artifact'),circuits)
    export(out/'first_discrepancies.csv',
           ('trial_id','panel','case_id','tick','error','wrong_fields','expected','observed'),discrepancies)


if __name__=='__main__':
    ledger=load(HERE/'progress.json')['trials']
    for cohort in ('pilot','final'):
        cohort_exports(cohort, ledger)
