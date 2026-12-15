"""Generate cohort summaries from the canonical trial ledger and CSVs."""
from collections import Counter
import csv
from math import sqrt
from statistics import median

from audit import HERE, read
from progress import load


def rate_interval(wins, count):
    if not count:
        return None, None
    z = 1.959963984540054
    q = wins / count
    denominator = 1 + z*z/count
    midpoint = (q + z*z/(2*count)) / denominator
    half = z*sqrt(q*(1-q)/count + z*z/(4*count*count)) / denominator
    return round(max(0, midpoint-half), 4), round(min(1, midpoint+half), 4)


def summarize(cohort, ledger):
    root = HERE/cohort
    trial_path = root/'trials.csv'
    if not trial_path.exists():
        return []
    rows = read(trial_path)
    assert len({r['trial'] for r in rows}) == len(rows)
    rows = [r for r in rows if ledger['trials'][f"{cohort}/{r['trial']}"]['status']
            in ('completed', 'failed')]
    stage_path = root/'stages.csv'
    stage_rows = read(stage_path)
    verification = read(root/'verification.csv') if (root/'verification.csv').exists() else []
    output = []
    for policy, method in sorted({(r['policy'], r['method']) for r in rows}):
        cell = [r for r in rows if (r['policy'], r['method']) == (policy, method)]
        counts = Counter(r['outcome'] for r in cell)
        successes, n = counts['success'], len(cell)
        low, high = rate_interval(successes, n)
        ids = {r['trial'] for r in cell}
        row = dict(algorithm=policy[-1].upper(), methodology=method, trials=n, success=successes,
                   holdout_failed=counts['holdout_failed'], construction_failed=counts['construction_failed'],
                   budget_exhausted=counts['budget_exhausted'], success_rate=successes/n,
                   wilson_low_95=low, wilson_high_95=high,
                   candidate_2_changed=sum(r['trial'] in ids and r['stage']=='candidate_2' and
                                           r['revision'] in ('bank','graph_and_or_bank') for r in stage_rows))
        for field in ('construction_wall_s','agent_execution_wall_s','development_verification_s',
                      'private_verification_s','architecture_agent_s','numerical_agent_s','joint_agent_s',
                      'input_tokens','cached_input_tokens','output_tokens','reasoning_tokens',
                      'development_evaluations','invalid_submissions','artifact_revisions',
                      'actual_development_feedback_opportunities','stored_coefficients'):
            values = [float(r[field]) for r in cell if r[field]]
            row[f'median_{field}'] = round(median(values), 4) if values else None
        for split in ('holdout','stress'):
            for dtype in ('float64','float32'):
                selected = [r for r in verification if r['trial'] in ids and r['panel']==split and r['dtype']==dtype]
                for field in ('cases','exact_cases','ticks','exact_ticks','terminal_checks','terminal_preserved','runtime_errors'):
                    row[f'{split}_{dtype}_{field}'] = sum(int(r[field]) for r in selected)
        output.append(row)
    if output:
        with (root/'cell_summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, list(output[0]))
            writer.writeheader()
            writer.writerows(output)
    return output


if __name__ == '__main__':
    progress = load(HERE/'progress.json')
    summaries={phase:summarize(phase,progress) for phase in ('pilot','final')}
    for phase, rows in summaries.items():
        print(phase, len(rows), 'cells', sum(r['trials'] for r in rows), 'trials')

    sections = [
        '# End-to-end circuit construction',
        '',
        'The revised study compares PA, PM, S1, S2 and S3 with independent model contexts, fixed budgets and matched private cases. Each replicate has an architecture review and two complete-candidate slots. The holdout criterion requires exact outputs and recurrent states in both NumPy float64 and float32. Stress cases have separate denominators. The original 15-trial pilot and historical synthesis runs are outside this comparison.',
        '',
        '## Cohort progress',
        '',
        '| Cohort | Completed | Failed | Interrupted | Running | Pending |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for phase in ('pilot','final'):
        counts = Counter(t['status'] for t in progress['trials'].values() if t['cohort']==phase)
        sections.append('| '+phase+' | '+' | '.join(str(counts[k]) for k in ('completed','failed','interrupted','running','pending'))+' |')
    gate=load(HERE/'pilot_gate.json')
    sections.extend(['', f"Revised pilot gate **{gate['status'] if gate else 'awaiting adjudication'}**.",
                     '', 'The first pilot run ended after service usage-limit events interrupted four trials. Three S2 trials already had durable results. The affected trials resume from their first incomplete round, with prior valid work and all service events retained. The progress ledger distinguishes infrastructure interruptions from budget exhaustion and unsuccessful construction.'])
    if gate and gate.get('supplemental'):
        sections.extend(['', 'The selected S2 Algorithm C artifact used optional named templates. A deterministic primitive-only expansion of the same graph and bank passed the supplemental harness check on 32 development, 160 holdout and 12 stress cases in each precision. The pilot selection and outcomes remain intact.'])
    for phase, rows in summaries.items():
        if not rows:
            continue
        sections.extend(['', f"## {'Revised pilot' if phase=='pilot' else 'Final evaluation'}",
                         '', '| Algorithm | Method | Strict successes | Holdout float64 | Holdout float32 | Stress float64 | Stress float32 | Median agent seconds |',
                         '|---|---|---:|---:|---:|---:|---:|---:|'])
        for row in rows:
            pairs=[f"{row[f'{split}_{dtype}_exact_cases']}/{row[f'{split}_{dtype}_cases']}" for split in ('holdout','stress') for dtype in ('float64','float32')]
            sections.append('| '+' | '.join(map(str,(row['algorithm'],row['methodology'],f"{row['success']}/{row['trials']}",*pairs,row['median_agent_execution_wall_s'])))+' |')
    final_path=HERE/'final/trials.csv'
    if final_path.exists():
        final=read(final_path)
        stages=read(HERE/'final/stages.csv')
        sections.extend(['', '## Final trial costs and failure modes', '',
                         '| Method | Strict successes | Holdout mismatch | Construction failure | Budget exhaustion | Median agent seconds | Median input tokens | Median cached tokens | Median output tokens | Median reasoning tokens |',
                         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for method in ('PA','PM','S1','S2','S3'):
            group=[r for r in final if r['method']==method]
            outcome=Counter(r['outcome'] for r in group)
            def value(field):
                numbers=[float(r[field]) for r in group if r[field]]
                return round(median(numbers),2) if numbers else '—'
            values=(method,f"{outcome['success']}/{len(group)}",outcome['holdout_failed'],
                    outcome['construction_failed'],outcome['budget_exhausted'],
                    *(value(field) for field in ('agent_execution_wall_s','input_tokens','cached_input_tokens','output_tokens','reasoning_tokens')))
            sections.append('| '+' | '.join(map(str,values))+' |')
        named=Counter()
        for row in final:
            if row['method']!='S2' or not row['selected_stage']:
                continue
            artifact=load(HERE/'final/logs'/row['trial']/'frozen.json')
            named['selected']+=1
            named['primitive_only']+=not any(node[1] in ('gate','positive') for node in artifact['nodes'])
        errors=Counter(r['invalid_submission'] for r in stages if r['invalid_submission'])
        sections.extend(['', f"Of {named['selected']} selected S2 artifacts, {named['primitive_only']} used only primitive operations.",
                         '', f"The final cohort produced {sum(int(r['development_evaluations']) for r in final)} development evaluations. "
                         f"Candidate 1 yielded numerical feedback before Candidate 2 in {sum(int(r['actual_development_feedback_opportunities']) for r in final)} trials. "
                         f"The stage ledger records {sum(errors.values())} rejected or budget-limited stage submissions."])
        case_path=HERE/'final/case_results.csv'
        if case_path.exists():
            paired={}
            for r in read(case_path):
                key=tuple(r[k] for k in ('trial','panel','case_id'))
                paired.setdefault(key,{})[r['dtype']]=int(r['exact'])
            assert all(set(values)=={'float64','float32'} for values in paired.values())
            different=Counter(key[1] for key, values in paired.items()
                              if values['float64']!=values['float32'])
            totals=Counter(key[1] for key in paired)
            sections.extend(['', '## Numerical agreement and discrepancies', '',
                             f"Floating-point case exactness differed across precisions for {different['holdout']} of {totals['holdout']} trial–holdout pairs and {different['stress']} of {totals['stress']} trial–stress pairs."])
        discrepancy_path=HERE/'final/first_discrepancies.csv'
        if discrepancy_path.exists():
            import json
            representative=[]
            for row in read(discrepancy_path):
                if row['panel']!='holdout_float64':
                    continue
                want=json.loads(row['expected'])
                got=json.loads(row['observed'])
                if json.loads(row['wrong_fields'])==['Q'] and not want['cursor'] and got and got['cursor']:
                    representative.append(row['trial_id'].split('/')[-1])
            if representative:
                sections.extend(['', 'The following selected circuits first diverged in the cursor when the reference declared completion and cleared it: '+', '.join(representative)+'. Separate placement, remaining-resource, cursor, status and terminal-preservation checks in the traces distinguish a wrong terminal state from failure to preserve that state on a later tick.'])
        by_trial={r['trial']:r for r in final}
        if {'4a_PM_2','4b_PM_1','4c_PM_2','4b_PA_2'} <= set(by_trial):
            sections.extend(['', 'For the three PM circuits, graph inspection traced the divergence to a cursor shift applied on the final successful placement. The completion flag was correct, but the cursor moved into an inactive slot of the 32-workload padded register. These circuits preserved their incorrect terminal cursor on later ticks. They matched 62/160 cases for A and 80/160 each for B and C in both precisions.',
                             '', 'Algorithm B trial PA 2 matched 3/160 holdout cases and 8/12 stress cases in each precision. Its selected graph applied Algorithm C eligibility and known-interference requirements to B. In the first traced holdout error it bypassed a legal occupied host and debited the resources of a different host. The first complete submission was shape-invalid, so the agent used the last submission slot to obtain a runnable graph and had no subsequent numerical refinement round.'])
        invalid_preview=sum(r['stage']=='architecture_review' and r['valid_graph']=='False' for r in stages)
        candidate_two_changes=sum(r['stage']=='candidate_2' and r['revision'] in ('graph_and_or_bank','bank') for r in stages)
        sections.extend(['', '## Interpretation for the paper', '',
                         f"Architecture review rejected {invalid_preview} previews. All final trials ultimately submitted a valid graph, and {candidate_two_changes} second-round candidates changed the graph or bank. These counts distinguish equal opportunities from the number of valid submissions or actual revisions.",
                         '', 'The observed construction times were lowest for S2, followed by S1 and S3. All three reached five successes in each algorithm. The observed performance of PA and PM can be reported with their specific failure modes. Five replicates per cell leave substantial sampling uncertainty. Generalization is limited to this model, reasoning level, budget, operator domain and harness.',
                         '', 'Agent wall times combine authoring, service waits and cache effects. Successful S2 primitive submissions support treating the mathematical templates as guidance. The study does not estimate the cost of developing alternative templates or reusable fixed architectures from scratch.'])
        if errors:
            sections.extend(['', 'Most frequent recorded stage errors', ''])
            sections.extend(f'- {n} × `{error}`' for error,n in errors.most_common(5))
    sections.extend(['', 'Strict successes use every terminal trial, including unsuccessful attempts. Holdout and stress denominators in the table cover selected circuits that reached verification. A zero denominator indicates that no circuit reached the corresponding verification panel.',
                     '', 'Trial success is the unit of analysis for construction effectiveness. Shared holdout cases and recurrent ticks are dependent within a circuit and across methods. Wilson intervals in the cell summaries describe trial uncertainty. With five trials per cell, individual cell estimates are imprecise.',
                     '', 'The common harness and template preparation were one-time infrastructure costs without historical time or token measurements. Agent execution time includes service waits, while development and private verification time are recorded separately. Service-reported cache and reasoning tokens are available in the stage ledger. Provider compute time and billed cost are unavailable.',
                     '', 'Raw exports, archived attempts, prompts, submitted circuits and compressed tick traces are indexed in [README.md](README.md).'])
    (HERE/'REPORT.md').write_text('\n'.join(sections)+'\n')
