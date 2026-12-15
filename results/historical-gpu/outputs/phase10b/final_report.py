"""Assemble the report from completed Phase 10B runs."""
from collections import defaultdict
from statistics import median

from summarize import OUT, csv_rows
from run import PRIMARY, write_csv


def total(rows, column):
    return sum(int(r[column]) for r in rows)


def num(x,divisor=1):
    value = float(x)/divisor
    return f'{value:,.3g}'


def report():
    perf = csv_rows('cpu_performance')
    memory = csv_rows('memory_results')
    paired = csv_rows('paired_speedups')
    sampled = csv_rows('correctness_results')
    prefixes = csv_rows('exhaustive_prefixes')
    transfer = csv_rows('generalization_results')
    replications = csv_rows('synthesis_replications')
    feedback = csv_rows('feedback_comparison')
    search = csv_rows('gradient_free_baseline')
    opt = csv_rows('circuit_optimization')
    assert all((perf,memory,paired,sampled,prefixes,transfer,replications,feedback,search,opt))
    assert {r['policy'] for r in sampled}==set(PRIMARY)
    assert {r['policy'] for r in prefixes}==set(PRIMARY)
    assert {r['policy'] for r in perf}==set(PRIMARY)
    names = {'4a':'Conflict','4b':'Capacity','4c':'Interference',
             'synthesized':'Synthesized','repaired':'Repaired','native':'Native',
             'compiled':'Compiled C','attention':'Attention','mlp':'MLP',
             'A-finalv2-2':'Historical final-only'}
    lines = ["""# Phase 10B — CPU performance, scalability and robustness

Agent-guided weight synthesis produced small fixed-weight neural circuits on the supplied affine/ReLU architecture without gradient training. The evidence supports a bounded existence claim for equivalent policies: the conflict-aware and capacity-aware checkpoints and the separately repaired weighted checkpoint can execute faster than the manual neural baselines on the measured CPUs, with far fewer stored weights. Conventional scheduling remains faster. The unweighted checkpoints also allocate more peak memory than their manual neural baselines. The original weighted checkpoint fails legal bounded inputs and is excluded from the correctness-qualified claim.

## RQ1–2. CPU performance and memory

Medians below are across the per-scenario medians at 32 × 32. Encoding and decoding are included in end-to-end latency. Peak memory is separately traced. The original weighted row uses only the scenarios it passed, so compare it with other engines through the paired ratios.
""",
"| Policy | Engine | Cases | End-to-end ms | Compute ms | Encode ms | Decode ms | Peak MiB | Mutable KiB | Static input KiB |",
"| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    engines = ('native','compiled','attention','mlp','synthesized','repaired')
    for p in PRIMARY:
        for e in engines:
            if p!='4c' and e=='repaired':
                continue
            selected = [r for r in perf if r['policy']==p and r['n']==r['m']=='32'
                        and r['engine']==e and r['status']=='validated']
            if not selected:
                continue
            mem = [r for r in memory if r['policy']==p and r['n']==r['m']=='32' and r['engine']==e]
            vals = [num(median(float(r[k]) for r in selected),1e6) for k in
                    ('median_ns','compute_ns','encode_ns','decode_ns')]
            vals += [num(median(float(r[k]) for r in mem),d) for k,d in
                     [('peak_bytes',2**20),('state_bytes',1024),('input_bytes',1024)]]
            lines.append('| '+' | '.join((names[p],names[e],str(len(selected)),*vals))+' |')
    lines += ['','### Paired speedups and conventional gaps','',
              'Each neural speedup divides baseline by synthesized time. The conventional gap reverses this ratio, so a larger gap means conventional code was faster. Brackets show the scenario-level bootstrap interval for neural speedups where at least six pairs were available.',
              '', '| Policy and target | Attention speedup | MLP speedup | Slower than Python | Slower than compiled C |',
              '| --- | ---: | ---: | ---: | ---: |']
    for p,e in (('4a','synthesized'),('4b','synthesized'),('4c','synthesized'),('4c','repaired')):
        cells = {r['baseline']:r for r in paired if r['policy']==p and r['n']==r['m']=='32' and r['target']==e}
        values = []
        for base in ('attention','mlp','native','compiled'):
            r = cells.get(base)
            if not r:
                values.append('—')
                continue
            s = float(r['speedup'])
            if base in ('native','compiled'):
                values.append(f'{1/s:.2f}×')
            else:
                ci = f" [{float(r['ci_low']):.2f}, {float(r['ci_high']):.2f}]" if r['ci_low'] else ''
                values.append(f'{s:.2f}×{ci}')
        lines.append('| '+' | '.join((f'{names[p]} / {names[e]}',*values))+' |')
    pairs = [r for r in paired if r['baseline'] in ('attention','mlp')
             and (r['policy']!='4c' or r['target']=='repaired')]
    count = sum(float(r['speedup'])>1 for r in pairs)
    lines += ['',f'Across the correctness-qualified checkpoints and shape/baseline cells, {count}/{len(pairs)} paired median comparisons favored the synthesized circuit. The full table retains low-pressure, high-pressure, clique, tie, planted and greedy-trap cases, plus the weighted dense and veto-rival cases. Shape and policy remain separate in the primary estimates. The compiled C baseline also pays for packing and ctypes transitions. At small unweighted sizes the native Python oracle is a short resident scan and can beat that wrapper. Both conventional paths avoid dense neural feature banks and host-by-host tensor updates.', '',
              'The per-case table also includes deployment time and stage breakdown. See [CPU measurements](cpu_performance.csv), [paired estimates](paired_speedups.csv), [memory](memory_results.csv), [raw repetitions](raw_timing.csv) and [host environment](environment.txt).',
              '', '## RQ3. Robustness and small-domain equivalence','',
              'Four principal square cells each use 1,000 unique scenarios per policy, with another 130 at 8 × 4. The historical 6 × 2 witness is kept separate. The table includes the full decoded state and holds after greedy termination.',
              '', '| Policy | Engine | Independent scenarios | Exact transitions | Exact final states | Correct termination | Valid complete | Oracle complete | Violating transitions | Invalid decodes (cases) |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for p in PRIMARY:
        for e in ('compiled','attention','mlp','synthesized','repaired','A-finalv2-2'):
            r = [r for r in sampled if r['policy']==p and r['engine']==e and r['category']=='all'
                      and not (r['n']=='6' and r['m']=='2')]
            if r:
                values = [f"{total(r,k):,}" for k in ('scenarios','state_matches','transitions',
                      'final_matches','terminal_matches','valid_complete','oracle_complete','violating_transitions','numerical_cases')]
                lines.append('| '+' | '.join((names[p],names.get(e,e),values[0],f'{values[1]}/{values[2]}',*values[3:]))+' |')
    weighted_manual = [r for r in sampled if r['policy']=='4c' and r['engine']=='mlp'
                       and r['category']=='all' and r['n']==r['m']]
    if any(int(r['scenarios'])<1000 for r in weighted_manual):
        lines += ['', 'The bounded resource fallback ran all 1,000 samples on the weighted synthesized banks, '
                      'compiled code and Python oracle. The two manual weighted networks used the same first '
                      '130 cases per square cell for robustness. Both manual networks also participated in the '
                      'exhaustive checks and every applicable paired timed cell.']
    lines += ['', 'New C-S2-1 early dead ends reproduced the historical illegal-rival suppression mechanism. The frozen repair retains zero violations and agreement on the sampled bounded cases. Historical final-only A loses absorption even when its final assignment and residual state match. A greedy dead end agrees with the oracle when the implementation reaches the same state, even for scenarios with a retained feasible witness.',
              '', '### Exhaustive legal-prefix checks','',
              '| Policy | 2 × 2 | 3 × 2 | 3 × 3 |', '| --- | ---: | ---: | ---: |']
    for p in PRIMARY:
        e = 'repaired' if p=='4c' else 'synthesized'
        r = [r for r in prefixes if r['policy']==p and r['engine']==e]
        result = {(x['n'],x['m']):f"{int(x['state_matches']):,}/{int(x['transitions']):,}" for x in r}
        lines.append('| '+' | '.join((names[p],*(result.get(k,'—') for k in (('2','2'),('3','2'),('3','3')))))+' |')
    lines += ['', 'The exhaustive domains enumerate symmetric conflict graphs. Conflict-only uses zero resources. Capacity uses scalar demand and capacity in {0,1} with every workload order. Weighted uses two small resource profiles, binary activation, both orders at 2 × 2 and forward/reverse order for three workloads. At 2 × 2 each of the four host-specific directions independently takes missing, 0 or 1. At three workloads the ternary value is shared by both directions and by hosts for each unordered pair. Both free-running schedules and all legal prefixes are checked. These are exact finite enumerations with separate domains, not a proof on the public integer envelope.',
              '', '## RQ4. Unchanged-weight generalization','',
              'The public attention and manual MLP encoders reject every requested shape beyond their existing 32-per-axis limit. Phase 9 established separate attention Type B and Type C cases with representation or coefficient changes. Phase 10B keeps all public manual encoders and coefficients unchanged. Dynamic shapes let the synthesized models run all requested sizes through 128 × 128. The selected conflict and capacity models agreed on the sampled large cases. Capacity, pairwise legality and prefix priority remained numerically well behaved on these samples. The synthesis architecture avoids packing absolute host indices into scalar rank logits.',
              '', 'Both frozen weighted variants can accept wider arrays, but their accepted shapes are larger than their validated correctness envelope. Seven relatively sparse large-scale fixtures per shape can miss the problem. Deliberately occupying a sole legal host produces the original failure at six workloads and the repaired failure at 33. At N = 33, 32 residents contribute 448, exceeding the illegal rival’s energy 435. The same test fails for the repaired checkpoint at the larger sampled sizes. The repair is safe against this ranking mechanism through 32 workloads in the documented bounds. Evidence on 128 hosts is sampled, and the pairwise rank still costs O(M²).',
              '', '## RQ5–6. Independent synthesis and feedback',
              '', '| Policy | Strategy | Feedback | Completed | Held-out success | Median proposals | Stored scalars | Median elapsed s |',
              '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    assisted = csv_rows('assisted_rank_stress')
    if assisted:
        held = sum(r['final_matches']=='1' and r['terminal_matches']=='1' for r in assisted)
        lines[-3:-3] = ['', f'The separately architected weighted S3 copies use a saturated integer comparator and mask '
             f'illegal rivals before summation. Their frozen selected banks matched {held}/{len(assisted)} '
             'deliberate high-cost witness runs through 128 × 128. This is an exploratory new architecture, '
             'outside the unchanged-checkpoint result and the main CPU timing comparison.']
    groups = defaultdict(list)
    for row in replications:
        if row['status']=='completed':
            groups[row['policy'],row['strategy'],row['arm']].append(row)
    summaries = []
    for (p,s,f),runs in sorted(groups.items()):
        mods = [int(r['coefficient_modifications']) for r in runs]
        wall = [float(r['elapsed_dispatch_s']) for r in runs if r['elapsed_dispatch_s']]
        coef = sorted({r['coefficient_count'] for r in runs})
        hits = sum(r['success']=='True' for r in runs)
        iterations = median(int(r['proposals']) for r in runs)
        elapsed = median(wall) if wall else None
        summaries.append(dict(policy=p,strategy=s,arm=f,completed=len(runs),successes=hits,
                              median_proposals=iterations,median_edits=median(mods),min_edits=min(mods),
                              max_edits=max(mods),coefficients='/'.join(coef),median_elapsed_s=elapsed))
        lines.append('| '+' | '.join((names[p],s,f,str(len(runs)),f'{hits}/{len(runs)}',str(iterations),
                                      '/'.join(coef),num(elapsed) if elapsed else '—'))+' |')
    if summaries:
        write_csv(OUT/'synthesis_by_strategy.csv',summaries)
    agents = sum(len(v) for v in groups.values())
    missing = [f"{r['policy']}/{r['strategy']} {r['arm']} trial {r['trial']}" for r in replications if r['status']!='completed']
    lines += ['',f'{agents} selected trials used fresh Codex contexts and new, separately seeded starting banks. Corresponding trial blocks intentionally shared initialization and development seed across feedback arms for paired comparison. The architecture and task brief exposed the scheduling invariants to every context. Agents were instructed to use only their own files. Shared workspace access and one model family limit the isolation and scope of the result.',
              '', 'For direct conflict-aware synthesis, every feedback arm used a three-proposal maximum and 35 development scenarios, with 160 independent held-out scenarios per selected trial. Final-only feedback can succeed when the agents reason explicitly about terminal states from the task specification. The present ceiling effect provides no evidence that complete or diagnostic feedback improves efficiency for this architecture and task. Phase 10’s historical drift remains evidence of the risk of an assignment-only stopping rule. It was not an independently replicated causal comparison.',
              '', 'Elapsed measurements include dispatch, possible queue time and evaluation, with unavailable token and marginal cost omitted. Checkpoints, edits and exposed diagnostics are archived under [replication](replication/).',
              '', '## RQ7. Gradient-free comparison','',
              '| Historical chain | Coordinate trials | Exact held-out trials | Coordinate median transition agreement | Historical Codex exact |',
              '| --- | ---: | ---: | ---: | ---: |']
    if missing:
        lines += ['Unevaluated or unfinished replications are recorded in [synthesis_replications.csv](synthesis_replications.csv).']
    for chain in ('A-S1v2','A-S2v2','A-S3v2','B-S2','C-S2'):
        r = [r for r in search if r['chain']==chain and r['method']=='coordinate']
        ref = [r for r in search if r['chain']==chain and r['method']=='historical-Codex']
        lines.append('| '+' | '.join((chain,str(len(r)),str(sum(x['heldout_success']=='True' for x in r)),
            f"{median(float(x['heldout_transition_accuracy']) for x in r):.2%}",ref[0]['heldout_success']))+' |')
    pilot=csv_rows('gradient_free_paired_pilot')
    if pilot:
        rows = [f"{names[p]} {sum(r['success']=='True' for r in pilot if r['policy']==p)}/{sum(r['policy']==p for r in pilot)}"
                for p in PRIMARY if any(r['policy']==p for r in pilot)]
        lines += ['', 'The matched S1/F3 coordinate baseline shares each independent trial’s initial bank and scenario '
                      'sets and uses the number of proposals actually scored in that trial. Held-out successes were '
                      + ', '.join(rows)+'.']
    lines += ['', 'Sparse integer-coordinate mutation used the historical initial bank, scenario budget, and proposal limit of each chain. Score access was scalar while the original agent had domain structure and diagnostic feedback. The 100 numerical trials quantify this search heuristic at this budget. They leave performance against broader searches, structured numerical enumeration or matched inference cost open. The weighted historical success refers to its archived held-out cohort, whose gaps the independent adversaries exposed.',
              '', '## RQ8. Circuit simplification','',
              '| 32 × 32 conflict-aware | Coefficients | End-to-end ms | Compute ms | Peak KiB |',
              '| --- | ---: | ---: | ---: | ---: |']
    for e in ('original','pruned'):
        r = [x for x in opt if x['n']==x['m']=='32' and x['engine']==e]
        values = [num(median(float(x[k]) for x in r),div) for k,div in
                  [('coefficients',1),('median_ns',1e6),('compute_ns',1e6),('peak_bytes',1024)]]
        lines.append('| '+' | '.join((e,*values))+' |')
    lines += ['', 'The pruned prefix matches the original and oracle on 35 development and 240 fresh scenarios across four shapes. Removing dormant branches, removing their dense inputs and hoisting the workload identity reduces arithmetic and allocation together. Coefficient count alone does not explain the observed improvement. This copied candidate is a distinct experiment; no historical implementation was edited.',
              '', '## Systems decision and Phase 11 candidates','',
              '- **Conflict-aware** — benchmark the pruned 18-coefficient prefix as the main GPU candidate and the frozen 38-coefficient prefix as the provenance control.',
              '- **Capacity-aware** — benchmark B-S2-1 as an unchanged-shape baseline through 32 × 32, with optional separately labeled large-shape checks. Preserve the compiled CPU reference.',
              '- **Interference-aware** — use the archived C-range-1 variant within its validated 32-workload envelope. Keep C-S2-1 and the 33-workload repaired failure as correctness controls. Treat the new masked-rival S3 copies as an exploratory larger-shape candidate, pending a full comparative performance and correctness qualification.',
              '- Use end-to-end transfer-inclusive timings and retain native and compiled CPU baselines. Short recurrent schedules, policy-specific failure rates and base-policy constraints matter more than coefficient counts for deployment.',
              '',
              'The measured result is a compact, gradient-free neural implementation of a known greedy algorithm with strong engineered routing and arithmetic structure. Its availability supports a bounded systems study. Generalization of the synthesis result to different architecture families or agents, superiority over a wider numerical search class, optimal placement, and a practical CPU speed advantage over conventional code remain open.',
              '', 'See [implementation audit](implementation_audit.md), [complexity](complexity_analysis.md), [statistical protocol](statistical_analysis.md), and [failure analysis](failure_analysis.md). The manuscript and earlier experiments are preserved.']
    (OUT/'phase10b_report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    report()
