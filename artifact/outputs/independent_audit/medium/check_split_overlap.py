"""Compare Phase 10 split keys at three resolutions. Output JSON to stdout."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[3]
phase = root / "outputs/phase10"
sys.path[:0] = [str(phase), str(root / "src")]
from experiment import cohort, key
from bp_wsp.evaluation import native
from bp_wsp.wsp.capacity_verification import initial


def signatures(case):
    p, order = case.problem, case.order
    hosts = range(len(p.capacities))
    graph = (len(hosts), tuple(tuple(p.conflicts[i][j] for j in order) for i in order))
    inputs = graph
    if case.policy != "4a":
        inputs += (tuple(p.demands[i] for i in order), p.capacities)
    if case.policy == "4c":
        costs = tuple(p.interference[i,j,h].value if (i,j,h) in p.interference else None
                      for i in order for j in order if i != j for h in hosts)
        inputs += (tuple(p.eligible[i] for i in order), case.penalty, costs)
    state = initial(p)
    actions = []
    for i in order:
        state = native(case.policy, p, order, case.penalty, state)
        actions.append(state[0].placement[i])
        if state[0].status != "running":
            break
    return dict(graph=graph, inputs=inputs, actions=(len(order),len(hosts),tuple(actions),state[0].status))


with (phase/"scenario_manifest.csv").open() as stream:
    manifest = list(csv.DictReader(stream))
result = {}
for policy, name in [("4a","A-S1v2-3"),("4b","B-S2-1"),("4c","C-S2-1")]:
    counts = {}
    used = set()
    for split in ("dev","val","test"):
        cases = cohort(policy, split, excluded=used)
        ids = {key(case) for case in cases}
        assert ids == {r["sha256"] for r in manifest if r["candidate"] == name and r["split"] == split}
        used.update(ids)
        records = [signatures(c) for c in cases]
        counts[split] = {k: Counter(record[k] for record in records) for k in records[0]}
    result[policy] = {}
    for k in counts["test"]:
        test = counts["test"][k]
        seen = set(counts["dev"][k]) | set(counts["val"][k])
        overlap = seen.intersection(test)
        result[policy][k] = dict(unique_holdout=len(test), shared_unique=len(overlap),
                                 shared_draws=sum(test[x] for x in overlap))
# Trials deliberately share testing inputs across arms within policy and trial.
rep = root / "outputs/phase10b"
sys.path.insert(0, str(rep))
from replicate import development, test_cases

with (rep/"replication_test_manifest.csv").open() as stream:
    registered = list(csv.DictReader(stream))
pilots = {}
for policy, group in [("4a","F3"),("4b","B1"),("4c","C1")]:
    counts = Counter()
    all_inputs = set()
    for trial in range(1,6):
        meta = json.loads((rep/"replication"/f"{group}-{trial}"/"config.json").read_text())
        training = development(meta["seed"], policy)
        testing = test_cases(policy, trial)
        assert {key(c) for c in testing} == {r["sha256"] for r in registered
                                             if r["policy"] == policy and int(r["trial"]) == trial}
        seen = {signatures(c)["inputs"] for c in training}
        keys = [signatures(c)["inputs"] for c in testing]
        counts["draws"] += len(keys)
        counts["seen_in_same_trial_dev"] += sum(k in seen for k in keys)
        all_inputs.update(keys)
    pilots[policy] = dict(counts, distinct_across_five_trials=len(all_inputs))
print(json.dumps(dict(phase10=result, phase10b=pilots), indent=2))
