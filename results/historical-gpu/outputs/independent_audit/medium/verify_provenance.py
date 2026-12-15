"""Run with python -B. Reads original records, writes JSON only to stdout."""
import csv
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[3]
out = root / "outputs"

def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def load(path):
    return json.loads(path.read_bytes())

def verify_hashes():
    checks = {}
    for path in sorted(out.glob("phase*/*.sha256")):
        items = []
        for line in path.read_text().splitlines():
            fields = line.split(maxsplit=1)
            digest = fields[0]
            name = fields[1] if len(fields) == 2 else "scenario_manifest.json"
            file = path.parent / name
            if not file.exists():
                file = root / name
            items.append((file, digest))
        checks[str(path.relative_to(root))] = items
    for path in [out/"phase6/reproducibility/source_artifact_hashes.json", out/"phase8/input_artifact_hashes.json"]:
        checks[str(path.relative_to(root))] = [(root/k, v) for k, v in load(path).items()]
    cache = {}
    result = {}
    for group, items in checks.items():
        failures = []
        for file, digest in items:
            if file not in cache:
                cache[file] = sha(file) if file.is_file() else None
            if cache[file] != digest:
                failures.append(str(file.relative_to(root)))
        result[group] = dict(checked=len(items), failures=failures)
    return result

def verify_models():
    base = out/"phase12a"
    with gzip.open(base/"inputs.json.gz", "rt") as f:
        models = json.load(f)["models"]
    with (base/"remote/confirmation.jsonl").open() as f:
        env = json.loads(next(f))
    assert sha(base/"inputs.json.gz") == env["payload"]
    assert sha(base/"confirmation_inputs.json.gz") == env["cohort"]
    audit = {}
    manifest = {r["name"]:r for r in rows(base/"model_manifest.csv") if r["family"]=="synth"}
    for model in models:
        if model["family"] != "synth":
            continue
        name = model["name"]
        file = root/model["source"]
        weights = load(file)["weights"]
        assert weights == model["weights"]
        assert sha(file) == model["sha256"] == env["models"][name] == manifest[name]["sha256"]
        payload = {k:list(map(float, v)) for k,v in weights.items()}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True,separators=(",",":")).encode()).hexdigest()
        assert digest == manifest[name]["weight_sha256"]
        audit[name] = dict(source=model["source"], file_sha256=sha(file), weights_sha256=digest,
                           coefficients=sum(map(len,weights.values())))
    return audit

def synthesis():
    phase = out/"phase10"
    sys.path[:0] = [str(out/"phase10b"), str(phase), str(root/"src")]
    from experiment import cohort, key, score
    from replicate import make_model, test_cases
    hist = rows(phase/"synthesis_iterations.csv")
    edits = Counter()
    for r in hist:
        d = load(phase/r["checkpoint"])
        assert len(d["changes"]) == int(r["modified"])
        edits.update(c["mechanism"] for c in d["changes"])
    groups = defaultdict(set)
    for r in rows(phase/"scenario_manifest.csv"):
        groups[r["candidate"],r["split"]].add(r["sha256"])
    for name,split in groups.copy():
        if split != "dev":
            continue
        assert groups[name,"dev"].isdisjoint(groups[name,"val"] | groups[name,"test"])
        assert groups[name,"val"].isdisjoint(groups[name,"test"])
    # For A, capacity is carried unchanged, eligibility is uniform, demands zero.
    # Relabel vertices by supplied order to expose decision-equivalent inputs.
    equivalent = {}
    used = set()
    seen_test_draws = 0
    for split in ("dev","val","test"):
        cases = cohort("4a",split,excluded=used)
        ids = {key(c) for c in cases}
        assert ids == groups["A-S1v2-3",split]
        used.update(ids)
        decision_keys = [(len(c.problem.capacities),tuple(tuple(c.problem.conflicts[i][j] for j in c.order) for i in c.order)) for c in cases]
        if split == "test":
            seen_test_draws = sum(k in equivalent["dev"] | equivalent["val"] for k in decision_keys)
        equivalent[split] = set(decision_keys)
    p = out/"phase10b"
    pilots = rows(p/"synthesis_replications.csv")
    held_hashes = {r["sha256"] for r in rows(p/"replication_test_manifest.csv")}
    success = Counter()
    proposals = Counter()
    vectors = set()
    for r in pilots:
        group = r["arm"] if r["policy"]=="4a" and r["strategy"]=="S1" else r["strategy"] if r["policy"]=="4a" else r["policy"][1].upper()+r["strategy"][1]
        trial = int(r["trial"])
        folder = p/"replication"/f"{group}-{trial}"
        idx = load(folder/"selected.json")["candidate"]
        model = make_model(load(folder/"config.json")["architecture"], load(folder/f"candidate-{idx}.json")["weights"])
        vectors.add(json.dumps({k:v.tolist() for k,v in model.weights.items()}, sort_keys=True))
        cases = test_cases(r["policy"],trial)
        s,_ = score(model,cases,feedback=False)
        good = s["transition_accuracy"]==s["final_accuracy"]==s["absorbing_rate"]==1
        assert good == (r["success"]=="True")
        success[group] += good
        proposals[len(list(folder.glob("candidate-*.json")))-1] += 1
    return dict(checkpoints=len(hist),initial=sum(r["iteration"]=="0" for r in hist),edits=edits,
                test_draws_reusing_ordered_graph_and_host_count=seen_test_draws, distinct_selected_vectors=len(vectors),
                effective_conflict_graphs={k:len(v) for k,v in equivalent.items()},
                unique_test_graphs_seen_in_dev_or_val=len(equivalent["test"] & (equivalent["dev"]|equivalent["val"])),
                replication_success=success,proposal_counts=proposals,
                replication_case_exposures=len(rows(p/"replication_test_manifest.csv")),distinct_full_inputs=len(held_hashes),
                historical_numerical_success=Counter(r["heldout_success"] for r in rows(p/"gradient_free_baseline.csv") if r["method"]=="coordinate"),
                paired_numerical_success=Counter(r["success"] for r in rows(p/"gradient_free_paired_pilot.csv")))

def datasets():
    data = root/"datasets/open-dataset/application_metrics"
    thesis = root/"external/claude/Bachelor-Thesis-main"
    fingerprints = rows(thesis/"fingerprints.csv")
    hw = dict(rpi0="Raspberry Pi", nc1="Small Server", nc8="Medium Server", nc12="Large Server")
    applications = {"db.csv":"database","ml.csv":"mlperf","stm_latency.csv":"storm","stm_tuples.csv":"storm"}
    originals = {metric:{r.get("Workload",r.get("Workloads")):r for r in rows(data/metric)} for metric in applications}
    mixed = defaultdict(set)
    for f in fingerprints:
        metric = f["Application Metric"]
        assert math.isclose(float(f["Performance"]),float(originals[metric][f["Workload"]][hw[f["Resource"]]]),rel_tol=1e-10)
        if len(f["Filename"].split("_")) == 3:
            mixed[f["Filename"]].add(applications[metric])
    path = out/"realdata_recovery"
    matches = rows(path/"matched_interference.csv")
    for r in matches:
        a,b = float(r["isolated"]),float(r["colocated"])
        assert math.isclose((1-b/a)*(1 if r["metric"]=="queries/duration" else -1),float(r["signed_degradation"]))
        if r["metric"]=="queries/duration":
            for side,value in (("isolated",a),("colocated",b)):
                file = root/r[f"{side}_source"]
                # Recover time and terminal query count directly from original log lines.
                doc = load(file)
                selected = [w[r[f"{side}_instance"]] for exp in doc["experiments"] for record in exp.values()
                            for t in record["experiment_record"] if t["starting_timestamp"]==r[f"{side}_timestamp"]
                            for w in t["workload_records"] if r[f"{side}_instance"] in w]
                assert len(selected)==1
                logs = selected[0]["workload_record"]["logs"]
                counters = [(float(seconds),int(count)) for bundle in logs for log in bundle.values() if isinstance(log,str)
                            for seconds,count in re.findall(r"--RESULTS:[^\n]*?time=([\d.]+)[^\n]*?queries=(\d+)",log)]
                assert any(math.isclose(count/seconds,value) for seconds,count in counters if seconds)
    return dict(fingerprints_matched=len(fingerprints),mixed_groups=sum(len(v)>1 for v in mixed.values()),
                grades=Counter(r["grade"] for r in rows(path/"candidate_pairs.csv")),
                colocation_keys=len({r["colocated_run"] for r in matches}),solo_keys=len({r["isolated_run"] for r in matches}),
                signed_degradation={r["scenario"]:float(r["signed_degradation"]) for r in matches})

if __name__ == "__main__":
    functions = [verify_hashes,verify_models,datasets,synthesis]
    chosen = set(sys.argv[1:]) or {f.__name__ for f in functions}
    print(json.dumps({f.__name__:f() for f in functions if f.__name__ in chosen}, indent=2))
