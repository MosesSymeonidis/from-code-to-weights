"""Check claims against the source joins and explicit correctness/admission records."""
from collections import Counter, defaultdict
import gzip
import json
import math
import statistics
import subprocess

from overall import HERE, ROOT, historical_gpu, local_sources, select, collect, r

def read(path):
    return [json.loads(line) for line in path.open() if line.endswith("\n")]

def main():
    old, revised, _ = r.read_sessions()
    targets=select(local_sources([HERE/"matched-runs"]))
    target_counts=Counter()
    for key,(_,path,rows,closed) in targets.items():
        if not closed:
            print("Incomplete targeted attempt",path)
            continue
        antecedent=revised.get(key)
        if antecedent:
            prior,now=(next(x for x in group if x["type"]=="scenarios") for group in (antecedent,rows))
            assert all(prior[k]==now[k] for k in ("input_sha256","trajectory_sha256","ids"))
        assert rows[-1]["rounds"]==5 and rows[-1]["warmups"]==3
        assert rows[0]["harness_revision"]==4
        for method in rows[-1]["planned"]:
            if r.complete_method(rows,method):
                target_counts["complete"]+=1
                continue
            reasons=[x for x in rows if x.get("method")==method and x["type"] in ("failure","exclusion")]
            assert reasons,(path,method)
            for x in reasons:
                target_counts[x.get("category",x.get("reason"))]+=1
    print("Selected targeted method-group outcomes",dict(target_counts))
    assert target_counts["complete"]==85 and target_counts["memory_admission"]==5, target_counts
    assert len(targets)==20
    for backend in ("cpu-eager","cuda-eager","cuda-inductor"):
        final=read(HERE/"logs"/f"requalify-{backend}.jsonl")[-1]
        assert final["event"]=="complete" and final["failed"]==0
        assert (final["passed"],final["state_checks"])==(1084,20540)
    for group in range(5):
        isolated=read(HERE/"memory"/f"s3-c-256x128-{group}-r2.jsonl")
        counts=Counter(x["event"] for x in isolated)
        assert counts["timing"]==counts["resident_timing"]==5 and counts["single_copy_exact"]==1
        assert not counts["failure"] and not counts["exclusion"]
        assert next(x for x in isolated if x["event"]=="single_copy_exact")["state_checks"]==8224
    large=read(HERE/"memory/s3-c-256x256-0.jsonl")
    assert any(x["event"]=="single_copy_exact" and x["state_checks"]==8224 for x in large)
    assert large[-1]["event"]=="exclusion" and large[-1]["reason"]=="memory_admission"
    assert not any(x["event"] in ("failure","timing") for x in large)
    canonical={row["session"]:row for row in read(HERE/"canonical-sessions.jsonl")}
    assert len(canonical)==len(read(HERE/"canonical-sessions.jsonl"))
    seen=set()
    timed=defaultdict(dict)
    gates=set()
    with gzip.open(HERE/"canonical-treatment-raw.jsonl.gz","rt") as f:
        for record in map(json.loads,f):
            row=record["record"]
            key=row["session"]
            assert key in canonical and canonical[key]["source"]==record["source"]
            if row["type"]=="gate" and row["exact"]:
                gates.add((key,row["method"]))
            if row["type"]=="timing":
                sample=(key,row["method"])
                assert row["repetition"] not in timed[sample]
                timed[sample][row["repetition"]]=row
            if row["type"]=="session":
                assert key not in seen
                seen.add(key)
    assert seen==set(canonical)
    stats=read(HERE/"configuration-statistics.jsonl")
    keys={(row["platform"],tuple(row["configuration"]),row["baseline"]) for row in stats}
    assert len(keys)==len(stats)
    def check_ratios(row,numerator,denominator):
        samples=[(timed[session,numerator],timed[session,denominator]) for session in row["sessions"]]
        for session,(left,right) in zip(row["sessions"],samples,strict=True):
            assert (session,numerator) in gates and (session,denominator) in gates
            assert set(left)==set(right)==set(range(5))
        for metric,(point,lo,hi) in row["ratios"].items():
            independently=statistics.median(statistics.median(left[i][metric]/right[i][metric] for i in range(5))
                                            for left,right in samples)
            assert math.isclose(independently,point,rel_tol=1e-12)
            assert 0 < lo <= point <= hi

    for row in stats:
        check_ratios(row,row["baseline"],"s3-opt-inductor")
        for session,cohort in zip(row["sessions"],row["cohorts"],strict=True):
            info=canonical[session]
            assert info["closed"] and info["configuration"]==row["configuration"] and info["cohort"]==cohort
        assert all(len(triple)==3 and min(triple)>0 for triple in row["ratios"].values())
    for row in read(HERE/"compilation-statistics.jsonl"):
        check_ratios(row,row["method"].replace("-inductor","-eager"),row["method"])
        assert all(canonical[session]["configuration"]==row["configuration"] for session in row["sessions"])
        assert all(0 < values[1] <= values[0] <= values[2] for values in row["ratios"].values())
    assert Counter(row["configuration"][1] for row in stats
                   if row["platform"]=="T4" and row["baseline"]=="frozen-inductor")==dict(A=71,B=60,C=68)
    assert all(row["configuration"][3]<=256 for row in canonical.values())
    hist=select(historical_gpu())
    _,archive,_=collect("T4",hist)
    assert Counter(row["configuration"][1] for row in archive
                   if row["baseline"]=="frozen-inductor")==dict(A=70,B=63,C=64)
    for x in read(HERE/"coverage.jsonl"):
        sel=[h for h in x["history"] if h["protocol"]==x["selected_protocol"]]
        assert len(sel)==1 and sel[0]["status"]==x["selected_status"]
    for fn in ("figure9.pdf","figure11.pdf","figure12.pdf","figure13.pdf","figure14.pdf"):
        subprocess.run(["/usr/bin/pdfinfo",str(HERE/fn)],stdout=subprocess.DEVNULL,check=True)
    subprocess.run(["sha256sum","-c","pilot_evaluation/design.sha256"],
                   cwd=ROOT/"representation_aware_synthesis",check=True)
    import hashlib
    designs=ROOT/"representation_aware_synthesis/EXPERIMENT_MANIFEST.json"
    for checkpoint in json.loads(designs.read_text())["original_checkpoints"].values():
        assert hashlib.sha256((ROOT/checkpoint["path"]).read_bytes()).hexdigest()==checkpoint["sha256"]
    print(f"{len(canonical)} unique canonical sessions and {len(stats)} complete configuration comparisons.")
    print("The 197-comparison original figure population was independently reproduced.")

if __name__=="__main__":
    main()
