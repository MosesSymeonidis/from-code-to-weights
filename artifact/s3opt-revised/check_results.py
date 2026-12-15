"""Verify what can actually be supported by the current closed snapshot."""
from collections import Counter
import csv
import json
from pathlib import Path
from report import KEYS, complete_method, method_set, read_sessions

here=Path(__file__).resolve().parent
archived,revised,pending=read_sessions()
input_path=here/"synthetic-input-manifest.json"
inputs={(x["algorithm"],x["cohort"]):x["ids"] for x in map(dict,json.loads(input_path.read_text()))}
queues={suite:[tuple(row[k] for k in KEYS) for row in map(json.loads,(here/file).open())]
        for suite,file in (("azure","azure-tasks.jsonl"),("synthetic-distinct","synthetic-tasks.jsonl"))}
assert len(queues["azure"])==30 and len(queues["synthetic-distinct"])==105
assert set(revised)<=set(sum(queues.values(),[]))
counts=Counter()
observed=[]
validation=[]
for key,rows in revised.items():
    suite,a,n,m,b,c=key
    assert rows[-1]["rounds"]==5 and rows[-1]["warmups"]==3
    assert rows[0]["harness_revision"]==3 and rows[0]["gpu"]=="Tesla T4"
    scenarios=[x for x in rows if x["type"]=="scenarios"]
    assert len(scenarios)==1
    s=scenarios[0]
    if suite=="azure":
        orig=next(x for x in archived[key] if x["type"]=="scenarios")
        assert all(s[k]==orig[k] for k in ("input_sha256","trajectory_sha256","ids","historical_id"))
    else:
        assert s["ids"]==inputs[a,c][:b]
        assert not s["structured"]
    assert rows[-1]["planned"] and set(rows[-1]["planned"])==set(method_set(a,suite=="azure"))
    admission={x["method"]:x for x in rows if x["type"]=="admission"}
    for m in method_set(a,suite=="azure"):
        measured=complete_method(rows,m)
        if measured:
            counts[suite,"qualified_method_group"]+=1
            high=max(r["incremental_cuda_bytes"] or 0 for r in measured)
            arow=admission[m]
            validation.append([*key,m,arow["host_estimate_bytes"],arow["host_limit_bytes"],
                               arow["gpu_estimate_bytes"],arow["gpu_limit_bytes"],
                               max(r["process_host_hwm_bytes"] for r in measured),
                               max((r["peak_cuda_bytes"] or 0) for r in measured) or None,
                               high if arow["gpu_estimate_bytes"] is not None else None])
            if admission[m]["gpu_estimate_bytes"] is not None:
                observed.append((key,m,high,admission[m]["gpu_estimate_bytes"]))
        else:
            assert any(r.get("method")==m and r["type"] in ("failure","exclusion") for r in rows), (key,m)
    for x in rows:
        if x["type"]=="exclusion":
            assert x["host_estimate_bytes"]>x["host_limit_bytes"] or (
                x["gpu_estimate_bytes"] is not None and x["gpu_estimate_bytes"]>x["gpu_limit_bytes"])
            counts[suite,"admission_exclusion"]+=1
        if x["type"]=="failure":
            counts[suite,x.get("category",x["phase"])]+=1
for suite,keys in queues.items():
    counts[suite,"workers_closed"]=sum(k in revised for k in keys)
    counts[suite,"workers_in_progress"]=sum(pending.get(k,{}).get("event")=="launch" for k in keys)
    counts[suite,"workers_failed"]=sum(k not in revised and pending.get(k,{}).get("event")=="exit" for k in keys)
    counts[suite,"workers_unstarted"]=sum(k not in pending for k in keys)
with (here/"revised-memory-observations.csv").open("w") as f:
    writer=csv.writer(f)
    writer.writerow([*KEYS,"method","host_estimate_bytes","host_limit_bytes","gpu_estimate_bytes",
                     "gpu_limit_bytes","max_process_hwm_bytes","max_allocator_peak_bytes",
                     "max_incremental_cuda_bytes"])
    writer.writerows(sorted(validation))
violations=[(key,m,high,estimate) for key,m,high,estimate in observed if high>estimate]
status={"queues":{s:{k:v for (s2,k),v in counts.items() if s==s2} for s in queues},
        "revised_gpu_method_groups_checked_against_estimates":len(observed),
        "revised_gpu_estimate_underestimates":violations}
(here/"run-status.json").write_text(json.dumps(status,indent=2)+"\n")
print(json.dumps(status,indent=2))
