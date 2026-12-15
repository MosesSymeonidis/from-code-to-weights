"""Generate grayscale plots with explicit method-by-shape coverage."""
from collections import Counter
import csv
import json
from pathlib import Path
import shutil

from overall import HERE, ROOT, local_sources, select, r
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

STATUS={"memory_admission":"M","observed_oom":"O","correctness_failure":"V",
        "compilation_failure":"K","timeout":"T","incomplete_measurement":"I","never_executed":"N"}
FIELDS={"figure12.pdf":("end_to_end_ns",1e6,"End-to-end latency (ms)"),
        "figure13.pdf":("incremental_cuda_bytes",2**20,"Peak incremental GPU memory (MiB)")}

def end_status(rows,method):
    if r.complete_method(rows,method):
        return "complete"
    outcomes=set()
    for entry in rows:
        if entry.get("method")!=method or entry.get("phase")=="profile":
            continue
        if entry["type"]=="exclusion":
            outcomes.add("memory_admission")
        if entry["type"]=="failure":
            outcomes.add(entry.get("category") or "incomplete_measurement")
    return "|".join(sorted(outcomes)) if outcomes else "incomplete_measurement" if rows else "never_executed"

def main():
    archived,revised,_=r.read_sessions()
    retries=select(local_sources([HERE/"matched-runs"]))
    plt.rcParams.update({"font.family":"serif","font.size":8,"pdf.fonttype":42})
    isolation={}
    for file in sorted((HERE/"memory").glob("s3-c-*.jsonl")):
        events=[json.loads(line) for line in file.open() if line.endswith("\n")]
        for event in events:
            if event["event"] not in ("timing","single_copy_exact"):
                continue
            key=(event["n"],event["m"])
            shape=isolation.setdefault(key,Counter())
            shape[event["event"]]+=1
    support=[]
    results={}
    for a in "ABC":
        for n,m in r.DIMS:
            keys=[("azure",a,n,m,32,c) for c in range(5)]
            protocols=[("archive",archived),("revised",revised),
                       ("targeted",{k:entry[2] for k,entry in retries.items() if entry[3]})]
            label, dataset=next((x for x in reversed(protocols) if all(k in x[1] for k in keys)),protocols[0])
            methods=r.method_set(a,True)
            values={}
            for method in methods:
                records=[dataset.get(k,[]) for k in keys]
                groups=[r.complete_method(rows,method) for rows in records]
                statuses=[end_status(rows,method) for rows in records]
                for i,(k,state) in enumerate(zip(keys,statuses)):
                    history=[]
                    for stage, pool in protocols:
                        if k in pool:
                            records_=pool[k]
                            history.append(dict(protocol=stage,session=records_[0]["session"],
                                                status=end_status(records_,method),
                                                events=[x for x in records_ if x.get("method")==method and x["type"]
                                                        in ("failure","exclusion") and x.get("phase")!="profile"]))
                    support.append(dict(zip(r.KEYS,k),method=method, selected_protocol=label,
                                        selected_status=state,history=history))
                previous=None
                prior=protocols[:[name for name,_ in protocols].index(label)]
                for stage,pool in reversed(prior):
                    previous=next((pool for k in keys if k in pool),None)
                    if previous is not None:
                        break
                replaced_statuses=sorted({code for k in keys if previous is not None and k in previous
                                              for code in end_status(previous[k],method).split("|")
                                              if code in STATUS and code!="never_executed"})
                values[method]=dict(samples=groups,statuses=statuses,replaced_statuses=replaced_statuses)
            results[a,n,m]=(label,values)
    (HERE/"coverage.jsonl").write_text("".join(json.dumps(row)+"\n" for row in support))
    with (HERE/"coverage.csv").open("w") as f:
        writer=csv.writer(f)
        writer.writerow([*r.KEYS,"method","selected_protocol","selected_status","archive","revised","targeted"])
        for x in support:
            history={t["protocol"]:t["status"] for t in x["history"]}
            writer.writerow([*[x[k] for k in r.KEYS],x["method"],x["selected_protocol"],x["selected_status"],
                             *(history.get(key,"") for key in ("archive","revised","targeted"))])
    with (HERE/"coverage-matrices.md").open("w") as f:
        print("# Azure coverage at batch 32\n",file=f)
        print("Each cell lists the number of complete groups out of five and the selected protocol. Failure counts follow the protocol. Group records give all prior attempts and the original errors.\n",file=f)
        print("| Algorithm | Method | "+" | ".join(f"{n}×{m}" for n,m in r.DIMS)+" |",file=f)
        print("|---|---|"+"---|"*len(r.DIMS),file=f)
        for a in "ABC":
            for method in r.method_set(a,True):
                row=[]
                for n,m in r.DIMS:
                    label,values=results[a,n,m]
                    counts=Counter(values[method]["statuses"])
                    errors="".join(f", {v} {k.replace('_',' ')}" for k,v in counts.items() if k!="complete")
                    row.append(f'{counts["complete"]}/5 {label}{errors}')
                print(f"| {a} | {r.LABELS[method]} | "+" | ".join(row)+" |",file=f)
    for filename,(field,scale,ylabel) in FIELDS.items():
        fig=plt.figure(figsize=(5.65,8.5))
        grid=fig.add_gridspec(6,1, height_ratios=(2.6,.95)*3,hspace=.22,left=.22,right=.98,top=.89,bottom=.12)
        for i,a in enumerate("ABC"):
            methods=r.method_set(a,True)
            if field=="incremental_cuda_bytes": methods=methods[2:]
            ax=fig.add_subplot(grid[2*i])
            matrix=fig.add_subplot(grid[2*i+1],sharex=ax)
            for x,(n,m) in enumerate(r.DIMS):
                label, values=results[a,n,m]
                if label!="archive":
                    for sub in (ax,matrix):
                        sub.axvspan(x-.5,x+.5,color=".93" if label=="revised" else ".85",lw=0)
            for y,method in enumerate(methods):
                marker,gray,style=r.STYLE[method]
                pts=[]
                for x,(n,m) in enumerate(r.DIMS):
                    cell=results[a,n,m][1][method]
                    val=r.metric(cell["samples"],field)
                    pts.append(val/scale if val else np.nan)
                    missing=sorted({code for status in cell["statuses"] if status!="complete" for code in status.split("|")})
                    earlier=cell["replaced_statuses"]
                    condition=" ".join(STATUS.get(value,"!") for value in missing) if missing else "●"
                    if a=="C" and method=="frozen-inductor" and missing:
                        standalone=isolation.get((n,m),{})
                        if standalone.get("timing",0)==25:
                            condition+="*"
                        elif standalone.get("single_copy_exact"):
                            condition+="†"
                    if earlier and not missing:
                        condition += " ("+",".join(STATUS[z] for z in earlier)+")"
                    matrix.text(x,y,condition,ha="center",va="center",fontsize=6 if earlier else 7)
                ax.plot(range(len(pts)),pts,marker=marker,color=gray,ls=style,lw=1,ms=4)
            ax.set_title(f"Algorithm {a}",fontsize=8,loc="left",pad=2)
            ax.set_yscale("log")
            ax.tick_params(axis="x",labelbottom=False,length=0)
            ax.grid(axis="y",color=".86",lw=.4)
            matrix.set_xlim(-.5,len(r.DIMS)-.5)
            matrix.set_ylim(len(methods)-.5,-.5)
            matrix.set_yticks(range(len(methods)),[r.LABELS[k] for k in methods],fontsize=6)
            matrix.set_xticks(range(len(r.DIMS)),[f"{n}×{m}" for n,m in r.DIMS],fontsize=6)
            matrix.tick_params(length=0,axis="x",labelbottom=i==2)
            matrix.tick_params(length=0,axis="y")
            for x in range(len(r.DIMS)+1): matrix.axvline(x-.5,lw=.4,color=".7")
            for y in range(len(methods)+1): matrix.axhline(y-.5,lw=.4,color=".7")
        handles=[Line2D([0],[0],marker=r.STYLE[k][0],color=r.STYLE[k][1],ls=r.STYLE[k][2],
                        ms=4,label=r.LABELS[k]) for k in r.LABELS if field!="incremental_cuda_bytes" or k not in ("python","c")]
        handles += [Patch(facecolor="white",edgecolor=".6",label="Archive"),
                    Patch(facecolor=".93",edgecolor=".6",label="Revised"),
                    Patch(facecolor=".85",edgecolor=".6",label="Targeted")]
        fig.legend(handles=handles,ncol=4,loc="upper center",frameon=False,bbox_to_anchor=(.56,.993))
        fig.text(.028,.56,ylabel,rotation=90,ha="center",va="center")
        fig.text(.6,.085,"Workloads × hosts",ha="center")
        fig.text(.52,.05,"● Complete   M Admission   O OOM   V Correctness   K Compilation",ha="center")
        fig.text(.52,.032,"T Timeout   I Incomplete   N Never executed   ! Other error   ( ) Prior outcome",ha="center",fontsize=7)
        if any(isolation.get((n,m),{}).get("single_copy_exact") for n,m in ((256,128),(256,256))):
            fig.text(.53,.012,"* Isolated timed panel    † Isolated single-copy qualification",ha="center",fontsize=7)
        fig.savefig(HERE/filename)
        plt.close(fig)
    for name in ("figure9.pdf","figure11.pdf","table3.tex","table-supplement-b128.tex"):
        shutil.copyfile(ROOT/"s3opt-revised"/name,HERE/name)

if __name__=="__main__":
    main()
