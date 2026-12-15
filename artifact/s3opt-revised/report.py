"""Rebuild publication artifacts from archived and mirrored completed T4 sessions."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "s3opt-audit"

LABELS = {"python":"Python", "c":"Optimized C", "plain-inductor":"Direct",
          "compact-inductor":"Direct compact", "dense-gather-inductor":"Direct dense",
          "frozen-inductor":"S3", "s3-opt-inductor":"S3-Opt"}
STYLE = dict(zip(LABELS, zip("os^DvPX", ("0.45","0.15","0.35","0.6","0.28","0.55","0.0"),
                            ("-", "--", "-.", ":", "--", "-.", "-"))))
DIMS = [(16,16),(32,32),(64,32),(64,64),(128,64),(128,128),(256,128),(256,256)]
BATCHES = [1,8,32,64,128,256,512]
FIELDS = ("end_to_end_ns", "resident_ns", "incremental_cuda_bytes", "pack_ns",
          "transfer_ns", "prepared_ns", "readout_ns")
KEYS = ("suite","algorithm","n","m","batch","cohort")


def method_set(a, structured):
    direct = ["plain-inductor"] if a != "C" else (
        ["compact-inductor","dense-gather-inductor"] if structured else ["dense-gather-inductor"])
    return ["python","c", *direct,"frozen-inductor","s3-opt-inductor"]


def complete_method(records, method):
    gates = {r["session"] for r in records if r["type"]=="gate" and r["method"]==method and r["exact"]}
    rows = sorted([r for r in records if r["type"]=="timing" and r["method"]==method],
                  key=lambda r:r["repetition"])
    if [r["repetition"] for r in rows] == list(range(5)) and len({r["session"] for r in rows})==1 and rows[0]["session"] in gates:
        return rows
    return []


def read_sessions():
    archived = defaultdict(list)
    for x in map(json.loads,(AUDIT/"records.jsonl").open()):
        if x["selected"]:
            row=x["record"]
            archived[tuple(row[k] for k in KEYS)].append(row)
    revised, pending = {}, {}
    for folder in (HERE/"azure-runs", HERE/"synthetic-runs"):
        journal = folder/"launches.jsonl"
        if journal.exists():
            for line in journal.open():
                if line.endswith("\n"):
                    row=json.loads(line)
                    pending[tuple(row[k] for k in KEYS)] = row
        for path in sorted(folder.glob("*.complete")):
            r = [json.loads(line) for line in path.with_suffix(".jsonl").open()]
            key=tuple(r[0][k] for k in KEYS)
            assert r[-1]["type"]=="complete" and len({x["session"] for x in r})==1
            revised[key]=r
    return archived,revised,pending


def metric(groups, field):
    if any(not rows for rows in groups):
        return None
    if groups[0][0][field] is None:
        return None
    return float(np.median([np.median([r[field] for r in rows]) for rows in groups]))


def paired(reference, target, field):
    ratios=[]
    for controls, candidates in zip(reference,target):
        assert len(controls)==len(candidates)==5
        assert [(x["session"], x["repetition"]) for x in controls]==[(x["session"],x["repetition"]) for x in candidates]
        ratios.append([r[field]/t[field] for r,t in zip(controls,candidates)])
    # Same nested draw scheme and seed as the trace analysis. Reduce each resampled
    # group first to match the paper's S3-Opt group-level point statistic.
    rng=np.random.default_rng(20201201)
    x=np.asarray(ratios)
    group=rng.integers(len(x),size=(10000,len(x),1))
    round_=rng.integers(5,size=(10000,len(x),5))
    samples=np.median(np.median(x[group,round_],axis=2),axis=1)
    return [float(np.median(np.median(x,axis=1))), *map(float,np.quantile(samples,[.025,.975]))]


def tex_table(file, title, label, rows):
    with (HERE/file).open("w") as f:
        print(r"\begin{table*}\centering", file=f)
        print(r"\caption{"+title+r"}\label{"+label+"}",file=f)
        print(r"\begin{tabular}{llrrrr}\toprule",file=f)
        print(r"Algorithm & Method & E2E (ms) & Resident (ms) & MiB & E2E speedup [95\% CI] \\ \midrule",file=f)
        for a,b,method,metrics,ci in rows:
            e2e,resident,gpu=[f"{v:.2f}" if v is not None else "---" for v in metrics]
            speed = f"{ci[0]:.2f}$\\times$ [{ci[1]:.2f}, {ci[2]:.2f}]" if ci else "---"
            print(f"{a} & {LABELS[method]} & {e2e} & {resident} & {gpu} & {speed} "+r"\\",file=f)
        print(r"\bottomrule\end{tabular}\end{table*}",file=f)


def plot_lines(filename, panels, ticks, ylabel, xlabel, methods, logarithmic=True):
    fig, axes=plt.subplots(len(panels),1,figsize=(5.4,6.1),sharex=True)
    for ax,(a,series) in zip(axes,panels):
        for method, points in series.items():
            marker,gray,line=STYLE[method]
            ax.plot(range(len(points)), [np.nan if v is None else v for v in points],
                    color=gray,marker=marker,ls=line,ms=4,lw=1)
        if logarithmic:
            ax.set_yscale("log")
        if not any(v is not None for points in series.values() for v in points):
            ax.set_ylim(1,100)
            ax.text(.5,.4,"Awaiting complete matched sessions",ha="center",transform=ax.transAxes,fontsize=8)
        ax.text(.02,.92,"Algorithm "+a,transform=ax.transAxes,va="top",fontsize=9)
        ax.grid(axis="y",color=".87",lw=.4)
    axes[-1].set_xticks(range(len(ticks)),ticks,rotation=25 if len(ticks)>7 else 0)
    axes[-1].set_xlabel(xlabel)
    fig.supylabel(ylabel)
    handles=[plt.Line2D([0],[0],marker=STYLE[m][0],color=STYLE[m][1],ls=STYLE[m][2],ms=4,label=LABELS[m]) for m in methods]
    fig.legend(handles=handles,ncol=4,loc="upper center",frameon=False,fontsize=8)
    fig.tight_layout(rect=(.03,0,1,.92))
    fig.savefig(HERE/filename)
    plt.close(fig)


def fig11(archive):
    stage_fields=("pack_ns","transfer_ns","prepared_ns","readout_ns")
    fig,axes=plt.subplots(3,1,figsize=(5.4,5.9),sharex=True)
    from matplotlib.patches import Patch
    hatches=dict(zip(LABELS, ("", "//", "..", "oo", "xx", "++", "\\")))
    for a,ax in zip("ABC",axes):
        methods=method_set(a,True)
        width=.75/len(methods)
        for i,method in enumerate(methods):
            groups=[complete_method(archive["azure",a,64,64,32,c],method) for c in range(5)]
            assert all(groups)
            stage_values=[metric(groups,f) for f in stage_fields]
            means=[v/1e6 if v is not None else np.nan for v in stage_values]
            ax.bar(np.arange(4)+(i-(len(methods)-1)/2)*width,means,width=width,
                   color=STYLE[method][1],edgecolor="black",linewidth=.4,
                   hatch=hatches[method],label=LABELS[method])
        ax.set_yscale("log")
        ax.set_title(f"Algorithm {a}",loc="left",fontsize=9)
        ax.grid(axis="y",alpha=.25)
    axes[-1].set_xticks(range(4),["Pack","Transfer","Compute","Readout"])
    fig.supylabel("Stage latency (ms)")
    handles=[Patch(facecolor=STYLE[m][1], edgecolor="black", hatch=hatches[m],label=LABELS[m]) for m in LABELS]
    fig.legend(handles=handles,ncol=4,loc="upper center",frameon=False,fontsize=8)
    fig.tight_layout(rect=(.03,0,1,.92))
    fig.savefig(HERE/"figure11.pdf")
    plt.close(fig)


def main():
    archive,new,pending=read_sessions()
    plt.rcParams.update({"font.family":"serif","font.size":9,"pdf.fonttype":42})
    report_rows, supplement, intervals = [],[],[]
    for a,b in (("A",32),("B",32),("C",32),("B",128)):
        methods=method_set(a,True)
        samples={m:[complete_method(archive["azure",a,64,64,b,c],m) for c in range(5)] for m in methods}
        for m,g in samples.items():
            values=[metric(g,f) for f in FIELDS]
            ci=paired(g,samples["s3-opt-inductor"],"end_to_end_ns") if m!="s3-opt-inductor" else None
            row=(a,b,m,[v/d if v is not None else None for v,d in zip(values,(1e6,1e6,2**20))],ci)
            (supplement if b==128 else report_rows).append(row)
            intervals.append(dict(algorithm=a,batch=b,method=m,medians=dict(zip(FIELDS,values)),
                                  e2e_speedup=ci, resident_speedup=paired(g,samples["s3-opt-inductor"],"resident_ns") if ci else None))
    caption = ("Matched trace-driven performance at $64\\times64$ with batch size 32. Each entry is the "
               "median of five scenario-group medians, with five rounds per group. Speedup is method latency "
               "divided by S3-Opt latency in the same round. Intervals use nested group and round resampling.")
    tex_table("table3.tex",caption,"tab:revised-matched",report_rows)
    tex_table("table-supplement-b128.tex",caption.replace("size 32","size 128 for Algorithm B"),
              "tab:revised-b128",supplement)
    (HERE/"paired-results.json").write_text(json.dumps(intervals,indent=2)+"\n")
    fig11(archive)

    coverage=[]
    scalability=[]
    old_panels={"latency":[],"memory":[]}
    new_panels={"latency":[],"memory":[]}
    synthetic=[]
    for a in "ABC":
        for tag,dimensions,batches,apanels in (
            ("azure",DIMS,[32],new_panels),("synthetic-distinct",[(32,32)],BATCHES,None)):
            methods=method_set(a,tag=="azure")
            series={m:[] for m in methods}
            mem={m:[] for m in methods[2:]}
            old_series={m:[] for m in methods}
            old_mem={m:[] for m in methods[2:]}
            for n,m in dimensions:
                for b in batches:
                    keys=[(tag,a,n,m,b,c) for c in range(5)]
                    archived_keys = [("weighted", *k[1:]) for k in keys] if tag=="synthetic-distinct" and a=="C" else keys
                    original={method:[complete_method(archive.get(k,[]),method) for k in archived_keys] for method in methods}
                    fresh={method:[complete_method(new.get(k,[]),method) for k in keys] for method in methods}
                    fresh_panel = all(k in new for k in keys)
                    eligible_panel = fresh if fresh_panel else original
                    full_synthetic = all(all(v) for v in eligible_panel.values())
                    for method in methods:
                        # Switch the entire panel at a shape to the revised sessions together.
                        selected=eligible_panel[method]
                        val=metric(selected,"end_to_end_ns") if tag=="azure" or full_synthetic else None
                        series[method].append(val/1e6 if val is not None else None)
                        old_val=metric(original[method],"end_to_end_ns")
                        old_series[method].append(old_val/1e6 if old_val is not None else None)
                        if method in mem:
                            val=metric(selected,"incremental_cuda_bytes")
                            mem[method].append(val/2**20 if val is not None else None)
                            val=metric(original[method],"incremental_cuda_bytes")
                            old_mem[method].append(val/2**20 if val is not None else None)
                        reference= fresh["s3-opt-inductor"] if fresh_panel else original["s3-opt-inductor"]
                        if val is not None or all(selected):
                            if tag=="azure" or full_synthetic:
                                scalability.append(dict(suite=tag,algorithm=a,n=n,m=m,batch=b,method=method,
                                        protocol="revised" if fresh_panel else "archived",
                                        sessions=[group[0]["session"] for group in selected],
                                        medians={f:metric(selected,f) for f in FIELDS},
                                        e2e_speedup=paired(selected,reference,"end_to_end_ns")
                                            if method!="s3-opt-inductor" and all(reference) else None))
                        for k,old,run in zip(keys,original[method],fresh[method]):
                            rows=new.get(k,[])
                            events=[x for x in rows if x.get("method")==method and x["type"] in ("failure","exclusion")]
                            status="complete" if run else "|".join(sorted({x.get("category",x.get("reason","failure")) for x in events if x.get("phase")!="profile"}))
                            if not status:
                                launch=pending.get(k,{})
                                status=("incomplete_measurement" if rows else "in_progress" if launch.get("event")=="launch"
                                        else "timeout" if launch.get("returncode")==124 else
                                        "worker_failed" if launch.get("event")=="exit" else "never_executed")
                            coverage.append([*k,method,len(old),len(run),status,
                                             "|".join(str(x.get("error",x.get("reason",""))) for x in events)])
            if apanels is None:
                synthetic.append((a,series))
            else:
                apanels["latency"].append((a,series))
                apanels["memory"].append((a,mem))
                old_panels["latency"].append((a,old_series))
                old_panels["memory"].append((a,old_mem))
    with (HERE/"scalability-results.jsonl").open("w") as f:
        for record in scalability:
            print(json.dumps(record),file=f)
    with (HERE/"scalability-summary.md").open("w") as f:
        print("# Complete revised scalability measurements\n",file=f)
        print("Each entry uses five groups and five rounds. End-to-end speedups are paired against S3-Opt. "
              "See the coverage matrix for methods with missing groups.\n",file=f)
        print("| Suite | Algorithm | Shape | Batch | Method | E2E (ms) | GPU (MiB) | Speedup [95% CI] |",file=f)
        print("|---|---|---|---:|---|---:|---:|---:|",file=f)
        for x in scalability:
            if x["protocol"]!="revised":
                continue
            e2e=x["medians"]["end_to_end_ns"]/1e6
            peak=x["medians"]["incremental_cuda_bytes"]
            memory=f"{peak/2**20:.2f}" if peak is not None else "—"
            ci=x["e2e_speedup"]
            speed=f"{ci[0]:.2f} [{ci[1]:.2f}, {ci[2]:.2f}]" if ci else "—"
            print(f'| {x["suite"]} | {x["algorithm"]} | {x["n"]}×{x["m"]} | {x["batch"]} | '
                  f'{LABELS[x["method"]]} | {e2e:.2f} | {memory} | {speed} |',file=f)
    with (HERE/"coverage.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow([*KEYS,"method","archived_rounds","revised_rounds","revised_status","detail"])
        w.writerows(coverage)
    with (HERE/"coverage-matrices.md").open("w") as f:
        print("# Matched group coverage\n",file=f)
        print("Each cell lists archive/revised counts of groups with all five qualified rounds. "
              "A revised admission or failure remains in the raw logs and coverage.csv.\n",file=f)
        for tag, cols, titles in (
            ("azure",[(n,m,32) for n,m in DIMS],[f"{n}×{m}" for n,m in DIMS]),
            ("synthetic-distinct",[(32,32,b) for b in BATCHES],[str(b) for b in BATCHES])):
            print("## "+("Azure, batch 32" if tag=="azure" else "Distinct synthetic, 32×32")+"\n",file=f)
            print("| Algorithm | Method | "+" | ".join(titles)+" |",file=f)
            print("|---|---|"+"---:|"*len(cols),file=f)
            for a in "ABC":
                for method in method_set(a,tag=="azure"):
                    cells=[]
                    for n,m,b in cols:
                        rows=[r for r in coverage if r[:5]==[tag,a,n,m,b] and r[6]==method]
                        assert len(rows)==5
                        cells.append(f"{sum(r[7]==5 for r in rows)}/{sum(r[8]==5 for r in rows)}")
                    print(f"| {a} | {LABELS[method]} | "+" | ".join(cells)+" |",file=f)
            print(file=f)
    dims=[f"{n}×{m}" for n,m in DIMS]
    plot_lines("figure9.pdf",synthetic,[str(b) for b in BATCHES],"End-to-end batch latency (ms)","Batch size",
               [m for m in LABELS if m!="compact-inductor"])
    for panels,suffix in ((new_panels,""),(old_panels,"-archived")):
        plot_lines(f"figure12{suffix}.pdf",panels["latency"],dims,"End-to-end batch latency (ms)","Workloads × hosts",list(LABELS))
        plot_lines(f"figure13{suffix}.pdf",panels["memory"],dims,"Peak incremental GPU memory (MiB)","Workloads × hosts",list(LABELS)[2:])
    assert len(report_rows)==16 and len(supplement)==5
    print(f"Matched Table 3 rows {len(report_rows)}, supplement {len(supplement)}, revised completed workers {len(new)}")


if __name__=="__main__":
    main()
