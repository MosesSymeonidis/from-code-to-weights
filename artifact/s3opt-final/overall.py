"""Canonical session selection and descriptive configuration-level statistics."""
from collections import defaultdict
import csv
import gzip
import json
import re
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"s3opt-revised"))
import report as r
import numpy as np
import matplotlib.pyplot as plt

FINAL = ROOT/"representation_aware_synthesis/final_evaluation"
TARGET = "s3-opt-inductor"
BASELINES = ["frozen-inductor","pruned-inductor","python","c","plain-inductor",
             "compact-inductor","dense-gather-inductor","dense-tick-inductor"]
METRICS = ["end_to_end_ns","resident_ns","incremental_cuda_bytes"]
ARCHIVE = ROOT/"representation_aware_synthesis_gpu_evaluation.zip"

def select(sources):
    attempts = defaultdict(list)
    for priority, path, rows, closed in sources:
        if not rows or rows[0]["type"] != "session":
            continue
        key = tuple(rows[0][field] for field in r.KEYS)
        assert len({row["session"] for row in rows}) == 1, path
        attempts[key].append((priority, path, rows, closed and rows[-1]["type"]=="complete"))
    return {key: max(value, key=lambda x:(x[3],x[0])) for key,value in attempts.items()}

def historical_gpu():
    with zipfile.ZipFile(ARCHIVE) as z:
        prefix = "representation_aware_synthesis/final_evaluation/nc16-watch.965lahaj/"
        names = set(z.namelist())
        for path in sorted(names):
            if not (path.startswith(prefix) and Path(path).name.startswith("cuda-") and path.endswith(".jsonl")):
                continue
            rows = []
            for line in z.read(path).splitlines(keepends=True):
                if not line.endswith(b"\n"): break
                rows.append(json.loads(line))
            attempt = int(Path(path).stem.rsplit("-r",1)[1])
            yield (("cuda-supplement/" in path,attempt),f"{ARCHIVE.name}!/{path}",rows,
                   path.removesuffix(".jsonl")+".complete" in names)

def local_sources(folders):
    for priority, folder in enumerate(folders):
        for path in sorted(folder.glob("*.jsonl")):
            if path.name=="launches.jsonl":
                continue
            rows = [json.loads(line) for line in path.open() if line.endswith("\n")]
            yield (priority,int(re.search(r"[.-]r(\d+)$",path.stem).group(1))),str(path.relative_to(ROOT)),rows,path.with_suffix(".complete").exists()

def superseded(field):
    suite,a,n,m,*_ = field
    return (suite,a,n,m) in {("phase13","A",16,16),("phase12a","B",32,32),("weighted","C",32,32)}

def collect(platform, cohorts):
    grouped = defaultdict(dict)
    for key,value in cohorts.items():
        grouped[key[:-1]][key[-1]] = value
    selection, stats, signatures = [],[],{}
    for config, groups in sorted(grouped.items()):
        suite,a,n,m,b = config
        refs, inputs, session_rows = [],[],[]
        for cohort, (_, source, rows, closed) in sorted(groups.items()):
            scenario=next((x for x in rows if x["type"]=="scenarios"),{})
            refs.append(scenario.get("trajectory_sha256"))
            inputs.append(scenario.get("input_sha256"))
            session_rows.append(rows if closed else [])
            selection.append(dict(platform=platform, configuration=config, cohort=cohort, source=source,
                                  session=rows[0]["session"], closed=closed,
                                  input_sha256=inputs[-1], trajectory_sha256=refs[-1]))
        signatures[config]=(tuple(sorted(groups)),inputs,refs)
        structured= a=="C" and any(x.get("structured") for rows in session_rows for x in rows if x["type"]=="scenarios")
        target=[r.complete_method(rows,TARGET) for rows in session_rows]
        if not all(target): continue
        for baseline in BASELINES:
            base=[r.complete_method(rows,baseline) for rows in session_rows]
            if not all(base): continue
            metrics={}
            for metric in METRICS:
                if all(all(x.get(metric,0) for x in group) for group in [*base,*target]):
                    metrics[metric]=r.paired(base,target,metric)
            stats.append(dict(platform=platform,configuration=config,structured=structured,baseline=baseline,
                              cohorts=list(sorted(groups)), sessions=[g[0]["session"] for g in target],ratios=metrics))
    return selection,stats,signatures

def summarize(rows):
    return {metric: dict(n=len(vals), faster=sum(x>1 for x in vals), percent=100*sum(x>1 for x in vals)/len(vals),
                         median=float(np.median(vals)),minimum=min(vals),maximum=max(vals))
            for metric in METRICS if (vals:=[row["ratios"][metric][0] for row in rows if metric in row["ratios"]])}

def main():
    archive=select(historical_gpu())
    newer_synthetic=select(local_sources([ROOT/"s3opt-revised/synthetic-runs"]))
    def input_signature(key,entry):
        scenario=next((x for x in entry[2] if x["type"]=="scenarios"),None)
        if scenario and scenario.get("input_sha256"):
            return key[1:-1],scenario["input_sha256"]
        return None
    standardized_signatures={input_signature(key,entry) for key,entry in newer_synthetic.items() if entry[3]}
    retired={key[:-1]:"superseded_figure9_panel" for key in archive if superseded(key)}
    for key,entry in sorted(archive.items()):
        signature=input_signature(key,entry)
        if key[0]!="azure" and signature is not None and signature in standardized_signatures:
            retired.setdefault(key[:-1],"exact_input_group_reused_in_standardized_panel")
    gpu={key:row for key,row in archive.items() if key[:-1] not in retired}
    for folder in (ROOT/"s3opt-revised/azure-runs", ROOT/"s3opt-revised/synthetic-runs",
                   HERE/"matched-runs"):
        newer=select(local_sources([folder]))
        replaced={key[:-1] for key, entry in newer.items() if entry[3] and key[3]<=256 and
                  all(key[:-1]+(k,) in newer and newer[key[:-1]+(k,)][3] for k in range(5))}
        gpu={key:row for key,row in gpu.items() if key[:-1] not in replaced}
        gpu.update({key:row for key,row in newer.items() if key[:-1] in replaced})
    (HERE/"retired-synthetic-configurations.json").write_text(json.dumps(
        [dict(configuration=config,reason=reason) for config,reason in sorted(retired.items())],indent=2)+"\n")
    cpu=select(local_sources([FINAL/folder for folder in ("cpu","cpu-phase10b","cpu-supplement","cpu-repair")]))
    cpu={key:row for key,row in cpu.items() if key[:-1] not in retired}
    gpu_index,g,gs=collect("T4",gpu)
    cpu_index,c,cs=collect("CPU",cpu)
    for name,data in (("canonical-sessions",gpu_index+cpu_index),("configuration-statistics",g+c)):
        (HERE/f"{name}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in data))
    with (HERE/"canonical-treatment-raw.jsonl.gz").open("wb") as out:
        with gzip.GzipFile(filename="",fileobj=out,mode="wb",mtime=0) as zipped:
            for platform,cohorts in (("T4",gpu),("CPU",cpu)):
                for _,source,entries,closed in [cohorts[key] for key in sorted(cohorts)]:
                    for entry in entries:
                        zipped.write((json.dumps(dict(platform=platform,source=source,closed=closed,record=entry),
                                                 separators=(",",":"))+"\n").encode())
    common={config for config in gs.keys() & cs.keys() if config[0]=="azure" and
            gs[config]==cs[config] and all(gs[config][1])}
    platform_comparisons=[]
    for config in sorted(common):
        keys=[config+(group,) for group in gs[config][0]]
        for method in (TARGET,"frozen-inductor"):
            cpu_groups=[r.complete_method(cpu[key][2],method) if cpu[key][3] else [] for key in keys]
            gpu_groups=[r.complete_method(gpu[key][2],method) if gpu[key][3] else [] for key in keys]
            if not (all(cpu_groups) and all(gpu_groups)):
                continue
            cmed={field:r.metric(cpu_groups,field) for field in METRICS[:2]}
            gmed={field:r.metric(gpu_groups,field) for field in METRICS[:2]}
            platform_comparisons.append(dict(configuration=config,method=method,
                cpu_sessions=[rows[0]["session"] for rows in cpu_groups],
                gpu_sessions=[rows[0]["session"] for rows in gpu_groups],
                cpu_ns=cmed,gpu_ns=gmed,unpaired_cpu_over_gpu={key:cmed[key]/gmed[key] for key in cmed}))
    (HERE/"common-platform-comparisons.jsonl").write_text("".join(json.dumps(x)+"\n" for x in platform_comparisons))
    paired_gpu={(tuple(row["configuration"]),row["baseline"]) for row in g}
    paired_cpu={(tuple(row["configuration"]),row["baseline"]) for row in c}
    paired_common={key for key in paired_gpu & paired_cpu if key[0] in common}
    summary={}
    for platform,records in [("T4",g),("CPU",c),
                             ("T4 common Azure",[row for row in g if (tuple(row["configuration"]),row["baseline"]) in paired_common]),
                             ("CPU common Azure",[row for row in c if (tuple(row["configuration"]),row["baseline"]) in paired_common])]:
        for domain,filtered in [("overall",records),("Azure",[p for p in records if p["configuration"][0]=="azure"]),
                                ("distinct synthetic",[p for p in records if p["configuration"][0]=="synthetic-distinct"])]:
            for a in ("A","B","C","C structured","C arbitrary"):
                for baseline in BASELINES:
                    rows=[x for x in filtered if x["baseline"]==baseline and x["configuration"][1]==a[0] and
                          (len(a)==1 or x["structured"]==(a=="C structured"))]
                    if rows:
                        summary[" / ".join([platform,domain,a,baseline])]=summarize(rows)
        for baseline in ("python","c","all Direct variants","frozen-inductor"):
            rows=[row for row in records if row["baseline"]==baseline or
                  (baseline=="all Direct variants" and row["baseline"] in BASELINES[4:])]
            if rows:
                summary[" / ".join([platform,"overall","all algorithms",baseline])]=summarize(rows)
    (HERE/"overall-statistics.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (HERE/"overall-statistics.csv").open("w") as stream:
        writer=csv.writer(stream)
        writer.writerow(["platform","domain","algorithm","comparator","metric","n","wins","percent","median","minimum","maximum"])
        for key,row in summary.items():
            for metric,values in row.items():
                writer.writerow(key.split(" / ")+[metric,*values.values()])
    compilation = []
    for platform, sessions in (("T4",gpu),("CPU",cpu)):
        grouped = defaultdict(list)
        for key, entry in sorted(sessions.items()):
            grouped[key[:-1]].append(entry)
        for config, cohort_entries in grouped.items():
            for method in (TARGET,"frozen-inductor"):
                if not all(entry[3] for entry in cohort_entries):
                    continue
                compiled = [r.complete_method(entry[2],method) for entry in cohort_entries]
                eager = [r.complete_method(entry[2],method.replace("-inductor","-eager")) for entry in cohort_entries]
                if not (all(compiled) and all(eager)):
                    continue
                compilation.append(dict(platform=platform,configuration=config,method=method,
                                        sessions=[group[0]["session"] for group in compiled],
                                        ratios={metric:r.paired(eager,compiled,metric) for metric in METRICS[:2]}))
    (HERE/"compilation-statistics.jsonl").write_text("".join(json.dumps(row)+"\n" for row in compilation))
    (HERE/"compilation-summary.json").write_text(json.dumps({
        f"{platform} / {a} / {method}":summarize(relevant)
        for platform in ("T4","CPU") for a in "ABC" for method in (TARGET,"frozen-inductor")
        if (relevant:=[row for row in compilation if row["platform"]==platform and
                       row["configuration"][1]==a and row["method"]==method])
    },indent=2)+"\n")
    values=[[x["ratios"]["end_to_end_ns"][0] for x in g if x["baseline"]=="frozen-inductor" and
             x["configuration"][1]==a] for a in "ABC"]
    plt.rcParams.update({"font.family":"serif","font.size":9,"pdf.fonttype":42})
    fig,ax=plt.subplots(figsize=(3.5,2.7))
    ax.boxplot(values,patch_artist=True,boxprops={"facecolor":".86"},medianprops={"color":"black"},
               flierprops={"marker":"o","markersize":2,"markerfacecolor":".35"})
    ax.set_xticks([1,2,3],[f"{a}\n(n={len(v)})" for a,v in zip("ABC",values)])
    ax.set_yscale("log",base=2)
    ax.axhline(1,lw=.7,ls="--",color=".45")
    ax.set_ylabel("Paired end-to-end speedup over S3")
    ax.grid(axis="y",color=".9")
    fig.tight_layout()
    fig.savefig(HERE/"figure14.pdf")
    print("S3 pairs per algorithm",*[len(v) for v in values],"; common Azure identities",len(common))
    assert len({(x["platform"],tuple(x["configuration"]),x["cohort"]) for x in gpu_index+cpu_index})==len(gpu_index+cpu_index)

if __name__=="__main__":
    main()
