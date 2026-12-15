"""Recover qualified archive rows, merge completed new cells, and render figures."""
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]
BATCHES = [1,4,8,16,32,64,128,256,512]
MODELS = dict(python="Original Python", attention="Programmed Attention", mlp="Programmed MLP",
              **{"C1-3":"S1 · C1-3", "C-range-1":"S2 · C-range-1", "C3-1":"S3 · C3-1"})
MODES = {"prepared":"Prepared inputs", "end_to_end":"Raw to host final"}
OLD = "phase13/timings.jsonl"
RAW = "phase13/raw_timings.csv"


def events(path):
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.endswith("\n"):
                    yield json.loads(line)


def archive():
    manifest = json.loads((OUT/"phase13/evaluation_dataset_manifest.json").read_text())
    bundle = OUT/"phase13/models.json"
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == manifest_bundle
    scenarios = OUT/"phase13/scenarios.jsonl.gz"
    assert hashlib.sha256(scenarios.read_bytes()).hexdigest() == manifest["scenarios_sha256"]
    with gzip.open(scenarios,"rt") as f:
        items = [x for line in f if (x := json.loads(line))["policy"] == "4c" and len(x["order"]) == 32]
    summary = pd.read_csv(OUT/RAW)
    data = summary.query("policy == '4c' and n == 32 and m == 32 and backend == 'compiled' and batch in [1,8]").copy()
    assert len(data) == 48
    assert set(data.model) == set(MODELS)
    original = pd.DataFrame([r for r in events(OUT/OLD) if r["policy"]=="4c" and r["n"]==32 and r["m"]==32 and r["backend"]=="compiled"])
    keys = ["policy","n","m","backend","batch","cohort","rep","mode","model","total_ns"]
    archive_pairs = data.merge(original,on=keys,validate="one_to_one",suffixes=("", "_log"))
    assert len(archive_pairs)==len(data)
    for key in ("encoding_ns","packing_ns","upload_ns","compute_ns","download_ns","decode_ns","peak_cuda_bytes"):
        assert np.allclose(archive_pairs[key],archive_pairs[f"{key}_log"],equal_nan=True)
    checks = [r for r in events(OUT/"phase13/checks.jsonl") if r["policy"]=="4c" and r["n"]==32 and r["m"]==32
              and r["backend"]=="compiled" and r["cohort"]==0]
    for b in (1,8):
        ids = [x["id"] for x in items[:b]]
        digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        assert data.loc[data.batch==b,"ordered_lane_sha256"].eq(digest).all()
        gates = [r for r in checks if r["batch"]==b]
        assert len(gates)==5 and all(r["ids"]==ids and r["errors"]==0 for r in gates)
    data["source"] = OLD
    data["origin"] = "recovered"
    return data


def inventory():
    notes = [
        ("1–2","BENCHPILOT_LOOPEDWSP_CODEX_PLAN.md; docs",
         "Planning and setup. No weighted compiled CUDA timing artifact in the Phase 1–2 record."),
        ("3–8","phase3; phase4a; phase4b; phase4c; phase5; phase6; phase7; phase8",
         "Placement baselines, original circuits and correctness suites. No matched compiled CUDA weighted batch grid."),
        ("9","phase9","Historical expanded-shape CPU transfer and latency; incompatible backend."),
        ("10–10B","phase10; phase10b/raw_timing-4c.csv","Validated CPU traces with historical banks, not compiled CUDA batch timing."),
        ("11","phase11/remote; phase11/timing_boundary_audit.md",
         "Resident and pre-encoded CPU-to-readout metrics. Conventional raw log includes a full trace. Historical fixtures and exact timer contract differ."),
        ("12","phase12/remote; phase12/paired_speedups.csv",
         "Compiled CUDA C-range-1 versus ctypes C only. Larger batches tile eight inputs."),
        ("12A","phase12a/remote; phase12a/prepared_input_results.csv; phase12a/end_to_end_results.csv; phase12a/confirmation_results.csv",
         "Some Python and CUDA measurements exist. Different archived fixtures, adapter variants, repeated lanes in scale/confirmation and manual tiling. Confirmation compares to C."),
        ("13","phase13/raw_timings.csv; phase13/timings.jsonl; phase13/checks.jsonl; phase13/models.json; phase13/remote_environment.txt",
         "Matched native Python and all five required compiled float32 banks at batches 1 and 8. One cohort, two rounds."),
        ("13","phase13/supp_timings.jsonl; phase13/host_memory.jsonl",
         "Supplementary challenge runs and NumPy host tracing do not fill the weighted CUDA grid."),
    ]
    rows = [dict(phase=p,source=s,assessment=a) for p,s,a in notes]
    historical = sorted((OUT/"phase11/remote").glob("t4-compile-f32-*.jsonl"))
    historical += sorted((OUT/"phase12/remote").glob("*.jsonl"))
    historical += sorted((OUT/"phase12a/remote").glob("*.jsonl"))
    for path in historical:
        counts = {}
        for r in events(path):
            n = r.get("n",32 if path.parent.parent.name=="phase12" else None)
            if r.get("event") not in ("timing","pair") or r.get("policy","4c")!="4c" or n!=32 or r.get("m",n)!=32 or r.get("batch") not in BATCHES:
                continue
            model = r.get("model",r.get("engine",""))
            cases = r.get("cases",[])
            key = (r["batch"],r.get("mode",""),model,str(r.get("variant","")),r.get("sha256",""),
                   r.get("tile"), len(set(cases)) if isinstance(cases,list) else "")
            counts[key] = counts.get(key,0)+1
        for (batch,mode,model,variant,sha,tile,distinct), count in counts.items():
            rows.append(dict(phase=path.parent.parent.name,source=str(path.relative_to(OUT)), batch=batch,
                             mode=mode, model=model, variant=variant, checkpoint_hash=sha, tile=tile,
                             distinct_case_labels=distinct, observations=count, assessment="Historical; excluded from matched matrix"))
    for batch in (1,8):
        for mode in MODES:
            for model in MODELS:
                rows.append(dict(phase=13, source=OLD, batch=batch, mode=mode, model=model,
                                 distinct_case_labels=batch, observations=2, assessment="Recovered"))
    pd.DataFrame(rows).to_csv(HERE/"existing_data_inventory.csv",index=False)


def summarize(raw, failures, records):
    timings, provenance = [], []
    rng = np.random.default_rng(13260303)
    for b in BATCHES:
        for mode in MODES:
            sub = raw.query("batch == @b and mode == @mode")
            expected = 2 if b in (1,8) else 25
            reference = sub[sub.model=="python"]
            for model in MODELS:
                cell = sub[sub.model==model]
                paired = cell.merge(reference,on=["cohort","rep","ordered_lane_sha256"],suffixes=("","_python"))
                fail = [r["status"] for r in failures if r["batch"]==b and r["model"]==model
                        and r.get("mode",mode)==mode and r["status"]!="exact"]
                full = len(paired)==expected
                outcome = "measured" if full else "OOM" if "OOM" in fail else "incorrect" if fail else "unavailable"
                origin = cell.origin.iloc[0] if full else "unavailable"
                source = cell.source.iloc[0] if full else "new_measurements.jsonl" if fail or len(cell) else ""
                base = dict(batch=b,mode=mode,model=model,implementation=MODELS[model],status=outcome,origin=origin)
                record = records.loc["reference_step" if model=="python" else model]
                provenance.append(dict(**base,source=source, checkpoint_sha256=record.sha256,
                                       coefficient_sha256=record.weight_sha256 if record.hash_kind=="checkpoint file" else record.sha256 if model!="python" else "",
                                       frozen_bundle_sha256=manifest_bundle,
                                       scenario_source="phase13/scenarios.jsonl.gz" if b in (1,8) else "new_measurements.jsonl / frozen Phase 13 generator",
                                       rounds_observed=len(cell),cohorts_observed=cell.cohort.nunique(),
                                       lane_digests=" | ".join(sorted(cell.ordered_lane_sha256.unique())),
                                       boundary="native prepared to native final" if mode=="prepared" else "raw coordinate records to canonical host final",
                                       execution="original Python / Xeon CPU" if model=="python" else "compiled float32 / CUDA T4"))
                if not full:
                    timings.append(base)
                    continue
                ratios = (paired.total_ns_python/paired.total_ns).groupby(paired.cohort).median()
                point = ratios.median()
                lo=hi=np.nan
                if len(ratios)==5:
                    lo,hi=np.percentile(np.median(rng.choice(ratios,(10000,5)),axis=1),[2.5,97.5])
                latency = cell.total_ns.median()/1e6
                stages = {f"median_{field}_ms":cell[f"{field}_ns"].median()/1e6
                          for field in ("encoding","packing","upload","compute","download","decode")
                          if cell[f"{field}_ns"].notna().any()}
                timings.append(dict(**base, median_ms=latency,p95_ms=cell.total_ns.quantile(.95)/1e6,
                                    instances_per_second=b*1000/latency,paired_python_over_model=point,
                                    ci_low=lo,ci_high=hi,peak_cuda_bytes_max=cell.peak_cuda_bytes.max(),
                                    peak_cuda_bytes_median=cell.peak_cuda_bytes.median()
                                    if cell.peak_cuda_bytes.notna().any() else np.nan,**stages))
    pd.DataFrame(provenance).to_csv(HERE/"measurement_provenance.csv",index=False)
    return pd.DataFrame(timings)


def plots(table):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
                         "svg.fonttype":"none","axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.color":".87","axes.axisbelow":True})
    marks = ["o","s","^","D","v","P"]
    lines = ["-","--",":","-.",(0,(6,2,1,2)),(0,(2,2,2,4))]
    shades = [".08",".4",".18",".57",".26",".36"]

    def panel(ax,mode,metric,label):
        for j,(model,name) in enumerate(MODELS.items()):
            rows = table.query("mode == @mode and model == @model").sort_values("batch")
            ax.plot(rows.batch.to_numpy(),rows[metric].to_numpy(),marker=marks[j],ls=lines[j],
                    color=shades[j],ms=[5,5,5,4,6.5,8][j],lw=1.3,label=name,zorder=6-j,
                    markerfacecolor="none" if j>=4 else shades[j])
        ax.set(xscale="log",yscale="log",ylabel=label,xlabel="Scenarios per batch",title=MODES[mode])
        ax.set_xticks(BATCHES,[str(b) for b in BATCHES])
        ax.minorticks_off()
        ax.set_xlim(.8,650)

    def export(fig,axes,stem,subtitle):
        fig.legend(*axes.get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False,
                   bbox_to_anchor=(.5,-.16))
        fig.text(.5,-.195,"Batches 1 and 8 use archived Phase 13 measurements.",ha="center",fontsize=8,color=".25")
        fig.suptitle(subtitle,fontsize=13,fontweight="bold")
        for ext in ("pdf","svg","png"):
            fig.savefig(HERE/"figures"/f"{stem}.{ext}",bbox_inches="tight",dpi=360,facecolor="white")
        plt.close(fig)

    for i, mode in enumerate(MODES,1):
        fig,ax=plt.subplots(figsize=(7.4,3.5),layout="constrained")
        panel(ax,mode,"median_ms","Median batch latency (ms)")
        export(fig,ax,f"0{i}_{mode}_latency","Weighted placement latency · 32 workloads × 32 hosts")
    fig,axes=plt.subplots(1,2,figsize=(8.3,3.5),layout="constrained")
    for ax,mode in zip(axes,MODES):
        panel(ax,mode,"instances_per_second","Scheduling instances per second")
    export(fig,axes[0],"03_throughput","Weighted placement throughput · 32 workloads × 32 hosts")


manifest_bundle = "8a4daa0d3d6304b981de15410094b00f03e33dbbb0829795c49e56f861276e9f"


def verify_records(records):
    models = json.loads((OUT/"phase13/models.json").read_text())
    for model in (m for m in models if m["policy"]=="4c"):
        record = records.loc[model["name"]]
        assert model["sha256"] == record.sha256
        assert record.frozen_bundle_sha256 == manifest_bundle
        if model["family"]=="synth":
            src = OUT.parent / record.source
            assert hashlib.sha256(src.read_bytes()).hexdigest()==record.sha256
            weights = {k:list(map(float,v)) for k,v in model["weights"].items()}
            digest = hashlib.sha256(json.dumps(weights,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            assert digest == record.weight_sha256
    ref = records.loc["reference_step"]
    assert hashlib.sha256((OUT.parent/ref.source).read_bytes()).hexdigest()==ref.sha256


def verify_new(data, events):
    cases = {(r["batch"],r["cohort"]):r for r in events if r["event"]=="scenarios"}
    gates = {(r["batch"],r["cohort"],r["model"]):r["status"] for r in events if r["event"]=="gate"}
    for (batch,cohort), r in cases.items():
        assert len(set(r["ids"]))==batch
        assert hashlib.sha256("\n".join(r["ids"]).encode()).hexdigest()==r["ordered_lane_sha256"]
        assert r["first_seed"]==13260000 + 512*cohort
    for r in data.itertuples():
        assert r.policy=="4c" and r.n==r.m==32 and r.backend=="compiled"
        assert r.batch in (4,16,32,64,128,256,512) and r.cohort in range(5) and r.rep in range(5)
        assert r.ordered_lane_sha256==cases[r.batch,r.cohort]["ordered_lane_sha256"]
        assert r.model=="python" or gates[r.batch,r.cohort,r.model]=="exact"
    for batch in set(k[0] for k in cases):
        ids = [i for (b,_),r in cases.items() if b==batch for i in r["ids"]]
        assert len(ids)==len(set(ids))
    for cohort in range(5):
        family = [r["ids"] for (b,c),r in cases.items() if c==cohort]
        if family:
            longest = max(family,key=len)
            assert all(group==longest[:len(group)] for group in family)


def main():
    inventory()
    history = archive()
    more = list(events(HERE/"new_measurements.jsonl"))
    new = pd.DataFrame([r for r in more if r["event"]=="timing"])
    if not new.empty:
        verify_new(new,more)
        new["origin"] = "newly measured"
        new["source"] = "new_measurements.jsonl"
    raw = pd.concat([history,new],ignore_index=True)
    assert not raw.duplicated(["batch","mode","model","cohort","rep"]).any()
    raw.to_csv(HERE/"raw_timings.csv",index=False)
    records = pd.read_csv(OUT/"phase13/model_manifest.csv").query("policy == '4c'").set_index("name")
    verify_records(records)
    refs = [r for r in more if r["event"]=="environment"]
    assert not more or (len(refs)==1 and refs[0]["models_sha256"]==manifest_bundle)
    table = summarize(raw,[r for r in more if r["event"] in ("gate","unavailable")],records)
    for mode,filename in [("prepared","prepared_latency"),("end_to_end","end_to_end_latency")]:
        d = table.query("mode == @mode").copy()
        for model in MODELS:
            rows = d[d.model==model].set_index("batch").reindex(BATCHES)
            rows["display"] = [f"{v:.6f}" if pd.notna(v) else s for v,s in zip(rows.median_ms,rows.status)]
            d.loc[d.model==model,"display"] = rows.display.to_numpy()
        wide = d.pivot(index="batch",columns="model",values="display").reindex(columns=MODELS)
        wide.rename(columns=MODELS).to_csv(HERE/f"{filename}.csv")
    table.to_csv(HERE/"performance_metrics.csv",index=False)
    keys = ["batch","mode","model","implementation","status","origin"]
    table[keys+["instances_per_second"]].to_csv(HERE/"throughput.csv",index=False)
    table[keys+["paired_python_over_model","ci_low","ci_high"]].to_csv(HERE/"speedup.csv",index=False)
    plots(table)
    print(table.groupby(["origin","status"]).size().to_string())


if __name__=="__main__":
    main()
