"""Rebuild figures and plot tables from archived results. No benchmark imports."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

DEST = Path(__file__).resolve().parents[1]
OUT = DEST.parent
POL = {"4a": "Conflict", "4b": "Capacity", "4c": "Weighted"}
COL = {
    "python": "#333333", "attention": "#0072B2", "mlp": "#D55E00",
    "pruned-A": "#009E73", "B-S2-1": "#E69F00", "C-range-1": "#E69F00",
    "C1-3": "#CC79A7", "C3-1": "#56B4E9",
    "S1": "#CC79A7", "S2": "#E69F00", "S3": "#56B4E9",
    "numpy": "#D55E00", "torchcpu": "#0072B2", "eager": "#CC79A7", "compiled": "#009E73",
}
LABEL = {"python": "Python", "attention": "Manual attention", "mlp": "Manual MLP",
         "numpy": "NumPy CPU", "torchcpu": "PyTorch CPU", "eager": "Eager CUDA",
         "compiled": "Compiled CUDA"}
MODE = {"prepared": "Prepared inputs", "end_to_end": "Raw to host final"}
MODEL = ["python", "attention", "mlp", "pruned-A", "B-S2-1", "C1-3", "C-range-1", "C3-1"]
MARK = dict(zip(MODEL, ["o", "s", "^", "D", "v", "P", "X", "h"]))
PHASE13 = "phase13/performance_results.csv"
RAW13 = "phase13/raw_timings.csv"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": "#e3e7ea", "grid.linewidth": .65,
    "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42,
    "svg.fonttype": "none", "savefig.facecolor": "white",
})

manifest = []


def read(path):
    return pd.read_csv(OUT / path)


def log(path):
    return [json.loads(line) for line in (OUT / path).read_text().splitlines()]


def start(rows, cols, height, topic):
    fig, axes = plt.subplots(rows, cols, figsize=(8.25, height), layout="constrained",
                             squeeze=False)
    fig.suptitle(topic, x=.015, ha="left", fontweight="bold", fontsize=14)
    return fig, axes.ravel()


def title(ax, letter, name):
    ax.set_title(f"{letter}   {name}", loc="left", fontweight="bold")


def save(fig, name, section, status, models, config, boundary, tables):
    tier = "supplementary" if name.startswith("S") else "main"
    paths = []
    sources = []
    for label, (table, source) in tables.items():
        path = f"plot_data/{name}_{label}.csv"
        table.to_csv(DEST / path, index=False)
        paths.append(path)
        sources.extend(source.split(" | "))
    for extension in ("pdf", "svg", "png"):
        fig.savefig(DEST / "figures" / tier / f"{name}.{extension}", dpi=360, bbox_inches="tight", pad_inches=.13)
    plt.close(fig)
    manifest.append(dict(figure=name, placement=f"{section} / {tier}", status=status,
                         models=models, configurations=config, measurement_boundary=boundary,
                         experimental_artifacts=" | ".join(dict.fromkeys(sources)),
                         plot_data=" | ".join(paths), plotting_script="plot_scripts/build_figures.py",
                         figure_stem=f"figures/{tier}/{name}"))


def trace(ax, x, y, model, **kw):
    ax.plot(np.asarray(x), np.asarray(y), marker=MARK.get(model, "o"), ms=4.5, lw=1.4,
            color=COL[model], label=LABEL.get(model, model), **kw)


def batches(ax, sizes):
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(x) for x in sizes])
    ax.set_xlabel("Scenarios per batch")


def coverage():
    manifest_path = "phase13/evaluation_dataset_manifest.json"
    groups = json.loads((OUT / manifest_path).read_text())
    records = []
    for key, count in groups["groups"].items():
        policy, shape, stratum = key.split("/")
        records.append(dict(policy=policy, shape=shape, stratum=stratum, unique=count))
    g = pd.DataFrame(records)
    cp = "phase13/correctness_results.csv"
    checks = read(cp).query("backend in ['numpy','compiled']").copy()
    assert groups["unique"] == g.unique.sum() == 5304
    assert not groups["postseal_overlap"]
    for _, rows in checks.groupby("backend"):
        assert rows.unique_scenarios.sum() == rows.exact_scenarios.sum() == 15960
        assert rows.unique_transition_checks.sum() == 270584
        assert not rows.error_events.any()
    one = checks.query("backend == 'compiled'")
    fig, (a, b) = start(2, 1, 6.1, "Sealed correctness coverage")
    totals = one.groupby(["policy", "model"], sort=False).unique_transition_checks.sum()
    ordered = [(p, m) for p in POL for m in MODEL if (p, m) in totals.index]
    y = np.arange(len(ordered))
    a.barh(y, [totals.loc[k] for k in ordered], color=[COL[m] for p, m in ordered])
    a.set_yticks(y, [f"{POL[p]}  ·  {LABEL.get(m,m)}" for p, m in ordered])
    a.invert_yaxis()
    a.set_xscale("log")
    a.set_xlim(100, 210000)
    for i, k in enumerate(ordered):
        a.annotate(f"{totals.loc[k]:,}", (totals.loc[k], i), xytext=(5, 0),
                   textcoords="offset points", va="center", fontsize=8)
    a.set_xlabel("Exact transition checks per full-panel backend")
    title(a, "A", "15,960 model–scenario pairs and 270,584 transitions per backend")
    shapes = ["8x3", "8x8", "16x4", "16x16", "32x32"]
    matrix = g.groupby(["policy", "shape"]).unique.sum().unstack().reindex(index=POL, columns=shapes)
    b.grid(False)
    b.imshow(np.log10(matrix), cmap="Blues", vmin=0, vmax=4, aspect="auto")
    for i in range(3):
        for j in range(5):
            val = matrix.iloc[i, j]
            b.text(j, i, "—" if pd.isna(val) else f"{val:,.0f}", ha="center", va="center",
                   color="white" if val > 1000 else "#172c3a", fontweight="bold")
    b.set_xticks(range(5), [s.replace("x", "×") for s in shapes])
    b.set_yticks(range(3), POL.values())
    b.set_xlabel("Workloads × hosts")
    title(b, "B", "5,304 unique problems, including 40 feasible greedy traps")
    save(fig, "01_sealed_coverage", "8.2", "sealed", "All 11 selected model–policy entries",
         "Five shapes, three policies, indexed archive exclusion",
         "Exact register, final decoder and terminal-tick comparison against Python",
         {"groups": (g, manifest_path), "checks": (checks, cp)})


def synthesis():
    rp = "manuscript_evaluation/synthesis_holdout/main_replication_results.csv"
    fp = "phase10b/feedback_comparison.csv"
    hp = "phase10/synthesis_iterations.csv"
    r = read(rp)
    assert len(r) == 55 and r.success.all()
    f = read(fp)
    history = read(hp)
    h = history[history.candidate.isin(["B-S2-0", "B-S2-1"])].copy()
    fig, (a, b, c, d) = start(2, 2, 5.4, "Agent-assisted construction and repair")
    strongest = r.query("arm == 'F3'")
    for i, p in enumerate(POL):
        for j, s in enumerate(["S1", "S2", "S3"]):
            rows = strongest.query("policy == @p and strategy == @s")
            x = i + .24 * (j - 1)
            a.scatter(x + np.linspace(-.045, .045, len(rows)), rows.proposals,
                      color=COL[s], alpha=.85, s=22, label=s if i == 0 else None)
            b.scatter(x + np.linspace(-.045, .045, len(rows)), rows.coefficient_modifications,
                      color=COL[s], alpha=.85, s=22)
    for ax in (a, b):
        ax.set_xticks(range(3), POL.values())
    a.set_yticks([1, 2, 3])
    a.set_ylim(.75, 3.25)
    a.set_ylabel("Proposals per trial")
    b.set_ylabel("Edited coefficient slots")
    a.legend(ncol=3, loc="upper left")
    title(a, "A", "Proposals under detailed feedback")
    title(b, "B", "Edits to selected banks")
    c.axis("off")
    feedback_rows = [[row.arm, f"{row.successes}/{row.completed}", str(row.median_proposals)]
                     for _, row in f.iterrows()]
    table = c.table(cellText=feedback_rows, colLabels=["Arm","Passed holdout","Median proposals"],
                    cellLoc="center", bbox=[0,.15,1,.72])
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#e3e7ea")
        if row == 0:
            cell.set_facecolor("#eef3f6")
            cell.set_text_props(weight="bold")
    title(c, "C", "Conflict S1 feedback arms")
    fields = ["dev_decision_accuracy", "dev_transition_accuracy", "dev_final_accuracy"]
    names = ["Host decision", "Transition", "Exact final"]
    for j, (_, row) in enumerate(h.iterrows()):
        values = row[fields].to_numpy(dtype=float) * 100
        d.barh(np.arange(3) + .28 * (j-.5), values, height=.25,
               color=["#888888", COL["S2"]][j], label=row.candidate)
    d.set_yticks(range(3), names)
    d.invert_yaxis()
    d.set_xlim(0, 105)
    d.set_xlabel("Exact development checks (%)")
    d.legend(loc="center", bbox_to_anchor=(.72,.63), fontsize=7)
    title(d, "D", "Capacity deficit and debit repair")
    save(fig, "02_synthesis", "8.1", "historical development and selected replication",
         "S1, S2, S3 and capacity B-S2 lineage", "45 detailed-feedback trials and 10 additional S1 conflict trials",
         "Proposal and edit counts; development correctness; selected-checkpoint holdout",
         {"replications": (r, rp), "feedback": (f, fp), "lineage": (h, hp)})


def boundaries():
    wp = "phase10b/weighted_scale_witness.csv"
    ep = "independent_audit/medium/extended_witness_results.csv"
    dp = "phase10b/generalization_final_only.csv"
    fp = "phase11/remote/t4-witness.jsonl"
    w = read(wp).query("m == 2").copy()
    e = read(ep)
    d = read(dp)
    f = pd.DataFrame([x for x in log(fp) if x.get("cases") == ["packed-host-near-tie"]])
    f["exact"] = f.failure.isna()
    assert e.groupby("model").exact.sum().to_dict() == {"C-range-1": 13, "C1-3": 14, "C3-1": 18}
    score = pd.DataFrame({"host": ["Lower-ID rival", "Reference winner"],
                          "packed_exact": [-2113, -2111], "packed_float16": [-2112, -2112]})
    assert (score.packed_exact.to_numpy().astype("float16") == score.packed_float16).all()
    fig, (a, b, c, ax) = start(2, 2, 5.5, "Observed limits of transition fidelity")
    sizes = sorted(w.n.unique())
    for eng, rows in w.groupby("engine"):
        a.plot([sizes.index(n) for n in rows.n], (rows.final_matches == rows.scenarios).to_numpy(dtype=int), "o",
               fillstyle="none" if eng == "synthesized" else "full",
               ms=8 if eng == "synthesized" else 4,
               color="#555555" if eng == "synthesized" else COL["S2"],
               label="Original · barrier 59" if eng == "synthesized" else "Repair · barrier 435")
    a.set_yticks([0, 1], ["Diverged", "Exact"])
    a.set_ylim(-.25, 1.3)
    a.set_xticks(range(len(sizes)), sizes)
    a.set_xlabel("Workloads on two hosts")
    a.legend(loc="center", fontsize=7)
    title(a, "A", "Finite-penalty sole-legal-host witnesses")
    cases = list(e.case.unique())
    models = ["C-range-1", "C1-3", "C3-1"]
    for i, model in enumerate(models):
        rows = e.query("model == @model").set_index("case").loc[cases]
        for j, ok in enumerate(rows.exact):
            b.scatter(j, i, marker="s" if ok else "x",
                      color=COL[model] if ok else "#AA3322", s=20)
    for j in range(2, len(cases), 3):
        b.axvline(j+.5, color="#cccccc", lw=.7)
    b.set_xticks(np.arange(1, 18, 3), [cases[j].split("-")[-1].replace("x", "×") for j in range(1,18,3)])
    b.set_yticks(range(3), ["C-range-1  13/18", "C1-3  14/18", "C3-1  18/18"])
    b.set_ylim(2.5, -.5)
    b.set_xlabel("Workloads × hosts (three cases per shape)")
    title(b, "B", "Extended weighted witnesses (× divergence)")
    x = np.arange(len(d))
    c.plot(x, d.final_matches.to_numpy(), "o--", label="Correct final assignment", color=COL["attention"])
    c.plot(x, d.absorbing.to_numpy(), "s-", label="Absorbing", color=COL["mlp"])
    c.set_xticks(x, [f"{n}×{m}" for n,m in zip(d.n,d.m)], rotation=30, ha="right")
    c.set_ylim(-.5, 8.2)
    c.set_ylabel("Cases (seven per shape)")
    c.legend(loc="center", fontsize=7)
    title(c, "C", "Final-only conflict checkpoint")
    for i, row in score.iterrows():
        ax.plot([0, 1], [row.packed_exact, row.packed_float16], marker=["s", "o"][i],
                color=[COL["mlp"], COL["attention"]][i], label=row.host)
    ax.set_xticks([0, 1], ["Exact packed score", "Float16"])
    ax.set_yticks([-2113, -2112, -2111])
    ax.set_ylabel("Packed score (larger wins)")
    ax.legend(loc="upper right", fontsize=7)
    title(ax, "D", "Weighted attention tie after rounding")
    save(fig, "03_fidelity_boundaries", "8.2", "historical and independently replayed witnesses",
         "Original and repaired S2, C1-3, masked C3-1, final-only A, manual attention and MLP",
         "Weighted scale/near-tie cases and seven conflict cases per shape",
         "Final, transition and absorption checks; packed-score precision witness",
         {"barrier": (w, wp), "extended": (e, ep), "drift": (d, dp),
          "precision_gates": (f, fp), "packed_scores": (score, "phase11/phase11_report.md")})


def neural():
    mpath = "phase13/model_manifest.csv"
    models = read(mpath).dropna(subset=["coefficient_count"])
    op = "phase10b/circuit_optimization.csv"
    optimization = read(op).query("n == 16 and m == 16").copy()
    sources = [f"phase10b/raw_timing-{p}.csv" for p in POL]
    raw = pd.concat([read(p).query("n == 32 and m == 32 and status == 'validated'")
                     for p in sources], ignore_index=True)
    keys = ["policy", "case", "engine"]
    assert raw.groupby(keys).rep.apply(lambda s: sorted(s) == list(range(30))).all()
    med = raw.groupby(keys).total_ns.median().unstack()
    ratios = []
    for (policy, case), row in med.iterrows():
        target = "repaired" if policy == "4c" else "synthesized"
        for baseline in ("attention", "mlp"):
            ratios.append(dict(policy=policy, case=case, target=target, baseline=baseline,
                               baseline_ns=row[baseline], target_ns=row[target],
                               speedup=row[baseline]/row[target]))
    r = pd.DataFrame(ratios)
    ranges = r.groupby(["baseline", "policy"]).speedup.median().groupby("baseline").agg(["min","max"])
    assert np.allclose(ranges.to_numpy(), [[1.488711,7.176326],[1.240191,3.071063]], atol=5e-7)
    fig, (a,b,c,d) = start(2,2,5.8,"Stored coefficients, dense execution and CPU cost")
    y = 0
    ticks, labels = [], []
    for p in POL:
        for m in MODEL:
            rows = models.query("policy == @p and name == @m")
            if rows.empty:
                continue
            a.scatter(rows.coefficient_count.iloc[0], y, color=COL[m], marker=MARK[m], s=28)
            ticks.append(y)
            labels.append(f"{POL[p]} · {LABEL.get(m,m)}")
            y += 1
    a.set_yticks(ticks, labels, fontsize=7)
    a.invert_yaxis()
    a.set_xscale("log")
    a.set_xlabel("Stored scalar coefficient slots")
    title(a,"A","Phase 13 frozen banks")
    for i, p in enumerate(POL):
        for j, baseline in enumerate(["attention","mlp"]):
            vals = r.query("policy == @p and baseline == @baseline").speedup
            pos = i + (j-.5)*.27
            b.scatter(vals, pos+np.linspace(-.05,.05,len(vals)), color=COL[baseline], alpha=.65, s=15)
            center = vals.median()
            b.scatter(center,pos,marker="D",color=COL[baseline],edgecolor="white",s=61,
                      label=LABEL[baseline] if i==0 else None)
    b.axvline(1,color=".3",ls=":")
    b.set_xscale("log")
    b.set_xticks([1,2,4,8],["1","2","4","8"])
    b.set_yticks(range(3),POL.values())
    b.set_ylim(2.55,-.55)
    b.set_xlabel("Manual / synthesized latency (×)")
    b.legend(loc="upper right")
    title(b,"B","Phase 10B CPU at 32×32")
    metrics = ["coefficients","logical_expanded","multiply_per_tick"]
    compact = optimization.groupby("engine")[metrics].first()
    for j, engine in enumerate(["original","pruned"]):
        c.barh(np.arange(3)+.33*(j-.5), compact.loc[engine], height=.30,
               color=["#777777",COL["pruned-A"]][j], label=engine.capitalize())
        for i, x in enumerate(compact.loc[engine]):
            c.text(x*1.11,i+.33*(j-.5),f"{x:,}",va="center",fontsize=8)
    c.set_yticks(range(3),["Stored slots","Logical expansion","Multiplies / tick"])
    c.invert_yaxis()
    c.set_xscale("log")
    c.set_xlim(9,7500)
    c.set_xlabel("Count (distinct definitions)")
    c.legend(loc="upper right")
    title(c,"C","Conflict pruning at 16×16")
    for j,(metric,label) in enumerate([("input_bytes","Input tensor bytes"),("peak_bytes","Traced peak bytes")]):
        for i,engine in enumerate(["original","pruned"]):
            vals = optimization.query("engine == @engine")[metric]/1024
            d.scatter(vals,j+(i-.5)*.24+np.linspace(-.07,.07,len(vals)),
                      color=["#777777",COL["pruned-A"]][i],s=22)
    d.set_yticks([0,1],["Input tensors","Traced peak"])
    d.set_ylim(1.5,-.5)
    d.set_xscale("log")
    d.set_xlabel("CPU memory (KiB)")
    title(d,"D","Representation and allocation after pruning")
    save(fig,"04_neural_comparison","8.3","historical matched CPU and sealed model inventory",
         "Manual attention/MLP, synthesized A/B, repaired C; original and pruned A; Phase 13 S1/S2/S3",
         "32×32 native phase 10B suite; 16×16 pruning suite; frozen stores",
         "Validated active-prefix trace latency; matched NumPy memory instrumentation; declared coefficient slots",
         {"coefficients":(models,mpath),"paired_cpu":(r," | ".join(sources)),"pruning":(optimization,op)})


def shape_timings(perf):
    data = perf.query("backend == 'compiled' and n == m and batch in [1,8]").copy()
    fig, axes = start(2,3,5.5,"Phase 13 latency across policies and infrastructure sizes")
    for i,mode in enumerate(MODE):
        for j,(p,pol) in enumerate(POL.items()):
            ax = axes[3*i+j]
            rows = data.query("mode == @mode and policy == @p")
            for model in MODEL:
                group = rows.query("model == @model and batch == 1").sort_values("n")
                if not group.empty:
                    trace(ax,group.n,group.median_ms,model)
                group = rows.query("model == @model and batch == 8 and n == 32")
                if not group.empty:
                    ax.scatter(np.repeat(36,len(group)),group.median_ms,marker=MARK[model],
                               edgecolor=COL[model],facecolor="white",s=24,zorder=5)
            ax.set_yscale("log")
            ax.set_xticks([8,16,32,36],["8","16","32","B8"])
            ax.set_xlim(5,39)
            ax.axvline(34,color=".7",lw=.7)
            title(ax,"ABCDEF"[3*i+j],f"{pol} · {MODE[mode]}")
            if j == 0:
                ax.set_ylabel("Median wall time (ms)")
            if i == 1:
                ax.set_xlabel("Square shape N×N (B8 at 32×32)")
    handles = {}
    for ax in axes:
        handles.update(zip(*ax.get_legend_handles_labels()[::-1]))
    fig.legend([handles[LABEL.get(m,m)] for m in MODEL if LABEL.get(m,m) in handles],
               [LABEL.get(m,m) for m in MODEL if LABEL.get(m,m) in handles],
               loc="lower center",bbox_to_anchor=(.5,-.065),ncol=4)
    plotted = data.query("batch == 1 or (batch == 8 and n == 32)")
    save(fig,"05_python_by_shape","8.4","Phase 13 descriptive matched cells",
         "Original Python, manual attention/MLP, pruned-A, B-S2-1, C1-3, C-range-1, C3-1",
         "8×8, 16×16 and 32×32 single-instance plus 32×32 batch eight",
         "Prepared native/resident states or common raw records to canonical host final",
         {"cells":(plotted,PHASE13+" | "+RAW13)})


def crossover(perf):
    rows = perf.query("policy == '4a' and n == 16 and m == 16 and backend == 'compiled' and model in ['python','pruned-A']").copy()
    assert rows.cohorts.eq(10).all() and rows.rounds.eq(50).all()
    raw = read(RAW13).query("policy == '4a' and n == 16 and m == 16 and backend == 'compiled' and model in ['python','pruned-A'] and cohort < 10").copy()
    for (mode,batch), group in raw.groupby(["mode","batch"]):
        pairs = group.pivot(index=["cohort","rep","ordered_lane_sha256"],columns="model",values="total_ns")
        assert len(pairs) == 50 and not pairs.isna().any().any()
        ratios = (pairs.python/pairs["pruned-A"]).groupby("cohort").median()
        summary = rows.query("mode == @mode and batch == @batch and model == 'pruned-A'").iloc[0]
        assert np.isclose(summary.paired_python_over_model, ratios.median())
        assert np.isclose(summary.median_ms, pairs["pruned-A"].median()/1e6)
    fig, (a,b,c,d) = start(2,2,5.7,"Conflict batching changes the comparison with Python")
    for ax,mode,letter in [(a,"prepared","A"),(b,"end_to_end","B")]:
        for model in ["python","pruned-A"]:
            g = rows.query("mode == @mode and model == @model").sort_values("batch")
            trace(ax,g.batch,g.median_ms,model)
            ax.vlines(g.batch,g.median_ms,g.p95_ms,color=COL[model],lw=1.5)
        ax.set_yscale("log")
        ax.set_ylim(.05,44)
        ax.set_ylabel("Batch wall time (ms)")
        title(ax,letter,MODE[mode])
    a.legend(loc="lower right")
    for i,mode in enumerate(MODE):
        color = [COL["attention"],COL["mlp"]][i]
        g = rows.query("mode == @mode and model == 'pruned-A'").sort_values("batch")
        y = g.paired_python_over_model
        c.errorbar(g.batch.to_numpy(),y.to_numpy(),yerr=[y-g.ci_low,g.ci_high-y],color=color,marker=["o","s"][i],
                   lw=1.4,capsize=3,label=MODE[mode],ms=4.5)
        for model in ["python","pruned-A"]:
            h = rows.query("mode == @mode and model == @model").sort_values("batch")
            trace(d,h.batch,h.scenarios_per_s,model,ls=["-","--"][i])
    c.axhline(1,color=".3",ls=":")
    c.set_ylabel("Paired Python / compiled (×)")
    c.legend(loc="lower right")
    d.set_ylabel("Scenarios per second")
    for ax in (c,d):
        ax.set_yscale("log")
    title(c,"C","Paired ratios with pointwise 95% intervals")
    title(d,"D","Throughput (solid prepared, dashed raw)")
    for ax in (a,b,c,d):
        batches(ax,[1,8,32,128,512])
    save(fig,"06_python_crossover","8.4","Phase 13 principal paired timing",
         "Original Python and compiled pruned-A", "Conflict 16×16, five batch sizes, ten cohorts × five rounds",
         "Prepared native/resident execution and raw records to canonical host final",
         {"cells":(rows,PHASE13+" | phase13/statistical_analysis.md"),"paired_rounds":(raw,RAW13)})


def compile_cells():
    prefix = "phase11/remote/t4-"
    series = {}
    source = []
    keys = ["policy","model","sha256","n","m","batch","cases"]
    for mode, suffixes in [("eager",["batch","single","single-final-attention","single-final-mlp"]),
                           ("compile",["batch","single"])]:
        parts = []
        for suffix in suffixes:
            path = f"{prefix}{mode}-f32-{suffix}.jsonl"
            source.append(path)
            env,*events = log(path)
            assert env["options"]["precision"] == "float32"
            gates = {tuple(r[k] if k!="cases" else tuple(r[k]) for k in keys)
                     for r in events if r["event"]=="gate" and r["failure"] is None}
            for r in events:
                if r["event"]!="timing":
                    continue
                if mode=="eager" and suffix=="single" and r["model"] in ("attention","mlp"):
                    continue
                key = tuple(r[k] if k!="cases" else tuple(r[k]) for k in keys)
                assert key in gates
                parts.append(dict(zip(keys,key), rep=r["rep"], total_ns=r["total_ns"]))
        frame = pd.DataFrame(parts)
        assert frame.groupby(keys).rep.apply(lambda s: sorted(s)==list(range(20))).all()
        series[mode] = frame.groupby(keys).total_ns.median()/1e6
    cells = pd.concat(series,axis=1).dropna().reset_index()
    cells["ratio"] = cells.eager/cells.compile
    cells["qualified"] = cells.model.ne("C-S2-1")
    assert len(cells)==80
    q = cells[cells.qualified]
    assert len(q)==76 and (q.ratio>1).all() and abs(q.ratio.median()-4.331209)<5e-7
    return cells, " | ".join(source)


def backends(perf):
    cells, sources = compile_cells()
    cp = "phase11/profile_summary.csv"
    profiles = read(cp)
    profiles = profiles[profiles.trace.str.contains("pruned-A|B-S2-1|C-range-1")].copy()
    profiles["backend"] = np.where(profiles.trace.str.contains("compile"),"compiled","eager")
    profiles["model"] = profiles.trace.str.extract("(B-S2-1|C-range-1|pruned-A)")
    rpath = RAW13
    raw = read(rpath)
    selected = raw.query("mode == 'prepared' and batch == 1 and n == 32 and m == 32")
    chosen = selected[selected.model.isin(["pruned-A","B-S2-1","C3-1"])].copy()
    # Match backend observations on exact lane identity. The main compiled grid can contain extra lanes.
    labels = ["pruned-A","B-S2-1","C3-1"]
    frames = []
    for model in labels:
        local = chosen.query("model == @model")
        unique_cpu = set(local.query("backend == 'torchcpu'").ordered_lane_sha256)
        frames.append(local[local.ordered_lane_sha256.isin(unique_cpu)])
    matched = pd.concat(frames)
    ref = selected.query("model == 'python'")
    ids = matched[["policy","backend","ordered_lane_sha256"]].drop_duplicates()
    matched = pd.concat([matched,ref.merge(ids)])
    baseline = (perf.query("backend == 'numpy' and n == 32 and m == 32 and batch == 1 and mode == 'prepared'")
                .query("model in ['python','attention','mlp']").copy())
    fig,(a,b,c,d) = start(2,2,5.8,"Backend performance and compilation mechanisms")
    q = cells[cells.qualified].sort_values("ratio")
    a.scatter(np.arange(1,len(q)+1),q.ratio,s=12,color=COL["compiled"])
    a.axhline(q.ratio.median(),color=COL["compiled"],ls="--",label="Median 4.33×")
    a.axhline(1,color=".4",ls=":")
    a.legend(loc="upper left")
    a.set_xlabel("Qualified matched cell, ordered by speedup")
    a.set_ylabel("Eager / compiled wall time (×)")
    title(a,"A","Phase 11 compilation improved 76/76 cells")
    for i,model in enumerate(labels[::-1]):
        for j,backend in enumerate(["torchcpu","eager","compiled"]):
            rr = matched.query("model == @model and backend == @backend")
            if not rr.empty:
                b.scatter(rr.total_ns.median()/1e6,i+(j-1)*.22,color=COL[backend],
                          marker=["s","^","D"][j],label=LABEL[backend] if i==0 else None)
                cpu = matched.query("model == @model and backend == 'torchcpu'")
                if backend != "torchcpu":
                    ratio = cpu.total_ns.median()/rr.total_ns.median()
                    b.annotate(f"{ratio:.1f}×",(rr.total_ns.median()/1e6,i+(j-1)*.22),
                               xytext=(5,0),textcoords="offset points",fontsize=7,va="center")
    b.set_yticks(range(3),labels[::-1])
    b.set_ylim(-.5,3.18)
    b.set_xscale("log")
    b.set_xlim(1,170)
    b.set_xlabel("Prepared wall time (ms), labels vs PyTorch CPU")
    b.legend(loc="upper right",fontsize=7)
    title(b,"B","Phase 13 matched single-instance backends")
    for i,p in enumerate(POL):
        for j,model in enumerate(["python","attention","mlp"]):
            rr = baseline.query("policy == @p and model == @model")
            c.scatter(rr.median_ms,i+(j-1)*.22,color=COL[model],marker=MARK[model],
                      label=LABEL[model] if i==0 else None)
    c.set_xscale("log")
    c.set_yticks(range(3),POL.values())
    c.set_ylim(2.5,-.5)
    c.set_xlabel("Prepared wall time (ms), square 32×32")
    c.legend(loc="lower left",fontsize=7)
    title(c,"C","Phase 13 NumPy CPU and original Python")
    for j,backend in enumerate(["eager","compiled"]):
        rr = profiles.query("backend == @backend").set_index("model").loc[["pruned-A","B-S2-1","C-range-1"]]
        d.barh(np.arange(3)+.29*(j-.5),rr.kernel_count,height=.26,color=COL[backend],label=LABEL[backend])
    d.set_yticks(range(3),["pruned-A","B-S2-1","C-range-1"])
    d.set_xscale("log")
    d.set_xlim(100,5500)
    d.invert_yaxis()
    d.set_xlabel("Kernel launches per profiling capture")
    d.legend(loc="lower right",fontsize=7)
    title(d,"D","Phase 11 T4 captures, 32×32, batch eight")
    save(fig,"07_backends","8.5","historical qualified compilation and Phase 13 descriptive backends",
         "Phase 11 matched model banks; Phase 13 selected circuits and manual NumPy models",
         "80 matched float32 cells with 4 excluded; Phase 13 32×32 single; profiling batch eight",
         "Phase 11 pre-encoded CPU input to readout; Phase 13 prepared native/resident; profiler capture",
         {"compile_cells":(cells,sources),"backend_rows":(matched,rpath),"numpy":(baseline,PHASE13),
          "profiles":(profiles,cp)})


def encoding(perf):
    ap = "phase12a/optimization_ablation.csv"
    ablation = read(ap).query("run == 'ablation' and variant in ['original','optimized','cum7']").copy()
    stage = perf.query("backend == 'compiled' and mode == 'end_to_end' and ((policy == '4a' and n == 16 and m == 16 and batch == 512 and model in ['python','pruned-A']) or (policy in ['4b','4c'] and n == 32 and m == 32 and batch == 8 and model in ['python','B-S2-1','C3-1']))").copy()
    fig,(a,b,c,d) = start(2,2,6.1,"Input preparation can erase a prepared-input gain")
    vals = ablation.set_index("variant").loc[["original","optimized","cum7"]]
    for i,(field,marker,color,label) in enumerate([
        ("encoding_ms","s",COL["attention"],"Encoding"),
        ("pipeline_ms","^",COL["eager"],"Encode + pack + upload"),
        ("median_ms","o",COL["compiled"],"Raw total")]):
        a.scatter(vals[field],np.arange(3)+(i-1)*.15,marker=marker,color=color,label=label,s=29)
    a.set_yticks(range(3),["Original","Standard optimized","cum7 (selected minimum)"])
    a.set_ylim(3.25,-.65)
    a.set_xlabel("Median wall time (ms)")
    a.legend(loc="lower right",fontsize=7)
    title(a,"A","Phase 12A weighted encoder ablation")
    fields = ["encoding","packing","upload","compute","download","decode"]
    stages = ["Encode","Pack","Upload","Compute","Readback","Decode"]
    for i,model in enumerate(["python","pruned-A"]):
        row = stage.query("policy == '4a' and model == @model").iloc[0]
        ms = [row[f"median_{field}_ns"]/1e6 for field in fields]
        b.scatter(ms,np.arange(6)+(i-.5)*.30,color=COL[model],marker=MARK[model],
                  label=LABEL.get(model,model),s=35)
    b.set_yticks(range(6),stages)
    b.invert_yaxis()
    b.set_xlabel("Measured stage median (ms)")
    b.legend(loc="lower right",fontsize=7)
    title(b,"B","Phase 13 conflict, 16×16, batch 512")
    for i,(p,m) in enumerate([("4a","pruned-A"),("4b","B-S2-1"),("4c","C3-1")]):
        for j,model in enumerate(["python",m]):
            row = stage.query("policy == @p and model == @model").iloc[0]
            c.scatter(row.median_ms,i+(j-.5)*.28,color=COL[model],marker=MARK[model],s=35)
            c.annotate(f"{row.median_ms:.2f}",(row.median_ms,i+(j-.5)*.28),xytext=(5,0),
                       textcoords="offset points",va="center",fontsize=7)
    c.set_yticks(range(3),["Conflict · pruned-A","Capacity · B-S2-1","Weighted · C3-1"])
    c.set_ylim(2.55,-.55)
    c.set_xlabel("Raw batch median (ms), Python in gray")
    c.set_xscale("log")
    c.set_xlim(1.6,1700)
    title(c,"C","Phase 13 raw latency differs by policy")
    for i,model in enumerate(["python","C3-1"]):
        row = stage.query("policy == '4c' and model == @model").iloc[0]
        fields = ["median_packing_ns" if model=="python" else "median_encoding_ns","median_compute_ns"]
        vals = [row[key]/1e6 for key in fields]
        d.scatter(vals,np.arange(2)+(i-.5)*.28,color=COL[model],marker=MARK[model],s=35,
                  label=LABEL.get(model,model))
    d.set_yticks(range(2),["Mapping / encoding","Compute"])
    d.set_ylim(1.6,-.6)
    d.set_xscale("log")
    d.set_xlabel("Measured stage median (ms)")
    d.legend(loc="lower right",fontsize=7)
    title(d,"D","Phase 13 weighted, 32×32, batch eight")
    save(fig,"08_input_pipeline","8.6","historical fixed-batch ablation and final Phase 13 measurements",
         "C-range-1 adapter variants; Python, pruned-A, B-S2-1 and C3-1",
         "Weighted 32×32 batch eight (different phase cohorts); principal conflict 16×16 batch 512",
         "Common raw records to host final; medians of instrumented stages shown independently",
         {"ablation":(ablation,ap+" | phase12a/remote/ablation.jsonl | phase12a/encoding_profile.md"),
          "phase13_stages":(stage,PHASE13+" | "+RAW13)})


def conventional():
    p12 = "phase12/paired_speedups.csv"
    p12a = "phase12a/confirmation_results.csv"
    c = read(p12)
    a = read(p12a).query("policy == '4a' and n == 16").copy()
    fig, (left,right) = start(1,2,3.1,"Supplementary comparison with sequential C")
    for i,mode in enumerate(["prepared","end_to_end","trace"]):
        g = c.query("mode == @mode").sort_values("batch")
        left.scatter(g.batch,g.paired_speedup_median,marker=["o","s","^"][i],
                     color=[COL["attention"],COL["mlp"],COL["eager"]][i],
                     label=MODE.get(mode,"Full trace"),s=27)
    for i,mode in enumerate(MODE):
        g = a.query("mode == @mode").sort_values("batch")
        right.errorbar(g.batch.to_numpy(),g.speedup.to_numpy(),yerr=[g.speedup-g.ci_low,g.ci_high-g.speedup],
                       marker=["o","s"][i],color=[COL["attention"],COL["mlp"]][i],
                       lw=1,capsize=2,label=MODE[mode])
    for ax in (left,right):
        ax.set_yscale("log")
        ax.set_xscale("log",base=2)
        ax.axhline(1,color=".3",ls=":")
        ax.set_xlabel("Scenarios per batch")
        ax.set_ylabel("Paired C / CUDA wall time (×)")
    left.set_xticks([1,8,32,128,512],["1","8","32","128","512"])
    right.set_xticks([120,256,512],["120","256","512"])
    left.legend(fontsize=7,loc="best")
    right.legend(fontsize=7,loc="best")
    title(left,"A","Phase 12 · weighted C-range-1, 32×32")
    title(right,"B","Phase 12A confirmation · pruned-A, 16×16")
    save(fig,"S01_sequential_c","8.6", "historical controlled and three-cohort confirmation",
         "C-range-1, pruned-A, sequential C under Python",
         "Weighted 32×32 eight repeated cases; conflict 16×16 three cohorts with tiled lanes",
         "Prepared, common raw to final host, and Phase 12 complete trace",
         {"phase12":(c,p12+" | phase12/remote/baseline.jsonl | phase12/remote/prepared_crossover.jsonl | phase12/remote/scalability.jsonl"),
          "phase12a":(a,p12a+" | phase12a/remote/confirmation.jsonl")})


def python_ratios_memory(perf):
    data = perf.query("backend == 'compiled' and n == 32 and m == 32 and batch == 8 and model != 'python'").copy()
    fig, (a,b,c) = start(1,3,3.9,"Matched Phase 13 ratios and CUDA allocator peaks")
    for i,p in enumerate(POL):
        policy_models = set(data.loc[data.policy.eq(p), "model"])
        available = [m for m in MODEL if m in policy_models]
        for y,model in zip(i+np.linspace(-.26,.26,len(available)),available):
            for ax,mode in [(a,"prepared"),(b,"end_to_end")]:
                row = data.query("model == @model and mode == @mode and policy == @p").iloc[0]
                ax.scatter(row.paired_python_over_model,y,color=COL[model],marker=MARK[model],s=29)
                if mode == "end_to_end":
                    c.scatter(row.median_peak_cuda_bytes/2**20,y,color=COL[model],marker=MARK[model],
                              label=LABEL.get(model,model) if i==2 or model not in ("attention","mlp") else None,s=29)
    for ax in (a,b,c):
        ax.set_yticks(range(3),POL.values() if ax==a else [""]*3)
        ax.set_ylim(2.65,-.65)
    for ax in (a,b):
        ax.set_xscale("log")
        ax.axvline(1,color=".4",ls=":")
        ax.set_xlim(.024,11)
        ax.set_xlabel("Paired Python / CUDA (×)")
    c.set_xlabel("Peak allocated (MiB)")
    title(a,"A","Prepared inputs")
    title(b,"B","Raw to host final")
    title(c,"C","Raw CUDA memory")
    fig.legend(*c.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,-.13),ncol=4)
    save(fig,"S02_phase13_ratios_memory","8.3–8.4","Phase 13 descriptive matched cells",
         "Python, manual attention and MLP, pruned-A, B-S2-1, C1-3, C-range-1, C3-1",
         "Three policies at 32×32 and batch eight; one cohort, two rounds per cell",
         "Prepared native/resident and raw to canonical host final; PyTorch process allocator peak",
         {"cells":(data,PHASE13+" | "+RAW13)})


def main():
    perf = read(PHASE13)
    coverage()
    synthesis()
    boundaries()
    neural()
    shape_timings(perf)
    crossover(perf)
    backends(perf)
    encoding(perf)
    conventional()
    python_ratios_memory(perf)
    pd.DataFrame(manifest).to_csv(DEST / "figure_manifest.csv", index=False)


if __name__ == "__main__":
    main()
