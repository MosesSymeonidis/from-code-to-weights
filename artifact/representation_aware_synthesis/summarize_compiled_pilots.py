"""Summarize every timed cell and render compact grayscale study outputs."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent / "compiled_evaluation"
fields = ("pack_ns", "transfer_ns", "readout_ns", "prepared_ns", "end_to_end_ns", "resident_ns",
          "resident_per_second", "end_to_end_per_second", "peak_cuda_bytes", "representation_bytes", "resident_input_bytes",
          "kernel_launches")
groups = defaultdict(list)
gates = []
for path in sorted(HERE.glob("*.jsonl")):
    if not path.name.startswith(("pilot-", "target-", "retry-")):
        continue
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["type"] == "timing":
            row["end_to_end_per_second"] = 1e9 * row["batch"] / row["end_to_end_ns"]
            key = (path.stem, *[row[k] for k in ("id", "algorithm", "structured", "n", "m", "batch", "method", "target")])
            groups[key].append(row)
        elif row["type"] in ("gate", "exclusion", "failure", "profile"):
            gates.append(dict(session=path.stem, **row))


def quantile(values, q):
    j = (len(values)-1)*q
    a = int(j)
    return values[a] + (j-a)*(values[min(a+1, len(values)-1)]-values[a])


def write_csv(name, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (HERE / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


summaries = []
for key, rows in groups.items():
    record = dict(zip(("session", "id", "algorithm", "structured", "n", "m", "batch", "method", "target"), key))
    record["n_samples"] = len(rows)
    for field in fields:
        values = sorted(r[field] for r in rows if r.get(field) is not None)
        record["median_" + field] = median(values) if values else None
        if field in ("resident_ns", "end_to_end_ns") and values:
            record["p25_" + field] = quantile(values, .25)
            record["p75_" + field] = quantile(values, .75)
    summaries.append(record)
write_csv("summary.csv", summaries)
write_csv("gates-and-exclusions.csv", [g for g in gates if g["type"] != "profile"])

paired = []
for key, rows in groups.items():
    if key[-2] != "batch-inductor":
        continue
    a, structured = key[2:4]
    mode = "compact" if a == "C" and structured else "dense" if a == "C" else "plain"
    for comparator in ("batch-eager", "original-single-loop", f"direct-{mode}-inductor", "optimized-C-CPU"):
        baseline_target = "cpu" if comparator == "optimized-C-CPU" else key[-1]
        baseline = {r["repeat"]: r for r in groups.get((*key[:-2], comparator, baseline_target), [])}
        joined = [(baseline[r["repeat"]], r) for r in rows if r["repeat"] in baseline]
        if not joined:
            continue
        entry = dict(zip(("session", "id", "algorithm", "structured", "n", "m", "batch"), key))
        entry.update(comparator=comparator, pairs=len(joined))
        for field in ("resident_ns", "end_to_end_ns", "peak_cuda_bytes"):
            ratio = sorted(base[field]/ours[field] for base, ours in joined
                           if base.get(field) is not None and ours.get(field))
            if ratio:
                entry["median_baseline_over_compiled_" + field] = median(ratio)
                entry["min_baseline_over_compiled_" + field] = ratio[0]
                entry["max_baseline_over_compiled_" + field] = ratio[-1]
        paired.append(entry)
write_csv("paired-ratios.csv", paired)



def select(session, a, structured, method, field):
    values = [r["median_" + field] for r in summaries
              if (r["session"], r["algorithm"], r["structured"], r["method"]) == (session, a, structured, method)
              and r["median_" + field] is not None]
    return median(values) if values else float("nan")


pilot_session = "target-t4-n64-b8"

types = (("A", False, "A", "plain"), ("B", False, "B", "plain"),
         ("C", True, "C structured", "compact"), ("C", False, "C arbitrary", "dense"))
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.35, 2.85), layout="constrained")
for j, (name, shade, style) in enumerate((("batch-eager", ".80", ""),
                                        ("batch-inductor", ".40", "//"),
                                        ("direct", "1", ".."))):
    vals = [select(pilot_session, a, s, f"direct-{mode}-inductor" if name == "direct" else name,
                   "resident_ns") / 1e6 for a, s, _, mode in types]
    ax.bar([i+(j-1)*.24 for i in range(4)], vals, .23, color=shade, edgecolor="black", linewidth=.5,
           hatch=style, label=("Batched eager", "Batched Inductor", "Direct Inductor")[j])
ax.set_xticks(range(4), ["A", "B", "C\nstructured", "C\narbitrary"])
ax.set_ylabel("Resident time (ms per batch)")
ax.set_yscale("log")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2,
          frameon=False, handlelength=1.4, columnspacing=.9, fontsize=7.5)
ax.set_title("64 × 64, batch 8", loc="left")
fig.savefig(HERE / "resident-t4.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.35, 2.85), layout="constrained")
for j, (name, shade, style) in enumerate((("batch-eager", ".80", ""),
                                        ("batch-inductor", ".40", "//"),
                                        ("original-single-loop", "1", ".."))):
    vals = [select(pilot_session, a, s, name, "kernel_launches") for a, s, _, _ in types]
    ax.bar([i+(j-1)*.24 for i in range(4)], vals, .23, color=shade, edgecolor="black", linewidth=.5,
           hatch=style, label=("Batched eager", "Batched Inductor", "Frozen single-loop")[j])
ax.set_xticks(range(4), ["A", "B", "C\nstructured", "C\narbitrary"])
ax.set_ylabel("GPU kernels per batch")
ax.set_yscale("log")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2,
          frameon=False, handlelength=1.4, columnspacing=.9, fontsize=7.5)
ax.set_title("64 × 64, batch 8", loc="left")
fig.savefig(HERE / "launches-t4.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.35, 2.85), layout="constrained")
for j, (name, shade, style, text) in enumerate((
        ("original-single-loop", ".80", "", "Frozen single-loop"),
        ("batch-inductor", ".40", "//", "Batched Inductor"),
        ("direct", "1", "..", "Direct Inductor"))):
    vals = [select(pilot_session, a, structured, f"direct-{mode}-inductor" if name == "direct" else name,
                   "peak_cuda_bytes") / 2**20 for a, structured, _, mode in types]
    ax.bar([i+(j-1)*.24 for i in range(4)], vals, .23, color=shade, edgecolor="black", linewidth=.5,
           hatch=style, label=text)
ax.set_xticks(range(4), ["A", "B", "C\nstructured", "C\narbitrary"])
ax.set_ylabel("Incremental CUDA peak (MiB)")
ax.set_yscale("log")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2,
          frameon=False, handlelength=1.4, columnspacing=.9, fontsize=7.5)
ax.set_title("64 × 64, batch 8", loc="left")
fig.savefig(HERE / "memory-t4.pdf")
plt.close(fig)

with (HERE / "pilot-table.tex").open("w") as out:
    print(r"\begingroup\small\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lrrr}", r"\toprule",
          r"Circuit & Eager & S3 Inductor & Direct Inductor \\",
          r"\midrule", sep="\n", file=out)
    for a, structured, label, mode in types:
        values = [select(pilot_session, a, structured, method, "resident_ns") / 1e6
                  for method in ("batch-eager", "batch-inductor", f"direct-{mode}-inductor")]
        print(label + " & " + " & ".join(f"{v:.2f}" for v in values) + r" \\", file=out)
    print(r"\bottomrule", r"\end{tabular}", r"\endgroup", sep="\n", file=out)

targets = {r["session"]: (r["n"], r["batch"]) for r in summaries if r["session"].startswith(("target-", "retry-"))}
target_sessions = sorted(targets, key=targets.get)
with (HERE / "target-table.tex").open("w") as out:
    print(r"\begingroup\small\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{rrlrr}", r"\toprule",
          r"$N$ & Batch & Circuit & S3 (ms) & Direct (ms) \\",
          r"\midrule", sep="\n", file=out)
    for name in target_sessions:
        sample = next(r for r in summaries if r["session"] == name)
        for a, structured, label, mode in types:
            values = [select(name, a, structured, method, "resident_ns") / 1e6
                      for method in ("batch-inductor", f"direct-{mode}-inductor")]
            if all(v != v for v in values):
                continue
            displayed = [f"{v:.2f}" if v == v else "--" for v in values]
            suffix = r"$^*$" if name.startswith("retry-") else ""
            print(f"{sample['n']} & {sample['batch']} & {label}{suffix} & "
                  + " & ".join(displayed) + r" \\", file=out)
    print(r"\bottomrule", r"\end{tabular}", r"\endgroup", sep="\n", file=out)
