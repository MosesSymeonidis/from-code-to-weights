"""Summarize same-scenario exploratory runs and produce a single-column figure."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
DATA = HERE / "pilot_evaluation"


def load(name):
    with (DATA / f"{name}.jsonl").open() as stream:
        return list(map(json.loads, stream))


def main():
    memory = {(r["id"], r["method"]): r.get("rss_increment_bytes")
              for r in load("cpu-memory") if r["type"] == "memory"}
    summary = []
    for device in ("cpu", "t4"):
        groups = defaultdict(list)
        for r in load(device):
            if r["type"] == "timing":
                groups[r["id"], r["method"]].append(r)
        for (case, method), rows in sorted(groups.items()):
            assert len(rows) == 9 and {r["repeat"] for r in rows} == set(range(9))
            row = {k: rows[0][k] for k in ("algorithm", "label", "n", "m", "target", "representation_bytes")}
            row.update(device=device, id=case, method=method, repeats=len(rows))
            for key in ("pack_ns", "transfer_ns", "prepared_ns", "resident_ns", "end_to_end_ns", "readout_ns",
                        "cuda_peak_increment_bytes"):
                values = [r[key] for r in rows if r[key] is not None]
                row[key + "_median"] = median(values) if values else None
            row["end_to_end_ns_iqr"] = quantiles([r["end_to_end_ns"] for r in rows], method="inclusive")[2] - quantiles(
                [r["end_to_end_ns"] for r in rows], method="inclusive")[0]
            row["host_rss_increment_bytes"] = memory.get((case, method)) if device == "cpu" else None
            summary.append(row)
    with (DATA / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.8), layout="constrained")
    rows = [r for r in summary if r["device"] == "t4" and r["label"] == "historical-azure"
            and r["algorithm"] == "C"]
    styles = {"pilot": ("o", "-"), "original": ("s", "--"),
              "direct-compact": ("^", ":"), "direct-dense": ("D", "-."), "C": ("x", "-")}
    names = {"pilot": "Exploratory C", "original": "Frozen C", "direct-compact": "Direct compact",
             "direct-dense": "Direct dense", "C": "Optimized C (CPU)"}
    for method, (marker, style) in styles.items():
        selected = sorted((r for r in rows if r["method"] == method), key=lambda r: r["n"])
        axes[0].plot([r["n"] for r in selected], [r["end_to_end_ns_median"]/1e6 for r in selected],
                     color="black", marker=marker, linestyle=style, label=names[method], markersize=3)
        if method != "C":
            axes[1].plot([r["n"] for r in selected],
                         [r["cuda_peak_increment_bytes_median"]/2**20 for r in selected],
                         color="black", marker=marker, linestyle=style, markersize=3)
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xticks([16, 64, 128])
        ax.grid(axis="y", alpha=.2, color="black")
    axes[0].set_ylabel("Median end-to-end (ms)")
    axes[1].set_ylabel("CUDA peak increment (MiB)")
    axes[1].set_xlabel("Workloads and hosts per scenario")
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, fontsize=6)
    fig.savefig(DATA / "azure_c_pilot.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
