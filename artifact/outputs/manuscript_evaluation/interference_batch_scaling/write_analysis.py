"""Generate the evidence memo from the published cell metrics."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = pd.read_csv(HERE / "performance_metrics.csv")
MODELS = DATA[["model", "implementation"]].drop_duplicates().set_index("model").implementation
SYNTH = ["C1-3", "C-range-1", "C3-1"]
LINES = []


def add(text):
    LINES.append(text)


def table(head, rows):
    add("| " + " | ".join(head) + " |\n|" + "|".join(["---"] * len(head)) + "|\n" +
        "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows))


def report():
    add("""# Interference-aware batch scaling

All measurements use Algorithm C at 32 workloads × 32 hosts. Original Python calls the frozen reference transition sequentially for each lane on the Xeon Gold 6230 host. Programmed Attention, Programmed MLP, C1-3 (S1), C-range-1 (S2) and C3-1 (S3) use the frozen compiled float32 CUDA implementation on the Tesla T4. The new run records PyTorch 2.5.1+cu124 and CUDA 12.4. The remotely staged benchmark, generator, adapters, bundle and reference sources matched the local digests. The same ordered scenarios and terminal contract apply to all implementations in each batch and cohort.

## Evidence and measurement boundaries

Batches 1 and 8 come from the Phase 13 archive. Each uses one cohort and two paired rounds. The recovery checks bind the original timing rows to the ordered scenario digests and exact gates and verify the frozen bundle, reference source, checkpoint hashes and synthesized coefficient-bank hashes. The historical Phase 11 CUDA timing includes different transfer or readout boundaries, and its conventional results may include full traces. Phase 12 uses compiled C and repeats scenarios in the larger batches. Phase 12A contains different scenario fixtures, adapter variants and manual tiling, and its confirmation uses compiled C. Those records inform the inventory and have no values in the performance matrix. Same-host results at different batch sizes may therefore come from different sessions. [Inventory](existing_data_inventory.csv) · [Per-cell provenance](measurement_provenance.csv) · [Staged source hashes](staged_sources.sha256)

The new grid uses batches 4, 16, 32, 64, 128, 256 and 512, with five independently seeded cohorts and five randomized paired rounds per cohort. Each smaller new batch is a prefix of its corresponding larger cohort. Each lane in a batch is distinct and every implementation sees the same lanes. The gate checks each trajectory and terminal state outside timing. Trace checks use small chunks to bound retained history, and untimed full-batch warm-up checks both final paths at the actual measured shape. This isolates timing from compilation, trace retention and correctness comparisons.

Prepared starts with each implementation's inputs in its native form and ends at native final state. GPU tensors and initial registers are resident. The frozen Python driver still constructs the initial immutable placement and balance tuples when it enters its algorithm loop. Raw starts from identical in-memory coordinate records and ends at the canonical decoded assignment, progress, terminal status and balances on the host. CUDA pays encoding, stacking or packing, upload, synchronized execution, readback and decoding. Python pays for constructing the native directed-cost mapping once per raw invocation. That mapping is the format read by the unchanged oracle and preserves missing versus known-zero entries. The timer excludes fixture generation, file I/O, model loading, warm-up and validation for both. The Python adapter creates one object per observed value. The frozen weighted transition also computes its in-call per-host diagnostic tuples, which the driver discards. The timer constructs the mapping once for each raw invocation, with no trace output or duplicate preparatory call inside the timed boundary. This is a cost of the frozen interchange-to-reference path and would be absent when the application already supplied native observations. The prepared boundary measures that separate case.

Cell medians and p95 summarize batch wall times. Throughput divides batch size by median wall time and describes an already assembled batch. It excludes time waiting to form that batch. The paired ratio is the median across cohorts of each cohort's median round-level Python-to-circuit ratio. For new complete cells, pointwise 95% percentile limits resample the five cohort medians 10,000 times. The two-round archive results have no interval. In particular, the recovered batch-eight Python raw rounds took 155.47 and 1,216.88 ms. The mapping stages were 126.46 and 1,188.20 ms, while recurrence took 29.00 and 28.67 ms. The 686.18 ms median is sensitive to the two-round sample and is weak evidence for a smooth raw scaling curve. Values above one favor CUDA. Timing stages are measured independently and their medians need not add to the median wall time. [All metrics](performance_metrics.csv) · [Raw timings](raw_timings.csv)""")
    counts = DATA.groupby(["origin","status"]).size()
    add("## Coverage\n\n" + ", ".join(f"**{count}** {origin} ({status})" for (origin,status),count in counts.items()) +
        " of 108 requested implementation–batch–boundary cells. A reported latency requires the full planned set of paired rounds. Partial observations, if present, remain in the raw log. OOM identifies observed CUDA memory exhaustion. Unavailable means the planned measurement coverage is absent.")
    for mode, label, figure, csvfile in [
        ("prepared","Prepared execution","01_prepared_latency","prepared_latency"),
        ("end_to_end","Raw to canonical host final","02_end_to_end_latency","end_to_end_latency"),
    ]:
        selected = DATA.query("mode == @mode and status == 'measured'")
        add(f"## {label}\n\n[Timing table]({csvfile}.csv) · [Figure {figure[:2]}](figures/{figure}.pdf)")
        rows = []
        for model in MODELS.index:
            r = selected.query("model == @model").sort_values("batch")
            if r.empty:
                continue
            first, last = r.iloc[0], r.iloc[-1]
            wins = r[r.paired_python_over_model > 1]
            resolved = r[r.ci_low > 1]
            wins_text = ", ".join(map(str, wins.batch)) or "None"
            resolved_text = ", ".join(map(str, resolved.batch)) or "None"
            rows.append([MODELS[model], f"{first.batch} → {last.batch}",
                         f"{first.median_ms:.2f} → {last.median_ms:.2f} ({last.median_ms/first.median_ms:.2f}×)",
                         f"{first.instances_per_second:,.0f} → {last.instances_per_second:,.0f}",
                         "Reference" if model == "python" else wins_text,
                         "Reference" if model == "python" else resolved_text])
        table(["Implementation","Measured endpoints","Median ms","Instances/s",
               "Observed winning batches","Batches with 95% lower bound > 1"],rows)
        synth = selected[selected.model.isin(SYNTH)]
        comparisons = synth.pivot(index="batch",columns="model",values="median_ms").dropna()
        overlap = synth.pivot(index="batch",columns="model",values="instances_per_second").dropna()
        if not comparisons.empty:
            span = (comparisons.max(axis=1)/comparisons.min(axis=1)).max()
            b = int(comparisons.index.max())
            at = comparisons.loc[b]
            best = at.idxmin()
            msg = (f"Across batches with all three synthesized banks measured, the largest ratio of slowest to fastest "
                   f"synthesized median is **{span:.3f}×**. At batch **{b}**, their medians span "
                   f"**{at.min():.2f}–{at.max():.2f} ms** and their throughput spans "
                   f"**{overlap.loc[b].min():,.0f}–{overlap.loc[b].max():,.0f} instances/s**. "
                   f"{MODELS[best]} has the smallest median at this measured batch. These descriptive ranks "
                   "do not establish a causal strategy effect or statistical equivalence.")
            manual = selected.query("batch == @b and model in ['attention','mlp']")
            if len(manual):
                msg += " At the same batch, " + " and ".join(
                    f"{r.implementation} takes {r.median_ms:.2f} ms ({r.median_ms/at.min():.2f}× the fastest synthesized median)"
                    for r in manual.itertuples()) + "."
            candidate = synth.query("batch == @b and model == @best").iloc[0]
            estimate = f"{candidate.paired_python_over_model:.3f}×"
            if pd.notna(candidate.ci_low):
                estimate += f" [95% interval {candidate.ci_low:.3f}, {candidate.ci_high:.3f}]"
            add(msg + f" Its paired Python/circuit ratio is **{estimate}**.")
        if mode == "prepared":
            new = selected.query("origin == 'newly measured' and model != 'python'")
            early = new.query("batch <= 64")
            if len(early):
                plateau = early.groupby("model").median_ms.agg(["min","max","size"]).query("size >= 2")
                if len(plateau):
                    add("Across the newly measured batches up to 64, largest/smallest prepared medians within each circuit are " +
                        ", ".join(f"{MODELS[m]} {row['max']/row['min']:.2f}×" for m,row in plateau.iterrows()) +
                        ". These ratios describe observed latency variation over the small-to-intermediate batch range.")
            add("The fixed recurrent clock exposes launch and dispatch costs at small batches. At larger batches, dense state and tensor work can increase the cost per call. Compare the endpoint growth with the change in batch size before treating prepared latency as approximately flat. The manual attention code forms larger peer and blocker intermediates, consistent with the archived operation and allocation analysis. The MLP uses padded tensors and its own rule layout. The synthesized banks share a dense weighted representation and similar recurrent costs even though S3 masks illegal rivals.")
        else:
            add("The earliest winning batch in the table is a sampled observation. It need not be a monotonic or continuous crossover, especially across the two historical cells and the new cohorts. Raw latency reflects both the computation and the engine-specific conversion of the same raw records. A raw lead here is a property of these software paths and their common interchange format.")
    add("## Encoding, decoding, and device memory\n\n[Throughput figure](figures/03_throughput.pdf) · [Throughput data](throughput.csv)")
    raw = DATA.query("mode == 'end_to_end' and status == 'measured'")
    stage_rows = []
    for model in MODELS.index:
        r = raw.query("model == @model").sort_values("batch")
        if r.empty:
            continue
        for cell in r.loc[r.batch.isin({int(r.batch.min()),8,int(r.batch.max())})].itertuples():
            def show(column):
                v = getattr(cell,column)
                return f"{v:,.2f}" if pd.notna(v) else "—"
            mem = cell.peak_cuda_bytes_median
            stage_rows.append([MODELS[model],cell.batch,show("median_encoding_ms"),show("median_packing_ms"),
                               show("median_upload_ms"),show("median_compute_ms"),show("median_download_ms"),
                               show("median_decode_ms"), f"{mem/2**20:,.2f}" if pd.notna(mem) else "—"])
    table(["Implementation","Batch","Encode ms","Pack/map ms","Upload ms","Compute ms","Readback ms",
           "Decode ms","Peak CUDA MiB"],stage_rows)
    if not raw.empty:
        top = int(raw.batch.max())
        r = raw.query("batch == @top")
        py = r[r.model=="python"].iloc[0]
        gpu = r[r.model!="python"].sort_values("median_ms")
        if len(gpu):
            winner = gpu.iloc[0]
            circuit = winner.model
            paired = DATA.query("batch == @top and model == @circuit and status == 'measured'").set_index("mode")
            if len(paired)==2:
                before, after = paired.loc["prepared","paired_python_over_model"], paired.loc["end_to_end","paired_python_over_model"]
                add(f"At batch {top}, {winner.implementation}'s paired Python/circuit ratio is "
                    f"**{before:.2f}× prepared** and **{after:.2f}× raw**. "
                    "Figure 03 shows how this change in wall time carries through to throughput.")
            high = raw.query("batch >= 16 and model in @SYNTH")
            if len(high):
                spread = high.instances_per_second
                add(f"From batch 16 through the largest completed size, synthesized raw throughput "
                    f"spans **{spread.min():.1f}–{spread.max():.1f} instances/s**. The raw path "
                    "approaches a throughput plateau even as prepared throughput continues to rise.")
            add(f"At the largest measured batch ({top}), Python's mapping median is "
                f"**{py.median_packing_ms:,.2f} ms** out of **{py.median_ms:,.2f} ms** raw. "
                f"The fastest observed CUDA implementation at that batch is {winner.implementation}. "
                f"It spends **{winner.median_encoding_ms:,.2f} ms** encoding, "
                f"**{winner.median_compute_ms:,.2f} ms** computing, and "
                f"**{winner.median_decode_ms:,.2f} ms** decoding. "
                "Relative magnitudes use measured stage medians.")
    missing = DATA.query("status != 'measured'")
    if missing.empty:
        gpu_max = DATA.loc[DATA.peak_cuda_bytes_max.idxmax()]
        add(f"All requested cells completed with no CUDA OOM. The largest observed PyTorch allocator peak was "
            f"**{gpu_max.peak_cuda_bytes_max/2**30:.2f} GiB** for {gpu_max.implementation} at batch "
            f"{gpu_max.batch} on the raw boundary.")
    if len(missing):
        table(["Boundary","Implementation","Unavailable batch and status"],[
            [mode,MODELS[model],", ".join(f"{r.batch} ({r.status})" for r in group.itertuples())]
            for (mode,model),group in missing.groupby(["mode","model"],sort=False)])
    add("""## Figure captions

**Figure 1.** Median prepared batch latency for weighted placement at 32 workloads and 32 hosts. Native Python executes scenarios sequentially on the Xeon. Neural circuits use resident, compiled float32 execution on the T4. Axes are logarithmic.

**Figure 2.** Median time from the same raw in-memory scenario records to canonical host final states. Timings include each path's input conversion and final output costs.

**Figure 3.** Prepared and raw scheduling throughput, calculated as batch size divided by median batch latency. Near-coincident synthesis curves retain separate markers and use their measured values. In all three figures, batches 1 and 8 are from Phase 13 with two rounds on a single cohort. The remaining measured points use five paired rounds on each of five cohorts.""")
    add("""## Interpretation and reproducibility

Python packing is dominated by constructing the directed observation dictionary for dense coordinate inputs. GPU adapters pay for dense value and knownness banks whose footprint scales with batch size and with hosts × workloads² per lane. Decoding and transfers remain in the raw timer. The CUDA allocator statistic is a process-wide peak and includes other live buffers, including pre-staged inputs in this benchmark. It excludes memory outside the PyTorch allocator. A reported OOM is specific to the measured program, its co-resident buffers and free memory on the T4. It gives no intrinsic limit for a different tiling or implementation.

Results apply to seeded synthetic inputs, the existing execution paths and the Xeon/T4 software stack. Cross-session comparisons and two archived timing rounds limit precise inference about the small-batch region. The five new cohort intervals are pointwise. They do not quantify cross-host uncertainty or correct for inspecting many cells. The study measures decision computation and compares against the interpreted sequential Python reference. It supplies no comparison against an optimized conventional batched CPU or CUDA implementation.

Rebuild the tables and figures with `python -B build.py` and this memo with `python -B write_analysis.py` in this directory. The optional `remote_benchmark.sh` stages the exact frozen code and runs only the new sizes. The remote environment, full scenario digests, gate outcomes and raw timing observations are in the benchmark log when available.""")
    (HERE/"analysis.md").write_text("\n\n".join(LINES)+"\n")


if __name__=="__main__":
    report()
