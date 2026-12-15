"""Summarize targeted sessions while preserving separate experiment identities."""
from collections import Counter
import json
import statistics

from overall import HERE, ROOT, local_sources, select, r

def read(path):
    return [json.loads(line) for line in path.open() if line.endswith("\n")] if path.exists() else []

def main():
    report=["# Targeted investigations","","## Direct PyTorch","",
            "| Algorithm | Variant | CPU eager | CUDA eager | Original CUDA Inductor | First CUDA divergence |",
            "|---|---|---|---|---|---|"]
    for a,mode in [("A","plain"),("B","plain"),("C","compact"),("C","dense-gather")]:
        groups=[read(HERE/"diagnostics"/f"{a}-{mode}-{dev}-{backend}-0.jsonl")
                for dev,backend in (("cpu","eager"),("cuda","eager"),("cuda","inductor"))]
        states=[next((x["event"] for x in group if x["event"] in ("exact","failure")),"pending") for group in groups]
        diff=next((x for x in groups[-1] if x["event"]=="first_divergence"),None)
        if diff:
            v,w=diff["expected"],diff["actual"]
            divergence=f'tick {diff["tick"]}, pointer {v[1]} → {w[1]}, {len(diff["divergent_lanes"])} divergent lanes'
            assert v[0]==w[0] and v[2:]==w[2:] and v[1]==1 and w[1]==255
        else:
            divergence="—"
        report.append(f"| {a} | {mode} | "+" | ".join(states)+f" | {divergence} |")
    report.extend(["",
                   "The packed workload clocks and host identities use int64. Valid workload and host indices span 0–255. "
                   "Demands and balances use int32, and assignments use int64 with −1 for unplaced workloads. "
                   "The first compiled CUDA mismatch left the chosen assignment, residual capacity, and terminal flag correct. "
                   "The pointer increment comes from promoting the fused boolean hit reduction. The repaired baseline derives its "
                   "pointer increment from the committed assignment at the current workload. The reduced probe reproduced the bad increment only at 256 hosts among 128, 255, 256, and 257 hosts. Disabling persistent reductions or limiting fusion to one operation also avoided it in the reduced probe. Disabling split reductions alone did not. The clock visits each workload once. "
                   "The existing hit mask prevents commits after a dead end, so the change preserves tie-breaking, placement, "
                   "capacity consumption and termination. Balances and scores are integer quantities. The first state already "
                   "diverges before termination. The host clock runs exactly one tick per workload. The trace harness "
                   "duplicates the final decoded observation for its extra terminal check, while dead-end lanes are "
                   "checked across the remaining executed ticks.","",
                   "| Archived replay | Passed | Failed | State checks |","|---|---:|---:|---:|"])
    for filename in ("requalify-cpu-eager","requalify-cuda-eager","requalify-cuda-inductor"):
        final=next((row for row in read(HERE/"logs"/f"{filename}.jsonl") if row["event"]=="complete"),{})
        report.append(f"| {filename} | {final.get('passed','—')} | {final.get('failed','—')} | {final.get('state_checks','—')} |")
    report.extend(["","The archived panels count scenario occurrences in the balanced, rectangular, and legacy-square datasets.",
                   "","## S3-Opt-B compiler diagnostics","","| Backend | Exact states | E2E (ms) | Resident (ms) | Outcome |",
                   "|---|---:|---:|---:|---|"])
    options=[]
    for backend in ("eager","inductor","inductor-nosplit","inductor-fusion1"):
        data=read(HERE/"diagnostics"/f"B-s3-opt-cuda-{backend}-0.jsonl")
        if not data: continue
        n=next((x["state_checks"] for x in data if x["event"]=="exact"),None)
        run=[x for x in data if x["event"]=="timing"]
        e,res=(f"{statistics.median(x[field] for x in run)/1e6:.2f}" if len(run)==5 else "—"
               for field in ("end_to_end_ns","resident_ns"))
        status=next((x["category"] for x in data if x["event"]=="failure"),"exact" if n else "incomplete")
        report.append(f"| {backend} | {n or '—'} | {e} | {res} | {status} |")
        options.append([backend,n or "---",e.replace("—","---"),res.replace("—","---"),status.replace("_"," ")])
    report.extend(["","Independent cohort-0 diagnostic sessions, each timed for five rounds after exact qualification and warm-up. "
                   "The default error was NYI TritonSplitDimKernel reductions. The matched worker disables split reductions "
                   "for the optimized B circuit at 256×256. Eager observations remain supplementary.",
                   "","## Isolated S3-C memory","","Values are MiB. RSS is process-wide. Device values come from the PyTorch CUDA "
                   "allocator. The timing increment subtracts the live allocation with the same method’s resident inputs at interval start.",
                   "","| Shape | Group | Phase | Host RSS | Host RSS HWM | GPU allocated peak | GPU reserved peak | GPU increment | Outcome |",
                   "|---|---:|---|---:|---:|---:|---:|---:|---|"])
    for path in sorted((HERE/"memory").glob("s3-c-*.jsonl")):
        for x in read(path):
            phase=x["event"]
            if phase not in {"single_copy_exact","timing","exclusion","failure"}: continue
            def mib(v):
                return f"{v/2**20:.1f}" if v is not None else "—"
            nums=[x["host_rss"].get("VmRSS"),x["ru_maxrss_bytes"],x["peak_allocated"],
                  x["peak_reserved"],x.get("incremental_gpu_bytes")]
            outcome=x.get("reason",x.get("category","qualified"))
            report.append(f'| {x["n"]}×{x["m"]} | {x["cohort"]} | {phase} '+
                          f'{(" round "+str(x["round"])) if "round" in x else ""} | '+
                          " | ".join(map(mib,nums))+f" | {outcome} |")
    report.extend(["","### Admission validation","",
                   "| Shape | Group | Free-memory cap | Earlier GPU estimate (MiB) | Exact dense bytes per copy (MiB) | Isolated one-copy estimate (MiB) | Isolated device limit (MiB) | Two-copy estimate (MiB) | Observed timed allocated peak (MiB) |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    phases={}
    for path in sorted((HERE/"memory").glob("s3-c-*.jsonl")):
        data=read(path)
        case=next((x for x in data if x["event"]=="admission"),None)
        if not case: continue
        two=next((x for x in data if x["event"]=="two_copy_admission"),{})
        timed=max((x["peak_allocated"] for x in data if x["event"]=="timing"),default=None)
        shape=f'{case["n"]}x{case["m"]}'
        summary=phases.setdefault(shape,dict(groups=[],records=[]))
        outcome=next((x for x in reversed(data) if x["event"] in ("failure","exclusion")),None)
        summary["groups"].append(dict(cohort=case["cohort"],outcome=outcome,
                single_copy_exact=any(x["event"]=="single_copy_exact" for x in data),
                timing_rounds=sum(x["event"]=="timing" for x in data)))
        summary["records"].extend(x for x in data if x["event"] in ("single_copy_exact","timing"))
        values=(case["previous_gpu"],case["exact_dense_copy_lower_bound"],case["conservative_one_copy_estimate"],
                case["isolated_device_limit"],two.get("projected_reserved_bytes"),timed)
        report.append(f'| {case["n"]}×{case["m"]} | {case["cohort"]} | {case.get("policy_fraction",.75):.0%} | '+
                      " | ".join(f"{n/2**20:.1f}" if n is not None else "—" for n in values)+" |")
    for n,m in ((128,64),(128,128)):
        previous=[x for path in (ROOT/"s3opt-revised"/"azure-runs").glob(f"azure-C-{n}-{m}-32-*.jsonl")
                  for x in read(path) if x["type"]=="timing" and x["method"]=="frozen-inductor"]
        if previous:
            extra=max(x["incremental_cuda_bytes"]-x["representation_bytes"] for x in previous)/2**20
            report.append(f"\n- At {n}×{m}, the {len(previous)} previous timings used at most {extra:.2f} MiB in excess of the fresh packed copy.")
    report.extend(["","The two-copy decision uses the observed first-pass reserved peak, one measured packed copy and 512 MiB "
                   "of allocator slack. The first isolation pass uses a 75% free-memory cap. The pre-scheduled 256×128 retry uses "
                   "an 80% free-memory cap and preserves the 2.5 GiB safety margin. Both caps keep at least 2.5 GiB "
                   "free before launch. The two unchanged dense S3 inputs at 256×256 need at least 16 GiB. Isolated sessions "
                   "remain separate from the matched timing cohorts.",""])
    repeat=[read(path) for path in sorted((HERE/"memory").glob("s3-c-256x128-*-r2.jsonl"))]
    if len(repeat)==5 and all(sum(x["event"]=="timing" for x in group)==5 for group in repeat):
        timed=[x for group in repeat for x in group if x["event"]=="timing"]
        medians=[statistics.median(statistics.median(x[field] for x in group if x["event"]==event)
                    for group in repeat)/1e6 for event,field in
                    (("timing","end_to_end_ns"),("resident_timing","resident_ns"))]
        peaks=[max(x[field] for x in timed)/2**20 for field in
               ("ru_maxrss_bytes","peak_allocated","peak_reserved","incremental_gpu_bytes")]
        report.append(f"At 256×128, the retry qualified all five groups and timed 25 rounds. "
                      f"Isolated medians were {medians[0]:.2f} ms end to end and {medians[1]:.2f} ms resident. "
                      f"Peak process RSS was {peaks[0]:.1f} MiB. Peak allocated, reserved and incremental "
                      f"CUDA memory were {peaks[1]:.1f}, {peaks[2]:.1f} and {peaks[3]:.1f} MiB, respectively.")
    large=phases.get("256x256",{}).get("records",[])
    if large:
        row=next(x for x in large if x["event"]=="single_copy_exact")
        report.append(f"At 256×256, the isolated run passed {row['state_checks']:,} exact state checks. "
                      f"Peak process RSS was {row['ru_maxrss_bytes']/2**20:.1f} MiB and peak allocated "
                      f"and reserved CUDA memory were {row['peak_allocated']/2**20:.1f} and "
                      f"{row['peak_reserved']/2**20:.1f} MiB. The two-copy limit excluded the timed run.")
    report.extend(["","## Larger host-count pilot",""])
    selected=select(local_sources([HERE/"matched-runs"]))
    config=("azure","C",256,512,32)
    entries=[selected.get(config+(i,)) for i in range(5)]
    if all(e and e[3] for e in entries):
        runs=[e[2] for e in entries]
        opt=[r.complete_method(rows,"s3-opt-inductor") for rows in runs]
        direct=[r.complete_method(rows,"compact-inductor") for rows in runs]
        for name,method,groups in (("S3-Opt","s3-opt-inductor",opt),("Compact Direct","compact-inductor",direct)):
            if all(groups):
                report.append(f'- {name}: {r.metric(groups,"end_to_end_ns")/1e6:.2f} ms end to end, '
                              f'{r.metric(groups,"resident_ns")/1e6:.2f} ms resident, '
                              f'{r.metric(groups,"incremental_cuda_bytes")/2**20:.2f} MiB increment.')
            else:
                counts=Counter(x.get("category",x.get("reason")) for rows in runs for x in rows
                               if x.get("method")==method and x["type"] in ("exclusion","failure") and x.get("phase")!="profile")
                report.append(f'- {name}: {sum(bool(x) for x in groups)}/5 qualified groups, {dict(counts)}.')
        if all(opt) and all(direct):
            est,lo,hi=r.paired(direct,opt,"end_to_end_ns")
            report.append(f"- Compact Direct divided by S3-Opt, paired E2E {est:.3f}× [{lo:.3f}, {hi:.3f}].")
    else:
        report.append(f"- {sum(bool(e and e[3]) for e in entries)}/5 pilot sessions have closed.")
    report.extend(["","The extension keeps the 256-workload prefixes and uses the prior catalog stratification for 512 hosts. "
                   "This pilot is outside the original trace shape panel. The vectorized integer reference and native reference "
                   "must agree before the timed implementations are admitted."])
    (HERE/"isolated-memory-summary.json").write_text(json.dumps(phases,indent=2)+"\n")
    with (HERE/"diagnostic-tables.tex").open("w") as f:
        print(r"\begin{table*}\centering",file=f)
        print(r"\caption{Algorithm B backend diagnostics at $256\times256$ and batch size 32. Cohort zero uses five rounds for each successful backend.}\label{tab:final-b-compiler}",file=f)
        print(r"\begin{tabular}{lrrrl}\toprule Backend & Exact checks & E2E (ms) & Resident (ms) & Outcome \\ \midrule",file=f)
        for row in options:
            print(" & ".join(map(str,row))+r" \\",file=f)
        print(r"\bottomrule\end{tabular}\end{table*}",file=f)
        if phases:
            print(r"\begin{table*}\centering",file=f)
            print(r"\small\caption{Isolated S3-C allocator observations. Peaks are maxima over the indicated phase and available cohorts. Device and host values are MiB.}\label{tab:final-c-isolation}",file=f)
            print(r"\begin{tabular}{lrrrrr}\toprule Shape and phase & Obs. & Host RSS HWM & CUDA allocated & CUDA reserved & CUDA increment \\ \midrule",file=f)
            for shape,info in phases.items():
                for event,label in (("single_copy_exact","single copy"),("timing","E2E")):
                    measured=[x for x in info["records"] if x["event"]==event]
                    if not measured:
                        continue
                    maxima=[max(x[field] for x in measured)/2**20 for field in
                            ("ru_maxrss_bytes","peak_allocated","peak_reserved","incremental_gpu_bytes")]
                    dimension="$"+shape.replace("x",r"\times")+"$ "+label
                    print(" & ".join([dimension,str(len(measured)),*(f"{x:.1f}" for x in maxima)])+r" \\",file=f)
            print(r"\bottomrule\end{tabular}\end{table*}",file=f)
    (HERE/"diagnostics.md").write_text("\n".join(report)+"\n")

if __name__=="__main__":
    main()
