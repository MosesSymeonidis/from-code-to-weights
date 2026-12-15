"""Generate replacement paper text from the canonical analysis outputs."""
from collections import Counter
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"s3opt-revised"

def rows(p):
    return [json.loads(line) for line in p.open() if line.endswith("\n")]

def main():
    s=json.loads((HERE/"overall-statistics.json").read_text())
    reference="frozen-inductor"
    title={"frozen-inductor":"S3","pruned-inductor":"Pruned S3","python":"Python","c":"Optimized C",
           "plain-inductor":"Direct","compact-inductor":"Direct compact","dense-gather-inductor":"Direct dense",
           "dense-tick-inductor":"Direct tick-staged"}
    def value(a, metric, context="T4 / overall", comparator=reference):
        return s[f"{context} / {a} / {comparator}"][metric]
    def speed(a, metric, context="T4 / overall", comparator=reference):
        return f'{value(a,metric,context,comparator)["median"]:.2f}'+r'$\times$'
    compiled=json.loads((HERE/"compilation-summary.json").read_text())
    e,r,m="end_to_end_ns","resident_ns","incremental_cuda_bytes"
    a_res,b_res=(speed(a,r) for a in "AB")
    structured,arbitrary=(speed(a,e) for a in ("C structured","C arbitrary"))
    structured_memory=speed("C structured",m)
    structured_n=value("C structured",e)["n"]
    arbitrary_n=value("C arbitrary",e)["n"]
    arbitrary_memory=f'{1/value("C arbitrary",m)["median"]:.2f}'+r'$\times$'
    cpu_common=[value(a,e,"CPU common Azure / overall") for a in "ABC"]
    gpu_common=[value(a,e,"T4 common Azure / overall") for a in "ABC"]
    assert [x["n"] for x in cpu_common]==[x["n"] for x in gpu_common]
    def sequence(seq):
        return ", ".join(seq[:-1])+", and "+seq[-1]
    absolute=rows(HERE/"common-platform-comparisons.jsonl")
    platform=[]
    for a in "ABC":
        grp=[x for x in absolute if x["configuration"][1]==a and x["method"]=="s3-opt-inductor"]
        if grp:
            platform.append(f'{a}: {len(grp)} configurations, '
                            f'{statistics.median(x["unpaired_cpu_over_gpu"][e] for x in grp):.2f}×')
    abstract=(f"Profiling-guided representation-aware synthesis achieves median GPU-resident speedups of {a_res} "
              f"and {b_res} for conflict- and capacity-constrained placement and reduces peak incremental GPU memory "
              f"for structured interference by a median factor of {structured_memory} relative to the original S3 circuits. "
              "The advantage in end-to-end execution depends on the placement algorithm, the interference representation, "
              "and the conventional implementation.")
    intro=(f"On the T4, representation-aware optimization reduces median resident computation for Algorithms A and B "
           f"by factors of {a_res} and {b_res}. Algorithm C achieves a median end-to-end speedup over S3 of "
           f"{structured} with structured interference and {arbitrary} with arbitrary interference. "
           "The comparison uses exact correctness gates and pairs implementations within randomized measurement rounds.")
    filters={"A":"plain-inductor","B":"plain-inductor","C":"dense-gather-inductor"}
    direct=[]
    conventional=[]
    for a in "ABC":
        for comparator in ("python","c",filters[a],*(["compact-inductor"] if a=="C" else [])):
            v=value(a,e,comparator=comparator)
            w=value(a,r,comparator=comparator)
            conventional.append(f'{a} {title[comparator]} & {v["faster"]}/{v["n"]} & {v["percent"]:.1f}\\% & '
                                f'{w["faster"]}/{w["n"]} & {w["percent"]:.1f}\\% '+r'\\'+'\n')
            if comparator in ("plain-inductor","dense-gather-inductor","compact-inductor"):
                direct.append((a,comparator,w))
    overall=(f"Relative to S3, median T4 end-to-end speedups are {sequence([speed(a,e) for a in 'ABC'])} "
             f"for Algorithms A, B, and C, respectively. Their median resident speedups are "
             f"{sequence([speed(a,r) for a in 'ABC'])}. With structured interference, the median Algorithm C "
             f"end-to-end speedup and incremental GPU memory reduction are {structured} and {structured_memory}, respectively. "
             f"With arbitrary interference, the median end-to-end speedup is {arbitrary} and the optimized representation "
             f"uses {arbitrary_memory} as much incremental allocator memory as S3. "
             f"Table~\\ref{{tab:final-wins}} reports the number of wins and denominators for each conventional baseline. "
             f"The common Azure S3 comparisons cover {sequence([str(x['n']) for x in cpu_common])} "
             f"configurations for A, B, and C, with median end-to-end speedups of "
             f"{sequence([speed(a,e,'CPU common Azure / overall') for a in 'ABC'])} on the CPU host and "
             f"{sequence([speed(a,e,'T4 common Azure / overall') for a in 'ABC'])} on the T4 host. "
             "The hosts differ in runtime and hardware. Absolute CPU-to-T4 latency ratios use independent configuration medians. "
             f"Across the entire CPU population, the end-to-end factors over S3 are "
             f"{sequence([speed(a,e,'CPU / overall') for a in 'ABC'])} for A, B and C. "
             f"For the Azure trace alone on the T4, median S3 end-to-end speedups are "
             f"{sequence([speed(a,e,'T4 / Azure') for a in 'ABC'])}. Median allocator-memory reduction factors are "
             f"{sequence([speed(a,m,'T4 / Azure') for a in 'ABC'])}.")
    comp=[compiled[f"T4 / {a} / s3-opt-inductor"] for a in "ABC"]
    overall+=(" Across the canonical configurations with both eager and compiled S3-Opt measurements, "
              "the T4 resident speedups from compilation are "+
              sequence([f'{x[r]["median"]:.2f}'+r'$\times$' for x in comp])+
              " for A, B and C, respectively. Their matched denominators are "+
              sequence([str(x[r]["n"]) for x in comp])+".")
    direct_total=sum(x["n"] for _,_,x in direct)
    direct_wins=sum(x["faster"] for _,_,x in direct)
    discussion=(f"The median resident speedups for A and B and the {structured_memory} median allocator-memory reduction "
                "for structured C describe different components of performance. The conventional comparison depends on "
                "the input adapters and on the execution boundary. "
                f"S3-Opt wins {direct_wins} of {direct_total} resident comparisons against a qualified Direct PyTorch variant. "
                "Exact intermediate-state checks detect backend errors "
                "that can leave placement unchanged while corrupting the committed-transition pointer. Admission, allocation, "
                "verification, and code generation have separate coverage outcomes.")
    conclusion=(f"Representation-aware optimization reduces median GPU-resident compute time over S3 for A and B "
                f"by factors of {a_res} and {b_res}, respectively. Structured Algorithm C benefits from a "
                f"{structured_memory} median reduction in peak incremental GPU memory. Its arbitrary-interference "
                f"median end-to-end speedup of {arbitrary} and the platform comparison delimit the observed benefits.")
    for name,content in dict(abstract=abstract,introduction=intro,discussion=discussion,conclusion=conclusion).items():
        (HERE/f"{name}.tex").write_text(content+"\n")
    (HERE/"overall-results.tex").write_text(overall+"\n\n"+r"\begin{table*}\centering"+"\n"+
        r"\caption{Configurations in which S3-Opt is faster than each conventional method. Each comparator has its own matched denominator.}\label{tab:final-wins}"+"\n"+
        r"\begin{tabular}{lrrrr}\toprule Comparator & E2E wins/total & E2E wins & Resident wins/total & Resident wins \\\midrule"+"\n"+
        "".join(conventional)+r"\bottomrule\end{tabular}\end{table*}"+"\n")
    counts=[value(a,e)["n"] for a in "ABC"]
    caps=(
        ("9","Matched synthetic end-to-end latency at $32\\times32$. All batches use five distinct scenario groups, five randomized rounds, and the same lane prefixes within each algorithm and group. Algorithm C uses arbitrary directional interference."),
        ("11","Matched stage latency at $64\\times64$ and batch size 32. Each algorithm uses five Azure groups and five rounds. Algorithm C includes both dense and compact Direct PyTorch. The compute bar is the end-to-end scheduling stage. Resident computation is timed independently."),
        ("12","Trace-driven end-to-end latency at batch size 32. Shading identifies the archived, revised, and targeted sources. The matrix records completeness and separately identifies memory-admission exclusions, observed OOMs, correctness failures, and compilation failures. Compiled timings use exact verification. An asterisk marks isolated timings, and a dagger marks an isolated single-copy qualification."),
        ("13","Trace-driven peak incremental GPU allocator use at batch size 32. Groups are selected as in Figure~\\ref{fig:final12}. Memory is the end-to-end allocator peak less the live allocation at the start of the interval. The matrix displays failures and exclusions by shape and implementation."),
        ("14",f"T4 distribution of paired S3 end-to-end latency divided by S3-Opt latency. The {sum(counts)} qualified comparisons comprise {counts[0]} A, {counts[1]} B, and {counts[2]} C configurations ({structured_n} structured and {arbitrary_n} arbitrary). Each configuration contributes its median of group medians. The distributions are descriptive."))
    with (HERE/"figure-captions.tex").open("w") as f:
        for i,caption in caps:
            print(r"\begin{figure}\centering"+f"\n\\includegraphics[height=.82\\textheight,width=\\linewidth,keepaspectratio]{{figure{i}.pdf}}\n"+
                  r"\caption{"+caption+r"}\label{fig:final"+i+r"}\end{figure}"+"\n",file=f)
    notes=["# Canonical statistics","",f"Paired S3 comparisons by algorithm: {counts}.","",
           "## Common-platform absolute ratios","",
           "S3-Opt CPU median divided by T4 median on the same input identities, then median across configurations. These are descriptive ratios between independent sessions.","",*["- "+v for v in platform],"",
           "## Conventional resident wins","",*[
               f"- {a} / {title[method]}: {v['faster']} of {v['n']} ({v['percent']:.2f}%)." for a,method,v in direct]]
    (HERE/"statistical-analysis.md").write_text("\n".join(notes)+"\n")

if __name__=="__main__":
    main()
