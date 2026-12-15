"""Generate the figure-specific revised evaluation prose."""
import json
from overall import HERE, ROOT, r

def open_jsonl(path):
    return [json.loads(line) for line in path.open()]

def main():
    old=ROOT/"s3opt-revised"
    data=open_jsonl(old/"scalability-results.jsonl")
    def synthesis(a,method):
        return next(x for x in data if (x["suite"],x["algorithm"],x["batch"],x["method"])==
                    ("synthetic-distinct",a,512,method))
    def synthetic(a,method):
        return f'{synthesis(a,method)["medians"]["end_to_end_ns"]/1e6:.2f}~ms'
    b=synthesis("B","frozen-inductor")["e2e_speedup"]
    c=synthesis("C","dense-gather-inductor")["e2e_speedup"]
    text=(f"Figure~\\ref{{fig:final9}} uses five independent scenario groups at each batch size and the same five "
          f"randomized rounds per group at $32\\times32$. At batch 512, S3-Opt-A takes {synthetic('A','s3-opt-inductor')} "
          f"end to end, compared with {synthetic('A','frozen-inductor')} for S3. For B, the corresponding medians are "
          f"{synthetic('B','s3-opt-inductor')} and {synthetic('B','frozen-inductor')}, with a paired S3 speedup of "
          f"{b[0]:.2f}$\\times$ (95\\% CI [{b[1]:.2f}, {b[2]:.2f}]). For C with arbitrary interference, S3-Opt takes "
          f"{synthetic('C','s3-opt-inductor')}, and dense Direct takes {synthetic('C','dense-gather-inductor')}. "
          f"The paired dense Direct latency divided by S3-Opt latency is {c[0]:.2f}$\\times$ "
          f"(95\\% CI [{c[1]:.2f}, {c[2]:.2f}]).\n\n"
          f"Table~\\ref{{tab:revised-matched}} and Figure~\\ref{{fig:final11}} compare the same $64\\times64$, "
          f"batch-32 Azure sessions for all three algorithms. The C panel includes both dense and compact Direct PyTorch. "
          f"The original Algorithm B batch-128 result is available in Table~\\ref{{tab:revised-b128}}.\n\n"
          f"Figures~\\ref{{fig:final12}} and~\\ref{{fig:final13}} use the original eight trace shapes. "
          f"The coverage grids identify observed allocation failures, correctness and compilation failures, and memory-admission "
          f"exclusions. The $256\\times256$ Direct repair changes how the pointer increment is represented. "
          f"The archived failure occurred in compiled CUDA at the first state transition. The matched B circuit uses Inductor "
          f"with split reductions disabled for that shape. Eager timings, isolated S3-C memory probes, and the 512-host pilot "
          f"are reported with their own experiment identities.\n")
    (HERE/"evaluation-results.tex").write_text(text)

if __name__=="__main__":
    main()
