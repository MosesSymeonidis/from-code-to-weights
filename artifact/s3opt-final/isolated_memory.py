"""One process and one implementation per probe, retaining its own resident copy."""
import argparse
import json
from pathlib import Path
import resource
import time

import revised_worker as w
from oracle import reference

torch=w.torch
p=argparse.ArgumentParser()
p.add_argument("n",type=int)
p.add_argument("m",type=int)
p.add_argument("cohort",type=int)
p.add_argument("--device-fraction",type=float,choices=(0.75,0.8),default=0.75)
args=p.parse_args()
args.method="frozen-inductor"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
MIB=2**20
GIB=2**30
a,b,n,m,cohort="C",32,args.n,args.m,args.cohort

def rss():
    return dict((line.split()[0].rstrip(":"),int(line.split()[1])*1024)
                for line in Path("/proc/self/status").read_text().splitlines()
                if line.startswith(("VmHWM:","VmRSS:")))

def log(event, **details):
    free,total=torch.cuda.mem_get_info()
    print(json.dumps(dict(event=event,n=n,m=m,batch=b,cohort=cohort,method=args.method,
          host_rss=rss(),ru_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
          allocator_allocated=torch.cuda.memory_allocated(),allocator_reserved=torch.cuda.memory_reserved(),
          peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
          device_free=free,device_total=total,**details)),flush=True)

with torch.inference_mode():
    try:
        log("session",torch=torch.__version__, gpu=torch.cuda.get_device_name())
        old_host,old_gpu=w.revised_estimate(a,args.method,n,m,b,True)
        free,total=torch.cuda.mem_get_info()
        host_lim,_=w.budgets(w.host_available_bytes(),free)
        packed_dense=16*b*m*n*n
        cube=b*m*n*n
        # The largest packing overlap is the 4-byte cost cube, paired 8-byte
        # directions, 2-byte validity mask and 8-byte float validity result.
        # Reserve 28 bytes per cube cell for that 22-byte overlap, plus the
        # graph/state allowance, Python fixture and runtime.
        one_host=1536*MIB+28*cube+160*b*n*n+192*b*n*m
        # The CUDA transition gathers one workload slice from each dense
        # tensor. A 64-byte-per-slice-cell allowance plus fixed slack is
        # conservative relative to qualified lower-shape allocator traces.
        one_estimate=packed_dense+512*MIB+64*b*n*m
        isolated_limit=min(int(free*args.device_fraction),max(0,free-2560*MIB))
        log("admission", previous_host=old_host,previous_gpu=old_gpu,host_limit=host_lim,
            host_packing_estimate=one_host, policy_fraction=args.device_fraction, absolute_device_margin=2560*MIB,
            conservative_one_copy_estimate=one_estimate,isolated_device_limit=isolated_limit,
            exact_dense_copy_lower_bound=packed_dense, two_copy_lower_bound=2*packed_dense)
        if one_host>host_lim or one_estimate>isolated_limit:
            log("exclusion",reason="memory_admission",phase="single_copy")
        else:
            items=w.panel("azure",a,n,m,b,cohort)
            expected=[reference(x,a,x.get("factors")) for x in items]
            import common
            index=json.loads((w.old.HERE/"final_evaluation/azure-reference-index.json").read_text())
            ref=next(x for x in index if (x["policy"],x["n"],x["m"],x["batch"],x["cohort"])==(a,n,m,b,cohort))
            assert [common.digest(x) for x in expected]==ref["trace_hashes"]
            log("fixtures",input_sha256=w.digest(items),trajectory_sha256=ref["trace_hashes"])
            prepare,run,decode=w.frozen(items,a,"cuda",True,False)
            torch.cuda.reset_peak_memory_stats()
            base=torch.cuda.memory_allocated()
            host=prepare()
            size=w.old.storage_bytes(host)
            log("host_packed",packed_bytes=size)
            new_free=torch.cuda.mem_get_info()[0]
            if new_free < one_estimate + 2560*MIB:
                log("exclusion",reason="memory_admission",phase="single_copy_device_recheck")
                raise SystemExit(0)
            data=w.old.transfer(host,"cuda")
            del host
            start=time.perf_counter_ns()
            final=decode(run(data))
            torch.cuda.synchronize()
            assert final==[x[-1] for x in expected],"Final state mismatch"
            assert run(data,True)==expected,"Trajectory mismatch"
            for _ in range(3):
                run(data)
                torch.cuda.synchronize()
            log("single_copy_exact",incremental_gpu_bytes=torch.cuda.max_memory_allocated()-base,
                state_checks=b*(n+1),elapsed_ns=time.perf_counter_ns()-start)
            # Bound a second transfer using measured reserved peak, one extra
            # packed copy and another 512 MiB for allocator rounding and lag.
            two_estimate=torch.cuda.max_memory_reserved()+size+512*MIB
            log("two_copy_admission",projected_reserved_bytes=two_estimate,budget=isolated_limit)
            if two_estimate>isolated_limit:
                log("exclusion",reason="memory_admission",phase="double_copy")
            else:
                for round_ in range(5):
                    recheck=torch.cuda.mem_get_info()[0]
                    already_reserved=torch.cuda.memory_reserved()
                    if recheck < max(0,two_estimate-already_reserved) + 2560*MIB:
                        log("exclusion",reason="memory_admission",phase="double_copy_device_recheck",round=round_)
                        break
                    baseline=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter_ns()
                    host=prepare()
                    packed=time.perf_counter_ns()
                    fresh=w.old.transfer(host,"cuda")
                    torch.cuda.synchronize()
                    uploaded=time.perf_counter_ns()
                    output=run(fresh)
                    torch.cuda.synchronize()
                    executed=time.perf_counter_ns()
                    final=decode(output)
                    torch.cuda.synchronize()
                    end=time.perf_counter_ns()
                    log("timing",round=round_,end_to_end_ns=end-start,pack_ns=packed-start,
                        transfer_ns=uploaded-packed,prepared_ns=executed-uploaded,readout_ns=end-executed,
                        incremental_gpu_bytes=torch.cuda.max_memory_allocated()-baseline)
                    assert final==[x[-1] for x in expected],"Timed state mismatch"
                    del host,fresh,output
                    start=time.perf_counter_ns()
                    run(data)
                    torch.cuda.synchronize()
                    log("resident_timing",round=round_,resident_ns=time.perf_counter_ns()-start)
    except Exception as error:
        log("failure",category=w.classify(error),error=repr(error))
