"""Replay repaired Direct CUDA/CPU against the three archived correctness panels."""
import gzip
import json
from collections import defaultdict
import sys

import revised_worker as w
from direct_fixed import fixed_direct_step

device,backend=sys.argv[1:]
torch=w.torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch._dynamo.config.cache_size_limit=128
torch._dynamo.config.accumulated_cache_size_limit=512
from pathlib import Path
import os
source=Path(os.environ.get("DIRECT_CORRECTNESS_SOURCE",w.old.ROOT/"outputs/correctness_evaluation"))
cache={}
good=failed=checks=0
def log(event,**fields):
    print(json.dumps(dict(event=event,device=device,backend=backend,**fields)),flush=True)

log("session",torch=torch.__version__)
with torch.inference_mode():
    for panel in ("balanced","rectangular","legacy_square"):
        with gzip.open(source/f"numpy_{panel}_raw.jsonl.gz","rt") as source_rows:
            gold={}
            for rec in map(json.loads,source_rows):
                gold.setdefault(rec["id"],rec["gold"])
        groups=defaultdict(list)
        with gzip.open(source/f"{panel}.jsonl.gz","rt") as inputs:
            for x in map(json.loads,inputs):
                a=x["policy"][-1].upper()
                groups[a,len(x["order"]),len(x["capacities"])].append(x)
        for (a,n,m),items in groups.items():
            mode="dense" if a=="C" and device=="cpu" else "dense-gather" if a=="C" else "plain"
            if (a,mode) not in cache:
                step=fixed_direct_step(w.direct_step,a,mode)
                cache[a,mode]=torch.compile(step,fullgraph=True,dynamic=False) if backend=="inductor" else step
            for offset in range(0,len(items),16):
                subset=items[offset:offset+16]
                try:
                    data=w.old.transfer(w.direct_pack(subset,a,mode),device)
                    trace=w.batched.run(data,a,False,cache[a,mode],True,direct=True,direct_constants=int(mode=="dense-gather"))
                    for item,actual in zip(subset,zip(*(w.batch_decode(t) for t in trace)),strict=True):
                        actual=list(actual)
                        expected=gold[item["id"]]
                        exact=w.digest(actual)==w.digest(expected)
                        good+=exact
                        failed+=not exact
                        checks+=len(actual)
                        log("case",panel=panel,scenario_id=item["id"],algorithm=a,n=n,m=m,exact=exact,
                            state_checks=len(actual),actual_sha256=w.digest(actual),expected_sha256=w.digest(expected))
                except Exception as error:
                    failed+=len(subset)
                    log("failure",panel=panel,algorithm=a,n=n,m=m,offset=offset,category=w.classify(error),
                        error=repr(error),cases=len(subset))
log("complete",passed=good,failed=failed,state_checks=checks)
