"""Preserve original graph outputs while testing first-tick reduction lowering."""
import json
import torch

from benchmark_batched_pilots import direct_step
from direct_fixed import fixed_direct_step

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch._dynamo.config.cache_size_limit=64
opts={"default":{},"no-split":{"split_reductions":False},
      "no-persistent":{"triton.persistent_reductions":False},"fusion1":{"max_fusion_size":1}}

with torch.inference_mode():
    def case(n,m,allowed):
        batch=32
        with torch.device("cuda"):
            balance=torch.full((batch,m,2),16 if allowed else 0,dtype=torch.int32)
            p=torch.zeros(batch,dtype=torch.int64)
            dead=torch.zeros(batch,dtype=torch.bool)
            assignment=torch.full((batch,n),-1,dtype=torch.int64)
            hosts=torch.arange(m)
            bins=torch.arange(8)
            graph=torch.zeros((batch,n),dtype=torch.bool)
            demand=torch.ones((batch,2),dtype=torch.int32)
        return (assignment,balance,p,dead),p,hosts,bins,None,(graph,demand)

    for name in ("default","no-split","no-persistent","fusion1","fixed"):
        orig=direct_step("B","plain")
        step=fixed_direct_step(direct_step,"B","plain") if name=="fixed" else orig
        fn=torch.compile(step,fullgraph=True,dynamic=False,options=opts.get(name,{}))
        for n,m,allowed in ((256,128,True),(256,255,True),(256,256,True),(256,256,False),(256,257,True)):
            inputs=case(n,m,allowed)
            expected=orig(*inputs)
            try:
                got=fn(*inputs)
                print(json.dumps(dict(option=name,n=n,m=m,allowed=allowed,
                    pointer_expected=expected[2].unique().tolist(),pointer_actual=got[2].unique().tolist(),
                    equal=[torch.equal(x,y) for x,y in zip(expected,got)])),flush=True)
            except Exception as error:
                print(json.dumps(dict(option=name,n=n,m=m,allowed=allowed,error=repr(error))),flush=True)
