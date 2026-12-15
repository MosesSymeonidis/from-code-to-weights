"""Isolate the first Direct tick's selection, commit and termination operators."""
import json
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def nodes(assignment, graph, hosts, index, dead, scores):
    members = assignment[:, :, None] == hosts
    allowed = ~(members & graph[:, :, None]).any(1)
    masked = torch.where(allowed, scores, torch.iinfo(torch.int64).max)
    choice = masked.argmin(-1)
    hit = (hosts == choice[:, None]) & allowed & ~dead[:, None]
    committed = assignment.scatter(1, index[:, None], (hit * (hosts + 1)).sum(-1, keepdim=True) - 1)
    return allowed, masked, choice, hit, committed, dead | ~allowed.any(-1), hit.any(-1), hit.any(-1) + torch.zeros_like(index), (committed.gather(1,index[:,None])[:,0]>=0) + torch.zeros_like(index)

def summary(values):
    return [{"dtype":str(t.dtype), "shape":list(t.shape),
             "range":[t.min().item(),t.max().item()], "lane0_first":t[0].flatten()[:8].tolist()}
            for t in values]

with torch.inference_mode():
    for m in (128,255,256,257,512):
        shape=(32,256)
        device="cuda"
        hosts=torch.arange(m,device=device)
        args=(torch.full(shape,-1,device=device),torch.zeros(shape,dtype=torch.bool,device=device),hosts,
              torch.zeros(32,dtype=torch.long,device=device),torch.zeros(32,dtype=torch.bool,device=device),hosts)
        for option in ("eager","default","no_split","no_persistent"):
            options={"split_reductions": False} if option=="no_split" else (
                {"triton.persistent_reductions": False} if option=="no_persistent" else {})
            fn=nodes if option=="eager" else torch.compile(nodes,fullgraph=True,dynamic=False,options=options)
            try:
                print(json.dumps(dict(hosts=m,option=option,outputs=summary(fn(*args)))),flush=True)
            except Exception as error:
                print(json.dumps(dict(hosts=m,option=option,error=repr(error))),flush=True)
