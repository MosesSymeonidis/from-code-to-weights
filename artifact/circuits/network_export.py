"""Derived operator-level exports from frozen tensor implementations.
No training, synthesis, timing, or modifications of original circuit sources.
"""
import argparse, json, hashlib, subprocess, sys
from pathlib import Path
from dataclasses import make_dataclass
import shutil
import numpy as np
import torch
from torch.fx.experimental.proxy_tensor import make_fx

ROOT = Path(__file__).resolve().parents[1]
def read(p): return json.loads(p.read_text())
def dump(p,v): p.write_text(json.dumps(v,indent=2,default=str)+"\n")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def normalize(x): return json.loads(json.dumps(x))
def flatten(value,prefix=""):
    if isinstance(value,dict):
        for k,v in value.items(): yield from flatten(v, prefix+"/"+k if prefix else k)
    else:
        a=np.asarray(value)
        if a.dtype.kind in "biuf": yield prefix,a
        elif isinstance(value,list):
            for i,v in enumerate(value): yield from flatten(v,prefix+"/"+str(i))
def describe(t):
    return {"shape":list(t.shape),"dtype":str(t.dtype)} if isinstance(t,torch.Tensor) else str(t)
def tensor_dict(args,names):
    return {k:v.detach().cpu().numpy() for k,v in zip(names,args,strict=True)}

def standard(entry,item):
    sys.path[:0]=[str(ROOT/"outputs/phase11"),str(ROOT/"outputs/phase13")]
    import prepare, benchmark, equations
    from numpy_check import case
    record=read(ROOT/entry["record_file"])[entry["record_index"]]
    model=benchmark.load_model(record,"cpu",torch.float32)
    data=prepare.case_record(case(item),0,"archived fixture")
    family=record["family"]
    if family=="synth":
        x,s=data["synth"]
        keys=list(x) if record["arch"]!="pruned" else ["graph","prior","address"]
        statekeys=list(s)
        xt,st=make_dataclass("Static",keys),make_dataclass("Recurrent",statekeys)
        step=equations.pruned if record["arch"]=="pruned" else equations.step
        def forward(*args):
            result=step(model,xt(*args[:len(keys)]),st(*args[len(keys):-1]),args[-1])
            return result.assignment,result.balance,result.dead
        static=tuple(x[k] for k in keys)
        state=tuple(s[k] for k in statekeys)
        ticks=[(torch.tensor([i],dtype=torch.int64),) for i in [*item["order"],item["order"][-1]]]
        def inputs(s,t): return (*static,*s,*t)
        names=["static_"+k for k in keys]+["state_"+k for k in statekeys]+["clock_workload"]
        def decode(s): return benchmark.decode(dict(zip(statekeys,s)),record,item,len(item["capacities"]))
        indices=list(range(len(keys),len(keys)+len(statekeys)))
    else:
        s=data[family]
        statekeys=list(s)
        st=make_dataclass("Recurrent",statekeys)
        def forward(*args):
            result=model.forward(st(*args))
            return (*result,args[4],args[5]) if family=="attention" and record["policy"]=="4c" else result
        state=tuple(s.values())
        ticks=[() for _ in range(len(item["order"])+1)]
        def inputs(s,t): return s
        names=["state_"+k for k in statekeys]
        def decode(s): return benchmark.decode(dict(zip(statekeys,s)),record,item,len(item["capacities"]))
        indices=list(range(len(statekeys)))
    return forward,state,ticks,inputs,names,statekeys,indices,decode,record["weights"]

def opt(entry,item,variant):
    sys.path.insert(0,str(ROOT/"representation_aware_synthesis"))
    import batched_pilots as b
    from pilot_backend import decode as dec
    from check_batched_pilots import banks
    from evaluate_pilots import reference
    a=entry["algorithm"]
    if variant=="arbitrary" and "factors" in item:
        item=dict(item)
        tx,rx=item.pop("factors")
        item["costs"]=[[i,j,h,(tx[i][h]+rx[j][h])%8] for i in range(len(tx)) for j in range(len(tx)) for h in range(len(tx[i]))]
    structured="factors" in item
    key=a+"-S3-Opt"
    assert normalize(reference(item,a,item.get("factors")))==read(ROOT/"circuits/expected-trajectories.json")[key]
    bank,patch=banks(a)
    data=b.pack([item],a,structured)
    balance,clocks,*packed=data
    n,batch=clocks.shape
    m=balance.shape[1]
    hosts,bins=torch.arange(m),torch.arange(8)
    aux=(torch.zeros((batch,n+1,m),dtype=torch.int32),) if a=="A" else (torch.zeros((batch,n,m),dtype=torch.bool),) if a=="B" else (torch.zeros((batch,m,8),dtype=torch.int32),torch.zeros((batch,m,8),dtype=torch.int32)) if structured else ()
    state=(torch.full((batch,n),-1,dtype=torch.int64),balance,torch.zeros(batch,dtype=torch.int64),torch.zeros(batch,dtype=torch.bool),*aux)
    statekeys=["assignment","balance","pointer","dead"]+(["blocked"] if a in "AB" else ["tx_hist","rx_hist"] if structured else [])
    penalty=packed.pop(2) if a=="C" else None
    tickkeys=["edges"] if a=="A" else ["graph","demand"] if a=="B" else ["graph","demand","eligible","tx","rx"] if structured else ["graph","demand","eligible","observations"]
    step=b.transition(a,structured,bank,patch,integer_commit=True)
    k=len(state)
    constants=(hosts,bins) if penalty is None else (hosts,bins,penalty)
    def forward(*args):
        return step(args[:k],args[k],args[k+1],args[k+2],args[k+3] if penalty is not None else None,args[k+1+len(constants):])
    ticks=list(zip(clocks.unbind(0),*(t.unbind(0) for t in packed)))
    def inputs(s,t): return (*s,t[0],*constants,*t[1:])
    names=["state_"+v for v in statekeys]+["clock_workload","static_hosts","static_bins"]+(["static_penalty"] if penalty is not None else [])+["tick_"+v for v in tickkeys]
    def decode(s): return dec(tuple(t[0] for t in s[:4]))
    return forward,state,ticks,inputs,names,statekeys,list(range(k)),decode,{"bank":bank,"rival_delta_multiplier":patch}

def export_one(circuit_id,out,variant=None):
    entry=read(ROOT/"circuits/registry.json")[circuit_id]
    for key in ("implementation","record"):
        path=entry[key] if key=="implementation" else entry["record_file"]
        assert sha(ROOT/path)==entry[key+"_sha256"],path
    item=read(ROOT/entry["example"])
    expected=read(ROOT/"circuits/expected-trajectories.json")[circuit_id]
    isopt=entry["method"]=="S3-Opt"
    forward,state,ticks,inputs,names,statekeys,indices,decode,bank=(opt(entry,item,variant) if isopt else standard(entry,item))
    out.mkdir(parents=True,exist_ok=False)
    initial=tuple(t.clone() for t in state)
    args=inputs(initial,ticks[0])
    with torch.no_grad():
        gm=make_fx(forward)(*args)
        ep=torch.export.export(gm,tuple(t.clone() for t in args),strict=False)
        torch.export.save(ep,out/"transition.pt2")
        program=torch.export.load(out/"transition.pt2").module()
        state=initial
        trace=[]; rawchecks=0
        for t in ticks:
            aa=inputs(state,t)
            observed=tuple(program(*(v.clone() for v in aa)))
            original=tuple(forward(*(v.clone() for v in aa)))
            assert len(observed)==len(original)==len(statekeys)
            for x,y in zip(observed,original):
                assert torch.equal(x,y),(circuit_id,variant,"tensor mismatch")
                rawchecks+=1
            state=observed
            trace.append(decode(state))
        if isopt: trace.append(trace[-1])
        assert normalize(trace)==expected,(circuit_id,variant,"trajectory mismatch",trace,expected)
    # Store every static/tick tensor, initial recurrent state, and archived decoded output.
    arrays={}
    for i,t in enumerate(ticks):
        arrays.update({"tick%03d__%s"%(i,n):a for n,a in tensor_dict(inputs(initial,t),names).items()})
    np.savez_compressed(out/"fixture_inputs.npz",**arrays)
    named_bank=dict(flatten(bank))
    np.savez_compressed(out/"weights.npz",**named_bank)
    lifted={k:v.detach().cpu().numpy() for k,v in {**ep.state_dict,**ep.constants}.items() if isinstance(v,torch.Tensor)}
    np.savez_compressed(out/"graph_constants.npz",**lifted)
    dump(out/"graph_constants.json", {k:{"shape":list(v.shape),"dtype":str(v.dtype),
         "matching_bank_entries":[n for n,b in named_bank.items() if b.shape==v.shape and np.array_equal(b.astype(v.dtype),v)]}
         for k,v in lifted.items()})
    dump(out/"coefficient_bank.json",bank)
    dump(out/"expected_trajectory.json",expected)
    # Export final executable graph, including lifted constants and operator arguments.
    graph=ep.graph_module.graph
    nodes=[]
    def arg(v):
        if isinstance(v,torch.fx.Node): return {"node":v.name}
        if isinstance(v,(tuple,list)): return [arg(x) for x in v]
        if isinstance(v,dict): return {str(k):arg(x) for k,x in v.items()}
        if isinstance(v,(str,int,float,bool,type(None))): return v
        return str(v)
    sig=ep.graph_signature
    signature=[{"kind":str(x.kind),"name":x.arg.name,"target":x.target} for x in sig.input_specs]
    for n in graph.nodes:
        nodes.append({"id":n.name,"kind":n.op,"operator":str(n.target),"args":arg(n.args),"kwargs":arg(n.kwargs),
                      "value":describe(n.meta.get("val")),"inputs":[x.name for x in n.all_input_nodes]})
    dump(out/"computational_graph.json",{"id":circuit_id,"variant":variant,"scope":"single recurrent transition, fixed fixture shapes",
        "inputs":[{"name":n,**describe(t)} for n,t in zip(names,args)],"state_outputs":statekeys,
        "feedback":[{"output":k,"input":names[i]} for k,i in zip(statekeys,indices)],
        "graph_signature":signature,"nodes":nodes})
    # DOT includes all edges plus explicit recurrence connections, without collapsing tensor operators.
    q=lambda x:json.dumps(str(x))
    user_placeholders=[x.arg.name for x in sig.input_specs if str(x.kind).endswith("USER_INPUT")]
    outputs=next(n for n in graph.nodes if n.op=="output")
    outnodes=list(outputs.args[0])
    assert len(outnodes)==len(statekeys), "Unexpected extra graph outputs"
    lines=['digraph circuit {','rankdir=TB; graph [bgcolor="white", nodesep=.12, ranksep=.24];',
           'node [shape=box, style="rounded,filled", fillcolor="#f5f5f5", fontname="Helvetica", fontsize=9];',
           'edge [color="#666666", arrowsize=.5];']
    usermap=dict(zip(user_placeholders,names))
    constmap={x.arg.name:x.target for x in sig.input_specs if x.target is not None}
    for n in nodes:
        if n["kind"]=="output": continue
        name=n["id"]
        label=usermap.get(name, str(constmap.get(name,n["operator"])).replace("aten.",""))
        if isinstance(n["value"],dict): label+="\n"+str(n["value"]["shape"])+" "+n["value"]["dtype"].replace("torch.","")
        fill="#dedede" if name in constmap else "#cfe5f5" if name in usermap else "#f5f5f5"
        lines.append(f'{q(name)} [label={q(label)},fillcolor={q(fill)}];')
        for src in n["inputs"]: lines.append(f'{q(src)} -> {q(name)};')
    for j,(k,i) in enumerate(zip(statekeys,indices)):
        label="next_"+k
        lines.append(f'{q(label)} [label={q(label)},fillcolor="#d6ead6"];')
        lines.append(f'{q(outnodes[j].name)} -> {q(label)};')
        lines.append(f'{q(label)} -> {q(user_placeholders[i])} [style=dashed,color="#777777",constraint=false];')
    lines.append("}")
    (out/"computational_graph.dot").write_text("\n".join(lines)+"\n")
    # Render layout separately; keep DOT even if Graphviz is not installed.
    if shutil.which("dot"):
        try: subprocess.run(["dot","-Tsvg",str(out/"computational_graph.dot"),"-o",str(out/"computational_graph.svg")],check=True,timeout=25)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError): pass
    (out/"transition_graph.py").write_text("# Generated PyTorch FX forward graph; see transition.pt2 for executable constants.\n"+ep.graph_module.code)
    meta={"id":circuit_id,"variant":variant,"torch":torch.__version__,"input_names":names,"state_outputs":statekeys,"feedback_input_indices":indices,
          "ticks":len(ticks),"terminal_observation_duplicated":isopt,"states_exact":len(trace),"raw_tensor_checks":rawchecks,"nodes":len(nodes),
          "fixture_workloads":len(item["order"]),"fixture_hosts":len(item["capacities"]),
          "note":"Derived fixed-shape one-tick graph; original sources remain authoritative. Arbitrary C uses explicit directional observations materialized from the archived structured factors; this is a fixture check, not a new experiment."}
    dump(out/"verification.json",meta)
    # Include independently runnable graph driver, comparing full raw trajectory to saved outputs.
    # Record raw states using loaded graph; separate from archived decoded correctness checked above.
    state=initial
    raw={}
    with torch.no_grad():
        for j,t in enumerate(ticks):
            state=tuple(program(*(v.clone() for v in inputs(state,t))))
            raw.update({"tick%03d__%s"%(j,k):v.detach().cpu().numpy() for k,v in zip(statekeys,state)})
    np.savez_compressed(out/"expected_state_tensors.npz",**raw)
    (out/"model.py").write_text(DRIVER)
    (out/"requirements.txt").write_text("numpy>=1.26,<3\\ntorch=="+torch.__version__.split("+")[0]+"\\n")
    (out/"specification.md").write_text(f"""# {circuit_id} — {variant or 'default'} operator graph

This is a fixed-shape executable export of one recurrent transition of the archived PyTorch implementation.
The graph is not a new neural circuit or a conventional trained neural network.
See `computational_graph.json` for exact ATen operator arguments, tensor shapes, connections and feedback;
the SVG visualizes the same graph with dashed feedback edges. The outer clock iterates the transition.
Input packing and output decoding remain outside the exported graph.

`transition.pt2` contains the executable graph and embedded constants. `weights.npz` and
`coefficient_bank.json` preserve the archived coefficient bank for inspection; `graph_constants.npz` contains the exact lifted tensor constants used by the executable graph. `graph_constants.json` lists possible matching named bank entries (identical values can be ambiguous); scalar literals are in the operator arguments. Editing the coefficient files alone does not
change the embedded graph. To change weights or shapes, use the original implementation and re-export.
The source registry and original coefficient files remain authoritative.

Fixture dimensions: {meta['fixture_workloads']} workloads x {meta['fixture_hosts']} hosts.
The export was generated with PyTorch {torch.__version__}; use the same release to load the PT2 file.
The archived experiment used a different runtime; this is a derived CPU export, not a repeat of GPU measurements.
The complete decoded trajectory matched the archived expected states ({len(trace)}).
The saved graph also matched {rawchecks} raw recurrent tensors against the source transition.
For C-S3-Opt arbitrary mode the archived structured factors are materialized as directional costs and checked
against the same reference trajectory.

Run `python model.py` to replay the graph and check each raw recurrent state tensor.
""")
    dump(out/"source_provenance.json",{"registry":entry,"derived_source_files":
         {str(p.relative_to(ROOT)):sha(p) for p in ([ROOT/"outputs/phase11/equations.py",ROOT/"outputs/phase11/tensor_ops.py",ROOT/"outputs/phase11/prepare.py",ROOT/"outputs/phase11/benchmark.py"] if not isopt else [ROOT/"representation_aware_synthesis/batched_pilots.py",ROOT/"representation_aware_synthesis/pilot_backend.py",ROOT/"representation_aware_synthesis/codex_pilots/C/refinement_patch.json"])}})
    return meta

DRIVER = """# Standalone fixed-shape recurrent transition replay.
from pathlib import Path
import json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
def load_model():
    return torch.export.load(ROOT/'transition.pt2').module()
def verify():
    meta=json.loads((ROOT/'verification.json').read_text())
    model=load_model()
    data=np.load(ROOT/'fixture_inputs.npz',allow_pickle=False)
    expected=np.load(ROOT/'expected_state_tensors.npz',allow_pickle=False)
    state=None
    checks=0
    with torch.no_grad():
        for tick in range(meta['ticks']):
            args=[torch.from_numpy(data['tick%03d__%s'%(tick,key)].copy()) for key in meta['input_names']]
            if state is not None:
                for i,value in zip(meta['feedback_input_indices'],state):
                    args[i]=value.clone()
            state=tuple(model(*args))
            for key,value in zip(meta['state_outputs'],state):
                assert torch.equal(value,torch.from_numpy(expected['tick%03d__%s'%(tick,key)].copy())),(tick,key)
                checks+=1
    print(json.dumps({'id':meta['id'],'variant':meta['variant'],'exact_tensor_checks':checks}))
if __name__=='__main__': verify()
"""
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    p.add_argument("destination",type=Path)
    p.add_argument("--variant",choices=["structured","arbitrary"])
    args=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(export_one(args.id,args.destination,args.variant)))
