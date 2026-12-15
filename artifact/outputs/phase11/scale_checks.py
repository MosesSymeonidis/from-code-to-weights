"""Run explicit weighted-bound and float16 precision witnesses."""
import argparse
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def prepare():
    from prepare import case_record, model_matrix, sample
    from experiment import Case
    from bp_wsp.problem import Problem
    from bp_wsp.wsp.interference_verification import weighted

    groups = []
    for n in (5,6,32,33,64):
        seed = 611290+n
        case = sample('4c',n,2,seed,'barrier')
        groups.append(dict(n=n,m=2,items=[case_record(case,seed,'barrier')]))
    n,m = 11,32
    eligible = tuple(tuple(h==(0 if i<5 else 31) if i<10 else h in (0,31)
                           for h in range(m)) for i in range(n))
    base = Problem(((0,0),)*n,((0,0),)*m,eligible,((False,)*n,)*n)

    def cost(i,j,h):
        if max(i,j)!=10:
            return 0
        if h==0 and min(i,j)==0:
            return 1 if i==10 else 7
        if h==31 and min(i,j)==5:
            return 0 if i==10 else 7
        return 7

    tie = Case('4c',weighted(base,cost),tuple(range(n)),8,'packed-host-near-tie')
    groups.append(dict(n=n,m=m,items=[case_record(tie,None,'near-tie')]))
    torch.save(dict(models=[m for m in model_matrix() if m['policy']=='4c'],groups=groups),
               HERE/'scale_scenarios.pt')


def execute(device,output):
    from benchmark import check,make_runner
    data = torch.load(HERE/'scale_scenarios.pt',weights_only=True)
    with output.open('x',buffering=1) as log,torch.inference_mode():
        log.write(json.dumps(dict(event='environment',options=dict(device=device,mode='witness',precision='mixed'),
                                  torch=torch.__version__,cuda=torch.version.cuda))+'\n')
        for group in data['groups']:
            n,m = group['n'],group['m']
            precisions = ('float16','float32','float64') if m==32 else ('float32','float64')
            for model in data['models']:
                if m==2 and model['family']!='synth' and n>32:
                    continue
                for precision in precisions:
                    run,args = make_runner(model,group,1,device,getattr(torch,precision))
                    failure = check(run,args,model,group,1)
                    row = dict(event='gate',policy='4c',model=model['name'],n=n,m=m,batch=1,
                               tested_precision=precision,sha256=model['sha256'],
                               cases=[group['items'][0]['name']],failure=failure)
                    log.write(json.dumps(row)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.prepare:
        prepare()
    else:
        execute(args.device,args.output)
