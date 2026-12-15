# Standalone fixed-shape recurrent transition replay.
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
