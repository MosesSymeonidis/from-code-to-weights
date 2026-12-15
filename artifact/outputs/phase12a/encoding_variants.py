"""Raw-only input transforms for frozen Phase 11 register layouts."""
from array import array
from types import SimpleNamespace
from functools import lru_cache
from time import perf_counter_ns as clock
import numpy as np
import torch

from bp_wsp.wsp.encoding import encode as attention_a
from bp_wsp.wsp.capacity import encode_capacity
from bp_wsp.wsp.interference import encode_interference
from bp_wsp.wsp.mlp import encode_mlp
from circuit import encode as phase10_encode
from controlled import encode as phase12_encode

SYNTH = ('graph','demand','eligible','cost','known','activation','prior','address',
         'assignment','balance','dead')
PRUNED = ('graph','prior','address','assignment','balance','dead')
ATTN = ('workloads','edges','hosts','control')
MLP = ('graph','demand','remaining','allowed','costs','penalty','last','pointer',
       'assignment','status','diagnostics')


def problem(item,policy):
    return SimpleNamespace(demands=item['demand'],capacities=item['capacities'],
                           eligible=item['eligible'],conflicts=item['graph'],energy=(),latency=(),
                           interference={(i,j,h):SimpleNamespace(value=v) for i,j,h,v in item['costs']}
                           if policy=='4c' else None)


def legacy(record,item,cache=False):
    family,policy = record['family'],record['policy']
    n,m = len(item['order']),len(item['capacities'])
    if record['arch']=='pruned':
        return dict(zip(PRUNED,(np.array(item['graph'],np.float32),np.tril(np.ones((m,m),np.float32),-1),
                                np.eye(n,dtype=np.float32),np.zeros((n,m),np.float32),
                                np.array(item['capacities'],np.float32),np.zeros(1,np.float32))))
    if family=='synth' and policy=='4c':
        if cache:
            # Same scalar COO scatter and state construction as Phase 12.
            _,_,prior,address = cached_structures(n,m)
            cost = array('f',[0])*(2*m*n*n)
            known = array('f',[0])*len(cost)
            for i,j,h,v in item['costs']:
                first = 2*((h*n+i)*n+j)
                second = 2*((h*n+j)*n+i)+1
                cost[first] = cost[second] = v
                known[first] = known[second] = 1
            def flat(key,shape):
                return np.frombuffer(array('f',(v for row in item[key] for v in row)),np.float32).reshape(shape)
            return dict(zip(SYNTH,(flat('graph',(n,n)),flat('demand',(n,2)),flat('eligible',(n,m)),
                      np.frombuffer(cost,np.float32).reshape(m,n,n,2),
                      np.frombuffer(known,np.float32).reshape(m,n,n,2),np.asarray(item['penalty'],np.float32),
                      prior,address,np.zeros((n,m),np.float32),flat('capacities',(m,2)),np.zeros(1,np.float32))))
        x,s = phase12_encode(item)
        return {k:np.frombuffer(a,np.float32).reshape(shape) for k,(a,shape) in zip(SYNTH,x+s)}
    p = problem(item,policy)
    if family=='synth':
        x,s = phase10_encode(SimpleNamespace(problem=p,policy=policy,penalty=item['penalty']))
        return {**vars(x),'address':np.eye(n,dtype=np.float32),**vars(s)}
    if family=='mlp':
        return vars(encode_mlp(p,item['order'],item['penalty'],policy,np.float32))
    if policy=='4a':
        return vars(attention_a(item['graph'],m,item['order']))
    if policy=='4b':
        return vars(encode_capacity(p,item['order'],np.float32))
    return vars(encode_interference(p,item['order'],item['penalty'],np.float32))


def structures(n,m):
    return (np.arange(1,n+1),np.arange(1,m+1),np.tril(np.ones((m,m),np.float32),-1),
            np.eye(n,dtype=np.float32))


cached_structures = lru_cache(maxsize=32)(structures)


def vectorized(record,items,cache=False,gpu_scatter=False,buffers=None):
    family,policy = record['family'],record['policy']
    b,n,m = len(items),len(items[0]['order']),len(items[0]['capacities'])
    wi,hi,prior,address = (cached_structures if cache else structures)(n,m)
    row = np.arange(b)[:,None]
    rank = np.asarray([i['order'] for i in items]).argsort(axis=1)
    order = rank.argsort(axis=1)
    graph,demand,eligible,capacity,activation = (
        np.asarray([i[k] for i in items],dtype=np.float32)
        for k in ('graph','demand','eligible','capacities','penalty'))
    coords = None
    if policy=='4c':
        # Each case arrives with raw COO observations. This packs values only.
        parts = [np.asarray(i['costs'],dtype=np.int32).reshape(-1,4) for i in items]
        bid = np.repeat(np.arange(b,dtype=np.int32),[len(x) for x in parts])
        coords = (bid,*np.concatenate(parts).T)

    def zeros(key,shape):
        shape = (b,*shape)
        if buffers is None:
            return np.zeros(shape,np.float32)
        key = (key,shape)
        if key not in buffers:
            buffers[key] = np.empty(shape,np.float32)
        buffers[key].fill(0)
        return buffers[key]

    if record['arch']=='pruned':
        return dict(zip(PRUNED,(graph,np.broadcast_to(prior,(b,m,m)),np.broadcast_to(address,(b,n,n)),
                                zeros('assignment',(n,m)),capacity,zeros('dead',(1,))))),None
    if family=='synth':
        if gpu_scatter and coords is not None:
            # These registers are allocated and populated on device after raw coordinate upload.
            cost = known = None
        else:
            cost = zeros('cost',(m,n,n,2))
            known = zeros('known',(m,n,n,2))
            if coords is None:
                known.fill(1)
            else:
                bid,i,j,h,v = coords
                cost[bid,h,i,j,0] = cost[bid,h,j,i,1] = v
                known[bid,h,i,j,0] = known[bid,h,j,i,1] = 1
            coords = None
        return dict(zip(SYNTH,(graph,demand,eligible,cost,known,activation,
                               np.broadcast_to(prior,(b,m,m)),np.broadcast_to(address,(b,n,n)),
                               zeros('assignment',(n,m)),capacity,zeros('dead',(1,))))),coords
    if family=='attention':
        w = zeros('workloads',(n,10))
        h = zeros('hosts',(m,10))
        e = zeros('edges',(n*n,10))
        c = zeros('control',(1,10))
        w[:,:,0],w[:,:,1],w[:,:,2] = wi,wi**2,rank+1
        h[:,:,0],h[:,:,1] = hi,hi**2
        e[:,:,0],e[:,:,1],e[:,:,2] = np.repeat(rank+1,n,axis=1),np.tile(wi,n),graph.reshape(b,-1)
        c[:,0,:2] = (1,n)
        if policy!='4a':
            w[:,:,5:7],w[:,:,7],h[:,:,2:4] = demand,(rank+1)**2,capacity
        fields = dict(zip(ATTN,(w,e,h,c)))
        if coords is not None:
            h[:,:,4] = activation[:,None]
            a = zeros('costs',(m,n*n,4))
            bid,i,j,host,v = coords
            a[bid,host,i*n+j,0] = a[bid,host,j*n+i,1] = v
            a[bid,host,i*n+j,2] = a[bid,host,j*n+i,3] = 1
            l = zeros('eligibility',(m,n,3))
            l[:,:,:,0],l[:,:,:,1],l[:,:,:,2] = (rank+1)[:,None,:],((rank+1)**2)[:,None,:],eligible.transpose(0,2,1)
            fields.update(costs=a,eligibility=l)
        return fields,None
    g,dem,rem,allow = (zeros(k,s) for k,s in zip(MLP,((32,32),(32,2),(32,2),(32,32))))
    g[:,:n,:n] = graph[row[:,:,None],order[:,:,None],order[:,None,:]]
    dem[:,:n],rem[:,:m],allow[:,:n,:m] = demand[row,order],capacity,eligible[row,order]
    costs = zeros('costs',(32,32,32,4) if policy=='4c' else (0,))
    if coords is not None:
        bid,i,j,h,v = coords
        i,j = rank[bid,i],rank[bid,j]
        costs[bid,i,j,h,0] = costs[bid,j,i,h,1] = v
        costs[bid,i,j,h,2] = costs[bid,j,i,h,3] = 1
    last,pointer,assignment,status,diagnostics = (zeros(k,s) for k,s in
        zip(MLP[6:],((32,),(33,),(32,32),(3,),(32,5))))
    last[:,n-1],pointer[:,0],status[:,0] = 1,1,1
    return dict(zip(MLP,(g,dem,rem,allow,costs,activation,last,pointer,assignment,status,diagnostics))),None


class Adapter:
    def __init__(self,record,flags=(),device='cuda'):
        self.record = record
        self.flags = set(flags)
        self.device = device
        self.reuse = {} if 2 in self.flags else None
        self.device_buffers = {}
        self.slabs = {}
        self.host_buffers = {}

    def sync(self):
        if self.device=='cuda':
            torch.cuda.synchronize()

    def __call__(self,items):
        begin = clock()
        coords = None
        if 4 in self.flags or 7 in self.flags:
            fields,coords = vectorized(self.record,items,5 in self.flags,7 in self.flags,self.reuse)
            columns = None
        else:
            if 1 in self.flags:
                # Per-instance vectorization, separate from whole-batch construction.
                columns = [{k:a[0] for k,a in vectorized(self.record,[i],5 in self.flags)[0].items()}
                           for i in items]
            else:
                columns = [legacy(self.record,i,5 in self.flags) for i in items]
            fields = None
        encoded = clock()
        if fields is None:
            keys = tuple(columns[0])
            if 3 in self.flags or self.reuse is not None:
                fields = {}
                for k in keys:
                    parts = [x[k] for x in columns]
                    if self.reuse is None:
                        fields[k] = np.stack(parts,dtype=np.float32)
                    else:
                        identity = k,(len(parts),*parts[0].shape)
                        if identity not in self.host_buffers:
                            self.host_buffers[identity] = np.empty(identity[1],np.float32)
                        fields[k] = np.stack(parts,out=self.host_buffers[identity],casting='unsafe')
            elif self.record['family']=='synth' and self.record['policy']=='4c':
                tensors = {k:torch.stack([torch.from_numpy(np.require(x[k],requirements=['W'])) for x in columns]) for k in keys}
            else:
                tensors = {k:torch.stack([torch.tensor(np.array(x[k],copy=True),dtype=torch.float32)
                                          for x in columns]) for k in keys}
        else:
            keys = tuple(fields)
        if fields is not None:
            tensors = {k:torch.from_numpy(np.require(x,dtype=np.float32,requirements=['C','W']))
                       for k,x in fields.items() if x is not None}
        pin = 6 in self.flags and self.device=='cuda'
        if pin:
            size = sum(x.numel() for x in tensors.values())
            if size not in self.slabs:
                self.slabs[size] = torch.empty(size,pin_memory=True)
            slab = self.slabs[size]
            offset = 0
            for x in tensors.values():
                slab[offset:offset+x.numel()].copy_(x.reshape(-1))
                offset += x.numel()
        order = torch.tensor([(*i['order'],i['order'][-1]) for i in items])
        packed = clock()

        def transfer(key,t):
            if self.reuse is None:
                return t.to(self.device)
            identity = key,t.shape,t.dtype
            if identity not in self.device_buffers:
                self.device_buffers[identity] = torch.empty_like(t,device=self.device)
            return self.device_buffers[identity].copy_(t,non_blocking=pin)

        if pin:
            device_slab = transfer('slab',slab) if self.reuse is not None else slab.to(self.device,non_blocking=True)
            offset = 0
            for name,x in tensors.items():
                tensors[name] = device_slab[offset:offset+x.numel()].view(x.shape)
                offset += x.numel()
        else:
            tensors = {k:transfer(k,x) for k,x in tensors.items()}
        order = transfer('order',order)
        if coords is not None:
            bid,i,j,h,v = torch.as_tensor(np.stack(coords),device=self.device,dtype=torch.long)
            n,m = tensors['graph'].shape[1],tensors['eligible'].shape[2]
            shape = len(items),m,n,n,2
            cost = torch.zeros(shape,device=self.device)
            known = torch.zeros_like(cost)
            cost[bid,h,i,j,0] = cost[bid,h,j,i,1] = v.float()
            known[bid,h,i,j,0] = known[bid,h,j,i,1] = 1
            tensors.update(cost=cost,known=known)
        self.sync()
        return (tuple(tensors[k] for k in keys),order,keys),dict(
            encoding_ns=encoded-begin,packing_ns=packed-encoded,upload_ns=clock()-packed)


VARIANTS = {'original':(),**{f'O{i}':(i,) for i in range(1,8)},
            **{f'cum{i}':tuple(range(1,i+1)) for i in range(1,8)},
            'optimized':(1,3,4,5)}
