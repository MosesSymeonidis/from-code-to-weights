from tensor_ops import *

class Conflict:
    def eligibility(self,w,h,c,blocked):
        return blocked,None

    def debit(self,h,choice,advance,demand):
        return h

    def select(self,s,blocked,assignment):
        blocked,demand=self.eligibility(s.workloads,s.hosts,s.control,blocked)
        choice=self.choice(s.control,np.column_stack((s.hosts[:,:2],blocked)))
        return choice,demand,s.hosts

    def forward(self,s):
        w,e,h,c=s.workloads,s.edges,s.hosts,s.control
        pointer=self.clock(e,c)
        assignment=self.peer(e,w)
        edge_input=np.column_stack((e[:,0],e[:,2],pointer,assignment))
        distance=np.maximum(affine(edge_input,self.edge_distance),0)
        hit=np.maximum(affine(np.column_stack((distance,e[:,2])),self.edge_hit),0)
        match=self.blocker(h,np.column_stack((assignment,hit)))
        distance=np.maximum(affine(np.column_stack((h[:,0],match[:,0])),self.host_distance),0)
        blocked=np.maximum(affine(np.column_stack((distance,match[:,1])),self.host_hit),0)
        choice,demand,h=self.select(s,blocked,assignment)
        control_input=np.column_stack((c[:,:3],choice))
        flags=np.maximum(affine(control_input,self.control_hidden),0)
        dead=np.maximum(affine(np.column_stack((c[:,2],choice[:,2])),self.dead),0)
        broadcast=self.commit(w,np.column_stack((c[:,0],flags[:,0],choice[:,:2])))
        distance=np.maximum(affine(np.column_stack((w[:,2],broadcast[:,0])),self.work_distance),0)
        write=np.maximum(affine(np.column_stack((distance,broadcast[:,1])),self.write),0)
        gated=np.maximum(affine(np.column_stack((write,broadcast[:,2:],w[:,3:5])),self.gate),0)
        new_w=w.clone()
        new_w[:,3:5]+=affine(gated,self.delta)
        new_c=c.clone()
        new_c[:,:3]+=affine(np.column_stack((flags[:,0],dead,flags[:,1])),self.control_delta)
        return new_w,e,self.debit(h,choice,flags[:,0],demand),new_c


class Capacity(Conflict):
    def resource_block(self,remaining,demand,blocked):
        gaps=relu(np.column_stack((remaining,np.broadcast_to(demand,remaining.shape))),self.compare)
        count=relu(np.column_stack((gaps,blocked)),self.rejection)
        return affine(count,self.collapse)

    def eligibility(self,w,h,c,blocked):
        demand=self.read_demand(c,w)
        return self.resource_block(h[:,2:4],demand,blocked).ravel(),demand

    def debit(self,h,choice,advance,demand):
        host_shape=h[:,0].shape
        distance=relu(np.column_stack((h[:,0],np.broadcast_to(choice[0,0],host_shape))),self.host_equal)
        write=relu(np.column_stack((distance,np.broadcast_to(advance,host_shape))),self.host_write)
        amount=relu(np.column_stack((write,np.broadcast_to(demand,(len(h),2)))),self.amount)
        updated=h.clone()
        updated[:,2:4]-=amount
        return updated


class Weighted(Capacity):
    def choose(self,control,hosts,blocked,score):
        return self.cost_choice(control,np.column_stack((hosts[:,:2],blocked,score)))

    def select(self,s,blocked,assignment):
        w,e,h,c=s.workloads,s.edges,s.hosts,s.control
        blocked,demand=super().eligibility(w,h,c,blocked)
        m,edges=s.costs.shape[:2]
        # Broadcast by static token axes. No feasibility information enters routing.
        shape=(m,edges)
        geometry=np.stack(tuple(np.broadcast_to(x,shape) for x in
                       (e[:,0],c[0,0],assignment[:,0],h[:,0:1])),axis=-1)
        membership=relu(relu(geometry,self.member_distance),self.member)
        values=relu(np.concatenate((membership,s.costs),axis=-1),self.contributions)
        # Per-host unnormalized attention: all edge keys and host queries equal one.
        queries=affine(h,self.sum_query)[:,None,:]
        keys=affine(values,self.sum_key)
        aggregate=((queries@keys.swapaxes(-1,-2))@affine(values,self.sum_value))[:,0,:]
        inactive=relu(aggregate[:,4:5],self.inactive)
        activation=relu(np.column_stack((inactive,h[:,4])),self.activation)
        score=affine(np.column_stack((aggregate[:,:2],activation)),self.total_score)
        eligible=np.concatenate([self.read_eligible(c,bank) for bank in s.eligibility])
        reject=relu(np.column_stack((blocked,aggregate[:,2:4],eligible)),self.reject)
        rejected=affine(reject,self.reject_bit)
        choice=self.choose(c,h,rejected,score)
        diagnostic=h.clone()
        diagnostic[:,5:10]=np.column_stack((aggregate[:,:2],aggregate[:,2]+aggregate[:,3],score,rejected))
        return choice,demand,diagnostic


class MLP:
    def gate(self,x,bit,name):
        # Factorized evaluation of the same affine row without stacking operands.
        weights=self.gates[name][:,0]
        return relu(x*weights[0]+bit*weights[1]+weights[2])

    def positive(self,x):
        # Exact integer R(x)-R(x-1). Keep operation ordering explicit.
        w=self.step_features
        y=self.step_output[:,0]
        return relu(x*w[0,0]+w[1,0])*y[0]+relu(x*w[0,1]+w[1,1])*y[1]+y[2]

    def reduce(self,x,axis):
        # Static transpose plus one affine sum over all 32 entries.
        return np.moveaxis(x,axis,-1)@self.ones

    def winner(self,score,legal):
        _,one=self.constants
        # Each candidate h (row) checks each rival k (column). The static
        # earlier-index bit makes a tied earlier rival strictly preferable.
        beats=self.positive(score[:,None]-score[None,:]+self.tie)
        better=self.gate(beats,legal[None,:],'bit')
        return self.gate(relu(one-self.reduce(better,1)),legal,'bit')

    def forward(self,s):
        zero,one=self.constants
        running=s.status[0]
        current=self.gate(s.pointer[:-1],running,'bit')
        current_conflicts=self.reduce(self.gate(s.graph,current[:,None],'bit'),0)
        blocked=self.positive(self.reduce(self.gate(s.assignment,current_conflicts[:,None],'bit'),0))
        legal_static=self.reduce(self.gate(s.allowed,current[:,None],'bit'),0)
        rejection=blocked
        if self.arch!='4a':
            demand=self.reduce(self.gate(s.demand,current[:,None],'resource'),0)
            shortage=self.positive(demand-s.remaining)
            rejection=rejection+shortage[:,0]+shortage[:,1]
        forward=reverse=missing=score=zero.expand(BOUND)
        if self.arch=='4c':
            active=s.assignment
            # Static wiring broadcasts the pointer over victim rows and the
            # assignment over resident/host axes. No raw-cost derived indexing.
            membership=relu(current[:,None,None]+active[None,:,:]-one)
            raw=s.costs
            known=raw[:,:,:,2:4]
            gated=self.gate(raw[:,:,:,:2],relu(membership[:,:,:,None]+known-one),'cost')
            missing_bits=relu(membership[:,:,:,None]-known)
            directed=self.reduce(self.reduce(gated,0),0)
            absent=self.reduce(self.reduce(missing_bits,0),0)
            forward,reverse=directed.T
            missing=absent[:,0]+absent[:,1]
            activation=self.gate(s.penalty,relu(one-self.reduce(active,0)),'resource')
            score=forward+reverse+activation
            rejection=rejection+missing
        reject=self.positive(rejection+one-legal_static)
        choice=self.winner(score,one-reject)
        advance=self.reduce(choice,0)
        done=self.reduce(self.gate(s.last,current,'bit'),0)
        done=self.gate(done,advance,'bit')
        assignment=s.assignment+self.gate(current[:,None],choice[None,:],'bit')
        remaining=s.remaining
        if self.arch!='4a':
            remaining=remaining-self.gate(demand,choice[:,None],'resource')
        shift=np.concatenate((s.pointer[:1]*0,s.pointer[:-1]))
        pointer=s.pointer+self.gate(shift,advance,'bit')-self.gate(s.pointer,advance,'bit')
        status=s.status+np.stack((-running,done,running-advance))
        status[0]+=advance-done
        diagnostics=np.stack((forward,reverse,missing,score,reject),axis=-1)
        return s.graph,s.demand,remaining,s.allowed,s.costs,s.penalty,s.last,pointer,assignment,status,diagnostics


class HardAttention:
    def __call__(self,query,source):
        scores=affine(query,self.query)@affine(source,self.key).T
        return affine(source,self.value).index_select(0, scores.argmax(dim=1))


def step(self, x, state, i):
    w = self.weights
    a, balance, dead = state.assignment, state.balance, state.dead
    resident = a.T
    c = w['conflict']
    conflict = relu(c[0]*resident + c[1]*row(x.graph, i) + c[2]).sum(1)
    c = w['deficit']
    deficit = relu(c[0]*row(x.demand, i) + c[1]*balance + c[2])
    c = w['missing']
    missing = relu(c[0]*resident[..., None] + c[1]*x.known.index_select(1,i).squeeze(1) + c[2]).sum((1, 2))
    c = w['gate_cost']
    directional = relu(c[0]*x.cost.index_select(1,i).squeeze(1) + c[1]*(1-resident[..., None])).sum(1)
    c = w['idle']
    idle = relu(c[0]*resident.sum(1) + c[1])
    c = w['gate_idle']
    cost = directional.sum(1) + relu(c[0]*x.activation + c[1]*(1-idle))
    c = w['legal']
    legal = relu(c[0] + c[1]*conflict + c[2]*deficit.sum(1) +
                 c[3]*missing + c[4]*(1-row(x.eligible,i)))
    if self.arch.startswith('masked'):
        c = w['rank']
        margin = c[1]*cost[:, None] + c[2]*cost + c[3]*x.prior
        # Binary saturation on integer separations, followed by a legal-rival mask.
        better = relu(margin) - relu(margin-c[0])
        rivals = relu(better + legal[None,:] - 1).sum(1)
    elif self.arch.startswith('pair'):
        c = w['rank']
        energy = cost + c[0]*(1-legal)
        rivals = relu(c[1]*energy[:, None] + c[2]*energy + c[3]*x.prior).sum(1)
    else:
        rivals = x.prior @ legal
    c = w['pick']
    complete = (relu(w['complete'][0]*(a.sum()-len(a)) + w['complete'][1])
                if self.arch.endswith('-v2') else 0.)
    chosen = relu(c[0]*legal + c[1]*rivals + c[2]*(dead + complete))
    c = w['write']
    # The recurrent clock supplies a workload address, independent of the policy.
    address = row(x.address,i)[:,None]
    write = relu(c[0]*chosen + c[1]*address + c[2])
    c = w['subtract']
    delta = relu(c[0]*row(x.demand, i) + c[1]*chosen[:, None] + c[2])
    c = w['retain']
    c_halt = w['halt']
    next_state = State(c[0]*a + write, c[1]*balance + c[2]*delta,
                       relu(c_halt[0]*dead + c_halt[1] + c_halt[2]*chosen.sum()
                            + w.get('absorb', [0.])[0]*complete))
    return next_state


def pruned(self,x,state,i):
    w = self.weights
    a,balance,dead = state.assignment,state.balance,state.dead
    c = w['conflict']
    conflict = relu(c[0]*a.T+c[1]*row(x.graph,i)+c[2]).sum(1)
    c = w['legal']
    legal = relu(c[0]+c[1]*conflict)
    rivals = x.prior@legal
    complete = relu(w['complete'][0]*(a.sum()-len(a))+w['complete'][1])
    c = w['pick']
    chosen = relu(c[0]*legal+c[1]*rivals+c[2]*(dead+complete))
    c = w['write']
    write = relu(c[0]*chosen+c[1]*row(x.address,i)[:,None]+c[2])
    c = w['halt']
    stopped = relu(c[0]*dead+c[1]+c[2]*chosen.sum()+w['absorb'][0]*complete)
    return State(w['retain'][0]*a+write,balance,stopped)

