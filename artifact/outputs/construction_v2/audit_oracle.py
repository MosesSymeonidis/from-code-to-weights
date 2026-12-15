from collections import Counter
import os
import numpy as np
from run import read_cases
import engine
from bp_wsp.problem import Problem, Cost
from bp_wsp.wsp.decode import State
from bp_wsp.wsp.verification import reference_step as a_step
from bp_wsp.wsp.capacity_verification import reference_step as b_step
from bp_wsp.wsp.interference_verification import reference_step as c_step

counts=Counter()
for cohort in ('pilot','final'):
 for split in ('dev','holdout','stress'):
  for policy in ('4a','4b','4c'):
   for case in read_cases(cohort,split,policy):
    order=case['order']
    n,m=len(order),len(case['capacities'])
    matrix=lambda k: tuple(map(tuple,case[k]))
    costs={(i,j,h):Cost(v,'synthetic','test') for i,j,h,v in case['costs']}
    problem=Problem(matrix('demand'),matrix('capacities'),matrix('eligible'),matrix('graph'),interference=costs if policy=='4c' else None)
    old=State((-1,)*n,0,'running')
    remaining=matrix('capacities')
    static,state=engine.inputs(case,'S1')
    counts['scenarios']+=1
    for i in range(n+1):
     if old.status=='running':
      if policy=='4a':
       old=a_step(problem.conflicts,m,order,old)
      elif policy=='4b':
       old,remaining=b_step(problem,order,(old,remaining))
      else:
       (old,remaining),_=c_step(problem,order,case['penalty'],(old,remaining))
     state=engine.reference(case,i,state,static)
     expected=np.zeros((n,m))
     for j,workload in enumerate(order):
      if old.placement[workload]>=0:
       expected[j,old.placement[workload]]=1
     cursor=np.zeros(n)
     if old.status!='done':
      cursor[old.pointer]=1
     assert np.array_equal(state['A'],expected) and np.array_equal(state['R'],remaining) and np.array_equal(state['Q'],cursor),(case['id'],i)
     assert tuple(int(state[k]) for k in ('run','done','dead'))==tuple(int(old.status==k) for k in ('running','done','dead_end'))
     counts['ticks']+=1
print(dict(counts))
