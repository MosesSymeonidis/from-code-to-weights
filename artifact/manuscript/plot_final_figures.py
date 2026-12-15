"""Recreate revised manuscript figures from the frozen canonical export.
Usage: python plot_final_figures.py /path/to/s3opt-final
"""
import sys,json,gzip,statistics
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter
import numpy as np
F=Path(sys.argv[1]); OUT=Path(__file__).resolve().parent/'figures'
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':7.2,'pdf.fonttype':42,'axes.linewidth':.65,'xtick.labelsize':7.5,'ytick.labelsize':8})
style={'python':('Python','0.50','o',':'),'c':('Optimized C','0.20','s','--'),'plain-inductor':('Direct PyTorch','0.35','^','-.'),'compact-inductor':('Direct compact','0.55','D','-.'),'dense-gather-inductor':('Direct dense','0.35','v','--'),'frozen-inductor':('S3','0.57','P','--'),'s3-opt-inductor':('S3-Opt','0.05','X','-')}
def methods(a): return ['python','c']+(['plain-inductor'] if a!='C' else ['compact-inductor','dense-gather-inductor'])+['frozen-inductor','s3-opt-inductor']
# Require closed sessions, exact correctness, and all five rounds for every group.
gates=set(); timing=defaultdict(list)
with gzip.open(F/'canonical-treatment-raw.jsonl.gz','rt') as fp:
 for line in fp:
  d=json.loads(line); r=d['record']
  if d['platform']!='T4' or not d['closed'] or r.get('suite') not in ('azure','synthetic-distinct'): continue
  if r['type'] not in ('gate','timing') or r.get('method') not in style: continue
  k=(r['suite'],r['algorithm'],r['n'],r['m'],r['batch'],r['cohort'],r['method'],r['session'])
  if r['type']=='gate' and r['exact']: gates.add(k)
  elif r['type']=='timing': timing[k].append(r)
qualified={}
for k,rows in timing.items():
 if k in gates and sorted(r['repetition'] for r in rows)==list(range(5)):
  assert k[:-1] not in qualified
  qualified[k[:-1]]=rows

def metric(s,a,n,m,b,method,field):
 groups=[qualified.get((s,a,n,m,b,c,method)) for c in range(5)]
 if any(g is None for g in groups):return np.nan
 vals=[[r.get(field) for r in g] for g in groups]
 if any(v is None for g in vals for v in g):return np.nan
 return statistics.median(statistics.median(g) for g in vals)
def line(ax,x,ys,m):
 lab,col,mark,ls=style[m];ax.plot(x,ys,ls=ls,color=col,marker=mark,lw=1.15,ms=4.2,label=lab,markeredgewidth=.55)
def panels(ylabel,xlabels,legend,filename,callback,rotate=0,provenance=False):
 fig,axs=plt.subplots(3,1,figsize=(3.55,4.0),sharex=True)
 for a,ax in zip('ABC',axs):
  callback(a,ax)
  ax.set_yscale('log');ax.grid(axis='y',color='.87',lw=.45);lo,hi=ax.get_ylim();ax.set_ylim(lo,hi*1.6);ax.text(.025,.96,'Algorithm '+a,transform=ax.transAxes,ha='left',va='top',fontsize=8.5,bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=.6));ax.set_xlim(-.3,len(xlabels)-.7)
 axs[-1].set_xticks(range(len(xlabels)),xlabels,rotation=rotate,ha='right' if rotate else 'center');axs[-1].set_xlabel('Workloads × hosts' if rotate else ('Execution stage' if filename=='representation_stages' else 'Batch size'))
 handles=[Line2D([0],[0],label=style[m][0],color=style[m][1],marker=style[m][2],ls=style[m][3],lw=1,ms=4) for m in legend]
 fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.52,.997),frameon=False,columnspacing=.8,handletextpad=.4,handlelength=1.8)
 fig.supylabel(ylabel,x=.015,fontsize=8.5);fig.subplots_adjust(left=.20,right=.98,top=.86,bottom=.17 if rotate else .11,hspace=.15)
 fig.savefig(OUT/(filename+'.pdf'));fig.savefig(OUT/(filename+'.png'),dpi=250);plt.close(fig)
batches=[1,8,32,64,128,256,512]
def synthetic(a,ax):
 for m in methods(a):
  if m=='compact-inductor':continue
  y=[metric('synthetic-distinct',a,32,32,b,m,'end_to_end_ns')/1e6 for b in batches];assert np.isfinite(y).all(),(a,m,y);line(ax,range(7),y,m)
panels('End-to-end batch latency (ms)',list(map(str,batches)),[m for m in style if m!='compact-inductor'],'batch_scalability_matched',synthetic)
# Stage measurements are independent group medians; prepared_ns is the E2E compute stage.
hatches={'python':'','c':'//','plain-inductor':'..','compact-inductor':'oo','dense-gather-inductor':'xx','frozen-inductor':'++','s3-opt-inductor':''}
fig,axs=plt.subplots(3,1,figsize=(3.55,4.0),sharex=True)
for a,ax in zip('ABC',axs):
 ms=methods(a); w=.76/len(ms)
 for i,m in enumerate(ms):
  vals=[metric('azure',a,64,64,32,m,f)/1e6 for f in ('pack_ns','transfer_ns','prepared_ns','readout_ns')]
  ax.bar(np.arange(4)+(i-(len(ms)-1)/2)*w,vals,width=w*.92,color=style[m][1],edgecolor='black',lw=.35,hatch=hatches[m],label=style[m][0],zorder=3)
 ax.set_yscale('log');ax.grid(axis='y',color='.88',lw=.45,zorder=0);lo,hi=ax.get_ylim();ax.set_ylim(lo,hi*1.8);ax.set_xlim(-.48,3.48)
 ax.text(.025,.96,'Algorithm '+a,transform=ax.transAxes,ha='left',va='top',fontsize=8.5,bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=.6))
from matplotlib.patches import Patch
handles=[Patch(facecolor=style[m][1],edgecolor='black',linewidth=.45,hatch=hatches[m],label=style[m][0]) for m in style]
fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.52,.997),frameon=False,columnspacing=.8,handletextpad=.4)
axs[-1].set_xticks(range(4),['Pack','Transfer','Compute','Readout']);fig.supylabel('Stage latency (ms)',x=.015,fontsize=8.5);fig.subplots_adjust(left=.20,right=.98,top=.84,bottom=.07,hspace=.17)
fig.savefig(OUT/'representation_stages.pdf');fig.savefig(OUT/'representation_stages.png',dpi=250);plt.close(fig)
dims=[(16,16),(32,32),(64,32),(64,64),(128,64),(128,128),(256,128),(256,256)]
for field,scale,ylab,filename in [('end_to_end_ns',1e6,'End-to-end latency (ms)','azure_dimensional_latency'),('incremental_cuda_bytes',2**20,'Peak incremental GPU memory (MiB)','azure_dimensional_memory')]:
 def dimplot(a,ax):
  for m in methods(a):
   if field=='incremental_cuda_bytes' and m in ('python','c'):continue
   y=[metric('azure',a,n,h,32,m,field)/scale for n,h in dims]
   assert sum(np.isfinite(y))==(6 if a=='C' and m=='frozen-inductor' else 8),(a,m,y)
   line(ax,range(8),y,m)
 panels(ylab,[f'{n}×{h}' for n,h in dims],[m for m in style if field!='incremental_cuda_bytes' or m not in ('python','c')],filename,dimplot,rotate=40)
# Figure 14: four separate distributions, no sample-count labels.
groups=[[],[],[],[]]
for l in (F/'configuration-statistics.jsonl').open():
 r=json.loads(l)
 if r['platform']=='T4' and r['baseline']=='frozen-inductor':
  a=r['configuration'][1]; i={'A':0,'B':1}.get(a,2 if r['structured'] else 3);groups[i].append(r['ratios']['end_to_end_ns'][0])
assert list(map(len,groups))==[71,60,15,53],list(map(len,groups))
fig,ax=plt.subplots(figsize=(3.55,2.4));ax.boxplot(groups,patch_artist=True,widths=.52,boxprops={'facecolor':'.85','linewidth':.85},medianprops={'color':'black','linewidth':1.2},whiskerprops={'linewidth':.8},capprops={'linewidth':.8},flierprops={'marker':'o','markersize':2.6,'markerfacecolor':'.4','markeredgecolor':'.35'})
ax.set_yscale('log',base=2);ax.yaxis.set_major_locator(FixedLocator([.25,.5,1,2,4,8,16]));ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'));ax.axhline(1,lw=.8,ls='--',color='.45');ax.set_ylabel('End-to-end speedup over S3');ax.set_xticks(range(1,5),['A','B','C\nStructured','C\nArbitrary']);ax.grid(axis='y',color='.86',lw=.45);fig.tight_layout(pad=.7);fig.savefig(OUT/'rao_speedup_distribution.pdf');fig.savefig(OUT/'rao_speedup_distribution.png',dpi=250);plt.close(fig)
print('Figure 14 counts (not printed on figure):',list(map(len,groups)))
