"""Reproduce figures from the final construction archive's trials_extended.csv."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('csv', type=Path)
parser.add_argument('--out', type=Path, default=Path(__file__).parent / 'figures')
a = parser.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(a.csv)
methods = ['PA', 'PM', 'S1', 'S2', 'S3']
policies = ['4a', '4b', '4c']
assert len(d) == 75 and (d.groupby(['policy','method']).size() == 5).all()
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 10, 'legend.fontsize': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True})

for col, label, name, div in [('agent_execution_wall_s','Agent execution time (s)','construction_agent_time',1),('output_tokens','Output tokens (thousands)','construction_output_tokens',1000)]:
    fig, ax = plt.subplots(figsize=(7.1, 2.65), layout='constrained')
    for i, (policy, marker) in enumerate(zip(policies, ['o','s','^'])):
        offset = (i-1)*.25
        for j, method in enumerate(methods):
            v = d.loc[(d.policy==policy)&(d.method==method),col].to_numpy()/div
            xs = j+offset+np.linspace(-.065,.065,len(v))
            scatter = ax.scatter(xs,v,marker=marker,s=20,alpha=.72,label=f'Algorithm {policy[-1].upper()}' if j==0 else None, color=f'C{i}',linewidths=0)
            ax.hlines(np.median(v),j+offset-.1,j+offset+.1,color=scatter.get_facecolors()[0],lw=2.2)
    ax.set_xticks(range(len(methods)),methods)
    ax.set_ylabel(label)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y',alpha=.25)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False)
    ax.margins(x=.04,y=.16)
    fig.savefig(a.out/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)

fig,ax=plt.subplots(figsize=(3.45,2.65), layout='constrained')
means=d.groupby('method')[['architecture_agent_s','numerical_agent_s','joint_agent_s']].mean().reindex(methods)
bottom=np.zeros(len(methods))
for col,label in [('joint_agent_s','Joint'),('architecture_agent_s','Architecture'),('numerical_agent_s','Numerical')]:
    ax.bar(methods,means[col],bottom=bottom,label=label,width=.67)
    bottom+=means[col].to_numpy()
ax.set_ylabel('Mean agent time (s)')
ax.grid(axis='y',alpha=.25)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=3,frameon=False,fontsize=8)
fig.savefig(a.out/'construction_phase_time.pdf',bbox_inches='tight')
plt.close(fig)

cols=['construction_wall_s','agent_execution_wall_s','input_tokens','uncached_input_tokens','output_tokens','reasoning_tokens','development_verification_s','private_verification_s']
summary=d.groupby('method')[cols].median().reindex(methods)
summary.insert(0,'successes',d.groupby('method').outcome.apply(lambda x:(x=='success').sum()))
summary.insert(1,'trials',d.groupby('method').size())
summary.to_csv(a.out.parent/'construction_method_summary.csv',float_format='%.4f')
d.groupby(['policy','method'])[cols].median().to_csv(a.out.parent/'construction_cell_medians.csv',float_format='%.4f')
