"""Render the paired backbone study from the aggregate-only benchmark file."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[1]/'benchmarks'
source=json.loads((ROOT/'r302-r304.json').read_bytes())['measurements']
metrics=[('product','Product · 353 decisions'),('turkish','Turkish archive · 608 decisions')]
names=['V292','R302 Valeya','R304 Valeya']
colors={'V292':'#586374','R302 Valeya':'#146bb8','R304 Valeya':'#077b68'}
fig,axes=plt.subplots(1,2,figsize=(10.8,3.7),sharey=True)
fig.subplots_adjust(left=.16,right=.965,top=.72,bottom=.24,wspace=.14)
fig.text(.035,.89,'Exact decisions in the Valeya workflow',fontsize=17,weight='bold',color='#152638')
for ax,(key,label) in zip(axes,metrics):
    ax.set_title(label,loc='left',fontsize=12,pad=9,color='#31465e')
    ax.set_xlim(0,60)
    ax.set_xticks([0,15,30,45,60])
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_yticks([2,1,0],names)
    ax.grid(axis='x',color='#e0e6ed',lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=8,labelsize=10,colors='#384c60')
    for sp in ax.spines.values():
        sp.set_visible(False)
    for name,y in zip(names,[2,1,0]):
        good,total=source[name]['pipeline'][key]['exact']
        v=100*good/total
        ax.barh(y,v,color=colors[name],height=.54)
        ax.text(v+1.2,y,f'{v:.1f}%',fontsize=10,color='#152638',va='center',weight='bold')
fig.text(.035,.055,'One score per question. The Turkish archive includes historical development material.',fontsize=10,color='#526477')
plt.rcParams['svg.hashsalt']='valeya-paired'
fig.savefig(ROOT/'r302-r304.svg',metadata={'Date':None},facecolor='white')

# Strip insignificant whitespace in Matplotlib path commands for clean Git diffs.
svg=ROOT/'r302-r304.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
