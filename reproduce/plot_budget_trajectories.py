"""Recreate the larger-budget figure from every released plotted observation."""
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
out=parser.parse_args().output
out.mkdir(parents=True,exist_ok=True)
with (ROOT/'results/followup/budget_trajectory_points.csv').open(encoding='utf-8',newline='') as source:
 rows=list(csv.DictReader(source))
fig,axes=plt.subplots(2,2,figsize=(10,6.2),sharex=True)
colors={'uniform':'#0072B2','targeted':'#D55E00','hybrid':'#009E73'}
for i,(bench,sampling) in enumerate([('allen_cahn','fixed'),('allen_cahn','rar_d'),('adv_diff','fixed'),('adv_diff','rar_d')]):
 ax=axes.flat[i]
 for schedule,color in colors.items():
  selected=[x for x in rows if x['benchmark']==bench and x['sampling']==sampling and x['schedule']==schedule]
  steps=sorted(set(int(x['adam_steps']) for x in selected));values=[]
  for step in steps:
   v=[float(x['relative_l2']) for x in selected if int(x['adam_steps'])==step];assert len(v)==10
   values.append(np.quantile(v,[.25,.5,.75]))
  values=np.array(values);ax.plot(steps,values[:,1],label=schedule.capitalize(),color=color,linewidth=1.6)
  ax.fill_between(steps,values[:,0],values[:,2],color=color,alpha=.13)
 ax.set_yscale('log');ax.set_title(('Allen–Cahn ε = .05' if bench=='allen_cahn' else 'Advection Pe = 100')+' / '+('fixed points' if sampling=='fixed' else 'RAR-D'))
 ax.grid(alpha=.22);ax.spines[['right','top']].set_visible(False);ax.set_ylabel('Sample relative L² error')
 if i>=2:ax.set_xlabel('Recorded Adam updates')
axes[0,0].legend(frameon=False,fontsize=9);fig.tight_layout()
fig.savefig(out/'fig_budget_trajectories.pdf',metadata={'Author':'','Title':'Larger-budget checkpoint trajectories'})
print('Wrote reproduced_budget_trajectories.pdf; no training performed')
