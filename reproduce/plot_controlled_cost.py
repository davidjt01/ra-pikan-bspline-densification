"""Plot isolated core accuracy/cost without mixing concurrency regimes."""
import argparse
import csv
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
output=parser.parse_args().output
output.mkdir(parents=True, exist_ok=True)
with (HERE.parent/'results/controlled/reports/core/runs.csv').open(encoding='utf-8', newline='') as source:
 rows=list(csv.DictReader(source))
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
colors={'fixed':'#666666','uniform':'#087e8b','targeted':'#c94f35','hybrid':'#663399'}
for ax,bench,title in zip(axes,['allen_cahn','adv_diff'],['Allen–Cahn ε = 0.05','Advection Pe = 100']):
 for schedule in colors:
  for sampling,marker in [('fixed','o'),('rar_d','^')]:
   group=[r for r in rows if r['benchmark']==bench and r['model']=='bspline' and r['schedule']==schedule and r['sampling']==sampling and r['status']=='complete']
   ax.scatter(median(float(r['wall_seconds']) for r in group),median(float(r['relative_l2']) for r in group),c=colors[schedule],marker=marker,s=65,label=schedule+' / '+('fixed' if sampling=='fixed' else 'RAR-D'))
 ax.set(title=title,xlabel='Median isolated wall time (s)',ylabel='Median relative sample L² error');ax.set_yscale('log');ax.grid(alpha=.2)
axes[1].legend(fontsize=7,loc='lower right');fig.savefig(output/'fig_controlled_cost.pdf');fig.savefig(output/'controlled_cost.png',dpi=150)
