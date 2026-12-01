"""Rebuild controlled core tables from manifest-specific reports."""
import argparse
import csv
from pathlib import Path
from statistics import median
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'results/controlled/reports/core'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
OUT=parser.parse_args().output
OUT.mkdir(parents=True, exist_ok=True)
def read(name):
    with (DATA/name).open(newline='') as f:return list(csv.DictReader(f))
def num(x):
    x=float(x)
    return f'{x:.3f}' if abs(x)>=.01 else f'{x:.2e}'
def texnum(x):
    s=num(x)
    if 'e' in s:
        a,b=s.split('e');s=rf'{a}\times10^{{{int(b)}}}'
    return '$'+s+'$'
rows=read('summaries.csv');runs=read('runs.csv')
labels={'fixed':'Fixed','uniform':'Uniform','targeted':'Targeted','hybrid':'Hybrid'}
lines=[r'\begin{table}[pos=htbp]',r'\centering\small',r'\caption{Controlled core results: failure-aware median relative sample $L^2$ error across ten planned seeds. Gates are off. All methods use paired initial collocation and condition data; advection includes the corrected horizontal Neumann conditions. One targeted/RAR-D advection run fails during L-BFGS and remains in the failure-aware median (marked $\dagger$).}',r'\label{tab:controlled_core}',r'\begin{tabular}{@{}llrr@{}}',r'\toprule',r'Model / schedule & Sampling & Allen--Cahn $\varepsilon=.05$ & Advection $\mathrm{Pe}=100$ \\',r'\midrule']
for r in rows:
    if r['benchmark']!='allen_cahn':continue
    other=next(v for v in rows if v['benchmark']=='adv_diff' and all(v[k]==r[k] for k in ['model','schedule','sampling']))
    label=labels[r['schedule']]+' B-spline' if r['model']=='bspline' else {'mlp':'MLP','cheby':'Chebyshev'}[r['model']]
    sampling={'fixed':'Fixed','rar_d':'RAR-D augmentation','rad_replace':'RAD replacement'}[r['sampling']]
    lines.append(' & '.join([label,sampling,texnum(r['failure_aware_median']),texnum(other['failure_aware_median'])+(r'$^{\dagger}$' if int(other['n_failed']) else '')])+r' \\')
lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
(OUT/'controlled_core.tex').write_text('\n'.join(lines)+'\n')
lines=[r'\begin{table}[pos=htbp]',r'\centering\small',r'\caption{Controlled paired schedule contrasts. Ratios greater than one favour uniform refinement. Intervals are paired 95\% percentile-bootstrap intervals; Holm correction covers the four schedule contrasts and the sampling interaction within each equation. The failed pair is not deleted or replaced.}',r'\label{tab:controlled_contrasts}',r'\begin{tabular}{@{}llrrr@{}}',r'\toprule',r'Equation & Contrast & Median error ratio & 95\% interval & $p_{\mathrm{Holm}}$ \\',r'\midrule']
for r in read('contrasts.csv'):
    if 'interaction' in r['contrast']:continue
    label='AC .05' if r['benchmark']=='allen_cahn' else 'Advection 100'
    contrast=r['contrast'].split(' vs ')[0].replace('rar_d','RAR-D')+' / uniform'
    cells=[label,contrast]
    if r['status']=='complete_finite_pairs':cells += [texnum(r['median_ratio']),f"[{float(r['ratio_ci_low']):.2f}, {float(r['ratio_ci_high']):.2f}]",texnum(r['p_holm_five_contrasts'])]
    else:cells+=['Not tested','One failed pair','---']
    lines.append(' & '.join(cells)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
(OUT/'controlled_contrasts.tex').write_text('\n'.join(lines)+'\n')
lines=[r'\begin{table}[pos=htbp]',r'\centering\small',r'\caption{Controlled B-spline capacity and isolated execution cost. Cells give median final parameter count / median wall seconds among successful runs, each executed alone with two CPU threads. The targeted/RAR-D advection cell contains nine successes; its failed run is excluded only from this conditional cost summary. Concurrent future campaigns have a separate timing regime.}',r'\label{tab:controlled_cost}',r'\begin{tabular}{@{}llrr@{}}',r'\toprule',r'Schedule & Sampling & Allen--Cahn .05 & Advection 100 \\',r'\midrule']
for schedule in labels:
    for sampling in ['fixed','rar_d']:
        cells=[labels[schedule],sampling.replace('rar_d','RAR-D').capitalize() if sampling=='fixed' else 'RAR-D']
        for bench in ['allen_cahn','adv_diff']:
            group=[r for r in runs if r['model']=='bspline' and r['schedule']==schedule and r['sampling']==sampling and r['benchmark']==bench and r['status']=='complete']
            cells.append(f"{median(float(r['n_params']) for r in group):.0f} / {median(float(r['wall_seconds']) for r in group):.0f}")
        lines.append(' & '.join(cells)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
(OUT/'controlled_cost.tex').write_text('\n'.join(lines)+'\n')
