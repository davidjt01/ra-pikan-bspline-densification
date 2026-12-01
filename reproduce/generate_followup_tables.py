"""Generate complete descriptive follow-up tables from verified suite reports."""
import argparse
import csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'results/followup/reports'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
OUT=parser.parse_args().output
OUT.mkdir(parents=True, exist_ok=True)
def read(suite,name='summaries.csv'):
 with (DATA/suite/name).open(newline='') as f:return list(csv.DictReader(f))
def n(x):
 x=float(x)
 if 0<abs(x)<.01:
  a,b=f'{x:.2e}'.split('e');return rf'${a}\times10^{{{int(b)}}}$'
 return f'{x:.3f}'
def table(name,caption,headers,rows):
 lines=[r'\begin{longtable}{@{}'+'l'*len(headers)+r'@{}}',r'\caption{'+caption+r'}\label{tab:'+name+r'}\\',r'\toprule',' & '.join(headers)+r' \\',r'\midrule',r'\endfirsthead',r'\toprule',' & '.join(headers)+r' \\',r'\midrule',r'\endhead',r'\bottomrule\endfoot']
 lines += [' & '.join(row)+r' \\' for row in rows]
 lines += [r'\end{longtable}']
 (OUT/(name+'.tex')).write_text('\n'.join(lines)+'\n')
def setting(r):return {'allen_cahn':'AC','adv_diff':'Adv.','burgers':'Burgers'}[r['benchmark']]+' '+r['parameter']
for suite in ['budget','hard','extended']:
 rows=[]
 for r in read(suite):
  label=(r['schedule'] if r['model']=='bspline' else r['model']).replace('_',r'\_')
  rows.append([setting(r),label,r['sampling'].replace('_','-'),n(r['failure_aware_median']),r['n_failed']])
 table('followup_'+suite,'Completed '+suite+' study: failure-aware median sample relative $L^2$ error, ten planned seeds per cell. All finite extremes are retained; failures are ranked after finite outcomes. Budget and hard studies use 10,000 Adam steps. The hard case uses reaction coefficient 5.',['Setting','Model/schedule','Sampling','Median error','Failures'],rows)
rows=[]
for r in read('optimizer'):
 rows.append([setting(r),r['schedule'],r['moment_policy'].replace('_','-'),n(r['finite_median'])])
table('followup_optimizer','Local optimizer-state control with RAR-D, ten seeds per cell. Values are medians. Linear-index transport is a local adaptation, not a reproduction of jaxKAN.',['Setting','Schedule','State policy','Median error'],rows)
rows=[]
for r in read('gate'):
 rows.append([setting(r),r['gate'].replace('_','-'),r['probe_ratio'],r['threshold'],n(r['finite_median'])])
table('followup_gate','Hybrid/RAR-D gate study, ten seeds per cell. All deferred Adam steps are executed; these are descriptive error summaries, not evidence of saved training steps.',['Setting','Gate','Probe ratio','Threshold','Median error'],rows)
keys=['grid','bins','knots','n_add','cycles','percentile','grow_hidden']
defaults=['5','10','5','200','3','90.0','True']
rows=[]
for r in read('sensitivity'):
 change=[k.replace('_','-')+'='+r[k] for k,d in zip(keys,defaults) if r[k]!=d]
 rows.append([setting(r),', '.join(change) or 'Default',n(r['finite_median']),n(r['finite_q25']),n(r['finite_q75'])])
table('followup_sensitivity','One-factor sensitivity, ten seeds per configuration. Median and interquartile range of sample relative $L^2$ errors; no configuration is selected for a new superiority claim. Frozen hidden grids change capacity as well as growth policy.',['Setting','Changed parameter','Median','Q1','Q3'],rows)
# Primary contrasts are already computed using the planned five-test families.
rows=[]
for suite in ['budget','hard','extended']:
 for r in read(suite,'contrasts.csv'):
  if 'interaction' in r['contrast']:continue
  cells=[suite+'/'+setting(r),r['contrast'].split(' vs ')[0].replace('rar_d','RAR-D')]
  if r['status']=='complete_finite_pairs':cells += [n(r['median_ratio']),f"[{float(r['ratio_ci_low']):.2f}, {float(r['ratio_ci_high']):.2f}]",n(r['p_holm_five_contrasts'])]
  else:cells += ['Not tested','Failed pair','---']
  rows.append(cells)
 table('followup_contrasts',r'Planned paired comparisons against uniform refinement with the same sampling. Ratios above one favour uniform. Intervals are paired 95\% bootstrap intervals; Holm correction includes four contrasts plus the interaction within each setting.',['Study/setting','Numerator schedule','Error ratio',r'95\% interval','$p_{Holm}$'],rows)
