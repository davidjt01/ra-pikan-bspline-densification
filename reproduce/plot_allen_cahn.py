"""Read-only scientific assessment and optional figures from completed studies."""
from pathlib import Path
import csv,json,hashlib,statistics as st,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--workspace-root',type=Path,default=Path(__file__).resolve().parent.parent)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
ROOT=args.workspace_root.resolve()
OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
DATA=ROOT/'results'
CORE=DATA/'controlled';PAR=DATA/'followup'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
sources=[CORE/'reports/core/runs.csv',PAR/'reports/extended/runs.csv',PAR/'reports/sensitivity/runs.csv']
source_hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
core,extended,sensitivity=map(rows,sources)
settings=[(.05,core,CORE),(.1,extended,PAR)]
colors={'fixed':'#b76b3b','hybrid':'#008568','uniform':'#0072b2'}
labels={'fixed':'Fixed grid','hybrid':'Hybrid','uniform':'Uniform'}
seeds=[42,123,456,789,1234,2024,3141,4096,5678,6789]
methods=['fixed','hybrid','uniform']
groups={};verified={};recon_differences=[];source_records=[]
def verify(r,preferred):
    paths=[preferred/'runs'/r['run_id']/'predictions.npz']
    paths += [b/'runs'/r['run_id']/'predictions.npz' for b in [CORE,PAR] if b!=preferred]
    path=next((p for p in paths if p.exists()),None)
    assert path is not None,r['run_id']
    assert r['status']=='complete' and r['prediction_finite']=='True'
    if path not in verified:
        with np.load(path,allow_pickle=False) as z:
            pred=np.asarray(z['pred'],dtype=np.float64).reshape(-1)
            ref=np.asarray(z['ref'],dtype=np.float64).reshape(-1)
            pts=np.array(z['pts'])
        assert pred.shape==ref.shape and np.isfinite(pred).all()
        err=pred-ref
        metrics={'relative_l2':float(np.linalg.norm(err)/np.linalg.norm(ref)),
                 'linf':float(np.max(np.abs(err))),'mae':float(np.mean(np.abs(err)))}
        verified[path]={'metrics':metrics,'sha256':sha(path),'n_points':len(ref)}
    v=verified[path]
    for m,value in v['metrics'].items():
        delta=abs(value-float(r[m]));recon_differences.append((m,delta))
        assert np.isclose(value,float(r[m]),rtol=2e-5,atol=1e-8),(path,m,value,r[m])
    source_records.append({'run_id':r['run_id'],'path':str(path.relative_to(ROOT)),
                           'sha256':v['sha256'],'n_points':v['n_points']})
    return path

metrics_summary=[]
for eps,records,base in settings:
    groups[eps]={}
    for method in methods:
        g=[r for r in records if r['benchmark']=='allen_cahn' and float(r['parameter'])==eps
           and r['model']=='bspline' and r['sampling']=='rar_d' and r['schedule']==method]
        g=sorted(g,key=lambda r:seeds.index(int(r['seed'])))
        assert len(g)==10 and {int(r['seed']) for r in g}==set(seeds)
        for r in g:verify(r,base)
        groups[eps][method]=g
    for metric in ['relative_l2','linf','mae']:
        med={m:st.median(float(r[metric]) for r in groups[eps][m]) for m in methods}
        cg={r['seed']:r for r in groups[eps]['fixed']}
        wins=sum(float(r[metric])<float(cg[r['seed']][metric]) for r in groups[eps]['hybrid'])
        metrics_summary.append({'epsilon':eps,'metric':metric,'n':10,'fixed_median':med['fixed'],
          'hybrid_median':med['hybrid'],'uniform_median':med['uniform'],
          'hybrid_vs_fixed_reduction_in_group_median_percent':100*(1-med['hybrid']/med['fixed']),
          'hybrid_vs_fixed_seed_wins':wins,
          'hybrid_worst':max(float(r[metric]) for r in groups[eps]['hybrid'])})
print('Verified the 60 default-comparison prediction archives',flush=True)

sr=[r for r in sensitivity if r['benchmark']=='allen_cahn' and float(r['parameter'])==.05]
fields=['grid','bins','knots','n_add','cycles','percentile','grow_hidden']
default=dict(zip(fields,['5','10','5','200','3','90.0','True']))
sg={}
for r in sr:
    key=tuple(r[k] for k in fields);sg.setdefault(key,[]).append(r)
assert len(sg)==16 and len(sr)==160
sens_records=[]
for key,g in sg.items():
    assert len(g)==10
    for r in g:verify(r,PAR)
    changed=[(k,v) for k,v in zip(fields,key) if v!=default[k]]
    assert len(changed)<=1
    label='Default' if not changed else {'grid':'Grid','bins':'Bins','knots':'Knots',
       'n_add':'Added points','cycles':'Cycles','percentile':'Percentile',
       'grow_hidden':'Hidden growth'}[changed[0][0]]+' = '+changed[0][1]
    values=np.array([float(r['relative_l2']) for r in g])
    sens_records.append({'label':label,'config':dict(zip(fields,key)),'median':float(np.median(values)),
       'q1':float(np.quantile(values,.25)),'q3':float(np.quantile(values,.75)),
       'min':float(values.min()),'max':float(values.max()),'n':10,'values':values.tolist(),
       'run_ids':[r['run_id'] for r in g]})
fixed_med=st.median(float(r['relative_l2']) for r in groups[.05]['fixed'])
uniform_med=st.median(float(r['relative_l2']) for r in groups[.05]['uniform'])
assert all(r['median']<fixed_med for r in sens_records)
print('Verified all 160 sensitivity configuration entries',flush=True)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
                     'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
                     'svg.fonttype':'none'})
fig,axes=plt.subplots(2,2,figsize=(7.3,5.5),sharex=True)
jitter=np.linspace(-.10,.10,10)
for col,eps in enumerate([.05,.1]):
    for row,metric in enumerate(['relative_l2','linf']):
        ax=axes[row,col]
        vals=np.array([[float(r[metric]) for r in groups[eps][m]] for m in methods])
        for j in range(10):ax.plot(np.arange(3)+jitter[j],vals[:,j],color='.70',lw=.7,alpha=.6,zorder=1)
        for k,m in enumerate(methods):
            ax.scatter(k+jitter,vals[k],s=22,color=colors[m],edgecolor='white',linewidth=.4,zorder=3)
            ax.plot([k-.18,k+.18],[np.median(vals[k])]*2,color=colors[m],lw=2.8,zorder=4)
        ax.set_yscale('log');ax.set_xticks(range(3),[labels[m] for m in methods])
        ax.set_xlim(-.4,2.4);ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
        index=row*2+col
        ax.set_title(f'({chr(97+index)}) '+r'$\varepsilon$'+f' = {eps:g}')
        if col==0:ax.set_ylabel('Relative sample $L^2$ error' if row==0 else 'Sampled maximum error')
        ax.set_ylim((1.7e-4,1.4e-2) if row==0 else (4e-4,2.1e-2))
fig.suptitle('Reaction-one Allen–Cahn: gate-free schedules with RAR-D',fontsize=11)
fig.text(.5,.012,'Each connecting line follows one seed; thick bars show group medians. All ten seeds are retained.',
         ha='center',fontsize=8)
fig.tight_layout(rect=[0,.045,1,.96])
fig.savefig(OUT/'optional_seedwise_accuracy.svg',metadata={'Date':None})
fig.savefig(OUT/'optional_seedwise_accuracy.png',dpi=220)
fig.savefig(OUT/'optional_seedwise_accuracy.pdf',metadata={'Author':'','CreationDate':None,'ModDate':None})
plt.close(fig)

fig,ax=plt.subplots(figsize=(8,6.1))
for i,r in enumerate(sens_records):
    vals=np.array(r['values']);offset=np.linspace(-.14,.14,len(vals))
    ax.scatter(vals,i+offset,color=colors['hybrid'],s=16,alpha=.58,zorder=2)
    ax.plot([r['q1'],r['q3']],[i,i],lw=4,color=colors['hybrid'],zorder=3)
    ax.scatter(r['median'],i,marker='D',s=24,color='black',zorder=4)
ax.axvline(fixed_med,color=colors['fixed'],ls='--',lw=1.4,label='Fixed-grid baseline median')
ax.axvline(uniform_med,color=colors['uniform'],ls=':',lw=1.6,label='Uniform default median')
ax.set_yticks(range(len(sens_records)),[r['label'] for r in sens_records]);ax.invert_yaxis()
ax.set_xscale('log');ax.set_xlabel('Relative sample $L^2$ error')
ax.set_title('Complete tested one-factor sensitivity: Allen–Cahn '+r'$\varepsilon=.05$'+', RAR-D')
ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.16)
ax.legend(loc='lower right',fontsize=8)
fig.text(.5,.012,'Dots: all ten outcomes per configuration; bars: IQR; black diamonds: medians. Reused entries are retained.',
         ha='center',fontsize=7.8)
fig.tight_layout(rect=[0,.04,1,1])
fig.savefig(OUT/'optional_sensitivity_profile.svg',metadata={'Date':None})
fig.savefig(OUT/'optional_sensitivity_profile.png',dpi=220)
fig.savefig(OUT/'optional_sensitivity_profile.pdf',metadata={'Author':'','CreationDate':None,'ModDate':None})
plt.close(fig)

# The first seed in the declared list is used for a physical-field illustration.
snap={}
for m in methods:
    r=next(x for x in groups[.05][m] if int(x['seed'])==42)
    path=verify(r,CORE)
    with np.load(path,allow_pickle=False) as z:snap[m]={k:np.array(z[k]) for k in ['pts','ref','pred']}
assert all(np.array_equal(snap[m]['pts'],snap['fixed']['pts']) for m in methods)
assert all(np.array_equal(snap[m]['ref'],snap['fixed']['ref']) for m in methods)
pts=snap['fixed']['pts'];ts,ti=np.unique(pts[:,0],return_inverse=True);xs,xi=np.unique(pts[:,1],return_inverse=True)
assert len(ts)*len(xs)==len(pts)
def field(v):
    a=np.empty((len(ts),len(xs)));a[ti,xi]=np.asarray(v).reshape(-1);return a
fig,axes=plt.subplots(2,2,figsize=(7.2,5.4),constrained_layout=True)
extent=[float(xs.min()),float(xs.max()),float(ts.min()),float(ts.max())]
im=axes[0,0].imshow(field(snap['fixed']['ref']),origin='lower',extent=extent,aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1)
axes[0,0].set_title('(a) Reference solution');fig.colorbar(im,ax=axes[0,0],label='$u$')
vmax=max(float(np.max(np.abs(snap[m]['pred']-snap[m]['ref']))) for m in methods)
for ax,m,letter_ in zip([axes[0,1],axes[1,0],axes[1,1]],methods,['b','c','d']):
    errors=np.abs(snap[m]['pred'].astype(float)-snap[m]['ref'].astype(float))
    im=ax.imshow(field(np.maximum(errors,1e-7)),origin='lower',extent=extent,aspect='auto',
                 cmap='magma',norm=LogNorm(vmin=1e-7,vmax=vmax))
    ax.set_title(f'({letter_}) '+labels[m]+' absolute error')
    fig.colorbar(im,ax=ax,label='$|u-u_{ref}|$')
for ax in axes.flat:ax.set_xlabel('$x$');ax.set_ylabel('$t$')
fig.suptitle('Allen–Cahn '+r'$\varepsilon=.05$'+': RAR-D, seed 42 (first declared seed)',fontsize=10.5)
fig.savefig(OUT/'optional_solution_error_fields.svg',metadata={'Date':None})
fig.savefig(OUT/'optional_solution_error_fields.png',dpi=220)
fig.savefig(OUT/'optional_solution_error_fields.pdf',metadata={'Author':'','CreationDate':None,'ModDate':None})
plt.close(fig)

with (OUT/'accuracy_summary.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(metrics_summary[0]));w.writeheader();w.writerows(metrics_summary)
with (OUT/'sensitivity_summary.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=['label','n','median','q1','q3','min','max']);w.writeheader()
    w.writerows({k:r[k] for k in w.fieldnames} for r in sens_records)
summary={'date':'2026-10-27','scope':'Descriptive analysis of existing completed studies; no new fits or significance tests',
 'csv_sources':source_hashes,'accuracy':metrics_summary,'sensitivity':sens_records,
 'sensitivity_configuration_entries':len(sr),'sensitivity_unique_run_ids':len({r['run_id'] for r in sr}),
 'sensitivity_all_16_medians_below_fixed_baseline':True,
 'sensitivity_median_range':[min(r['median'] for r in sens_records),max(r['median'] for r in sens_records)],
 'sensitivity_worst_observed_error':max(r['max'] for r in sens_records),
 'unique_prediction_archives_reconstructed':len(verified),
 'largest_reconstruction_discrepancy':{m:max(d for k,d in recon_differences if k==m) for m in ['relative_l2','linf','mae']},
 'prediction_sources':source_records,'reference_grid_points':25600,
 'spatial_illustration_seed':42,'spatial_illustration_selection':'first seed in declared list, not selected by achieved error',
 'cautions':['Uniform refinement remains stronger in both default comparisons','Sensitivity controls were not retuned for every variant','Some sensitivity settings have substantial seed outliers','Sampled maximum is not a continuous supremum bound','No equal-time or broad speed advantage is inferred'],
 'manuscript_changed':False,'submission_package_changed':False}
assert all(sha(ROOT/p)==v for p,v in source_hashes.items())
(OUT/'assessment_receipt.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps({'completed':True,'prediction_archives_verified':len(verified),
 'max_discrepancy':summary['largest_reconstruction_discrepancy'],
 'sensitivity_range':summary['sensitivity_median_range'],'outlier':summary['sensitivity_worst_observed_error'],
 'output':str(OUT)},indent=2),flush=True)
