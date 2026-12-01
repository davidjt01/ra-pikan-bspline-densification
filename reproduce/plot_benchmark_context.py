"""Reconstruct benchmark summaries and residual diagnostics from saved records only."""
from pathlib import Path
import argparse,csv,hashlib,json,statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--workspace-root',type=Path,default=Path(__file__).resolve().parent.parent)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();ROOT=args.workspace_root.resolve();OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
B=ROOT/'results/benchmarks'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
seed_path=B/'metrics/seed_results.csv';allrows=rows(seed_path)
assert len(allrows)==480
seeds=[42,123,456,789,1234,2024,3141,4096,5678,6789]
methods=['mlp_pinn','rad_pinn','fixed_pikan','fixed_bspline_pikan','uniform_pikan','ra_pikan']
settings=[('allen_cahn','eps0.1',r'Allen--Cahn $.1$'),('allen_cahn','eps0.05',r'Allen--Cahn $.05$'),('burgers','nu0.01',r'Burgers $.01$'),('burgers','nu0.005',r'Burgers $.005$'),('burgers','nu0.001',r'Burgers $.001$'),('adv_diff','Pe100.0',r'Advection 100'),('adv_diff','Pe500.0',r'Advection 500'),('duffing','default',r'Duffing')]
print('Available settings:',sorted({(x['benchmark'],x['parameter']) for x in allrows}),flush=True)
summary=[];table=[]
def fmt(v):
    if abs(v)<.001:
        mant,exp=f'{v:.2e}'.split('e');return mant+r'\times10^{'+str(int(exp))+'}'
    if abs(v)<.1:return f'{v:.3f}'
    return f'{v:.3f}'
for benchmark,parameter,label in settings:
    cells=[]
    if benchmark=='duffing':parameter=next(x['parameter'] for x in allrows if x['benchmark']=='duffing')
    groups={}
    for method in methods:
        g=[x for x in allrows if x['benchmark']==benchmark and x['parameter']==parameter and x['method']==method]
        assert len(g)==10 and {int(x['seed']) for x in g}==set(seeds),(benchmark,parameter,method,len(g))
        finite=[float(x['final_l2']) for x in g if x['status']=='finite'];assert all(np.isfinite(finite))
        mean=statistics.mean(finite);sd=statistics.stdev(finite)
        summary.append({'benchmark':benchmark,'parameter':parameter,'method':method,'intended':10,'finite':len(finite),'failed':10-len(finite),'mean':mean,'sample_sd':sd})
        groups[method]=(mean,len(finite))
    best=min(v[0] for v in groups.values() if v[1]==10)
    for method in methods:
        mean,n=groups[method];value=fmt(mean)
        if mean==best and n==10:value=r'\mathbf{'+value+'}'
        cells.append('$'+value+(r'^{\dagger}' if n<10 else '')+'$')
    table.append(' & '.join([label,*cells])+r' \\')
content=[r'\begin{table}[pos=htbp]',r'\centering\small',r'\caption{Six-method benchmark mean relative sample $L^2$ errors. Allen--Cahn row values denote $\varepsilon$, Burgers values $\nu$, and advection values Pe. Each row has ten intended seeds per method. $\dagger$: mean over all nine finite Duffing outcomes, including the error near 20; the additional nonfinite outcome is a failure in Table~\ref{tab:duffing_robust}. Bold marks the lowest mean among cells with ten finite outcomes and is descriptive. Sampling, gating and boundary-loss protocols differ between complete benchmark procedures; these means do not isolate schedule effects.}',r'\label{tab:benchmark_compact}',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{@{}lrrrrrr@{}}',r'\toprule',r'Setting & MLP & RAR-D MLP & Chebyshev & Fixed B-spline & Uniform & RA-PIKAN \\',r'\midrule',*table,r'\bottomrule',r'\end{tabular}',r'\end{table}']
(OUT/'benchmark_compact.tex').write_text('\n'.join(content)+'\n',encoding='utf-8')
with (OUT/'benchmark_summary.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)

configs=[('Burgers',r'Burgers $\nu=.01$','burgers','nu0.01'),('Allen-Cahn',r'Allen--Cahn $\varepsilon=.1$','allen_cahn','eps0.1'),('Advection',r'Advection $\mathrm{Pe}=500$','adv_diff','Pe500.0')]
gini=[];sources=[];gsummary=[]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,3,figsize=(7.3,3.0),sharey=True)
for ax,(case,title,benchmark,parameter) in zip(axes,configs):
    for method,label,color,style in [('ra_pikan','RA-PIKAN','#008568','-'),('uniform_pikan','Uniform extension','#0072b2','--')]:
        values=[]
        for seed in seeds:
            p=B/'diagnostics'/f'{benchmark}_ginihistory_{method}_{parameter}_seed{seed}.csv';records=rows(p)
            assert [int(x['cycle']) for x in records]==[1,2,3],p.name
            y=[float(x['gini']) for x in records];assert all(np.isfinite(y)) and all(0<=v<=1 for v in y)
            values.append(y);sources.append({'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p)})
            for cycle,v in enumerate(y):gini.append({'case':case,'method':method,'seed':seed,'cycle':cycle,'gini':v})
            ax.plot(range(3),y,color=color,alpha=.12,lw=.65)
        a=np.array(values);mean=a.mean(axis=0);sd=a.std(axis=0,ddof=1)
        ax.fill_between(range(3),mean-sd,mean+sd,color=color,alpha=.12)
        ax.plot(range(3),mean,style,color=color,marker='o',markersize=3.5,lw=1.6,label=label)
        for cycle in range(3):gsummary.append({'case':case,'method':method,'cycle':cycle,'n':10,'mean':float(mean[cycle]),'sample_sd':float(sd[cycle])})
    ax.set_title(title);ax.set_xticks([0,1,2]);ax.set_xlabel('Diagnosis cycle');ax.set_ylim(0,1);ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Gini of residual magnitudes')
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.52,-.015))
fig.tight_layout(rect=[0,.07,1,1])
fig.savefig(OUT/'fig_gini_diagnostic.pdf',metadata={'Author':'','CreationDate':None,'ModDate':None})
fig.savefig(OUT/'fig_gini_diagnostic.png',dpi=220)
fig.savefig(OUT/'fig_gini_diagnostic.svg',metadata={'Date':None});plt.close(fig)
for name,records in [('gini_seed_records.csv',gini),('gini_summary.csv',gsummary)]:
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
symbolic=[]
for method in ['fixed_pikan','ra_pikan']:
    records=[]
    for seed in seeds:
        p=B/'diagnostics'/f'duffing_symbolic_{method}_seed{seed}.csv';g=rows(p);records.extend(g)
        sources.append({'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p)})
    assert len(records)==1200
    symbolic.append({'method':method,'edges':len(records),'r2_at_least_0_9':sum(float(x['r2'])>=.9 for x in records)})
assert [x['r2_at_least_0_9'] for x in symbolic]==[208,206]
receipt={'date':'2026-10-27','new_model_fits':0,'primary_record_sha256':sha(seed_path),'benchmark_groups':48,'intended_metric_rows':480,'nonfinite_outcomes_retained':sum(x['failed'] for x in summary),'summary':summary,'gini_source_files':60,'gini_seed_cycle_observations':len(gini),'gini_summary':gsummary,'symbolic_edge_counts':symbolic,'source_hashes':sources,'gini_is_diagnostic_only':True,'complete_benchmark_protocols_are_not_controlled_component_interventions':True}
(OUT/'preserved_evidence_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps({'groups':48,'gini_files':60,'gini_records':len(gini),'symbolic':symbolic,'gini_endpoint_means':[x for x in gsummary if x['method']=='ra_pikan' and x['cycle'] in [0,2]]},indent=2),flush=True)
