"""Fixed reference audit: reaction-one AC .05/.1, 513/1025 nodes, BDF 1e-10/1e-12.

Evaluate all ten saved fixed/hybrid/uniform RAR-D predictions at their existing
queries. Check the stored 256-node reference by a separate RK45 reconstruction.
No parameter, model state, training objective or experiment source is changed.
This is a numerical agreement study, not a rigorous error bound.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.sparse import diags
import csv,json,time,hashlib,argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--workspace-root',type=Path,default=Path(__file__).resolve().parent.parent)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
ROOT=args.workspace_root.resolve()
OUT=args.output
OUT.mkdir(parents=True,exist_ok=True)
begin_cpu=time.process_time();begin_wall=time.perf_counter()
results=[]
def solve(eps,n,t,method,rtol,atol):
    x=np.linspace(-1,1,n);dx=x[1]-x[0];c=eps*eps/(dx*dx)
    u0=x*x*np.cos(np.pi*x)
    started_cpu=time.process_time();started_wall=time.perf_counter()
    def rhs(time_,y):
        if time.process_time()-begin_cpu>120:raise TimeoutError('Reference audit CPU ceiling reached')
        full=np.r_[-1.,y,-1.]
        return c*(full[2:]-2*full[1:-1]+full[:-2])+y-y**3
    def jac(time_,y):return diags([np.full(n-3,c),1-3*y*y-2*c,np.full(n-3,c)],[-1,0,1],format='csc')
    options={'jac':jac} if method=='BDF' else {}
    s=solve_ivp(rhs,(0,1),u0[1:-1],t_eval=t,method=method,rtol=rtol,atol=atol,**options)
    assert s.success,s.message
    u=np.column_stack([-np.ones(len(t)),s.y.T,-np.ones(len(t))])
    receipt={'nodes':n,'method':method,'rtol':rtol,'atol':atol,'nfev':s.nfev,
             'cpu_seconds':time.process_time()-started_cpu,
             'wall_seconds':time.perf_counter()-started_wall}
    return x,u,receipt
for eps,campaign,suite in [(.05,'controlled','core'),(.1,'followup','extended')]:
    base=ROOT/'results'/campaign
    records=list(csv.DictReader((base/'reports'/suite/'runs.csv').open(encoding='utf-8')))
    chosen=[r for r in records if r['benchmark']=='allen_cahn' and float(r['parameter'])==eps
      and r['model']=='bspline' and r['sampling']=='rar_d' and r['schedule'] in ['fixed','hybrid','uniform']]
    assert len(chosen)==30 and all(r['status']=='complete' for r in chosen)
    first=chosen[0]
    with np.load(base/'runs'/first['run_id']/'predictions.npz',allow_pickle=False) as z:
        pts=np.array(z['pts']);stored=np.asarray(z['ref'],dtype=float)
    ts,ti=np.unique(pts[:,0].astype(float),return_inverse=True)
    xs,xi=np.unique(pts[:,1].astype(float),return_inverse=True)
    original=stored.reshape(-1)
    runs=[];fields={}
    for n,method,rtol,atol in [(256,'RK45',1e-6,1e-8),(513,'BDF',1e-10,1e-12),(1025,'BDF',1e-10,1e-12)]:
        x,u,receipt=solve(eps,n,ts,method,rtol,atol)
        projected=CubicSpline(x,u,axis=1)(xs)[ti,xi]
        fields[n]=projected;runs.append(receipt)
        np.savez_compressed(OUT/f'reference_ac_{eps:g}_{n}.npz',pts=pts,ref=projected)
    fine=fields[1025]
    comparisons={}
    for name,a,b in [('stored_vs_reconstructed_256',original,fields[256]),
                     ('stored_vs_1025',original,fine),('513_vs_1025',fields[513],fine)]:
        comparisons[name]={'relative_l2':float(np.linalg.norm(a-b)/np.linalg.norm(b)),
                            'maximum':float(np.max(np.abs(a-b)))}
    assert comparisons['stored_vs_reconstructed_256']['maximum']<2e-6
    endpoint_metrics=[]
    for r in chosen:
        with np.load(base/'runs'/r['run_id']/'predictions.npz',allow_pickle=False) as z:
            assert np.array_equal(pts,z['pts'])
            assert np.array_equal(stored,z['ref'])
            pred=np.asarray(z['pred'],dtype=float)
        e=pred-fine
        endpoint_metrics.append({'run_id':r['run_id'],'seed':int(r['seed']),'schedule':r['schedule'],
          'relative_l2':float(np.linalg.norm(e)/np.linalg.norm(fine)),'maximum':float(np.max(np.abs(e)))})
    med={m:{metric:float(np.median([r[metric] for r in endpoint_metrics if r['schedule']==m]))
            for metric in ['relative_l2','maximum']} for m in ['fixed','hybrid','uniform']}
    paired={}
    for metric in ['relative_l2','maximum']:
        fixed={r['seed']:r[metric] for r in endpoint_metrics if r['schedule']=='fixed'}
        hybrid={r['seed']:r[metric] for r in endpoint_metrics if r['schedule']=='hybrid'}
        paired[metric]={'hybrid_vs_fixed_wins':sum(hybrid[k]<fixed[k] for k in fixed),
                       'reduction_in_group_median_percent':100*(1-med['hybrid'][metric]/med['fixed'][metric])}
    result={'epsilon':eps,'references':runs,'agreement':comparisons,'finer_reference_medians':med,
            'paired_comparisons':paired,'all_saved_endpoint_metrics':endpoint_metrics}
    results.append(result)
    print(json.dumps({k:result[k] for k in ['epsilon','agreement','finer_reference_medians','paired_comparisons']}),flush=True)
receipt={'date':'2026-10-27','settings':results,'cpu_seconds':time.process_time()-begin_cpu,
         'wall_seconds':time.perf_counter()-begin_wall,'cpu_ceiling_seconds':120,
         'new_model_fits':0,'training_states_changed':False,'frozen_experiment_outputs_changed':False,
         'cost_accounting':'Additional reference/evaluation work; not included in the frozen research-cost lower bound',
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'interpretation':'Agreement under mesh refinement and tighter time integration within finite differences; not a rigorous or discretization-independent error bound'}
(OUT/'reference_agreement_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps({'completed':True,'cpu_seconds':receipt['cpu_seconds'],'wall_seconds':receipt['wall_seconds']}),flush=True)
