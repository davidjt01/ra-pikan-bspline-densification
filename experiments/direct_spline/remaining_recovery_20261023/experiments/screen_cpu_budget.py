"""Iteration44: prospective physical cases and process CPU accuracy curves."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags
from experiments.screen_operator_enrichment import burgers_reference
from experiments.run_revision import save_json
from experiments.refinement_search.operator_enrichment import pde
from experiments.refinement_search.nested_mesh import initial_jets
from experiments.refinement_search.budget_splines import fit_path,rule,data_for,field
OUT=ROOT/'results/refinement_search/iteration44_cpu_budget'
CASES={'allen_cahn':.035,'burgers':.0075}
MODELS={'fixed_8x16':(8,16,False),'relocated_8x16':(8,16,True),'fixed_8x32':(8,32,False),'fixed_16x32':(16,32,False)}
JOBS=[(k,m) for k in CASES for m in MODELS]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def sources():
    return [Path(__file__)]+[ROOT/p for p in ['experiments/refinement_search/budget_splines.py','experiments/refinement_search/nested_mesh.py',
        'experiments/refinement_search/operator_enrichment.py','experiments/refinement_search/cell_quadrature.py','experiments/screen_operator_enrichment.py',
        'experiments/load_revision_model.py','experiments/run_revision.py']]+sorted((ROOT/'src').glob('*.py'))
def source_hash(): return hashlib.sha256(b''.join(p.read_bytes() for p in sources())).hexdigest()


def fit_job(kind,model):
    d=OUT/(kind+'_'+model);d.mkdir(parents=True,exist_ok=True)
    if (d/'fit_complete.json').exists(): return
    nt,nx,relocate=MODELS[model];path,info=fit_path(kind,CASES[kind],nt,nx,relocate)
    np.savez_compressed(d/'trajectory.npz',coefficients=np.stack([s['coefficients'] for s in path]),breaks=np.stack([s['breaks'] for s in path]),
                        cpu_seconds=np.array([s['cpu_seconds'] for s in path]),wall_seconds=np.array([s['wall_seconds'] for s in path]))
    save_json(d/'fit_complete.json',dict(kind=kind,parameter=CASES[kind],model=model,fit=info,source_sha256=source_hash(),
              trajectory_sha256=sha(d/'trajectory.npz'),reference_used_for_fitting=False,n_coefficients=(nt+3)*(nx+3),n_geometry=nx-1 if relocate else 0,
              n_quadrature=nt*nx*64))
    print(kind,model,'fit',info['stop'],'cpu',info['cpu_seconds'],flush=True)


def make_reference(kind):
    d=OUT/'references';d.mkdir(exist_ok=True)
    if (d/(kind+'.json')).exists(): return
    t=np.linspace(0,1,101);x=np.linspace(-1,1,1025);tt,xx=np.meshgrid(t,x,indexing='ij');points=np.column_stack([tt.ravel(),xx.ravel()]);parameter=CASES[kind]
    if kind=='burgers':
        coarse=burgers_reference(points,nu=parameter,nodes=256);fine=burgers_reference(points,nu=parameter,nodes=512)
        description='Cole-Hopf Gauss-Hermite 256/512'
    else:
        def solve(nx):
            xp=np.linspace(-1,1,nx);dx=xp[1]-xp[0]
            def rhs(_,u):
                r=np.zeros_like(u);r[1:-1]=parameter**2*(u[2:]-2*u[1:-1]+u[:-2])/dx**2+u[1:-1]-u[1:-1]**3;return r
            solution=solve_ivp(rhs,(0,1),xp*xp*np.cos(np.pi*xp),t_eval=t,method='BDF',rtol=1e-10,atol=1e-12,
                               jac_sparsity=diags([np.ones(nx-1),np.ones(nx),np.ones(nx-1)],[-1,0,1]))
            if not solution.success: raise RuntimeError(solution.message)
            return np.array([np.interp(x,xp,u) for u in solution.y.T]).ravel()
        coarse=solve(2049);fine=solve(4097);description='Centered FD and BDF 2049/4097'
    weights=np.ones(tt.shape);weights[[0,-1],:]*=.5;weights[:,[0,-1]]*=.5;weights=weights.ravel()
    np.savez_compressed(d/(kind+'.npz'),points=points,target=fine,weights=weights)
    save_json(d/(kind+'.json'),dict(method=description,relative_difference=float(np.sqrt(np.sum(weights*(coarse-fine)**2)/np.sum(weights*fine*fine))),
              max_difference=float(np.max(np.abs(coarse-fine))),sha256=sha(d/(kind+'.npz'))))


def evaluate_job(kind,model):
    d=OUT/(kind+'_'+model)
    if (d/'result.json').exists(): return
    fitted=json.loads((d/'fit_complete.json').read_text());path=np.load(d/'trajectory.npz');reference=np.load(OUT/'references'/(kind+'.npz'))
    refcheck=json.loads((OUT/'references'/(kind+'.json')).read_text());points=reference['points'];target=reference['target'];weights=reference['weights'];nt,nx,_=MODELS[model];base=initial_jets(points,kind)[0];rows={};cache={}
    for budget in [2,5,10,20]:
        index=int(np.flatnonzero(path['cpu_seconds']<=budget)[-1])
        if index not in cache:
            c=path['coefficients'][index];breaks=path['breaks'][index];prediction=base.copy()
            for first in range(0,len(points),2048):
                batch=points[first:first+2048];prediction[first:first+len(batch)]+=field(batch,nt,breaks,c)[0]
            metrics=dict(relative_l2=float(np.sqrt(np.sum(weights*(prediction-target)**2)/np.sum(weights*target**2))))
            for order in [8,12]:
                pq,wq=rule(nt,breaks,order);data=data_for(kind,CASES[kind],pq)
                metrics['cell'+str(order)+'_pde_mse']=float(wq@(pde(data,[u+v for u,v in zip(data.parent,field(pq,nt,breaks,c))])**2))
            metrics['integration_relative_difference']=abs(metrics['cell8_pde_mse']-metrics['cell12_pde_mse'])/max(metrics['cell12_pde_mse'],1e-30)
            for label,edge,target_values in [('ic',data.initial,data.initial_target),('bc',data.boundary,data.boundary_target)]:
                metrics[label+'_max']=float(np.max(np.abs(initial_jets(edge,kind)[0]+field(edge,nt,breaks,c)[0]-target_values)))
            cache[index]=metrics
        rows[str(budget)]={**cache[index],'state_index':index,'selected_cpu_seconds':float(path['cpu_seconds'][index]),'selected_wall_seconds':float(path['wall_seconds'][index])}
    save_json(d/'result.json',dict(status='complete',**fitted,budgets=rows,reference_check=refcheck))
    print(kind,model,{k:round(v['relative_l2'],8) for k,v in rows.items()},flush=True)


def report():
    records=[json.loads(p.read_text()) for p in OUT.glob('*/result.json')];summary=dict(completed=len(records),cases={})
    for kind in CASES:
        group={r['model']:r for r in records if r['kind']==kind}
        if len(group)!=4: continue
        rows={}
        for budget in ['2','5','10','20']:
            proposed=group['relocated_8x16']['budgets'][budget];ratios={m:proposed['relative_l2']/r['budgets'][budget]['relative_l2'] for m,r in group.items() if m!='relocated_8x16'}
            rows[budget]=dict(errors={m:r['budgets'][budget]['relative_l2'] for m,r in group.items()},relocated_ratios=ratios,
                             practical_gate=bool(all(v<=.7 for v in ratios.values()) and proposed['integration_relative_difference']<=.05 and max(proposed['ic_max'],proposed['bc_max'])<=1e-10))
        summary['cases'][kind]=rows
    summary['advance']=len(records)==8 and all(rows[b]['practical_gate'] for rows in summary['cases'].values() for b in ['10','20'])
    save_json(OUT/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--model');p.add_argument('--phase',choices=['fit','evaluate']);p.add_argument('--workers',type=int,default=4);p.add_argument('--threads',type=int,default=2);p.add_argument('--report',action='store_true');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.report: report();return
    if a.phase:
        try: (fit_job if a.phase=='fit' else evaluate_job)(a.kind,a.model)
        except Exception as exc:
            d=OUT/(a.kind+'_'+a.model);d.mkdir(parents=True,exist_ok=True);save_json(d/('failure_'+a.phase+'.json'),dict(error=str(exc),traceback=traceback.format_exc()));raise
        return
    protocol=ROOT.parent/'paper_eswa/CPU_BUDGET_PROTOCOL.md';manifest=dict(source_sha256=source_hash(),protocol_sha256=sha(protocol),jobs=JOBS,workers=a.workers,threads=a.threads)
    if (OUT/'manifest.json').exists():
        if json.dumps(json.loads((OUT/'manifest.json').read_text()),sort_keys=True)!=json.dumps(manifest,sort_keys=True): raise RuntimeError('Frozen manifest mismatch')
    else:
        save_json(OUT/'manifest.json',manifest);(OUT/'frozen_protocol.md').write_bytes(protocol.read_bytes())
        for file in sources():
            dest=OUT/'source_snapshot'/file.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(file.read_bytes())
    env=os.environ.copy();env.update(OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads))
    def launch(job,phase):
        kind,model=job
        with (OUT/(kind+'_'+model+'.log')).open('a') as log:
            return subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--kind',kind,'--model',model,'--phase',phase],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        codes=[f.result() for f in as_completed([pool.submit(launch,j,'fit') for j in JOBS])]
    if any(codes): raise RuntimeError('Fit failures preserved; no reference evaluation')
    for kind in CASES: make_reference(kind)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        codes=[f.result() for f in as_completed([pool.submit(launch,j,'evaluate') for j in JOBS])]
    if any(codes): raise RuntimeError('Evaluation failures preserved')
    report()


if __name__=='__main__': main()
