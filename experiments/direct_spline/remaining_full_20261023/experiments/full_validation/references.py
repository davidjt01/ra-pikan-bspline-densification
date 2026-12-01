"""Independent post-fit references and physical-domain metrics."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags
from experiments.screen_operator_enrichment import burgers_reference
from experiments.run_revision import save_json


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(directory,case):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);array=directory/'reference.npz';meta=directory/'reference.json'
    if meta.exists():
        record=json.loads(meta.read_text())
        if sha(array)!=record['sha256']:raise RuntimeError('Reference hash mismatch')
        return np.load(array),record
    parameter=case['parameter'];kind=case['kind'];reaction=case.get('reaction',1.)
    t=np.linspace(0,1,101);x=np.linspace(-1,1,1025);tt,xx=np.meshgrid(t,x,indexing='ij');points=np.column_stack([tt.ravel(),xx.ravel()])
    wt=np.ones(len(t))/(len(t)-1);wx=np.full(len(x),2/(len(x)-1));wt[[0,-1]]*=.5;wx[[0,-1]]*=.5;weights=np.outer(wt,wx).ravel()
    if kind=='burgers':
        orders=(512,1024) if parameter<=.001 else (256,512)
        coarse=burgers_reference(points,nu=parameter,nodes=orders[0]);fine=burgers_reference(points,nu=parameter,nodes=orders[1]);description=f'Cole-Hopf quadrature {orders}'
    else:
        grids=(4097,8193) if parameter<=.01 else (2049,4097)
        def solve(n):
            axis=np.linspace(-1,1,n);dx=axis[1]-axis[0];initial=axis*axis*np.cos(np.pi*axis);diff=parameter**2/dx**2
            def rhs(_,u):
                extended=np.r_[-1.,u,-1.]
                return diff*(extended[2:]-2*u+extended[:-2])+reaction*(u-u**3)
            def jac(_,u):return diags([np.full(n-3,diff),-2*diff+reaction*(1-3*u*u),np.full(n-3,diff)],[-1,0,1],format='csc')
            result=solve_ivp(rhs,(0.,1.),initial[1:-1],t_eval=t,method='BDF',jac=jac,rtol=1e-10,atol=1e-12)
            if not result.success:raise RuntimeError(result.message)
            values=np.column_stack([np.full(len(t),-1.),result.y.T,np.full(len(t),-1.)])
            return np.array([np.interp(x,axis,u) for u in values]).ravel()
        coarse,fine=solve(grids[0]),solve(grids[1]);description=f'Centered finite differences with analytic-Jacobian BDF {grids}'
    discrepancy=float(np.sqrt(weights@((coarse-fine)**2)/(weights@(fine*fine))))
    np.savez_compressed(array,points=points,target=fine,weights=weights)
    record=dict(method=description,relative_difference=discrepancy,max_difference=float(np.max(np.abs(coarse-fine))),case=case,sha256=sha(array))
    save_json(meta,record);return np.load(array),record


def metrics(problem,edges,c,ref):
    points,target,w=ref['points'],ref['target'],ref['weights'];prediction=problem.base(points)[0]+problem.field(points,edges,c)[0];error=prediction-target;volume=float(w.sum())
    if not np.isfinite(prediction).all():raise FloatingPointError('Nonfinite prediction')
    absolute=float(np.sqrt(w@(error*error)));relative=absolute/float(np.sqrt(w@(target*target)))
    result=dict(relative_l2=relative,absolute_l2=absolute,rmse=absolute/np.sqrt(volume),sample_rmse=float(np.sqrt(np.mean(error*error))),mae=float(w@np.abs(error)/volume),max_absolute_error=float(np.max(np.abs(error))),**problem.conditions(edges,c))
    for order in [8,12]:
        pq,wq=problem.quadrature(edges,order);rq=problem.residual(pq,[a+b for a,b in zip(problem.base(pq),problem.field(pq,edges,c))]);result[f'cell{order}_pde_mse']=float(wq@(rq*rq))
    result['integration_relative_difference']=abs(result['cell8_pde_mse']-result['cell12_pde_mse'])/max(result['cell12_pde_mse'],1e-30)
    return result,prediction
