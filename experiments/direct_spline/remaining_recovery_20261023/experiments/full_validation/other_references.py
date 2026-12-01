"""Post-fit advection/Duffing references and region-wise integral errors."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from experiments.full_validation.references import sha
from experiments.run_revision import save_json


def weights(axis):
    h=np.diff(axis);return np.r_[h[0]/2,(h[:-1]+h[1:])/2,h[-1]/2]


def reference(directory,case):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);array=directory/'reference.npz';meta=directory/'reference.json'
    if meta.exists():
        record=json.loads(meta.read_text())
        if sha(array)!=record['sha256']:raise RuntimeError('Reference hash mismatch')
        return np.load(array),record
    if case['kind']=='adv_diff':
        pe=case['parameter'];x=np.unique(np.r_[np.linspace(0,1,1025),1-5/pe*np.linspace(0,1,1025)]);y=np.linspace(0,1,65);yy,xx=np.meshgrid(y,x,indexing='ij');points=np.column_stack([yy.ravel(),xx.ravel()]);w=np.outer(weights(y),weights(x)).ravel();target=((np.exp(pe*(xx-1))-np.exp(-pe))/(1-np.exp(-pe))).ravel()
        record=dict(method='Analytic exponential; physical trapezoidal reporting weights, resolved boundary layer',relative_difference=0.,case=case,reference_values_exact=True)
    else:
        T=case['parameter'];t=np.linspace(0,T,4097)
        def solve(rtol,atol):
            def rhs(time,u):return [u[1],.3*np.cos(1.2*time)-.5*u[1]-u[0]-.1*u[0]**3]
            result=solve_ivp(rhs,(0,T),[1.,0.],t_eval=t,method='DOP853',rtol=rtol,atol=atol)
            if not result.success:raise RuntimeError(result.message)
            return result.y[0]
        coarse=solve(1e-10,1e-12);target=solve(2e-13,2e-15);points=(t/T)[:,None];w=weights(t)
        record=dict(method='DOP853, tolerances1e-10/1e-12 versus2e-13/2e-15',relative_difference=float(np.sqrt(w@((coarse-target)**2)/(w@(target*target)))),case=case)
    np.savez_compressed(array,points=points,target=target,weights=w);record['sha256']=sha(array);save_json(meta,record);return np.load(array),record


def region_metrics(ref,prediction,pe):
    points=ref['points'];x=np.unique(points[:,1]);y=np.unique(points[:,0]);err=(prediction-ref['target']).reshape(len(y),len(x));target=ref['target'].reshape(err.shape);result={}
    for name,mask in [('layer',x>=1-5/pe-1e-14),('bulk',x<=1-5/pe+1e-14)]:
        w=np.outer(weights(y),weights(x[mask]));e=err[:,mask];truth=target[:,mask]
        absolute=float(np.sqrt(np.sum(w*e*e)));den=float(np.sqrt(np.sum(w*truth*truth)))
        result[name+'_absolute_l2']=absolute;result[name+'_relative_l2']=absolute/den if den>0 else None;result[name+'_rmse']=absolute/np.sqrt(w.sum());result[name+'_max_error']=float(np.max(np.abs(e)))
    return result
