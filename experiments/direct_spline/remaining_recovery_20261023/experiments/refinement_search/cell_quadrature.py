"""Physical-volume quadrature and weighted nonlinear least squares."""
import time
import numpy as np
from scipy.special import roots_legendre
from scipy.linalg import lstsq
from experiments.refinement_search.operator_enrichment import objective, RCOND


def cell_rule(breaks,order=8):
    z,w=roots_legendre(order)
    def axis(edges):
        h=np.diff(edges)
        return ((edges[:-1,None]+edges[1:,None])/2+h[:,None]*z/2).ravel(),(h[:,None]*w/2).ravel()
    t,tw=axis(np.linspace(0,1,9));x,xw=axis(2*np.asarray(breaks)-1)
    tt,xx=np.meshgrid(t,x,indexing='ij')
    return np.column_stack([tt.ravel(),xx.ravel()]),np.outer(tw,xw).ravel()/2


def weighted_objective(data,space,c,weights,jacobian=False):
    out=objective(data,space,c,jacobian)
    scale=np.sqrt(len(data.points)*weights)
    if not jacobian:
        out[:len(scale)]*=scale
        return out
    r,j=out;r[:len(scale)]*=scale;j[:len(scale)]*=scale[:,None]
    return r,j


def weighted_fit(data,space,weights,initial,max_steps=10):
    # Same scaling, rank cutoff, line search and tolerance as the frozen fit().
    c=initial.copy();start=time.perf_counter();history=[];reason='iteration_limit'
    for step in range(max_steps):
        r,j=weighted_objective(data,space,c,weights,True);loss=float(r@r)
        scale=np.linalg.norm(j,axis=0);scale[scale==0]=1
        dz,_,rank,_=lstsq(j/scale,-r,cond=RCOND,lapack_driver='gelsy')
        delta=dz/scale;slope=float(2*r@(j@delta));accepted=False
        for alpha in 2.**-np.arange(9):
            trial=weighted_objective(data,space,c+alpha*delta,weights);trial_loss=float(trial@trial)
            if np.isfinite(trial_loss) and trial_loss<=loss+1e-4*alpha*slope:
                c+=alpha*delta;accepted=True;break
        history.append(dict(step=step+1,before=loss,after=trial_loss if accepted else loss,alpha=float(alpha) if accepted else 0.,rank=int(rank)))
        if not accepted: reason='line_search_stalled';break
        if loss-trial_loss<=1e-8*max(loss,1e-30): reason='relative_tolerance';break
    return c,dict(seconds=time.perf_counter()-start,history=history,stop=reason)
