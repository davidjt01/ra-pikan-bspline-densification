"""Constrained geometry step, with coefficients eliminated rather than throttled."""
import time
import numpy as np
from scipy.linalg import qr,solve_triangular,lstsq
from scipy.optimize import lsq_linear
from experiments.refinement_search.budget_splines import rule,data_for,basis,field
from experiments.refinement_search.operator_enrichment import Space,pde,RCOND
from experiments.refinement_search.cell_quadrature import weighted_objective


def constrained_step(jc,jg,r,limits):
    scale=np.linalg.norm(jc,axis=0);scale[scale==0]=1
    q,upper,pivot=qr(jc/scale,mode='economic',pivoting=True);diagonal=np.abs(np.diag(upper));rank=int(np.sum(diagonal>RCOND*diagonal.max(initial=0.)))
    q=q[:,:rank];projected_g=jg-q@(q.T@jg);projected_r=r-q@(q.T@r)
    solution=lsq_linear(projected_g*limits,-projected_r,bounds=(-1.,1.),method='bvls',tol=1e-10,max_iter=100)
    if not solution.success: raise RuntimeError('Bounded geometric subproblem failed: '+solution.message)
    db=limits*solution.x;rhs=-r-jg@db
    if rank==jc.shape[1]:
        dz=np.zeros(jc.shape[1]);dz[pivot]=solve_triangular(upper[:rank,:rank],q.T@rhs);dc=dz/scale
    else:
        dz,_,_,_=lstsq(jc/scale,rhs,cond=RCOND,lapack_driver='gelsy');dc=dz/scale
    return dc,db,dict(coefficient_rank=rank,subproblem_optimality=float(solution.optimality),active_bounds=int(np.sum(solution.active_mask!=0)),
                      projected_before=float(projected_r@projected_r),predicted_after=float(np.sum((r+jc@dc+jg@db)**2)))


def fit_path(kind,parameter,nt,nx,relocate=True,budget=20.):
    if not relocate: raise ValueError('Reuse archived fixed controls instead of rerunning them')
    start=time.process_time();wall=time.perf_counter();breaks=np.linspace(0,1,nx+1);c=np.zeros((nt+3)*(nx+3))
    path=[dict(cpu_seconds=0.,wall_seconds=0.,coefficients=c.copy(),breaks=breaks.copy())];history=[];reason='iteration_limit'
    def evaluate(b,coef,design=False):
        points,w=rule(nt,b);data=data_for(kind,parameter,points)
        if design:
            space=Space(basis(points,nt,b),basis(data.initial,nt,b,False)[0],basis(data.boundary,nt,b,False)[0]);r,j=weighted_objective(data,space,coef,w,True);return data,w,r,j
        fields=[u+v for u,v in zip(data.parent,field(points,nt,b,coef))];r=np.sqrt(w)*pde(data,fields);return float(r@r)
    for step in range(100):
        if time.process_time()-start>=budget: reason='cpu_budget';break
        data,w,r,jc=evaluate(breaks,c,True);loss=float(r@r)
        now=[u+v for u,v in zip(data.parent,field(data.points,nt,breaks,c))];u,_,ux,_=now;g=[]
        for i in range(1,len(breaks)-1):
            h=1e-5*min(breaks[i]-breaks[i-1],breaks[i+1]-breaks[i]);left=breaks.copy();right=breaks.copy();left[i]-=h;right[i]+=h
            du,dt,dx,dxx=[(b-a)/(2*h) for a,b in zip(field(data.points,nt,left,c),field(data.points,nt,right,c))]
            g.append(dt-parameter**2*dxx+(3*u*u-1)*du if kind=='allen_cahn' else dt+u*dx+ux*du-parameter*dxx)
        jg=np.sqrt(w)[:,None]*np.column_stack(g);jg=np.vstack([jg,np.zeros((len(r)-len(w),len(g)))])
        gaps=np.minimum(np.diff(breaks)[:-1],np.diff(breaks)[1:]);limits=np.maximum(0.,np.minimum(.25*gaps,.5*(gaps-1e-5)))
        dc,db,detail=constrained_step(jc,jg,r,limits);slope=float(2*r@(jc@dc+jg@db));accepted=False
        for alpha in 2.**-np.arange(9):
            candidate=breaks.copy();candidate[1:-1]+=alpha*db
            if np.min(np.diff(candidate))<1e-5*(1-1e-10): continue
            value=evaluate(candidate,c+alpha*dc)
            if np.isfinite(value) and value<=loss+1e-4*alpha*slope:
                c+=alpha*dc;breaks=candidate;accepted=True;break
        cpu=time.process_time()-start
        history.append(dict(step=step+1,before=loss,after=value if accepted else loss,alpha=float(alpha) if accepted else 0.,cpu_seconds=cpu,**detail))
        path.append(dict(cpu_seconds=cpu,wall_seconds=time.perf_counter()-wall,coefficients=c.copy(),breaks=breaks.copy()))
        if not accepted: reason='line_search_stalled';break
        if loss-value<=1e-8*max(loss,1e-30): reason='relative_tolerance';break
    return path,dict(history=history,stop=reason,cpu_seconds=time.process_time()-start,wall_seconds=time.perf_counter()-wall)
