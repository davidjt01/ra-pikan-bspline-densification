"""Independent fixed-rank tangent Gauss-Newton and bounded physical knots."""
import time
import numpy as np
from scipy.linalg import svd,lstsq
from experiments.refinement_search.budget_splines import rule,data_for
from experiments.refinement_search.tensor_evaluation import field
from experiments.refinement_search.separable_geometry import factor_jets
from experiments.refinement_search.bounded_geometry import constrained_step
from experiments.refinement_search.operator_enrichment import pde,RCOND


def coordinates(c,rank):
    u,s,vh=svd(c,full_matrices=True)
    if s[rank-1]<=1e-12*s[0]:raise ValueError('rank_collapse')
    return u[:,:rank],u[:,rank:],vh[:rank].T,s


def direction(z,u,perp,v):
    cut=v.shape[0]*u.shape[1]
    result=u@z[:cut].reshape(v.shape).T
    if perp.shape[1]:result+=perp@z[cut:].reshape(perp.shape[1],u.shape[1])@v.T
    return result


def retract(c,rank):
    u,s,vh=svd(c,full_matrices=False);root=np.sqrt(np.maximum(s[:rank],0.))
    return u[:,:rank]*root,vh[:rank].T*root


def tangent_jets(points,nt,edges,u,perp,v):
    rank=u.shape[1];jets=factor_jets(points,nt,edges,u,v);cut=u.size;result=[]
    for j in jets:
        tail=np.einsum('ntr,tk->nkr',j[:,:cut].reshape(len(points),len(u),rank),perp).reshape(len(points),-1)
        result.append(np.column_stack([j[:,cut:],tail]))
    return result


def fit_path(kind,parameter,nt,nx,relocate,budget=20.,seed=42,rank=5):
    start=time.process_time();wall=time.perf_counter();rng=np.random.default_rng(seed);raw=rng.normal(size=(nt+3,rank));raw[:,0]=1.;a=np.linalg.qr(raw)[0];b=np.zeros((nx+3,rank));edges=np.linspace(0,1,nx+1)
    def state(cpu):return dict(cpu_seconds=cpu,wall_seconds=time.perf_counter()-wall,coefficients=(a@b.T).ravel().copy(),breaks=edges.copy(),temporal=a.copy(),spatial=b.copy())
    path=[state(0.)];history=[];reason='iteration_limit'
    def evaluate(new_edges,aa,bb):
        points,w=rule(nt,new_edges);data=data_for(kind,parameter,points)
        residual=pde(data,[x+y for x,y in zip(data.parent,field(points,nt,new_edges,(aa@bb.T).ravel()))])
        return float(w@(residual*residual))
    for step in range(100):
        if time.process_time()-start>=budget:reason='cpu_budget';break
        c=a@b.T
        if step==0:u=a;perp=np.empty((nt+3,0));v=np.zeros((nx+3,rank));singular_ratio=None
        else:
            try:u,perp,v,s=coordinates(c,rank)
            except ValueError:reason='rank_collapse';break
            singular_ratio=float(s[rank-1]/s[0])
        points,w=rule(nt,edges);data=data_for(kind,parameter,points)
        now=[x+y for x,y in zip(data.parent,field(points,nt,edges,c.ravel()))];value,_,ux,_=now
        bv,bt,bx,bxx=tangent_jets(points,nt,edges,u,perp,v)
        jc=bt-parameter**2*bxx+(3*value*value-1)[:,None]*bv if kind=='allen_cahn' else bt+value[:,None]*bx+ux[:,None]*bv-parameter*bxx
        jc*=np.sqrt(w)[:,None];r=np.sqrt(w)*pde(data,now);loss=float(r@r)
        if relocate:
            g=[]
            for i in range(1,len(edges)-1):
                h=1e-5*min(edges[i]-edges[i-1],edges[i+1]-edges[i]);left=edges.copy();right=edges.copy();left[i]-=h;right[i]+=h
                du,dt,dx,dxx=[(y-x)/(2*h) for x,y in zip(field(points,nt,left,c.ravel()),field(points,nt,right,c.ravel()))]
                g.append(dt-parameter**2*dxx+(3*value*value-1)*du if kind=='allen_cahn' else dt+value*dx+ux*du-parameter*dxx)
            jg=np.sqrt(w)[:,None]*np.column_stack(g);gaps=np.minimum(np.diff(edges)[:-1],np.diff(edges)[1:]);limits=np.maximum(0.,np.minimum(.25*gaps,.5*(gaps-1e-5)))
            z,db,detail=constrained_step(jc,jg,r,limits);slope=float(2*r@(jc@z+jg@db))
        else:
            scale=np.linalg.norm(jc,axis=0);scale[scale==0]=1;dz,_,jr,_=lstsq(jc/scale,-r,cond=RCOND,lapack_driver='gelsy');z=dz/scale;db=np.zeros(nx-1);slope=float(2*r@(jc@z));detail=dict(coefficient_rank=int(jr))
        dc=direction(z,u,perp,v);accepted=False
        for alpha in 2.**-np.arange(9):
            new_edges=edges.copy();new_edges[1:-1]+=alpha*db
            if np.min(np.diff(new_edges))<1e-5*(1-1e-10):continue
            aa,bb=retract(c+alpha*dc,rank);candidate_loss=evaluate(new_edges,aa,bb)
            if np.isfinite(candidate_loss) and candidate_loss<=loss+1e-4*alpha*slope:
                a,b=aa,bb;edges=new_edges;accepted=True;break
        cpu=time.process_time()-start
        history.append(dict(step=step+1,before=loss,after=candidate_loss if accepted else loss,alpha=float(alpha) if accepted else 0.,cpu_seconds=cpu,coordinate_columns=jc.shape[1],singular_ratio=singular_ratio,**detail));path.append(state(cpu))
        if not accepted:reason='line_search_stalled';break
        if loss-candidate_loss<=1e-8*max(loss,1e-30):reason='relative_tolerance';break
    return path,dict(history=history,stop=reason,cpu_seconds=time.process_time()-start,wall_seconds=time.perf_counter()-wall)
