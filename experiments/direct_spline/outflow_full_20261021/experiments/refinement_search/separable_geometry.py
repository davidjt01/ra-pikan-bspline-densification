"""Learned separable spline factors with optional bounded physical knot motion."""
import time
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import lstsq,svd
from experiments.refinement_search.nested_mesh import knots
from experiments.refinement_search.operator_enrichment import univariate,pde,RCOND
from experiments.refinement_search.budget_splines import rule,data_for,field
from experiments.refinement_search.bounded_geometry import constrained_step


def rebalance(a,b):
    u,s,vh=svd(a@b.T,full_matrices=False);r=a.shape[1];root=np.sqrt(np.maximum(s[:r],0.))
    return u[:,:r]*root,vh[:r].T*root


def factor_jets(points,nt,breaks,a,b):
    t,x=points.T;tt=univariate(t,nt);dt=univariate(t,nt,1)
    spline=BSpline(knots(breaks),np.eye(len(breaks)+2),3);xx=[spline((x+1)/2,nu=i)/2**i for i in range(3)]
    p,pt=tt@a,dt@a;q,qx,qxx=[v@b for v in xx]
    def outer(m,n): return (m[:,:,None]*n[:,None,:]).reshape(len(t),-1)
    v=np.column_stack([outer(tt,q),outer(xx[0],p)])
    vt=np.column_stack([outer(dt,q),outer(xx[0],pt)])
    vx=np.column_stack([outer(tt,qx),outer(xx[1],p)])
    vxx=np.column_stack([outer(tt,qxx),outer(xx[2],p)])
    e=t*(1-x*x)
    return [e[:,None]*v,(1-x*x)[:,None]*v+e[:,None]*vt,
            (-2*t*x)[:,None]*v+e[:,None]*vx,(-2*t)[:,None]*v+(-4*t*x)[:,None]*vx+e[:,None]*vxx]


def factor_system(data,nt,breaks,a,b,w):
    c=(a@b.T).ravel();now=[u+v for u,v in zip(data.parent,field(data.points,nt,breaks,c))];u,_,ux,_=now
    bv,bt,bx,bxx=factor_jets(data.points,nt,breaks,a,b)
    j=bt-data.parameter**2*bxx+(3*u*u-1)[:,None]*bv if data.kind=='allen_cahn' else bt+u[:,None]*bx+ux[:,None]*bv-data.parameter*bxx
    return np.sqrt(w)*pde(data,now),np.sqrt(w)[:,None]*j,now


def fit_path(kind,parameter,nt,nx,relocate,budget=20.,seed=42,rank=5):
    start=time.process_time();wall=time.perf_counter();rng=np.random.default_rng(seed);raw=rng.normal(size=(nt+3,rank));raw[:,0]=1.;a=np.linalg.qr(raw)[0];b=np.zeros((nx+3,rank));breaks=np.linspace(0,1,nx+1)
    def state(cpu): return dict(cpu_seconds=cpu,wall_seconds=time.perf_counter()-wall,coefficients=(a@b.T).ravel().copy(),breaks=breaks.copy(),temporal=a.copy(),spatial=b.copy())
    path=[state(0.)];history=[];reason='iteration_limit'
    def evaluate(edges,aa,bb):
        points,w=rule(nt,edges);data=data_for(kind,parameter,points);r=np.sqrt(w)*pde(data,[u+v for u,v in zip(data.parent,field(points,nt,edges,(aa@bb.T).ravel()))]);return float(r@r)
    for step in range(100):
        if time.process_time()-start>=budget: reason='cpu_budget';break
        points,w=rule(nt,breaks);data=data_for(kind,parameter,points);r,jc,now=factor_system(data,nt,breaks,a,b,w);loss=float(r@r);detail={}
        if relocate:
            u,_,ux,_=now;c=(a@b.T).ravel();g=[]
            for i in range(1,len(breaks)-1):
                h=1e-5*min(breaks[i]-breaks[i-1],breaks[i+1]-breaks[i]);left=breaks.copy();right=breaks.copy();left[i]-=h;right[i]+=h
                du,dt,dx,dxx=[(v-u)/(2*h) for u,v in zip(field(points,nt,left,c),field(points,nt,right,c))]
                g.append(dt-parameter**2*dxx+(3*now[0]*now[0]-1)*du if kind=='allen_cahn' else dt+now[0]*dx+ux*du-parameter*dxx)
            jg=np.sqrt(w)[:,None]*np.column_stack(g);gaps=np.minimum(np.diff(breaks)[:-1],np.diff(breaks)[1:]);limits=np.maximum(0.,np.minimum(.25*gaps,.5*(gaps-1e-5)))
            dc,db,detail=constrained_step(jc,jg,r,limits);slope=float(2*r@(jc@dc+jg@db))
        else:
            scale=np.linalg.norm(jc,axis=0);scale[scale==0]=1;dz,_,jr,_=lstsq(jc/scale,-r,cond=RCOND,lapack_driver='gelsy');dc=dz/scale;db=np.zeros(nx-1);slope=float(2*r@(jc@dc));detail={'coefficient_rank':int(jr)}
        da=dc[:a.size].reshape(a.shape);dv=dc[a.size:].reshape(b.shape);accepted=False
        for alpha in 2.**-np.arange(9):
            edges=breaks.copy();edges[1:-1]+=alpha*db
            if np.min(np.diff(edges))<1e-5*(1-1e-10): continue
            aa,bb=a+alpha*da,b+alpha*dv;value=evaluate(edges,aa,bb)
            if np.isfinite(value) and value<=loss+1e-4*alpha*slope:
                a,b=rebalance(aa,bb);breaks=edges;accepted=True;break
        cpu=time.process_time()-start;history.append(dict(step=step+1,before=loss,after=value if accepted else loss,alpha=float(alpha) if accepted else 0.,cpu_seconds=cpu,**detail));path.append(state(cpu))
        if not accepted: reason='line_search_stalled';break
        if loss-value<=1e-8*max(loss,1e-30): reason='relative_tolerance';break
    return path,dict(history=history,stop=reason,cpu_seconds=time.process_time()-start,wall_seconds=time.perf_counter()-wall)
