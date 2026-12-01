"""General tensor resolution and process-CPU-limited fit path; no neural parent."""
import time
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import lstsq
from scipy.special import roots_legendre
from experiments.refinement_search.nested_mesh import knots,initial_jets
from experiments.refinement_search.operator_enrichment import univariate,TrainingData,Space,pde,RCOND
from experiments.refinement_search.cell_quadrature import weighted_objective


def rule(nt,breaks,order=8):
    z,w=roots_legendre(order)
    def axis(edges):
        h=np.diff(edges)
        return ((edges[:-1,None]+edges[1:,None])/2+h[:,None]*z/2).ravel(),(h[:,None]*w/2).ravel()
    t,tw=axis(np.linspace(0,1,nt+1));x,xw=axis(2*breaks-1);tt,xx=np.meshgrid(t,x,indexing='ij')
    return np.column_stack([tt.ravel(),xx.ravel()]),np.outer(tw,xw).ravel()/2


def data_for(kind,parameter,points):
    cond=np.linspace(0,1,33);ic=np.column_stack([cond*0,2*cond-1]);bc=np.vstack([np.column_stack([cond,cond*0-1]),np.column_stack([cond,cond*0+1])])
    iv=initial_jets(ic,kind)[0];bv=np.full(len(bc),-1. if kind=='allen_cahn' else 0.)
    return TrainingData(kind,parameter,points,ic,bc,iv,bv,initial_jets(points,kind),iv,initial_jets(bc,kind)[0])


def basis(points,nt,breaks,jets=True):
    t,x=points.T;s=BSpline(knots(breaks),np.eye(len(breaks)+2),3)
    tt=univariate(t,nt);xx=[s((x+1)/2,nu=i)/2**i for i in range(3 if jets else 1)]
    outer=lambda a,b:(a[:,:,None]*b[:,None,:]).reshape(len(t),-1)
    v=outer(tt,xx[0]);e=t*(1-x*x);result=[e[:,None]*v]
    if jets:
        result.extend([(1-x*x)[:,None]*v+e[:,None]*outer(univariate(t,nt,1),xx[0]),
                       (-2*t*x)[:,None]*v+e[:,None]*outer(tt,xx[1]),
                       (-2*t)[:,None]*v+(-4*t*x)[:,None]*outer(tt,xx[1])+e[:,None]*outer(tt,xx[2])])
    return result


def field(points,nt,breaks,c):
    t,x=points.T;cc=c.reshape(nt+3,len(breaks)+2);s=BSpline(knots(breaks),np.eye(len(breaks)+2),3)
    xx=[s((x+1)/2,nu=i)/2**i for i in range(3)];tx=univariate(t,nt)@cc
    v=np.sum(tx*xx[0],axis=1);vt=np.sum((univariate(t,nt,1)@cc)*xx[0],axis=1)
    vx=np.sum(tx*xx[1],axis=1);vxx=np.sum(tx*xx[2],axis=1);e=t*(1-x*x)
    return [e*v,(1-x*x)*v+e*vt,-2*t*x*v+e*vx,-2*t*v-4*t*x*vx+e*vxx]


def fit_path(kind,parameter,nt,nx,relocate,budget=20.):
    start=time.process_time();wall=time.perf_counter();breaks=np.linspace(0,1,nx+1);c=np.zeros((nt+3)*(nx+3));path=[dict(cpu_seconds=0.,wall_seconds=0.,coefficients=c.copy(),breaks=breaks.copy())];history=[];reason='iteration_limit'
    def evaluate(b,coef,design=False):
        points,w=rule(nt,b);data=data_for(kind,parameter,points)
        if design:
            space=Space(basis(points,nt,b),basis(data.initial,nt,b,False)[0],basis(data.boundary,nt,b,False)[0])
            r,j=weighted_objective(data,space,coef,w,True);return data,w,r,j
        fields=[u+v for u,v in zip(data.parent,field(points,nt,b,coef))];r=np.sqrt(w)*pde(data,fields);return float(r@r)
    for step in range(100):
        if time.process_time()-start>=budget: reason='cpu_budget';break
        data,w,r,j=evaluate(breaks,c,True);loss=float(r@r)
        if relocate:
            now=[u+v for u,v in zip(data.parent,field(data.points,nt,breaks,c))];u,_,ux,_=now;g=[]
            for i in range(1,len(breaks)-1):
                h=1e-5*min(breaks[i]-breaks[i-1],breaks[i+1]-breaks[i]);left=breaks.copy();right=breaks.copy();left[i]-=h;right[i]+=h
                du,dt,dx,dxx=[(b-a)/(2*h) for a,b in zip(field(data.points,nt,left,c),field(data.points,nt,right,c))]
                g.append(dt-parameter**2*dxx+(3*u*u-1)*du if kind=='allen_cahn' else dt+u*dx+ux*du-parameter*dxx)
            geometry=np.sqrt(w)[:,None]*np.column_stack(g);j=np.column_stack([j,np.vstack([geometry,np.zeros((len(r)-len(w),len(g)))])])
        scale=np.linalg.norm(j,axis=0);scale[scale==0]=1;dz,_,rank,_=lstsq(j/scale,-r,cond=RCOND,lapack_driver='gelsy');delta=dz/scale
        dc=delta[:len(c)];db=delta[len(c):];trust=1.
        if relocate:
            gaps=np.diff(breaks);limits=.25*np.minimum(gaps[:-1],gaps[1:]);trust=min(1.,float(np.min(limits/np.maximum(np.abs(db),1e-30))));dc*=trust;db*=trust
        slope=float(2*r@(j@np.r_[dc,db]));accepted=False
        for alpha in 2.**-np.arange(9):
            candidate=breaks.copy()
            if relocate: candidate[1:-1]+=alpha*db
            if np.min(np.diff(candidate))<1e-5: continue
            value=evaluate(candidate,c+alpha*dc)
            if np.isfinite(value) and value<=loss+1e-4*alpha*slope:
                c+=alpha*dc;breaks=candidate;accepted=True;break
        cpu=time.process_time()-start
        history.append(dict(step=step+1,before=loss,after=value if accepted else loss,rank=int(rank),alpha=float(alpha) if accepted else 0.,trust_scale=trust,cpu_seconds=cpu))
        path.append(dict(cpu_seconds=cpu,wall_seconds=time.perf_counter()-wall,coefficients=c.copy(),breaks=breaks.copy()))
        if not accepted: reason='line_search_stalled';break
        if loss-value<=1e-8*max(loss,1e-30): reason='relative_tolerance';break
    return path,dict(history=history,stop=reason,cpu_seconds=time.process_time()-start,wall_seconds=time.perf_counter()-wall)
