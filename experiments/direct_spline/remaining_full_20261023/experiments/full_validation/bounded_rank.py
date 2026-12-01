"""Bounded-rank tangent/normal PDE updates; old frozen solver is unchanged."""
import time
import numpy as np
from scipy.linalg import lstsq, svd
from experiments.full_validation import solver as original
from experiments.refinement_search.bounded_geometry import constrained_step
from experiments.refinement_search.tangent_geometry import direction
from experiments.refinement_search.operator_enrichment import RCOND

RANK_RTOL = 1e-12
NORMAL_RTOL = 1e-10


def active_coordinates(c, cap):
    u, s, vh = svd(c, full_matrices=True)
    rank = min(cap, int(np.sum(s > RANK_RTOL*s[0]))) if s.size and s[0] > 0 else 0
    return u[:, :rank], u[:, rank:], vh[:rank].T, s


def normal_directions(gradient, u, v, slots):
    if slots <= 0:
        return [], []
    normal = gradient - u@(u.T@gradient)
    normal -= (normal@v)@v.T
    left, singular, right = svd(normal, full_matrices=False)
    count = min(slots, int(np.sum(singular > NORMAL_RTOL*np.linalg.norm(gradient))))
    return [np.outer(left[:,i],right[i]) for i in range(count)], singular.tolist()


def retract_bounded(c, cap):
    u, s, vh = svd(c, full_matrices=False)
    rank = min(cap, int(np.sum(s > RANK_RTOL*s[0]))) if s.size and s[0] > 0 else 0
    # Padded factors keep checkpoints stackable; active rank is logged separately.
    a=np.zeros((c.shape[0],cap));b=np.zeros((c.shape[1],cap))
    root=np.sqrt(s[:rank]);a[:,:rank]=u[:,:rank]*root;b[:,:rank]=vh[:rank].T*root
    return a,b,rank


def coefficient_gradient(problem, points, edges, current, root, residual):
    gradient=np.zeros(problem.shape(edges))
    for start in range(0,len(points),2048):
        sl=slice(start,start+2048)
        jets=problem.dense_jets(points[sl],edges)
        jd=problem.derivative(points[sl],[f[sl] for f in current],jets)
        gradient += (jd.T@(root[sl]*residual[sl])).reshape(gradient.shape)
    return gradient


def step(problem,cfg,state,index,fixed=None):
    cap=min(cfg.get('rank',5),*state['coefficients'].shape)
    if index == 0:
        new, info = original.step(problem,cfg,state,index,fixed)
        _,_,_,s=active_coordinates(new['coefficients'],cap)
        info.update(active_rank_before=0,active_rank_after=int(np.sum(s>RANK_RTOL*s[0])) if s[0]>0 else 0,
                    singular_values=s.tolist(),normal_directions=0,initial_update_unchanged=True)
        return new,info
    edges=state['breaks'];c=state['coefficients'];timing={};tick=time.process_time()
    points,w=fixed if fixed is not None else problem.quadrature(edges,cfg.get('order',8))
    current=[x+y for x,y in zip(problem.base(points),problem.field(points,edges,c))]
    root=np.sqrt(w);r=root*problem.residual(points,current);loss=float(r@r)
    u,perp,v,s=active_coordinates(c,cap);active=u.shape[1]
    if active:
        jets=original.tangent_jets(problem,points,edges,u,perp,v)
        jc=root[:,None]*problem.derivative(points,current,jets);del jets
    else:
        jc=np.empty((len(points),0))
    tangent_columns=jc.shape[1];extra=[];normal_singular=[]
    if active<cap:
        gradient=coefficient_gradient(problem,points,edges,current,root,r)
        extra,normal_singular=normal_directions(gradient,u,v,cap-active)
        if extra:
            columns=[root*problem.derivative(points,current,problem.field(points,edges,d)) for d in extra]
            jc=np.column_stack([jc,*columns])
    timing['field_and_jacobian']=time.process_time()-tick;tick=time.process_time()
    detail=dict(active_rank_before=active,singular_values=s.tolist(),normal_directions=len(extra),
                normal_singular_values=normal_singular,coordinate_columns=jc.shape[1])
    if jc.shape[1]==0:
        return state.copy(),dict(before=loss,after=loss,stop='zero_gradient',timing=timing,**detail)
    if cfg['relocate']:
        geometry=[]
        for i in range(1,len(edges)-1):
            h=1e-5*min(edges[i]-edges[i-1],edges[i+1]-edges[i]);left=edges.copy();right=edges.copy();left[i]-=h;right[i]+=h
            delta=[(y-x)/(2*h) for x,y in zip(problem.field(points,left,c),problem.field(points,right,c))]
            geometry.append(problem.derivative(points,current,delta))
        jg=root[:,None]*np.column_stack(geometry);gaps=np.minimum(np.diff(edges)[:-1],np.diff(edges)[1:])
        limits=np.maximum(0.,np.minimum(cfg.get('knot_fraction',.25)*gaps,.5*(gaps-cfg.get('min_width',1e-5))))
        timing['geometry_derivatives']=time.process_time()-tick;tick=time.process_time()
        z,db,diagnostic=constrained_step(jc,jg,r,limits);detail.update(diagnostic)
        slope=float(2*r@(jc@z+jg@db))
    else:
        timing['geometry_derivatives']=0.;tick=time.process_time()
        scale=np.linalg.norm(jc,axis=0);scale[scale==0]=1
        dz,_,jr,_=lstsq(jc/scale,-r,cond=RCOND,lapack_driver='gelsy')
        z=dz/scale;db=np.zeros(len(edges)-2);slope=float(2*r@(jc@z));detail['coefficient_rank']=int(jr)
    timing['linear_solve']=time.process_time()-tick;tick=time.process_time()
    dc=direction(z[:tangent_columns],u,perp,v) if active else np.zeros_like(c)
    for weight,matrix in zip(z[tangent_columns:],extra):
        dc += weight*matrix
    accepted=False;line_evals=0;value=loss;accepted_rank=active
    for alpha in 2.**-np.arange(9):
        candidate=edges.copy();candidate[1:-1]+=alpha*db
        if np.min(np.diff(candidate))<cfg.get('min_width',1e-5)*(1-1e-10):continue
        aa,bb,rank=retract_bounded(c+alpha*dc,cap);cc=aa@bb.T
        pq,wq=fixed if fixed is not None else problem.quadrature(candidate,cfg.get('order',8))
        fields=[x+y for x,y in zip(problem.base(pq),problem.field(pq,candidate,cc))]
        rq=problem.residual(pq,fields);value=float(wq@(rq*rq));line_evals+=1
        if np.isfinite(value) and value<=loss+1e-4*alpha*slope:
            accepted=True;accepted_rank=rank;break
    timing['line_search']=time.process_time()-tick
    new={**state,'coefficients':cc.copy(),'breaks':candidate.copy(),'temporal':aa.copy(),'spatial':bb.copy()} if accepted else state.copy()
    stop='line_search_stalled' if not accepted else 'relative_tolerance' if loss-value<=1e-8*max(loss,1e-30) else None
    return new,dict(before=loss,after=value if accepted else loss,alpha=float(alpha) if accepted else 0.,
        line_evaluations=line_evals,stop=stop,timing=timing,active_rank_after=accepted_rank,**detail)


def fit(problem,cfg,path=None,history=None,checkpoint=None):
    start=time.process_time();wall=time.perf_counter()
    path=[original.initial_state(problem,cfg)] if path is None else path
    history=[] if history is None else history
    prior_cpu=path[-1]['cpu_seconds'];prior_wall=path[-1]['wall_seconds']
    fixed=problem.fixed_points(cfg['seed'],cfg.get('sobol_power',14)) if cfg.get('sampling','cell')=='fixed' else None
    stop='update_limit'
    for index in range(len(history),cfg.get('max_updates',1000)):
        if prior_cpu+time.process_time()-start>=cfg.get('max_cpu',180.):stop='cpu_budget';break
        state,entry=step(problem,cfg,path[-1],index,fixed)
        state['cpu_seconds']=prior_cpu+time.process_time()-start;state['wall_seconds']=prior_wall+time.perf_counter()-wall
        entry.update(step=index+1,cpu_seconds=state['cpu_seconds']);history.append(entry);path.append(state)
        if checkpoint and (len(history)%10==0 or entry['stop']):checkpoint(path,history,'running')
        if entry['stop']:stop=entry['stop'];break
    info=dict(stop=stop,cpu_seconds=prior_cpu+time.process_time()-start,wall_seconds=prior_wall+time.perf_counter()-wall,updates=len(history))
    if checkpoint:checkpoint(path,history,stop)
    return path,history,info
