"""Resumable long-budget solver with the unchanged iteration50 update rules."""
import time
import numpy as np
from scipy.linalg import lstsq,svd
from experiments.refinement_search.bounded_geometry import constrained_step
from experiments.refinement_search.tangent_geometry import coordinates,direction,retract
from experiments.refinement_search.separable_geometry import rebalance
from experiments.refinement_search.operator_enrichment import RCOND


def initial_state(problem,cfg):
    edges=np.linspace(0,1,cfg['nx']+1);n1,n2=problem.shape(edges);rank=min(cfg.get('rank',5),n1,n2)
    rng=np.random.default_rng(cfg['seed']);raw=rng.normal(size=(n1,rank));raw[:,0]=1.;a=np.linalg.qr(raw)[0];b=np.zeros((n2,rank));c=np.zeros((n1,n2))
    return dict(coefficients=c,breaks=edges,temporal=a,spatial=b,cpu_seconds=0.,wall_seconds=0.)


def tangent_jets(problem,points,edges,u,perp,v):
    jets=problem.factor_jets(points,edges,u,v);cut=u.size;rank=u.shape[1];result=[]
    for j in jets:
        tail=np.einsum('ntr,tk->nkr',j[:,:cut].reshape(len(points),len(u),rank),perp).reshape(len(points),-1)
        result.append(np.column_stack([j[:,cut:],tail]))
    return result


def step(problem,cfg,state,index,fixed=None):
    edges=state['breaks'];c=state['coefficients'];a=state['temporal'];b=state['spatial'];rank=a.shape[1];timing={}
    tick=time.process_time()
    points,w=fixed if fixed is not None else problem.quadrature(edges,cfg.get('order',8))
    current=[x+y for x,y in zip(problem.base(points),problem.field(points,edges,c))]
    residual=problem.residual(points,current);root=np.sqrt(w);r=root*residual;loss=float(r@r)
    mode=cfg['representation'];detail={};u=perp=v=None
    if mode=='dense':jets=problem.dense_jets(points,edges)
    elif mode=='factor':jets=problem.factor_jets(points,edges,a,b)
    else:
        if index==0:u=a;perp=np.empty((len(a),0));v=np.zeros(b.shape);detail['singular_ratio']=None
        else:
            try:u,perp,v,s=coordinates(c,rank)
            except ValueError:return state,dict(before=loss,after=loss,stop='rank_collapse',timing={})
            detail['singular_ratio']=float(s[rank-1]/s[0])
        jets=tangent_jets(problem,points,edges,u,perp,v)
    jc=root[:,None]*problem.derivative(points,current,jets);del jets
    timing['field_and_jacobian']=time.process_time()-tick;tick=time.process_time()
    if cfg['relocate']:
        geometry=[]
        for i in range(1,len(edges)-1):
            h=1e-5*min(edges[i]-edges[i-1],edges[i+1]-edges[i]);left=edges.copy();right=edges.copy();left[i]-=h;right[i]+=h
            delta=[(y-x)/(2*h) for x,y in zip(problem.field(points,left,c),problem.field(points,right,c))]
            geometry.append(problem.derivative(points,current,delta))
        jg=root[:,None]*np.column_stack(geometry);gaps=np.minimum(np.diff(edges)[:-1],np.diff(edges)[1:]);minimum=cfg.get('min_width',1e-5)
        limits=np.maximum(0.,np.minimum(cfg.get('knot_fraction',.25)*gaps,.5*(gaps-minimum)))
        timing['geometry_derivatives']=time.process_time()-tick;tick=time.process_time()
        z,db,diagnostic=constrained_step(jc,jg,r,limits);detail.update(diagnostic);slope=float(2*r@(jc@z+jg@db))
    else:
        timing['geometry_derivatives']=0.;tick=time.process_time();scale=np.linalg.norm(jc,axis=0);scale[scale==0]=1
        dz,_,jr,_=lstsq(jc/scale,-r,cond=RCOND,lapack_driver='gelsy');z=dz/scale;db=np.zeros(len(edges)-2);slope=float(2*r@(jc@z));detail['coefficient_rank']=int(jr)
    timing['linear_solve']=time.process_time()-tick;tick=time.process_time();detail['coordinate_columns']=jc.shape[1]
    if mode=='dense':dc=z.reshape(c.shape)
    elif mode=='factor':da=z[:a.size].reshape(a.shape);dv=z[a.size:].reshape(b.shape)
    else:dc=direction(z,u,perp,v)
    accepted=False;line_evals=0
    for alpha in 2.**-np.arange(9):
        candidate=edges.copy();candidate[1:-1]+=alpha*db
        if np.min(np.diff(candidate))<cfg.get('min_width',1e-5)*(1-1e-10):continue
        if mode=='dense':cc=c+alpha*dc;aa,bb=a,b
        elif mode=='factor':aa,bb=a+alpha*da,b+alpha*dv;cc=aa@bb.T
        else:aa,bb=retract(c+alpha*dc,rank);cc=aa@bb.T
        pq,wq=fixed if fixed is not None else problem.quadrature(candidate,cfg.get('order',8))
        fields=[x+y for x,y in zip(problem.base(pq),problem.field(pq,candidate,cc))];rq=problem.residual(pq,fields);value=float(wq@(rq*rq));line_evals+=1
        if np.isfinite(value) and value<=loss+1e-4*alpha*slope:
            if mode=='factor':aa,bb=rebalance(aa,bb);cc=aa@bb.T
            accepted=True;break
    timing['line_search']=time.process_time()-tick
    new={**state,'coefficients':cc.copy(),'breaks':candidate.copy(),'temporal':aa.copy(),'spatial':bb.copy()} if accepted else state.copy()
    stop='line_search_stalled' if not accepted else 'relative_tolerance' if loss-value<=1e-8*max(loss,1e-30) else None
    return new,dict(before=loss,after=value if accepted else loss,alpha=float(alpha) if accepted else 0.,line_evaluations=line_evals,stop=stop,timing=timing,**detail)


def fit(problem,cfg,path=None,history=None,checkpoint=None):
    start=time.process_time();wall=time.perf_counter()
    path=[initial_state(problem,cfg)] if path is None else path;history=[] if history is None else history
    prior_cpu=path[-1]['cpu_seconds'];prior_wall=path[-1]['wall_seconds']
    fixed=problem.fixed_points(cfg['seed'],cfg.get('sobol_power',14)) if cfg.get('sampling','cell')=='fixed' else None
    stop='update_limit'
    for index in range(len(history),cfg.get('max_updates',1000)):
        if prior_cpu+time.process_time()-start>=cfg.get('max_cpu',1000.):stop='cpu_budget';break
        state,entry=step(problem,cfg,path[-1],index,fixed)
        state['cpu_seconds']=prior_cpu+time.process_time()-start;state['wall_seconds']=prior_wall+time.perf_counter()-wall
        entry.update(step=index+1,cpu_seconds=state['cpu_seconds']);history.append(entry);path.append(state)
        if checkpoint and (len(history)%10==0 or entry['stop']):checkpoint(path,history,'running')
        if entry['stop']:stop=entry['stop'];break
    info=dict(stop=stop,cpu_seconds=prior_cpu+time.process_time()-start,wall_seconds=prior_wall+time.perf_counter()-wall,updates=len(history))
    if checkpoint:checkpoint(path,history,stop)
    return path,history,info
