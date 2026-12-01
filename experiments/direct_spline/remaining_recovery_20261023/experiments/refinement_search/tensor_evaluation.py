"""Algebraically identical field evaluation using Cartesian grid axes."""
import types
import numpy as np
from scipy.interpolate import BSpline
from experiments.refinement_search.nested_mesh import knots
from experiments.refinement_search.operator_enrichment import univariate
from experiments.refinement_search import budget_splines, bounded_geometry, separable_geometry


def field(points,nt,breaks,c):
    t,x=points.T
    if not len(t):
        return budget_splines.field(points,nt,breaks,c)
    nx=int(np.count_nonzero(t==t[0]))
    if len(t)%nx:
        return budget_splines.field(points,nt,breaks,c)
    ta=t[::nx];xa=x[:nx]
    if not (np.array_equal(t,np.repeat(ta,nx)) and np.array_equal(x,np.tile(xa,len(ta)))):
        return budget_splines.field(points,nt,breaks,c)
    cc=c.reshape(nt+3,len(breaks)+2)
    spline=BSpline(knots(breaks),np.eye(len(breaks)+2),3)
    xx=[spline((xa+1)/2,nu=i)/2**i for i in range(3)]
    tc=univariate(ta,nt)@cc;dtc=univariate(ta,nt,1)@cc
    v,vt,vx,vxx=tc@xx[0].T,dtc@xx[0].T,tc@xx[1].T,tc@xx[2].T
    tt=ta[:,None];xxx=xa[None,:];e=tt*(1-xxx*xxx)
    return [(e*v).ravel(),((1-xxx*xxx)*v+e*vt).ravel(),
            (-2*tt*xxx*v+e*vx).ravel(),(-2*tt*v-4*tt*xxx*vx+e*vxx).ravel()]


def bind(fn,**overrides):
    return types.FunctionType(fn.__code__,{**fn.__globals__,**overrides},fn.__name__,fn.__defaults__,fn.__closure__)


def fit_path(kind,parameter,nt,nx,model,budget=20.):
    if model.startswith('separable'):
        system=bind(separable_geometry.factor_system,field=field)
        fit=bind(separable_geometry.fit_path,field=field,factor_system=system)
        return fit(kind,parameter,nt,nx,'bounded' in model,budget=budget)
    fit=bind(bounded_geometry.fit_path if 'bounded' in model else budget_splines.fit_path,field=field)
    return fit(kind,parameter,nt,nx,'bounded' in model,budget=budget)
