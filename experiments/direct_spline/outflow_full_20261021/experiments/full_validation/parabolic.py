"""Parabolic problem adapter; no numerical reference is used here."""
from dataclasses import dataclass
import numpy as np
from scipy.stats import qmc
from experiments.refinement_search.budget_splines import rule,basis
from experiments.refinement_search.tensor_evaluation import field
from experiments.refinement_search.separable_geometry import factor_jets
from experiments.refinement_search.nested_mesh import initial_jets


@dataclass
class Parabolic:
    kind: str
    parameter: float
    reaction: float = 1.
    nt: int = 8
    amplitude: float = 1.

    def shape(self,edges):return (self.nt+3,len(edges)+2)
    def quadrature(self,edges,order=8):return rule(self.nt,edges,order)
    def fixed_points(self,seed,power=14):
        points=qmc.Sobol(2,scramble=True,seed=seed).random_base2(power);points[:,1]=2*points[:,1]-1
        return points,np.full(len(points),1/len(points))
    def base(self,points):return [self.amplitude*v for v in initial_jets(points,self.kind)]
    def field(self,points,edges,c):return field(points,self.nt,edges,c.ravel())
    def dense_jets(self,points,edges):return basis(points,self.nt,edges)
    def factor_jets(self,points,edges,a,b):return factor_jets(points,self.nt,edges,a,b)
    def residual(self,points,jets):
        u,ut,ux,uxx=jets
        return ut-self.parameter**2*uxx+self.reaction*(u**3-u) if self.kind=='allen_cahn' else ut+u*ux-self.parameter*uxx
    def derivative(self,points,current,delta):
        u,_,ux,_=current;du,dt,dx,dxx=delta
        if du.ndim==2:u=u[:,None];ux=ux[:,None]
        return dt-self.parameter**2*dxx+self.reaction*(3*u*u-1)*du if self.kind=='allen_cahn' else dt+u*dx+ux*du-self.parameter*dxx
    def conditions(self,edges,c):
        line=np.linspace(0,1,257);ic=np.column_stack([line*0,2*line-1]);bc=np.vstack([np.column_stack([line,line*0-1]),np.column_stack([line,line*0+1])])
        return dict(ic_max=float(np.max(np.abs(self.field(ic,edges,c)[0]))),bc_max=float(np.max(np.abs(self.field(bc,edges,c)[0]))))


CASES={
    'ac005':dict(kind='allen_cahn',parameter=.05),
    'burg001':dict(kind='burgers',parameter=.01),
    'ac001':dict(kind='allen_cahn',parameter=.01),
    'ac001_r5':dict(kind='allen_cahn',parameter=.01,reaction=5.),
    'burg0001':dict(kind='burgers',parameter=.001),
    'ac01':dict(kind='allen_cahn',parameter=.1),
    'burg0005':dict(kind='burgers',parameter=.005),
    'ac0035':dict(kind='allen_cahn',parameter=.035),
    'burg00075':dict(kind='burgers',parameter=.0075),
}
