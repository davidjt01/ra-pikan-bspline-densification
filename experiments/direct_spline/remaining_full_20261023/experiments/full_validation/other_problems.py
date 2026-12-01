"""Exact-condition spline adapters for advection and scalar Duffing."""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import BSpline
from scipy.special import roots_legendre
from scipy.stats import qmc
from experiments.refinement_search.nested_mesh import knots
from experiments.refinement_search.operator_enrichment import univariate


def axis_rule(edges,order):
    z,w=roots_legendre(order);h=np.diff(edges)
    return ((edges[:-1,None]+edges[1:,None])/2+h[:,None]*z/2).ravel(),(h[:,None]*w/2).ravel()


def outer(a,b):return (a[:,:,None]*b[:,None,:]).reshape(len(a),-1)


@dataclass
class Advection:
    parameter:float=100.
    nt:int=8
    kind:str='adv_diff'

    def shape(self,edges):return (self.nt+1,len(edges)+2)
    def ay(self,y):
        n=self.nt+3;transform=np.zeros((n,n-2));transform[0,0]=transform[1,0]=1
        for i in range(2,n-2):transform[i,i-1]=1
        transform[-2,-1]=transform[-1,-1]=1
        return [univariate(y,self.nt,d)@transform for d in range(3)]
    def ax(self,x,edges):
        spline=BSpline(knots(edges),np.eye(len(edges)+2),3);raw=[spline(x,nu=d) for d in range(3)];e=x*(1-x)
        ax=[e[:,None]*raw[0],(1-2*x)[:,None]*raw[0]+e[:,None]*raw[1],-2*raw[0]+2*(1-2*x)[:,None]*raw[1]+e[:,None]*raw[2]]
        return ax
    def axes(self,points,edges):
        # Internally coordinates are (y,x), so knot motion acts on physical x.
        return self.ay(points[:,0]),self.ax(points[:,1],edges)
    def quadrature(self,edges,order=8):
        y,wy=axis_rule(np.linspace(0,1,self.nt+1),order);x,wx=axis_rule(edges,order);yy,xx=np.meshgrid(y,x,indexing='ij')
        return np.column_stack([yy.ravel(),xx.ravel()]),np.outer(wy,wx).ravel()
    def fixed_points(self,seed,power=14):
        p=qmc.Sobol(2,scramble=True,seed=seed).random_base2(power);return p,np.full(len(p),1/len(p))
    def base(self,points):
        z=np.zeros(len(points));return [points[:,1].copy(),z.copy(),z.copy(),np.ones(len(points)),z.copy()]
    def field(self,points,edges,c):
        y,x=points.T;nx=int(np.count_nonzero(y==y[0]));ya=y[::nx];xa=x[:nx]
        if len(y)%nx==0 and np.array_equal(y,np.repeat(ya,nx)) and np.array_equal(x,np.tile(xa,len(ya))):
            ay,ax=self.ay(ya),self.ax(xa,edges)
            return [(ay[i]@c@ax[j].T).ravel() for i,j in [(0,0),(1,0),(2,0),(0,1),(0,2)]]
        ay,ax=self.axes(points,edges)
        return [np.sum((ay[i]@c)*ax[j],axis=1) for i,j in [(0,0),(1,0),(2,0),(0,1),(0,2)]]
    def dense_jets(self,points,edges):
        ay,ax=self.axes(points,edges);return [outer(ay[i],ax[j]) for i,j in [(0,0),(1,0),(2,0),(0,1),(0,2)]]
    def factor_jets(self,points,edges,a,b):
        ay,ax=self.axes(points,edges);return [np.column_stack([outer(ay[i],ax[j]@b),outer(ax[j],ay[i]@a)]) for i,j in [(0,0),(1,0),(2,0),(0,1),(0,2)]]
    def residual(self,points,jets):return jets[3]-(jets[2]+jets[4])/self.parameter
    def derivative(self,points,current,delta):return self.residual(points,delta)
    def conditions(self,edges,c):
        line=np.linspace(0,1,257);lr=np.vstack([np.column_stack([line,line*0]),np.column_stack([line,line*0+1])]);tb=np.vstack([np.column_stack([line*0,line]),np.column_stack([line*0+1,line])])
        return dict(ic_max=0.,ic_applicable=False,bc_max=float(np.max(np.abs(self.field(lr,edges,c)[0]))),neumann_max=float(np.max(np.abs(self.field(tb,edges,c)[1]))))


@dataclass
class Duffing:
    nt:int=1
    parameter:float=10.
    kind:str='duffing'
    delta:float=.5
    alpha:float=1.
    beta:float=.1
    gamma:float=.3
    omega:float=1.2

    def shape(self,edges):return (1,len(edges)+2)
    def jets(self,points,edges):
        s=points[:,0];T=self.parameter;spline=BSpline(knots(edges),np.eye(len(edges)+2),3);raw=[spline(s,nu=d) for d in range(3)]
        return [s[:,None]**2*raw[0],(2*s[:,None]*raw[0]+s[:,None]**2*raw[1])/T,(2*raw[0]+4*s[:,None]*raw[1]+s[:,None]**2*raw[2])/T**2]
    def quadrature(self,edges,order=8):
        s,w=axis_rule(edges,order);return s[:,None],w
    def fixed_points(self,seed,power=14):
        p=qmc.Sobol(1,scramble=True,seed=seed).random_base2(power);return p,np.full(len(p),1/len(p))
    def base(self,points):return [np.ones(len(points)),np.zeros(len(points)),np.zeros(len(points))]
    def field(self,points,edges,c):return [j@c.ravel() for j in self.jets(points,edges)]
    def dense_jets(self,points,edges):return self.jets(points,edges)
    def factor_jets(self,points,edges,a,b):return [np.column_stack([j@b,j*a[0,0]]) for j in self.jets(points,edges)]
    def residual(self,points,jets):
        u,ut,utt=jets;return utt+self.delta*ut+self.alpha*u+self.beta*u**3-self.gamma*np.cos(self.omega*self.parameter*points[:,0])
    def derivative(self,points,current,delta):
        u=current[0];du,dt,dtt=delta
        if du.ndim==2:u=u[:,None]
        return dtt+self.delta*dt+(self.alpha+3*self.beta*u*u)*du
    def conditions(self,edges,c):
        j=self.field(np.zeros((1,1)),edges,c)
        return dict(ic_max=abs(float(j[0][0])),ic_velocity_max=abs(float(j[1][0])),bc_max=0.,bc_applicable=False)


def factory(kind,nt=8,**kwargs):return (Advection if kind=='adv_diff' else Duffing)(kind=kind,nt=nt,**kwargs)
