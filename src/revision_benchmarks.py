"""Explicit reaction-rate Allen–Cahn variant for a literature-matched PDE."""
import numpy as np
from scipy.integrate import solve_ivp
from .benchmarks import AllenCahnBenchmark
from .pde_residuals import _grad
import torch


class ReactionAllenCahnBenchmark(AllenCahnBenchmark):
    def __init__(self,eps=.01,device="cpu",seed=42,reaction=5.):
        super().__init__(eps,device,seed)
        self.reaction=reaction

    def _compute_reference(self,n_t=100,n_x=256):
        x=np.linspace(-1,1,n_x); t=np.linspace(0,1,n_t)
        dx=x[1]-x[0]
        def rhs(time,u):
            du=np.zeros_like(u)
            du[1:-1]=self.eps**2*(u[2:]-2*u[1:-1]+u[:-2])/dx**2+self.reaction*(u[1:-1]-u[1:-1]**3)
            return du
        sol=solve_ivp(rhs,(0,1),x*x*np.cos(np.pi*x),t_eval=t,rtol=1e-8,atol=1e-10)
        if not sol.success:raise RuntimeError(sol.message)
        tg,xg=np.meshgrid(t,x,indexing="ij")
        return tg,xg,sol.y.T

    def pde_residual(self,model,t,x):
        u=model(torch.cat([t,x],dim=1))
        ut=_grad(u,t);ux=_grad(u,x);uxx=_grad(ux,x)
        return (ut-self.eps**2*uxx+self.reaction*(u**3-u)).flatten()

    def test_grid(self):
        if self._ref_cache is None:
            t,x,u=self._compute_reference(100,1025)
            self._ref_cache=(torch.tensor(np.column_stack([t.ravel(),x.ravel()]),dtype=torch.float32,device=self.device),
                             torch.tensor(u.ravel(),dtype=torch.float32,device=self.device))
        return self._ref_cache
