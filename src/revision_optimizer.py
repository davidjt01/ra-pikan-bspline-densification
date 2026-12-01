"""Explicit normalized-index moment-transfer control inspired by Rigas et al.

This is not a reproduction of jaxKAN: our basis and Adam implementation differ.
Linear interpolation has nonnegative weights, preserving second-moment sign.
"""
from copy import deepcopy
import torch
import torch.nn.functional as F


def capture_adam(model, optimizer):
    captured={}
    for name,p in model.named_parameters():
        state=optimizer.state.get(p)
        if not state:continue
        bases=None
        if name.endswith(".coef"):
            layer=model.get_submodule(name.rsplit(".",1)[0])
            bases=layer.n_basis_per_dim()
        captured[name]=(deepcopy(state),bases)
    return captured


def restore_adam(model,captured,lr):
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    for name,p in model.named_parameters():
        if name not in captured:continue
        old,bases=captured[name]
        new={"step":old["step"].clone()}
        for field in ("exp_avg","exp_avg_sq"):
            value=old[field]
            if bases is None:
                if value.shape!=p.shape:raise ValueError("Unexpected non-spline parameter resize")
                new[field]=value.clone()
            else:
                target=model.get_submodule(name.rsplit(".",1)[0]).n_basis_per_dim()
                moments=torch.zeros_like(p)
                for d,(n_old,n_new) in enumerate(zip(bases,target)):
                    # Each edge is interpolated separately on [0,1] coefficient index.
                    curve=value[:,d,:n_old].unsqueeze(1)
                    moments[:,d,:n_new]=F.interpolate(curve,size=n_new,mode="linear",align_corners=True).squeeze(1)
                new[field]=moments
        if torch.any(new["exp_avg_sq"]<0):raise ValueError("Invalid negative second moment")
        optimizer.state[p]=new
    return optimizer
