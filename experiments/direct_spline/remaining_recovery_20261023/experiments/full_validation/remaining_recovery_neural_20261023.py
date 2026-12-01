"""Prescribed-data B1/B2/L2 neural controls; reference-free full-sample optimization."""
import copy
import time
import numpy as np
import torch
from experiments.full_validation.neural import model_for as architecture_for


def model_for(cfg):
    model = architecture_for(cfg)
    model.problem_spec = dict(cfg['problem'])
    return model


def initial(x, spec):
    if spec['kind'] == 'asymmetric_burgers':
        return (-spec.get('amplitude',1.)*torch.sin(torch.pi*x)
                +spec.get('bias',0.)*torch.cos(torch.pi*x/2)
                +spec.get('harmonic',0.)*torch.sin(2*torch.pi*x))
    if spec['kind'] == 'outflow_layer':
        return torch.zeros_like(x)
    if spec['kind'] != 'focusing_diffusion':
        raise ValueError('Unsupported equation')
    return torch.exp(-(x-spec['center'])**2/(2*spec['sigma']**2))


def boundary(t, side, spec):
    # The time-dependent Gaussian is prescribed only on the two endpoints.
    if not isinstance(side,(int,float)) or side not in (-1.,1.):
        raise ValueError('Boundary API accepts only x=-1 or x=+1')
    if spec['kind'] == 'asymmetric_burgers':
        return torch.zeros_like(t)
    if spec['kind'] == 'outflow_layer':
        return t*t if side == 1 else torch.zeros_like(t)
    if spec['kind'] != 'focusing_diffusion':
        raise ValueError('Unsupported equation')
    decay = torch.exp(-2*spec['contraction']*t)
    v = spec['sigma']**2*decay+spec['parameter']/spec['contraction']*(1-decay)
    return spec['sigma']/torch.sqrt(v)*torch.exp(-(side-spec['center'])**2/(2*v))


def field(model, points, case=None):
    spec = case if case is not None else model.problem_spec
    t, x = points[:, :1], points[:, 1:2]
    endpoints = initial(torch.tensor([-1.,1.],dtype=points.dtype,device=points.device),spec)
    lift = initial(x,spec)+(1-x)/2*(boundary(t,-1.,spec)-endpoints[0])+(1+x)/2*(boundary(t,1.,spec)-endpoints[1])
    return lift+t*(1-x*x)*model(points)


def residual(model, points, case):
    p = points.detach().requires_grad_(True)
    u = field(model,p,case)
    d = torch.autograd.grad(u.sum(),p,create_graph=True)[0]
    xx = torch.autograd.grad(d[:,1].sum(),p,create_graph=True)[0][:,1:2]
    if case['kind'] == 'asymmetric_burgers':
        return d[:,:1]+u*d[:,1:2]-case['parameter']*xx
    if case['kind'] == 'outflow_layer':
        return d[:,:1]+case['speed']*d[:,1:2]-case['parameter']*xx
    if case['kind'] != 'focusing_diffusion':
        raise ValueError('Unsupported equation')
    return d[:,:1]-case['contraction']*(p[:,1:2]-case['center'])*d[:,1:2]-case['contraction']*u-case['parameter']*xx


def loss_gradient(model, points, case, batch=256):
    total = 0.
    for chunk in points.split(batch):
        value = residual(model, chunk, case).square().sum()/len(points)
        if not torch.isfinite(value):
            raise FloatingPointError('Nonfinite neural residual loss')
        value.backward()
        total += float(value.detach())
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite neural parameter gradient')
    return total


def predict(model, points):
    with torch.no_grad():
        return np.concatenate([field(model, torch.as_tensor(p, dtype=torch.float64)).numpy().ravel()
                               for p in np.array_split(points, max(1, int(np.ceil(len(points)/2048))))])


def conditions(model):
    from experiments.full_validation.intended_regime_problems_20261020 import factory
    problem = factory(model.problem_spec)
    x, t = np.linspace(-1,1,1025), np.linspace(0,1,1001)
    ic = predict(model,np.column_stack([0*x,x]))-problem.initial(x)[0]
    bc = [predict(model,np.column_stack([t,np.full_like(t,side)]))-problem.boundary(t,side)[0] for side in (-1.,1.)]
    return dict(ic_max=float(np.max(np.abs(ic))),bc_max=float(np.max(np.abs(bc))))


def independent_strong(model, case, order):
    from numpy.polynomial.legendre import leggauss
    z, w = leggauss(order)
    def axis(edges):
        half = np.diff(edges)/2
        return (edges[:-1, None]+half[:, None]*(1+z)).ravel(), (half[:, None]*w).ravel()
    t, wt = axis(np.linspace(0, 1, 9))
    x, wx = axis(np.linspace(-1, 1, 33))
    tt, xx = np.meshgrid(t, x, indexing='ij')
    points = np.column_stack([tt.ravel(), xx.ravel()])
    weights = np.outer(wt, wx).ravel()/2
    total = 0.
    for start in range(0, len(points), 256):
        sl = slice(start, start+256)
        r = residual(model, torch.as_tensor(points[sl], dtype=torch.float64), case).detach().numpy().ravel()
        total += float(weights[sl]@(r*r))
    return total


def train(cfg, point_array, directory, began, memory_limit):
    from experiments import run_remaining_recovery_20261023 as runner
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = model_for(cfg)
    points = torch.as_tensor(point_array, dtype=torch.float64)
    adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=1, max_eval=25,
                            history_size=30, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-9, tolerance_change=1e-12)
    history, snapshots = [], {}
    adam_updates = lbfgs_calls = closure_calls = 0
    stop = 'update_limit'

    def save():
        state = copy.deepcopy(model.state_dict())
        cpu = time.process_time()  # Parameter copying is included.
        snap = dict(state_dict=state, cpu_seconds=cpu, wall_seconds=time.perf_counter()-began,
                    adam_updates=adam_updates, lbfgs_calls=lbfgs_calls, closure_calls=closure_calls)
        snapshots['terminal'] = snap
        for budget in runner.BUDGETS:
            if cpu <= budget:
                snapshots[str(budget)] = snap
        temp = directory/'neural.tmp.pt'
        torch.save(dict(snapshots=snapshots, parameters=sum(p.numel() for p in model.parameters()),
                        history=history, stop=stop), temp)
        temp.replace(directory/'neural.pt')
        runner.atomic(directory/'history.json', history)
        runner.atomic(directory/'status.json', dict(disposition='running', updates=len(history),
                      stop=stop, checkpoint_cpu_seconds=cpu))
        runner.require(runner.resource_snapshot()['process_peak_gib'] <= memory_limit, 'Worker peak memory exceeded')

    save()
    for index in range(cfg['adam_steps']):
        if time.process_time() >= cfg['max_cpu']:
            break
        adam.zero_grad(set_to_none=True)
        loss = loss_gradient(model, points, cfg['problem'], cfg['batch'])
        adam.step()
        adam_updates += 1
        history.append(dict(phase='adam', loss_before_update=loss, cpu_seconds=time.process_time()))
        if time.process_time() <= max(runner.BUDGETS) or adam_updates % 25 == 0:
            save()
    save()
    for index in range(cfg['lbfgs_steps']):
        if time.process_time() >= cfg['max_cpu']:
            stop = 'cpu_budget'
            break
        before = torch.cat([p.detach().flatten() for p in model.parameters()]).clone()
        last_loss = None
        def closure():
            nonlocal closure_calls, last_loss
            lbfgs.zero_grad(set_to_none=True)
            last_loss = loss_gradient(model, points, cfg['problem'], cfg['batch'])
            closure_calls += 1
            return torch.tensor(last_loss, dtype=torch.float64)
        lbfgs.step(closure)
        lbfgs_calls += 1
        after = torch.cat([p.detach().flatten() for p in model.parameters()])
        if not torch.isfinite(after).all():
            raise FloatingPointError('Nonfinite neural parameters')
        change = float(torch.max(torch.abs(after-before)))
        history.append(dict(phase='lbfgs', last_closure_loss=last_loss, parameter_change=change,
                            closure_calls=closure_calls, cpu_seconds=time.process_time()))
        if time.process_time() <= max(runner.BUDGETS) or lbfgs_calls % 10 == 0:
            save()
        if change <= 1e-12:
            stop = 'parameter_tolerance'
            break
    if time.process_time() >= cfg['max_cpu']:
        stop = 'cpu_budget'
    save()
    # Do not replace the last eligible snapshot with a later serialization timestamp.
    # The unchanged terminal field still has the time at which it was first saved.
    temp = directory/'neural.tmp.pt'
    torch.save(dict(snapshots=snapshots, parameters=sum(p.numel() for p in model.parameters()),
                    history=history, stop=stop), temp)
    temp.replace(directory/'neural.pt')
    runner.atomic(directory/'history.json', history)
    return history, stop
