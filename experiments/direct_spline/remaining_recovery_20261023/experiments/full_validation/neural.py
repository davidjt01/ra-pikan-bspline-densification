"""Common-condition neural competitors; reference-free training and resumable work."""
import copy, time
import numpy as np
import torch
from scipy.stats import qmc
from src.models import MLPPINN, BSplinePIKAN, ChebyPIKAN


def model_for(cfg):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(cfg['seed'])
    dim = 1 if cfg['problem']['kind'] == 'duffing' else 2
    if cfg['model'].startswith('mlp'):
        return MLPPINN([dim, 64, 64, 64, 1])
    if cfg['model'] == 'cheby_fixed':
        return ChebyPIKAN([dim, 10, 10, 1], degree=5)
    return BSplinePIKAN([dim, 10, 10, 1], grid_size=5,
                        spline_order=3, grid_range=(-1.5, 1.5))


def point_set(case, seed, power):
    dim = 1 if case['kind'] == 'duffing' else 2
    points = qmc.Sobol(dim, scramble=True, seed=seed).random_base2(power)
    if case['kind'] in ('allen_cahn', 'burgers'):
        points[:, 1] = 2 * points[:, 1] - 1
    return torch.tensor(points, dtype=torch.float64)


def field(model, points, case):
    kind = case['kind']
    if kind == 'duffing':
        return 1 + points[:, :1] ** 2 * model(points)
    a, x = points[:, :1], points[:, 1:2]
    if kind == 'adv_diff':
        # cos(pi*y) makes both horizontal normal derivatives exactly zero.
        return x + x * (1 - x) * model(torch.cat([torch.cos(torch.pi*a), x], 1))
    h = x*x*torch.cos(torch.pi*x) if kind == 'allen_cahn' else -torch.sin(torch.pi*x)
    return h + a * (1-x*x) * model(points)


def residual(model, points, case):
    p = points.detach().requires_grad_(True)
    u = field(model, p, case)
    d = torch.autograd.grad(u.sum(), p, create_graph=True)[0]
    kind = case['kind']
    if kind == 'duffing':
        dd = torch.autograd.grad(d[:, 0].sum(), p, create_graph=True)[0][:, :1]
        T = case['parameter']
        return dd/T**2 + .5*d/T + u + .1*u**3 - .3*torch.cos(1.2*T*p)
    xx = torch.autograd.grad(d[:, 1].sum(), p, create_graph=True)[0][:, 1:2]
    if kind == 'adv_diff':
        yy = torch.autograd.grad(d[:, 0].sum(), p, create_graph=True)[0][:, :1]
        return d[:, 1:2] - (xx+yy)/case['parameter']
    if kind == 'allen_cahn':
        return d[:, :1] - case['parameter']**2*xx + case.get('reaction', 1.)*(u**3-u)
    return d[:, :1] + u*d[:, 1:2] - case['parameter']*xx


def loss_gradient(model, points, case, batch=256):
    """Exact full-sample gradient accumulated in memory-bounded chunks."""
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


def rad_points(model, cfg, rng, event):
    candidates = point_set(cfg['problem'], cfg['seed']+100000+event, cfg['candidate_power'])
    values = np.concatenate([residual(model, c, cfg['problem']).detach().abs().numpy().ravel()
                             for c in candidates.split(cfg['batch'])])
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite RAD candidate residual')
    density = values/max(float(values.mean()), 1e-30)+1.
    indices = rng.choice(len(candidates), len(point_set(cfg['problem'], 0, cfg['sobol_power'])),
                         replace=False, p=density/density.sum())
    return candidates[indices].clone(), {'event': event, 'candidate_count': len(candidates),
                                        'max_residual': float(values.max())}


def train(cfg, previous=None, checkpoint=None, stop_after_adam=None):
    cpu0, wall0 = time.process_time(), time.perf_counter()
    model = model_for(cfg)
    adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=1, max_eval=25,
                            history_size=30, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-9, tolerance_change=1e-12)
    rng = np.random.default_rng(cfg['seed']+200000)
    state = dict(adam_updates=0, lbfgs_calls=0, closure_calls=0, phase='adam',
                 cpu_seconds=0., wall_seconds=0., history=[], rad_events=[], snapshots={})
    points = point_set(cfg['problem'], cfg['seed'], cfg['sobol_power'])
    if previous is not None:
        state = copy.deepcopy(previous)
        model.load_state_dict(state.pop('model_state'))
        adam.load_state_dict(state.pop('adam_state'))
        lbfgs.load_state_dict(state.pop('lbfgs_state'))
        points = state.pop('points')
        rng.bit_generator.state = state.pop('numpy_rng_state')
    cpu_offset, wall_offset = state['cpu_seconds'], state['wall_seconds']
    def clocks():
        return cpu_offset+time.process_time()-cpu0, wall_offset+time.perf_counter()-wall0
    def snap(label, measured=None):
        cpu, wall = measured or clocks()
        state['snapshots'][label] = dict(state_dict=copy.deepcopy(model.state_dict()),
            cpu_seconds=cpu, wall_seconds=wall, adam_updates=state['adam_updates'],
            lbfgs_calls=state['lbfgs_calls'], closure_calls=state['closure_calls'])
    def sample_budgets():
        cpu, wall = clocks()
        for budget in [20, 100, 300, 1000]:
            if cpu <= budget:
                snap('cpu_'+str(budget), (cpu, wall))
    def export():
        cpu, wall = clocks()
        return copy.deepcopy({**state, 'cpu_seconds': cpu, 'wall_seconds': wall,
            'model_state': model.state_dict(), 'adam_state': adam.state_dict(),
            'lbfgs_state': lbfgs.state_dict(), 'points': points,
            'numpy_rng_state': rng.bit_generator.state})
    if previous is None:
        snap('initial'); sample_budgets()
    while state['phase'] == 'adam' and state['adam_updates'] < cfg['adam_steps']:
        step = state['adam_updates']
        if cfg['model'] == 'mlp_rad' and step and step % cfg['rad_every'] == 0:
            event = step // cfg['rad_every']
            points, info = rad_points(model, cfg, rng, event)
            state['rad_events'].append({**info, 'adam_updates': step, 'cpu_seconds': clocks()[0]})
        adam.zero_grad(set_to_none=True)
        value = loss_gradient(model, points, cfg['problem'], cfg['batch'])
        adam.step(); state['adam_updates'] += 1
        if state['adam_updates'] % 10 == 0 or state['adam_updates'] == cfg['adam_steps']:
            state['history'].append(dict(phase='adam', update=state['adam_updates'],
                loss_before_update=value, cpu_seconds=clocks()[0]))
            sample_budgets()
        if state['adam_updates'] in [2000, 3000, 10000, cfg['adam_steps']]:
            snap('adam_'+str(state['adam_updates']))
        if checkpoint and state['adam_updates'] % 100 == 0:
            checkpoint(export())
        if cfg.get('max_cpu') and clocks()[0] >= cfg['max_cpu']:
            state['phase']='complete';state['stop']='isolated_cpu_budget';break
        if stop_after_adam and state['adam_updates'] >= stop_after_adam:
            return export()
    if state['phase'] == 'adam':
        state['phase'] = 'lbfgs'
        if checkpoint: checkpoint(export())
    while state['phase'] == 'lbfgs' and state['lbfgs_calls'] < cfg['lbfgs_steps']:
        before = torch.cat([p.detach().ravel().clone() for p in model.parameters()])
        def closure():
            lbfgs.zero_grad(set_to_none=True); state['closure_calls'] += 1
            value = loss_gradient(model, points, cfg['problem'], cfg['batch'])
            return torch.tensor(value)
        value = float(lbfgs.step(closure)); state['lbfgs_calls'] += 1
        change = float(torch.max(torch.abs(torch.cat([p.detach().ravel() for p in model.parameters()])-before)))
        state['history'].append(dict(phase='lbfgs', call=state['lbfgs_calls'], loss_before_update=value,
                                    parameter_change=change, cpu_seconds=clocks()[0]))
        sample_budgets()
        if cfg.get('max_cpu') and clocks()[0] >= cfg['max_cpu']:
            state['phase']='complete';state['stop']='isolated_cpu_budget'
        if change <= 1e-12:
            state['phase'] = 'complete'; state['stop'] = 'lbfgs_no_parameter_change'
        if checkpoint and state['lbfgs_calls'] % 10 == 0: checkpoint(export())
    state['phase'] = 'complete'; state.setdefault('stop', 'full_optimizer_budget')
    snap('terminal')
    if checkpoint: checkpoint(export())
    return export()


def predict(model, points, case, batch=2048):
    with torch.no_grad():
        return np.concatenate([field(model, c, case).numpy().ravel()
            for c in torch.tensor(points, dtype=torch.float64).split(batch)])


def conditions(model, case):
    if case['kind'] == 'duffing':
        p = torch.zeros((1, 1), requires_grad=True)
        u = field(model, p, case); v = torch.autograd.grad(u.sum(), p)[0]/case['parameter']
        return dict(ic_max=float(abs(u.detach().item()-1)), ic_velocity_max=float(abs(v.item())),
                    bc_max=0., bc_applicable=False)
    s = torch.linspace(0, 1, 257)
    if case['kind'] == 'adv_diff':
        left = torch.column_stack([s, torch.zeros_like(s)]); right = left.clone(); right[:, 1] = 1
        bottom = torch.column_stack([torch.zeros_like(s), s]).requires_grad_(True)
        top = torch.column_stack([torch.ones_like(s), s]).requires_grad_(True)
        normals = [torch.autograd.grad(field(model, p, case).sum(), p)[0][:, 0] for p in [bottom, top]]
        return dict(bc_max=max(float(field(model,left,case).detach().abs().max()),
            float((field(model,right,case).detach()-1).abs().max())),
            neumann_max=max(float(v.abs().max()) for v in normals), ic_applicable=False)
    p = torch.column_stack([torch.zeros_like(s), 2*s-1]); x = p[:, 1]
    target = x*x*torch.cos(torch.pi*x) if case['kind']=='allen_cahn' else -torch.sin(torch.pi*x)
    bc = -1. if case['kind']=='allen_cahn' else 0.
    return dict(ic_max=float((field(model,p,case).detach().ravel()-target).abs().max()),
                bc_max=max(float((field(model,torch.column_stack([s,side*torch.ones_like(s)]),case).detach()-bc).abs().max()) for side in [-1,1]))


def evaluate(model, case, reference, batch=256):
    prediction = predict(model, reference['points'], case)
    if not np.isfinite(prediction).all(): raise FloatingPointError('Nonfinite neural prediction')
    w, target = reference['weights'], reference['target']; error=prediction-target
    absolute = float(np.sqrt(w@(error*error)))
    metrics = dict(relative_l2=absolute/np.sqrt(w@(target*target)), absolute_l2=absolute,
        rmse=absolute/np.sqrt(w.sum()), sample_rmse=float(np.sqrt(np.mean(error*error))),
        mae=float(w@np.abs(error)/w.sum()), max_absolute_error=float(np.max(np.abs(error))),
        **conditions(model,case))
    if case['kind'] in ['adv_diff','duffing']:
        from experiments.full_validation.other_problems import factory
        problem = factory(**case,nt=8)
    else:
        from experiments.full_validation.parabolic import Parabolic
        problem = Parabolic(**case,nt=8)
    edges = np.linspace(0,1,33) if case['kind'] in ['adv_diff','duffing'] else np.linspace(-1,1,33)
    for order in [8,12]:
        points, weights = problem.quadrature(edges,order)
        r = np.concatenate([residual(model,c,case).detach().numpy().ravel()
            for c in torch.tensor(points,dtype=torch.float64).split(batch)])
        metrics['cell'+str(order)+'_pde_mse'] = float(weights@(r*r))
    if case['kind']=='adv_diff':
        from experiments.full_validation.other_references import region_metrics
        metrics.update(region_metrics(reference,prediction,case['parameter']))
    return metrics,prediction
