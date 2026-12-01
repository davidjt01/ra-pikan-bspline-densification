"""Evaluation-only references and PDE-only classical controls; never training."""
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags
from scipy.special import roots_hermite
from experiments.full_validation.intended_regime_problems_20261020 import factory


def grid():
    t, x = np.linspace(0, 1, 101), np.linspace(-1, 1, 1025)
    tt, xx = np.meshgrid(t, x, indexing='ij')
    wt, wx = np.ones(len(t))/100, np.ones(len(x))*2/1024
    wt[[0, -1]] *= .5
    wx[[0, -1]] *= .5
    return np.column_stack([tt.ravel(), xx.ravel()]), np.outer(wt, wx).ravel()


def cole_hopf(points, spec, order, guard=lambda: None):
    """Positive heat-kernel convolution of the period-four odd extension."""
    z, w = roots_hermite(order)
    keep = w > 0
    z, logw = z[keep], np.log(w[keep])
    a, b, d = spec.get('amplitude', 1.), spec.get('bias', 0.), spec.get('harmonic', 0.)
    nu = spec['parameter']
    result = np.empty(len(points))
    for start in range(0, len(points), 256):
        guard()
        t, x = points[start:start+256].T
        y = x[:, None]+np.sqrt(4*nu*t[:, None])*z
        h = -a*np.sin(np.pi*y)+b*np.cos(np.pi*y/2)+d*np.sin(2*np.pi*y)
        potential = a*np.cos(np.pi*y)/np.pi+2*b*np.sin(np.pi*y/2)/np.pi-d*np.cos(2*np.pi*y)/(2*np.pi)
        exponents = logw[None, :]-potential/(2*nu)
        weights = np.exp(exponents-np.max(exponents, axis=1)[:, None])
        result[start:start+len(t)] = np.sum(weights*h, axis=1)/np.sum(weights, axis=1)
    return result


def gaussian_jets(points, spec):
    """Independent interior evaluator, not a call to the training trace API."""
    t, x = points.T
    k, D, sigma, center = (spec[n] for n in ('contraction', 'parameter', 'sigma', 'center'))
    e = np.exp(-2*k*t)
    v = sigma*sigma*e+D/k*(1-e)
    vp = 2*(D-k*v)
    z = x-center
    u = sigma*np.exp(-z*z/(2*v))/np.sqrt(v)
    ux = -z*u/v
    uxx = (z*z/v**2-1/v)*u
    ut = .5*vp*(z*z/v**2-1/v)*u
    return u, ut, ux, uxx


def operators(spec, n):
    """Second-order spatial equations; independent of the spline residual."""
    p = factory(spec)
    x = np.linspace(-1., 1., n)
    dx = 2/(n-1)
    diff = spec['parameter']/dx**2
    nonlinear = spec['kind'] == 'asymmetric_burgers'
    if not nonlinear:
        speed = (np.full(n-2, spec['speed']) if spec['kind'] == 'outflow_layer'
                 else -spec['contraction']*(x[1:-1]-spec['center']))
        divergence = 0. if spec['kind'] == 'outflow_layer' else -spec['contraction']
    def rhs(t, u):
        full = np.r_[p.boundary(t, -1.)[0], u, p.boundary(t, 1.)[0]]
        ux = (full[2:]-full[:-2])/(2*dx)
        return diff*(full[2:]-2*u+full[:-2])-(u*ux if nonlinear else speed*ux+divergence*u)
    def jac(t, u):
        if nonlinear:
            full = np.r_[p.boundary(t, -1.)[0], u, p.boundary(t, 1.)[0]]
            ux = (full[2:]-full[:-2])/(2*dx)
            lower, diagonal, upper = diff+u[1:]/(2*dx), -2*diff-ux, diff-u[:-1]/(2*dx)
        else:
            lower, diagonal, upper = diff+speed[1:]/(2*dx), np.full(n-2, -2*diff-divergence), diff-speed[:-1]/(2*dx)
        return diags([lower, diagonal, upper], [-1, 0, 1], format='csc')
    return x, p.initial(x)[0], rhs, jac


def classical(spec, n, rtol=1e-8, atol=1e-10, guard=lambda: None):
    cpu, wall = time.process_time(), time.perf_counter()
    x, initial, rhs, jac = operators(spec, n)
    def guarded_rhs(t, u):
        guard()
        return rhs(t, u)
    t = np.linspace(0, 1, 101)
    result = solve_ivp(guarded_rhs, (0., 1.), initial[1:-1], method='BDF',
                       jac=jac, t_eval=t, rtol=rtol, atol=atol)
    if not result.success:
        raise RuntimeError(result.message)
    p = factory(spec)
    values = np.column_stack([p.boundary(t, -1.)[0], result.y.T, p.boundary(t, 1.)[0]])
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite classical field')
    return dict(axis0=t, axis1=x, values=values), dict(n=n, rtol=rtol, atol=atol,
        nfev=result.nfev, njev=result.njev, nlu=result.nlu, stencil='centered second order',
        cpu_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall,
        continuous_pde_residual_applicable=False,
        discrete_equations='BDF time integration of analytic-Jacobian centered spatial differences',
        spatial_unknowns=n-2, minimum=float(values.min()), maximum=float(values.max()))


def predict(arrays, points):
    return RegularGridInterpolator((arrays['axis0'], arrays['axis1']), arrays['values'])(points)


def reference(case, spec, guard=lambda: None):
    cpu, wall = time.process_time(), time.perf_counter()
    points, weights = grid()
    if spec['kind'] == 'asymmetric_burgers':
        coarse, target = [cole_hopf(points, spec, n, guard) for n in (512, 1024)]
        method, precision = 'positive Cole-Hopf Hermite 512/1024', {}
    elif spec['kind'] == 'outflow_layer':
        arrays = [classical(spec, n, 1e-10, 1e-12, guard)[0] for n in (4097, 8193)]
        coarse, target = [predict(a, points) for a in arrays]
        method, precision = 'independently refined BDF 4097/8193', {}
    else:
        jets = gaussian_jets(points, spec)
        target = jets[0]
        residual = jets[1]-spec['contraction']*(points[:, 1]-spec['center'])*jets[2]-spec['contraction']*jets[0]-spec['parameter']*jets[3]
        p = factory(spec)
        checks = []
        for side in (-1., 1.):
            ps = points[points[:, 1] == side]
            checks.append(np.max(np.abs(gaussian_jets(ps, spec)[0]-p.boundary(ps[:, 0], side)[0])))
        pi = points[points[:, 0] == 0]
        checks.append(np.max(np.abs(gaussian_jets(pi, spec)[0]-p.initial(pi[:, 1])[0])))
        # A nonzero roundoff floor is an explicit estimate, not an error bound.
        floor = 64*np.finfo(float).eps*max(1., np.max(np.abs(target)))
        coarse = target+floor
        method = 'independent analytic Ornstein-Uhlenbeck Gaussian'
        precision = dict(pde_max=float(np.max(np.abs(residual))),
                         condition_max=float(max(checks)), roundoff_floor=float(floor),
                         uncertainty_type='roundoff estimate, not a rigorous bound')
    error = coarse-target
    absolute = float(np.sqrt(weights@(error*error)))
    rel = absolute/float(np.sqrt(weights@(target*target)))
    maximum = float(np.max(np.abs(error)))
    return dict(points=points, weights=weights, target=target), dict(case=case, problem=spec, method=method,
        relative_difference=rel, absolute_difference=absolute, maximum_difference=maximum,
        coarse_fine_pass=bool(rel <= 1e-4 and maximum <= 1e-3 and
                             precision.get('pde_max', 0.) <= 1e-10 and
                             precision.get('condition_max', 0.) <= 1e-10),
        precision=precision, cpu_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall)
