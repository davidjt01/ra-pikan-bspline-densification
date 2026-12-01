"""Complete nested physical spline mesh and exact-condition construction."""
from dataclasses import replace
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import qr
from experiments.refinement_search.operator_enrichment import Space, objective, pde, univariate


def knots(breaks):
    return np.r_[np.zeros(3), breaks, np.ones(3)]


def initial_jets(points, kind):
    x = points[:, 1]
    if kind == 'allen_cahn':
        value = x*x*np.cos(np.pi*x)
        first = 2*x*np.cos(np.pi*x)-np.pi*x*x*np.sin(np.pi*x)
        second = (2-np.pi**2*x*x)*np.cos(np.pi*x)-4*np.pi*x*np.sin(np.pi*x)
    else:
        value = -np.sin(np.pi*x)
        first = -np.pi*np.cos(np.pi*x)
        second = np.pi**2*np.sin(np.pi*x)
    return [value, np.zeros_like(x), first, second]


def project_parent(points, kind, evaluator, jets=True):
    """Transfinite correction of arbitrary K, using only prescribed IC/BC."""
    x = points[:, 1]
    initial = points.copy(); initial[:, 0] = 0
    left = points.copy(); left[:, 1] = -1
    right = points.copy(); right[:, 1] = 1
    left0 = left.copy(); left0[:, 0] = 0
    right0 = right.copy(); right0[:, 0] = 0
    now, old = evaluator(points, jets), evaluator(initial, jets)
    l, r = evaluator(left, jets), evaluator(right, jets)
    dl = l[0]-evaluator(left0, False)[0]
    dr = r[0]-evaluator(right0, False)[0]
    u0 = initial_jets(points, kind)
    wl, wr = (1-x)/2, (1+x)/2
    value = now[0]+u0[0]-old[0]-wl*dl-wr*dr
    if not jets:
        return [value]
    return [value, now[1]-wl*l[1]-wr*r[1],
            now[2]+u0[2]-old[2]+.5*(dl-dr), now[3]+u0[3]-old[3]]


def mesh_basis(points, breaks, jets=True, column=None):
    t, x = points[:, 0], points[:, 1]
    n = len(breaks)+2
    spline = BSpline(knots(breaks), np.eye(n), 3)
    b = [spline((x+1)/2, nu=i)/2**i for i in range(3 if jets else 1)]
    if column is not None:
        b = [v[:, column:column+1] for v in b]
    time = univariate(t, 8)
    def outer(a, v):
        return (a[:, :, None]*v[:, None, :]).reshape(len(points), -1)
    value = outer(time, b[0])
    envelope = t*(1-x*x)
    output = [envelope[:, None]*value]
    if jets:
        bt = outer(univariate(t, 8, 1), b[0])
        bx, bxx = outer(time, b[1]), outer(time, b[2])
        output += [((1-x*x)[:, None]*value+envelope[:, None]*bt),
                   (-2*t*x)[:, None]*value+envelope[:, None]*bx,
                   (-2*t)[:, None]*value+(-4*t*x)[:, None]*bx+envelope[:, None]*bxx]
    return output


def mesh_space(data, breaks, column=None):
    return Space(mesh_basis(data.points, breaks, column=column),
                 mesh_basis(data.initial, breaks, False, column)[0],
                 mesh_basis(data.boundary, breaks, False, column)[0])


def insert(breaks, coefficients, midpoint):
    c = coefficients.reshape(11, len(breaks)+2)
    new = BSpline(knots(breaks), c.T, 3).insert_knot(midpoint)
    return np.sort(np.r_[breaks, midpoint]), new.c.T.flatten()


def candidate_column(breaks, midpoint):
    # The refined spatial space adds exactly one dimension. A new B-spline
    # outside the old span generates that quotient, times all 11 time splines.
    x = np.linspace(0, 1, 257)
    old = BSpline(knots(breaks), np.eye(len(breaks)+2), 3)(x)
    q, _ = qr(old, mode='economic')
    new_breaks = np.sort(np.r_[breaks, midpoint])
    new = BSpline(knots(new_breaks), np.eye(len(new_breaks)+2), 3)(x)
    difference = new-q@(q.T@new)
    return int(np.argmax(np.linalg.norm(difference, axis=0)))


def mark(data, space, breaks, coefficients, rule):
    mids = (breaks[:-1]+breaks[1:])/2
    if rule == 'uniform':
        index = int(np.argmax(np.diff(breaks)))
        return float(mids[index]), dict(rule=rule, scores=np.diff(breaks).tolist())
    current = [u+b@coefficients for u,b in zip(data.parent, space.jets)]
    if rule == 'residual':
        residual = pde(data, current)
        ids = np.clip(np.searchsorted(breaks, (data.points[:, 1]+1)/2, side='right')-1, 0, len(mids)-1)
        scores = np.bincount(ids, weights=residual**2, minlength=len(mids))/np.maximum(1, np.bincount(ids, minlength=len(mids)))
        index = int(np.argmax(scores))
        return float(mids[index]), dict(rule=rule, scores=scores.tolist())
    residual, active = objective(data, space, coefficients, True)
    scale = np.linalg.norm(active, axis=0)
    q, r, _ = qr(active/np.maximum(scale, 1e-30), mode='economic', pivoting=True)
    diagonal = np.abs(np.diag(r))
    rank = int(np.sum(diagonal > 1e-10*diagonal.max()))
    q = q[:, :rank]
    now = replace(data, parent=current, parent_ic=data.parent_ic+space.ic@coefficients,
                  parent_bc=data.parent_bc+space.bc@coefficients)
    scores, ranks = [], []
    for midpoint in mids:
        column = candidate_column(breaks, midpoint)
        new_breaks = np.sort(np.r_[breaks, midpoint])
        block = mesh_space(data, new_breaks, column)
        _, candidate = objective(now, block, np.zeros(11), True)
        candidate /= np.maximum(np.linalg.norm(candidate, axis=0), 1e-30)
        candidate -= q@(q.T@candidate)
        qc, rc, _ = qr(candidate, mode='economic', pivoting=True)
        d = np.abs(np.diag(rc))
        cr = int(np.sum(d > 1e-10))
        ranks.append(cr)
        scores.append(float(np.sum((qc[:, :cr].T@residual)**2)) if cr==11 else -1.)
    if max(scores) < 0:
        raise RuntimeError('Every candidate insertion loses numerical rank')
    index = int(np.argmax(scores))
    return float(mids[index]), dict(rule=rule, scores=scores, candidate_ranks=ranks, active_rank=rank)
