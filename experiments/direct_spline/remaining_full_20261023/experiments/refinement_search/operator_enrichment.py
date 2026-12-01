"""Exploratory physical-coordinate spline correction; no reference-driven decisions.

This is a frozen-backbone hybrid, not hidden-layer KAN knot refinement.
All arrays and linear algebra are float64. Training sees PDE/IC/BC only.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import lstsq, qr
from scipy.linalg.blas import dger


COARSE = (4, 8)
UNIFORM = (8, 16)
FINE = (16, 32)
RCOND = 1e-10


def univariate(x, intervals, derivative=0):
    knots = np.r_[np.zeros(3), np.linspace(0, 1, intervals + 1), np.ones(3)]
    spline = BSpline(knots, np.eye(intervals + 3), 3, extrapolate=False)
    return spline(x, nu=derivative)


def tensor_basis(points, shape, jets=True):
    t, x = points[:, 0], (points[:, 1] + 1) / 2
    bt, bx = univariate(t, shape[0]), univariate(x, shape[1])

    def outer(a, b):
        return (a[:, :, None] * b[:, None, :]).reshape(len(points), -1)

    out = [outer(bt, bx)]
    if jets:
        out.extend([outer(univariate(t, shape[0], 1), bx),
                    outer(bt, .5 * univariate(x, shape[1], 1)),
                    outer(bt, .25 * univariate(x, shape[1], 2))])
    return out


@dataclass
class TrainingData:
    kind: str
    parameter: float
    points: np.ndarray
    initial: np.ndarray
    boundary: np.ndarray
    initial_target: np.ndarray
    boundary_target: np.ndarray
    parent: list
    parent_ic: np.ndarray
    parent_bc: np.ndarray


@dataclass
class Space:
    jets: list
    ic: np.ndarray
    bc: np.ndarray

    @property
    def size(self):
        return self.ic.shape[1]

    @classmethod
    def build(cls, data, shape):
        return cls(tensor_basis(data.points, shape),
                   tensor_basis(data.initial, shape, False)[0],
                   tensor_basis(data.boundary, shape, False)[0])

    def subset(self, indices):
        return Space([a[:, indices] for a in self.jets], self.ic[:, indices], self.bc[:, indices])

    def join(self, other):
        return Space([np.column_stack([a, b]) for a, b in zip(self.jets, other.jets)],
                     np.column_stack([self.ic, other.ic]), np.column_stack([self.bc, other.bc]))


def pde(data, fields):
    u, ut, ux, uxx = fields
    if data.kind == "allen_cahn":
        return ut - data.parameter**2 * uxx + u**3 - u
    if data.kind == "burgers":
        return ut + u * ux - data.parameter * uxx
    raise ValueError(data.kind)


def objective(data, space, coefficients, jacobian=False):
    fields = [a + b @ coefficients for a, b in zip(data.parent, space.jets)]
    residual = np.r_[pde(data, fields) / np.sqrt(len(data.points)),
                     np.sqrt(10 / len(data.initial)) * (data.parent_ic + space.ic @ coefficients - data.initial_target),
                     np.sqrt(10 / len(data.boundary)) * (data.parent_bc + space.bc @ coefficients - data.boundary_target)]
    if not jacobian:
        return residual
    u, _, ux, _ = fields
    b, bt, bx, bxx = space.jets
    if data.kind == "allen_cahn":
        j = bt - data.parameter**2 * bxx + (3*u*u - 1)[:, None] * b
    else:
        j = bt + u[:, None] * bx + ux[:, None] * b - data.parameter * bxx
    return residual, np.vstack([j / np.sqrt(len(data.points)),
                               np.sqrt(10 / len(data.initial)) * space.ic,
                               np.sqrt(10 / len(data.boundary)) * space.bc])


def fit(data, space, initial=None, max_steps=10, deadline=None):
    c = np.zeros(space.size) if initial is None else initial.copy()
    start = time.perf_counter()
    history = []
    reason = "iteration_limit"
    for step in range(max_steps):
        if deadline is not None and time.perf_counter() >= deadline:
            reason = "time_limit"
            break
        r, j = objective(data, space, c, True)
        loss = float(r @ r)
        scale = np.linalg.norm(j, axis=0)
        scale[scale == 0] = 1
        dz, _, rank, _ = lstsq(j / scale, -r, cond=RCOND, lapack_driver="gelsy")
        delta = dz / scale
        slope = float(2 * r @ (j @ delta))
        accepted = False
        for alpha in 2. ** -np.arange(9):
            trial = objective(data, space, c + alpha * delta)
            trial_loss = float(trial @ trial)
            if np.isfinite(trial_loss) and trial_loss <= loss + 1e-4 * alpha * slope:
                c += alpha * delta
                accepted = True
                break
        history.append(dict(step=step + 1, before=loss, after=trial_loss if accepted else loss,
                            alpha=float(alpha) if accepted else 0., rank=int(rank)))
        if not accepted:
            reason = "line_search_stalled"
            break
        if loss - trial_loss <= 1e-8 * max(loss, 1e-30):
            reason = "relative_tolerance"
            break
    return c, dict(seconds=time.perf_counter()-start, history=history, stop=reason)


def select_columns(active, candidates, residual, count, rule, magnitude_scores=None, seed=0):
    """Greedy normalized, projected LS gain; shared rank filter for all rules."""
    scale = np.linalg.norm(active, axis=0)
    scale[scale == 0] = 1
    q, r, _ = qr(active / scale, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    rank = int(np.sum(diagonal > RCOND * diagonal.max(initial=0.)))
    q = q[:, :rank]
    norms = np.linalg.norm(candidates, axis=0)
    normalized = candidates / np.maximum(norms, np.finfo(float).tiny)
    a = np.asfortranarray(normalized - q @ (q.T @ normalized))
    remaining = residual - q @ (q.T @ residual)
    priority = np.random.default_rng(seed).random(a.shape[1]) if rule == "random" else magnitude_scores
    chosen, gains, min_norms = [], [], []
    for _ in range(count):
        norm2 = np.einsum("ij,ij->j", a, a)
        admissible = norm2 > RCOND**2
        admissible[chosen] = False
        correlations = remaining @ a
        predicted = correlations**2 / np.maximum(norm2, np.finfo(float).tiny)
        scores = predicted if rule == "operator" else priority
        index = int(np.argmax(np.where(admissible, scores, -np.inf)))
        if not admissible[index]:
            raise RuntimeError("Not enough independent candidate directions for equal capacity")
        direction = a[:, index] / np.sqrt(norm2[index])
        chosen.append(index)
        gains.append(float(predicted[index]))
        min_norms.append(float(np.sqrt(norm2[index])))
        remaining -= direction * (direction @ remaining)
        a = dger(-1., direction, direction @ a, a=a, overwrite_a=1)
    return np.asarray(chosen), dict(active_rank=rank, predicted_gains=gains,
                                    retained_projected_norms=min_norms)


def choose(data, coarse, fine, coefficients, rule, count, seed):
    r, a = objective(data, coarse, coefficients, True)
    current = [u + b @ coefficients for u, b in zip(data.parent, coarse.jets)]
    # The candidate Jacobian is evaluated at the common coarse solution.
    temporary = TrainingData(data.kind, data.parameter, data.points, data.initial, data.boundary,
                             data.initial_target, data.boundary_target, current,
                             data.parent_ic + coarse.ic @ coefficients,
                             data.parent_bc + coarse.bc @ coefficients)
    _, candidates = objective(temporary, fine, np.zeros(fine.size), True)
    raw_residual = pde(data, current)
    magnitude = (fine.jets[0].T @ (raw_residual**2)) / np.maximum(fine.jets[0].sum(axis=0), 1e-30)
    return select_columns(a, candidates, r, count, rule, magnitude, seed)
