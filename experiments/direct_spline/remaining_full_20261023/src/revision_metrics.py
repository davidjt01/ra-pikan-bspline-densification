"""Failure-aware summaries and physically weighted errors for the ESWA revision."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, wilcoxon


def tensor_weights(points):
    """Trapezoidal volume weights on a complete Cartesian grid, in input order."""
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        points = points[:, None]
    axes = [np.unique(points[:, d]) for d in range(points.shape[1])]
    if np.prod([len(a) for a in axes]) != len(points) or len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Quadrature requires a complete, nonduplicated tensor grid")
    weights = np.ones(len(points))
    for d, axis in enumerate(axes):
        if len(axis) < 2:
            raise ValueError("Each integration axis needs at least two points")
        w = np.empty(len(axis))
        w[0], w[-1] = (axis[1] - axis[0]) / 2, (axis[-1] - axis[-2]) / 2
        w[1:-1] = (axis[2:] - axis[:-2]) / 2
        weights *= w[np.searchsorted(axis, points[:, d])]
    return weights


def error_metrics(pred, ref, points=None, pe=None):
    pred, ref = np.asarray(pred).ravel(), np.asarray(ref).ravel()
    if pred.shape != ref.shape or not np.isfinite(ref).all():
        raise ValueError("Prediction/reference mismatch or invalid reference")
    if not np.isfinite(pred).all():
        return {"prediction_finite": False}
    err = pred - ref
    out = {"prediction_finite": True, "relative_l2": float(np.linalg.norm(err) / max(np.linalg.norm(ref), 1e-15)),
           "rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(abs(err))),
           "linf": float(np.max(abs(err)))}
    if points is not None:
        weights = tensor_weights(points)
        out["absolute_l2_integral"] = float(np.sqrt(np.sum(weights * err**2)))
        out["relative_l2_integral"] = float(np.sqrt(np.sum(weights * err**2) / max(np.sum(weights * ref**2), 1e-30)))
        if pe is not None:
            mask = np.asarray(points)[:, 0] >= 1 - 5 / pe
            for name, selected in (("layer", mask), ("bulk", ~mask)):
                if selected.any():
                    out[name + "_sample_rmse"] = float(np.sqrt(np.mean(err[selected]**2)))
                    out[name + "_linf"] = float(np.max(abs(err[selected])))
                    out[name + "_sample_count"] = int(selected.sum())
    return out


def failure_summary(values):
    """Retain arbitrarily large finite values; rank nonfinite failures last."""
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    ranked = np.sort(np.where(np.isfinite(values), values, np.inf))
    n = len(ranked)
    median = float((ranked[(n - 1)//2] + ranked[n//2]) / 2) if n else None
    return {"n_total": n, "n_finite": len(finite), "n_failed": int(n - len(finite)),
            "failure_aware_median": median,
            "finite_mean": float(finite.mean()) if len(finite) else None,
            "finite_std": float(finite.std(ddof=1)) if len(finite) > 1 else None,
            "finite_median": float(np.median(finite)) if len(finite) else None,
            "finite_q25": float(np.quantile(finite, .25)) if len(finite) else None,
            "finite_q75": float(np.quantile(finite, .75)) if len(finite) else None}


def paired_statistics(a, b, bootstrap=10000, seed=20260907):
    """a-b: negative favours a. No complete-case deletion of failed runs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not len(a):
        raise ValueError("Expected nonempty paired arrays")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return {"n": len(a), "status": "not_tested_nonfinite_pairs"}
    delta = a - b
    nonzero = delta != 0
    ranks = rankdata(abs(delta[nonzero]))
    rbc = float(np.sum(np.sign(delta[nonzero]) * ranks) / ranks.sum()) if len(ranks) else 0.
    p = float(wilcoxon(delta, alternative="two-sided", method="auto").pvalue) if nonzero.any() else 1.
    ix = np.random.default_rng(seed).integers(0, len(a), (bootstrap, len(a)))
    ci = np.quantile(np.median(delta[ix], axis=1), [.025, .975])
    out = {"n": len(a), "status": "complete_finite_pairs", "median_difference": float(np.median(delta)),
           "difference_ci_low": float(ci[0]), "difference_ci_high": float(ci[1]),
           "rank_biserial_a_minus_b": rbc, "p_two_sided": p}
    if np.all(b > 0):
        ratios = a/b
        rci = np.quantile(np.median(ratios[ix], axis=1), [.025, .975])
        out.update(median_ratio=float(np.median(ratios)), ratio_ci_low=float(rci[0]), ratio_ci_high=float(rci[1]))
    return out


def holm(pvalues):
    pvalues = np.asarray(pvalues, float)
    if not np.isfinite(pvalues).all() or np.any((pvalues < 0) | (pvalues > 1)):
        raise ValueError("Invalid p-values")
    order = np.argsort(pvalues)
    corrected = np.empty(len(pvalues))
    corrected[order] = np.minimum(1, np.maximum.accumulate(pvalues[order] * np.arange(len(pvalues), 0, -1)))
    return corrected.tolist()
