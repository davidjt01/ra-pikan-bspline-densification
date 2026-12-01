"""Bounded six-pair development screen, protocol: METHODOLOGY_REDESIGN.md."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.sparse import diags
from scipy.special import roots_hermite
from scipy.stats import qmc
from scipy.linalg import lstsq
from experiments.load_revision_model import load_checkpoint
from experiments.run_revision import digest_arrays, save_json
from experiments.refinement_search.operator_enrichment import (
    COARSE, UNIFORM, FINE, TrainingData, Space, choose, fit, objective, pde, tensor_basis)

OUT = ROOT / "results/refinement_search/iteration38_operator_enrichment_attempt2"
JOBS = [(kind, seed) for kind in ["allen_cahn", "burgers"] for seed in [42, 123, 456]]


def source_hash():
    paths = [Path(__file__), ROOT/'experiments/refinement_search/operator_enrichment.py',
             ROOT/'experiments/load_revision_model.py'] + sorted((ROOT/'src').glob('*.py'))
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def checkpoint(kind, seed):
    parameter = .05 if kind == "allen_cahn" else .01
    for root in [ROOT/'results/revision', ROOT/'results/revision_parallel']:
        for path in sorted(root.glob('runs/*/manifest.json')):
            c = json.loads(path.read_text())['config']
            if (c['benchmark'], c['parameter'], c['seed'], c['model'], c['schedule'],
                c['sampling'], c['adam_steps'], c['gate'], c.get('moment_policy')) == (
                kind, parameter, seed, 'bspline', 'uniform', 'rar_d', 2000, 'none', 'reset'):
                base = path.parent/'checkpoint_base.pt'
                if base.exists():
                    return base
    raise FileNotFoundError((kind, seed))


def model_values(model, points, jets=False):
    result = [[] for _ in range(4 if jets else 1)]
    for batch in np.array_split(points, max(1, int(np.ceil(len(points)/1024)))):
        x = torch.tensor(batch, dtype=torch.float64, requires_grad=jets)
        if jets:
            u = model(x).flatten()
            g = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
            h = torch.autograd.grad(g[:, 1].sum(), x)[0][:, 1]
            values = [u, g[:, 0], g[:, 1], h]
        else:
            with torch.no_grad():
                values = [model(x).flatten()]
        for target, value in zip(result, values):
            target.append(value.detach().numpy())
    return [np.concatenate(v) for v in result]


def data_for(model, kind, seed, power, stream):
    parameter = .05 if kind == "allen_cahn" else .01
    points = qmc.Sobol(2, scramble=True, seed=seed+stream).random_base2(power)
    points[:, 1] = 2*points[:, 1]-1
    cond = qmc.Sobol(1, scramble=True, seed=seed+stream+1).random_base2(9).flatten()
    initial = np.column_stack([np.zeros(len(cond)), 2*cond-1])
    boundary = np.vstack([np.column_stack([cond, -np.ones(len(cond))]),
                          np.column_stack([cond, np.ones(len(cond))])])
    x = initial[:, 1]
    ic = x*x*np.cos(np.pi*x) if kind == "allen_cahn" else -np.sin(np.pi*x)
    bc = np.full(len(boundary), -1. if kind == "allen_cahn" else 0.)
    return TrainingData(kind, parameter, points, initial, boundary, ic, bc,
                        model_values(model, points, True), model_values(model, initial)[0],
                        model_values(model, boundary)[0])


def burgers_reference(points, nu=.01, nodes=256):
    """Cole–Hopf heat convolution with Gauss–Hermite quadrature, stabilized weights."""
    z, weights = roots_hermite(nodes)
    values = []
    for batch in np.array_split(points, max(1, int(np.ceil(len(points)/1024)))):
        y = batch[:, 1:2] + np.sqrt(4*nu*batch[:, 0:1])*z
        logs = -np.cos(np.pi*y)/(2*np.pi*nu)
        w = weights * np.exp(logs - logs.max(axis=1, keepdims=True))
        values.append((-np.sin(np.pi*y)*w).sum(axis=1)/w.sum(axis=1))
    return np.concatenate(values)


def reference(kind):
    t, x = np.linspace(0, 1, 101), np.linspace(-1, 1, 1025)
    tg, xg = np.meshgrid(t, x, indexing='ij')
    points = np.column_stack([tg.ravel(), xg.ravel()])
    if kind == 'burgers':
        fine = burgers_reference(points, nodes=256)
        coarse = burgers_reference(points, nodes=128)
        detail = 'Cole-Hopf heat convolution; Gauss-Hermite 128 versus 256 nodes'
    else:
        def solve(nx):
            xx = np.linspace(-1, 1, nx)
            dx = xx[1]-xx[0]
            def rhs(_, u):
                v = np.zeros_like(u)
                v[1:-1] = .05**2*(u[2:]-2*u[1:-1]+u[:-2])/dx**2+u[1:-1]-u[1:-1]**3
                return v
            sol = solve_ivp(rhs, (0, 1), xx*xx*np.cos(np.pi*xx), t_eval=t,
                            method='BDF', jac_sparsity=diags([np.ones(nx-1), np.ones(nx), np.ones(nx-1)], [-1, 0, 1]),
                            rtol=1e-10, atol=1e-12)
            if not sol.success:
                raise RuntimeError(sol.message)
            return np.array([np.interp(x, xx, u) for u in sol.y.T]).flatten()
        fine, coarse = solve(1025), solve(513)
        detail = 'Dirichlet centered finite differences, BDF; 513 versus 1025 spatial nodes'
    # Trapezoidal physical-domain L2, not an unweighted layer-clustered norm.
    weights = np.ones(tg.shape)
    weights[[0, -1], :] *= .5
    weights[:, [0, -1]] *= .5
    weights = weights.flatten()
    relative = lambda a, b: float(np.sqrt(np.sum(weights*(a-b)**2)/np.sum(weights*b*b)))
    return points, fine, weights, dict(method=detail, relative_difference=relative(coarse, fine),
                                     max_difference=float(np.max(np.abs(coarse-fine))))


def run(kind, seed, threads):
    torch.set_num_threads(threads)
    directory = OUT/f'{kind}_{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'result.json').exists():
        return
    start = time.perf_counter()
    path = checkpoint(kind, seed)
    model, cfg = load_checkpoint(path)
    model.double()
    t0 = time.perf_counter()
    train = data_for(model, kind, seed, 13, 38000)
    cache_seconds = time.perf_counter()-t0
    t0 = time.perf_counter()
    coarse = Space.build(train, COARSE)
    coarse_assembly = time.perf_counter()-t0
    cc, ch = fit(train, coarse)
    common_seconds = cache_seconds+coarse_assembly+ch['seconds']
    variants = {'parent': dict(coefficients=np.zeros(77), indices=None, shape=COARSE,
                               info={'seconds': 0., 'history': [], 'stop': 'unchanged_parent'}, total_seconds=0.),
                'coarse': dict(coefficients=cc, indices=None, shape=COARSE,
                               info=ch, total_seconds=common_seconds)}
    t0 = time.perf_counter()
    uniform = Space.build(train, UNIFORM)
    ua = time.perf_counter()-t0
    t0 = time.perf_counter()
    initial, _, transfer_rank, _ = lstsq(uniform.jets[0], coarse.jets[0]@cc,
                                        cond=1e-10, lapack_driver='gelsy')
    transfer_error = float(np.max(np.abs(uniform.jets[0]@initial-coarse.jets[0]@cc)))
    transfer_seconds = time.perf_counter()-t0
    cu, uh = fit(train, uniform, initial)
    variants['uniform'] = dict(coefficients=cu, indices=None, shape=UNIFORM, info=uh,
                               assembly_seconds=ua, transfer_seconds=transfer_seconds,
                               transfer_error=transfer_error, transfer_rank=int(transfer_rank),
                               total_seconds=common_seconds+ua+transfer_seconds+uh['seconds'])
    t0 = time.perf_counter()
    fine = Space.build(train, FINE)
    fa = time.perf_counter()-t0
    for rule in ['residual', 'random', 'operator']:
        t0 = time.perf_counter()
        indices, selection = choose(train, coarse, fine, cc, rule, 132, seed)
        combined = coarse.join(fine.subset(indices))
        selection_seconds = time.perf_counter()-t0
        coefficients, info = fit(train, combined, np.r_[cc, np.zeros(132)])
        variants[rule] = dict(coefficients=coefficients, indices=indices, shape=None,
                              info=info, selection=selection, selection_seconds=selection_seconds,
                              assembly_seconds=fa, total_seconds=common_seconds+fa+selection_seconds+info['seconds'])
        print(kind, seed, rule, 'training objective', info['history'][-1]['after'], flush=True)
    # Equal-time continuation is only a throughput diagnostic while jobs overlap.
    # Keep both fixed-step and continued controls. Never replace a worse result.
    available = variants['operator']['total_seconds']-variants['uniform']['total_seconds']
    extra = {'seconds': 0., 'history': [], 'stop': 'already_converged'}
    if available > 0 and uh['stop'] == 'iteration_limit':
        continued, extra = fit(train, uniform, cu, max_steps=100,
                               deadline=time.perf_counter()+available)
    else:
        continued = cu.copy()
    variants['uniform_extra_time'] = dict(coefficients=continued, indices=None, shape=UNIFORM,
                                          info=extra, total_seconds=variants['uniform']['total_seconds']+extra['seconds'],
                                          unused_budget_seconds=max(0., available-extra['seconds']))
    direct_data = TrainingData(train.kind, train.parameter, train.points, train.initial, train.boundary,
                               train.initial_target, train.boundary_target,
                               [np.zeros_like(a) for a in train.parent], np.zeros_like(train.parent_ic), np.zeros_like(train.parent_bc))
    cd, dh = fit(direct_data, uniform)
    variants['direct_uniform_spline'] = dict(coefficients=cd, indices=None, shape=UNIFORM,
                                            info=dh, total_seconds=ua+dh['seconds'])
    # All fitted coefficients are frozen and persisted BEFORE references are loaded.
    for name, variant in variants.items():
        np.savez_compressed(directory/f'{name}.npz', coefficients=variant['coefficients'],
                            indices=np.array([], dtype=int) if variant['indices'] is None else variant['indices'])
    save_json(directory/'fit_complete.json', dict(source_sha256=source_hash(), kind=kind, seed=seed,
                                                 reference_used_for_fitting=False))
    validation = data_for(model, kind, seed, 13, 48000)
    test_points, target, weights, reference_check = reference(kind)
    base_prediction = model_values(model, test_points)[0]
    rows = {}
    for name, variant in variants.items():
        shape, indices, coefficients = variant['shape'], variant['indices'], variant['coefficients']
        if shape is not None:
            space = Space.build(validation, shape)
        else:
            space = Space.build(validation, COARSE).join(Space.build(validation, FINE).subset(indices))
        direct = name == 'direct_uniform_spline'
        fields = [np.zeros_like(u) if direct else u.copy() for u in validation.parent]
        fields = [u+b@coefficients for u, b in zip(fields, space.jets)]
        residual_mse = float(np.mean(pde(validation, fields)**2))
        ic_error = (np.zeros_like(validation.parent_ic) if direct else validation.parent_ic)+space.ic@coefficients-validation.initial_target
        bc_error = (np.zeros_like(validation.parent_bc) if direct else validation.parent_bc)+space.bc@coefficients-validation.boundary_target
        prediction = np.zeros_like(base_prediction) if direct else base_prediction.copy()
        for first in range(0, len(test_points), 2048):
            batch = test_points[first:first+2048]
            if shape is not None:
                basis = tensor_basis(batch, shape, False)[0]
            else:
                basis = np.column_stack([tensor_basis(batch, COARSE, False)[0], tensor_basis(batch, FINE, False)[0][:, indices]])
            prediction[first:first+len(batch)] += basis@coefficients
        error = float(np.sqrt(np.sum(weights*(prediction-target)**2)/np.sum(weights*target*target)))
        serial = {k: v for k, v in variant.items() if k not in ['coefficients', 'indices']}
        serial.update(relative_l2=error, pde_mse=residual_mse, ic_mse=float(np.mean(ic_error**2)),
                      bc_mse=float(np.mean(bc_error**2)), condition_max=float(max(np.max(np.abs(ic_error)), np.max(np.abs(bc_error)))),
                      coefficients=len(coefficients), frozen_backbone_parameters=0 if direct else sum(p.numel() for p in model.parameters()),
                      selected_indices=[] if indices is None else indices.tolist())
        rows[name] = serial
    result = dict(status='complete', kind=kind, seed=seed, source_sha256=source_hash(), checkpoint=str(path.relative_to(ROOT)),
                  checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), base_adam_steps=500,
                  training_sha256=digest_arrays([train.points, train.initial, train.boundary]),
                  validation_sha256=digest_arrays([validation.points, validation.initial, validation.boundary]),
                  reference_check=reference_check, variants=rows, wall_seconds=time.perf_counter()-start,
                  common_cost=dict(parent_derivative_cache=cache_seconds, coarse_assembly=coarse_assembly, coarse_fit=ch['seconds']),
                  timing_scope='concurrent throughput diagnostic; no isolated efficiency claim')
    save_json(directory/'result.json', result)
    print(kind, seed, {k: round(v['relative_l2'], 7) for k, v in rows.items()}, flush=True)


def report():
    results = [json.loads(p.read_text()) for p in OUT.glob('*/result.json')]
    complete = [r for r in results if r['status']=='complete']
    summary = dict(completed=len(complete), failed=[r for r in results if r['status']!='complete'], families={})
    for kind in ['allen_cahn', 'burgers']:
        group = [r for r in complete if r['kind']==kind]
        if not group:
            continue
        family = {'n': len(group), 'comparisons': {}, 'median_errors': {name: float(np.median([r['variants'][name]['relative_l2'] for r in group])) for name in group[0]['variants']}}
        for control in ['uniform', 'residual', 'random', 'uniform_extra_time', 'direct_uniform_spline']:
            ratios = {metric: [r['variants']['operator'][metric]/r['variants'][control][metric] for r in group]
                      for metric in ['relative_l2', 'pde_mse', 'ic_mse', 'bc_mse', 'total_seconds']}
            family['comparisons'][control] = dict(median_ratios={k: float(np.median(v)) for k, v in ratios.items()},
                                                   error_wins=sum(v<1 for v in ratios['relative_l2']), error_ratios=ratios['relative_l2'])
        # Frozen threshold applies separately in each family, not pooled seeds.
        family['passes'] = len(group)==3 and all(
            family['comparisons'][c]['median_ratios']['relative_l2']<=.8 and
            family['comparisons'][c]['error_wins']>=2 and
            all(family['comparisons'][c]['median_ratios'][m]<=1 for m in ['pde_mse','ic_mse','bc_mse'])
            for c in ['uniform','residual','direct_uniform_spline'])
        summary['families'][kind] = family
    summary['advance'] = len(complete)==6 and not summary['failed'] and len(summary['families'])==2 and all(f['passes'] for f in summary['families'].values())
    summary['decision'] = 'advance to frozen robustness stage' if summary['advance'] else 'do not advance; incomplete or failed predeclared screen'
    save_json(OUT/'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kind', choices=['allen_cahn','burgers'])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.report:
        report()
        return
    if args.kind:
        try:
            run(args.kind, args.seed, args.threads)
        except Exception as exc:
            directory = OUT/f'{args.kind}_{args.seed}'
            directory.mkdir(parents=True, exist_ok=True)
            save_json(directory/'result.json', dict(status='failed', kind=args.kind, seed=args.seed, error=str(exc), traceback=traceback.format_exc()))
            raise
        return
    protocol = ROOT.parent/'paper_eswa/METHODOLOGY_REDESIGN.md'
    manifest = dict(source_sha256=source_hash(), protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
                    jobs=JOBS, coarse=COARSE, uniform=UNIFORM, fine=FINE, n_interior=8192,
                    max_gn_steps=10, seed_role='development', workers=args.workers, threads=args.threads,
                    decision='One bounded screen; no automatic retuning or confirmation launch')
    if (OUT/'manifest.json').exists():
        previous = json.loads((OUT/'manifest.json').read_text())
        if previous['source_sha256'] != manifest['source_sha256']:
            raise RuntimeError('Source changed: preserve the old run and document a new attempt')
    else:
        save_json(OUT/'manifest.json', manifest)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads))
    def launch(job):
        kind, seed = job
        with (OUT/f'{kind}_{seed}.log').open('a') as log:
            return subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--kind', kind,
                                   '--seed', str(seed), '--threads', str(args.threads)], cwd=ROOT,
                                  env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(launch, job) for job in JOBS]):
            print('worker finished', future.result(), flush=True)
    report()


if __name__ == '__main__':
    main()
