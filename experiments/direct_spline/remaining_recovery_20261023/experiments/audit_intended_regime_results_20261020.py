"""Root post-training audit; no fit, case choice or reference generation."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
import json
import time
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import BSpline
INNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INNER))
from experiments import run_intended_regime_screen_20261020 as r


def direct_prediction(points, cfg, edges, c):
    """Construct value tensor and IC/BC lift independently of adapter.field/base."""
    t, x = points.T
    tx = np.unique(t)
    xx = np.unique(x)
    assert len(tx)*len(xx) == len(points)
    np.testing.assert_array_equal(points, np.column_stack([np.repeat(tx, len(xx)), np.tile(xx, len(tx))]))
    time_knots = np.r_[np.zeros(3), np.linspace(0, 1, cfg['nt']+1), np.ones(3)]
    space_knots = np.r_[np.zeros(3), edges, np.ones(3)]
    bt = BSpline(time_knots, np.eye(c.shape[0]), 3)(tx)
    bx = BSpline(space_knots, np.eye(c.shape[1]), 3)((xx+1)/2)
    correction = t*(1-x*x)*(bt@c@bx.T).ravel()
    s = cfg['problem']
    if s['kind'] == 'asymmetric_burgers':
        initial = -s['amplitude']*np.sin(np.pi*x)+s['bias']*np.cos(np.pi*x/2)+s['harmonic']*np.sin(2*np.pi*x)
        # Mathematical endpoint IC values are zero; floating discrepancies are <1e-15.
        lift = initial
    elif s['kind'] == 'outflow_layer':
        lift = .5*(1+x)*t*t
    else:
        center, sigma, D, k = [s[n] for n in ('center', 'sigma', 'parameter', 'contraction')]
        lift = np.exp(-.5*((x-center)/sigma)**2)
        v = D/k+(sigma*sigma-D/k)*np.exp(-2*k*t)
        for side in (-1, 1):
            old = np.exp(-.5*((side-center)/sigma)**2)
            boundary = sigma/np.sqrt(v)*np.exp(-.5*(side-center)**2/v)
            lift += .5*(1+side*x)*(boundary-old)
    return lift+correction


def error_metrics(prediction, reference):
    error = prediction-reference['target']
    w = reference['weights']
    a2 = float(np.sum(w*error**2))
    return dict(relative_l2=np.sqrt(a2/np.sum(w*reference['target']**2)),
                absolute_l2=np.sqrt(a2), rmse=np.sqrt(a2/np.sum(w)),
                mae=np.sum(w*np.abs(error))/np.sum(w), max_absolute_error=np.max(np.abs(error)))


def main():
    began = time.perf_counter()
    campaign = r.OUT
    output = campaign/'evaluation_completion_20261020'
    from experiments.complete_intended_regime_evaluation_20261020 import verify
    verify()
    manifest = r.verify_manifest(campaign)
    terminal = r.require_training_terminal(manifest, campaign)
    supervisor = r.read(output/'supervisor_terminal.json')
    report = r.read(output/'evaluation_report.json')
    assert supervisor['evaluation_report_sha256'] == r.sha(output/'evaluation_report.json')
    assert report['manifest_sha256'] == r.sha(campaign/'manifest.json')
    assert report['training_terminal_sha256'] == r.sha(campaign/'training_phase_terminal.json')
    refs = {}
    for case, meta in report['reference_metadata'].items():
        assert meta['problem'] == r.CASES[case]
        path = campaign/'references'/case/'reference.npz'
        assert r.sha(path) == meta['sha256']
        with np.load(path, allow_pickle=False) as z:
            refs[case] = {k: z[k].copy() for k in z.files}
        assert abs(refs[case]['weights'].sum()-2) < 1e-12
        assert len(refs[case]['target']) == 101*1025
        assert all(np.isfinite(v).all() for v in refs[case].values())
    rows = report['rows']
    assert len(rows) == 84
    maximum_scalar_difference = 0.
    checked, cache = 0, {}
    for row in rows:
        cfg = row['configuration']
        assert cfg in manifest['jobs']
        assert row['id'] == r.key(cfg)
        job = row['id']
        if row['values'] is None:
            continue
        d = campaign/'runs'/job
        receipt = r.read(d/'fit_complete.json')
        for filename, key in [('trajectory.npz', 'trajectory_sha256'), ('history.json', 'history_sha256'),
                              ('configuration.json', 'configuration_sha256'), ('training_inputs.json', 'training_inputs_sha256')]:
            assert r.sha(d/filename) == receipt[key]
        exit_receipt = r.read(d/'process_exit.json')
        assert exit_receipt == row['process_cost'] == terminal['process_costs'][job]
        assert exit_receipt['cost_tail_observed']
        assert abs(sum(c['cpu_seconds'] for c in exit_receipt['components'])-
                   exit_receipt['full_process_cpu_seconds_observed']) < 1e-10
        with np.load(d/'trajectory.npz', allow_pickle=False) as states:
            eligible = np.where(states['cpu_seconds'] <= row['budget_cpu_seconds'])[0]
            index = int(eligible.max())
            assert index == row['values']['state_index']
            assert states['cpu_seconds'][index] == row['values']['selected_cpu_seconds']
            if (job, index) not in cache:
                prediction = direct_prediction(refs[cfg['case']]['points'], cfg, states['breaks'][index],
                                               states['coefficients'][index])
                cache[job, index] = error_metrics(prediction, refs[cfg['case']])
        for name, value in cache[job, index].items():
            difference = abs(value-row['values'][name])
            maximum_scalar_difference = max(maximum_scalar_difference, float(difference))
            np.testing.assert_allclose(value, row['values'][name], rtol=1e-9, atol=1e-12)
        checked += 1
    classical_checked = 0
    for row in report['classical']:
        if row['disposition'] != 'complete':
            continue
        path = output/'classical'/f"{row['case']}_{row['n']}"/'solution.npz'
        assert r.sha(path) == row['sha256']
        with np.load(path, allow_pickle=False) as z:
            # Reference and BDF output times coincide. Use numpy interpolation,
            # independently of evaluator's RegularGridInterpolator.
            target_x = np.unique(refs[row['case']]['points'][:, 1])
            prediction = np.vstack([np.interp(target_x, z['axis1'], v) for v in z['values']]).ravel()
        for name, value in error_metrics(prediction, refs[row['case']]).items():
            np.testing.assert_allclose(value, row['metrics'][name], rtol=1e-9, atol=1e-12)
        classical_checked += 1
    # Reconstruct all allocation decisions with independent scalar expressions.
    decisions = {}
    for case in r.CASES:
        final = [row for row in rows if row['configuration']['case'] == case and row['budget_cpu_seconds'] == 100]
        if any(row['values'] is None for row in final):
            decisions[case] = False
            continue
        candidates = [row for row in final if row['configuration']['representation'] == 'tangent' and row['configuration']['relocate']]
        control = min((row for row in final if row['configuration']['representation'] == 'dense' and row['configuration']['relocate']),
                      key=lambda row: row['values']['relative_l2'])
        med = {k: np.median([row['values'][k] for row in candidates]) for k in ('relative_l2', 'absolute_l2', 'max_absolute_error')}
        cv = control['values']
        accuracy = med['relative_l2']/cv['relative_l2'] <= .8 and med['max_absolute_error']/cv['max_absolute_error'] <= 1
        accuracy = accuracy and all(row['values']['relative_l2'] < cv['relative_l2'] and row['values']['max_absolute_error'] <= 1.1*cv['max_absolute_error'] for row in candidates)
        cost = max(med[k]/cv[k] for k in ('relative_l2', 'max_absolute_error')) <= 1.1 and np.median([row['process_cost']['full_process_cpu_seconds_observed'] for row in candidates]) <= .7*control['process_cost']['full_process_cpu_seconds_observed']
        geometry = []
        adequacy = all(row['values']['integration_pass'] and row['values']['conditions_pass'] and row['values']['reference_error_adequate'] for row in final)
        ref = report['reference_metadata'][case]
        reductions = [(med, cv)]
        for row in candidates:
            fixed = next(f for f in final if f['configuration']['representation'] == 'tangent' and
                         not f['configuration']['relocate'] and f['configuration']['seed'] == row['configuration']['seed'])
            geometry.append([row['values'][k]/fixed['values'][k] for k in ('relative_l2', 'max_absolute_error')])
            reductions += [(row['values'], cv), (row['values'], fixed['values'])]
        for a, b in reductions:
            for name, uncertainty in [('absolute_l2', ref['absolute_difference']), ('max_absolute_error', ref['maximum_difference'])]:
                if b[name] > a[name]:
                    adequacy = adequacy and uncertainty <= .05*(b[name]-a[name])
        geometry = np.median(geometry, axis=0)
        decisions[case] = bool((accuracy or cost) and geometry[0] <= .9 and geometry[1] <= 1.1 and adequacy)
        assert decisions[case] == report['assessment']['cases'][case]['promising']
    families = {f: any(v for c, v in decisions.items() if c.startswith(f)) for f in ('B', 'L')}
    assert all(families.values()) == report['assessment']['advance']
    for phase in ('training', 'evaluation'):
        exit_receipt = r.read((campaign if phase == 'training' else output)/f'{phase}_process_exit.json')
        assert exit_receipt['returncode'] == 0 and exit_receipt['actual_exit_tail_observed']
    prior_failure = r.read(campaign/'evaluation_process_exit.json')
    assert prior_failure['returncode'] == 1 and prior_failure['actual_exit_tail_observed']
    assert prior_failure['cpu_seconds'] == report['prior_evaluation_native_cpu']
    assert report['classical'][0]['case'] == 'B1' and report['classical'][0]['n'] == 257 and report['classical'][0]['disposition'] == 'failed'
    result = dict(status='passed', checked_spline_endpoints=checked, checked_classical_controls=classical_checked,
        maximum_metric_difference=maximum_scalar_difference, decisions=decisions, families=families,
        manifest_sha256=r.sha(campaign/'manifest.json'), report_sha256=r.sha(output/'evaluation_report.json'),
        audit_source_sha256=r.sha(__file__), cpu_seconds_observed=time.process_time(),
        wall_seconds=time.perf_counter()-began, cost_exclusion='Final serialization/exit tail',
        independence='Separate root reconstruction and calculations; same author, not an independent reviewer')
    r.once(output/'root_result_audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
