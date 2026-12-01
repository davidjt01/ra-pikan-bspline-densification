"""Create-once independent evaluation after the complete training barrier."""
from __future__ import annotations
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'
INNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INNER))
from experiments import run_intended_regime_screen_20261020 as runner


def physical_metrics(prediction, reference):
    import numpy as np
    w, target = reference['weights'], reference['target']
    error = prediction-target
    absolute = float(np.sqrt(w@(error*error)))
    return dict(relative_l2=absolute/float(np.sqrt(w@(target*target))),
                absolute_l2=absolute, rmse=absolute/float(np.sqrt(w.sum())),
                mae=float(w@np.abs(error)/w.sum()),
                max_absolute_error=float(np.max(np.abs(error))))


def independent_strong(problem, edges, coefficients, order):
    """Independent physical tensor rule, normalized by space-time volume two."""
    import numpy as np
    from numpy.polynomial.legendre import leggauss
    z, w = leggauss(order)
    def axis(e):
        half = np.diff(e)/2
        return (e[:-1, None]+half[:, None]*(1+z)).ravel(), (half[:, None]*w).ravel()
    t, wt = axis(np.linspace(0, 1, problem.nt+1))
    x, wx = axis(2*np.asarray(edges)-1)
    tt, xx = np.meshgrid(t, x, indexing='ij')
    points = np.column_stack([tt.ravel(), xx.ravel()])
    jets = [a+b for a, b in zip(problem.base(points), problem.field(points, edges, coefficients))]
    residual = problem.residual(points, jets)
    return float(np.outer(wt, wx).ravel()@(residual*residual)/2)


def endpoint(problem, edges, coefficients, reference, metadata, guard=lambda: None):
    import numpy as np
    prediction = problem.base(reference['points'])[0]+problem.field(reference['points'], edges, coefficients)[0]
    runner.require(np.isfinite(prediction).all(), 'Nonfinite prediction')
    metrics = physical_metrics(prediction, reference)
    norms = {}
    for q in (8, 12, 24):
        guard()
        norms[str(q)] = independent_strong(problem, edges, coefficients, q)
    delta = abs(norms['12']-norms['24'])/max(norms['24'], 1e-30)
    conditions = problem.conditions(edges, coefficients)
    return dict(**metrics, strong_squared=norms, integration_difference=delta,
                integration_pass=delta <= .01, conditions=conditions,
                conditions_pass=max(conditions.values()) <= 1e-10,
                reference_error_adequate=bool(metadata['coarse_fine_pass'] and
                    metadata['absolute_difference'] <= .05*metrics['absolute_l2'] and
                    metadata['maximum_difference'] <= .05*metrics['max_absolute_error']))


def assess(rows, reference_metadata, classical_rows):
    import numpy as np
    cases = {}
    for case in runner.CASES:
        final = [r for r in rows if r['configuration']['case'] == case and r['budget_cpu_seconds'] == 100]
        if len(final) != 7 or any(r['values'] is None for r in final):
            cases[case] = dict(assessable=False, promising=False, reason='Missing prescribed endpoint')
            continue
        def pick(rep, moving, seed=None):
            return [r for r in final if r['configuration']['representation'] == rep and
                    r['configuration']['relocate'] == moving and
                    (seed is None or r['configuration']['seed'] == seed)]
        candidate = pick('tangent', True)
        controls = pick('dense', True)
        control = min(controls, key=lambda r: r['values']['relative_l2'])
        cv = control['values']
        med = {k: float(np.median([r['values'][k] for r in candidate]))
               for k in ('relative_l2', 'absolute_l2', 'max_absolute_error')}
        comparisons = [dict(seed=r['configuration']['seed'],
                            l2=r['values']['relative_l2']/cv['relative_l2'],
                            maximum=r['values']['max_absolute_error']/cv['max_absolute_error'])
                       for r in candidate]
        geometry = []
        improvement_checks = []
        ref = reference_metadata[case]
        def adequate_reduction(a, b):
            # Only positive reductions are claims; zero/negative differences are not wins.
            differences = (b['absolute_l2']-a['absolute_l2'],
                           b['max_absolute_error']-a['max_absolute_error'])
            uncertainties = (ref['absolute_difference'], ref['maximum_difference'])
            return all(d <= 0 or u <= .05*d for d, u in zip(differences, uncertainties))
        for r in candidate:
            fixed = pick('tangent', False, r['configuration']['seed'])[0]['values']
            value = r['values']
            geometry.append(dict(seed=r['configuration']['seed'],
                                 l2=value['relative_l2']/fixed['relative_l2'],
                                 maximum=value['max_absolute_error']/fixed['max_absolute_error']))
            improvement_checks.extend([adequate_reduction(value, cv), adequate_reduction(value, fixed)])
        gmed = {k: float(np.median([g[k] for g in geometry])) for k in ('l2', 'maximum')}
        actual_cpu = float(np.median([r['process_cost']['full_process_cpu_seconds_observed'] for r in candidate]))
        control_cpu = control['process_cost']['full_process_cpu_seconds_observed']
        accuracy = (med['relative_l2'] <= .8*cv['relative_l2'] and
                    med['max_absolute_error'] <= cv['max_absolute_error'] and
                    all(c['l2'] < 1 and c['maximum'] <= 1.1 for c in comparisons))
        cost = (med['relative_l2'] <= 1.1*cv['relative_l2'] and
                med['max_absolute_error'] <= 1.1*cv['max_absolute_error'] and actual_cpu <= .7*control_cpu)
        geometry_pass = gmed['l2'] <= .9 and gmed['maximum'] <= 1.1
        numerical = all(r['values']['integration_pass'] and r['values']['conditions_pass']
                        and r['values']['reference_error_adequate'] for r in final)
        reference_pass = all(improvement_checks) and adequate_reduction(med, cv)
        classical = [r for r in classical_rows if r['case'] == case]
        classical_comparison = [dict(n=r['n'], disposition=r['disposition'],
            candidate_l2_ratio=med['relative_l2']/r['metrics']['relative_l2'] if r.get('metrics') else None,
            candidate_maximum_ratio=med['max_absolute_error']/r['metrics']['max_absolute_error'] if r.get('metrics') else None,
            cpu_seconds=r.get('work', {}).get('cpu_seconds')) for r in classical]
        cases[case] = dict(assessable=True, primary_medians=med, selected_dense_model=control['configuration']['model'],
            selected_dense_values=cv, candidate_over_dense=comparisons, geometry_ratios=geometry, geometry_medians=gmed,
            candidate_actual_cpu_median=actual_cpu, selected_dense_actual_cpu=control_cpu,
            accuracy_signal=bool(accuracy), cost_signal=bool(cost), geometry_pass=bool(geometry_pass),
            numerical_adequacy=bool(numerical), reference_reduction_adequacy=bool(reference_pass),
            promising=bool((accuracy or cost) and geometry_pass and numerical and reference_pass),
            classical_comparison=classical_comparison)
    families = {f: any(v['promising'] for c, v in cases.items() if c.startswith(f)) for f in ('B', 'L')}
    advance = all(families.values())
    decision = ('prepare_all_four_full_protocol' if advance else
                'separate_scope_decision_required' if any(families.values()) else 'close_screen_no_full_budget')
    return dict(cases=cases, families=families, advance=advance, decision=decision,
                scope='Two-start development screen; no statistical, representative-PDE or neural-KAN claim')


class LocalBudgetExceeded(RuntimeError):
    pass


def evaluate(campaign):
    campaign = Path(campaign).resolve()
    began = time.perf_counter()
    manifest = runner.verify_manifest(campaign)
    terminal = runner.require_training_terminal(manifest, campaign)
    runner.require(terminal['controller_error'] is None, 'Infrastructure interruption requires separate decision')
    runner.once(campaign/'evaluation_started.json', dict(**runner.identity(os.getpid()),
        parent_pid=os.getppid(), manifest_sha256=runner.sha(campaign/'manifest.json'), utc_unix=time.time()))
    import numpy as np
    from experiments.full_validation.intended_regime_problems_20261020 import factory
    from experiments.intended_regime_references_20261020 import reference, classical, predict
    def guard():
        resource = runner.resource_snapshot()
        runner.require(time.process_time() <= 1800 and time.perf_counter()-began <= 3600, 'Evaluation global CPU/wall limit')
        runner.require(resource['process_peak_gib'] <= 3 and resource['host_available_gib'] >= 1.5, 'Evaluation memory limit')
        return resource
    try:
        references, metadata, classical_rows, rows = {}, {}, [], []
        refcpu, refwall = time.process_time(), time.perf_counter()
        def reference_guard():
            guard()
            runner.require(time.process_time()-refcpu <= 600 and time.perf_counter()-refwall <= 1200, 'Reference allowance exceeded')
        for case, spec in runner.CASES.items():
            arrays, meta = reference(case, spec, reference_guard)
            d = campaign/'references'/case
            d.mkdir(parents=True)
            np.savez_compressed(d/'reference.npz', **arrays)
            meta.update(sha256=runner.sha(d/'reference.npz'))
            runner.once(d/'reference.json', meta)
            references[case], metadata[case] = arrays, meta
            guard()
        for case, spec in runner.CASES.items():
            for n in (257, 513):
                cpu, wall = time.process_time(), time.perf_counter()
                def classical_guard():
                    guard()
                    if time.process_time()-cpu > 100 or time.perf_counter()-wall > 300:
                        raise LocalBudgetExceeded('Classical control ceiling')
                d = campaign/'classical'/f'{case}_{n}'
                d.mkdir(parents=True)
                try:
                    arrays, work = classical(spec, n, guard=classical_guard)
                    classical_guard()
                    metrics = physical_metrics(predict(arrays, references[case]['points']), references[case])
                    np.savez_compressed(d/'solution.npz', **arrays)
                    result = dict(case=case, n=n, disposition='complete', metrics=metrics, work=work,
                                  cost_note='Solver-function CPU; shared evaluation imports, metric/serialization costs charged in aggregate. Not isolated wall timing.',
                                  sha256=runner.sha(d/'solution.npz'))
                except LocalBudgetExceeded as exc:
                    result = dict(case=case, n=n, disposition='failed', error=str(exc),
                                  work=dict(cpu_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))
                runner.once(d/'receipt.json', result)
                classical_rows.append(result)
        for cfg in manifest['jobs']:
            job = runner.key(cfg)
            d = campaign/'runs'/job
            disposition = terminal['dispositions'][job]
            values = {}
            if disposition == 'complete':
                receipt = runner.read(d/'fit_complete.json')
                inputs = runner.read(d/'training_inputs.json')
                runner.require(runner.sha(d/'training_inputs.json') == receipt['training_inputs_sha256'] and
                    inputs['reference_used'] is False and inputs['reference_files_accessed'] is False and
                    inputs['old_campaign_files_accessed'] is False and receipt['reference_used'] is False,
                    'Training provenance differs')
                cost = runner.read(d/'process_exit.json')
                runner.require(cost == terminal['process_costs'][job] and cost['cost_tail_observed'], 'Final process cost not verified')
                p = factory(cfg['problem'], cfg['nt'])
                cache = {}
                with np.load(d/'trajectory.npz', allow_pickle=False) as archive:
                    for budget in runner.BUDGETS:
                        index = runner.select_cpu_index(archive['cpu_seconds'], budget)
                        if index not in cache:
                            cache[index] = endpoint(p, archive['breaks'][index], archive['coefficients'][index],
                                                    references[cfg['case']], metadata[cfg['case']], guard)
                            cache[index].update(state_index=index, selected_cpu_seconds=float(archive['cpu_seconds'][index]))
                        values[str(budget)] = cache[index]
                runner.once(d/'evaluation.json', dict(configuration=cfg, budgets=values,
                    trajectory_sha256=receipt['trajectory_sha256'], manifest_sha256=runner.sha(campaign/'manifest.json')))
            for budget in runner.BUDGETS:
                rows.append(dict(id=job, configuration=cfg, budget_cpu_seconds=budget, disposition=disposition,
                    values=values.get(str(budget)), process_cost=terminal['process_costs'].get(job),
                    fit_stop=receipt['stop'] if disposition == 'complete' else None,
                    fit_updates=receipt['updates'] if disposition == 'complete' else None))
            guard()
        assessment = assess(rows, metadata, classical_rows)
        runner.verify_manifest(campaign)
        runner.require_training_terminal(manifest, campaign)
        for case, meta in metadata.items():
            runner.require(runner.sha(campaign/'references'/case/'reference.npz') == meta['sha256'], 'Reference changed')
        report = dict(status='complete', rows=rows, assessment=assessment, classical=classical_rows,
            reference_metadata=metadata, intended_fits=28, intended_endpoints=84,
            available_endpoints=sum(r['values'] is not None for r in rows),
            manifest_sha256=runner.sha(campaign/'manifest.json'),
            training_terminal_sha256=runner.sha(campaign/'training_phase_terminal.json'),
            successful_training_cpu=terminal['successful_cpu_seconds_observed'],
            failed_training_cpu=terminal['failed_cpu_seconds_observed'],
            evaluation_cpu_seconds_observed=time.process_time(), wall_seconds=time.perf_counter()-began,
            resources=guard(), cost_note='Evaluation includes reference/classical costs; external supervisor retains exit tail.')
        runner.once(campaign/'evaluation_report.json', report)
        runner.once(campaign/'evaluation_terminal.json', dict(status='complete',
            report_sha256=runner.sha(campaign/'evaluation_report.json'),
            manifest_sha256=runner.sha(campaign/'manifest.json'), decision=assessment['decision']))
        print(assessment['decision'], flush=True)
        return report
    except BaseException as exc:
        runner.once(campaign/'evaluation_failure.json', dict(error=repr(exc), traceback=traceback.format_exc(),
            cpu_seconds_observed=time.process_time(), wall_seconds=time.perf_counter()-began))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, required=True)
    evaluate(parser.parse_args().campaign)
