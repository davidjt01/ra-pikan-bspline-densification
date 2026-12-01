"""Explicit fixed completion: never retry the failed B1_257 control."""
from pathlib import Path
import os
import sys
import argparse
import time
import traceback
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '2'
INNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INNER))
from experiments import run_intended_regime_screen_20261020 as r

OUT = r.OUT/'evaluation_completion_20261020'
DECISION = r.OUTER/'paper_eswa/INTENDED_REGIME_EVALUATION_COMPLETION_DECISION_20261020.md'
TEST = INNER/'tests/test_complete_intended_regime_evaluation_20261020.py'
PREP = r.OUT/'evaluation_completion_preparation.json'


def classified_classical(solve, spec, n, guard):
    """Only numerical failures are terminal data; integrity/resource faults escape."""
    cpu, wall = time.process_time(), time.perf_counter()
    from experiments.evaluate_intended_regime_screen_20261020 import LocalBudgetExceeded
    try:
        arrays, work = solve(spec, n, guard=guard)
        guard()
        return arrays, dict(disposition='complete', work=work)
    except (FloatingPointError, LocalBudgetExceeded) as exc:
        error = repr(exc)
    except RuntimeError as exc:
        if str(exc) != 'Required step size is less than spacing between numbers.':
            raise
        error = repr(exc)
    return None, dict(disposition='failed', error=error,
        work=dict(cpu_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


def bindings():
    paths = [Path(__file__), TEST, DECISION, PREP, r.OUT/'manifest.json',
             r.OUT/'evaluation_failure.json', r.OUT/'evaluation_process_exit.json',
             r.OUT/'training_phase_terminal.json']
    paths += list((r.OUT/'references').glob('*/reference.npz'))+list((r.OUT/'references').glob('*/reference.json'))
    return {str(p.resolve()): r.sha(p) for p in paths}


def freeze():
    r.verify_manifest()
    terminal = r.require_training_terminal(r.verify_manifest())
    r.require(set(terminal['dispositions'].values()) == {'complete'}, 'Original training completeness differs')
    prep = r.read(PREP)
    r.require(prep['passed'] and prep['source_sha256'] == r.sha(__file__) and prep['test_sha256'] == r.sha(TEST),
              'Completion preparation changed')
    failure = r.read(r.OUT/'evaluation_failure.json')
    r.require("Required step size is less than spacing between numbers." in failure['error'], 'Failure diagnosis changed')
    r.require([p.name for p in (r.OUT/'classical').iterdir()] == ['B1_257'] and
              not any((r.OUT/'classical'/'B1_257').iterdir()), 'Attempted-control inventory differs')
    prior = r.read(r.OUT/'evaluation_process_exit.json')
    r.require(prior['returncode'] == 1 and prior['actual_exit_tail_observed'], 'Prior exit cost not retained')
    OUT.mkdir()
    r.once(OUT/'manifest.json', dict(bindings=bindings(), parent_manifest_sha256=r.sha(r.OUT/'manifest.json'),
        failed_controls=['B1_257'], unattempted_controls=[dict(case=c, n=n) for c in r.CASES for n in (257, 513) if (c,n) != ('B1',257)],
        remaining_cpu=1800-prior['cpu_seconds'], remaining_wall=3600-prior['wall_seconds'],
        prior_cpu=prior['cpu_seconds'], prior_wall=prior['wall_seconds'],
        method_and_gates_unchanged=True, no_retry=True))
    return verify()


def verify():
    m = r.read(OUT/'manifest.json')
    r.require(m['bindings'] == bindings(), 'Completion bindings changed')
    r.verify_manifest()
    r.require_training_terminal(r.verify_manifest())
    return m


def complete():
    m = verify()
    start = time.perf_counter()
    r.once(OUT/'evaluation_started.json', dict(**r.identity(os.getpid()), parent_pid=os.getppid(),
        manifest_sha256=r.sha(OUT/'manifest.json'), utc_unix=time.time()))
    import numpy as np
    from experiments import evaluate_intended_regime_screen_20261020 as e
    from experiments.intended_regime_references_20261020 import classical, predict
    from experiments.full_validation.intended_regime_problems_20261020 import factory
    def guard():
        resource = r.resource_snapshot()
        r.require(time.process_time() <= m['remaining_cpu'] and time.perf_counter()-start <= m['remaining_wall'], 'Completion global resource limit')
        r.require(resource['process_peak_gib'] <= 3 and resource['host_available_gib'] >= 1.5, 'Completion memory limit')
        return resource
    try:
        references, metadata = {}, {}
        for case in r.CASES:
            directory = r.OUT/'references'/case
            metadata[case] = r.read(directory/'reference.json')
            with np.load(directory/'reference.npz', allow_pickle=False) as z:
                references[case] = {k: z[k].copy() for k in z.files}
        classical_rows = [dict(case='B1', n=257, disposition='failed',
            error=r.read(r.OUT/'evaluation_failure.json')['error'],
            work=dict(cpu_seconds=None, cpu_lower_bound=0.,
                      cpu_upper_bound=m['prior_cpu']-sum(x['cpu_seconds'] for x in metadata.values())),
            cost_note='Failed original attempt retained; full prior evaluation charged once; no retry.')]
        r.once(OUT/'B1_257_retained_failure.json', classical_rows[0])
        for cfg in m['unattempted_controls']:
            case, n = cfg['case'], cfg['n']
            cpu, wall = time.process_time(), time.perf_counter()
            directory = OUT/'classical'/f'{case}_{n}'
            directory.mkdir(parents=True)
            r.once(directory/'started.json', dict(**r.identity(os.getpid()), cpu_seconds_at_start=cpu,
                configuration=cfg, utc_unix=time.time()))
            def local_guard():
                guard()
                if time.process_time()-cpu > 100 or time.perf_counter()-wall > 300:
                    raise e.LocalBudgetExceeded('Classical control ceiling')
            arrays, result = classified_classical(classical, r.CASES[case], n, local_guard)
            result.update(cfg)
            if arrays is not None:
                result['metrics'] = e.physical_metrics(predict(arrays, references[case]['points']), references[case])
                np.savez_compressed(directory/'solution.npz', **arrays)
                result['sha256'] = r.sha(directory/'solution.npz')
                result['cost_note'] = 'Solver-function CPU; shared imports and metric/serialization charged in aggregate'
            r.once(directory/'receipt.json', result)
            classical_rows.append(result)
        parent = r.verify_manifest()
        terminal = r.require_training_terminal(parent)
        rows = []
        for cfg in parent['jobs']:
            job = r.key(cfg)
            directory = r.OUT/'runs'/job
            receipt = r.read(directory/'fit_complete.json')
            inputs = r.read(directory/'training_inputs.json')
            r.require(r.sha(directory/'training_inputs.json') == receipt['training_inputs_sha256']
                and all(inputs[k] is False for k in ('reference_used','reference_files_accessed','old_campaign_files_accessed')),
                'Training input integrity differs')
            cost = r.read(directory/'process_exit.json')
            r.require(cost == terminal['process_costs'][job] and cost['cost_tail_observed'], 'Cost integrity differs')
            problem, cache, values = factory(cfg['problem'], cfg['nt']), {}, {}
            with np.load(directory/'trajectory.npz', allow_pickle=False) as z:
                for budget in r.BUDGETS:
                    index = r.select_cpu_index(z['cpu_seconds'], budget)
                    if index not in cache:
                        cache[index] = e.endpoint(problem, z['breaks'][index], z['coefficients'][index],
                            references[cfg['case']], metadata[cfg['case']], guard)
                        cache[index].update(state_index=index, selected_cpu_seconds=float(z['cpu_seconds'][index]))
                    values[str(budget)] = cache[index]
                    rows.append(dict(id=job, configuration=cfg, budget_cpu_seconds=budget,
                        disposition='complete', values=values[str(budget)], process_cost=cost,
                        fit_stop=receipt['stop'], fit_updates=receipt['updates']))
            r.once(OUT/'runs'/job/'evaluation.json', dict(configuration=cfg, budgets=values,
                trajectory_sha256=receipt['trajectory_sha256'], manifest_sha256=r.sha(r.OUT/'manifest.json')))
        assessment = e.assess(rows, metadata, classical_rows)
        verify()
        report = dict(status='complete', intended_fits=28, intended_endpoints=84, available_endpoints=len(rows),
            rows=rows, reference_metadata=metadata, classical=classical_rows, assessment=assessment,
            manifest_sha256=r.sha(r.OUT/'manifest.json'), completion_manifest_sha256=r.sha(OUT/'manifest.json'),
            training_terminal_sha256=r.sha(r.OUT/'training_phase_terminal.json'),
            prior_evaluation_native_cpu=m['prior_cpu'], completion_cpu_seconds_observed=time.process_time(),
            cumulative_evaluation_cpu_seconds_observed=m['prior_cpu']+time.process_time(),
            wall_seconds=time.perf_counter()-start, resource=guard(),
            cost_note='Failed prior attempt retained; no reference/fit/control retries; owner records exit tail')
        r.once(OUT/'evaluation_report.json', report)
        r.once(OUT/'evaluation_terminal.json', dict(status='complete', report_sha256=r.sha(OUT/'evaluation_report.json'),
            decision=assessment['decision'], failed_classical_controls=[f"{c['case']}_{c['n']}" for c in classical_rows if c['disposition']=='failed']))
        print(assessment['decision'], flush=True)
    except BaseException as exc:
        r.once(OUT/'evaluation_failure.json', dict(error=repr(exc), traceback=traceback.format_exc(),
            cpu_seconds_observed=time.process_time(), wall_seconds=time.perf_counter()-start))
        raise


def supervise():
    from experiments.supervise_intended_regime_screen_20261020 import phase
    m = verify()
    r.once(OUT/'supervisor_started.json', dict(**r.identity(os.getpid()), parent_pid=os.getppid(), utc_unix=time.time()))
    try:
        phase(OUT, 'evaluation', [sys.executable, str(Path(__file__)), 'complete'], 'evaluation_started.json',
              cpu_limit=m['remaining_cpu'], wall_limit=m['remaining_wall'])
        r.once(OUT/'supervisor_terminal.json', dict(status='complete',
            evaluation_report_sha256=r.sha(OUT/'evaluation_report.json'), cpu_seconds_observed=time.process_time()))
    except BaseException as exc:
        r.once(OUT/'supervisor_failure.json', dict(error=repr(exc), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('freeze', 'supervise', 'complete'))
    {'freeze': freeze, 'supervise': supervise, 'complete': complete}[parser.parse_args().action]()
