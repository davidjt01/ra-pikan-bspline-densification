"""Measured engineering validation; never imports production reference values."""
import os
import sys
import time
import unittest
from pathlib import Path
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '2'
INNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INNER))
from experiments import run_remaining_full_20261023 as runner


def main():
    runner.require(not runner.OUT.exists(), 'Preparation cannot modify a frozen campaign')
    began = time.perf_counter()
    directory = INNER/'results/full_new_method/remaining_full_preparation_20261023'
    directory.mkdir(exist_ok=True)
    number = len(list(directory.glob('attempt_*.json')))+1
    suite = unittest.TestSuite()
    for name in ('test_remaining_full_neural_20261023.py', 'test_remaining_full_20261023.py',
                 'test_evaluate_remaining_full_20261023.py'):
        suite.addTests(unittest.defaultTestLoader.discover(str(INNER/'tests'), pattern=name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    resource = runner.resource_snapshot()
    prior = [runner.read(p) for p in directory.glob('attempt_*.json')]
    cumulative_cpu = sum(r['full_process_cpu_seconds_observed'] for r in prior)+time.process_time()
    cumulative_wall = sum(r['wall_seconds_observed'] for r in prior)+time.perf_counter()-began
    passed = result.wasSuccessful() and cumulative_cpu <= 600 and cumulative_wall <= 3600 and resource['process_peak_gib'] <= runner.RESOURCES['worker_peak_gib']
    receipt = dict(passed=passed, tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        failure_details=[dict(test=str(t), traceback=detail) for t, detail in result.failures+result.errors],
        full_process_cpu_seconds_observed=time.process_time(), wall_seconds_observed=time.perf_counter()-began,
        cumulative_cpu_seconds_observed=cumulative_cpu, cumulative_wall_seconds_observed=cumulative_wall,
        resource=resource, bindings=runner.bindings(), runtime=runner.runtime(),
        cost_exclusion='Final source hashing, serialization and process exit tail; earlier shell/code-generation work unmeasured',
        fixtures='Synthetic lifecycle/assessment and separate engineering physics; no production fits/references generated')
    runner.once(directory/f'attempt_{number:02d}.json', receipt)
    if passed:
        # Immutable numbered attempts retain every earlier result; this unfrozen
        # preparation pointer identifies the currently reviewed source revision.
        (runner.atomic if runner.PREP.exists() else runner.once)(runner.PREP, receipt)
    print('PREPARATION', passed, 'CPU', cumulative_cpu, 'PEAK_GIB', resource['process_peak_gib'], flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
