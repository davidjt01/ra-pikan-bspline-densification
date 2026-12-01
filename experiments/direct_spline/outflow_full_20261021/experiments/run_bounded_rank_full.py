"""Author-requested full evaluation of the unchanged phase58 rank repair.

Freeze first, then --run. Completed scientific outcomes are immutable. This
driver changes experiment coverage and orchestration, never the solver update.
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '2')

import numpy as np
import scipy
from experiments import run_full_validation as common
from experiments import run_full_other_benchmarks as other
from experiments.full_validation import bounded_rank, solver
from experiments.full_validation.parabolic import Parabolic
from experiments.full_validation.other_problems import factory
from experiments.run_revision import digest_arrays

BASE = ROOT / 'results/full_new_method'
OUT = BASE / 'bounded_rank_full_20260921'
PROTOCOL = ROOT.parent / 'paper_eswa/BOUNDED_RANK_FULL_CAMPAIGN_PROTOCOL_20260921.md'
SEEDS = list(range(61001, 61011))
BUDGETS = [20, 100, 300, 1000]
STAGES = ['main', 'sensitivity', 'isolated']
ANCHORS = ['ac0035', 'burg00075', 'adv100', 'adv500']
PHASES = ['phase51_parabolic', 'phase52_other_benchmarks', 'phase53_sensitivity',
          'phase54_competitors', 'phase55_isolated', 'phase56_classical',
          'phase57_neural_isolated']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sources():
    files = other.sources() + [Path(__file__), Path(bounded_rank.__file__),
        ROOT / 'tests/test_bounded_rank.py', ROOT / 'tests/test_bounded_rank_full.py']
    files += list((ROOT / 'src').rglob('*.py'))
    # run_revision and its imported support files are already used by the
    # historical runners; freeze them explicitly as transitive dependencies.
    files += [ROOT / 'experiments/run_revision.py']
    return sorted(set(p.resolve() for p in files))


def source_record():
    return {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in sources()}


def source_hash(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def problem_for(cfg):
    if cfg['problem']['kind'] in ('adv_diff', 'duffing'):
        return factory(**cfg['problem'], nt=cfg['nt'])
    return Parabolic(**cfg['problem'], nt=cfg['nt'])


def configurations(smoke=False):
    jobs = []
    templates = common.configurations() + other.configurations()
    for old in templates:
        model = old['model']
        if model.startswith('tangent_'):
            cfg = {**old, 'model': model.replace('tangent_', 'bounded_rank_', 1),
                   'engine': 'bounded_rank', 'stage': 'main'}
            if cfg['seed']:
                cfg['seed'] += 10000
        elif model.startswith('direct_'):
            cfg = {**old, 'engine': 'original', 'stage': 'main'}
        else:
            continue
        jobs.append(cfg)
    variants = [(f'{k}_{v}', {k: v}) for k, values in [
        ('rank', [3, 7]), ('nx', [16, 48]), ('nt', [4, 16]),
        ('knot_fraction', [.125, .5]), ('min_width', [1e-6, 1e-4])]
        for v in values]
    for case in ('ac005', 'burg0005'):
        default = next(c for c in jobs if c['case'] == case and
                       c['model'] == 'bounded_rank_movable')
        for seed in SEEDS[:3]:
            for variant, changes in variants:
                jobs.append({**default, **changes, 'stage': 'sensitivity',
                             'seed': seed, 'variant': variant})
    for case in ANCHORS:
        models = sorted({c['model'] for c in jobs if c['case'] == case and
                         (c['model'].startswith('direct_') or c['model'] in
                          ('bounded_rank_fixed', 'bounded_rank_movable'))})
        for model in models:
            default = next(c for c in jobs if c['case'] == case and
                           c['model'] == model and c['stage'] == 'main' and
                           c['seed'] in (0, SEEDS[0]))
            for repetition in range(3):
                jobs.append({**default, 'stage': 'isolated',
                             'timing_repetition': repetition})
    if smoke:
        selected = []
        for case in ('ac005', 'burg0005', 'adv100', 'duffing'):
            for model in ('bounded_rank_fixed', 'bounded_rank_movable',
                          'bounded_rank_movable_fixed_points'):
                cfg = next(c for c in jobs if c['case'] == case and
                           c['model'] == model and c['stage'] == 'main')
                selected.append({**cfg, 'nt': 1 if case == 'duffing' else 3,
                    'nx': 6, 'rank': 3, 'max_cpu': 15., 'max_updates': 3,
                    'sobol_power': 8, 'smoke': True})
        # Exercise the original direct-solver dispatch as well.
        cfg = next(c for c in jobs if c['case'] == 'ac005' and
                   c['model'] == 'direct_8x16_movable' and c['stage'] == 'main')
        selected.append({**cfg, 'nt': 3, 'nx': 6, 'max_cpu': 15.,
                         'max_updates': 3, 'smoke': True})
        jobs = selected
    order = np.random.default_rng(20260921).permutation(len(jobs))
    return [jobs[i] for i in order]


def reference_inputs(cases):
    rows = {}
    for case in sorted(cases):
        phase = 'phase52_other_benchmarks' if case in other.CASES else 'phase51_parabolic'
        directory = BASE / phase / 'references' / case
        metadata = read(directory / 'reference.json')
        if sha(directory / 'reference.npz') != metadata['sha256']:
            raise RuntimeError('Reference hash mismatch: ' + case)
        rows[case] = {name: {'path': str((directory / name).relative_to(ROOT)),
                            'sha256': sha(directory / name)}
                      for name in ('reference.json', 'reference.npz')}
    return rows


def freeze(out, smoke=False, workers=8):
    if (out / 'manifest.json').exists():
        manifest = read(out / 'manifest.json')
        verify_source(manifest)
        if manifest['smoke'] != smoke or manifest['workers'] != workers:
            raise RuntimeError('Frozen execution arguments differ')
        return manifest
    jobs = configurations(smoke)
    out.mkdir(parents=True, exist_ok=True)
    source_files = source_record()
    for relative, expected in source_files.items():
        dest = out / 'source_snapshot' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, dest)
        assert sha(dest) == expected
    references = reference_inputs({c['case'] for c in jobs})
    for case, files in references.items():
        for name, info in files.items():
            dest = out / 'references' / case / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / info['path'], dest)
    archived = []
    if not smoke:
        for phase in PHASES:
            directory = BASE / phase
            for path in [directory / 'manifest.json', *sorted(directory.glob('runs/*/result.json')),
                         *sorted(directory.glob('runs/*/failure.json'))]:
                relative = path.relative_to(BASE)
                dest = out / 'archived_records' / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
                archived.append({'origin': str(path.relative_to(ROOT)),
                                 'copy': str(dest.relative_to(out)), 'sha256': sha(path)})
    shutil.copyfile(PROTOCOL, out / 'frozen_protocol.md')
    manifest = dict(schema=1, method='unchanged phase58 bounded-rank repair',
        source_files=source_files, source_sha256=source_hash(source_files),
        protocol_sha256=sha(PROTOCOL), jobs=jobs, references=references,
        archived_records=archived, workers=workers, threads=2, smoke=smoke,
        budgets=BUDGETS, stages=STAGES, fresh_seeds=SEEDS,
        created_unix=time.time(), environment=dict(python=sys.version,
            executable=sys.executable, numpy=np.__version__, scipy=scipy.__version__,
            platform=platform.platform(), logical_cpus=os.cpu_count()),
        interpretation='Author-requested extension after a failed screen; previously studied physical cases.')
    write(out / 'manifest.json', manifest)
    return manifest


def verify_source(manifest):
    for relative, expected in manifest['source_files'].items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError('Frozen source differs: ' + relative)
    if sha(PROTOCOL) != manifest['protocol_sha256']:
        raise RuntimeError('Frozen protocol differs')


def selected_index(times, budget):
    times = np.asarray(times)
    if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError('Invalid trajectory CPU clock')
    eligible = np.flatnonzero(times <= budget)
    if not len(eligible):
        raise ValueError('No eligible state')
    return int(eligible[-1])


def lock(path):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, 'w') as handle:
        handle.write(str(os.getpid()))


def scientific_exception(exc):
    return isinstance(exc, (np.linalg.LinAlgError, FloatingPointError, OverflowError))


def fit_job(out, jobid):
    manifest = read(out / 'manifest.json')
    verify_source(manifest)
    cfg = next(c for c in manifest['jobs'] if common.key(c) == jobid)
    directory = out / 'runs' / jobid
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'fit_complete.json').exists() or (directory / 'failure.json').exists():
        return
    lock(directory / 'RUNNING.lock')
    try:
        write(directory / 'configuration.json', cfg)
        problem = problem_for(cfg)
        fit_function = bounded_rank.fit if cfg['engine'] == 'bounded_rank' else solver.fit
        path = history = None
        stop = 'running'
        if (directory / 'progress.json').exists():
            path, history, stop = common.load_checkpoint(directory)
        started_cpu, started_wall = time.process_time(), time.perf_counter()
        if stop == 'running':
            path, history, info = fit_function(problem, cfg, path, history,
                lambda p, h, s: common.save_checkpoint(directory, p, h, s))
        else:
            info = dict(stop=stop, cpu_seconds=float(path[-1]['cpu_seconds']),
                wall_seconds=float(path[-1]['wall_seconds']), updates=len(history),
                recovered_terminal_checkpoint=True)
        rank = int(np.linalg.matrix_rank(path[-1]['coefficients'],
                   tol=1e-12 * np.linalg.norm(path[-1]['coefficients'], 2)))
        record = dict(config=cfg, fit=info, source_sha256=manifest['source_sha256'],
            protocol_sha256=manifest['protocol_sha256'],
            trajectory_sha256=sha(directory / 'trajectory.npz'),
            reference_used_for_fitting=False, field_shape=list(path[-1]['coefficients'].shape),
            effective_rank=rank, stored_coefficient_scalars=int(path[-1]['coefficients'].size),
            geometry_scalars=cfg['nx'] - 1 if cfg['relocate'] else 0,
            invocation_fit_including_final_checkpoint_cpu=time.process_time() - started_cpu,
            invocation_fit_including_final_checkpoint_wall=time.perf_counter() - started_wall,
            execution_context=dict(threads=2, workers=1 if cfg['stage'] == 'isolated' else manifest['workers'],
                                   timing='isolated' if cfg['stage'] == 'isolated' else 'concurrent throughput'))
        if cfg['sampling'] == 'fixed':
            points, weights = problem.fixed_points(cfg['seed'], cfg['sobol_power'])
            np.savez_compressed(directory / 'fixed_points.npz', points=points, weights=weights)
            record['fixed_points_sha256'] = digest_arrays([points, weights])
            record['fixed_points_file_sha256'] = sha(directory / 'fixed_points.npz')
        write(directory / 'fit_complete.json', record)
        print(cfg['stage'], cfg['case'], cfg['model'], cfg['seed'], info['stop'],
              info['updates'], round(info['cpu_seconds'], 2), flush=True)
    except Exception as exc:
        filename = 'failure.json' if scientific_exception(exc) else 'worker_error.json'
        write(directory / filename, dict(config=cfg, error=str(exc),
            traceback=traceback.format_exc(), source_sha256=manifest['source_sha256']))
        raise
    finally:
        (directory / 'RUNNING.lock').unlink(missing_ok=True)


def evaluate_job(out, jobid):
    from experiments.full_validation.references import metrics
    from experiments.full_validation.other_references import region_metrics
    manifest = read(out / 'manifest.json')
    verify_source(manifest)
    directory = out / 'runs' / jobid
    if (directory / 'result.json').exists() or (directory / 'failure.json').exists():
        return
    record = read(directory / 'fit_complete.json')
    cfg = record['config']
    if sha(directory / 'trajectory.npz') != record['trajectory_sha256']:
        raise RuntimeError('Corrupt trajectory: ' + jobid)
    reference_dir = out / 'references' / cfg['case']
    metadata = read(reference_dir / 'reference.json')
    if sha(reference_dir / 'reference.npz') != metadata['sha256']:
        raise RuntimeError('Corrupt reference')
    arrays = np.load(directory / 'trajectory.npz')
    reference = np.load(reference_dir / 'reference.npz')
    problem = problem_for(cfg)
    started_cpu, started_wall = time.process_time(), time.perf_counter()
    cache = {}

    def measure(index):
        if index not in cache:
            coefficients, edges = arrays['coefficients'][index], arrays['breaks'][index]
            values, prediction = metrics(problem, edges, coefficients, reference)
            if cfg['problem']['kind'] == 'adv_diff':
                values.update(region_metrics(reference, prediction, cfg['problem']['parameter']))
            singular = np.linalg.svd(coefficients, compute_uv=False)
            values.update(effective_rank=int(np.sum(singular > 1e-12 * singular[0])) if singular[0] else 0,
                state_index=index, selected_cpu_seconds=float(arrays['cpu_seconds'][index]),
                selected_wall_seconds=float(arrays['wall_seconds'][index]),
                reference_disagreement_fraction=float(metadata['relative_difference'] /
                                                       max(values['relative_l2'], 1e-30)))
            cache[index] = values
        return cache[index]

    budgets = {str(b): measure(selected_index(arrays['cpu_seconds'], b)) for b in BUDGETS}
    final = len(arrays['cpu_seconds']) - 1
    by_updates = {str(n): measure(min(n, final)) for n in [20, 100, 300, 1000]}
    terminal = measure(final)
    result = {**record, 'budgets': budgets, 'by_updates': by_updates,
        'terminal_metrics': terminal, 'terminal_eligible_at_1000_cpu': bool(arrays['cpu_seconds'][-1] <= 1000),
        'reference_check': metadata, 'applicability_failure': record['fit']['stop'] == 'rank_collapse',
        'evaluation_cpu_seconds': time.process_time() - started_cpu,
        'evaluation_wall_seconds': time.perf_counter() - started_wall}
    write(directory / 'result.json', result)


def count_outcomes(out, manifest):
    counts = dict(total=len(manifest['jobs']), fitted=0, evaluated=0, failed=0, pending=0)
    for cfg in manifest['jobs']:
        directory = out / 'runs' / common.key(cfg)
        failed = (directory / 'failure.json').exists()
        fitted = (directory / 'fit_complete.json').exists()
        evaluated = (directory / 'result.json').exists()
        if failed and (fitted or evaluated):
            raise RuntimeError('Conflicting terminal outcomes: ' + str(directory))
        counts['failed'] += int(failed)
        counts['fitted'] += int(fitted)
        counts['evaluated'] += int(evaluated)
        counts['pending'] += int(not (failed or fitted))
    return counts


def available_memory_gib():
    if os.name != 'nt':
        return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 2**30
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ('total', 'available', 'total_page',
                'available_page', 'total_virtual', 'available_virtual', 'extended')]
    state = MemoryStatus()
    state.length = ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        raise OSError('Cannot measure available memory')
    return state.available / 2**30


def status(out, manifest, stage, active=(), **extra):
    value = {**count_outcomes(out, manifest), 'stage': stage,
        'active': list(active), 'available_memory_gib': available_memory_gib(),
        'scheduler_pid': os.getpid(), 'updated_unix': time.time(), **extra}
    write(out / 'status.json', value)
    return value


def queue(out, manifest, jobs, evaluate=False, workers=8):
    waiting = []
    for cfg in jobs:
        directory = out / 'runs' / common.key(cfg)
        if (directory / 'failure.json').exists():
            continue
        target = 'result.json' if evaluate else 'fit_complete.json'
        if not (directory / target).exists():
            waiting.append(cfg)
    active, finished = [], 0
    stage = jobs[0]['stage'] + ('_evaluation' if evaluate else '_fitting') if jobs else 'empty'
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    last_status = 0.
    try:
        while waiting or active:
            for entry in active[:]:
                code = entry['process'].poll()
                if code is None:
                    continue
                entry['handle'].close()
                directory = out / 'runs' / entry['id']
                expected = directory / ('result.json' if evaluate else 'fit_complete.json')
                failure = directory / 'failure.json'
                active.remove(entry)
                if code and (evaluate or not failure.exists()):
                    raise RuntimeError(f"Unexpected worker exit {code}: {entry['id']}; see its log")
                if not expected.exists() and not failure.exists():
                    raise RuntimeError('Worker produced no terminal artifact: ' + entry['id'])
                finished += 1
                counts = count_outcomes(out, manifest)
                print(stage, 'finished', finished, 'fitted', counts['fitted'],
                      'evaluated', counts['evaluated'], 'failed', counts['failed'], flush=True)
            if waiting and len(active) < workers and available_memory_gib() >= 2.6:
                cfg = waiting.pop(0)
                jobid = common.key(cfg)
                (out / 'logs').mkdir(exist_ok=True)
                handle = (out / 'logs' / (jobid + ('_evaluation' if evaluate else '') + '.log')).open('ab', buffering=0)
                command = [sys.executable, '-u', str(Path(__file__).resolve()),
                           '--output', str(out), '--job', jobid]
                if evaluate:
                    command.append('--evaluate')
                flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                    stdout=handle, stderr=subprocess.STDOUT, creationflags=flags)
                active.append(dict(process=process, handle=handle, id=jobid,
                    case=cfg['case'], model=cfg['model'], seed=cfg['seed'], started_unix=time.time()))
            if time.time() - last_status >= 10:
                status(out, manifest, stage, [dict(id=e['id'], pid=e['process'].pid,
                    case=e['case'], model=e['model'], seed=e['seed'], started_unix=e['started_unix']) for e in active],
                    stage_remaining=len(waiting) + len(active), worker_limit=workers)
                last_status = time.time()
            time.sleep(1)
    finally:
        # If infrastructure fails, allow owned workers to save their outcomes
        # before leaving a stopped scheduler; no background fits are orphaned.
        for entry in active:
            entry['process'].wait()
            entry['handle'].close()


def inference_pair(movable, fixed):
    from scipy.stats import wilcoxon
    ratios = np.asarray(movable, float) / np.asarray(fixed, float)
    if not np.isfinite(ratios).all() or np.any(ratios <= 0):
        raise ValueError('Invalid paired ratios')
    logs = np.log(ratios)
    pvalue = 1. if np.all(logs == 0) else float(wilcoxon(logs, alternative='two-sided').pvalue)
    sample = np.random.default_rng(20260921).choice(ratios, size=(20000, len(ratios)), replace=True)
    interval = np.quantile(np.median(sample, axis=1), [.025, .975])
    return dict(median_paired_ratio=float(np.median(ratios)), ratio_ci95=interval.tolist(), p=pvalue,
                wins=int(np.sum(ratios < 1)), ties=int(np.sum(ratios == 1)), losses=int(np.sum(ratios > 1)))


def holm(values, family_size):
    ordered = sorted(enumerate(values), key=lambda x: x[1])
    result, floor = [1.] * len(values), 0.
    for position, (index, pvalue) in enumerate(ordered):
        floor = max(floor, min(1., (family_size - position) * pvalue))
        result[index] = floor
    return result


def analyze(out, manifest):
    cases = sorted({c['case'] for c in manifest['jobs'] if c['stage'] == 'main'})
    records = {common.key(c): read(out / 'runs' / common.key(c) / 'result.json')
               for c in manifest['jobs'] if (out / 'runs' / common.key(c) / 'result.json').exists()}
    groups = {}
    for cfg in manifest['jobs']:
        group = (cfg['stage'], cfg['case'], cfg['model'], cfg.get('variant', 'default'))
        groups.setdefault(group, []).append(cfg)
    summaries = []
    for (stage, case, model, variant), configs in groups.items():
        configs = sorted(configs, key=lambda c: (c['seed'], c.get('timing_repetition', 0)))
        values, rows = [], []
        for cfg in configs:
            record = records.get(common.key(cfg))
            valid = record is not None and not record.get('applicability_failure', False)
            value = record['budgets']['1000']['relative_l2'] if valid else None
            values.append(value)
            rows.append(dict(seed=cfg['seed'], id=common.key(cfg), relative_l2=value,
                timing_repetition=cfg.get('timing_repetition'),
                stop=record['fit']['stop'] if record else 'scientific_failure',
                cpu_seconds=record['fit']['cpu_seconds'] if record else None,
                selected_cpu_seconds=record['budgets']['1000']['selected_cpu_seconds'] if record else None,
                selected_wall_seconds=record['budgets']['1000']['selected_wall_seconds'] if record else None,
                residual=record['budgets']['1000']['cell12_pde_mse'] if record else None))
        failure_aware = float(np.median([v if v is not None else np.inf for v in values]))
        summaries.append(dict(stage=stage, case=case, model=model, variant=variant,
            planned=len(configs), valid=sum(v is not None for v in values), rows=rows,
            median_relative_l2=failure_aware if np.isfinite(failure_aware) else None,
            median_represents_failure=not np.isfinite(failure_aware)))
    by_group = {(s['stage'], s['case'], s['model'], s['variant']): s for s in summaries}
    comparisons, paired = [], []
    for case in cases:
        controls = [s for s in summaries if s['case'] == case and s['stage'] == 'main' and
                    s['model'].startswith('direct_') and s['valid'] == s['planned']]
        best = min(controls, key=lambda s: s['median_relative_l2']) if controls else None
        candidate = by_group.get(('main', case, 'bounded_rank_movable', 'default'))
        if candidate:
            valid = candidate['valid'] == candidate['planned']
            ratio = candidate['median_relative_l2'] / best['median_relative_l2'] if valid and best else None
            comparisons.append(dict(case=case, candidate_median=candidate['median_relative_l2'],
                candidate_valid=candidate['valid'], candidate_planned=candidate['planned'],
                strongest_direct=best['model'] if best else None,
                direct_median=best['median_relative_l2'] if best else None,
                candidate_direct_ratio=ratio))
        for suffix in ('', '_fixed_points'):
            m = by_group.get(('main', case, 'bounded_rank_movable' + suffix, 'default'))
            f = by_group.get(('main', case, 'bounded_rank_fixed' + suffix, 'default'))
            if m is None or f is None:
                continue
            row = dict(case=case, sampling='fixed_sobol' if suffix else 'cell',
                inference_allowed=False, planned=m['planned'])
            if m['valid'] == f['valid'] == m['planned'] == f['planned'] and m['planned'] > 1:
                if [r['seed'] for r in m['rows']] != [r['seed'] for r in f['rows']]:
                    raise RuntimeError('Unmatched paired seeds')
                row.update(inference_pair([r['relative_l2'] for r in m['rows']],
                                          [r['relative_l2'] for r in f['rows']]))
                row['inference_allowed'] = case != 'duffing'
                if case == 'duffing':
                    row['interpretation'] = 'Sampling variability; outside the eleven-PDE test family.'
                    row.pop('p')
            paired.append(row)
    for sampling in ('cell', 'fixed_sobol'):
        family = [r for r in paired if r['sampling'] == sampling and r['inference_allowed']]
        adjusted = holm([r['p'] for r in family], 11)
        for row, pvalue in zip(family, adjusted):
            row['holm_p'] = pvalue
    analysis = dict(comparisons=comparisons, paired_ablations=paired, groups=summaries,
        cases_with_at_least_20_percent_gain=sum(r['candidate_direct_ratio'] is not None and
            r['candidate_direct_ratio'] <= .8 for r in comparisons),
        cases_with_at_least_30_percent_gain=sum(r['candidate_direct_ratio'] is not None and
            r['candidate_direct_ratio'] <= .7 for r in comparisons),
        interpretation=manifest['interpretation'], prior_phase58_gate='failed; unchanged',
        archived_controls='See hashed archived_records; historical timing is not a new matched-time measurement.')
    write(out / 'analysis.json', analysis)
    lines = ['# Full repaired moving-knot campaign', '', manifest['interpretation'], '',
        'Primary endpoint: last complete state at or below 1,000 process CPU seconds.',
        'All failures remain in the planned denominators. Prior phase58 gate: failed and unchanged.', '',
        '| Case | Candidate median L2 | Strongest direct | Direct L2 | Ratio | Valid/planned |',
        '| --- | ---: | --- | ---: | ---: | ---: |']
    def fmt(value):
        return 'unavailable/failure' if value is None else f'{value:.6g}'
    for row in comparisons:
        lines.append(f"| {row['case']} | {fmt(row['candidate_median'])} | {row['strongest_direct']} | "
            f"{fmt(row['direct_median'])} | {fmt(row['candidate_direct_ratio'])} | "
            f"{row['candidate_valid']}/{row['candidate_planned']} |")
    lines += ['', '## Paired knot ablations', '',
        '| Case | Sampling | Median paired ratio | 95% bootstrap interval | Holm p |',
        '| --- | --- | ---: | --- | ---: |']
    for row in paired:
        lines.append(f"| {row['case']} | {row['sampling']} | {fmt(row.get('median_paired_ratio'))} | "
            f"{row.get('ratio_ci95', 'not inferred')} | {fmt(row.get('holm_p'))} |")
    lines += ['', '## Sensitivity and isolated timing', '',
        'All individual seeds, repetitions, endpoint errors, residuals and CPU charges are in analysis.json.',
        'Sensitivity defaults are reused main-suite fits. Isolated repetitions are not independent seeds.',
        'The strongest direct control includes every declared control; controls are not selected out.', '',
        '## Historical comparisons and interpretation', '',
        'The immutable archived_records directory contains all original phase51–57 result/failure records.',
        'These include the factor, neural and classical controls. Existing classical reference corrections',
        'remain documented in paper_eswa/POSTCAMPAIGN_ANALYSIS_CORRECTIONS_20260918.md.',
        'Historical neural/classical timings and seed labels are not matched to the new campaign.',
        'New seeds measure initialization variability on previously studied equations, not unseen-problem transfer.',
        'A positive component ablation alone does not establish full-method superiority.', '',
        '## Integrity and numerical qualifications', '',
        'See audit.json for source/input hashes, CPU eligibility, fixed-point pairing, exact-condition checks,',
        'reference-resolution flags and residual-integration flags. Numerical flags remain reportable outcomes.', '']
    (out / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def audit(out, manifest):
    verify_source(manifest)
    checks, issues, numerical = 0, [], []
    def check(condition, message):
        nonlocal checks
        checks += 1
        if not condition:
            issues.append(message)
    for relative, expected in manifest['source_files'].items():
        check(sha(out / 'source_snapshot' / relative) == expected, 'snapshot ' + relative)
    check(sha(out / 'frozen_protocol.md') == manifest['protocol_sha256'], 'protocol snapshot')
    for item in manifest['archived_records']:
        check(sha(out / item['copy']) == item['sha256'], 'archive copy ' + item['copy'])
        check(sha(ROOT / item['origin']) == item['sha256'], 'archive origin ' + item['origin'])
    points = {}
    for cfg in manifest['jobs']:
        key = common.key(cfg)
        directory = out / 'runs' / key
        result, failure = directory / 'result.json', directory / 'failure.json'
        check(result.exists() != failure.exists(), 'one terminal outcome ' + key)
        if failure.exists():
            check(read(failure)['config'] == cfg, 'failure config ' + key)
            continue
        if not result.exists():
            continue
        record = read(result)
        check(record['config'] == cfg, 'result config ' + key)
        check(record['source_sha256'] == manifest['source_sha256'], 'source ' + key)
        check(record['reference_used_for_fitting'] is False, 'reference exclusion ' + key)
        check(sha(directory / 'trajectory.npz') == record['trajectory_sha256'], 'trajectory ' + key)
        arrays = np.load(directory / 'trajectory.npz')
        check(np.isfinite(arrays['coefficients']).all(), 'finite coefficients ' + key)
        for budget in BUDGETS:
            selected = record['budgets'][str(budget)]
            check(selected['state_index'] == selected_index(arrays['cpu_seconds'], budget), 'CPU eligibility ' + key)
            check(selected['selected_cpu_seconds'] <= budget, 'CPU overshoot ' + key)
        if cfg['sampling'] == 'fixed':
            check(sha(directory / 'fixed_points.npz') == record['fixed_points_file_sha256'], 'fixed-points file ' + key)
            pair = (cfg['stage'], cfg['case'], cfg['seed'], cfg.get('variant', 'default'))
            points.setdefault(pair, []).append(record['fixed_points_sha256'])
        final = record['budgets']['1000']
        if final['integration_relative_difference'] > .1:
            numerical.append(dict(id=key, type='residual_integration', value=final['integration_relative_difference']))
        if final['reference_disagreement_fraction'] > .1:
            numerical.append(dict(id=key, type='reference_resolution', value=final['reference_disagreement_fraction']))
        condition = max(final.get(k, 0.) for k in ('ic_max', 'ic_velocity_max', 'bc_max', 'neumann_max'))
        if condition > 1e-8:
            numerical.append(dict(id=key, type='exact_conditions', value=condition))
    for pair, hashes in points.items():
        check(len(set(hashes)) == 1, 'paired point sets ' + str(pair))
    for case, files in manifest['references'].items():
        for name, info in files.items():
            check(sha(out / 'references' / case / name) == info['sha256'], 'reference ' + case + '/' + name)
    result = dict(checks=checks, issues=issues, integrity_pass=not issues, numerical_flags=numerical)
    write(out / 'audit.json', result)
    if issues:
        raise RuntimeError('Final integrity audit failed: ' + '; '.join(issues[:5]))
    return result


def run(out, manifest):
    verify_source(manifest)
    lock(out / 'SCHEDULER.lock')
    started = time.time()
    write(out / 'scheduler_start.json', dict(pid=os.getpid(), started_unix=started,
                                            total=len(manifest['jobs'])))
    try:
        for stage in STAGES:
            jobs = [c for c in manifest['jobs'] if c['stage'] == stage]
            if not jobs:
                continue
            workers = 1 if stage == 'isolated' else manifest['workers']
            queue(out, manifest, jobs, workers=workers)
            queue(out, manifest, jobs, evaluate=True, workers=min(workers, 4))
        final_audit = audit(out, manifest)
        analyze(out, manifest)
        final = status(out, manifest, 'complete', elapsed_wall_seconds=time.time() - started,
                       audit_checks=final_audit['checks'], numerical_flags=len(final_audit['numerical_flags']))
        if final['evaluated'] + final['failed'] != final['total']:
            raise RuntimeError('Incomplete campaign cannot receive a completion marker')
        write(out / 'campaign_complete.json', final)
    except Exception as exc:
        write(out / 'scheduler_failure.json', dict(error=str(exc), traceback=traceback.format_exc(),
            updated_unix=time.time(), pid=os.getpid()))
        status(out, manifest, 'infrastructure_stopped', error=str(exc))
        raise
    finally:
        (out / 'SCHEDULER.lock').unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--job')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if args.smoke and out == OUT:
        out = BASE / 'bounded_rank_full_smoke_20260921'
    if args.job:
        (evaluate_job if args.evaluate else fit_job)(out, args.job)
        return
    if args.report:
        manifest = read(out / 'manifest.json')
        print(json.dumps(count_outcomes(out, manifest), indent=2))
        return
    manifest = freeze(out, args.smoke, args.workers)
    print('Frozen', len(manifest['jobs']), 'jobs', 'source', manifest['source_sha256'], flush=True)
    if args.run:
        run(out, manifest)


if __name__ == '__main__':
    main()
