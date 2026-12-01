"""Create-once, reference-blind 74-attempt recovery training controller.

Freeze first, obtain a manifest-bound root review, then explicitly launch.
This module ends at the complete training barrier; the independent evaluator
is invoked separately. A started campaign or fit is never resumed or retried.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

INNER = Path(__file__).resolve().parents[1]
OUTER = INNER.parent
if str(INNER) not in sys.path:
    sys.path.insert(0, str(INNER))
SOURCE = Path(__file__).resolve()
OUT = INNER / 'results/full_new_method/remaining_recovery_20261023'
PROTOCOL = OUTER / 'paper_eswa/REMAINING_RECOVERY_PROTOCOL_20261023.md'
PREP = INNER / 'results/full_new_method/remaining_recovery_preparation_20261023.json'
NUMERICAL = INNER / 'experiments/full_validation/intended_regime_problems_20261020.py'
REFERENCE_SOURCE = INNER / 'experiments/intended_regime_references_20261020.py'
NUMERICAL_TEST = INNER / 'tests/test_remaining_recovery_neural_20261023.py'
TEST = INNER / 'tests/test_remaining_recovery_20261023.py'
EVALUATOR = INNER / 'experiments/evaluate_remaining_recovery_20261023.py'
EVALUATOR_TEST = INNER / 'tests/test_evaluate_remaining_recovery_20261023.py'
SEEDS = tuple(range(86901, 86911))
NEURAL_SEEDS = (86901, 86905, 86909)
POINT_SEEDS = tuple(range(86920, 86925))
FIT_COUNT = 74
ENDPOINT_COUNT = 975
BUDGETS = (20, 100, 300, 1000)
AFFINITIES = ((0, 2), (4, 6), (8, 10), (12, 14))
THREAD_ENV = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
RESOURCES = dict(threads=2, max_workers=4, reservation_gib=2., worker_peak_gib=2.,
                 host_floor_gib=1.5, admission_limit_seconds=518400.,
                 worker_cpu_limit=1300., worker_wall_limit=2400.,
                 training_cpu_limit=3483214.515625, controller_wall_limit=518400.,
                 affinities=[list(a) for a in AFFINITIES])
CASES = {
    'B1': dict(kind='asymmetric_burgers', parameter=.003, amplitude=1., bias=.12, harmonic=0.),
    'B2': dict(kind='asymmetric_burgers', parameter=.0045, amplitude=1., bias=.20, harmonic=.12),
    'L2': dict(kind='focusing_diffusion', parameter=.002, contraction=2., center=.20, sigma=.25),
}
OLD = INNER / 'results/full_new_method/intended_regime_screen_20261020'
REFERENCE = OLD / 'references'
from experiments.remaining_recovery_population_20261023 import ALL_JOBS, REUSED_IDS, RETRY_IDS, PARTIAL_CPU, ABSOLUTE_DEADLINE_UTC
ORIGINAL = INNER/'results/full_new_method/remaining_full_20261023'
ORIGINAL_MANIFEST_SHA256 = '28e4e97a891bdc590157a1af829aed01a478e50f4eac2f3675d33755e9dcf578'




def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only complete bytes; a reader must never observe an empty receipt.
    # link() creates the destination exclusively, preserving create-once semantics.
    fd, temporary = tempfile.mkstemp(prefix=path.name+'.publishing.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def key(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def configurations():
    import copy
    jobs = [c for c in ALL_JOBS if key(c) not in REUSED_IDS]
    require(len(jobs)==74 and len({key(c) for c in jobs})==74 and
            len(REUSED_IDS)==163 and len(ALL_JOBS)==237 and
            set(RETRY_IDS)<=set(key(c) for c in jobs), 'Recovery partition differs')
    return copy.deepcopy(jobs)


def remaining_wall_allowance():
    return min(RESOURCES['controller_wall_limit'],max(0.,ABSOLUTE_DEADLINE_UTC-time.time()))


def reused_bindings():
    require(sha(OLD/'manifest.json') == '42fc9fdae138c9c67875aa48823cd71fc7060ad87a3c582d9dd7160cf4572c52', 'Prior manifest differs')
    completion = OLD/'evaluation_completion_20261020'
    previous = INNER/'results/full_new_method/outflow_full_20261021'
    require(sha(previous/'manifest.json') == 'bf3f01103b1d16139724455d031be0ca7303340b479edf6580d1125fd52db5de', 'L1 manifest differs')
    paths = [OLD/'manifest.json', completion/'evaluation_report.json',
             completion/'B1_257_retained_failure.json', previous/'manifest.json',
             previous/'evaluation_report.json', previous/'root_analysis_complete_20261022.json']
    for case in CASES:
        paths += [REFERENCE/case/'reference.npz', REFERENCE/case/'reference.json']
        for n in (257,513):
            if (case,n) != ('B1',257):
                paths += [completion/'classical'/f'{case}_{n}'/name for name in ('solution.npz','receipt.json')]
    require(sha(ORIGINAL/'manifest.json')==ORIGINAL_MANIFEST_SHA256,'Original manifest differs')
    proposal=read(ORIGINAL/'root_recovery_proposal_20261023.json')
    require(tuple(proposal['completed_ids'])==REUSED_IDS and tuple(proposal['interrupted_ids'])==RETRY_IDS,'Approved selection changed')
    paths += [ORIGINAL/name for name in ('manifest.json','root_review_before_launch.json','root_recovery_proposal_20261023.json','root_restart_diagnosis_20261023.json')]
    paths += [OUTER/'paper_eswa/REMAINING_FULL_BUDGET_PROTOCOL_20261023.md']
    paths += [p for p in (INNER/'results/full_new_method/remaining_recovery_preparation_20261023').glob('task_probe*/*') if p.is_file()]
    bindings={p.relative_to(OUTER).as_posix():sha(p) for p in sorted(paths)}
    for name,expected in proposal['prior_artifact_bindings'].items():
        require(sha(INNER/name)==expected,'Prior fit changed: '+name)
        bindings[(INNER/name).relative_to(OUTER).as_posix()]=expected
    return bindings


def endpoint_labels(cfg):
    return list(BUDGETS)+(['terminal'] if cfg['representation'] == 'neural' else [])


def verify_reuse(manifest):
    for name, expected in manifest['reused_artifacts'].items():
        require(sha(OUTER/name) == expected, 'Reused artifact changed: '+name)


def source_paths():
    """Hash transitive local imports without importing numerical/evaluation code."""
    pending = [SOURCE, TEST, NUMERICAL, NUMERICAL_TEST, EVALUATOR, EVALUATOR_TEST, REFERENCE_SOURCE,
               INNER / 'tests/test_remaining_recovery_provenance_20261023.py',
               INNER / 'experiments/probe_remaining_recovery_task_20261023.py',
               INNER / 'experiments/supervise_remaining_recovery_20261023.py',
               INNER / 'experiments/prepare_remaining_recovery_20261023.py',
               INNER / 'experiments/full_validation/solver.py',
               INNER / 'experiments/full_validation/remaining_recovery_neural_20261023.py']
    found = {PROTOCOL.resolve(), (INNER/'experiments/remaining_recovery_task_wrapper_20261023.ps1').resolve(),
             (INNER/'experiments/register_remaining_recovery_task_20261023.ps1').resolve(),
             (OUTER/'paper_eswa/REMAINING_FULL_BUDGET_PROTOCOL_20261023.md').resolve()}
    while pending:
        path = pending.pop().resolve()
        if path in found:
            continue
        require(path.is_file(), 'Required source missing: ' + str(path))
        found.add(path)
        package = path.parent
        while package.is_relative_to(INNER) and package != INNER:
            initializer = package / '__init__.py'
            if initializer.is_file() and initializer != path:
                pending.append(initializer)
            package = package.parent
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = path.parent
                    for _ in range(node.level - 1):
                        base = base.parent
                    module = base / (node.module or '').replace('.', '/')
                else:
                    module = INNER / (node.module or '').replace('.', '/')
                candidates = [module.with_suffix('.py'), module / '__init__.py']
                candidates += [module / (a.name + '.py') for a in node.names]
                pending += [p for p in candidates if p.is_file()]
            for name in names:
                module = INNER / name.replace('.', '/')
                pending += [p for p in (module.with_suffix('.py'), module / '__init__.py') if p.is_file()]
    require(PROTOCOL.is_file(), 'Prospective protocol missing')
    return sorted(found)


def bindings():
    return {str(p.relative_to(OUTER)).replace('\\', '/'): sha(p) for p in source_paths()}


def runtime():
    versions = {}
    for package in ('numpy', 'scipy', 'torch'):
        versions[package] = importlib.metadata.version(package)
    return dict(python=sys.version, executable=str(Path(sys.executable).resolve()),
                executable_sha256=sha(sys.executable), platform=platform.platform(),
                packages=versions)


def freeze(preparation=None, campaign=None):
    campaign = Path(campaign or OUT)
    require(not campaign.exists(), 'Create-once campaign already exists')
    prep = read(PREP) if preparation is None else preparation
    require(prep.get('passed') is True, 'Passing preparation evidence required')
    inputs = bindings()
    if 'bindings' in prep:
        require(prep['bindings'] == inputs, 'Preparation source bindings changed')
    environment = runtime()
    campaign.mkdir()
    once(campaign / 'prep.json', prep)
    for name, expected in inputs.items():
        target = campaign / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(OUTER / name, target)
        require(sha(target) == expected, 'Source changed during freeze: ' + name)
    manifest = dict(schema=1, jobs=configurations(), intended_fits=FIT_COUNT, intended_endpoints=ENDPOINT_COUNT,
                    budgets=list(BUDGETS), seeds=list(SEEDS), queue_permutation_seed=20261023, all_jobs=ALL_JOBS,
                    original_manifest_sha256=ORIGINAL_MANIFEST_SHA256,reused_ids=list(REUSED_IDS),retry_ids=list(RETRY_IDS),
                    original_absolute_deadline_utc=ABSOLUTE_DEADLINE_UTC,
                    domain=dict(t=[0., 1.], x=[-1., 1.]), bindings=inputs,
                    preparation_sha256=sha(campaign / 'prep.json'),
                    protocol_sha256=sha(PROTOCOL), resources=RESOURCES,
                    environment=environment, reused_artifacts=reused_bindings(), training_access='No references or old result files',
                    evaluation='Independent evaluator only after complete training barrier')
    once(campaign / 'manifest.json', manifest)
    return verify_manifest(campaign)


def verify_manifest(campaign=None):
    campaign = Path(campaign or OUT)
    m = read(campaign / 'manifest.json')
    require(m['jobs'] == configurations() and m['intended_fits'] == FIT_COUNT and
            m['intended_endpoints'] == ENDPOINT_COUNT and m['budgets'] == list(BUDGETS) and
            m['seeds'] == list(SEEDS) and m['resources'] == RESOURCES,
            'Frozen configurations/resources changed')
    require(m['all_jobs']==ALL_JOBS and m['original_manifest_sha256']==ORIGINAL_MANIFEST_SHA256 and
            m['reused_ids']==list(REUSED_IDS) and m['retry_ids']==list(RETRY_IDS) and
            m['original_absolute_deadline_utc']==ABSOLUTE_DEADLINE_UTC,'Recovery provenance differs')
    require(m['bindings'] == bindings(), 'Frozen live sources changed')
    require(m['protocol_sha256'] == sha(PROTOCOL) and
            m['preparation_sha256'] == sha(campaign / 'prep.json') and
            read(campaign / 'prep.json').get('passed') is True, 'Protocol/preparation changed')
    require(m['environment'] == runtime(), 'Frozen interpreter/runtime changed')
    for name, expected in m['bindings'].items():
        require(sha(campaign / 'source_snapshot' / name) == expected,
                'Frozen source snapshot changed: ' + name)
    return m


def launch_review(campaign):
    review = read(campaign / 'root_review_before_launch.json')
    require(review.get('launch_approved') is True and
            review.get('manifest_sha256') == sha(campaign / 'manifest.json'),
            'Manifest-bound root launch review required')


def select_cpu_index(times, ceiling):
    values = [float(t) for t in times]
    require(values and all(math.isfinite(t) and t >= 0 for t in values) and
            all(a <= b for a, b in zip(values, values[1:])), 'Invalid saved CPU times')
    eligible = [i for i, t in enumerate(values) if t <= ceiling]
    require(eligible, 'No eligible checkpoint at CPU ceiling')
    return eligible[-1]


def require_training_terminal(manifest, campaign=None):
    campaign = Path(campaign or OUT)
    terminal = read(campaign / 'training_phase_terminal.json')
    expected = {key(c): c for c in manifest['jobs']}
    dispositions = terminal.get('dispositions', {})
    require(terminal.get('manifest_sha256') == sha(campaign / 'manifest.json') and
            terminal.get('intended') == len(expected) and set(dispositions) == set(expected) and
            set(dispositions.values()) <= {'complete', 'failed', 'unstarted'},
            'Every intended training disposition must be terminal before evaluation')
    for job, disposition in dispositions.items():
        d = campaign / 'runs' / job
        receipt = d / ('fit_complete.json' if disposition == 'complete' else 'failure.json')
        require(receipt.is_file(), 'Terminal training disposition lacks receipt: ' + job)
        record = read(receipt)
        require(record.get('manifest_sha256') == sha(campaign / 'manifest.json') and
                record.get('configuration') == expected[job], 'Terminal receipt binding differs: ' + job)
        require(read(d / 'status.json').get('disposition') == disposition,
                'Terminal status differs: ' + job)
        if (d / 'fit_started.json').exists():
            require((d / 'process_exit.json').is_file(), 'Started fit lacks observed process exit: ' + job)
        if disposition == 'complete':
            require(not (d / 'failure.json').exists() and
                    read(d / 'configuration.json') == expected[job] and
                    record.get('configuration_sha256') == sha(d / 'configuration.json') and
                    record.get('trajectory_sha256') == sha(d / ('neural.pt' if expected[job].get('representation') == 'neural' else 'trajectory.npz')) and
                    record.get('history_sha256') == sha(d / 'history.json'),
                    'Completed training artifacts missing or changed: ' + job)
    return terminal



def combined_training_terminal(manifest,campaign=None):
    campaign=Path(campaign or OUT)
    fresh=require_training_terminal(manifest,campaign)
    require(fresh['controller_error'] is None,'Recovery infrastructure interruption requires separate decision')
    original_manifest=read(ORIGINAL/'manifest.json')
    require(sha(ORIGINAL/'manifest.json')==ORIGINAL_MANIFEST_SHA256 and original_manifest['jobs']==ALL_JOBS,
            'Original manifest/population differs')
    expected={key(c):c for c in ALL_JOBS}
    dispositions=dict(fresh['dispositions'])
    costs=dict(fresh['process_costs'])
    sources={job:str(campaign) for job in dispositions}
    for job in REUSED_IDS:
        require(job not in dispositions,'Completed origin fit was rerun')
        d=ORIGINAL/'runs'/job
        cfg=expected[job]
        receipt=read(d/'fit_complete.json');exit=read(d/'process_exit.json')
        require(receipt['configuration']==cfg and receipt['manifest_sha256']==ORIGINAL_MANIFEST_SHA256 and
                read(d/'configuration.json')==cfg and read(d/'status.json')['disposition']=='complete' and
                exit['returncode']==0 and exit['cost_tail_observed'] and not (d/'failure.json').exists(),
                'Invalid reused complete fit: '+job)
        for field,name in (('configuration_sha256','configuration.json'),('trajectory_sha256','trajectory.npz'),
                           ('history_sha256','history.json'),('training_inputs_sha256','training_inputs.json')):
            require(receipt[field]==sha(d/name),'Reused artifact changed: '+job+'/'+name)
        if cfg['sampling']=='fixed':
            require(receipt['collocation_sha256']==sha(d/'collocation.npz'),'Reused collocation changed')
        dispositions[job]='complete';costs[job]=exit;sources[job]=str(ORIGINAL)
    require(set(dispositions)==set(expected) and len(dispositions)==237,'Combined fit denominator differs')
    return dict(dispositions=dispositions,process_costs=costs,source_campaign_by_job=sources,intended=237,
                controller_error=None,original_manifest_sha256=ORIGINAL_MANIFEST_SHA256,
                recovery_manifest_sha256=sha(campaign/'manifest.json'),original_reused_ids=list(REUSED_IDS),
                infrastructure_retry_ids=list(RETRY_IDS),aborted_attempt_cpu_lower_bounds=PARTIAL_CPU)


def training_audit(campaign):
    campaign = campaign.resolve()
    def hook(event, args):
        if event == 'import' and args:
            require(not any(name in str(args[0]) for name in ('intended_regime_references', 'evaluate_intended_regime', 'evaluate_outflow_', 'evaluate_remaining_', 'audit_intended_regime')),
                    'Training evaluation import refused')
        if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        parts = {p.lower() for p in path.parts}
        require(not ('references' in parts or path.name.lower() in ('reference.npz', 'reference.json')),
                'Training reference access refused: ' + str(path))
        for parent in (INNER / 'results', OUTER / 'paper_eswa/submission_revision_20260922/electronic_results'):
            if path.is_relative_to(parent.resolve()):
                require(path.is_relative_to(campaign), 'Training old result access refused: ' + str(path))
    return hook


def journal(campaign, event):
    with (campaign / 'journal.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(utc_unix=time.time(), **event), allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


class _FileTime(ctypes.Structure):
    _fields_ = [('low', ctypes.c_ulong), ('high', ctypes.c_ulong)]


def windows():
    require(os.name == 'nt', 'Production process ownership requires Windows')
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(_FileTime)] * 4
    k.GetProcessTimes.restype = ctypes.c_int
    k.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    k.OpenProcess.restype = ctypes.c_void_p
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.CloseHandle.restype = ctypes.c_int
    return k


def handle_times(handle):
    values = [_FileTime() for _ in range(4)]
    require(windows().GetProcessTimes(int(handle), *[ctypes.byref(v) for v in values]),
            'Owned process CPU/creation observation failed')
    values = [v.low + (v.high << 32) for v in values]
    return dict(creation_time_windows=values[0], cpu_seconds=sum(values[2:]) / 1e7)


def identity(pid):
    k = windows()
    handle = k.OpenProcess(0x0400, False, pid)
    require(handle, 'Process identity unavailable')
    try:
        return dict(pid=pid, **handle_times(handle))
    finally:
        k.CloseHandle(handle)


def parent_pid(pid):
    # A process snapshot proves the direct OS parent independently of worker claims.
    k = windows()
    class Entry(ctypes.Structure):
        _fields_ = [('dwSize', ctypes.c_ulong), ('cntUsage', ctypes.c_ulong),
                    ('pid', ctypes.c_ulong), ('heap', ctypes.c_size_t), ('module', ctypes.c_ulong),
                    ('threads', ctypes.c_ulong), ('parent', ctypes.c_ulong),
                    ('priority', ctypes.c_long), ('flags', ctypes.c_ulong), ('exe', ctypes.c_wchar * 260)]
    k.CreateToolhelp32Snapshot.argtypes = [ctypes.c_ulong, ctypes.c_ulong]
    k.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    for name in ('Process32FirstW', 'Process32NextW'):
        getattr(k, name).argtypes = [ctypes.c_void_p, ctypes.POINTER(Entry)]
        getattr(k, name).restype = ctypes.c_int
    handle = k.CreateToolhelp32Snapshot(2, 0)
    require(handle not in (None, ctypes.c_void_p(-1).value), 'Parent process snapshot failed')
    try:
        row = Entry()
        row.dwSize = ctypes.sizeof(row)
        ok = k.Process32FirstW(handle, ctypes.byref(row))
        while ok:
            if row.pid == pid:
                return int(row.parent)
            ok = k.Process32NextW(handle, ctypes.byref(row))
    finally:
        k.CloseHandle(handle)
    raise RuntimeError('Actual child parent unavailable')


def resource_snapshot():
    from experiments.saved_state_physical_maps_20261005 import native_resource_snapshot
    return native_resource_snapshot()


def memory_observation(handle):
    from experiments.saved_state_physical_maps_20261005 import _ProcessMemoryCountersEx
    api = ctypes.WinDLL('psapi', use_last_error=True)
    api.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCountersEx), ctypes.c_ulong]
    api.GetProcessMemoryInfo.restype = ctypes.c_int
    memory = _ProcessMemoryCountersEx()
    memory.cb = ctypes.sizeof(memory)
    require(api.GetProcessMemoryInfo(int(handle), ctypes.byref(memory), memory.cb), 'Worker memory observation failed')
    return dict(rss_gib=memory.WorkingSetSize / 1024**3, peak_gib=memory.PeakWorkingSetSize / 1024**3)


def attach_actual_worker(task, campaign, parent):
    receipt = campaign / 'runs' / key(task['cfg']) / 'fit_started.json'
    if task.get('worker_handle') is not None or not receipt.exists():
        return
    try:
        info = read(receipt)
    except json.JSONDecodeError:
        return  # The create-once receipt may still be being flushed by the child.
    require(info['slot'] == task['slot'], 'Actual worker slot differs')
    pid = info['pid']
    try:
        actual_parent = parent_pid(pid)
    except RuntimeError:
        require(task['proc'].poll() is not None, 'Running launcher actual worker parent unavailable')
        # The worker cannot have passed the ownership handshake; retain its
        # reported pre-import cost as a lower bound and disclose the missing tail.
        task['unretained_worker'] = info
        return
    expected_parent = parent['pid'] if pid == task['proc'].pid else task['proc'].pid
    require(actual_parent == info['parent_pid'] == expected_parent, 'Actual worker direct-parent ownership differs')
    handle = windows().OpenProcess(0x100411, False, pid)
    require(handle, 'Actual worker handle unavailable')
    try:
        observed = handle_times(handle)
        require(observed['creation_time_windows'] == info['creation_time_windows'], 'Actual worker creation identity differs')
    except BaseException:
        windows().CloseHandle(handle)
        raise
    task.update(worker_handle=handle, worker_pid=pid, worker_creation=observed['creation_time_windows'])


def task_cpu(task):
    launcher = handle_times(task['proc']._handle)
    require(launcher['creation_time_windows'] == task['creation'], 'Launcher creation identity changed')
    observations = [dict(pid=task['proc'].pid, **launcher)]
    if task.get('worker_handle') is not None and task['worker_pid'] != task['proc'].pid:
        worker = handle_times(task['worker_handle'])
        require(worker['creation_time_windows'] == task['worker_creation'], 'Actual worker creation identity changed')
        observations.append(dict(pid=task['worker_pid'], **worker))
    elif task.get('unretained_worker') and task['unretained_worker']['pid'] != task['proc'].pid:
        worker = task['unretained_worker']
        observations.append(dict(pid=worker['pid'], creation_time_windows=worker['creation_time_windows'],
                                 cpu_seconds=worker['cpu_seconds'], lower_bound_missing_tail=True))
    return sum(o['cpu_seconds'] for o in observations), observations


def kill_task(task):
    # Kill only retained handles whose exact OS creation identity is unchanged.
    if task.get('worker_handle') is not None:
        require(handle_times(task['worker_handle'])['creation_time_windows'] == task['worker_creation'],
                'Actual worker identity changed; termination refused')
        k = windows()
        k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k.TerminateProcess.restype = ctypes.c_int
        k.TerminateProcess(task['worker_handle'], 3)
        k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        k.WaitForSingleObject.restype = ctypes.c_ulong
        require(k.WaitForSingleObject(task['worker_handle'], 10000) == 0, 'Actual worker did not terminate')
    if task['proc'].poll() is None:
        require(handle_times(task['proc']._handle)['creation_time_windows'] == task['creation'], 'Launcher identity changed')
        task['proc'].kill()


def worker_alive(task):
    if task.get('worker_handle') is None:
        return False
    k = windows()
    k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    k.GetExitCodeProcess.restype = ctypes.c_int
    code = ctypes.c_ulong()
    require(k.GetExitCodeProcess(task['worker_handle'], ctypes.byref(code)), 'Actual worker exit status unavailable')
    return code.value == 259


def close_task(task):
    for stream in task['streams']:
        stream.close()
    if task.get('worker_handle') is not None:
        windows().CloseHandle(task['worker_handle'])


def admission_allowed(available, observations):
    # Available host RAM already excludes each observed worker's resident usage.
    unseen = sum(max(0., RESOURCES['reservation_gib'] - o.get('rss_gib', 0.)) for o in observations)
    return available >= RESOURCES['reservation_gib'] + RESOURCES['host_floor_gib'] + unseen


def checkpoint(directory, path, history, stop):
    import numpy as np
    names = ('coefficients', 'breaks', 'temporal', 'spatial', 'cpu_seconds', 'wall_seconds')
    target = directory / 'trajectory.tmp.npz'
    np.savez_compressed(target, **{n: np.stack([s[n] for s in path]) for n in names},
                        _history_json=np.array(json.dumps(history)), _stop=np.array(stop))
    target.replace(directory / 'trajectory.npz')
    atomic(directory / 'history.json', history)
    atomic(directory / 'status.json', dict(disposition='running', updates=len(history), stop=stop,
                                           checkpoint_cpu_seconds=float(path[-1]['cpu_seconds'])))


def fit_job(campaign, job, slot):
    started = time.perf_counter()
    campaign = Path(campaign).resolve()
    d = campaign / 'runs' / job
    d.mkdir(parents=True, exist_ok=True)
    require(not (d / 'fit_started.json').exists(), 'Started fit cannot automatically repeat')
    own = identity(os.getpid())
    once(d / 'fit_started.json', dict(**own, parent_pid=os.getppid(), slot=slot, utc_unix=time.time()))
    cfg = None
    try:
        for name in THREAD_ENV:
            os.environ[name] = '2'
        sys.addaudithook(training_audit(campaign))
        cfg = next(c for c in read(campaign / 'manifest.json')['jobs'] if key(c) == job)
        m = verify_manifest(campaign)
        launch_review(campaign)
        cfg = next(c for c in m['jobs'] if key(c) == job)
        launch = read(d / 'launch.json')
        controller_pid = launch['parent_identity']['pid']
        require(identity(controller_pid)['creation_time_windows'] == launch['parent_identity']['creation_time_windows'] and
                parent_pid(os.getpid()) == os.getppid() and
                (os.getppid() == controller_pid or parent_pid(os.getppid()) == controller_pid) and launch['slot'] == slot,
                'Actual worker/direct-parent ownership differs')
        # Wait for the controller to retain the actual child handle before any numerical imports.
        handshake_deadline = time.monotonic() + 15.
        while not (d / 'worker_observed.json').exists():
            require(time.monotonic() < handshake_deadline, 'Actual worker ownership handshake timed out')
            time.sleep(.05)
        observed = read(d / 'worker_observed.json')
        require(observed['pid'] == own['pid'] and observed['creation_time_windows'] == own['creation_time_windows'],
                'Controller observed another worker')
        from experiments.saved_state_physical_maps_20261005 import set_native_affinity
        set_native_affinity(AFFINITIES[slot])
        from experiments.full_validation.intended_regime_problems_20261020 import factory
        from experiments.full_validation import bounded_rank, solver
        step = bounded_rank.step if cfg['representation'] == 'tangent' else solver.step
        from experiments.full_validation.solver import initial_state
        once(d / 'configuration.json', cfg)
        once(d / 'training_inputs.json', dict(reference_used=False, reference_files_accessed=False,
             old_campaign_files_accessed=False, manifest_sha256=sha(campaign / 'manifest.json')))
        problem = factory(cfg['problem'], nt=cfg['nt'])
        import numpy as np
        fixed = (problem.fixed_points(cfg['collocation_seed'], cfg['sobol_power'])
                 if cfg['sampling'] == 'fixed' else None)
        if fixed is not None:
            np.savez_compressed(d/'collocation.npz', points=fixed[0], weights=fixed[1])
        if cfg['representation'] == 'neural':
            from experiments.full_validation.remaining_recovery_neural_20261023 import train
            history, stop = train(cfg, fixed[0], d, started, RESOURCES['worker_peak_gib'])
        else:
            state = initial_state(problem, cfg)
            state.update(cpu_seconds=time.process_time(), wall_seconds=time.perf_counter() - started)
            path, history, stop = [state], [], 'update_limit'
            checkpoint(d, path, history, 'running')
            for index in range(cfg['max_updates']):
                if time.process_time() >= cfg['max_cpu']:
                    stop = 'cpu_budget'
                    break
                state, entry = step(problem, cfg, path[-1], index, fixed)
                state = state.copy()
                state.update(cpu_seconds=time.process_time(), wall_seconds=time.perf_counter() - started)
                entry.update(step=index + 1, cpu_seconds=state['cpu_seconds'])
                path.append(state)
                history.append(entry)
                snapshot = resource_snapshot()
                require(snapshot['process_peak_gib'] <= RESOURCES['worker_peak_gib'], 'Worker peak memory exceeded')
                checkpoint(d, path, history, 'running')
                if entry.get('stop'):
                    stop = entry['stop']
                    break
            checkpoint(d, path, history, stop)
        verify_manifest(campaign)
        once(d / 'fit_complete.json', dict(configuration=cfg, manifest_sha256=sha(campaign / 'manifest.json'),
             configuration_sha256=sha(d / 'configuration.json'),
             training_inputs_sha256=sha(d / 'training_inputs.json'),
             trajectory_sha256=sha(d / ('neural.pt' if cfg['representation'] == 'neural' else 'trajectory.npz')),
             collocation_sha256=sha(d/'collocation.npz') if fixed is not None else None, history_sha256=sha(d / 'history.json'),
             stop=stop, updates=len(history), full_process_cpu_seconds_observed=time.process_time(),
             wall_seconds_observed=time.perf_counter() - started, reference_used=False,
             tail='Controller retained handle records CPU through actual exit'))
        atomic(d / 'status.json', dict(disposition='complete', stop=stop, updates=len(history)))
    except BaseException as exc:
        if not (d / 'failure.json').exists():
            once(d / 'failure.json', dict(configuration=cfg, manifest_sha256=sha(campaign / 'manifest.json'),
                 error=repr(exc), traceback=traceback.format_exc(),
                 full_process_cpu_seconds_observed=time.process_time(),
                 wall_seconds_observed=time.perf_counter() - started))
        atomic(d / 'status.json', dict(disposition='failed', error=repr(exc)))
        raise


def terminal_failure(campaign, cfg, disposition, reason):
    d = campaign / 'runs' / key(cfg)
    d.mkdir(parents=True, exist_ok=True)
    if not (d / 'failure.json').exists():
        once(d / 'failure.json', dict(configuration=cfg, manifest_sha256=sha(campaign / 'manifest.json'),
                                     disposition=disposition, error=reason))
    atomic(d / 'status.json', dict(disposition=disposition, error=reason))


def controller(campaign=None):
    campaign = Path(campaign or OUT).resolve()
    require(not (campaign / 'controller_started.json').exists(), 'Started controller cannot restart')
    m = verify_manifest(campaign)
    launch_review(campaign)
    require(not any((campaign / 'runs' / key(c) / 'fit_started.json').exists() for c in m['jobs']),
            'Existing started fit prevents controller launch')
    sys.addaudithook(training_audit(campaign))
    parent = identity(os.getpid())
    once(campaign / 'controller_started.json', dict(**parent, manifest_sha256=sha(campaign / 'manifest.json'),
                                                   utc_unix=time.time()))
    active, dispositions, costs = {}, {}, {}
    queue = list(m['jobs'])
    controller_start = time.monotonic()
    deadline = controller_start + remaining_wall_allowance()
    controller_error = None
    try:
        snapshot = resource_snapshot()
        requested = sum(1 << c for a in AFFINITIES for c in a)
        require(snapshot['system_affinity_mask'] & requested == requested, 'Frozen CPU affinities unavailable')
        while queue or active:
            require(time.time() <= ABSOLUTE_DEADLINE_UTC and time.monotonic() - controller_start <= RESOURCES['controller_wall_limit'], 'Original absolute controller deadline or wall ceiling')
            require(resource_snapshot()['host_available_gib'] >= RESOURCES['host_floor_gib'],
                    'Host memory fell below the frozen safety floor')
            live_cpu = 0.
            for slot, task in list(active.items()):
                proc, cfg = task['proc'], task['cfg']
                attach_actual_worker(task, campaign, parent)
                d = campaign / 'runs' / key(cfg)
                if task.get('worker_handle') is not None and not (d / 'worker_observed.json').exists():
                    once(d / 'worker_observed.json', dict(pid=task['worker_pid'], creation_time_windows=task['worker_creation']))
                cpu, components = task_cpu(task)
                live_cpu += cpu
                elapsed = time.monotonic() - task['start']
                if proc.poll() is None:
                    try:
                        memory = memory_observation(task['worker_handle']) if task.get('worker_handle') else {}
                    except RuntimeError:
                        require(not worker_alive(task), 'Live actual worker memory unavailable')
                        memory = {}
                    task['memory'] = memory
                    if cpu > cfg.get('hard_cpu_limit', RESOURCES['worker_cpu_limit']) or elapsed > cfg.get('hard_wall_limit', RESOURCES['worker_wall_limit']) or memory.get('peak_gib', 0.) > RESOURCES['worker_peak_gib']:
                        kill_task(task)
                        task['killed'] = 'Worker hard CPU/wall/memory safety limit'
                    else:
                        continue
                if worker_alive(task):
                    kill_task(task)
                    task['killed'] = 'Launcher exited before actual worker'
                proc.wait()
                # The retained handle includes imports, serialization, failures and the final process tail.
                final_cpu, components = task_cpu(task)
                job = key(cfg)
                d = campaign / 'runs' / job
                complete = proc.returncode == 0 and (d / 'fit_complete.json').exists() and not (d / 'failure.json').exists()
                disposition = 'complete' if complete else 'failed'
                if not complete:
                    terminal_failure(campaign, cfg, disposition, task.get('killed', f'Child exited {proc.returncode}'))
                costs[job] = dict(pid=proc.pid, creation_time_windows=task['creation'], parent_identity=parent,
                                  full_process_cpu_seconds_observed=final_cpu, components=components,
                                  wall_seconds_observed=time.monotonic() - task['start'],
                                  returncode=proc.returncode, cost_tail_observed=task.get('worker_handle') is not None,
                                  actual_worker_observed=task.get('worker_handle') is not None,
                                  last_memory_observation=task.get('memory', {}))
                once(d / 'process_exit.json', costs[job])
                dispositions[job] = disposition
                close_task(task)
                journal(campaign, dict(event='fit_exit', id=job, disposition=disposition, **costs[job]))
                del active[slot]
                if disposition == 'failed':
                    failure = read(d / 'failure.json')
                    # Numerical failure remains a terminal outcome. Integrity,
                    # ownership, resources and infrastructure faults stop the queue.
                    reason = failure.get('error', '')
                    require(reason.startswith(('FloatingPointError(', 'LinAlgError(')),
                            'Infrastructure worker failure: ' + reason)
            require(sum(v['full_process_cpu_seconds_observed'] for v in costs.values()) +
                    sum(task_cpu(t)[0] for t in active.values()) <= RESOURCES['training_cpu_limit'],
                    'Overall training CPU ceiling')
            if queue and time.monotonic() >= deadline:
                for cfg in queue:
                    terminal_failure(campaign, cfg, 'unstarted', 'Bounded admission deadline elapsed')
                    dispositions[key(cfg)] = 'unstarted'
                queue.clear()
            for slot in range(RESOURCES['max_workers']):
                if not queue or slot in active:
                    continue
                snapshot = resource_snapshot()
                # Unknown worker RSS conservatively retains the whole 2 GiB reservation.
                if not admission_allowed(snapshot['host_available_gib'], [t.get('memory', {}) for t in active.values()]):
                    continue
                cfg = queue.pop(0)
                job = key(cfg)
                d = campaign / 'runs' / job
                d.mkdir(parents=True, exist_ok=True)
                require(not (d / 'fit_started.json').exists(), 'Started fit cannot repeat')
                once(d / 'launch.json', dict(parent_identity=parent, slot=slot, configuration=cfg))
                streams = [p.open('xb', buffering=0) for p in (d / 'stdout.txt', d / 'stderr.txt')]
                env = os.environ.copy()
                env.update({name: '2' for name in THREAD_ENV})
                start = time.monotonic()
                proc = subprocess.Popen([sys.executable, str(SOURCE), 'fit', '--campaign', str(campaign),
                                         '--job', job, '--slot', str(slot)], cwd=INNER, env=env,
                                        stdout=streams[0], stderr=streams[1],
                                        creationflags=subprocess.CREATE_NO_WINDOW)
                creation = handle_times(proc._handle)['creation_time_windows']
                active[slot] = dict(proc=proc, cfg=cfg, creation=creation, start=start, streams=streams, slot=slot)
                require(parent_pid(proc.pid) == os.getpid(), 'Launched process is not exact direct child')
                journal(campaign, dict(event='fit_launch', id=job, slot=slot, pid=proc.pid,
                                       creation_time_windows=creation, parent_identity=parent))
            if queue or active:
                time.sleep(.25 if active else 2.)
    except BaseException as exc:
        controller_error = repr(exc)
        for task in active.values():
            proc, cfg = task['proc'], task['cfg']
            attach_actual_worker(task, campaign, parent)
            if proc.poll() is None or worker_alive(task):
                kill_task(task)
            proc.wait()
            final_cpu, components = task_cpu(task)
            job = key(cfg)
            costs[job] = dict(pid=proc.pid, creation_time_windows=task['creation'],
                              full_process_cpu_seconds_observed=final_cpu, components=components,
                              wall_seconds_observed=time.monotonic() - task['start'],
                              cost_tail_observed=task.get('worker_handle') is not None)
            if not (campaign / 'runs' / job / 'process_exit.json').exists():
                once(campaign / 'runs' / job / 'process_exit.json', costs[job])
            terminal_failure(campaign, cfg, 'failed', 'Controller failed: ' + controller_error)
            dispositions[job] = 'failed'
            close_task(task)
        for cfg in m['jobs']:
            if key(cfg) not in dispositions:
                terminal_failure(campaign, cfg, 'unstarted', 'Controller failed: ' + controller_error)
                dispositions[key(cfg)] = 'unstarted'
    once(campaign / 'training_phase_terminal.json', dict(manifest_sha256=sha(campaign / 'manifest.json'),
         intended=len(m['jobs']), dispositions=dispositions, process_costs=costs,
         successful_cpu_seconds_observed=sum(v['full_process_cpu_seconds_observed'] for k, v in costs.items() if dispositions[k] == 'complete'),
         failed_cpu_seconds_observed=sum(v['full_process_cpu_seconds_observed'] for k, v in costs.items() if dispositions[k] != 'complete'),
         controller_cpu_seconds_observed=time.process_time(),
         controller_wall_seconds_observed=time.monotonic() - controller_start,
         controller_cpu_exclusion='Final barrier/controller receipt serialization tail',
         reference_or_accuracy_access=False, controller_error=controller_error))
    require_training_terminal(m, campaign)
    once(campaign / 'controller_terminal.json', dict(training_only=True, dispositions=dispositions,
         manifest_sha256=sha(campaign / 'manifest.json'), controller_error=controller_error))
    return dispositions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'verify', 'controller', 'fit'))
    parser.add_argument('--campaign', type=Path, default=OUT)
    parser.add_argument('--job')
    parser.add_argument('--slot', type=int, choices=range(4))
    args = parser.parse_args()
    if args.action == 'freeze':
        freeze(campaign=args.campaign)
    elif args.action == 'verify':
        verify_manifest(args.campaign)
    elif args.action == 'controller':
        controller(args.campaign)
    else:
        require(args.job and args.slot is not None, 'Fit requires job and slot')
        fit_job(args.campaign, args.job, args.slot)


if __name__ == '__main__':
    main()
