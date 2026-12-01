"""Independent full-budget evaluation, after every prescribed training exit."""
from __future__ import annotations
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'
INNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INNER))
from experiments import run_outflow_full_20261021 as r


def assess(rows, meta):
    import numpy as np
    metrics = ('relative_l2','absolute_l2','max_absolute_error')
    def median(values):
        return {k: float(np.median([v[k] for v in values])) for k in metrics}
    def adequate(a, b):
        return all(b[k]-a[k] <= 0 or u <= .05*(b[k]-a[k])
                   for k,u in (('absolute_l2',meta['absolute_difference']),
                               ('max_absolute_error',meta['maximum_difference'])))
    def numeric(v):
        return bool(v and v['integration_pass'] and v['conditions_pass'] and v['reference_error_adequate'])
    findings = {}
    for sampling, expected in (('cell',25),('fixed',45)):
        final = [x for x in rows if x['configuration']['representation'] != 'neural'
                 and x['configuration']['sampling'] == sampling and x['budget_cpu_seconds'] == 1000]
        if len(final) != expected or any(x.get('values') is None for x in final):
            findings[sampling] = dict(assessable=False, promise=False, reason='Missing prescribed direct endpoint')
            continue
        primary = sorted([x for x in final if x['configuration']['representation']=='tangent'
                          and x['configuration']['relocate']], key=lambda x:x['configuration']['seed'])
        r.require(len(primary)==10, 'Primary population differs')
        comparisons, geometry, precision = [], [], []
        for x in primary:
            cfg, a = x['configuration'], x['values']
            controls = [y for y in final if y['configuration']['representation']=='dense'
                        and y['configuration']['collocation_seed']==cfg['collocation_seed']]
            r.require(len(controls)==5, 'Required dense controls absent')
            control = min(controls, key=lambda y:y['values']['relative_l2'])
            b = control['values']
            comparisons.append(dict(seed=cfg['seed'], point_seed=cfg['collocation_seed'],
                selected_dense=control['configuration']['model'], control_id=control['id'],
                l2=a['relative_l2']/b['relative_l2'], maximum=a['max_absolute_error']/b['max_absolute_error']))
            fixed = next(y['values'] for y in final if y['configuration']['representation']=='tangent'
                         and not y['configuration']['relocate'] and y['configuration']['seed']==cfg['seed'])
            geometry.append(dict(seed=cfg['seed'], point_seed=cfg['collocation_seed'],
                l2=a['relative_l2']/fixed['relative_l2'], maximum=a['max_absolute_error']/fixed['max_absolute_error']))
            precision.extend((adequate(a,b), adequate(a,fixed)))
        ratios = {k: float(np.median([x[k] for x in comparisons])) for k in ('l2','maximum')}
        gm = {k: float(np.median([x[k] for x in geometry])) for k in ('l2','maximum')}
        sets = {str(s):float(np.median([x['l2'] for x in comparisons if x['point_seed']==s]))
                for s in r.POINT_SEEDS} if sampling=='fixed' else {}
        gates = dict(practical_l2=ratios['l2']<=.8, median_maximum=ratios['maximum']<=1.,
            eight_starts=sum(x['l2']<1 for x in comparisons)>=8,
            individual_maximum=all(x['maximum']<=1.25 for x in comparisons),
            geometry=gm['l2']<=.9 and gm['maximum']<=1.1,
            four_sets=sampling=='cell' or sum(v<1 for v in sets.values())>=4,
            numerical_adequacy=all(numeric(x['values']) for x in final),
            reference_reductions=all(precision))
        rng = np.random.default_rng(86790)
        blocks = ([np.array([i]) for i in range(10)] if sampling=='cell' else
                  [np.array([i for i,x in enumerate(comparisons) if x['point_seed']==s]) for s in r.POINT_SEEDS])
        sampled = rng.integers(0,len(blocks),(10000,len(blocks)))
        intervals = {}
        for label, source in (('dense',comparisons),('geometry',geometry)):
            for metric in ('l2','maximum'):
                a = np.array([x[metric] for x in source])
                values = [np.median(a[np.concatenate([blocks[j] for j in indices])]) for indices in sampled]
                intervals[label+'_'+metric] = [float(v) for v in np.quantile(values,[.025,.975])]
        findings[sampling] = dict(assessable=True, promise=all(gates.values()), gates=gates,
            primary_medians=median([x['values'] for x in primary]), comparisons=comparisons,
            median_ratios=ratios, geometry=geometry, geometry_medians=gm, set_median_l2_ratios=sets,
            descriptive_bootstrap_intervals=intervals,
            interval_scope='Ten starts; five clusters for fixed points; no correction for adaptive development')
    neural_findings = {}
    candidate = [x for x in rows if x['budget_cpu_seconds']==1000 and
                 x['configuration']['representation']=='tangent' and x['configuration']['sampling']=='fixed'
                 and x['configuration']['relocate'] and x['configuration']['seed'] in r.NEURAL_SEEDS]
    for budget in (1000,'terminal'):
        ns = [x for x in rows if x['configuration']['representation']=='neural' and x['budget_cpu_seconds']==budget]
        if len(ns)!=9 or len(candidate)!=3 or any(x.get('values') is None for x in ns+candidate):
            neural_findings[str(budget)] = dict(assessable=False, reason='Missing intended comparison')
            continue
        groups = {name: median([x['values'] for x in ns if x['configuration']['model']==name])
                  for name in ('mlp_uniform','cheby_fixed','bspline_fixed')}
        best = min(groups,key=lambda n:groups[n]['relative_l2'])
        a,b = median([x['values'] for x in candidate]),groups[best]
        complete = all(x.get('schedule_complete',False) for x in ns) if budget=='terminal' else None
        neural_findings[str(budget)] = dict(assessable=True, selected_neural=best,
            architecture_medians=groups, primary_subset_medians=a,
            ratios={k:a[k]/b[k] for k in metrics}, all_long_schedules_complete=complete,
            candidate_better_both=a['relative_l2']<b['relative_l2'] and a['max_absolute_error']<b['max_absolute_error'],
            numerical_adequacy=all(numeric(x['values']) for x in ns+candidate),
            reference_reductions=adequate(a,b),
            compute_scope='common1000CPU' if budget==1000 else 'unequal compute:1000CPU direct versus neural terminal')
    promise = all(x.get('promise',False) for x in findings.values())
    return dict(additional_case_search_supported=promise, discretizations=findings, neural=neural_findings,
        decision='root_may_prepare_at_most_two_mechanism_cases' if promise else 'close_without_favorable_case_search',
        no_automatic_training=True, development_exposure='Selected L1 after four-case pilot; not unseen physics')


def reference(campaign, guard):
    import numpy as np
    from experiments.intended_regime_references_20261020 import classical, predict, grid
    started, cpu = time.perf_counter(), time.process_time()
    def limited():
        guard()
        r.require(time.process_time()-cpu<=600 and time.perf_counter()-started<=1200, 'Reference substage ceiling')
    points, weights = grid()
    directory = campaign/'references'
    directory.mkdir()
    predictions, work = [], []
    for n in (32769,65537):
        arrays, record = classical(r.CASES['L1'],n,rtol=1e-11,atol=1e-13,guard=limited)
        limited()
        path = directory/f'solution_{n}.npz'
        np.savez_compressed(path,**arrays)
        predictions.append(predict(arrays,points))
        work.append(dict(**record,solution_sha256=r.sha(path)))
        del arrays
    delta = predictions[0]-predictions[1]
    absolute = float(np.sqrt(weights@(delta*delta)))
    maximum = float(np.max(np.abs(delta)))
    relative = absolute/float(np.sqrt(weights@(predictions[1]**2)))
    old = r.read(r.REFERENCE/'reference.json')
    ref = dict(points=points,weights=weights,target=predictions[1])
    np.savez_compressed(directory/'reference.npz',**ref)
    meta = dict(method='BDF32769/65537, rtol1e-11/atol1e-13; empirical uncertainty floor',
        absolute_difference=max(absolute,old['absolute_difference']/16),
        maximum_difference=max(maximum,old['maximum_difference']/16),
        raw_absolute_difference=absolute, raw_maximum_difference=maximum, relative_difference=relative,
        coarse_fine_pass=bool(relative<=1e-4 and maximum<=1e-3), work=work,
        sha256=r.sha(directory/'reference.npz'), prior_uncertainty_floor_divisor=16,
        cpu_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-started)
    r.once(directory/'reference.json',meta)
    return ref,meta


def evaluate(campaign):
    campaign = Path(campaign).resolve()
    began = time.perf_counter()
    manifest = r.verify_manifest(campaign)
    r.verify_reuse(manifest)
    terminal = r.require_training_terminal(manifest,campaign)
    r.require(terminal['controller_error'] is None,'Separate infrastructure decision required')
    r.once(campaign/'evaluation_started.json',dict(**r.identity(os.getpid()),parent_pid=os.getppid(),
           manifest_sha256=r.sha(campaign/'manifest.json'),utc_unix=time.time()))
    deadline = time.monotonic()+15
    while not (campaign/'evaluation_worker_observed.json').exists():
        r.require(time.monotonic()<deadline,'Evaluation ownership handshake timed out')
        time.sleep(.05)
    from experiments.saved_state_physical_maps_20261005 import set_native_affinity
    set_native_affinity((0,2))
    import numpy as np
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from experiments.full_validation import outflow_full_neural_20261021 as neural
    from experiments.full_validation.intended_regime_problems_20261020 import factory
    from experiments.evaluate_intended_regime_screen_20261020 import physical_metrics,endpoint
    from experiments.audit_intended_regime_results_20261020 import direct_prediction,error_metrics
    from experiments.intended_regime_references_20261020 import predict
    def guard():
        resource = r.resource_snapshot()
        r.require(time.process_time()<=12000 and time.perf_counter()-began<=21600,'Evaluation CPU/wall ceiling')
        r.require(resource['process_peak_gib']<=3 and resource['host_available_gib']>=1.5,'Evaluation memory ceiling')
        return resource
    try:
        ref,meta = reference(campaign,guard)
        rows,audit = [],[]
        for cfg in manifest['jobs']:
            guard()
            job = r.key(cfg)
            d = campaign/'runs'/job
            disposition = terminal['dispositions'][job]
            if disposition!='complete':
                rows.extend(dict(id=job,configuration=cfg,budget_cpu_seconds=b,disposition=disposition,
                                 values=None,process_cost=terminal['process_costs'].get(job)) for b in r.endpoint_labels(cfg))
                continue
            receipt = r.read(d/'fit_complete.json')
            r.require(receipt['training_inputs_sha256']==r.sha(d/'training_inputs.json'),'Training input binding differs')
            problem = factory(cfg['problem'],cfg['nt'])
            if cfg['sampling']=='fixed':
                r.require(receipt['collocation_sha256']==r.sha(d/'collocation.npz'),'Collocation binding differs')
                points = problem.fixed_points(cfg['collocation_seed'],cfg['sobol_power'])
                with np.load(d/'collocation.npz',allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['points'],points[0])
                    np.testing.assert_array_equal(z['weights'],points[1])
            else:
                r.require(receipt['collocation_sha256'] is None and not (d/'collocation.npz').exists(),'Cell arm masquerades as fixed points')
            is_neural = cfg['representation']=='neural'
            if is_neural:
                state = torch.load(d/'neural.pt',weights_only=True,map_location='cpu')
                model = neural.model_for(cfg)
                final = state['snapshots']['terminal']
                schedule_complete = final['adam_updates']==cfg['adam_steps'] and (
                    final['lbfgs_calls']==cfg['lbfgs_steps'] or state['stop']=='parameter_tolerance')
            else:
                state = np.load(d/'trajectory.npz',allow_pickle=False)
                schedule_complete = None
            cache = {}
            for budget in r.endpoint_labels(cfg):
                guard()
                try:
                    if is_neural:
                        snap = state['snapshots'].get(str(budget))
                        r.require(snap is not None,'No eligible checkpoint at CPU ceiling')
                        selected,idx = snap['cpu_seconds'],str(budget)
                        r.require(budget=='terminal' or selected<=budget,'Ineligible neural state')
                    else:
                        idx = r.select_cpu_index(state['cpu_seconds'],budget)
                        selected = float(state['cpu_seconds'][idx])
                except RuntimeError as exc:
                    if 'No eligible' not in str(exc):
                        raise
                    rows.append(dict(id=job,configuration=cfg,budget_cpu_seconds=budget,disposition='unavailable',values=None,reason=str(exc)))
                    continue
                cache_key = selected if is_neural else idx
                if cache_key not in cache:
                    if is_neural:
                        model.load_state_dict(snap['state_dict'])
                        pred = neural.predict(model,ref['points'])
                        norms = {}
                        for order in (8,12,24):
                            guard()
                            norms[str(order)] = neural.independent_strong(model,cfg['problem'],order)
                        delta = abs(norms['12']-norms['24'])/max(norms['24'],1e-30)
                        conditions = neural.conditions(model)
                        metrics = physical_metrics(pred,ref)
                        values = dict(**metrics,strong_squared=norms,integration_difference=delta,
                            integration_pass=delta<=.01,conditions=conditions,conditions_pass=max(conditions.values())<=1e-10,
                            reference_error_adequate=bool(meta['coarse_fine_pass'] and
                                meta['absolute_difference']<=.05*metrics['absolute_l2'] and
                                meta['maximum_difference']<=.05*metrics['max_absolute_error']))
                        reconstruction = None
                    else:
                        edges,coefficients = state['breaks'][idx],state['coefficients'][idx]
                        values = endpoint(problem,edges,coefficients,ref,meta,guard)
                        pred = direct_prediction(ref['points'],cfg,edges,coefficients)
                        adapter = problem.base(ref['points'])[0]+problem.field(ref['points'],edges,coefficients)[0]
                        reconstruction = float(np.max(np.abs(pred-adapter)))
                        r.require(reconstruction<=1e-12,'Independent direct field differs')
                    r.require(np.isfinite(pred).all(),'Nonfinite prediction')
                    independent = error_metrics(pred,ref)
                    difference = max(abs(float(independent[k])-values[k]) for k in independent)
                    r.require(difference<=1e-12,'Independent metric reconstruction differs')
                    file = d/f'evaluation_prediction_{budget}.npz'
                    r.require(not file.exists(),'Prediction cannot overwrite')
                    np.savez_compressed(file,prediction=pred)
                    audit.append(dict(id=job,selected_cpu_seconds=selected,scalar_difference=difference,direct_field_difference=reconstruction))
                    cache[cache_key] = dict(values=values,prediction_file=str(file.relative_to(campaign)),prediction_sha256=r.sha(file))
                saved = cache[cache_key]
                row = dict(id=job,configuration=cfg,budget_cpu_seconds=budget,disposition='complete',
                    values=dict(**saved['values'],selected_cpu_seconds=selected,state_index=idx),
                    prediction_file=saved['prediction_file'],prediction_sha256=saved['prediction_sha256'],
                    process_cost=terminal['process_costs'][job],schedule_complete=schedule_complete)
                rows.append(row)
                r.once(d/f'evaluation_{budget}.json',row)
                r.atomic(campaign/'evaluation_status.json',dict(completed_endpoints=len(rows),intended=r.ENDPOINT_COUNT))
            if not is_neural:
                state.close()
        classical_rows = []
        for n in (257,513,1025,2049,4097):
            guard()
            base = r.OLD/'evaluation_completion_20261020' if n<1000 else INNER/'results/full_new_method/outflow_comparator_screen_20261020'
            path = base/'classical'/f'L1_{n}'/'solution.npz'
            with np.load(path,allow_pickle=False) as z:
                arrays = {k:z[k] for k in z.files}
                metrics = physical_metrics(predict(arrays,ref['points']),ref)
            classical_rows.append(dict(n=n,metrics=metrics,reused_solution=str(path.relative_to(INNER)),
                solution_sha256=r.sha(path),no_new_classical_training=True))
        r.require(len(rows)==r.ENDPOINT_COUNT,'Prescribed endpoint denominator differs')
        r.verify_manifest(campaign)
        r.verify_reuse(manifest)
        assessment = assess(rows,meta)
        report = dict(status='complete',rows=rows,classical=classical_rows,reference_metadata=meta,
            assessment=assessment,numerical_reconstruction_audit=audit,
            manifest_sha256=r.sha(campaign/'manifest.json'),training_terminal_sha256=r.sha(campaign/'training_phase_terminal.json'),
            full_process_cpu_seconds_observed=time.process_time(),wall_seconds_observed=time.perf_counter()-began,
            resource=guard(),no_automatic_full_campaign=True)
        r.once(campaign/'evaluation_report.json',report)
        r.once(campaign/'evaluation_terminal.json',dict(status='complete',report_sha256=r.sha(campaign/'evaluation_report.json'),decision=assessment['decision']))
    except BaseException as exc:
        r.once(campaign/'evaluation_failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),
            cpu_seconds_observed=time.process_time(),wall_seconds_observed=time.perf_counter()-began))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--campaign',type=Path,default=r.OUT)
    evaluate(parser.parse_args().campaign)
