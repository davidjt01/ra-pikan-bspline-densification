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
from experiments import run_remaining_recovery_20261023 as r


def assess_case(rows, meta):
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
        rng = np.random.default_rng(86990)
        blocks = ([np.array([i]) for i in range(10)] if sampling=='cell' else
                  [np.array([i for i,x in enumerate(comparisons) if x['point_seed']==s]) for s in r.POINT_SEEDS])
        sampled = rng.integers(0,len(blocks),(10000,len(blocks)))
        intervals = {}
        for label, source in (('dense',comparisons),('geometry',geometry)):
            for metric in ('l2','maximum'):
                a = np.array([x[metric] for x in source])
                indices = np.stack([np.concatenate([blocks[j] for j in row]) for row in sampled])
                values = np.median(a[indices],axis=1)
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
    return dict(robust_development_signal=promise,discretizations=findings,neural=neural_findings,
                development_exposure='Existing exposed pilot instance; fresh starts are not unseen physics')


def assess(rows, metadata):
    return dict(cases={case:assess_case([x for x in rows if x['configuration']['case']==case],metadata[case])
                      for case in r.CASES},
                decision='complete_remaining_cases_return_to_revision_assessment',
                additional_case_search_supported=False,no_automatic_training=True)


def references(guard):
    import numpy as np
    from experiments.intended_regime_references_20261020 import grid
    refs, metadata = {}, {}
    points, weights = grid()
    for case,spec in r.CASES.items():
        guard()
        directory = r.REFERENCE/case
        meta = r.read(directory/'reference.json')
        r.require(meta['problem']==spec and meta['case']==case,'Reference physics differs')
        r.require(meta['sha256']==r.sha(directory/'reference.npz'),'Reference metadata hash differs')
        with np.load(directory/'reference.npz',allow_pickle=False) as z:
            ref={k:z[k] for k in z.files}
        np.testing.assert_array_equal(ref['points'],points)
        np.testing.assert_array_equal(ref['weights'],weights)
        r.require(np.isfinite(ref['target']).all(),'Reference nonfinite')
        refs[case],metadata[case]=ref,dict(**meta,reused_reference=True,
            reused_path=str(directory.relative_to(INNER)),new_reference_solve_cpu_seconds=0.)
    return refs,metadata


def classical_context(campaign,refs,guard):
    import numpy as np
    from experiments.complete_intended_regime_evaluation_20261020 import classified_classical
    from experiments.evaluate_intended_regime_screen_20261020 import LocalBudgetExceeded,physical_metrics
    from experiments.audit_intended_regime_results_20261020 import error_metrics
    from experiments.intended_regime_references_20261020 import classical,predict
    from experiments.full_validation.intended_regime_problems_20261020 import factory
    prior=r.OLD/'evaluation_completion_20261020'
    rows=[]
    for case,spec in r.CASES.items():
        ref=refs[case]
        for n in (257,513,1025,2049,4097):
            guard()
            d=campaign/'classical'/f'{case}_{n}'
            d.mkdir(parents=True)
            if (case,n)==('B1',257):
                row=dict(**r.read(prior/'B1_257_retained_failure.json'),reused=True,metrics=None,
                         new_solver_cpu_seconds=0.)
                r.once(d/'receipt.json',row)
                rows.append(row)
                continue
            if n<1000:
                old=prior/'classical'/f'{case}_{n}'
                receipt=r.read(old/'receipt.json')
                path=old/'solution.npz'
                r.require(receipt['sha256']==r.sha(path) and receipt['disposition']=='complete','Old classical solution changed')
                with np.load(path,allow_pickle=False) as z:
                    arrays={k:z[k] for k in z.files}
                row=dict(case=case,n=n,disposition='complete',reused=True,work=receipt['work'],
                         new_solver_cpu_seconds=0.,solution_path=str(path.relative_to(INNER)),solution_sha256=r.sha(path))
            else:
                cpu,wall=time.process_time(),time.perf_counter()
                r.once(d/'started.json',dict(case=case,n=n,utc_unix=time.time(),
                       manifest_sha256=r.sha(campaign/'manifest.json')))
                def local_guard():
                    guard()
                    if time.process_time()-cpu>100 or time.perf_counter()-wall>300:
                        raise LocalBudgetExceeded('Classical control ceiling')
                arrays,result=classified_classical(classical,spec,n,local_guard)
                row=dict(case=case,n=n,reused=False,**result)
                if arrays is not None:
                    path=d/'solution.npz'
                    np.savez_compressed(path,**arrays)
                    row.update(solution_path=str(path.relative_to(INNER)),solution_sha256=r.sha(path))
            if arrays is not None:
                pred=predict(arrays,ref['points'])
                r.require(np.isfinite(pred).all(),'Nonfinite classical prediction')
                metrics=physical_metrics(pred,ref)
                independent=error_metrics(pred,ref)
                r.require(max(abs(metrics[k]-independent[k]) for k in independent)<=1e-12,'Classical metric reconstruction differs')
                problem=factory(spec)
                ic=float(np.max(np.abs(arrays['values'][0]-problem.initial(arrays['axis1'])[0])))
                bc=max(float(np.max(np.abs(arrays['values'][:,i]-problem.boundary(arrays['axis0'],side)[0])))
                       for i,side in ((0,-1.),(-1,1.)))
                row.update(metrics=metrics,conditions=dict(ic_max=ic,bc_max=bc),
                           conditions_pass=max(ic,bc)<=1e-10,continuous_pde_residual_applicable=False)
            else:
                row['metrics']=None
            r.once(d/'receipt.json',row)
            rows.append(row)
    r.require(len(rows)==15,'Classical denominator changed')
    return rows


def evaluate(campaign):
    campaign = Path(campaign).resolve()
    began = time.perf_counter()
    manifest = r.verify_manifest(campaign)
    r.verify_reuse(manifest)
    terminal = r.combined_training_terminal(manifest,campaign)
    r.once(campaign/'combined_training_terminal.json',terminal)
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
    from experiments.full_validation import remaining_recovery_neural_20261023 as neural
    from experiments.full_validation.intended_regime_problems_20261020 import factory
    from experiments.evaluate_intended_regime_screen_20261020 import physical_metrics,endpoint
    from experiments.audit_intended_regime_results_20261020 import direct_prediction,error_metrics
    from experiments.intended_regime_references_20261020 import predict
    def guard():
        resource = r.resource_snapshot()
        r.require(time.process_time()<=18000 and time.perf_counter()-began<=43200,'Evaluation CPU/wall ceiling')
        r.require(resource['process_peak_gib']<=3 and resource['host_available_gib']>=1.5,'Evaluation memory ceiling')
        return resource
    try:
        refs,metadata = references(guard)
        rows,audit = [],[]
        for cfg in r.ALL_JOBS:
            guard()
            ref,meta=refs[cfg['case']],metadata[cfg['case']]
            job = r.key(cfg)
            d = Path(terminal['source_campaign_by_job'][job])/'runs'/job
            artifact_dir = campaign/'evaluation_records'/job
            artifact_dir.mkdir(parents=True)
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
                    file = artifact_dir/f'evaluation_prediction_{budget}.npz'
                    r.require(not file.exists(),'Prediction cannot overwrite')
                    np.savez_compressed(file,prediction=pred)
                    audit.append(dict(id=job,selected_cpu_seconds=selected,scalar_difference=difference,direct_field_difference=reconstruction))
                    cache[cache_key] = dict(values=values,prediction_file=str(file.relative_to(campaign)),prediction_sha256=r.sha(file))
                saved = cache[cache_key]
                row = dict(id=job,configuration=cfg,budget_cpu_seconds=budget,disposition='complete',
                    values=dict(**saved['values'],selected_cpu_seconds=selected,state_index=idx),
                    prediction_file=saved['prediction_file'],prediction_sha256=saved['prediction_sha256'],
                    process_cost=terminal['process_costs'][job],schedule_complete=schedule_complete,
                    source_campaign=terminal['source_campaign_by_job'][job],infrastructure_retry=job in r.RETRY_IDS,
                    aborted_attempt_cpu_lower_bound=r.PARTIAL_CPU.get(job),
                    compute_scope='valid attempt only; interrupted attempt separately charged' if job in r.RETRY_IDS else 'single completed attempt')
                rows.append(row)
                r.once(artifact_dir/f'evaluation_{budget}.json',row)
                r.atomic(campaign/'evaluation_status.json',dict(completed_endpoints=len(rows),intended=r.ENDPOINT_COUNT))
            if not is_neural:
                state.close()
        classical_rows = classical_context(campaign,refs,guard)
        r.require(len(rows)==r.ENDPOINT_COUNT,'Prescribed endpoint denominator differs')
        r.verify_manifest(campaign)
        r.verify_reuse(manifest)
        assessment = assess(rows,metadata)
        report = dict(status='complete',rows=rows,classical=classical_rows,reference_metadata=metadata,
            assessment=assessment,numerical_reconstruction_audit=audit,
            combined_training_terminal_sha256=r.sha(campaign/'combined_training_terminal.json'),
            original_interrupted_cpu_lower_bound=sum(r.PARTIAL_CPU.values()),infrastructure_retry_ids=list(r.RETRY_IDS),
            manifest_sha256=r.sha(campaign/'manifest.json'),training_terminal_sha256=r.sha(campaign/'training_phase_terminal.json'),
            full_process_cpu_seconds_observed=time.process_time(),wall_seconds_observed=time.perf_counter()-began,
            resource=guard(),no_automatic_full_campaign=True,prior_measured_cost_lower_bound=230569.1875,
            reused_solver_costs_in_new_total=False)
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
