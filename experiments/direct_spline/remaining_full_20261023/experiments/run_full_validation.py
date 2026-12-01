"""Production full-budget queue; immutable manifests and exact state resumption."""
import argparse,hashlib,json,os,subprocess,sys,time,traceback
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.full_validation.parabolic import Parabolic,CASES
from experiments.full_validation.solver import fit
from experiments.run_revision import save_json,digest_arrays
from experiments import screen_tangent_geometry as prior
OUT=ROOT/'results/full_new_method/phase51_parabolic'
SEEDS=list(range(51001,51011))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def sources():return [Path(__file__)]+[ROOT/('experiments/full_validation/'+name+'.py') for name in ['__init__','parabolic','solver','references']]+prior.sources()
def source_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in sources())).hexdigest()
def key(cfg):return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:16]


def configurations(smoke=False):
    all_jobs=[]
    for case,settings in CASES.items():
        common=dict(case=case,problem=settings,nt=8,nx=32,rank=5,sampling='cell',order=8,max_updates=1000,max_cpu=1000.,min_width=1e-5,knot_fraction=.25)
        for seed in SEEDS:
            for model,mode,moving in [('tangent_movable','tangent',True),('tangent_fixed','tangent',False),('factor_movable','factor',True)]:
                all_jobs.append({**common,'model':model,'representation':mode,'relocate':moving,'seed':seed})
            for moving in [False,True]:all_jobs.append({**common,'model':'tangent_'+('movable' if moving else 'fixed')+'_fixed_points','representation':'tangent','relocate':moving,'seed':seed,'sampling':'fixed','sobol_power':14})
        for nt,nx,moving in [(8,16,False),(8,32,False),(16,32,False),(8,16,True),(8,32,True)]:
            all_jobs.append({**common,'model':f'direct_{nt}x{nx}_'+('movable' if moving else 'fixed'),'representation':'dense','relocate':moving,'nt':nt,'nx':nx,'seed':0,'deterministic_unique':True})
    if smoke:
        chosen=[all_jobs[i] for i in [0,1,2,3,4,50,53]]+[all_jobs[165]]
        return [{**c,'nt':3,'nx':6,'rank':3,'max_cpu':30.,'max_updates':2,'sobol_power':8,'smoke':True} for c in chosen]
    # Fixed random queue order prevents all expensive models systematically
    # receiving one particular concurrency regime. It never depends on outcomes.
    order=np.random.default_rng(20260915).permutation(len(all_jobs))
    return [all_jobs[i] for i in order]


def save_checkpoint(directory,path,history,stop):
    target=directory/'trajectory.npz';temp=directory/'trajectory.tmp.npz'
    np.savez_compressed(temp,coefficients=np.stack([s['coefficients'] for s in path]),breaks=np.stack([s['breaks'] for s in path]),temporal=np.stack([s['temporal'] for s in path]),spatial=np.stack([s['spatial'] for s in path]),cpu_seconds=np.array([s['cpu_seconds'] for s in path]),wall_seconds=np.array([s['wall_seconds'] for s in path]),_history_json=np.array(json.dumps(history)),_stop=np.array(stop))
    temp.replace(target);save_json(directory/'progress.json',dict(stop=stop,updates=len(history),cpu_seconds=path[-1]['cpu_seconds'],history=history,trajectory_sha256=sha(target),updated_unix=time.time()))


def load_checkpoint(directory):
    info=json.loads((directory/'progress.json').read_text());file=directory/'trajectory.npz'
    arrays=np.load(file)
    if sha(file)!=info['trajectory_sha256']:
        if '_history_json' not in arrays.files:raise RuntimeError('Trajectory hash mismatch without an atomic recovery record')
        history=json.loads(str(arrays['_history_json']));stop=str(arrays['_stop'])
        if len(history)+1!=len(arrays['cpu_seconds']):raise RuntimeError('Inconsistent atomic checkpoint history')
        info.update(history=history,stop=stop,trajectory_sha256=sha(file),updates=len(history),cpu_seconds=float(arrays['cpu_seconds'][-1]),recovered_atomic_checkpoint=True)
        save_json(directory/'progress.json',info)
    path=[{k:arrays[k][i] for k in arrays.files if not k.startswith('_')} for i in range(len(arrays['cpu_seconds']))]
    return path,info['history'],info['stop']


def fit_job(out,jobid):
    manifest=json.loads((out/'manifest.json').read_text());cfg=next(c for c in manifest['jobs'] if key(c)==jobid)
    if source_hash()!=manifest['source_sha256']:raise RuntimeError('Frozen experiment source changed')
    d=out/'runs'/jobid;d.mkdir(parents=True,exist_ok=True)
    if (d/'fit_complete.json').exists() or (d/'failure.json').exists():return
    lock=d/'RUNNING.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('Existing worker lock; inspect its process before resuming')
    with os.fdopen(fd,'w') as f:f.write(str(os.getpid()))
    try:
        save_json(d/'configuration.json',cfg);problem=Parabolic(**cfg['problem'],nt=cfg['nt']);path=history=None
        if (d/'progress.json').exists():
            path,history,stop=load_checkpoint(d)
            if stop!='running':
                info=dict(stop=stop,cpu_seconds=float(path[-1]['cpu_seconds']),wall_seconds=float(path[-1]['wall_seconds']),updates=len(history),recovered_terminal_checkpoint=True)
            else:path,history,info=fit(problem,cfg,path,history,lambda p,h,s:save_checkpoint(d,p,h,s))
        else:path,history,info=fit(problem,cfg,checkpoint=lambda p,h,s:save_checkpoint(d,p,h,s))
        record=dict(status='complete',config=cfg,fit=info,source_sha256=manifest['source_sha256'],trajectory_sha256=sha(d/'trajectory.npz'),reference_used_for_fitting=False,
                    field_shape=list(path[-1]['coefficients'].shape),n_field_storage=int(path[-1]['coefficients'].size),n_adjustable_field=int(path[-1]['coefficients'].size if cfg['representation']=='dense' else path[-1]['temporal'].size+path[-1]['spatial'].size),n_geometry=cfg['nx']-1 if cfg['relocate'] else 0,
                    execution_context=manifest['execution_context'])
        if cfg['sampling']=='fixed':
            points,w=problem.fixed_points(cfg['seed'],cfg['sobol_power']);np.savez_compressed(d/'fixed_points.npz',points=points,weights=w);record['fixed_points_sha256']=digest_arrays([points,w])
        save_json(d/'fit_complete.json',record);print(jobid,cfg['case'],cfg['model'],info['stop'],info['updates'],round(info['cpu_seconds'],2),flush=True)
    except Exception as exc:
        save_json(d/'failure.json',dict(status='failed',config=cfg,error=str(exc),traceback=traceback.format_exc()));raise
    finally:lock.unlink(missing_ok=True)


def evaluate_job(out,jobid):
    from experiments.full_validation.references import reference,metrics
    d=out/'runs'/jobid
    if (d/'result.json').exists() or (d/'failure.json').exists():return
    record=json.loads((d/'fit_complete.json').read_text());cfg=record['config'];problem=Parabolic(**cfg['problem'],nt=cfg['nt']);arrays=np.load(d/'trajectory.npz');ref,refcheck=reference(out/'references'/cfg['case'],cfg['problem']);cache={};rows={}
    for budget in [20,100,300,1000]:
        idx=int(np.flatnonzero(arrays['cpu_seconds']<=budget)[-1])
        if idx not in cache:cache[idx]=metrics(problem,arrays['breaks'][idx],arrays['coefficients'][idx],ref)[0]
        rows[str(budget)]={**cache[idx],'state_index':idx,'selected_cpu_seconds':float(arrays['cpu_seconds'][idx])}
    final,prediction=metrics(problem,arrays['breaks'][-1],arrays['coefficients'][-1],ref)
    np.savez_compressed(d/'final_prediction.npz',prediction=prediction)
    by_updates={str(n):{**(cache.setdefault(min(n,len(arrays['cpu_seconds'])-1),metrics(problem,arrays['breaks'][min(n,len(arrays['cpu_seconds'])-1)],arrays['coefficients'][min(n,len(arrays['cpu_seconds'])-1)],ref)[0])),
                    'state_index':min(n,len(arrays['cpu_seconds'])-1)} for n in [20,100,300,1000]}
    save_json(d/'result.json',{**record,'budgets':rows,'by_updates':by_updates,'terminal_metrics':final,'reference_check':refcheck,'terminal_eligible_at_1000_cpu':bool(arrays['cpu_seconds'][-1]<=1000.),'prediction_sha256':sha(d/'final_prediction.npz')})


def report(out):
    manifest=json.loads((out/'manifest.json').read_text());runs=out/'runs';results=[];failures=[];running=[];fitted=[]
    for cfg in manifest['jobs']:
        d=runs/key(cfg)
        if (d/'result.json').exists():results.append(key(cfg))
        elif (d/'failure.json').exists():failures.append(key(cfg))
        elif (d/'fit_complete.json').exists():fitted.append(key(cfg))
        elif (d/'progress.json').exists():
            p=json.loads((d/'progress.json').read_text());running.append(dict(id=key(cfg),case=cfg['case'],model=cfg['model'],seed=cfg['seed'],updates=p['updates'],cpu_seconds=p['cpu_seconds']))
    record=dict(total=len(manifest['jobs']),evaluated=len(results),fitted_awaiting_evaluation=len(fitted),failures=len(failures),failure_ids=failures,active_or_interrupted=running,updated_unix=time.time(),execution_context=manifest['execution_context'])
    save_json(out/'status.json',record);return record


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--report',action='store_true');p.add_argument('--job');p.add_argument('--evaluate',action='store_true');p.add_argument('--workers',type=int,default=8);p.add_argument('--threads',type=int,default=2);p.add_argument('--output',type=Path,default=OUT);a=p.parse_args();out=a.output
    if a.smoke and out==OUT:out=ROOT/'results/full_new_method/smoke51'
    out.mkdir(parents=True,exist_ok=True)
    if a.report:print(json.dumps(report(out),indent=2));return
    if a.job:(evaluate_job if a.evaluate else fit_job)(out,a.job);return
    protocol=ROOT.parent/'paper_eswa/FULL_NEW_METHOD_VALIDATION_PLAN.md';jobs=configurations(a.smoke)
    manifest=dict(source_sha256=source_hash(),protocol_sha256=sha(protocol),jobs=jobs,execution_context=dict(workers=a.workers,threads=a.threads,timing='concurrent throughput; primary CPU curves provisional until isolated repetition',seed_queue=20260915),smoke=a.smoke)
    path=out/'manifest.json'
    if path.exists():
        if json.dumps(json.loads(path.read_text()),sort_keys=True)!=json.dumps(manifest,sort_keys=True):raise RuntimeError('Frozen manifest mismatch')
    else:
        save_json(path,manifest);(out/'frozen_protocol.md').write_bytes(protocol.read_bytes())
        for file in sources():
            target=out/'source_snapshot'/file.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(file.read_bytes())
    if not a.run:print('Frozen',len(jobs),'jobs; use --run to execute');return
    guard=out/'SCHEDULER.lock'
    fd=os.open(guard,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as f:f.write(str(os.getpid()))
    env=os.environ.copy();env.update(OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads))
    def launch(cfg,evaluate=False):
        jobid=key(cfg);args=[sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(out),'--job',jobid]
        if evaluate:args.append('--evaluate')
        with (out/(jobid+('_evaluation' if evaluate else '')+'.log')).open('a') as log:
            return subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            pending=[pool.submit(launch,cfg) for cfg in jobs]
            for future in as_completed(pending):
                code=future.result();state=report(out);print('FIT',state['fitted_awaiting_evaluation'],'/',len(jobs),'failed',state['failures'],'exit',code,flush=True)
        if not a.smoke:
            from experiments.full_validation.references import reference
            for case,settings in CASES.items():reference(out/'references'/case,settings)
            with ThreadPoolExecutor(max_workers=min(a.workers,4)) as pool:
                for future in as_completed([pool.submit(launch,cfg,True) for cfg in jobs]):
                    code=future.result();state=report(out);print('EVALUATE',state['evaluated'],'/',len(jobs),'exit',code,flush=True)
        save_json(out/'campaign_complete.json',report(out))
    finally:guard.unlink(missing_ok=True)


if __name__=='__main__':main()
