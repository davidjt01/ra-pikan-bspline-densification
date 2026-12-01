"""Queued production validation of the original advection and Duffing cases."""
import argparse,hashlib,json,os,subprocess,sys,time,types
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments import run_full_validation as common
from experiments.full_validation.other_problems import factory
from experiments.run_revision import save_json
OUT=ROOT/'results/full_new_method/phase52_other_benchmarks'
CASES={'adv100':dict(kind='adv_diff',parameter=100.),'adv500':dict(kind='adv_diff',parameter=500.),'duffing':dict(kind='duffing',parameter=10.)}


def sources():return [Path(__file__),ROOT/'experiments/full_validation/other_problems.py',ROOT/'experiments/full_validation/other_references.py']+common.sources()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in sources())).hexdigest()


def configurations(smoke=False):
    template=[c for c in common.configurations() if c['case']=='ac005'];jobs=[]
    for case in ['adv100','adv500']:
        jobs.extend({**c,'case':case,'problem':CASES[case]} for c in template)
    base=dict(case='duffing',problem=CASES['duffing'],nt=1,nx=32,rank=5,sampling='cell',order=8,max_updates=1000,max_cpu=1000.,min_width=1e-5,knot_fraction=.25,seed=0,scalar_specialization=True)
    for name,mode,nx,moving in [('tangent_fixed','tangent',32,False),('tangent_movable','tangent',32,True),('factor_movable','factor',32,True),('direct_1x32_fixed','dense',32,False),('direct_1x64_fixed','dense',64,False),('direct_1x32_movable','dense',32,True)]:
        jobs.append({**base,'model':name,'representation':mode,'nx':nx,'relocate':moving,'deterministic_unique':True})
    for seed in common.SEEDS:
        for moving in [False,True]:jobs.append({**base,'model':'tangent_'+('movable' if moving else 'fixed')+'_fixed_points','representation':'tangent','relocate':moving,'seed':seed,'sampling':'fixed','sobol_power':14})
    if smoke:
        chosen=[]
        for case in CASES:
            chosen.extend(next(c for c in jobs if c['case']==case and c['representation']==mode and c['relocate'] and c['sampling']=='cell') for mode in ['tangent','dense'])
        return [{**c,'nt':3 if c['case']!='duffing' else 1,'nx':6,'rank':3,'max_updates':2,'max_cpu':30.,'smoke':True} for c in chosen]
    order=np.random.default_rng(20260916).permutation(len(jobs));return [jobs[i] for i in order]


def fit_job(out,jobid):
    fn=types.FunctionType(common.fit_job.__code__,{**common.fit_job.__globals__,'Parabolic':factory,'source_hash':source_hash});fn(out,jobid)


def evaluate_job(out,jobid):
    from experiments.full_validation.other_references import reference,region_metrics
    from experiments.full_validation.references import metrics
    d=out/'runs'/jobid
    if (d/'result.json').exists() or (d/'failure.json').exists():return
    record=json.loads((d/'fit_complete.json').read_text());cfg=record['config'];problem=factory(**cfg['problem'],nt=cfg['nt']);arrays=np.load(d/'trajectory.npz');ref,check=reference(out/'references'/cfg['case'],cfg['problem']);cache={};predictions={}
    def metric(idx):
        if idx not in cache:
            m,p=metrics(problem,arrays['breaks'][idx],arrays['coefficients'][idx],ref)
            if cfg['problem']['kind']=='adv_diff':m.update(region_metrics(ref,p,cfg['problem']['parameter']))
            cache[idx]=m;predictions[idx]=p
        return cache[idx]
    rows={}
    for budget in [20,100,300,1000]:
        idx=int(np.flatnonzero(arrays['cpu_seconds']<=budget)[-1]);rows[str(budget)]={**metric(idx),'state_index':idx,'selected_cpu_seconds':float(arrays['cpu_seconds'][idx])}
    final_index=len(arrays['cpu_seconds'])-1;final=metric(final_index);np.savez_compressed(d/'final_prediction.npz',prediction=predictions[final_index])
    by_updates={str(n):{**metric(min(n,final_index)),'state_index':min(n,final_index)} for n in [20,100,300,1000]}
    save_json(d/'result.json',{**record,'budgets':rows,'by_updates':by_updates,'terminal_metrics':final,'reference_check':check,'terminal_eligible_at_1000_cpu':bool(arrays['cpu_seconds'][-1]<=1000.),
            'prediction_sha256':sha(d/'final_prediction.npz'),'applicability_failure':record['fit']['stop']=='rank_collapse'})


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--report',action='store_true');p.add_argument('--job');p.add_argument('--evaluate',action='store_true');p.add_argument('--wait-for',type=Path);p.add_argument('--workers',type=int,default=8);p.add_argument('--threads',type=int,default=2);p.add_argument('--output',type=Path,default=OUT);a=p.parse_args();out=a.output
    if a.smoke and out==OUT:out=ROOT/'results/full_new_method/smoke52'
    out.mkdir(parents=True,exist_ok=True)
    if a.report:print(json.dumps(common.report(out),indent=2));return
    if a.job:(evaluate_job if a.evaluate else fit_job)(out,a.job);return
    protocol=ROOT.parent/'paper_eswa/FULL_OTHER_BENCHMARKS_PROTOCOL.md';jobs=configurations(a.smoke);manifest=dict(source_sha256=source_hash(),protocol_sha256=sha(protocol),jobs=jobs,execution_context=dict(workers=a.workers,threads=a.threads,timing='concurrent throughput',seed_queue=20260916),smoke=a.smoke)
    path=out/'manifest.json'
    if path.exists():
        if json.dumps(json.loads(path.read_text()),sort_keys=True)!=json.dumps(manifest,sort_keys=True):raise RuntimeError('Frozen manifest mismatch')
    else:
        save_json(path,manifest);(out/'frozen_protocol.md').write_bytes(protocol.read_bytes())
        for file in sources():
            target=out/'source_snapshot'/file.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(file.read_bytes())
    if not a.run:print('Frozen',len(jobs),'jobs');return
    guard=out/'SCHEDULER.lock';fd=os.open(guard,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as f:f.write(str(os.getpid()))
    env=os.environ.copy();env.update(OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads))
    def launch(cfg,evaluate=False):
        jobid=common.key(cfg);args=[sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(out),'--job',jobid]
        if evaluate:args.append('--evaluate')
        with (out/(jobid+('_evaluation' if evaluate else '')+'.log')).open('a') as log:return subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    try:
        if a.wait_for:
            save_json(out/'queue_status.json',dict(status='waiting',dependency=str(a.wait_for),pid=os.getpid()))
            while not a.wait_for.exists():time.sleep(15)
        save_json(out/'queue_status.json',dict(status='running',pid=os.getpid()))
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for future in as_completed([pool.submit(launch,cfg) for cfg in jobs]):
                code=future.result();state=common.report(out);print('FIT',state['fitted_awaiting_evaluation'],'/',len(jobs),'failed',state['failures'],'exit',code,flush=True)
        from experiments.full_validation.other_references import reference
        for case,settings in CASES.items():reference(out/'references'/case,settings)
        with ThreadPoolExecutor(max_workers=min(a.workers,4)) as pool:
            for future in as_completed([pool.submit(launch,cfg,True) for cfg in jobs]):
                code=future.result();state=common.report(out);print('EVALUATE',state['evaluated'],'/',len(jobs),'exit',code,flush=True)
        save_json(out/'campaign_complete.json',common.report(out));save_json(out/'queue_status.json',dict(status='complete',pid=os.getpid()))
    finally:guard.unlink(missing_ok=True)


if __name__=='__main__':main()
