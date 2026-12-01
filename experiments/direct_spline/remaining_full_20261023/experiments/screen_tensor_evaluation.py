"""Iteration49: common efficient tensor evaluation for every comparator."""
import argparse,hashlib,json,os,subprocess,sys,types
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments import screen_cpu_budget as base
from experiments.refinement_search.tensor_evaluation import fit_path
from experiments.run_revision import save_json
OUT=ROOT/'results/refinement_search/iteration49_tensor_evaluation'
MODELS={'fixed_8x16':(8,16,False),'fixed_8x32':(8,32,False),'fixed_16x32':(16,32,False),
        'bounded_8x16':(8,16,True),'dense_bounded_8x32':(8,32,True),
        'separable_fixed_8x32':(8,32,False),'separable_bounded_8x32':(8,32,True)}
JOBS=[(k,m) for k in base.CASES for m in MODELS]


def sources():return [Path(__file__)]+[ROOT/('experiments/refinement_search/'+n+'.py') for n in ['tensor_evaluation','separable_geometry','bounded_geometry']]+base.sources()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in sources())).hexdigest()


def fit_job(kind,model):
    d=OUT/(kind+'_'+model);d.mkdir(parents=True,exist_ok=True)
    if (d/'fit_complete.json').exists():return
    nt,nx,relocate=MODELS[model];separable=model.startswith('separable');path,info=fit_path(kind,base.CASES[kind],nt,nx,model)
    arrays=dict(coefficients=np.stack([s['coefficients'] for s in path]),breaks=np.stack([s['breaks'] for s in path]),cpu_seconds=np.array([s['cpu_seconds'] for s in path]),wall_seconds=np.array([s['wall_seconds'] for s in path]))
    if separable:arrays.update(temporal=np.stack([s['temporal'] for s in path]),spatial=np.stack([s['spatial'] for s in path]))
    np.savez_compressed(d/'trajectory.npz',**arrays)
    save_json(d/'fit_complete.json',dict(kind=kind,parameter=base.CASES[kind],model=model,fit=info,source_sha256=source_hash(),trajectory_sha256=sha(d/'trajectory.npz'),reference_used_for_fitting=False,
        n_coefficients=(nt+3)*(nx+3),n_coefficient_storage=(nt+3)*(nx+3),n_adjustable_field=5*(nt+nx+6) if separable else (nt+3)*(nx+3),n_geometry=nx-1 if relocate else 0,
        n_quadrature=nt*nx*64,initialization_seed=42 if separable else None))
    print(kind,model,info['stop'],'CPU',info['cpu_seconds'],flush=True)


def evaluate_job(kind,model):
    # Use the original independent evaluator for all accuracy checks.
    fn=types.FunctionType(base.evaluate_job.__code__,{**base.evaluate_job.__globals__,'OUT':OUT,'MODELS':MODELS})
    fn(kind,model)


def report():
    records=[json.loads(p.read_text()) for p in OUT.glob('*/result.json')];summary=dict(completed=len(records),new_fits=14,reused_fits=0,cases={})
    for kind in base.CASES:
        group={r['model']:r for r in records if r['kind']==kind}
        if len(group)!=7:continue
        rows={}
        for budget in ['2','5','10','20']:
            errors={m:r['budgets'][budget]['relative_l2'] for m,r in group.items()};best=min(v for m,v in errors.items() if m.startswith('fixed'));gates={}
            for model in ['bounded_8x16','separable_bounded_8x32']:
                v=group[model]['budgets'][budget]
                ok=errors[model]<=.7*best and v['integration_relative_difference']<=.05 and max(v['ic_max'],v['bc_max'])<=1e-10
                if model.startswith('separable'):ok=ok and errors[model]<=.7*errors['separable_fixed_8x32']
                gates[model]=bool(ok)
            rows[budget]=dict(errors=errors,ratios_to_best_fixed={m:v/best for m,v in errors.items()},practical_gates=gates,
                              separation_gate=bool(all(errors['separable_bounded_8x32']<=.8*errors[m] for m in ['bounded_8x16','dense_bounded_8x32'])))
        summary['cases'][kind]=rows
    summary['advance']=len(records)==14 and all(v[b]['practical_gates']['separable_bounded_8x32'] and v[b]['separation_gate'] for v in summary['cases'].values() for b in ['10','20'])
    save_json(OUT/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--model');p.add_argument('--phase',choices=['fit','evaluate']);p.add_argument('--report',action='store_true');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.report:report();return
    if a.phase:(fit_job if a.phase=='fit' else evaluate_job)(a.kind,a.model);return
    protocol=ROOT.parent/'paper_eswa/TENSOR_EVALUATION_PROTOCOL.md';audit=ROOT/'results/refinement_search/tensor_evaluation_audit_precise/result.json'
    if not audit.exists():raise RuntimeError('Prerequisite kernel audit missing')
    manifest=dict(source_sha256=source_hash(),protocol_sha256=sha(protocol),jobs=JOBS,workers=8,threads=2,kernel_audit_sha256=sha(audit))
    if (OUT/'manifest.json').exists():
        if json.dumps(json.loads((OUT/'manifest.json').read_text()),sort_keys=True)!=json.dumps(manifest,sort_keys=True):raise RuntimeError('Frozen manifest mismatch')
    else:
        save_json(OUT/'manifest.json',manifest);(OUT/'frozen_protocol.md').write_bytes(protocol.read_bytes())
        for file in sources():
            target=OUT/'source_snapshot'/file.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(file.read_bytes())
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    def launch(job,phase):
        kind,model=job
        with (OUT/(kind+'_'+model+'.log')).open('a') as log:
            return subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--kind',kind,'--model',model,'--phase',phase],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    with ThreadPoolExecutor(max_workers=8) as pool:codes=[f.result() for f in as_completed([pool.submit(launch,j,'fit') for j in JOBS])]
    if any(codes):raise RuntimeError('Fit failure; preserve logs and do not evaluate references')
    refs=OUT/'references';refs.mkdir(exist_ok=True);inputs={}
    for file in (base.OUT/'references').iterdir():inputs[str(file.relative_to(ROOT))]=sha(file);(refs/file.name).write_bytes(file.read_bytes())
    save_json(OUT/'reused_inputs.json',inputs)
    with ThreadPoolExecutor(max_workers=8) as pool:codes=[f.result() for f in as_completed([pool.submit(launch,j,'evaluate') for j in JOBS])]
    if any(codes):raise RuntimeError('Evaluation failure; preserve logs')
    report()


if __name__=='__main__':main()
