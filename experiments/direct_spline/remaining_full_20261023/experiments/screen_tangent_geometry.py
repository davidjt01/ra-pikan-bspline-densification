"""Iteration50: isolated timing of minimal tangent coordinates and controls."""
import argparse,hashlib,json,os,subprocess,sys,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import screen_tensor_evaluation as common
from experiments.refinement_search.tangent_geometry import fit_path as tangent_fit
from experiments.refinement_search.tensor_evaluation import fit_path as common_fit
from experiments.run_revision import save_json
OUT=ROOT/'results/refinement_search/iteration50_tangent_geometry'
MODELS={'fixed_8x32':(8,32,False),'bounded_8x16':(8,16,True),'dense_bounded_8x32':(8,32,True),
        'separable_fixed_8x32':(8,32,False),'separable_bounded_8x32':(8,32,True),
        'separable_tangent_fixed_8x32':(8,32,False),'separable_tangent_bounded_8x32':(8,32,True)}
JOBS=[(kind,model) for model in MODELS for kind in common.base.CASES]


def sources():return [Path(__file__),ROOT/'experiments/refinement_search/tangent_geometry.py']+common.sources()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in sources())).hexdigest()


def fit_path(kind,parameter,nt,nx,model):
    if '_tangent_' in model:return tangent_fit(kind,parameter,nt,nx,'bounded' in model)
    return common_fit(kind,parameter,nt,nx,model)


def fit_job(kind,model):
    fn=types.FunctionType(common.fit_job.__code__,{**common.fit_job.__globals__,'OUT':OUT,'MODELS':MODELS,'fit_path':fit_path,'source_hash':source_hash})
    fn(kind,model)


def evaluate_job(kind,model):
    fn=types.FunctionType(common.evaluate_job.__code__,{**common.evaluate_job.__globals__,'OUT':OUT,'MODELS':MODELS})
    fn(kind,model)


def report():
    records=[json.loads(p.read_text()) for p in OUT.glob('*/result.json')];summary=dict(completed=len(records),new_fits=14,reused_fits=0,timing='isolated single repetition, two numerical threads',cases={})
    for kind in common.base.CASES:
        group={r['model']:r for r in records if r['kind']==kind}
        if len(group)!=7:continue
        rows={}
        for budget in ['2','5','10','20']:
            errors={m:r['budgets'][budget]['relative_l2'] for m,r in group.items()};model='separable_tangent_bounded_8x32';v=group[model]['budgets'][budget]
            ratios={m:errors[model]/e for m,e in errors.items() if m!=model}
            gate=all(ratios[m]<=.7 for m in ['fixed_8x32','separable_tangent_fixed_8x32']) and all(ratios[m]<=.8 for m in ['bounded_8x16','dense_bounded_8x32','separable_bounded_8x32'])
            gate=gate and v['integration_relative_difference']<=.05 and max(v['ic_max'],v['bc_max'])<=1e-10
            rows[budget]=dict(errors=errors,tangent_ratios=ratios,practical_gate=bool(gate))
        summary['cases'][kind]=rows
    summary['advance']=len(records)==14 and all(v[b]['practical_gate'] for v in summary['cases'].values() for b in ['10','20'])
    save_json(OUT/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--model');p.add_argument('--phase',choices=['fit','evaluate']);p.add_argument('--report',action='store_true');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.report:report();return
    if a.phase:(fit_job if a.phase=='fit' else evaluate_job)(a.kind,a.model);return
    protocol=ROOT.parent/'paper_eswa/TANGENT_GEOMETRY_PROTOCOL.md';manifest=dict(source_sha256=source_hash(),protocol_sha256=sha(protocol),jobs=JOBS,workers=1,threads=2,timing='isolated')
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
            code=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--kind',kind,'--model',model,'--phase',phase],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if code:raise RuntimeError('Failure in '+kind+' '+model+' '+phase+'; preserve logs')
        print('Completed',phase,kind,model,flush=True)
    for job in JOBS:launch(job,'fit')
    refs=OUT/'references';refs.mkdir(exist_ok=True);inputs={}
    for file in (common.base.OUT/'references').iterdir():inputs[str(file.relative_to(ROOT))]=sha(file);(refs/file.name).write_bytes(file.read_bytes())
    save_json(OUT/'reused_inputs.json',inputs)
    for job in JOBS:launch(job,'evaluate')
    report()


if __name__=='__main__':main()
