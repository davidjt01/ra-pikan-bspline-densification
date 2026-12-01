"""Controlled, resumable ESWA experiments. Legacy runners/results are untouched.

python experiments/run_revision.py --suite smoke
python experiments/run_revision.py --suite core --execute
Without --execute non-smoke suites only write an exact job manifest.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmarks import AllenCahnBenchmark, AdvectionDiffusionBenchmark, BurgersBenchmark
from src.models import BSplinePIKAN, MLPPINN, ChebyPIKAN
from src.ra_pikan import identify_high_residual_regions
from src.metrics import gini_coefficient
from src.revision_metrics import error_metrics
from src.revision_optimizer import capture_adam, restore_adam
from src.revision_benchmarks import ReactionAllenCahnBenchmark

SEEDS = [42,123,456,789,1234,2024,3141,4096,5678,6789]


@dataclass(frozen=True)
class Config:
    benchmark: str = "allen_cahn"
    parameter: float = .05
    seed: int = 42
    schedule: str = "hybrid"
    sampling: str = "rar_d"
    gate: str = "none"
    model: str = "bspline"
    moment_policy: str = "reset"
    reaction: float = 1.
    adam_steps: int = 2000
    lbfgs_steps: int = 100
    cycles: int = 3
    n_colloc: int = 2000
    n_aux: int = 5000
    n_validation: int = 1000
    n_condition: int = 200
    grid: int = 5
    knots: int = 5
    max_grid: int = 20
    bins: int = 10
    percentile: float = 90.
    n_add: int = 200
    probe_ratio: float = .3
    threshold: float = .1
    grow_hidden: bool = True
    device: str = "cpu"
    threads: int = 2
    checkpoint_every: int = 500
    smoke: bool = False


def phase_budgets(total, cycles):
    q, r = divmod(total, cycles + 1)
    return [q + (i < r) for i in range(cycles + 1)]


def digest_arrays(arrays):
    h = hashlib.sha256()
    for a in arrays:
        if isinstance(a, torch.Tensor): a = a.detach().cpu().numpy()
        a = np.asarray(a)
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def source_digest():
    h = hashlib.sha256()
    for p in sorted((ROOT / "src").glob("*.py")) + [Path(__file__).resolve()]:
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def save_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def run(cfg, directory):
    if cfg.adam_steps < cfg.cycles + 1 or not 0 < cfg.probe_ratio <= 1:
        raise ValueError("Budget must cover all phases; probe_ratio must lie in (0,1]")
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    bench_cls = {"allen_cahn": AllenCahnBenchmark, "adv_diff": AdvectionDiffusionBenchmark, "burgers": BurgersBenchmark}[cfg.benchmark]
    bench = bench_cls(cfg.parameter, device=cfg.device, seed=cfg.seed)
    if cfg.benchmark=="allen_cahn" and cfg.reaction!=1.:
        bench=ReactionAllenCahnBenchmark(cfg.parameter,cfg.device,cfg.seed,cfg.reaction)
    model = (BSplinePIKAN([2,10,10,1],cfg.grid,3,(-1.5,1.5)) if cfg.model == "bspline" else
             MLPPINN([2,64,64,64,1]) if cfg.model == "mlp" else ChebyPIKAN([2,10,10,1],degree=5)).to(cfg.device)
    if cfg.model != "bspline" and cfg.schedule != "fixed":
        raise ValueError("Only B-spline models support grid refinement")
    # Uniform initial points for every comparison, including advection. This
    # intentionally differs from some historical benchmark-specific samplers.
    bounds = [(0.,1.),(0.,1.)] if cfg.benchmark == "adv_diff" else [(0.,1.),(-1.,1.)]
    streams = [np.random.default_rng(np.random.SeedSequence([cfg.seed,i])) for i in range(4)]
    def sample(n, rng):
        return np.column_stack([rng.uniform(lo,hi,n) for lo,hi in bounds]).astype(np.float32)
    def coords(a):
        return tuple(torch.tensor(a[:,i:i+1],device=cfg.device,requires_grad=True) for i in range(2))
    initial = sample(cfg.n_colloc,streams[0])
    colloc = coords(initial)
    validation = coords(sample(cfg.n_validation,streams[2]))
    ic = bench.sample_ic(cfg.n_condition) if hasattr(bench,"sample_ic") else None
    bc = bench.sample_bc(cfg.n_condition)
    vic = bench.sample_ic(cfg.n_condition) if ic is not None else None
    vbc = bench.sample_bc(cfg.n_condition)
    neumann=vneumann=None
    if cfg.benchmark=="adv_diff":
        def horizontal_edges(rng):
            x=rng.uniform(0,1,(cfg.n_condition,1)).astype(np.float32)
            xy=np.vstack([np.hstack([x,np.zeros_like(x)]),np.hstack([x,np.ones_like(x)])])
            return torch.tensor(xy,device=cfg.device,requires_grad=True)
        neumann=horizontal_edges(streams[0]);vneumann=horizontal_edges(streams[2])
    # Reference/test points are read only by evaluate(), or explicitly labelled
    # oracle control. Residual and no-gate branches never use these for decisions.
    test_pts, ref = bench.test_grid()
    if cfg.smoke:
        test_pts,ref = test_pts[::32],ref[::32]
    manifest = {"config":asdict(cfg),"source_sha256":source_digest(),
                "python":sys.version,"torch":torch.__version__,"numpy":np.__version__,
                "platform":platform.platform(),"initial_collocation_sha256":digest_arrays([initial]),
                "initial_weights_sha256":digest_arrays(model.parameters()),
                "conditions_sha256":digest_arrays(list(bc)+(list(ic) if ic else [])+([neumann] if neumann is not None else [])),
                "optimizer_policy":cfg.moment_policy+"; preserve_within_probe_and_remainder",
                "advection_neumann_enforced":cfg.benchmark=="adv_diff",
                "sampling_initial":"uniform_domain", "phase_budgets":phase_budgets(cfg.adam_steps,cfg.cycles)}
    save_json(directory/"manifest.json",manifest)
    timing = dict(training=0.,diagnosis=0.,refinement=0.,gate=0.,evaluation=0.)
    work = dict(adam=0,lbfgs_closures=0,lbfgs_iterations=0)
    history, events, checkpoints = [], [], []
    def sync():
        if cfg.device.startswith("cuda"): torch.cuda.synchronize()
    def timed(key, fn):
        sync(); start=time.perf_counter()
        result=fn()
        sync(); timing[key]+=time.perf_counter()-start
        return result
    def loss_on(points, ic_data, bc_data, neumann_data=None):
        res = bench.pde_residual(model,*points)
        value = (res**2).mean()
        bc_weight=100 if cfg.benchmark=="adv_diff" else 10
        if bc_data: value = value + bc_weight*((model(bc_data[0])-bc_data[1])**2).mean()
        if ic_data: value = value + 10*((model(ic_data[0])-ic_data[1])**2).mean()
        if neumann_data is not None:
            u=model(neumann_data)
            grad=torch.autograd.grad(u,neumann_data,torch.ones_like(u),create_graph=True)[0][:,1]
            value=value+bc_weight*(grad**2).mean()
        return value
    def evaluate():
        with torch.no_grad():
            pred = torch.cat([model(p).flatten() for p in test_pts.split(2048)])
        # Smoke subsampling is not necessarily a complete tensor grid.
        values = error_metrics(pred.cpu().numpy(),ref.cpu().numpy(),None if cfg.smoke else test_pts.cpu().numpy(),cfg.parameter if cfg.benchmark=="adv_diff" else None)
        return pred,values
    def checkpoint(label):
        pred, values=timed("evaluation",evaluate)
        checkpoints.append(dict(label=label,adam_steps=work["adam"],elapsed_seconds=time.perf_counter()-start,
                                n_params=sum(p.numel() for p in model.parameters()),**values))
        torch.save({"config":asdict(cfg),"state_dict":model.state_dict(),"adam_steps":work["adam"]},directory/f"checkpoint_{label}.pt")
        save_json(directory/"checkpoints.json",checkpoints)
    def gate_score():
        if cfg.gate == "oracle_l2": return evaluate()[1].get("relative_l2",float("inf"))
        return float(loss_on(validation,vic,vbc,vneumann).detach())
    def train(n, lr, optimizer=None):
        optimizer = optimizer if optimizer is not None else torch.optim.Adam(model.parameters(),lr=lr)
        for _ in range(n):
            def step():
                optimizer.zero_grad(set_to_none=True)
                # Coordinate leaves also receive gradients; clear them to avoid accumulation.
                for x in colloc: x.grad=None
                if neumann is not None:neumann.grad=None
                value=loss_on(colloc,ic,bc,neumann)
                if not torch.isfinite(value): raise FloatingPointError("Nonfinite training loss")
                value.backward(); optimizer.step()
                return float(value.detach())
            value=timed("training",step)
            work["adam"]+=1
            if work["adam"]%max(1,cfg.checkpoint_every)==0:
                history.append(dict(adam_step=work["adam"],loss=value))
                checkpoint(str(work["adam"]))
        return optimizer
    def refine(points,residuals,cycle):
        if cfg.schedule == "fixed": return
        regions=identify_high_residual_regions(points[:,0],points[:,1],residuals,cfg.percentile,cfg.bins)
        targeted = cfg.schedule=="targeted" or (cfg.schedule=="hybrid" and cycle<2)
        with torch.no_grad():
            layer_input=points
            for index,layer in enumerate(model.layers):
                if index>0 and not cfg.grow_hidden:
                    layer_input=layer(layer_input).detach(); continue
                if index==0 and targeted:
                    for region in regions:
                        dim=region["dim"]
                        intervals=layer.n_basis_per_dim()[dim]-layer.spline_order+1
                        count=min(cfg.knots,max(0,cfg.max_grid-intervals))
                        if count:
                            layer.extend_grid_targeted(dim,region["lo"],region["hi"],count,layer_input)
                else:
                    current=max(layer.n_basis_per_dim())-layer.spline_order+1
                    target=min(current+cfg.knots,cfg.max_grid)
                    if target>current: layer.extend_grid_uniform(target,layer_input)
                layer_input=layer(layer_input).detach()
    start=time.perf_counter()
    budgets=phase_budgets(cfg.adam_steps,cfg.cycles)
    optimizer=train(budgets[0],1e-3)
    checkpoint("base")
    deferred=0
    for cycle,budget in enumerate(budgets[1:]):
        before=timed("gate",gate_score) if cfg.gate!="none" else None
        # Candidate random stream is unaffected by RAR draws or gate decisions.
        candidate_np=sample(cfg.n_aux,streams[1]); candidate=coords(candidate_np)
        residual=timed("diagnosis",lambda: bench.pde_residual(model,*candidate).detach().abs().flatten())
        if not torch.isfinite(residual).all(): raise FloatingPointError("Nonfinite diagnosis residual")
        candidate_pts=torch.tensor(candidate_np,device=cfg.device)
        state=capture_adam(model,optimizer) if cfg.moment_policy=="linear_index" else None
        timed("refinement",lambda:refine(candidate_pts,residual,cycle))
        optimizer=timed("refinement",lambda:restore_adam(model,state,3e-4)) if state is not None else None
        if cfg.sampling!="fixed":
            def augment():
                nonlocal colloc
                probs=residual.cpu().numpy().astype(float)+1e-8
                probs/=probs.sum()
                n=cfg.n_colloc if cfg.sampling=="rad_replace" else cfg.n_add
                idx=streams[3].choice(cfg.n_aux,n,replace=True,p=None if cfg.sampling=="uniform_add" else probs)
                old=np.column_stack([x.detach().cpu().numpy().ravel() for x in colloc])
                colloc=coords(candidate_np[idx] if cfg.sampling=="rad_replace" else np.vstack([old,candidate_np[idx]]))
            timed("diagnosis",augment)
        probe=budget if cfg.gate=="none" else max(1,int(budget*cfg.probe_ratio))
        optimizer=train(probe,3e-4,optimizer)
        score=timed("gate",gate_score) if cfg.gate!="none" else None
        improvement=(before-score)/max(abs(before),1e-15) if before is not None and np.isfinite(score) else None
        remaining=budget-probe
        triggered=cfg.gate!="none" and (improvement is None or improvement<cfg.threshold)
        if triggered: deferred+=remaining
        else: optimizer=train(remaining,3e-4,optimizer)
        events.append(dict(cycle=cycle+1,gini=float(gini_coefficient(residual)),
                           before=before if before is None or np.isfinite(before) else None,
                           after_probe=score if score is None or np.isfinite(score) else None,
                           improvement=improvement,triggered=triggered,deferred=remaining if triggered else 0,
                           n_collocation=len(colloc[0]),collocation_sha256=digest_arrays(colloc),
                           candidate_sha256=digest_arrays([candidate_np]),
                           n_params=sum(p.numel() for p in model.parameters())))
        checkpoint(f"cycle{cycle+1}")
    if deferred: optimizer=train(deferred,3e-4,optimizer if cfg.moment_policy=="linear_index" else None)
    if work["adam"]!=cfg.adam_steps: raise AssertionError("Adam budget mismatch")
    if cfg.lbfgs_steps:
        opt=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=cfg.lbfgs_steps,history_size=30,line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(set_to_none=True)
            for x in colloc: x.grad=None
            if neumann is not None:neumann.grad=None
            value=loss_on(colloc,ic,bc,neumann)
            if not torch.isfinite(value): raise FloatingPointError("Nonfinite L-BFGS loss")
            value.backward();work["lbfgs_closures"]+=1
            return value
        timed("training",lambda:opt.step(closure))
        work["lbfgs_iterations"]=int(opt.state[next(iter(model.parameters()))].get("n_iter",0))
    checkpoint("final")
    pred,values=timed("evaluation",evaluate)
    np.savez_compressed(directory/"predictions.npz",pts=test_pts.cpu().numpy(),ref=ref.cpu().numpy(),pred=pred.cpu().numpy())
    with torch.no_grad():
        batch=test_pts[:min(1024,len(test_pts))]
        for _ in range(3): model(batch)
        sync(); t=time.perf_counter()
        for _ in range(20): model(batch)
        sync(); inference=(time.perf_counter()-t)/20
    result=dict(status="complete" if values["prediction_finite"] else "failed_nonfinite_prediction",config=asdict(cfg),
                work=work,timing_seconds=timing,wall_seconds=time.perf_counter()-start,
                inference_seconds_per_batch=inference,inference_batch_size=len(batch),inference_repeats=20,
                n_params=sum(p.numel() for p in model.parameters()),metrics=values,events=events,loss_samples=history)
    save_json(directory/"result.json",result)
    return result


def jobs(suite,seeds):
    base=Config()
    if suite=="smoke":
        base=replace(base,adam_steps=8,lbfgs_steps=2,n_colloc=24,n_aux=40,n_validation=16,n_condition=8,knots=1,checkpoint_every=100,smoke=True)
        return [replace(base,schedule=s,sampling=a) for s in ("fixed","uniform","targeted","hybrid") for a in ("fixed","rar_d")] + [replace(base,gate=g) for g in ("residual","oracle_l2")] + [replace(base,model="mlp",schedule="fixed",sampling="rad_replace"),replace(base,model="cheby",schedule="fixed",sampling="fixed"),replace(base,grow_hidden=False),replace(base,moment_policy="linear_index"),replace(base,reaction=5.),replace(base,benchmark="adv_diff",parameter=100.,gate="residual"),replace(base,benchmark="burgers",parameter=.01)]
    settings=[("allen_cahn",.05),("adv_diff",100.)]
    if suite=="extended": settings=[("allen_cahn",.1),("adv_diff",500.),("burgers",.01),("burgers",.005),("burgers",.001)]
    if suite=="hard": settings=[("allen_cahn",.01)]
    result=[]
    for bench,param in settings:
        for seed in seeds:
            cfg=replace(base,benchmark=bench,parameter=param,seed=seed,adam_steps=3000 if bench=="adv_diff" else 2000,lbfgs_steps=200 if bench=="adv_diff" else 100)
            if suite in ("core","extended","hard","budget"):
                if suite in ("hard","budget"): cfg=replace(cfg,adam_steps=10000)
                if suite=="hard":cfg=replace(cfg,reaction=5.)
                result.extend(replace(cfg,schedule=s,sampling=a) for s in ("fixed","uniform","targeted","hybrid") for a in ("fixed","rar_d"))
                result.extend([replace(cfg,model="mlp",schedule="fixed",sampling="fixed"),replace(cfg,model="cheby",schedule="fixed",sampling="fixed"),replace(cfg,model="mlp",schedule="fixed",sampling="rad_replace")])
            elif suite=="gate":
                result.append(cfg)
                result.extend(replace(cfg,gate="residual",probe_ratio=r,threshold=t) for r in (.15,.3,.5) for t in (0.,.1,.2))
                result.append(replace(cfg,gate="oracle_l2"))
            elif suite=="optimizer":
                result.extend(replace(cfg,schedule=s,moment_policy=m) for s in ("fixed","uniform","hybrid") for m in ("reset","linear_index"))
            elif suite=="sensitivity":
                result.append(cfg)
                for key,vals in {"grid":[3,8],"bins":[5,20],"knots":[2,8],"n_add":[100,400],"cycles":[1,2,4],"percentile":[70.,80.,95.],"grow_hidden":[False]}.items():
                    result.extend(replace(cfg,**{key:v}) for v in vals)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",choices=["smoke","core","extended","budget","hard","gate","sensitivity","optimizer"],default="smoke")
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--output",type=Path,default=ROOT/"results"/"revision")
    args=parser.parse_args()
    configurations=[replace(c,device=args.device,threads=args.threads) for c in jobs(args.suite,args.seeds)]
    if args.limit is not None: configurations=configurations[:args.limit]
    args.output.mkdir(parents=True,exist_ok=True)
    source=source_digest()
    save_json(args.output/f"manifest_{args.suite}.json",dict(suite=args.suite,source_sha256=source,jobs=[asdict(c) for c in configurations]))
    print(f"{args.suite}: {len(configurations)} jobs",flush=True)
    if not args.execute and args.suite!="smoke": return
    failures=0
    for i,cfg in enumerate(configurations):
        key=hashlib.sha256((json.dumps(asdict(cfg),sort_keys=True)+source).encode()).hexdigest()[:16]
        directory=args.output/("smoke" if cfg.smoke else "runs")/key
        directory.mkdir(parents=True,exist_ok=True)
        if (directory/"result.json").exists():
            previous=json.loads((directory/"result.json").read_text())
            failures+=previous["status"]!="complete"
            print(f"Skip finished {key} ({previous['status']})",flush=True);continue
        # A second runner must not duplicate an active job. A stale lock after
        # interruption needs explicit inspection/removal before resuming it.
        lock=directory/"RUNNING.lock"
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:
            print(f"Locked {key}; not run",flush=True);failures+=1;continue
        with os.fdopen(fd,"w") as f: f.write(str(os.getpid()))
        print(f"[{i+1}/{len(configurations)}] {key} {cfg.benchmark} {cfg.parameter} {cfg.schedule}/{cfg.sampling}/{cfg.gate} seed={cfg.seed}",flush=True)
        try:
            result=run(cfg,directory)
            failures+=result["status"]!="complete"
            print(json.dumps({"status":result["status"],"seconds":result["wall_seconds"],"metrics":result["metrics"]}),flush=True)
        except Exception as exc:
            failures+=1
            save_json(directory/"result.json",dict(status="failed",config=asdict(cfg),error=str(exc),traceback=traceback.format_exc()))
            traceback.print_exc()
        finally: lock.unlink(missing_ok=True)
    if failures: raise SystemExit(f"{failures} failed/locked jobs; inspect result records")

if __name__=="__main__":main()
