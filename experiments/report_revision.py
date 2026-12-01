"""Report a revision manifest without pooling protocols or hiding pending runs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.audit_revision_results import write_csv
from src.revision_metrics import failure_summary,paired_statistics,holm


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--suite",default="core")
    parser.add_argument("--root",type=Path,default=ROOT/"results/revision")
    args=parser.parse_args()
    manifest=json.loads((args.root/f"manifest_{args.suite}.json").read_text())
    groups=defaultdict(list);rows=[];lookup={}
    for cfg in manifest["jobs"]:
        key=hashlib.sha256((json.dumps(cfg,sort_keys=True)+manifest["source_sha256"]).encode()).hexdigest()[:16]
        directory=args.root/("smoke" if cfg["smoke"] else "runs")/key
        path=directory/"result.json"
        result=json.loads(path.read_text()) if path.exists() else {}
        status=result.get("status","running" if (directory/"RUNNING.lock").exists() else "pending")
        row=dict(run_id=key,**cfg,status=status)
        row.update(result.get("metrics",{}))
        row.update({f"time_{k}":v for k,v in result.get("timing_seconds",{}).items()})
        for field in ("wall_seconds","n_params","inference_seconds_per_batch","inference_batch_size"):
            if field in result:row[field]=result[field]
        rows.append(row)
        group=json.dumps({k:v for k,v in cfg.items() if k!="seed"},sort_keys=True)
        groups[group].append(row)
        lookup[(cfg["benchmark"],cfg["parameter"],cfg["seed"],cfg["schedule"],cfg["sampling"],cfg["model"],cfg["gate"],cfg["moment_policy"])]=row
    summaries=[]
    for config,records in groups.items():
        done=[r for r in records if r["status"]=="complete"]
        failed=[r for r in records if r["status"].startswith("failed")]
        values=[r["relative_l2"] for r in done]+[float("nan")]*len(failed)
        summary=dict(json.loads(config),n_planned=len(records),n_pending=sum(r["status"]=="pending" for r in records),n_running=sum(r["status"]=="running" for r in records),**failure_summary(values))
        summaries.append(summary)
    comparisons=[]
    if args.suite in ("core","extended","hard","budget"):
        settings=sorted({(r["benchmark"],r["parameter"]) for r in rows})
        for bench,param in settings:
            seeds=sorted({r["seed"] for r in rows if r["benchmark"]==bench and r["parameter"]==param})
            def series(schedule,sampling):
                data=[lookup.get((bench,param,seed,schedule,sampling,"bspline","none","reset"),{}) for seed in seeds]
                if len(seeds)<10 or any(r.get("status")!="complete" for r in data):return None
                return np.array([r["relative_l2"] for r in data])
            family=[]
            for sampling in ("fixed","rar_d"):
                for schedule in ("hybrid","targeted"):
                    a,b=series(schedule,sampling),series("uniform",sampling)
                    affected=[lookup.get((bench,param,seed,s,sampling,"bspline","none","reset"),{}) for seed in seeds for s in (schedule,"uniform")]
                    unavailable="not_tested_failed_pair" if any(r.get("status", "").startswith("failed") for r in affected) else "pending_ten_complete_pairs"
                    stats=paired_statistics(a,b) if a is not None and b is not None else {"status":unavailable}
                    family.append(dict(benchmark=bench,parameter=param,contrast=f"{schedule}-{sampling} vs uniform-{sampling}",**stats))
            hr,ur,hf,uf=[series(s,a) for s,a in [("hybrid","rar_d"),("uniform","rar_d"),("hybrid","fixed"),("uniform","fixed")]]
            stats={"status":"pending_ten_complete_pairs"}
            if all(v is not None and np.all(v>0) for v in [hr,ur,hf,uf]):
                stats=paired_statistics(np.log(hr/ur),np.log(hf/uf))
                # A ratio of log-errors has no useful multiplicative meaning.
                # The paired difference is the log ratio-of-ratios interaction.
                for field in ("median_ratio","ratio_ci_low","ratio_ci_high"):
                    stats.pop(field,None)
            family.append(dict(benchmark=bench,parameter=param,contrast="log-error hybrid-vs-uniform sampling interaction",**stats))
            adjusted=holm([r.get("p_two_sided",1.) for r in family])
            for r,p in zip(family,adjusted):
                if "p_two_sided" in r:r["p_holm_five_contrasts"]=p
            comparisons.extend(family)
    out=args.root/"reports"/args.suite;out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"runs.csv",rows);write_csv(out/"summaries.csv",summaries)
    if comparisons:write_csv(out/"contrasts.csv",comparisons)
    counts={s:sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})}
    (out/"STATUS.md").write_text(f"# {args.suite} revision status\n\nSource SHA256: {manifest['source_sha256']}\n\n{json.dumps(counts)}\n\nIncomplete groups are descriptive only. Confirmatory contrasts require ten complete paired runs; failures are not deleted. The five-contrast family is the four schedule-within-sampling contrasts plus the hybrid-by-sampling log-error interaction. Smoke runs never enter a research suite. Refer to manifests for exact protocol.\n",encoding="utf-8")
    print(json.dumps(counts))

if __name__=="__main__":main()
