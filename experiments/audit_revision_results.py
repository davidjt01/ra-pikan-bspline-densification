"""Reanalyse historical outputs without changing or silently filtering them."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.revision_metrics import failure_summary, paired_statistics, holm, error_metrics

SEEDS = [42,123,456,789,1234,2024,3141,4096,5678,6789]
METHODS = ["mlp_pinn","rad_pinn","fixed_pikan","fixed_bspline_pikan","uniform_pikan","ra_pikan"]
SETTINGS = [("allen_cahn", "eps"+str(p)) for p in [.1,.05]] + [("burgers", "nu"+str(p)) for p in [.01,.005,.001]] + [("adv_diff", "Pe"+str(p)) for p in [100.,500.]] + [("duffing", "")]


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader(); w.writerows(rows)


def main():
    generated = ROOT / "reproduced"
    benchmark_runs = generated / "benchmarks"
    out = generated / "benchmark_audit"
    out.mkdir(parents=True, exist_ok=True)
    rows, summaries, tests, predictions = [], [], [], []
    for bench, param in SETTINGS:
        paired = {}
        for method in METHODS:
            values = []
            for seed in SEEDS:
                name = f"{bench}_{method}" + (f"_{param}" if param else "") + f"_seed{seed}"
                path = benchmark_runs / (name + ".csv")
                if path.exists():
                    with path.open() as f:
                        data = list(csv.DictReader(f))[-1]
                    value = float(data["final_l2"])
                    status = "finite" if np.isfinite(value) else "nonfinite"
                else:
                    value, status = float("nan"), "missing"
                values.append(value)
                rows.append(dict(benchmark=bench,parameter=param,method=method,seed=seed,final_l2=value,status=status,source=str(path)))
                predfile = path.with_name(name + "_pred.npz")
                if predfile.exists():
                    with np.load(predfile) as z:
                        keys = list(z.files)
                        pk = next((k for k in ("pred","u_pred","prediction") if k in keys),None)
                        rk = next((k for k in ("ref","u_ref","reference","exact") if k in keys),None)
                        xk = next((k for k in ("pts","points","pts_test") if k in keys),None)
                        result = {"status": "unrecognised_archive_keys", "keys": ",".join(keys)}
                        if pk and rk:
                            result = error_metrics(z[pk], z[rk], z[xk] if xk else None, float(param[2:]) if bench == "adv_diff" else None)
                            if "relative_l2" in result:
                                result["metric_csv_relative_l2"]=value
                                result["matches_metric_csv"]=bool(np.isclose(result["relative_l2"],value,rtol=1e-4,atol=1e-7))
                        predictions.append(dict(benchmark=bench,parameter=param,method=method,seed=seed,**result))
            summary = failure_summary(values)
            summary["n_missing"] = sum(r["status"] == "missing" for r in rows[-len(SEEDS):])
            summaries.append(dict(benchmark=bench,parameter=param,method=method,**summary))
            paired[method] = values
        family = []
        for method in METHODS[:-1]:
            result = paired_statistics(paired["ra_pikan"], paired[method])
            family.append(dict(benchmark=bench,parameter=param,method_a="ra_pikan",method_b=method,**result))
        # Preserve the planned five-comparison family; an untestable comparison
        # contributes p=1 to correction but is never displayed as a performed test.
        adjusted = holm([r.get("p_two_sided",1.) for r in family])
        for row, p in zip(family,adjusted):
            if "p_two_sided" in row: row["p_holm"] = p
        tests.extend(family)
    for name,data in [("seed_results",rows),("summaries",summaries),("paired_tests",tests),("prediction_metrics",predictions)]:
        write_csv(out / (name+".csv"),data)
    (out / "README.md").write_text("# Historical result audit\n\nTen expected seeds per setting. All finite values retained, including large Duffing errors. Missing/nonfinite values are distinguished in seed_results.csv. Finite-only summaries are labelled; failure-aware medians rank failures last. Tests are two-sided, paired, Holm-adjusted over five comparisons per setting, with 10,000 paired percentile-bootstrap samples. These are retrospective reanalyses, not new training experiments. Prediction metrics cover only saved prediction archives and must not be presented as ten-seed estimates. Integral errors use tensor-grid trapezoidal weights; layer/bulk RMSE is explicitly sample-weighted.\n",encoding="utf-8")
    print(json.dumps({"output":str(out),"seed_rows":len(rows),"prediction_archives":len(predictions),"missing":sum(r["status"]=="missing" for r in rows),"nonfinite":sum(r["status"]=="nonfinite" for r in rows)}))

if __name__ == "__main__": main()
