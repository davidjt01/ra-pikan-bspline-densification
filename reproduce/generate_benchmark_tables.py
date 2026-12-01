"""Generate manuscript tables only from audited historical numerical outputs."""
import argparse
import csv
from pathlib import Path

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"results/benchmarks/metrics"


def number(value):
    x=float(value)
    if x==0:return "0"
    if .001<=abs(x)<100:return f"{x:.3f}"
    a,b=f"{x:.2e}".split("e")
    return rf"{a}\times10^{{{int(b)}}}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    with (DATA/"paired_tests.csv").open() as f:rows=list(csv.DictReader(f))
    lines=[r"\begin{table}[pos=htbp]",r"\centering",
           r"\caption{Retrospective paired reanalysis of original RA-PIKAN versus original Uniform-ext PIKAN errors. Negative median differences and rank-biserial effects favour RA-PIKAN. Confidence intervals are paired percentile-bootstrap intervals (10,000 resamples), not simultaneous intervals. Holm correction covers RA-PIKAN versus five baselines separately within each setting. These are original-protocol results, not the new controlled ablation.}",
           r"\label{tab:revision_effects}",r"\small",r"\begin{tabular}{@{}lrrrrr@{}}",r"\toprule",
           r"Setting & Median difference & CI lower & CI upper & $r_{\mathrm{rb}}$ & $p_{\mathrm{Holm}}$ \\",r"\midrule"]
    labels={"allen_cahn":"Allen--Cahn", "burgers":"Burgers", "adv_diff":"Adv.--diff."}
    for r in rows:
        if r["method_b"]!="uniform_pikan" or r["status"]!="complete_finite_pairs":continue
        name=labels[r["benchmark"]]+" "+r["parameter"].replace("eps",r"$\varepsilon=").replace("nu",r"$\nu=").replace("Pe",r"$\mathrm{Pe}=")+"$"
        cells=[name]+["$"+number(r[k])+"$" for k in ["median_difference","difference_ci_low","difference_ci_high","rank_biserial_a_minus_b","p_holm"]]
        lines.append(" & ".join(cells)+r" \\")
    lines += [r"\bottomrule",r"\end{tabular}",r"\par\smallskip\footnotesize Duffing is not tested here because Uniform-ext PIKAN has a nonfinite outcome; no paired observation is silently removed.",r"\end{table}"]
    (output/"historical_effects.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
    with (DATA/"summaries.csv").open() as f:rows=list(csv.DictReader(f))
    names={"mlp_pinn":"MLP-PINN","rad_pinn":"RAR-D PINN","fixed_pikan":"Fixed ChebyPIKAN","fixed_bspline_pikan":"Fixed B-spline PIKAN","uniform_pikan":"Uniform-ext PIKAN","ra_pikan":r"\rapikan{}"}
    lines=[r"\begin{table}[pos=htbp]",r"\centering",r"\caption{Duffing outcome summaries without selective exclusion. Finite means retain the large finite error near 20. Failure-aware medians rank the nonfinite outcome after all finite errors; they do not assign it an arbitrary finite penalty. Quartiles refer only to finite outcomes.}",r"\label{tab:duffing_robust}",r"\begin{tabular}{@{}lrrrrr@{}}",r"\toprule",r"Method & Nonfinite / total & Finite median & Q1 & Q3 & Failure-aware median \\",r"\midrule"]
    for r in rows:
        if r["benchmark"]!="duffing":continue
        cells=[names[r["method"]],f"{r['n_failed']} / {r['n_total']}"]+["$"+number(r[k])+"$" for k in ["finite_median","finite_q25","finite_q75","failure_aware_median"]]
        lines.append(" & ".join(cells)+r" \\")
    lines += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
    (output/"duffing_robust.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
    records={(r["benchmark"],r["parameter"],r["method"]):r for r in rows}
    def cell(bench,param,method):
        r=records[bench,param,method]
        value=number(r["finite_mean"])+r"\pm"+number(r["finite_std"])
        best=min(float(records[bench,param,m]["finite_mean"]) for m in names)
        if float(r["finite_mean"])==best:value=r"\mathbf{"+value+"}"
        if r["n_failed"]!="0":value+=r"^{\dagger}"
        return "$"+value+"$"
    for suffix,settings,head,caption in [
        ("pde",[("burgers","nu0.01"),("burgers","nu0.005"),("burgers","nu0.001"),("allen_cahn","eps0.1"),("allen_cahn","eps0.05")],
         r"Method & Burgers .01 & Burgers .005 & Burgers .001 & AC .1 & AC .05",
         r"Original-protocol mean $\pm$ sample standard deviation of relative $L^2$ errors, ten seeds. Burgers column values denote viscosity $\nu$; Allen--Cahn (AC) values denote $\varepsilon$. Bold marks the lowest mean within a column. Other benchmarks appear in Table~\ref{tab:accuracy_other}."),
        ("other",[("adv_diff","Pe100.0"),("adv_diff","Pe500.0"),("duffing","")],
         r"Method & Advection Pe=100 & Advection Pe=500 & Duffing",
         r"Original-protocol mean $\pm$ sample standard deviation for advection--diffusion and Duffing. $\dagger$: nine finite outcomes, retaining the finite error near 20; the tenth outcome is nonfinite and is separately reported in Table~\ref{tab:duffing_robust}. All other cells use ten seeds. Advection uses the original incomplete boundary-loss protocol.")]:
        lines=[r"\begin{table}[pos=htbp]",r"\centering",r"\caption{"+caption+"}",r"\label{"+("tab:accuracy" if suffix=="pde" else "tab:accuracy_other")+"}",r"\small",r"\setlength{\tabcolsep}{3pt}",r"\begin{tabular}{@{}l"+"r"*len(settings)+r"@{}}",r"\toprule",head+r" \\",r"\midrule"]
        for method,name in names.items():lines.append(" & ".join([name]+[cell(b,p,method) for b,p in settings])+r" \\")
        lines += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
        (output/f"accuracy_{suffix}.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Generated historical effect and Duffing outcome tables")

if __name__=="__main__":main()
