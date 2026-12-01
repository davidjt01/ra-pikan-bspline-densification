# Reproducing the results

Run the following commands from the repository root after installing the dependencies. Generated outputs go to `reproduced/`.

## Tables and figures

```sh
python reproduce/verify_release.py
python reproduce/generate_controlled_tables.py --output reproduced/tables
python reproduce/generate_followup_tables.py --output reproduced/tables
python reproduce/generate_benchmark_tables.py --output reproduced/tables
python reproduce/plot_algorithm.py --output reproduced/figures
python reproduce/plot_budget_trajectories.py --output reproduced/figures
python reproduce/plot_controlled_cost.py --output reproduced/figures
python reproduce/plot_benchmark_context.py --output reproduced/benchmarks_context
python -c "from pathlib import Path; from experiments.make_figures_and_tables import plot_symbolic_summary; plot_symbolic_summary(Path('reproduced/figures'), source_dir=Path('results/benchmarks/diagnostics'))"
```

The direct-spline table is reconstructed by `verify_release.py` using the best of five dense controls for each paired seed. The same control supplies both error denominators. The [display tables](../results/tables/display) preserve the numbers and captions used in the manuscript.

## Allen–Cahn validation

```sh
python reproduce/verify_allen_cahn.py --output reproduced/allen_cahn/verification.json
python reproduce/plot_allen_cahn.py --output reproduced/allen_cahn/figures
python reproduce/check_allen_cahn_references.py --output reproduced/allen_cahn/references
```

The verifier checks the hashes and errors of 220 saved prediction archives, all sixteen sensitivity configurations, six reference arrays and sixty finer-reference endpoints. The figure scripts use those saved predictions. The reference script reconstructs the 256-, 513- and 1,025-node references with a 120-process-CPU-second ceiling. The measured archived reference evaluation took 0.296875 process CPU seconds, recorded separately from the prior research-cost lower bound.

[Allen–Cahn data and receipts](../results/allen_cahn) retain the archived names and checksums. [Frozen reference-analysis source](allen_cahn_source) preserves the exact scripts used for those receipts. Seed 42 is the first declared seed and supplies the physical-field illustration. Reference-resolution comparisons quantify numerical agreement.
