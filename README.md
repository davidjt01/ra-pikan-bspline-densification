# Residual-adaptive PIKAN

| Directory | Contents |
| --- | --- |
| [`src/`](src) | RA-PIKAN, B-spline and Chebyshev layers, baselines, differential equations, and metrics |
| [`experiments/`](experiments) | Controlled and benchmark training runners, plus the frozen [direct-spline study](experiments/direct_spline) |
| [`results/`](results) | Saved [controlled](results/controlled), [follow-up](results/followup), [benchmark](results/benchmarks), [Allen–Cahn](results/allen_cahn), and [direct-spline](results/direct_spline) results, with [manuscript tables](results/tables) |
| [`reproduce/`](reproduce) | Scripts for verifying the data and regenerating tables and figures |
| [`tests/`](tests) | Scientific invariants and checkpoint checks for the controlled training runner |

## Getting started

Use Python 3.12 or 3.13 in a virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce/verify_release.py
```

The verifier checks the distributed files and study populations and reconstructs the paired direct-spline ratios from the reported endpoint errors. See [Reproducing the results](reproduce/README.md) for commands that regenerate tables and figures from the saved results.

## Running experiments

The smoke suite runs 17 small CPU fits. Its reduced budgets are intended for software verification.

```sh
python experiments/run_revision.py --suite smoke --threads 1 --output reproduced/smoke
python tests/test_revision.py
```

To generate the 220-job controlled-core configuration manifest:

```sh
python experiments/run_revision.py --suite core --output reproduced/core
```

The other controlled suites are `extended`, `budget`, `hard`, `optimizer`, `gate` and `sensitivity`. Training in one of these full suites requires `--execute`. The separate historical runners are `run_allen_cahn.py`, `run_burgers.py`, `run_advection_diffusion.py` and `run_duffing.py` under [`experiments/`](experiments). Use `--help` to see their options. Their outputs go to `reproduced/benchmarks/`.

The direct tensor-product spline study has separate source snapshots and evaluation reports. The snapshots preserve the numerical workers and evaluation code. Production launchers used Windows process controls and the full research archive. The public verifier reconstructs the comparisons using the distributed endpoint tables.

## Coverage and provenance

The controlled core contains 220 intended fits, including one failed fit. The six follow-up suites contain 1,860 configuration entries, including one failed entry and reuse of identical configurations. The historical benchmark tables retain all 480 intended metric records. Exact historical source and checkpoint restoration is limited by what was archived.

The direct-spline reports cover B1, B2, L1 and L2 under fixed points and cell quadrature. They retain 316 unique configurations, all 1,300 reporting endpoints and 20 classical records, including the historical B1 numerical failure at 257 nodes. Comparisons at the common CPU ceiling use the selected state of each valid attempt. Four interrupted attempts consumed at least 1,521.296875 CPU seconds before their replacement attempts, with unknown exit tails. Neural schedule endpoints have their own realized compute. The reports preserve the dense controls, ablations, numerical adequacy checks and unsuccessful comparisons.

The release includes the 220 Allen–Cahn prediction archives used by the verification and plotting scripts. The full direct prediction fields and training checkpoints are available through the corresponding author on reasonable request.

[PROVENANCE.json](PROVENANCE.json) records the published paths, archive origins and SHA-256 checksums. The controlled training source and frozen numerical snapshots retain their archived bytes. The archived records retain their original path labels for provenance.

The release checks used Python 3.13.14, PyTorch 2.11.0 (CPU), NumPy 2.4.4, SciPy 1.17.1, Matplotlib 3.11.0 and pandas 3.0.3.

See [LICENSE](LICENSE) for the software licence.
