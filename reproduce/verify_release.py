"""Check the public files and reconstruct the paired direct-spline table from saved metrics."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONTROLLED_SOURCE = "01aad154a38098365a3e1b10a19cb59b3607aa55ed9c1c2df5e73dc58a531b17"


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_inputs():
    manifest = load_json(ROOT / "PROVENANCE.json")
    files = manifest["files"]
    require(len({entry["path"] for entry in files}) == len(files), "Repeated paths in provenance inventory")
    for entry in files:
        path = ROOT / entry["path"]
        require(path.is_file() and sha256(path) == entry["sha256"], f"Missing or changed input: {entry['path']}")

    digest = hashlib.sha256()
    for path in sorted((ROOT / "src").glob("*.py")) + [ROOT / "experiments/run_revision.py"]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    require(digest.hexdigest() == CONTROLLED_SOURCE, "Controlled experiment source digest differs")

    core = records(RESULTS / "controlled/reports/core/runs.csv")
    suites = ("budget", "hard", "extended", "optimizer", "gate", "sensitivity")
    followup = [
        row
        for suite in suites
        for row in records(RESULTS / "followup/reports" / suite / "runs.csv")
    ]
    historical = records(RESULTS / "benchmarks/metrics/seed_results.csv")
    for name, rows, expected, completed in (("Core", core, 220, 219), ("Follow-up", followup, 1860, 1859)):
        count = sum(row["status"] == "complete" for row in rows)
        require((len(rows), count) == (expected, completed), f"{name} record counts differ")
        print(f"{name}: {count}/{len(rows)} complete entries")
    require(len(historical) == 480, "Historical benchmark record count differs")
    print(f"Historical benchmark: {len(historical)} records")
    print(f"Copied inputs: {len(files)} verified")
    return {entry["path"]: entry for entry in files}


def direct_records(provenance):
    campaigns = {"outflow_full_20261021": (79, 325, 5), "remaining_recovery_20261023": (237, 975, 15)}
    all_rows = []
    for campaign, (fits, endpoints, classical_count) in campaigns.items():
        path = RESULTS / "direct_spline" / campaign
        manifest = load_json(path / "manifest.json")
        report = load_json(path / "evaluation_report.json")
        manifest_record = provenance[(path / "manifest.json").relative_to(ROOT).as_posix()]
        require(report["manifest_sha256"] == manifest_record["original_sha256"], f"{campaign}: manifest binding differs")
        rows = report["rows"]
        ids = {row["id"] for row in rows}
        require(len(ids) == fits and len(rows) == endpoints, f"{campaign}: endpoint population differs")
        keys = {(row["id"], row["budget_cpu_seconds"]) for row in rows}
        require(len(keys) == len(rows), f"{campaign}: duplicate endpoints")
        require(len(report["classical"]) == classical_count, f"{campaign}: classical count differs")
        retry_ids = {row["id"] for row in rows if row.get("infrastructure_retry")}
        require(retry_ids == set(manifest.get("retry_ids", [])), f"{campaign}: retry identities differ")
        if retry_ids:
            failures = [(row["case"], row["n"]) for row in report["classical"] if row["disposition"] == "failed"]
            require(failures == [("B1", 257)], "Historical classical failure differs")
            require(len(manifest["jobs"]) == 74 and len(manifest["reused_ids"]) == 163 and len(retry_ids) == 4,
                    "Original/recovery attempt counts differ")
            require(report["original_interrupted_cpu_lower_bound"] == 1521.296875, "Aborted CPU lower bound differs")

        for row in rows:
            budget = row["budget_cpu_seconds"]
            require(row["disposition"] == "complete", f"{campaign}: unexpected incomplete endpoint for {row['id']}")
            if isinstance(budget, (int, float)):
                selected = row["values"]["selected_cpu_seconds"]
                require(math.isfinite(selected) and 0 <= selected <= budget + 1e-9,
                        f"{campaign}: CPU floor violation for {row['id']}")
        print(f"{campaign}: {fits} fits, {endpoints} endpoints, {classical_count} classical records")
        all_rows.extend(rows)
    return all_rows


def paired_ratios(rows):
    print("\nCase Training  Median relative ratio  Median maximum ratio  Relative wins")
    published = {("B2", "cell"): (1.16357, 1.04317), ("B2", "fixed"): (0.88486, 0.95601),
                 ("L1", "cell"): (1.34807, 1.54738), ("L1", "fixed"): (0.79526, 1.02727)}
    for case in ("B1", "B2", "L1", "L2"):
        for sampling in ("cell", "fixed"):
            group = [
                row for row in rows
                if row["configuration"].get("case", "L1") == case
                and row["configuration"]["sampling"] == sampling
                and row["budget_cpu_seconds"] == 1000
            ]
            candidates = [row for row in group if row["configuration"]["model"] == "bounded_8x32_moving"]
            require(len(candidates) == 10, f"{case} {sampling}: missing candidate seeds")
            ratios = []
            for candidate in candidates:
                seed = candidate["configuration"]["collocation_seed"]
                controls = [
                    row for row in group
                    if row["configuration"]["collocation_seed"] == seed
                    and row["configuration"]["model"].startswith("dense_")
                ]
                require(len(controls) == len({row["configuration"]["model"] for row in controls}) == 5,
                        f"{case} {sampling}: missing or repeated dense controls for seed {seed}")
                best = min(controls, key=lambda row: row["values"]["relative_l2"])
                ratios.append((
                    candidate["values"]["relative_l2"] / best["values"]["relative_l2"],
                    candidate["values"]["max_absolute_error"] / best["values"]["max_absolute_error"],
                ))
            relative, maximum = (median(column) for column in zip(*ratios))
            wins = sum(value < 1 for value, _ in ratios)
            print(f"{case:4} {sampling:8} {relative:21.5f} {maximum:21.5f} {wins:5}/10")
            if (case, sampling) in published:
                require((round(relative, 5), round(maximum, 5)) == published[(case, sampling)],
                        f"{case} {sampling}: manuscript ratios differ")


if __name__ == "__main__":
    paired_ratios(direct_records(verify_inputs()))
