"""Frozen evaluation-only physical maps for the two exposed hard cases.

The freeze and report commands read metadata only. The controller must be
invoked separately to launch direct reconstruction; external states remain
blocked. No training or residual integration API is called.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path


INNER = Path(__file__).resolve().parents[1]
if str(INNER) not in sys.path:
    sys.path.insert(0, str(INNER))
OUTER = INNER.parent
PROTOCOL = OUTER / "paper_eswa/SAVED_STATE_PHYSICAL_MAP_PROTOCOL_20261005.md"
TEST_SOURCE = INNER / "tests/test_saved_state_physical_maps_20261005.py"
TEST_RECEIPT = INNER / "results/full_new_method/saved_state_physical_maps_20261005_test_receipt_v4.json"
PREFLIGHT_RECEIPT = INNER / "results/full_new_method/saved_state_physical_maps_20261005_preflight_v4.json"
PREFLIGHT_STDOUT = INNER / "results/full_new_method/saved_state_physical_maps_20261005_preflight_v4.stdout.txt"
PREFLIGHT_STDERR = INNER / "results/full_new_method/saved_state_physical_maps_20261005_preflight_v4.stderr.txt"
METADATA = INNER / "results/full_new_method/saved_metadata_diagnosis_20261005/summary.json"
MAIN = INNER / "results/full_new_method/bounded_rank_full_20260921"
EXTERNAL = INNER / "results/full_new_method/external_comparison_20260925/continuation_20260928_18f58c990ef21d35"
EXTERNAL_SUMMARY = EXTERNAL / "evaluation_summary_20260928/summary.json"
OUTPUT = INNER / "results/full_new_method/saved_state_physical_maps_20261005"
MANIFEST = OUTPUT / "manifest.json"
JOURNAL = OUTPUT / "journal.jsonl"
METRICS = ("relative_l2", "absolute_l2", "rmse", "mae", "max_absolute_error")
CASES = ("ac001_r5", "burg0001")
QUARTERS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))
AFFINITY = (0, 2, 4, 6)
TOL_ABS = 1e-10
TOL_REL = 1e-8


class IntegrityError(RuntimeError):
    pass


class MetricMismatch(IntegrityError):
    pass


class ResourceStop(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise IntegrityError(message)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_digest(path: Path) -> str | None:
    try:
        return digest(path)
    except OSError:
        return None


def canonical_hash(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def create_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def run_logged_child(command: list[str], *, cwd: Path, env: dict[str, str],
                     stdout_path: Path, stderr_path: Path) -> subprocess.CompletedProcess:
    """Open durable, create-once log files before spawning a child process."""
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("xb", buffering=0) as stdout_stream, stderr_path.open("xb", buffering=0) as stderr_stream:
        try:
            completed = subprocess.run(command, cwd=str(cwd), env=env, check=False,
                                       stdout=stdout_stream, stderr=stderr_stream)
        finally:
            stdout_stream.flush()
            stderr_stream.flush()
            os.fsync(stdout_stream.fileno())
            os.fsync(stderr_stream.fileno())
    return completed


def journal(event: dict) -> None:
    event = {"utc_unix": time.time(), **event}
    with JOURNAL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def journal_rows() -> list[dict]:
    if not JOURNAL.exists():
        return []
    return [json.loads(line) for line in JOURNAL.read_text(encoding="utf-8").splitlines() if line]


def begun_ids(events: list[dict]) -> set[str]:
    return {event["id"] for event in events if event.get("event") == "start"}


def state_transition(events: list[dict], run_id: str) -> str:
    relevant = [event for event in events if event.get("id") == run_id and event.get("event") in ("start", "finish")]
    if not relevant:
        return "pending"
    require(len(relevant) == 2 and relevant[0]["event"] == "start" and relevant[1]["event"] == "finish", f"Invalid state journal transition: {run_id}")
    return relevant[1]["outcome"]


def select_index(cpu_times, ceiling: float) -> int:
    # Pure sequence logic; numeric worker verifies the same rule against NPZ.
    values = [float(v) for v in cpu_times]
    require(bool(values), "No trajectory CPU states")
    require(all(math.isfinite(v) and v >= 0 for v in values), "Invalid CPU clock")
    require(all(a <= b for a, b in zip(values, values[1:])), "CPU clock is not monotone")
    eligible = [i for i, value in enumerate(values) if value <= ceiling]
    require(bool(eligible), "No CPU-eligible state")
    return eligible[-1]


def combine_prediction(base, correction):
    """Keep the exact-condition base in every direct prediction."""
    return base + correction


def physical_metrics(prediction, target, weights) -> dict:
    import numpy as np

    p, y, w = [np.asarray(v, dtype=np.float64).reshape(-1) for v in (prediction, target, weights)]
    require(p.shape == y.shape == w.shape and p.size > 0, "Metric vector shape mismatch")
    require(all(np.isfinite(a).all() for a in (p, y, w)), "Nonfinite physical inputs")
    require(bool((w >= 0).all()) and float(w.sum()) > 0, "Invalid physical weights")
    e = p - y
    volume = float(w.sum())
    absolute = math.sqrt(float(w @ (e * e)))
    target_norm = math.sqrt(float(w @ (y * y)))
    require(target_norm > 0, "Zero weighted reference norm")
    return {
        "relative_l2": absolute / target_norm,
        "absolute_l2": absolute,
        "rmse": absolute / math.sqrt(volume),
        "mae": float(w @ np.abs(e) / volume),
        "max_absolute_error": float(np.max(np.abs(e))),
    }


def check_saved_metrics(current: dict, saved: dict) -> None:
    for metric in METRICS:
        old = float(saved[metric])
        new = float(current[metric])
        if not math.isfinite(new) or abs(new - old) > TOL_ABS + TOL_REL * abs(old):
            raise MetricMismatch(f"{metric}: reconstructed={new} saved={old}")


def quarter_masks(points):
    import numpy as np

    t = np.asarray(points)[:, 0]
    return [
        (t >= low) & ((t < high) if index < 3 else (t <= high))
        for index, (low, high) in enumerate(QUARTERS)
    ]


def mask_summary(error, weights, mask, total_squared: float) -> dict:
    import numpy as np

    e = np.asarray(error)[mask]
    w = np.asarray(weights)[mask]
    volume = float(w.sum())
    squared = float(w @ (e * e))
    return {
        "nodes": int(mask.sum()),
        "weight": volume,
        "absolute_l2": math.sqrt(squared),
        "rmse": math.sqrt(squared / volume) if volume > 0 else None,
        "mae": float(w @ np.abs(e) / volume) if volume > 0 else None,
        "sampled_max_absolute_error": float(np.max(np.abs(e))) if e.size else None,
        "fraction_total_weighted_squared_error": squared / total_squared if total_squared > 0 else None,
    }


def masked_summaries(points, target, weights, error, case: str) -> dict:
    import numpy as np

    p, y, w, e = [np.asarray(v) for v in (points, target, weights, error)]
    require(case in CASES, "Unknown physical case")
    require(p.ndim == 2 and p.shape[1] == 2 and y.shape == w.shape == e.shape == (len(p),), "Mask vector shape mismatch")
    quarters = quarter_masks(p)
    require(bool(np.all(np.sum(np.stack(quarters), axis=0) == 1)), "Quarter masks do not partition")
    focus = (np.abs(y) <= 0.5) if case == "ac001_r5" else (np.abs(p[:, 1]) <= 0.05)
    complement = ~focus
    require(bool(np.all(focus ^ complement)), "Focus masks do not partition")
    total = float(w @ (e * e))
    names = ("interface", "outside_interface") if case == "ac001_r5" else ("central_strip", "outside_strip")
    return {
        "time": {
            f"q{i + 1}": mask_summary(e, w, mask, total)
            for i, mask in enumerate(quarters)
        },
        "regions": {
            name: {
                "all": mask_summary(e, w, mask, total),
                **{
                    f"q{i + 1}": mask_summary(e, w, mask & quarter, total)
                    for i, quarter in enumerate(quarters)
                },
            }
            for name, mask in zip(names, (focus, complement))
        },
    }


def knot_summary(breaks_history, selected: int, case: str) -> dict:
    import numpy as np

    selected_breaks = np.asarray(breaks_history[selected], dtype=np.float64)
    intervals = np.diff(selected_breaks)
    require(bool(np.isfinite(intervals).all()) and bool((intervals > 0).all()), "Invalid selected knots")
    through = np.diff(np.asarray(breaks_history[: selected + 1], dtype=np.float64), axis=1)
    require(bool(np.isfinite(through).all()) and bool((through > 0).all()), "Invalid knot history")
    interior_x = 2.0 * selected_breaks[1:-1] - 1.0
    in_strip = np.flatnonzero(np.abs(interior_x) <= 0.05) if case == "burg0001" else []
    return {
        "breaks_unit_interval": selected_breaks.tolist(),
        "intervals_unit_interval": intervals.tolist(),
        "minimum_interval_selected": float(intervals.min()),
        "maximum_interval_selected": float(intervals.max()),
        "maximum_over_minimum_selected": float(intervals.max() / intervals.min()),
        "minimum_interval_through_selected": float(through.min()),
        "maximum_interval_through_selected": float(through.max()),
        "burgers_strip_interior_knot_count": len(in_strip) if case == "burg0001" else None,
        "burgers_strip_interior_knot_positions_x": interior_x[in_strip].tolist() if case == "burg0001" else None,
    }


def direct_paths(row: dict) -> dict[str, Path]:
    d = MAIN / "runs" / row["run_id"]
    return {
        "configuration": d / "configuration.json",
        "result": d / "result.json",
        "fit_complete": d / "fit_complete.json",
        "progress": d / "progress.json",
        "trajectory": d / "trajectory.npz",
    }


def verify_direct_row(row: dict, main_manifest: dict) -> None:
    paths = direct_paths(row)
    hashes = row["raw_files"]
    for key, label in (
        ("configuration", "configuration_sha256"),
        ("result", "result_sha256"),
        ("fit_complete", "fit_complete_sha256"),
        ("progress", "progress_sha256"),
        ("trajectory", "trajectory_sha256"),
    ):
        require(digest(paths[key]) == hashes[label], f"Changed direct {key}: {row['run_id']}")
    result = read_json(paths["result"])
    configuration = read_json(paths["configuration"])
    fit_complete = read_json(paths["fit_complete"])
    require(configuration == row["config"], f"Configuration changed: {row['run_id']}")
    require(fit_complete["config"] == row["config"], f"Fit config changed: {row['run_id']}")
    require(fit_complete["trajectory_sha256"] == hashes["trajectory_sha256"], "Fit/trajectory binding changed")
    require(result["trajectory_sha256"] == hashes["trajectory_sha256"], "Result/trajectory binding changed")
    require(result["config"] == row["config"], f"Direct config changed: {row['run_id']}")
    require(result["source_sha256"] == main_manifest["source_sha256"], "Direct source binding changed")
    require(result["protocol_sha256"] == main_manifest["protocol_sha256"], "Direct protocol binding changed")
    require(
        result["budgets"]["1000"]["state_index"] == row["budgets"]["1000"]["state_index"],
        "Direct selected index changed",
    )


def verify_direct_state_index(row: dict) -> None:
    import numpy as np

    selected = row["budgets"]["1000"]
    with np.load(direct_paths(row)["trajectory"], allow_pickle=False) as archive:
        require(set(archive.files) == {
            "coefficients", "breaks", "temporal", "spatial",
            "cpu_seconds", "wall_seconds", "_history_json", "_stop",
        }, "Trajectory archive schema changed")
        times = archive["cpu_seconds"]
        index = select_index(times, 1000.0)
        require(index == selected["state_index"], "Frozen selected state index changed")
        require(float(times[index]) == selected["selected_cpu_seconds"], "Frozen selected CPU time changed")
        require(index < len(archive["coefficients"]) == len(archive["breaks"]), "Selected coefficient/break state absent")


def verify_references(main_manifest: dict) -> dict:
    import numpy as np

    expected = {
        "ac001_r5": "345be60854bac66f1a35a4ca3ac1ecbaa46b9611cbc783a44f10cc5d6986c32d",
        "burg0001": "383568881e40230bb52e746033bbd3b5aa0e8a6073b0cd27e4b996ae16de4b47",
    }
    inventory = {}
    for case in CASES:
        ref_dir = MAIN / "references" / case
        meta = ref_dir / "reference.json"
        archive = ref_dir / "reference.npz"
        record = read_json(meta)
        require(digest(archive) == expected[case] == record["sha256"], f"Reference changed: {case}")
        require(
            digest(meta) == main_manifest["references"][case]["reference.json"]["sha256"],
            f"Reference metadata changed: {case}",
        )
        with np.load(archive, allow_pickle=False) as reference:
            require(set(reference.files) == {"points", "target", "weights"}, "Reference archive schema changed")
            verify_grid(reference["points"], reference["target"], reference["weights"])
        inventory[case] = {
            "npz_path": str(archive.relative_to(INNER)),
            "npz_sha256": expected[case],
            "json_path": str(meta.relative_to(INNER)),
            "json_sha256": digest(meta),
        }
    return inventory


def frozen_environment(main_manifest: dict) -> dict:
    frozen = main_manifest["environment"]
    return {
        "python": frozen["python"],
        "executable": frozen["executable"],
        "numpy": frozen["numpy"],
        "scipy": frozen["scipy"],
        "platform": frozen["platform"],
        "logical_cpus": frozen["logical_cpus"],
        "thread_environment": {key: "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "affinity": list(AFFINITY),
    }


def verify_environment(expected: dict) -> None:
    verify_runtime_preflight(expected)
    for key, value in expected["thread_environment"].items():
        require(os.environ.get(key) == value, f"Wrong thread setting: {key}")


def verify_runtime_preflight(expected: dict) -> None:
    require(str(Path(sys.executable).resolve()).lower() == str(Path(expected["executable"]).resolve()).lower(), "Wrong direct Python executable")
    require(sys.version == expected["python"], "Wrong Python version")
    require(platform.platform() == expected["platform"], "Wrong platform")
    require(os.cpu_count() == expected["logical_cpus"], "Logical CPU count changed")
    import numpy
    import scipy
    import importlib
    require(numpy.__version__ == expected["numpy"], "Wrong NumPy")
    require(scipy.__version__ == expected["scipy"], "Wrong SciPy")
    adapter = importlib.import_module("experiments.run_bounded_rank_full")
    require(callable(adapter.problem_for), "Original direct adapter unavailable")
    snapshot = native_resource_snapshot()
    requested = sum(1 << cpu for cpu in AFFINITY)
    require(snapshot["system_affinity_mask"] & requested == requested, "Requested CPU affinity unavailable")
    require(snapshot["host_available_gib"] > 0, "Native host memory observation unavailable")


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in (
            "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
            "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual",
        )
    ]


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage",
        )
    ]


def _windows_handles():
    require(sys.platform == "win32", "Native resource policy requires Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    process_api = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
    kernel.GlobalMemoryStatusEx.restype = ctypes.c_int
    kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    kernel.GetProcessAffinityMask.restype = ctypes.c_int
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel.SetProcessAffinityMask.restype = ctypes.c_int
    process_api.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCountersEx), ctypes.c_ulong]
    process_api.GetProcessMemoryInfo.restype = ctypes.c_int
    return kernel, process_api, kernel.GetCurrentProcess()


def native_resource_snapshot() -> dict:
    kernel, process_api, handle = _windows_handles()
    host = _MemoryStatusEx()
    host.dwLength = ctypes.sizeof(host)
    if not kernel.GlobalMemoryStatusEx(ctypes.byref(host)):
        raise OSError(ctypes.get_last_error(), "GlobalMemoryStatusEx failed")
    process = _ProcessMemoryCountersEx()
    process.cb = ctypes.sizeof(process)
    if not process_api.GetProcessMemoryInfo(handle, ctypes.byref(process), process.cb):
        raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
    current_mask = ctypes.c_size_t()
    system_mask = ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(current_mask), ctypes.byref(system_mask)):
        raise OSError(ctypes.get_last_error(), "GetProcessAffinityMask failed")
    gib = float(1024**3)
    return {
        "process_rss_gib": process.WorkingSetSize / gib,
        "process_peak_gib": process.PeakWorkingSetSize / gib,
        "host_available_gib": host.ullAvailPhys / gib,
        "process_affinity_mask": current_mask.value,
        "system_affinity_mask": system_mask.value,
    }


def set_native_affinity(cpus=AFFINITY) -> dict:
    requested = sum(1 << cpu for cpu in cpus)
    before = native_resource_snapshot()
    require(before["system_affinity_mask"] & requested == requested, "Requested CPU affinity unavailable")
    kernel, _, handle = _windows_handles()
    if not kernel.SetProcessAffinityMask(handle, ctypes.c_size_t(requested)):
        raise OSError(ctypes.get_last_error(), "SetProcessAffinityMask failed")
    after = native_resource_snapshot()
    require(after["process_affinity_mask"] == requested, "Native affinity did not take effect")
    return after


def verify_source_files(main_manifest: dict) -> None:
    require(len(main_manifest["source_files"]) == 38, "Expected 38 original scientific source files")
    for name, expected in main_manifest["source_files"].items():
        require(digest(INNER / name) == expected, f"Changed original source: {name}")


def external_rows(summary: dict) -> list[dict]:
    rows = []
    for case in CASES:
        for final in summary["final_endpoints_by_case"][case]["individual_endpoints"]:
            job = final["job_id"]
            label = final["state_label"]
            if final["status"] == "missing":
                require(case == "burg0001" and job == "burg0001_s73002", "Unexpected missing final")
                rows.append({"id": f"{job}/{label}", "case": case, "kind": "external", "status": "missing_external_final"})
                continue
            require(final["status"] == "evaluated" and label == "update_100000", "Invalid external final")
            d = EXTERNAL / "evaluation_queue_20260928"
            manifest_path = d / "evaluation_manifests" / f"{job}_{label}" / "manifest.json"
            result_path = d / "results" / job / f"{label}.json"
            evaluation_manifest = read_json(manifest_path)
            result = read_json(result_path)
            manifest_self_hash = evaluation_manifest.pop("manifest_sha256")
            require(canonical_hash(evaluation_manifest) == manifest_self_hash, "External manifest self-hash changed")
            evaluation_manifest["manifest_sha256"] = manifest_self_hash
            result_self_hash = result.pop("result_sha256")
            require(canonical_hash(result) == result_self_hash == final["result_sha256"], "External result self-hash changed")
            result["result_sha256"] = result_self_hash
            require(evaluation_manifest["job_id"] == result["job_id"] == job, "External job binding changed")
            require(evaluation_manifest["case"] == result["case"] == case, "External case binding changed")
            require(evaluation_manifest["state_label"] == result["state_label"] == label, "External label binding changed")
            require(result["evaluation_manifest_sha256"] == evaluation_manifest["manifest_sha256"], "External result/manifest binding changed")
            require(digest(result_path) == summary["input_sha256"][str(result_path.resolve())], "External raw result changed")
            require(digest(manifest_path) == summary["input_sha256"][str(manifest_path.resolve())], "External raw manifest changed")
            state_dir = EXTERNAL / "runs" / job / "prediction_states" / label
            state_metadata = state_dir / "metadata.json"
            state_arrays = state_dir / "arrays.npz"
            require(digest(state_metadata) == evaluation_manifest["state_metadata_sha256"], "External state metadata changed")
            require(digest(state_arrays) == evaluation_manifest["state_arrays_sha256"], "External state archive changed")
            for source_name, source_hash in evaluation_manifest["source_sha256"].items():
                require(digest(INNER / source_name) == source_hash, f"Changed external source: {source_name}")
            rows.append({
                "id": f"{job}/{label}", "case": case, "kind": "external",
                "status": "blocked_by_windows_application_control",
                "job_id": job, "state_label": label,
                "evaluation_manifest_path": str(manifest_path.relative_to(INNER)),
                "evaluation_manifest_sha256": digest(manifest_path),
                "result_path": str(result_path.relative_to(INNER)),
                "result_sha256": digest(result_path),
                "state_metadata_path": str(state_metadata.relative_to(INNER)),
                "state_metadata_sha256": digest(state_metadata),
                "state_arrays_path": str(state_arrays.relative_to(INNER)),
                "state_arrays_sha256": digest(state_arrays),
                "environment": evaluation_manifest["environment"],
                "source_sha256": evaluation_manifest["source_sha256"],
            })
    require(len(rows) == 6, "Expected five external available and one missing")
    return rows


def verify_external_summary(summary: dict) -> None:
    self_hash = summary["report_sha256"]
    unbound = {key: value for key, value in summary.items() if key != "report_sha256"}
    require(canonical_hash(unbound) == self_hash == "52f447ceffe579aa2d2a23d52aaa3fdf5773ca3fe1219c6d252501f2c45c5a7d", "External summary canonical hash changed")
    require((summary["expected_states"], summary["evaluated_states"], summary["missing_states"]) == (132, 131, 1), "External summary counts changed")


def verify_population(rows: list[dict]) -> None:
    require(len(rows) == 96 and len({r["id"] for r in rows}) == 96, "Population incomplete/duplicated")
    for case in CASES:
        direct = [r for r in rows if r["case"] == case and r["kind"] == "direct"]
        require(len(direct) == 45, f"Direct denominator changed: {case}")
        groups = Counter((r["model"], r["sampling"]) for r in direct)
        require(sorted(groups.values()) == [1, 1, 1, 1, 1, 10, 10, 10, 10], f"Arm/control population changed: {case}")
        require(len({(r["model"], r["sampling"], r["seed"]) for r in direct}) == 45, "Duplicate direct start")
        external = [r for r in rows if r["case"] == case and r["kind"] == "external"]
        require(len(external) == 3, f"External denominator changed: {case}")
        require(Counter(r["status"] for r in external) == (
            {"blocked_by_windows_application_control": 3} if case == "ac001_r5" else
            {"blocked_by_windows_application_control": 2, "missing_external_final": 1}
        ), f"External outcome changed: {case}")


def verify_frozen_inputs(manifest: dict, *, verify_all_direct: bool = False) -> dict:
    require(digest(PROTOCOL) == manifest["protocol_sha256"], "Protocol changed")
    require(digest(Path(__file__)) == manifest["source_sha256"], "Map source changed")
    require(digest(TEST_SOURCE) == manifest["test_source_sha256"], "Map tests changed")
    require(digest(TEST_RECEIPT) == manifest["test_receipt_sha256"], "Test receipt changed")
    require(digest(PREFLIGHT_RECEIPT) == manifest["preflight_receipt_sha256"], "Standalone preflight receipt changed")
    require(digest(PREFLIGHT_STDOUT) == manifest["preflight_stdout_sha256"], "Standalone preflight stdout changed")
    require(digest(PREFLIGHT_STDERR) == manifest["preflight_stderr_sha256"], "Standalone preflight stderr changed")
    require(digest(METADATA) == manifest["metadata_sha256"], "Metadata diagnosis changed")
    require(digest(MAIN / "manifest.json") == manifest["main_manifest_sha256"], "Main manifest changed")
    require(digest(EXTERNAL_SUMMARY) == manifest["external_summary_sha256"], "External summary changed")
    verify_external_summary(read_json(EXTERNAL_SUMMARY))
    verify_population(manifest["rows"])
    for name, expected in manifest["frozen_snapshots"].items():
        require(digest(OUTPUT / "frozen_inputs" / name) == expected, f"Frozen snapshot changed: {name}")
    main_manifest = read_json(MAIN / "manifest.json")
    verify_source_files(main_manifest)
    references = verify_references(main_manifest)
    require(references == manifest["references"], "Frozen reference inventory changed")
    require(external_rows(read_json(EXTERNAL_SUMMARY)) == [r for r in manifest["rows"] if r["kind"] == "external"], "External inventory changed")
    if verify_all_direct:
        metadata = read_json(METADATA)
        for row in metadata["rows"]:
            verify_direct_row(row, main_manifest)
            verify_direct_state_index(row)
    return main_manifest


def freeze() -> None:
    require(not OUTPUT.exists(), f"Create-once output exists: {OUTPUT}")
    receipt = read_json(TEST_RECEIPT)
    require(receipt["passed"] and receipt["failures"] == 0 and receipt["errors"] == 0 and receipt["tests_run"] >= 8, "Focused tests have no passing receipt")
    require(receipt["source_sha256"] == digest(Path(__file__)), "Tested source differs")
    require(receipt["test_source_sha256"] == digest(TEST_SOURCE), "Test source differs")
    preflight = read_json(PREFLIGHT_RECEIPT)
    require(preflight["passed"] and preflight["returncode"] == 0, "Standalone preflight did not pass")
    require(preflight["source_sha256"] == digest(Path(__file__)), "Preflighted source differs")
    require(preflight["stdout_sha256"] == digest(PREFLIGHT_STDOUT), "Preflight stdout changed")
    require(preflight["stderr_sha256"] == digest(PREFLIGHT_STDERR), "Preflight stderr changed")
    require(not PREFLIGHT_STDERR.read_bytes(), "Standalone preflight emitted stderr")
    observed = json.loads(PREFLIGHT_STDOUT.read_text(encoding="utf-8"))
    require(observed["status"] == "standalone_preflight_ok" and observed["inner_on_sys_path"], "Cold-child preflight record invalid")
    metadata = read_json(METADATA)
    require(len(metadata["rows"]) == 90, "Expected all 90 direct rows")
    main_manifest = read_json(MAIN / "manifest.json")
    verify_runtime_preflight(frozen_environment(main_manifest))
    require(len(main_manifest["source_files"]) == 38, "Original source count differs")
    verify_source_files(main_manifest)
    references = verify_references(main_manifest)
    for row in metadata["rows"]:
        verify_direct_row(row, main_manifest)
        verify_direct_state_index(row)
    ext_summary = read_json(EXTERNAL_SUMMARY)
    verify_external_summary(ext_summary)
    external = external_rows(ext_summary)
    rows = [{
        "id": row["run_id"], "case": row["case"], "kind": "direct",
        "status": "pending", "state_index": row["budgets"]["1000"]["state_index"],
        "selected_cpu_seconds": row["budgets"]["1000"]["selected_cpu_seconds"],
        "model": row["model"], "sampling": row["sampling"], "seed": row["seed"],
        "raw_files": row["raw_files"],
    } for row in metadata["rows"]] + external
    verify_population(rows)
    value = {
        "schema": 1,
        "scope": "evaluation-only physical maps; no fitting or residual integration",
        "protocol_sha256": digest(PROTOCOL),
        "source_sha256": digest(Path(__file__)),
        "test_source_sha256": digest(TEST_SOURCE),
        "test_receipt_sha256": digest(TEST_RECEIPT),
        "preflight_receipt_sha256": digest(PREFLIGHT_RECEIPT),
        "preflight_stdout_sha256": digest(PREFLIGHT_STDOUT),
        "preflight_stderr_sha256": digest(PREFLIGHT_STDERR),
        "metadata_sha256": digest(METADATA),
        "main_manifest_sha256": digest(MAIN / "manifest.json"),
        "original_scientific_source_sha256": main_manifest["source_files"],
        "external_summary_sha256": digest(EXTERNAL_SUMMARY),
        "external_summary_canonical_sha256": ext_summary["report_sha256"],
        "frozen_snapshots": {path.name: digest(path) for path in (
            PROTOCOL, Path(__file__), TEST_SOURCE, TEST_RECEIPT,
            PREFLIGHT_RECEIPT, PREFLIGHT_STDOUT, PREFLIGHT_STDERR)},
        "references": references,
        "environment": frozen_environment(main_manifest),
        "policy": {
            "single_direct_worker": True,
            "affinity": list(AFFINITY),
            "min_host_available_gib_at_admission": 2.5,
            "stop_host_available_below_gib": 0.5,
            "process_peak_gib": 4.0,
            "process_cpu_seconds": 1200,
            "active_wall_seconds": 1200,
            "batch_size": 4096,
            "metric_abs_tolerance": TOL_ABS,
            "metric_relative_tolerance": TOL_REL,
        },
        "rows": rows,
        "correction": "Five external per-state result JSON files exist under evaluation_queue_20260928/results/<job>/update_100000.json; an earlier metadata report wrongly stated otherwise.",
    }
    OUTPUT.mkdir(parents=True, exist_ok=False)
    snapshots = OUTPUT / "frozen_inputs"
    snapshots.mkdir()
    for source in (PROTOCOL, Path(__file__), TEST_SOURCE, TEST_RECEIPT,
                   PREFLIGHT_RECEIPT, PREFLIGHT_STDOUT, PREFLIGHT_STDERR):
        target = snapshots / source.name
        with target.open("xb") as stream:
            with source.open("rb") as original:
                shutil.copyfileobj(original, stream)
        require(digest(target) == digest(source), "Frozen snapshot copy failed")
    create_json(MANIFEST, value)
    create_json(OUTPUT / "correction.json", {"note": value["correction"], "external_result_count": 5})
    JOURNAL.open("x", encoding="utf-8").close()
    print(f"Frozen {len(rows)} intended rows; direct work remains unlaunched.")


def focused_test() -> None:
    import importlib.util
    import unittest

    require(not TEST_RECEIPT.exists(), "Create-once test receipt already exists")
    spec = importlib.util.spec_from_file_location("physical_map_focused_tests", TEST_SOURCE)
    require(spec is not None and spec.loader is not None, "Focused test module unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful(), "Focused synthetic tests failed")
    receipt = {
        "schema": 1, "passed": True, "tests_run": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors),
        "source_sha256": digest(Path(__file__)), "test_source_sha256": digest(TEST_SOURCE),
        "protocol_sha256": digest(PROTOCOL), "python": sys.version,
        "executable": str(Path(sys.executable).resolve()), "utc_unix": time.time(),
    }
    create_json(TEST_RECEIPT, receipt)


def standalone_preflight() -> None:
    """Cold-child import/resource check; no saved state or reference is loaded."""
    main_manifest = read_json(MAIN / "manifest.json")
    expected = frozen_environment(main_manifest)
    verify_environment(expected)
    snapshot = native_resource_snapshot()
    print(json.dumps({
        "status": "standalone_preflight_ok", "executable": str(Path(sys.executable).resolve()),
        "inner_on_sys_path": str(INNER) in sys.path,
        "original_adapter_imported": True,
        "host_available_gib": snapshot["host_available_gib"],
        "process_peak_gib": snapshot["process_peak_gib"],
        "process_affinity_mask": snapshot["process_affinity_mask"],
        "system_affinity_mask": snapshot["system_affinity_mask"],
    }, sort_keys=True))


def record_standalone_preflight() -> None:
    """Test the same cold script entry path as a worker, without a worker."""
    require(not any(path.exists() for path in (PREFLIGHT_RECEIPT, PREFLIGHT_STDOUT, PREFLIGHT_STDERR)),
            "Create-once standalone preflight already exists")
    expected = frozen_environment(read_json(MAIN / "manifest.json"))
    env = os.environ.copy()
    env.update(expected["thread_environment"])
    command = [expected["executable"], str(Path(__file__).resolve()), "preflight"]
    completed = run_logged_child(command, cwd=INNER, env=env,
                                 stdout_path=PREFLIGHT_STDOUT, stderr_path=PREFLIGHT_STDERR)
    output = PREFLIGHT_STDOUT.read_text(encoding="utf-8")
    record = json.loads(output) if completed.returncode == 0 else {}
    passed = (completed.returncode == 0 and record.get("status") == "standalone_preflight_ok"
              and record.get("inner_on_sys_path") is True and not PREFLIGHT_STDERR.read_bytes())
    receipt = {
        "schema": 1, "passed": passed, "returncode": completed.returncode,
        "source_sha256": digest(Path(__file__)),
        "stdout_sha256": digest(PREFLIGHT_STDOUT), "stderr_sha256": digest(PREFLIGHT_STDERR),
        "stdout_path": str(PREFLIGHT_STDOUT.relative_to(INNER)),
        "stderr_path": str(PREFLIGHT_STDERR.relative_to(INNER)),
        "expected_executable": expected["executable"],
        "thread_environment": expected["thread_environment"],
        "observed": record,
    }
    create_json(PREFLIGHT_RECEIPT, receipt)
    require(passed, "Standalone cold-child preflight failed; receipt preserved")


def runtime_check(start_cpu: float, start_wall: float) -> dict:
    observed = native_resource_snapshot()
    memory = observed["process_rss_gib"]
    peak = observed["process_peak_gib"]
    available = observed["host_available_gib"]
    costs = {
        "process_cpu_seconds": time.process_time() - start_cpu,
        "active_wall_seconds": time.perf_counter() - start_wall,
        "process_rss_gib": memory,
        "process_peak_gib": peak,
        "host_available_gib": available,
    }
    if costs["process_cpu_seconds"] > 1200:
        raise ResourceStop(f"Process CPU ceiling: {costs}")
    if costs["active_wall_seconds"] > 1200:
        raise ResourceStop(f"Active wall ceiling: {costs}")
    if peak > 4.0:
        raise ResourceStop(f"Process memory ceiling: {costs}")
    if available < 0.5:
        raise ResourceStop(f"Host memory floor: {costs}")
    return costs


def failure_observation(start_cpu: float, start_wall: float) -> dict:
    costs = {
        "process_cpu_seconds": time.process_time() - start_cpu,
        "active_wall_seconds": time.perf_counter() - start_wall,
    }
    try:
        costs.update(native_resource_snapshot())
    except Exception as exc:
        costs["memory_observation_error"] = f"{type(exc).__name__}: {exc}"
    return costs


def failure_receipt_payload(row: dict, *, outcome: str, detail: str | None,
                            failure_trace: str | None, costs: dict) -> dict:
    """Build a durable receipt from a manifest row, which has id (not run_id)."""
    run_id = row["id"]
    return {
        "id": run_id, "outcome": outcome, "detail": detail, "costs": costs,
        "traceback": failure_trace,
        "manifest_sha256": safe_digest(MANIFEST),
        "source_sha256_observed": safe_digest(Path(__file__)),
        "protocol_sha256_observed": safe_digest(PROTOCOL),
        "trajectory_sha256_observed": safe_digest(direct_paths({"run_id": run_id})["trajectory"]),
    }


def verify_grid(points, target, weights):
    import numpy as np

    require(points.shape == (101 * 1025, 2) and points.dtype == np.float64, "Reference point schema")
    require(target.shape == weights.shape == (101 * 1025,), "Reference value schema")
    require(target.dtype == weights.dtype == np.float64, "Reference dtype")
    t = np.linspace(0.0, 1.0, 101)
    x = np.linspace(-1.0, 1.0, 1025)
    tt, xx = np.meshgrid(t, x, indexing="ij")
    expected_points = np.column_stack((tt.ravel(), xx.ravel()))
    wt = np.r_[0.5, np.ones(99), 0.5] / 100
    wx = np.r_[0.5, np.ones(1023), 0.5] * (2 / 1024)
    require(bool(np.array_equal(points, expected_points)), "Reference grid changed")
    require(bool(np.array_equal(weights, np.outer(wt, wx).ravel())), "Reference weights changed")
    require(bool(np.isfinite(target).all()), "Nonfinite reference target")


def direct_worker(run_id: str) -> None:
    manifest = read_json(MANIFEST)
    row = next((r for r in manifest["rows"] if r["id"] == run_id and r["kind"] == "direct"), None)
    require(row is not None, "Unknown direct run")
    lock = OUTPUT / "RUNNING.lock"
    require(os.environ.get("PHYSICAL_MAP_CONTROLLER_TOKEN") and
            read_json(lock)["token"] == os.environ["PHYSICAL_MAP_CONTROLLER_TOKEN"],
            "Worker requires the exclusive controller")
    events = journal_rows()
    require(run_id not in begun_ids(events), "Started state requires a recovery decision")
    start_cpu = time.process_time()
    start_wall = time.perf_counter()
    journal({"event": "start", "id": run_id, "pid": os.getpid(), "source_sha256": manifest["source_sha256"]})
    outcome = "infrastructure_failure"
    detail = None
    failure_trace = None
    last_costs = None
    try:
        main_manifest = verify_frozen_inputs(manifest)
        verify_environment(manifest["environment"])
        import numpy as np
        set_native_affinity()
        require(native_resource_snapshot()["host_available_gib"] >= 2.5, "Admission host memory below 2.5 GiB")
        costs = runtime_check(start_cpu, start_wall)
        last_costs = costs
        journal({"event": "setup_verified", "id": run_id, "costs": costs})
        metadata = read_json(METADATA)
        original = next(r for r in metadata["rows"] if r["run_id"] == run_id)
        verify_direct_row(original, main_manifest)
        from experiments.run_bounded_rank_full import problem_for

        problem = problem_for(original["config"])
        source_paths = direct_paths(original)
        selected = original["budgets"]["1000"]
        with np.load(source_paths["trajectory"], allow_pickle=False) as trajectory:
            require(set(trajectory.files) == {
                "coefficients", "breaks", "temporal", "spatial",
                "cpu_seconds", "wall_seconds", "_history_json", "_stop",
            }, "Trajectory archive schema changed")
            times = trajectory["cpu_seconds"]
            index = select_index(times, 1000.0)
            require(index == selected["state_index"], "Selected state index mismatch")
            require(float(times[index]) == selected["selected_cpu_seconds"], "Selected CPU mismatch")
            coefficients = trajectory["coefficients"][index]
            breaks = trajectory["breaks"][index]
            knots = knot_summary(trajectory["breaks"], index, original["case"])
        reference_path = INNER / manifest["references"][original["case"]]["npz_path"]
        with np.load(reference_path, allow_pickle=False) as reference:
            require(set(reference.files) == {"points", "target", "weights"}, "Reference archive schema changed")
            points, target, weights = [reference[name].copy() for name in ("points", "target", "weights")]
        verify_grid(points, target, weights)
        prediction = np.empty(target.shape, dtype=np.float64)
        for start in range(0, len(points), 4096):
            runtime_check(start_cpu, start_wall)
            stop = min(start + 4096, len(points))
            part = points[start:stop]
            prediction[start:stop] = combine_prediction(
                problem.base(part)[0], problem.field(part, breaks, coefficients)[0]
            )
            last_costs = runtime_check(start_cpu, start_wall)
            journal({
                "event": "batch", "id": run_id, "points_completed": stop,
                "costs": last_costs,
            })
        require(bool(np.isfinite(prediction).all()), "Nonfinite prediction")
        metrics = physical_metrics(prediction, target, weights)
        check_saved_metrics(metrics, selected)
        signed_error = prediction - target
        masks = masked_summaries(points, target, weights, signed_error, original["case"])
        verify_direct_row(original, main_manifest)
        verify_frozen_inputs(manifest)
        require(digest(reference_path) == manifest["references"][original["case"]]["npz_sha256"], "Reference changed after evaluation")
        require(digest(Path(__file__)) == manifest["source_sha256"], "Map source changed after evaluation")
        costs = runtime_check(start_cpu, start_wall)
        last_costs = costs
        output_dir = OUTPUT / "states" / run_id
        output_dir.mkdir(parents=True, exist_ok=False)
        temp = output_dir / "arrays.tmp.npz"
        np.savez_compressed(temp, prediction=prediction, signed_error=signed_error)
        last_costs = runtime_check(start_cpu, start_wall)
        arrays_path = output_dir / "arrays.npz"
        temp.replace(arrays_path)
        result = {
            "id": run_id, "case": original["case"], "model": original["model"],
            "manifest_sha256": digest(MANIFEST), "source_sha256": manifest["source_sha256"],
            "sampling": original["sampling"], "seed": original["seed"],
            "state_index": index, "selected_cpu_seconds": float(times[index]),
            "global_metrics": metrics, "masks": masks, "knots": knots,
            "rank_and_stop_metadata": {
                "fit": original["fit"], "history": original["history"],
                "effective_rank_at_fit_end": original["effective_rank_at_fit_end"],
            },
            "arrays_sha256": digest(arrays_path),
            "source_trajectory_sha256": original["raw_files"]["trajectory_sha256"],
            "source_reference_sha256": manifest["references"][original["case"]]["npz_sha256"],
            "costs": last_costs,
        }
        create_json(output_dir / "result.json", result)
        last_costs = runtime_check(start_cpu, start_wall)
        journal({"event": "finish", "id": run_id, "outcome": "complete", "result_sha256": digest(output_dir / "result.json"), "arrays_sha256": result["arrays_sha256"], "manifest_sha256": result["manifest_sha256"], "costs": last_costs})
        return
    except MetricMismatch as exc:
        outcome, detail = "metric_mismatch", str(exc)
        failure_trace = traceback.format_exc()
    except IntegrityError as exc:
        outcome, detail = "integrity_failure", str(exc)
        failure_trace = traceback.format_exc()
    except ResourceStop as exc:
        outcome, detail = "resource_stop", str(exc)
        failure_trace = traceback.format_exc()
    except BaseException as exc:
        outcome, detail = "infrastructure_failure", f"{type(exc).__name__}: {exc}"
        failure_trace = traceback.format_exc()
    costs = failure_observation(start_cpu, start_wall)
    costs["last_successful_check"] = last_costs
    receipt = failure_receipt_payload(row, outcome=outcome, detail=detail,
                                      failure_trace=failure_trace, costs=costs)
    create_json(OUTPUT / "failures" / f"{run_id}.json", receipt)
    journal({"event": "finish", "id": run_id, "outcome": outcome, "costs": costs, "detail": detail})
    raise RuntimeError(f"{outcome}: {detail}")


def controller() -> None:
    manifest = read_json(MANIFEST)
    import secrets
    lock = OUTPUT / "RUNNING.lock"
    token = secrets.token_hex(32)
    create_json(lock, {"pid": os.getpid(), "token": token, "started_unix": time.time()})
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    try:
        _controller_locked(manifest, token)
    except BaseException as exc:
        receipt = {
            "outcome": "queue_stopped", "detail": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "controller_cpu_seconds": time.process_time() - start_cpu,
            "controller_wall_seconds": time.perf_counter() - start_wall,
        }
        failure_path = OUTPUT / "queue_failures" / f"{time.time_ns()}.json"
        create_json(failure_path, receipt)
        journal({"event": "queue_stop", "detail": receipt["detail"], "receipt_sha256": digest(failure_path)})
        raise
    finally:
        lock.unlink()


def _controller_locked(manifest: dict, token: str) -> None:
    verify_frozen_inputs(manifest, verify_all_direct=True)
    verify_runtime_preflight(manifest["environment"])

    python = manifest["environment"]["executable"]
    require(Path(python).exists(), "Frozen Python environment absent")
    for row in manifest["rows"]:
        if row["kind"] != "direct":
            continue
        run_id = row["id"]
        events = journal_rows()
        transition = state_transition(events, run_id)
        if transition != "pending":
            finishes = [e for e in events if e.get("event") == "finish" and e.get("id") == run_id]
            require(transition == "complete", f"Prior noncomplete state stops queue: {run_id}")
            result_path = OUTPUT / "states" / run_id / "result.json"
            saved = read_json(result_path)
            require(digest(result_path) == finishes[-1]["result_sha256"], "Completed result hash changed")
            require(digest(result_path.parent / "arrays.npz") == saved["arrays_sha256"], "Completed array hash changed")
            require(saved["arrays_sha256"] == finishes[-1]["arrays_sha256"], "Completion array binding changed")
            require(saved["manifest_sha256"] == finishes[-1]["manifest_sha256"] == digest(MANIFEST), "Completion manifest binding changed")
            require(saved["source_sha256"] == manifest["source_sha256"], "Completion source binding changed")
            continue
        require(native_resource_snapshot()["host_available_gib"] >= 2.5, "Admission host memory below 2.5 GiB")
        env = os.environ.copy()
        env.update(manifest["environment"]["thread_environment"])
        env["PHYSICAL_MAP_CONTROLLER_TOKEN"] = token
        stdout_path = OUTPUT / "worker_logs" / f"{run_id}.stdout.txt"
        stderr_path = OUTPUT / "worker_logs" / f"{run_id}.stderr.txt"
        completed = run_logged_child([python, str(Path(__file__).resolve()), "worker", run_id],
                                     cwd=INNER, env=env, stdout_path=stdout_path,
                                     stderr_path=stderr_path)
        journal({"event": "worker_io", "id": run_id, "returncode": completed.returncode,
                 "stdout_sha256": digest(stdout_path), "stderr_sha256": digest(stderr_path)})
        if completed.returncode != 0:
            events = journal_rows()
            finishes = [e for e in events if e.get("event") == "finish" and e.get("id") == run_id]
            if not finishes:
                if run_id not in begun_ids(events):
                    journal({"event": "start", "id": run_id, "origin": "controller_reconciliation", "source_sha256": manifest["source_sha256"]})
                    events = journal_rows()
                latest = [e for e in events if e.get("id") == run_id]
                receipt = {
                    "id": run_id, "outcome": "worker_exited_without_receipt",
                    "returncode": completed.returncode,
                    "stdout_path": str(stdout_path.relative_to(INNER)),
                    "stdout_sha256": digest(stdout_path),
                    "stderr_path": str(stderr_path.relative_to(INNER)),
                    "stderr_sha256": digest(stderr_path),
                    "last_observed_event": latest[-1] if latest else None,
                    "cost_note": "Last durable worker heartbeat is the observable lower bound; unflushed cost is unknown.",
                }
                create_json(OUTPUT / "failures" / f"{run_id}.json", receipt)
                journal({"event": "finish", "id": run_id, "outcome": receipt["outcome"], "detail": receipt["cost_note"]})
            raise RuntimeError(f"Direct worker stopped the queue: {run_id}")
    print("All direct rows reconciled; run report separately.")


def report() -> None:
    manifest = read_json(MANIFEST)
    verify_frozen_inputs(manifest, verify_all_direct=True)
    require(not (OUTPUT / "report.json").exists(), "Create-once report already exists")
    events = journal_rows()
    outcomes = []
    for row in manifest["rows"]:
        if row["kind"] == "external":
            outcomes.append({"id": row["id"], "case": row["case"], "kind": row["kind"], "outcome": row["status"]})
            continue
        outcome = state_transition(events, row["id"])
        require(outcome != "pending", f"Unreconciled direct row: {row['id']}")
        finishes = [e for e in events if e.get("event") == "finish" and e.get("id") == row["id"]]
        value = {"id": row["id"], "case": row["case"], "kind": "direct", "model": row["model"], "sampling": row["sampling"], "seed": row["seed"], "outcome": outcome}
        if outcome == "complete":
            path = OUTPUT / "states" / row["id"] / "result.json"
            require(digest(path) == finishes[0]["result_sha256"], "Completed result changed")
            item = read_json(path)
            require(digest(path.parent / "arrays.npz") == item["arrays_sha256"], "Completed arrays changed")
            require(item["arrays_sha256"] == finishes[0]["arrays_sha256"], "Completion array binding changed")
            require(item["manifest_sha256"] == finishes[0]["manifest_sha256"] == digest(MANIFEST), "Completion manifest binding changed")
            require(item["source_sha256"] == manifest["source_sha256"], "Completion source binding changed")
            value["result_path"] = str(path.relative_to(INNER))
            value["global_metrics"] = item["global_metrics"]
        else:
            failure_path = OUTPUT / "failures" / f"{row['id']}.json"
            require(failure_path.exists(), "Noncomplete row lacks failure receipt")
            value["failure_path"] = str(failure_path.relative_to(INNER))
        outcomes.append(value)
    require(len(outcomes) == 96, "Report denominator changed")
    counts = dict(sorted(Counter(row["outcome"] for row in outcomes).items()))
    groups = defaultdict(list)
    for row in outcomes:
        if row["kind"] == "direct":
            groups[(row["case"], row["model"], row["sampling"])].append(row)
    aggregates = []
    for (case, model, sampling), group in sorted(groups.items()):
        complete = [row for row in group if row["outcome"] == "complete"]
        entry = {"case": case, "model": model, "sampling": sampling, "intended": len(group), "complete": len(complete)}
        if len(complete) == len(group):
            import numpy as np
            entry["seed_metrics"] = {str(r["seed"]): r["global_metrics"] for r in complete}
            entry["metric_ranges"] = {
                key: {"min": min(r["global_metrics"][key] for r in complete),
                      "median": float(np.median([r["global_metrics"][key] for r in complete])),
                      "max": max(r["global_metrics"][key] for r in complete)}
                for key in METRICS
            }
            if len(group) == 10:
                maps = []
                for individual in complete:
                    with np.load(OUTPUT / "states" / individual["id"] / "arrays.npz", allow_pickle=False) as arrays:
                        maps.append(np.abs(arrays["signed_error"]))
                stack = np.stack(maps)
                sidecar = OUTPUT / "aggregate_maps" / f"{case}_{model}.npz"
                sidecar.parent.mkdir(parents=True, exist_ok=True)
                require(not sidecar.exists(), "Aggregate map already exists")
                np.savez_compressed(sidecar, median_absolute_error=np.median(stack, axis=0),
                                    minimum_absolute_error=np.min(stack, axis=0),
                                    maximum_absolute_error=np.max(stack, axis=0))
                entry["map_path"] = str(sidecar.relative_to(INNER))
                entry["map_sha256"] = digest(sidecar)
                entry["map_start_count"] = 10
        else:
            entry["map_status"] = "unavailable_incomplete_population"
        aggregates.append(entry)
    paired_differences = []
    for case in CASES:
        for sampling, movable, fixed in (
            ("cell", "bounded_rank_movable", "bounded_rank_fixed"),
            ("fixed", "bounded_rank_movable_fixed_points", "bounded_rank_fixed_fixed_points"),
        ):
            left = {r["seed"]: r for r in groups[(case, movable, sampling)]}
            right = {r["seed"]: r for r in groups[(case, fixed, sampling)]}
            require(len(left) == len(right) == 10 and left.keys() == right.keys(), "Same-start pairing changed")
            for seed in sorted(left):
                a, b = left[seed], right[seed]
                paired_differences.append({
                    "case": case, "sampling": sampling, "seed": seed,
                    "movable_id": a["id"], "fixed_id": b["id"],
                    "status": "complete" if a["outcome"] == b["outcome"] == "complete" else "unavailable_incomplete_pair",
                    "movable_minus_fixed": {
                        metric: a["global_metrics"][metric] - b["global_metrics"][metric]
                        for metric in METRICS
                    } if a["outcome"] == b["outcome"] == "complete" else None,
                })
    result = {
        "schema": 1,
        "scope": "descriptive exposed-state maps; no causal inference",
        "manifest_sha256": digest(MANIFEST),
        "journal_sha256": digest(JOURNAL),
        "counts": counts,
        "rows": outcomes,
        "aggregates": aggregates,
        "same_start_differences": paired_differences,
        "external_note": "Five available external finals remain blocked by Windows Application Control; hard Burgers seed 73002 final is missing.",
    }
    create_json(OUTPUT / "report.json", result)
    md = [
        "# Saved-state physical map report",
        "",
        "Descriptive exposed-state reconstruction. All 96 intended rows are reconciled.",
        "External prediction maps remain unevaluated while Windows Application Control blocks the pinned runtime.",
        "No prospective validation or causal mechanism is inferred.",
        "",
        "## Outcomes",
        "",
        *[f"- {key}: {count}" for key, count in counts.items()],
        "",
        "Individual metrics, failure receipts and complete-arm map archives are indexed in `report.json`.",
        "All ten starts are required before an arm map is reported. Direct controls remain single records.",
        "External hard Burgers has two available finals and one missing final; no complete three-start median is claimed.",
        "",
    ]
    with (OUTPUT / "REPORT.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("Created reconciled 96-row report.")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("test")
    sub.add_parser("preflight")
    sub.add_parser("record-preflight")
    sub.add_parser("freeze")
    sub.add_parser("controller")
    worker = sub.add_parser("worker")
    worker.add_argument("run_id")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "test":
        focused_test()
    elif args.command == "preflight":
        standalone_preflight()
    elif args.command == "record-preflight":
        record_standalone_preflight()
    elif args.command == "freeze":
        freeze()
    elif args.command == "controller":
        controller()
    elif args.command == "worker":
        direct_worker(args.run_id)
    else:
        report()


if __name__ == "__main__":
    main()
