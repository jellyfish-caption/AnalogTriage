"""Bounded raw-transient payloads for the Complex Path-B retry workflow.

This module deliberately exposes uniformly sampled simulator traces without
checker thresholds, derived margins, peak counts, crossings, or diagnoses.
The exact numerical route still runs once, but a fresh bounded trace may be
generated for each failed retry candidate. Earlier traces remain in history and
are explicitly labeled by candidate attempt.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


DEFAULT_POINTS = 128
_SIMULATOR_CUT = "simulator = circuit.simulator()"


class RawTransientError(RuntimeError):
    """Raised when a raw transient trace cannot be produced safely."""


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _oscillator_capture_testbench(output_name: str) -> str:
    source = (
        Path("problem_check/Oscillator_margin.py")
        .read_text(encoding="utf-8")
        .replace("[FIGURE_PATH]", "_raw_unused")
        .replace("[BIAS_VOLTAGE]", "2.5")
    )
    marker = "from scipy.signal import find_peaks, firwin, lfilter"
    if marker not in source:
        raise RawTransientError("Oscillator capture marker changed")
    prefix = source.split(marker, 1)[0]
    return (
        prefix
        + "\nnp.savez("
        + repr(output_name)
        + ", time=np.asarray(time), vout=np.asarray(vout))\n"
    )


def _schmitt_capture_testbench(output_name: str) -> str:
    source = (
        Path("problem_check/Schmitt_margin.py")
        .read_text(encoding="utf-8")
        .replace("[FIGURE_PATH]", "_raw_unused")
    )
    marker = "# Find sections of rising and falling input"
    if marker not in source:
        raise RawTransientError("Schmitt capture marker changed")
    prefix = source.split(marker, 1)[0]
    return (
        prefix
        + "\nnp.savez("
        + repr(output_name)
        + ", time=np.asarray(time), vin=np.asarray(vin), "
        + "vout=np.asarray(vout))\n"
    )


def _uniform_indices(length: int, points: int) -> np.ndarray:
    length = int(length)
    points = int(points)
    if length <= 0:
        raise RawTransientError("empty transient trace")
    if points <= 1:
        raise ValueError("points must be greater than one")
    count = min(length, points)
    return np.unique(
        np.linspace(0, length - 1, num=count, dtype=np.int64)
    )


def downsample_trace(
    task_type: str,
    arrays: dict[str, np.ndarray],
    *,
    points: int = DEFAULT_POINTS,
) -> dict:
    """Uniformly sample raw arrays without deriving checker-aligned features."""
    required = (
        ("time", "vout")
        if task_type == "Oscillator"
        else ("time", "vin", "vout")
    )
    if task_type not in {"Oscillator", "Schmitt"}:
        raise RawTransientError(f"unsupported task type: {task_type}")
    normalized = {
        name: np.asarray(arrays[name], dtype=float).reshape(-1)
        for name in required
    }
    lengths = {name: len(values) for name, values in normalized.items()}
    if len(set(lengths.values())) != 1:
        raise RawTransientError(f"trace length mismatch: {lengths}")
    length = next(iter(lengths.values()))
    indices = _uniform_indices(length, points)
    sampled = {
        name: normalized[name][indices].tolist()
        for name in required
    }
    if not all(
        np.isfinite(np.asarray(values, dtype=float)).all()
        for values in sampled.values()
    ):
        raise RawTransientError("non-finite raw transient values")
    return {
        "schema_version": 1,
        "task_type": task_type,
        "sampling": "uniform_index",
        "original_sample_count": int(length),
        "transmitted_sample_count": int(len(indices)),
        "columns": list(required),
        "samples": [
            [sampled[name][row] for name in required]
            for row in range(len(indices))
        ],
    }


def _format_number(value: float) -> str:
    return f"{float(value):.7g}"


def build_prompt(trace: dict) -> str:
    columns = trace["columns"]
    rows = "\n".join(
        ",".join(_format_number(value) for value in row)
        for row in trace["samples"]
    )
    return (
        "The fixed numerical search did not find a verified passing resistor "
        "assignment within its finite budget. "
        f"Raw transient measurement for failed candidate attempt "
        f"{trace.get('route_id', 'unknown')}. Checker-derived scalar metrics "
        "and threshold diagnoses are intentionally withheld in this arm. "
        "Earlier traces in the conversation correspond to earlier candidate "
        "versions; use the attempt labels to keep them distinct.\n"
        "Below is the current candidate's raw simulator transient trace, "
        "uniformly downsampled "
        f"from {trace['original_sample_count']} to "
        f"{trace['transmitted_sample_count']} samples. Values are raw simulator "
        "outputs, not interpreted features.\n"
        f"CSV columns: {','.join(columns)}\n"
        f"{rows}\n"
        "Use the task specification, the circuit source already in the "
        "conversation, and this trace to make a concrete correction. Rewrite "
        "the complete code."
    )


def capture_raw_transient(
    task_type: str,
    circuit_source: str,
    rundir: str | os.PathLike[str],
    *,
    route_id: int | None,
    points: int = DEFAULT_POINTS,
) -> tuple[str, dict]:
    """Run one checker-aligned testbench only to export bounded raw arrays."""
    rundir_path = Path(rundir).resolve()
    rundir_path.mkdir(parents=True, exist_ok=True)
    suffix = "search" if route_id is None else str(route_id)
    script_name = f"_raw_transient_trial_{suffix}.py"
    npz_name = f"_raw_transient_trial_{suffix}.npz"
    artifact_path = rundir_path / f"exp10_raw_transient_{suffix}.json"
    script_path = rundir_path / script_name
    npz_path = rundir_path / npz_name
    if artifact_path.exists():
        raise FileExistsError(
            f"refusing to overwrite raw trace artifact: {artifact_path}"
        )

    if task_type == "Oscillator":
        testbench = _oscillator_capture_testbench(npz_name)
    elif task_type == "Schmitt":
        testbench = _schmitt_capture_testbench(npz_name)
    else:
        raise RawTransientError(f"unsupported task type: {task_type}")
    script_path.write_text(
        "import math\n" + circuit_source + "\n" + testbench,
        encoding="utf-8",
    )
    try:
        env = os.environ.copy()
        python_paths = [str(rundir_path), os.getcwd()]
        if env.get("PYTHONPATH"):
            python_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(python_paths)
        result = subprocess.run(
            [sys.executable, "-u", script_name],
            cwd=rundir_path,
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )
        if result.returncode != 0 or not npz_path.is_file():
            raise RawTransientError(
                f"capture rc={result.returncode}; "
                f"stdout_tail={result.stdout[-1000:]!r}; "
                f"stderr_tail={result.stderr[-1000:]!r}"
            )
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        trace = downsample_trace(task_type, arrays, points=points)
        trace.update(
            {
                "route_id": route_id,
                "artifact_path": artifact_path.as_posix(),
                "payload_contains_checker_metrics": False,
                "history_policy": (
                    "fresh_trace_per_failed_candidate_accumulated"
                ),
            }
        )
        _write_json_atomic(artifact_path, trace)
        return build_prompt(trace), trace
    finally:
        for path in (script_path, npz_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass


def capture_candidate_raw_transient(
    task_type: str,
    code_path: str | os.PathLike[str],
    rundir: str | os.PathLike[str],
    *,
    retry_id: int,
    points: int = DEFAULT_POINTS,
) -> tuple[str, dict]:
    """Capture a fresh trace from the current retry candidate without rerouting."""
    full_source = Path(code_path).read_text(encoding="utf-8")
    if _SIMULATOR_CUT not in full_source:
        raise RawTransientError("candidate has no simulator construction")
    circuit_source = (
        full_source.split(_SIMULATOR_CUT, 1)[0]
        + _SIMULATOR_CUT
        + "\n"
    )
    return capture_raw_transient(
        task_type,
        circuit_source,
        rundir,
        route_id=retry_id,
        points=points,
    )


def _self_test() -> None:
    time = np.linspace(0.0, 1.0, 1000)
    osc = downsample_trace(
        "Oscillator",
        {"time": time, "vout": np.sin(2 * np.pi * 5 * time)},
    )
    schmitt = downsample_trace(
        "Schmitt",
        {
            "time": time,
            "vin": np.sin(2 * np.pi * time),
            "vout": np.sign(np.sin(2 * np.pi * time)),
        },
    )
    assert osc["transmitted_sample_count"] == DEFAULT_POINTS
    assert schmitt["transmitted_sample_count"] == DEFAULT_POINTS
    assert "peaks=" not in build_prompt(osc)
    assert "hysteresis=" not in build_prompt(schmitt)
    print("RAW_TRANSIENT_SELF_TEST_OK")


if __name__ == "__main__":
    _self_test()
