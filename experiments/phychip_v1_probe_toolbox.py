"""Measurement-only toolbox exposed to generated PhyChip-v1 probes.

The toolbox assembles the frozen isolated DUT harness and returns raw ngspice
output.  It deliberately does not load, execute, or expose the official
checker, its verdict, or any formal-population artifact.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from experiments import phychip_v1_adapter as base_adapter
from experiments import phychip_v1_expanded_adapter as adapter


ALLOWED_TASK_IDS = frozenset(
    {
        "tier0-current-mirror-l2-v01",
        "tier0-cs-stage-l2-v01",
        "tier0-diff-pair-l2-v01",
    }
)


class MeasurementError(RuntimeError):
    """The isolated simulator could not produce a measurement transcript."""


def measure(
    task_id: str,
    candidate_path: str,
    *,
    ngspice: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """Run the frozen harness and return raw simulator facts, never a verdict."""
    if task_id not in ALLOWED_TASK_IDS:
        raise MeasurementError(f"task is outside the frozen analog scope: {task_id}")
    executable = ngspice or os.environ.get("PHYCHIP_NGSPICE") or "ngspice"
    path = Path(candidate_path)
    try:
        candidate = path.read_text(encoding="utf-8")
        deck = base_adapter.assemble_deck(adapter.TASKS[task_id], candidate)
    except Exception as exc:
        raise MeasurementError(f"candidate/deck error: {type(exc).__name__}: {exc}") from exc

    try:
        with tempfile.TemporaryDirectory(prefix="phychip_probe_measure_") as temporary:
            run_dir = Path(temporary)
            deck_path = run_dir / "deck.sp"
            deck_path.write_text(deck, encoding="utf-8")
            proc = subprocess.run(
                [executable, "-b", deck_path.name],
                cwd=run_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
    except subprocess.TimeoutExpired as exc:
        raise MeasurementError(f"ngspice timeout after {timeout}s") from exc
    except OSError as exc:
        raise MeasurementError(f"ngspice spawn error: {type(exc).__name__}: {exc}") from exc

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    return {
        "status": "ok" if proc.returncode == 0 else "simulator_error",
        "returncode": int(proc.returncode),
        "stdout": stdout,
        "stderr": stderr,
        "combined": stdout + "\n" + stderr,
        "task_id": task_id,
    }
