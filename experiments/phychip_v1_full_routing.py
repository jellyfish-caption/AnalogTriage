"""Full-routing primitives for the transistor-only PhyChip-v1 scope.

This module ports the frozen Basic MOS operating-region proxy to isolated DUT
subcircuits.  It intentionally keeps evaluator-owned supplies, stimuli, loads,
models, and analyses immutable: only resistor values and MOS widths that are
inside the candidate DUT are solver knobs, matching the candidate-controlled
subset of the original R/W/V solver.

The public entry point ``classify_failure`` preserves the full route states:
``already_correct`` / ``A`` / ``A_proxy_only`` / ``B`` / ``oracle_crash``.
Path-A acceptance by a transfer runner still requires a second independent
official-checker materialization pass.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SolverKnob:
    start: int
    end: int
    base: float
    kind: str
    name: str
    lower: float
    upper: float


@dataclass(frozen=True)
class MosDevice:
    name: str
    drain: str
    gate: str
    source: str
    bulk: str
    model: str


@dataclass
class FullRouteDecision:
    label: str
    task_id: str
    solved_candidate: str | None
    proxy_penalty: float | None
    proxy_regions: list[dict[str, Any]]
    first_official_result: dict[str, Any] | None
    solver: dict[str, Any] | None
    reason: str


SPICE_MULTIPLIERS = {
    "t": 1e12,
    "g": 1e9,
    "meg": 1e6,
    "k": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
}


def parse_spice_number(token: str) -> float | None:
    match = re.fullmatch(
        r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
        r"(meg|[tgkmunpf])?(?:[a-zA-Z]*)\s*",
        token,
        re.IGNORECASE,
    )
    if not match:
        return None
    value = float(match.group(1))
    suffix = (match.group(2) or "").lower()
    return value * SPICE_MULTIPLIERS.get(suffix, 1.0)


def candidate_knobs(candidate: str) -> list[SolverKnob]:
    """Return only original-full-routing R and MOS-W knobs inside the DUT."""
    knobs: list[SolverKnob] = []
    offset = 0
    for raw in candidate.splitlines(keepends=True):
        content = raw.rstrip("\r\n")
        stripped = content.strip()
        leading = len(content) - len(content.lstrip())
        if stripped and not stripped.startswith(("*", ".")):
            tokens = list(re.finditer(r"\S+", stripped))
            prefix = stripped[0].upper()
            if prefix == "R" and len(tokens) >= 4:
                token = tokens[3]
                value = parse_spice_number(token.group(0))
                if value is not None and value > 0:
                    knobs.append(
                        SolverKnob(
                            start=offset + leading + token.start(),
                            end=offset + leading + token.end(),
                            base=float(value),
                            kind="R",
                            name=tokens[0].group(0),
                            lower=1e2,
                            upper=1e7,
                        )
                    )
            elif prefix == "M" and len(tokens) >= 6:
                width = re.search(
                    r"(?i)(?<![A-Za-z0-9_])W\s*=\s*"
                    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
                    r"(?:meg|[tgkmunpf])?(?:[a-zA-Z]*))",
                    stripped,
                )
                if width:
                    value = parse_spice_number(width.group(1))
                    if value is not None and value > 0:
                        knobs.append(
                            SolverKnob(
                                start=offset + leading + width.start(1),
                                end=offset + leading + width.end(1),
                                base=float(value),
                                kind="W",
                                name=tokens[0].group(0),
                                lower=1e-6,
                                upper=5e-3,
                            )
                        )
        offset += len(raw)
    return sorted(knobs, key=lambda item: item.start)


def materialize(candidate: str, knobs: list[SolverKnob], vector: Any) -> str:
    replacements: list[tuple[int, int, str]] = []
    for knob, log_value in zip(knobs, vector):
        value = 10.0 ** float(log_value)
        replacements.append((knob.start, knob.end, f"{value:.10e}"))
    output = candidate
    for start, end, replacement in sorted(replacements, reverse=True):
        output = output[:start] + replacement + output[end:]
    return output if output.endswith("\n") else output + "\n"


def parse_mos(candidate: str) -> list[MosDevice]:
    devices: list[MosDevice] = []
    for raw in candidate.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith(("*", ".")):
            continue
        tokens = stripped.split()
        if stripped[0].upper() == "M" and len(tokens) >= 6:
            devices.append(
                MosDevice(
                    name=tokens[0],
                    drain=tokens[1],
                    gate=tokens[2],
                    source=tokens[3],
                    bulk=tokens[4],
                    model=tokens[5],
                )
            )
    return devices


def parse_models(harness: str) -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    for raw in harness.splitlines():
        stripped = raw.strip()
        if not stripped.lower().startswith(".model"):
            continue
        tokens = stripped.split()
        if len(tokens) < 3:
            continue
        model_type = "pmos" if re.search(r"(?i)\bpmos\b", stripped) else "nmos"
        threshold = re.search(
            r"(?i)\bVTO\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
            stripped,
        )
        models[tokens[1].lower()] = {
            "type": model_type,
            "vth": abs(float(threshold.group(1))) if threshold else 0.5,
        }
    return models


def parse_port_map(candidate: str, harness: str) -> dict[str, str]:
    header = next(
        line.strip().split()
        for line in candidate.splitlines()
        if line.strip().lower().startswith(".subckt")
    )
    ports = [item.lower() for item in header[2:]]
    instance_tokens: list[str] | None = None
    for raw in harness.splitlines():
        tokens = raw.strip().split()
        if tokens and tokens[0].lower() == "xdut" and tokens[-1].lower() == "dut":
            instance_tokens = tokens
            break
    if instance_tokens is None or len(instance_tokens[1:-1]) != len(ports):
        raise RuntimeError("cannot map DUT ports to frozen harness")
    return {
        port: node.lower()
        for port, node in zip(ports, instance_tokens[1:-1])
    }


def op_harness(harness: str) -> str:
    """Keep the frozen circuit environment but replace analyses with one OP."""
    lines: list[str] = []
    in_control = False
    for raw in harness.splitlines():
        stripped = raw.strip()
        lower = stripped.lower()
        if lower.startswith(".control"):
            in_control = True
            continue
        if lower.startswith(".endc"):
            in_control = False
            continue
        if in_control:
            continue
        if lower.startswith((".tran", ".ac", ".dc", ".measure", ".meas", ".end")):
            continue
        if stripped:
            lines.append(raw)
    lines.extend(
        [
            ".control",
            "set noaskquit",
            "op",
            "print all",
            "quit",
            ".endc",
            ".end",
        ]
    )
    return "\n".join(lines) + "\n"


def assemble_op_deck(contract: Any, candidate: str) -> str:
    # Candidate-policy validation remains owned by the frozen adapter.
    from experiments import phychip_v1_expanded_adapter as adapter

    adapter.validate_candidate(contract, candidate)
    return (
        f".title Full-routing OP proxy: {contract.task_id}\n"
        + candidate.rstrip()
        + "\n\n"
        + op_harness(contract.harness)
    )


_SCALAR = re.compile(
    r"^\s*([^\s=]+)\s*=\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$"
)


def parse_op_voltages(stdout: str) -> dict[str, float]:
    voltages = {"0": 0.0, "gnd": 0.0}
    for raw in stdout.splitlines():
        match = _SCALAR.match(raw)
        if not match:
            continue
        try:
            value = float(match.group(2))
        except ValueError:
            continue
        if math.isfinite(value):
            name = match.group(1).lower()
            if name.startswith("v(") and name.endswith(")"):
                name = name[2:-1]
            voltages[name] = value
    return voltages


def run_op(
    contract: Any,
    candidate: str,
    ngspice: str,
    timeout: int,
) -> tuple[dict[str, float] | None, dict[str, Any]]:
    try:
        deck = assemble_op_deck(contract, candidate)
    except Exception as exc:
        return None, {"status": "candidate_error", "detail": f"{type(exc).__name__}: {exc}"}
    with tempfile.TemporaryDirectory(prefix="phychip_fullroute_op_") as temporary:
        path = Path(temporary) / "op.sp"
        path.write_text(deck, encoding="utf-8", newline="\n")
        try:
            completed = subprocess.run(
                [ngspice, "-b", path.name],
                cwd=path.parent,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, {"status": "timeout"}
        except OSError as exc:
            return None, {"status": "spawn_error", "detail": f"{type(exc).__name__}: {exc}"}
    stdout = completed.stdout or ""
    if completed.returncode != 0:
        return None, {
            "status": "ngspice_error",
            "returncode": completed.returncode,
            "stderr_tail": (completed.stderr or "")[-2000:],
        }
    voltages = parse_op_voltages(stdout)
    return voltages, {
        "status": "ok",
        "returncode": completed.returncode,
        "voltage_count": len(voltages),
    }


def _node_voltage(
    node: str,
    voltages: dict[str, float],
    port_map: dict[str, str],
) -> float:
    key = node.lower()
    if key in {"0", "gnd"}:
        return 0.0
    external = port_map.get(key)
    candidates = [
        external,
        key,
        f"xdut.{key}",
        f"x_dut.{key}",
        f"v(xdut.{key})",
    ]
    for candidate in candidates:
        if candidate and candidate in voltages:
            return voltages[candidate]
    raise KeyError(node)


def region_details(
    candidate: str,
    contract: Any,
    voltages: dict[str, float] | None,
) -> tuple[float, list[dict[str, Any]]]:
    devices = parse_mos(candidate)
    if not devices:
        return 1e6, [{"region": "no_mos_devices"}]
    if not voltages:
        return 1e6, [
            {"name": device.name, "region": "simulation_missing"}
            for device in devices
        ]
    models = parse_models(contract.harness)
    port_map = parse_port_map(candidate, contract.harness)
    penalty = 0.0
    rows: list[dict[str, Any]] = []
    for device in devices:
        model = models.get(device.model.lower(), {"type": "nmos", "vth": 0.5})
        row: dict[str, Any] = {
            "name": device.name,
            "type": model["type"],
            "drain": device.drain,
            "gate": device.gate,
            "source": device.source,
        }
        try:
            vg = _node_voltage(device.gate, voltages, port_map)
            vs = _node_voltage(device.source, voltages, port_map)
            vd = _node_voltage(device.drain, voltages, port_map)
        except KeyError as exc:
            row["region"] = "node-missing"
            row["missing_node"] = str(exc.args[0])
            rows.append(row)
            penalty += 1e6
            continue
        vth = float(model["vth"])
        if model["type"] == "pmos":
            vgs, vds = vs - vg, vs - vd
        else:
            vgs, vds = vg - vs, vd - vs
        overdrive = vgs - vth
        if overdrive <= 0:
            region = "cutoff"
            violation = (vth - vgs) + 0.5
        elif vds < overdrive:
            region = "triode"
            violation = (overdrive - vds) + 0.05
        else:
            region = "sat"
            violation = 0.0
        penalty += violation
        row.update(
            {
                "region": region,
                "vgs": vgs,
                "vds": vds,
                "vth": vth,
                "overdrive": overdrive,
                "violation": violation,
            }
        )
        rows.append(row)
    return penalty, rows


@dataclass
class _RegionObjective:
    contract: Any
    candidate: str
    knobs: list[SolverKnob]
    ngspice: str
    timeout: int

    def __call__(self, vector: Any) -> float:
        proposed = materialize(self.candidate, self.knobs, vector)
        voltages, _ = run_op(self.contract, proposed, self.ngspice, self.timeout)
        penalty, _ = region_details(proposed, self.contract, voltages)
        return penalty


def solve_operating_point(
    *,
    contract: Any,
    candidate: str,
    ngspice: str,
    timeout: int = 20,
    budget: int = 400,
    seed: int = 0,
    workers: int = 1,
) -> dict[str, Any]:
    from scipy.optimize import differential_evolution

    knobs = candidate_knobs(candidate)
    if not knobs:
        voltages, run = run_op(contract, candidate, ngspice, timeout)
        penalty, regions = region_details(candidate, contract, voltages)
        return {
            "candidate": candidate,
            "penalty": penalty,
            "regions": regions,
            "knobs": [],
            "run": run,
            "budget": budget,
            "seed": seed,
            "workers": workers,
        }
    bounds = [(math.log10(knob.lower), math.log10(knob.upper)) for knob in knobs]
    objective = _RegionObjective(contract, candidate, knobs, ngspice, timeout)
    updating = "deferred" if workers != 1 else "immediate"
    result = differential_evolution(
        objective,
        bounds,
        maxiter=max(5, budget // (len(bounds) * 5 + 1)),
        popsize=14,
        seed=seed,
        tol=1e-7,
        polish=False,
        init="sobol",
        workers=workers,
        updating=updating,
    )
    solved = materialize(candidate, knobs, result.x)
    voltages, run = run_op(contract, solved, ngspice, timeout)
    penalty, regions = region_details(solved, contract, voltages)
    return {
        "candidate": solved,
        "penalty": penalty,
        "regions": regions,
        "knobs": [asdict(knob) for knob in knobs],
        "run": run,
        "budget": budget,
        "seed": seed,
        "workers": workers,
        "scipy_nfev": int(result.nfev),
        "scipy_nit": int(result.nit),
        "scipy_message": str(result.message),
    }


def classify_failure(
    *,
    task_id: str,
    row: dict[str, Any],
    candidate: str,
    tier0_result: dict[str, Any],
    ngspice: str,
    artifact_dir: Path | None = None,
    timeout: int = 180,
    solver_timeout: int = 20,
    budget: int = 400,
    seed: int = 0,
    workers: int | None = None,
) -> FullRouteDecision:
    from experiments import phychip_v1_expanded_adapter as adapter

    if tier0_result.get("verdict") == "PASS":
        return FullRouteDecision(
            label="already_correct",
            task_id=task_id,
            solved_candidate=candidate,
            proxy_penalty=0.0,
            proxy_regions=[],
            first_official_result=tier0_result,
            solver=None,
            reason="tier0_official_pass",
        )
    if tier0_result.get("verdict") == "ERROR":
        return FullRouteDecision(
            label="oracle_crash",
            task_id=task_id,
            solved_candidate=None,
            proxy_penalty=None,
            proxy_regions=[],
            first_official_result=tier0_result,
            solver=None,
            reason="tier0_official_error",
        )
    contract = adapter.TASKS[task_id]
    selected_workers = (
        int(os.environ.get("EXP10_SOLVE_WORKERS", "1"))
        if workers is None
        else workers
    )
    solver = solve_operating_point(
        contract=contract,
        candidate=candidate,
        ngspice=ngspice,
        timeout=solver_timeout,
        budget=budget,
        seed=seed,
        workers=selected_workers,
    )
    solved = str(solver["candidate"])
    first_dir = artifact_dir / "first_official_evaluation" if artifact_dir else None
    official = adapter.evaluate_candidate(
        contract, row, solved, ngspice, first_dir, timeout
    )
    if official.get("verdict") == "ERROR":
        label = "oracle_crash"
        reason = "post_solver_official_error"
    elif official.get("verdict") == "PASS":
        label = "A"
        reason = "post_solver_official_pass"
    elif float(solver["penalty"]) < 1e-3:
        label = "A_proxy_only"
        reason = "proxy_feasible_official_fail"
    else:
        label = "B"
        reason = "proxy_infeasible_official_fail"
    return FullRouteDecision(
        label=label,
        task_id=task_id,
        solved_candidate=solved,
        proxy_penalty=float(solver["penalty"]),
        proxy_regions=list(solver["regions"]),
        first_official_result=official,
        solver={key: value for key, value in solver.items() if key != "candidate"},
        reason=reason,
    )
