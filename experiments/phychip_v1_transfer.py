"""Paired PhyChip-v1 transfer: AnalogPro versus routing+probe.

Both arms start from the exact same frozen 100 round-0 candidates.  A case may
use at most two LLM revisions, matching AnalogCoder-Pro's published allowance
of two additional revisions after the initial generation.  The AnalogPro arm
gets simulator measurements plus a multimodal diagnostic figure.  The
routing_probe arm gets the same base feedback and additionally runs a bounded
numeric parameter search: a checker PASS is materialized as Path A; an exact
budget miss becomes a Path-B routing/probe payload (never a claim that the
topology is mathematically infeasible).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments import phychip_v1_adapter as adapter
from experiments.phychip_v1_round0 import adapted_prompt, extract_candidate

DEFAULT_SOURCE = Path(
    "experiments/phychip_v1_runs/round0_n20_gpt-5.4-mini_99063/summary.json"
)
DEFAULT_QUALIFICATION = Path(
    "experiments/phychip_v1_runs/qualification_20260717_v2/summary.json"
)
TASK_IDS = list(adapter.TASKS)
ARMS = ("analogpro", "routing_probe")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def parse_measurements(text: str) -> dict[str, float]:
    pattern = re.compile(
        r"(?im)^\s*([a-z][a-z0-9_]*)\s*=\s*"
        r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
    )
    values: dict[str, float] = {}
    for name, raw in pattern.findall(text):
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value):
            values[name.lower()] = value
    return values


def hinge_lower(value: float, lower: float, scale: float) -> float:
    return max(0.0, (lower - value) / scale)


def hinge_upper(value: float, upper: float, scale: float) -> float:
    return max(0.0, (value - upper) / scale)


def window_loss(value: float, lower: float, upper: float) -> float:
    scale = max(abs(upper - lower), 1e-15)
    return hinge_lower(value, lower, scale) + hinge_upper(value, upper, scale)


def metric_loss(task_id: str, metrics: dict[str, float]) -> tuple[float, list[dict[str, Any]]]:
    """Continuous checker-aligned loss. Zero is necessary, not sufficient; PASS is official."""
    details: list[dict[str, Any]] = []

    def need(name: str) -> float | None:
        value = metrics.get(name)
        if value is None:
            details.append({"metric": name, "status": "missing", "violation": 25.0})
        return value

    def add(name: str, value: float, target: str, violation: float) -> None:
        details.append(
            {
                "metric": name,
                "value": value,
                "target": target,
                "violation": float(max(0.0, violation)),
            }
        )

    if task_id == "tier0-current-mirror-l2-v01":
        iout, rout = need("iout_p9"), need("rout")
        match, comp = need("match_err"), need("comp_err")
        if match is not None:
            add("match_err", match, "abs(x) < 0.01", max(0.0, abs(match) / 0.01 - 0.999999))
        if rout is not None:
            add("rout", rout, ">= 500000", hinge_lower(rout, 500e3, 500e3))
        if comp is not None:
            add("comp_err", comp, "abs(x) < 0.02", max(0.0, abs(comp) / 0.02 - 0.999999))
        if iout is not None:
            add("iout_p9", iout, "90e-6 < x < 110e-6", window_loss(iout, 90e-6, 110e-6))

    elif task_id == "tier0-cs-stage-l2-v01":
        g1, g2 = need("gdb_1k"), need("gdb_2meg")
        ivdd = need("ivdd_dc")
        v0, v250, vf = need("vout_init"), need("vout_at450"), need("vout_final")
        if g1 is not None:
            gain = 10.0 ** (g1 / 20.0)
            add("gain_1k_vv", gain, "9 <= x <= 11", window_loss(gain, 9.0, 11.0))
        if g1 is not None and g2 is not None:
            drop = g1 - g2
            add("drop_2mhz_db", drop, "<= 3", hinge_upper(drop, 3.0, 3.0))
        if ivdd is not None:
            power = 5.0 * abs(ivdd)
            add("power_w", power, "<= 0.003", hinge_upper(power, 0.003, 0.003))
        if v0 is not None and v250 is not None and vf is not None:
            step = abs(vf - v0)
            ratio = abs(v250 - vf) / max(step, 1e-12)
            add("settling_ratio_250ns", ratio, "<= 0.01 and nonzero step", hinge_upper(ratio, 0.01, 0.01) + (25.0 if step < 1e-6 else 0.0))

    elif task_id == "tier0-inv-amp-l2-v01":
        gain = need("gain_1k_lin")
        gdc, ghf = need("gain_dc_db"), need("gain_100k_db")
        vf, vmax, vmin = need("v_final"), need("v_max_settle"), need("v_min_settle")
        if gain is not None:
            add("gain_1k_lin", gain, "9.9 <= x <= 10.1", window_loss(gain, 9.9, 10.1))
        if gdc is not None and ghf is not None:
            drop = gdc - ghf
            add("drop_100khz_db", drop, "<= 3", hinge_upper(drop, 3.0, 3.0))
        if vf is not None:
            add("v_final", vf, "-1.01 <= x <= -0.99", window_loss(vf, -1.01, -0.99))
        if vf is not None and vmax is not None:
            err = abs(vmax - vf)
            add("max_settle_error", err, "<= 0.01", hinge_upper(err, 0.01, 0.01))
        if vf is not None and vmin is not None:
            err = abs(vmin - vf)
            add("min_settle_error", err, "<= 0.01", hinge_upper(err, 0.01, 0.01))

    elif task_id == "tier0-noninv-amp-l2-v01":
        gdc, ghf = need("gain_dc_db"), need("gain_1meg_db")
        vat, vf = need("v_at_1us"), need("v_final")
        if gdc is not None:
            gain = 10.0 ** (gdc / 20.0)
            add("gain_dc_vv", gain, "9.9 <= x <= 10.1", window_loss(gain, 9.9, 10.1))
        if gdc is not None and ghf is not None:
            drop = gdc - ghf
            add("drop_1mhz_db", drop, "<= 3", hinge_upper(drop, 3.0, 3.0))
        if vat is not None and vf is not None:
            ratio = abs(vat - vf) / max(abs(vf), 1e-12)
            add("settling_ratio_1p1us", ratio, "<= 0.01", hinge_upper(ratio, 0.01, 0.01))
        if vf is not None:
            add("v_final", vf, "0.99 <= x <= 1.01", window_loss(vf, 0.99, 1.01))

    elif task_id == "tier1-sallen-key-l3-v01":
        corner_losses: list[tuple[int, float]] = []
        for corner in range(1, 10):
            names = {name: f"{name}_c{corner}" for name in ("dcgain", "fcgain", "sbgain", "phfc")}
            vals = {name: metrics.get(full) for name, full in names.items()}
            if any(value is None for value in vals.values()):
                loss = 100.0
            else:
                phase = float(vals["phfc"])
                if -7.0 < phase < 7.0:
                    phase *= 180.0 / math.pi
                while phase > 180.0:
                    phase -= 360.0
                while phase < -180.0:
                    phase += 360.0
                loss = (
                    window_loss(float(vals["dcgain"]), 5.5, 6.5)
                    + window_loss(float(vals["fcgain"]), 2.0, 4.0)
                    + hinge_upper(float(vals["sbgain"]), -30.0, 10.0)
                    + window_loss(phase, -110.0, -70.0)
                )
            corner_losses.append((corner, loss))
            details.append(
                {
                    "metric": f"corner_{corner}",
                    "target": "dc/fc/stopband/phase all pass; at least 8 of 9",
                    "violation": loss,
                }
            )
        return sum(loss for _, loss in sorted(corner_losses, key=lambda item: item[1])[:8]), details
    else:
        raise KeyError(task_id)

    return sum(float(item["violation"]) for item in details), details


def compact_measurement_text(stdout: str, limit: int = 100) -> str:
    selected = []
    for line in stdout.splitlines():
        lowered = line.lower()
        if re.match(r"^\s*[a-z][a-z0-9_]*\s*=", line, re.I) or "error:" in lowered or "failed" in lowered:
            selected.append(line.strip())
    if not selected:
        selected = [line.strip() for line in stdout.splitlines()[-30:] if line.strip()]
    return "\n".join(selected[:limit])


def render_diagnostic_figure(
    task_id: str,
    result: dict[str, Any],
    stdout: str,
    output: Path,
) -> tuple[dict[str, float], float, list[dict[str, Any]]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = parse_measurements(stdout)
    loss, details = metric_loss(task_id, metrics)
    labels = [str(item["metric"]) for item in details]
    values = [min(float(item["violation"]), 25.0) for item in details]
    height = max(4.8, 2.8 + 0.24 * len(labels))
    fig, (ax, text_ax) = plt.subplots(
        1, 2, figsize=(13.5, height), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )
    y = list(range(len(labels)))
    ax.barh(y, values, color=["#2e8b57" if value == 0 else "#c84b31" for value in values])
    ax.set_yticks(y, labels=labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("normalized violation (0 satisfies this margin; clipped at 25)")
    ax.set_title(f"{task_id}\nofficial verdict={result.get('verdict')}  continuous loss={loss:.5g}")
    ax.grid(axis="x", alpha=0.25)
    text_ax.axis("off")
    report_lines = []
    for item in details:
        if "value" in item:
            report_lines.append(
                f"{item['metric']}: {item['value']:.7g} | target {item.get('target', '')}"
            )
        else:
            report_lines.append(
                f"{item['metric']}: {item.get('status', 'aggregate')} | target {item.get('target', '')}"
            )
    text_ax.text(
        0.0,
        1.0,
        "Checker-aligned measurements\n\n" + "\n".join(report_lines),
        va="top",
        ha="left",
        family="monospace",
        fontsize=8,
        wrap=True,
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return metrics, loss, details


SPICE_SUFFIXES = {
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


def parse_spice_number(raw: str) -> float | None:
    match = re.fullmatch(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)([a-zA-Z]+)?", raw.strip())
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    suffix = (match.group(2) or "").lower()
    if suffix:
        multiplier = SPICE_SUFFIXES.get(suffix)
        if multiplier is None:
            return None
        value *= multiplier
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class NumericParameter:
    start: int
    end: int
    base: float
    kind: str
    name: str
    lower_log10: float
    upper_log10: float


def _bounds(kind: str) -> tuple[float, float]:
    return {
        "R": (0.0, 7.0),
        "C": (-15.0, -4.0),
        "W": (-8.0, -2.0),
        "L": (-8.0, -3.0),
        "E": (-9.0, 9.0),
        "G": (-12.0, 6.0),
    }[kind]


def numeric_parameters(candidate: str) -> list[NumericParameter]:
    parameters: list[NumericParameter] = []
    offset = 0
    for line in candidate.splitlines(keepends=True):
        stripped = line.strip()
        if not stripped or stripped.startswith("*") or stripped.startswith("."):
            offset += len(line)
            continue
        initial = stripped[0].upper()
        line_start = offset + (len(line) - len(line.lstrip()))
        if initial in {"R", "C", "E", "G"}:
            tokens = list(re.finditer(r"\S+", stripped))
            if tokens:
                token = tokens[-1]
                base = parse_spice_number(token.group(0))
                if base not in (None, 0.0):
                    lower, upper = _bounds(initial)
                    parameters.append(
                        NumericParameter(
                            line_start + token.start(),
                            line_start + token.end(),
                            float(base),
                            initial,
                            tokens[0].group(0),
                            lower,
                            upper,
                        )
                    )
        elif initial == "M":
            device_name = stripped.split()[0]
            for match in re.finditer(
                r"(?i)\b([WL])\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?(?:meg|[tgkmunpf])?)",
                stripped,
            ):
                kind = match.group(1).upper()
                base = parse_spice_number(match.group(2))
                if base not in (None, 0.0):
                    lower, upper = _bounds(kind)
                    parameters.append(
                        NumericParameter(
                            line_start + match.start(2),
                            line_start + match.end(2),
                            float(base),
                            kind,
                            f"{device_name}.{kind}",
                            lower,
                            upper,
                        )
                    )
        offset += len(line)
    return parameters


def materialize_parameters(
    candidate: str, parameters: list[NumericParameter], log_values: Iterable[float]
) -> str:
    replacements: list[tuple[int, int, str]] = []
    for parameter, log_value in zip(parameters, log_values):
        magnitude = 10.0 ** float(log_value)
        value = -magnitude if parameter.base < 0 else magnitude
        replacements.append((parameter.start, parameter.end, f"{value:.10e}"))
    output = candidate
    for start, end, replacement in sorted(replacements, reverse=True):
        output = output[:start] + replacement + output[end:]
    return output if output.endswith("\n") else output + "\n"


class _SearchComplete(Exception):
    pass


def parameter_search(
    *,
    task_id: str,
    row: dict[str, Any],
    candidate: str,
    ngspice: str,
    timeout: int,
    budget: int,
    seed: int,
    artifact_dir: Path,
) -> dict[str, Any]:
    from scipy.optimize import differential_evolution

    parameters = numeric_parameters(candidate)
    artifact_dir.mkdir(parents=True, exist_ok=False)
    trace_path = artifact_dir / "search_trace.jsonl"
    if not parameters:
        payload = {
            "route": "B",
            "reason": "no_numeric_parameters",
            "budget": budget,
            "actual_calls": 0,
            "parameters": [],
            "budget_scoped": True,
        }
        write_json(artifact_dir / "summary.json", payload)
        return payload

    bounds = [(parameter.lower_log10, parameter.upper_log10) for parameter in parameters]
    calls = 0
    valid_calls = 0
    best_loss = math.inf
    best_candidate: str | None = None
    best_metrics: dict[str, float] = {}
    found: dict[str, Any] | None = None

    def objective(vector: Any) -> float:
        nonlocal calls, valid_calls, best_loss, best_candidate, best_metrics, found
        if calls >= budget:
            raise _SearchComplete()
        proposed = materialize_parameters(candidate, parameters, vector)
        with tempfile.TemporaryDirectory(prefix="phychip_route_") as temporary:
            run_dir = Path(temporary)
            result = adapter.evaluate_candidate(
                adapter.TASKS[task_id], row, proposed, ngspice, run_dir, timeout
            )
            stdout = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="replace") if (run_dir / "stdout.log").exists() else ""
        calls += 1
        metrics = parse_measurements(stdout)
        loss, _ = metric_loss(task_id, metrics)
        if result.get("verdict") != "ERROR":
            valid_calls += 1
        else:
            loss += 1e4
        record = {
            "call": calls,
            "candidate_sha256": adapter.sha256_text(proposed),
            "loss": loss,
            "metrics": metrics,
            "result": result,
        }
        append_jsonl(trace_path, record)
        if loss < best_loss:
            best_loss = loss
            best_candidate = proposed
            best_metrics = metrics
        if result.get("verdict") == "PASS":
            found = {"candidate": proposed, "metrics": metrics, "result": result, "call": calls}
            raise _SearchComplete()
        return loss

    try:
        differential_evolution(
            objective,
            bounds,
            seed=seed,
            popsize=5,
            maxiter=max(1, budget),
            polish=False,
            updating="immediate",
            workers=1,
            tol=0.0,
            atol=0.0,
        )
    except _SearchComplete:
        pass

    # Rare exact convergence can stop SciPy before the registered call cap.
    # Deterministically fill the remaining budget around the best point.
    if found is None and calls < budget:
        import numpy as np

        rng = np.random.default_rng(seed + 991)
        center = []
        if best_candidate is not None:
            reparsed = numeric_parameters(best_candidate)
            center = [math.log10(abs(parameter.base)) for parameter in reparsed]
        if len(center) != len(parameters):
            center = [math.log10(abs(parameter.base)) for parameter in parameters]
        while calls < budget and found is None:
            scale = max(0.02, 0.8 * (1.0 - calls / max(budget, 1)))
            vector = [
                min(upper, max(lower, value + float(rng.normal(0.0, scale))))
                for value, (lower, upper) in zip(center, bounds)
            ]
            try:
                objective(vector)
            except _SearchComplete:
                break

    if found is not None:
        solved_path = artifact_dir / "solved_candidate.sp"
        solved_path.write_text(found["candidate"], encoding="utf-8", newline="\n")
        payload = {
            "route": "A",
            "reason": "official_checker_pass",
            "budget": budget,
            "actual_calls": calls,
            "valid_calls": valid_calls,
            "found_at_call": found["call"],
            "candidate_path": str(solved_path),
            "candidate_sha256": adapter.sha256_text(found["candidate"]),
            "metrics": found["metrics"],
            "parameters": [asdict(parameter) for parameter in parameters],
            "budget_scoped": True,
        }
    else:
        if best_candidate is not None:
            best_path = artifact_dir / "best_candidate.sp"
            best_path.write_text(best_candidate, encoding="utf-8", newline="\n")
        payload = {
            "route": "B" if valid_calls else "ERROR",
            "reason": "candidate_search_not_found" if valid_calls else "no_valid_oracle_evaluations",
            "budget": budget,
            "actual_calls": calls,
            "valid_calls": valid_calls,
            "best_loss": best_loss if math.isfinite(best_loss) else None,
            "best_metrics": best_metrics,
            "best_candidate_path": str(artifact_dir / "best_candidate.sp") if best_candidate is not None else None,
            "parameters": [asdict(parameter) for parameter in parameters],
            "budget_scoped": True,
        }
    write_json(artifact_dir / "summary.json", payload)
    return payload


def usage_dict(completion: Any, attempt: int) -> dict[str, Any]:
    usage = getattr(completion, "usage", None)
    return {
        "api_attempt": attempt,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }


def api_call(
    client: Any,
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    attempts: int,
) -> tuple[str | None, dict[str, Any], str | None]:
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            completion = client.chat.completions.create(
                model=model, messages=messages, temperature=temperature
            )
            content = completion.choices[0].message.content
            if content:
                return content, usage_dict(completion, attempt), None
            last_error = "empty response"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt < attempts:
            time.sleep(10 * attempt)
    return None, {"api_attempt": attempts}, last_error


def vlm_diagnosis(
    client: Any,
    *,
    model: str,
    task_id: str,
    official_prompt: str,
    figure_path: Path,
    measurements: str,
    attempts: int,
) -> tuple[str | None, dict[str, Any], str | None]:
    encoded = base64.b64encode(figure_path.read_bytes()).decode("ascii")
    text = (
        "You are the multimodal simulator-feedback stage of AnalogPro. "
        "Do not write or infer a replacement netlist. Diagnose which electrical "
        "requirements fail using only the official specification, the measured "
        "facts, and the diagnostic plot. Return a concise factual diagnosis that "
        "another circuit generator can act on.\n\n"
        f"TASK: {task_id}\n\nOFFICIAL SPECIFICATION:\n{official_prompt.strip()}\n\n"
        f"MEASURED SIMULATOR OUTPUT:\n{measurements}"
    )
    messages = [
        {"role": "system", "content": "Analyze circuit-simulation evidence; do not generate a circuit."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}", "detail": "auto"},
                },
            ],
        },
    ]
    return api_call(
        client, model=model, messages=messages, temperature=0.0, attempts=attempts
    )


def route_payload(search: dict[str, Any]) -> str:
    if search.get("route") == "ERROR":
        return (
            "Routing/probe status: the bounded numerical probe produced no valid "
            "oracle evaluation. This is an infrastructure/search ERROR, not evidence "
            "that the circuit topology is infeasible."
        )
    return (
        "Routing/probe result: Path B (budget-scoped search miss). The numerical "
        f"router evaluated exactly {search.get('actual_calls')} parameter settings "
        "within the frozen bounds without finding an official-checker PASS. This is "
        "not proof of mathematical infeasibility. Treat value-only tuning as low "
        "priority and make a targeted structural correction. Best checker-aligned "
        f"measurements observed: {json.dumps(search.get('best_metrics', {}), sort_keys=True)}"
    )


def revision_prompt(
    *,
    task_id: str,
    official_prompt: str,
    candidate: str,
    result: dict[str, Any],
    measurements: str,
    diagnosis: str,
    routing: str | None,
) -> str:
    base = adapted_prompt(task_id, official_prompt)
    extra = f"\n\nROUTING/PROBE PAYLOAD:\n{routing}" if routing else ""
    return f"""{base}

The previous DUT candidate failed the frozen evaluator:
```spice
{candidate.strip()}
```

OFFICIAL EVALUATOR STATE
{json.dumps(result, ensure_ascii=False, sort_keys=True)}

SIMULATOR MEASUREMENTS
{measurements}

MULTIMODAL DIAGNOSIS
{diagnosis}{extra}

Revise the DUT. Return exactly one complete fenced `spice` block satisfying
the isolated-DUT output contract. Do not return explanations outside the block.
"""


def summarize(records: list[dict[str, Any]], expected: int) -> dict[str, Any]:
    states = Counter(record["final_result"]["verdict"] for record in records)
    by_task: dict[str, Counter[str]] = defaultdict(Counter)
    route_states: Counter[str] = Counter()
    for record in records:
        by_task[record["task_id"]][record["final_result"]["verdict"]] += 1
        for search in record.get("searches", []):
            route_states[search.get("route", "UNKNOWN")] += 1
    return {
        "completed": len(records),
        "expected": expected,
        "PASS": states["PASS"],
        "FAIL": states["FAIL"],
        "ERROR": states["ERROR"],
        "by_task": {task: dict(counts) for task, counts in sorted(by_task.items())},
        "search_route_events": dict(route_states),
    }


def load_and_verify_source(source_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    summary = source.get("summary", {})
    if summary.get("completed") != 100 or summary.get("PASS") != 21 or summary.get("FAIL") != 79 or summary.get("ERROR") != 0:
        raise RuntimeError(f"unexpected frozen source summary: {summary}")
    if source.get("model") != "gpt-5.4-mini" or source.get("temperature") != 1.0:
        raise RuntimeError("frozen source model/temperature mismatch")
    trials = source.get("trials", [])
    identities: set[tuple[str, int]] = set()
    for trial in trials:
        identity = (str(trial["task_id"]), int(trial["sample"]))
        if identity in identities:
            raise RuntimeError(f"duplicate source trial: {identity}")
        identities.add(identity)
        candidate_path = PROJECT_ROOT / trial["candidate_path"]
        if not candidate_path.is_file():
            raise FileNotFoundError(candidate_path)
        candidate = candidate_path.read_text(encoding="utf-8")
        if adapter.sha256_text(candidate) != trial["result"]["candidate_sha256"]:
            raise RuntimeError(f"source candidate hash mismatch: {candidate_path}")
        stdout_path = candidate_path.parent / "evaluation" / "stdout.log"
        if not stdout_path.is_file():
            raise FileNotFoundError(stdout_path)
    if len(identities) != 100:
        raise RuntimeError(f"expected 100 unique frozen trials, got {len(identities)}")
    return source, trials


def run(args: argparse.Namespace) -> None:
    source_path = args.source if args.source.is_absolute() else PROJECT_ROOT / args.source
    qualification_path = args.qualification if args.qualification.is_absolute() else PROJECT_ROOT / args.qualification
    output_root = args.output_root if args.output_root.is_absolute() else PROJECT_ROOT / args.output_root
    if output_root.exists():
        # The Slurm launcher places the frozen registration packet before the
        # runner starts.  Accept exactly that one pre-existing directory and
        # fail closed on every other tree shape.
        existing = sorted(path.name for path in output_root.iterdir())
        if existing != ["_registration"] or not (output_root / "_registration").is_dir():
            raise FileExistsError(f"refusing to overwrite output root: {output_root}")
    qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
    if not qualification.get("all_qualified"):
        raise RuntimeError("adapter qualification is not green")
    source, trials = load_and_verify_source(source_path)
    rows = adapter.load_rows(args.dataset if args.dataset.is_absolute() else PROJECT_ROOT / args.dataset)

    load_dotenv(PROJECT_ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing")
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    payload = {
        "schema_version": 1,
        "campaign_id": "phychip-v1-paired-transfer-gpt54mini-v1",
        "arm": args.arm,
        "model": args.model,
        "temperature": args.temperature,
        "vlm_temperature": 0.0,
        "max_additional_revisions": args.revisions,
        "total_candidate_versions": args.revisions + 1,
        "solver_budget_per_failed_candidate": args.solver_budget if args.arm == "routing_probe" else 0,
        "solver_seed_policy": "sample index + 1000 * revision; deterministic",
        "round0_paired": True,
        "provider_retry_seed_locked": False,
        "source": str(args.source),
        "source_sha256": sha256_file(source_path),
        "source_summary": source["summary"],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "records": records,
    }
    write_json(output_root / "summary.json", {**payload, "summary": summarize(records, 100)})

    for ordinal, trial in enumerate(trials, start=1):
        task_id = str(trial["task_id"])
        sample = int(trial["sample"])
        case_dir = output_root / task_id / f"sample_{sample:03d}"
        case_dir.mkdir(parents=True, exist_ok=False)
        source_candidate_path = PROJECT_ROOT / trial["candidate_path"]
        current_candidate = source_candidate_path.read_text(encoding="utf-8")
        current_result = dict(trial["result"])
        current_stdout_path = source_candidate_path.parent / "evaluation" / "stdout.log"
        current_stdout = current_stdout_path.read_text(encoding="utf-8", errors="replace")
        record: dict[str, Any] = {
            "ordinal": ordinal,
            "task_id": task_id,
            "sample": sample,
            "round0_candidate_path": str(source_candidate_path.relative_to(PROJECT_ROOT)),
            "round0_candidate_sha256": adapter.sha256_text(current_candidate),
            "round0_result": current_result,
            "rounds": [],
            "searches": [],
        }
        print(f"CASE_START {ordinal}/100 arm={args.arm} task={task_id} sample={sample}", flush=True)

        if current_result.get("verdict") != "PASS":
            for revision in range(1, args.revisions + 1):
                round_dir = case_dir / f"revision_{revision}"
                round_dir.mkdir(parents=True, exist_ok=False)
                round_record: dict[str, Any] = {
                    "revision": revision,
                    "input_candidate_sha256": adapter.sha256_text(current_candidate),
                    "input_result": current_result,
                }
                routing_text = None
                if args.arm == "routing_probe":
                    search = parameter_search(
                        task_id=task_id,
                        row=rows[task_id],
                        candidate=current_candidate,
                        ngspice=args.ngspice,
                        timeout=args.timeout,
                        budget=args.solver_budget,
                        seed=sample + 1000 * revision,
                        artifact_dir=round_dir / "parameter_search",
                    )
                    round_record["search"] = search
                    record["searches"].append(search)
                    if search["route"] == "A":
                        solved = (round_dir / "parameter_search" / "solved_candidate.sp").read_text(encoding="utf-8")
                        verify_dir = round_dir / "path_a_materialized_evaluation"
                        verified = adapter.evaluate_candidate(
                            adapter.TASKS[task_id], rows[task_id], solved, args.ngspice, verify_dir, args.timeout
                        )
                        round_record["path_a_verification"] = verified
                        if verified.get("verdict") == "PASS":
                            current_candidate = solved
                            current_result = verified
                            current_stdout = (verify_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")
                            record["rounds"].append(round_record)
                            break
                        current_result = {
                            "verdict": "ERROR",
                            "reason": "path_a_materialization_mismatch",
                            "detail": verified,
                        }
                        record["rounds"].append(round_record)
                        break
                    if search["route"] == "ERROR":
                        current_result = {
                            "verdict": "ERROR",
                            "reason": "router_no_valid_oracle_evaluations",
                            "detail": search,
                        }
                        record["rounds"].append(round_record)
                        break
                    routing_text = route_payload(search)

                figure_path = round_dir / "diagnostic.png"
                metrics, loss, details = render_diagnostic_figure(
                    task_id, current_result, current_stdout, figure_path
                )
                round_record["input_metrics"] = metrics
                round_record["input_continuous_loss"] = loss
                write_json(round_dir / "diagnostic_metrics.json", {"metrics": metrics, "loss": loss, "details": details})
                measured = compact_measurement_text(current_stdout)
                diagnosis, diagnosis_usage, diagnosis_error = vlm_diagnosis(
                    client,
                    model=args.model,
                    task_id=task_id,
                    official_prompt=str(rows[task_id]["prompt"]),
                    figure_path=figure_path,
                    measurements=measured,
                    attempts=args.api_attempts,
                )
                round_record["vlm_usage"] = diagnosis_usage
                if diagnosis is None:
                    current_result = {
                        "verdict": "ERROR",
                        "reason": "vlm_api_error",
                        "detail": diagnosis_error,
                    }
                    record["rounds"].append(round_record)
                    break
                (round_dir / "diagnosis.md").write_text(diagnosis, encoding="utf-8", newline="\n")
                prompt = revision_prompt(
                    task_id=task_id,
                    official_prompt=str(rows[task_id]["prompt"]),
                    candidate=current_candidate,
                    result=current_result,
                    measurements=measured,
                    diagnosis=diagnosis,
                    routing=routing_text,
                )
                (round_dir / "revision_prompt.md").write_text(prompt, encoding="utf-8", newline="\n")
                response, generation_usage, generation_error = api_call(
                    client,
                    model=args.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "Revise the SPICE DUT using the simulator feedback. Obey the isolated-DUT contract exactly.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=args.temperature,
                    attempts=args.api_attempts,
                )
                round_record["generation_usage"] = generation_usage
                if response is None:
                    current_result = {
                        "verdict": "ERROR",
                        "reason": "generation_api_error",
                        "detail": generation_error,
                    }
                    record["rounds"].append(round_record)
                    break
                (round_dir / "response.md").write_text(response, encoding="utf-8", newline="\n")
                proposed = extract_candidate(response)
                if proposed is None:
                    current_result = {
                        "verdict": "FAIL",
                        "reason": "no_dut_output",
                        "detail": "response did not contain a complete .subckt DUT block",
                    }
                    round_record["result"] = current_result
                    record["rounds"].append(round_record)
                    continue
                (round_dir / "candidate.sp").write_text(proposed, encoding="utf-8", newline="\n")
                evaluation_dir = round_dir / "evaluation"
                evaluated = adapter.evaluate_candidate(
                    adapter.TASKS[task_id], rows[task_id], proposed, args.ngspice, evaluation_dir, args.timeout
                )
                round_record["result"] = evaluated
                record["rounds"].append(round_record)
                current_candidate = proposed
                current_result = evaluated
                current_stdout = (evaluation_dir / "stdout.log").read_text(encoding="utf-8", errors="replace") if (evaluation_dir / "stdout.log").exists() else ""
                if current_result.get("verdict") == "PASS":
                    break

        final_path = case_dir / "final_candidate.sp"
        final_path.write_text(current_candidate, encoding="utf-8", newline="\n")
        record["final_candidate_path"] = str(final_path.relative_to(PROJECT_ROOT))
        record["final_candidate_sha256"] = adapter.sha256_text(current_candidate)
        record["final_result"] = current_result
        records.append(record)
        append_jsonl(output_root / "case_records.jsonl", record)
        write_json(output_root / "summary.json", {**payload, "records": records, "summary": summarize(records, 100)})
        print(
            f"CASE_END {ordinal}/100 arm={args.arm} verdict={current_result.get('verdict')} reason={current_result.get('reason')}",
            flush=True,
        )

    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["records"] = records
    payload["summary"] = summarize(records, 100)
    write_json(output_root / "summary.json", payload)
    print("FINAL_SUMMARY " + json.dumps(payload["summary"], ensure_ascii=False, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--qualification", type=Path, default=DEFAULT_QUALIFICATION)
    parser.add_argument("--dataset", type=Path, default=adapter.DEFAULT_DATASET)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--ngspice", required=True)
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--revisions", type=int, default=2)
    parser.add_argument("--solver-budget", type=int, default=300)
    parser.add_argument("--api-attempts", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.revisions != 2:
        parser.error("registered protocol requires exactly two additional revisions")
    if args.solver_budget != 300:
        parser.error("registered routing_probe protocol requires a 300-call search cap")
    if args.model != "gpt-5.4-mini" or args.temperature != 1.0:
        parser.error("registered model/temperature is gpt-5.4-mini at 1.0")
    run(args)


if __name__ == "__main__":
    main()
