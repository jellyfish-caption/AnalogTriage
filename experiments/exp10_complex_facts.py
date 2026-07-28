"""Hand-written checker-aligned facts and bounded value candidates for Complex tasks.

The official checker remains the only PASS/FAIL oracle.  This module merely
extracts its numerical observations into a stable payload and proposes a
deterministic, finite set of R/C assignments for exact checker evaluation.
"""
from __future__ import annotations

import json
import re
from typing import Dict, Iterable, List


SUPPORTED_TASK_TYPES = {
    "Comparator",
    "LowPass",
    "HighPass",
    "BandPass",
    "BandStop",
    "Mixer",
    "Integrator",
    "Differentiator",
    "Adder",
    "Subtractor",
}

_RPAT = re.compile(
    r"(circuit\.R\(\s*['\"]([^'\"]+)['\"]\s*,[^,]+,[^,]+,\s*)([^)]+)(\))"
)
_CPAT = re.compile(
    r"(circuit\.C\(\s*['\"]([^'\"]+)['\"]\s*,[^,]+,[^,]+,\s*)([^)]+)(\))"
)
_NUMBER = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"


def tunable_names(source: str) -> Dict[str, List[str]]:
    return {
        "R": list(dict.fromkeys(match.group(2) for match in _RPAT.finditer(source))),
        "C": list(dict.fromkeys(match.group(2) for match in _CPAT.finditer(source))),
    }


def apply_values(source: str, values: Dict[str, float]) -> str:
    """Materialize numeric SI values in circuit.R/C constructor calls."""

    def replace_r(match):
        key = "R:" + match.group(2)
        if key not in values:
            return match.group(0)
        return match.group(1) + f"{float(values[key]):.12g}" + match.group(4)

    def replace_c(match):
        key = "C:" + match.group(2)
        if key not in values:
            return match.group(0)
        return match.group(1) + f"{float(values[key]):.12g}" + match.group(4)

    return _CPAT.sub(replace_c, _RPAT.sub(replace_r, source))


def _assignment(
    names: Dict[str, List[str]],
    *,
    resistance: float | None = None,
    capacitance: float | None = None,
) -> Dict[str, float]:
    values: Dict[str, float] = {}
    if resistance is not None:
        values.update({"R:" + name: float(resistance) for name in names["R"]})
    if capacitance is not None:
        values.update({"C:" + name: float(capacitance) for name in names["C"]})
    return values


def candidate_assignments(
    task_type: str,
    source: str,
    max_evaluations: int,
) -> List[Dict[str, float]]:
    """Return a deterministic, task-family-specific finite R/C search schedule."""
    if task_type not in SUPPORTED_TASK_TYPES:
        raise ValueError(f"unsupported task type: {task_type}")
    max_evaluations = int(max_evaluations)
    if max_evaluations <= 0:
        return []

    names = tunable_names(source)
    candidates: List[Dict[str, float]] = []

    if task_type in {"LowPass", "HighPass", "BandPass", "BandStop"}:
        # Covers time constants from 1e-9 to 1e3 s and therefore places the
        # corresponding corner/center well inside the checker sweep when the
        # generated topology is the requested filter family.
        pairs = [
            (1e3, 1e-9),
            (1e4, 1e-9),
            (1e5, 1e-9),
            (1e3, 1e-8),
            (1e4, 1e-8),
            (1e5, 1e-8),
            (1e3, 1e-7),
            (1e4, 1e-7),
            (1e5, 1e-7),
            (1e6, 1e-9),
            (1e6, 1e-8),
            (1e6, 1e-7),
        ]
        candidates.extend(
            _assignment(names, resistance=resistance, capacitance=capacitance)
            for resistance, capacitance in pairs
        )
    elif task_type in {"Adder", "Subtractor", "Comparator"}:
        # Equal resistor assignments are an important exact candidate for the
        # unity-gain arithmetic checkers and a neutral comparator bias network.
        candidates.extend(
            _assignment(names, resistance=value)
            for value in (1e4, 1e5, 1e3, 1e6, 1e2, 1e7)
        )
    elif task_type == "Mixer":
        candidates.extend(
            _assignment(names, resistance=resistance, capacitance=capacitance)
            for resistance, capacitance in (
                (1e3, 1e-8),
                (1e4, 1e-9),
                (1e3, 1e-9),
                (1e4, 1e-8),
            )
        )
    else:
        # Integrator.py and Differentiator.py overwrite the named functional
        # R/C values with 10 kohm and 3 uF before measuring.  A broad numerical
        # sweep of those constructor literals would therefore be fictitious;
        # keep only a few equal-R candidates for any auxiliary op-amp network.
        candidates.extend(
            _assignment(names, resistance=value)
            for value in (1e4, 1e5, 1e3)
        )

    # Fill remaining budget with single-kind global values.  Empty assignments
    # are removed so "no tunables" is visible to the router.
    candidates.extend(
        _assignment(names, resistance=value)
        for value in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7)
    )
    candidates.extend(
        _assignment(names, capacitance=value)
        for value in (1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-3)
    )

    unique: List[Dict[str, float]] = []
    seen = set()
    for values in candidates:
        if not values:
            continue
        key = tuple(sorted(values.items()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(values)
        if len(unique) >= max_evaluations:
            break
    return unique


def _first(text: str, pattern: str, flags: int = re.IGNORECASE):
    match = re.search(pattern, text, flags)
    if not match:
        return None
    if len(match.groups()) == 1:
        return float(match.group(1))
    return [float(group) for group in match.groups()]


def _interesting_lines(text: str) -> List[str]:
    words = (
        "fail",
        "does not",
        "not ",
        "gain",
        "attenuation",
        "cutoff",
        "boost",
        "depth",
        "frequency",
        "slope",
        "effect",
        "peak",
        "trough",
        "detected",
        "reference voltage",
        "monotonic",
    )
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if line and any(word in line.lower() for word in words):
            lines.append(line)
    return lines[-24:]


def extract_facts(
    task_type: str,
    stdout: str,
    stderr: str,
    returncode: int | None,
) -> dict:
    """Extract a compact family-specific record from one official checker run."""
    if task_type not in SUPPORTED_TASK_TYPES:
        raise ValueError(f"unsupported task type: {task_type}")
    text = (stdout or "") + "\n" + (stderr or "")
    verdict = (
        "PASS"
        if returncode == 0
        else ("FAIL" if returncode == 2 else "ERROR")
    )
    metrics: Dict[str, object] = {}

    if task_type == "Comparator":
        metrics["reference_voltage_v"] = _first(
            text, rf"Reference Voltage \(Vref\):\s*{_NUMBER}"
        )
        metrics["high_low_v"] = _first(
            text,
            rf"distinction between high \({_NUMBER}V\) and low \({_NUMBER}V\)",
        )
    elif task_type in {"LowPass", "HighPass"}:
        metrics["low_frequency_gain_db"] = _first(
            text, rf"Gain at lowest frequency .*?:\s*{_NUMBER}\s*dB"
        )
        metrics["high_frequency_gain_db"] = _first(
            text, rf"Gain at highest frequency .*?:\s*{_NUMBER}\s*dB"
        )
        metrics["attenuation_db"] = _first(
            text, rf"(?:High|Low) frequency attenuation:\s*{_NUMBER}\s*dB"
        )
        metrics["cutoff_frequency_hz"] = _first(
            text, rf"cutoff frequency:\s*{_NUMBER}\s*Hz"
        )
        metrics["monotonic_percentage"] = _first(
            text, rf"Monotonicity:\s*{_NUMBER}%"
        )
    elif task_type == "BandPass":
        metrics["maximum_gain_db_and_frequency_hz"] = _first(
            text, rf"Maximum gain:\s*{_NUMBER}\s*dB at frequency\s*{_NUMBER}\s*Hz"
        )
        metrics["peak_boost_db"] = _first(
            text, rf"Calculated peak boost:\s*{_NUMBER}\s*dB"
        )
        metrics["left_average_gain_db"] = _first(
            text, rf"Left side average gain:\s*{_NUMBER}\s*dB"
        )
        metrics["right_average_gain_db"] = _first(
            text, rf"Right side average gain:\s*{_NUMBER}\s*dB"
        )
    elif task_type == "BandStop":
        metrics["minimum_gain_db_and_frequency_hz"] = _first(
            text, rf"Minimum gain:\s*{_NUMBER}\s*dB at frequency\s*{_NUMBER}\s*Hz"
        )
        metrics["notch_depth_db"] = _first(
            text, rf"Calculated notch depth:\s*{_NUMBER}\s*dB"
        )
        metrics["left_average_gain_db"] = _first(
            text, rf"Left side average gain:\s*{_NUMBER}\s*dB"
        )
        metrics["right_average_gain_db"] = _first(
            text, rf"Right side average gain:\s*{_NUMBER}\s*dB"
        )
    elif task_type == "Mixer":
        metrics["best_vlop_v_and_voutp_v"] = _first(
            text, rf"Best Vlop:\s*{_NUMBER}\s*V,\s*Best Voutp:\s*{_NUMBER}\s*V"
        )
        components = re.findall(
            rf"Frequency:\s*{_NUMBER}\s*Hz,\s*Magnitude:\s*{_NUMBER}\s*V",
            text,
            re.IGNORECASE,
        )
        metrics["major_fft_components_hz_v"] = [
            [float(frequency), float(magnitude)]
            for frequency, magnitude in components[:5]
        ]
        metrics["if_down_hz_v"] = _first(
            text,
            rf"Detected down-conversion IF signal .*?:\s*{_NUMBER}\s*Hz,\s*Magnitude:\s*{_NUMBER}\s*V",
        )
        metrics["if_up_hz_v"] = _first(
            text,
            rf"Detected up-conversion IF signal .*?:\s*{_NUMBER}\s*Hz,\s*Magnitude:\s*{_NUMBER}\s*V",
        )
    elif task_type == "Integrator":
        metrics["expected_and_actual_slope_v_per_s"] = _first(
            text,
            rf"Expected slope:\s*{_NUMBER}\s*V/s\s*\|\s*Actual slope:\s*{_NUMBER}\s*V/s",
        )
    elif task_type == "Differentiator":
        metrics["mean_peak_v"] = _first(
            text, rf"Mean peak voltage:\s*{_NUMBER}\s*V"
        )
        metrics["mean_trough_v"] = _first(
            text, rf"Mean trough voltage:\s*{_NUMBER}\s*V"
        )
    elif task_type == "Adder":
        metrics["baseline_output_v"] = _first(
            text, rf"Baseline output:\s*{_NUMBER}\s*V"
        )
        metrics["vin1_effect_v"] = _first(
            text, rf"Effect of increasing Vin1 by 0\.5V:\s*{_NUMBER}\s*V"
        )
        metrics["vin2_effect_v"] = _first(
            text, rf"Effect of increasing Vin2 by 0\.5V:\s*{_NUMBER}\s*V"
        )
    elif task_type == "Subtractor":
        rows = re.findall(
            rf"\|\s*{_NUMBER}\s*\|\s*{_NUMBER}\s*\|\s*{_NUMBER}\s*\|\s*{_NUMBER}\s*\|\s*(PASS|FAIL)",
            text,
            re.IGNORECASE,
        )
        metrics["grid_total"] = len(rows)
        metrics["grid_failed"] = sum(
            1 for *_, row_verdict in rows if row_verdict.upper() == "FAIL"
        )
        if rows:
            metrics["max_absolute_error_v"] = max(
                abs(float(expected) - float(actual))
                for _, _, expected, actual, _ in rows
            )

    metrics = {key: value for key, value in metrics.items() if value is not None}
    return {
        "schema_version": 1,
        "task_type": task_type,
        "verdict": verdict,
        "returncode": returncode,
        "metrics": metrics,
        "checker_messages": _interesting_lines(text),
    }


def facts_text(facts: dict) -> str:
    return json.dumps(facts, ensure_ascii=False, indent=2, sort_keys=True)
