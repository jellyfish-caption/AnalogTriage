"""Round-0 generator for the result-blind expanded PhyChip-v1 subset.

The generation and evaluation implementation is inherited from the frozen
five-task runner.  This wrapper swaps in the independently qualified 15-task
adapter and adds only task-interface notes and expanded-qualification checks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments import phychip_v1_expanded_adapter as expanded
from experiments import phychip_v1_round0 as base


DEFAULT_QUALIFICATION = Path("runs/qualification/summary.json")
DEFAULT_OUTPUT_ROOT = Path("runs/round0")


INTERFACE_NOTES = {
    "tier0-diff-pair-l2-v01": (
        "The evaluator supplies vp/vn stimuli, the 1.8 V rail, external vbias, "
        "the 10 pF output load, and fixed nmos/pmos Level-1 models. Emit exactly "
        "five transistor-level MOS devices for the differential pair, active "
        "load, and tail source."
    ),
    "tier0-summing-amp-l2-v01": (
        "The evaluator supplies three inputs, bipolar rails, and the 10 pF "
        "output load. The DUT must include its summing/feedback network, "
        "finite-bandwidth amplifier model, output resistance, and quiescent "
        "rail-current path."
    ),
    "tier1-ldo-l2-v01": (
        "The evaluator supplies vin=3.3 V, vref=0.6 V, the load, load step, and "
        "measurements. The DUT must contain the feedback divider, compensated "
        "error amplifier, and pass element. Behavioral B/G sources are allowed."
    ),
    "tier1-buck-l2-v01": (
        "The evaluator supplies the 12 V input, fixed PWM, load, and fixed "
        "SWMOD/DMOD models. The DUT must contain exactly one switch, diode, "
        "inductor, and output capacitor."
    ),
    "tier1-ldo-l3-v01": (
        "The evaluator supplies the swept input rail, external load, all nine "
        "PVT runs, and measurements. The DUT contains the behavioral reference, "
        "compensated error amplifier, pass element, ESR-aware output network, "
        "and feedback divider."
    ),
    "tier1-boost-l2-v01": (
        "The evaluator supplies the 5 V input, fixed gate waveform, load, and "
        "fixed switch/Schottky models. The DUT must contain exactly one "
        "inductor, switch, diode, and output capacitor."
    ),
    "tier1-bandgap-l3-v01": (
        "The evaluator supplies the swept supply, output load, all nine PVT "
        "runs, and measurements. The DUT contains the reference core, current "
        "draw, filter, finite-bandwidth buffer, and output resistance."
    ),
    "tier0-diff-amp-l2-v01": (
        "The evaluator supplies differential/common-mode inputs, bipolar rails, "
        "and the 10 pF load. The DUT must contain the four-resistor difference "
        "network and a finite-gain, finite-bandwidth amplifier model."
    ),
    "tier1-level-shift-l2-v01": (
        "The evaluator supplies both rails, the 1 MHz input, output load, and "
        "fixed low/high-voltage MOS models. Emit exactly six MOS devices: the "
        "input inverter and cross-coupled level-shifter core."
    ),
    "tier1-current-sense-l2-v01": (
        "The evaluator supplies 12 V common-mode sense inputs, the 5 V rail, "
        "and the output load. The DUT contains level translation, matched "
        "difference network, finite-bandwidth amplifier, and quiescent draw."
    ),
}


class AdapterFacade:
    TASKS = expanded.TASKS
    DEFAULT_DATASET = expanded.DEFAULT_DATASET
    EXPECTED_PHYCHIP_COMMIT = expanded.EXPECTED_PHYCHIP_COMMIT
    __file__ = expanded.__file__
    sha256_text = staticmethod(expanded.sha256_text)
    evaluate_candidate = staticmethod(expanded.evaluate_candidate)

    @staticmethod
    def load_rows(dataset: Path):
        rows, _ = expanded.load_rows(dataset)
        return rows


def validate_preconditions(dataset: Path, qualification: Path):
    rows, ordered_l2l3 = expanded.load_rows(dataset)
    payload = json.loads(qualification.read_text(encoding="utf-8"))
    if not payload.get("all_eligible_qualified"):
        raise RuntimeError(f"expanded qualification is not green: {qualification}")
    qualified_ids = {
        item["task_id"] for item in payload["tasks"] if item.get("qualified")
    }
    excluded_ids = {
        item["task_id"]
        for item in payload["tasks"]
        if item.get("status") == "EXCLUDED_PERMISSIVE_CHECKER"
    }
    if not set(expanded.TASKS).issubset(qualified_ids):
        raise RuntimeError("requested task scope is not fully qualified")
    if excluded_ids != set(expanded.EXCLUDED_CHECKERS):
        raise RuntimeError("expanded permissive-checker exclusion mismatch")
    if qualified_ids | excluded_ids != set(ordered_l2l3):
        raise RuntimeError("expanded qualification does not cover all 17 L2/L3 rows")
    return rows, payload


def main() -> None:
    base.adapter = AdapterFacade
    base.INTERFACE_NOTES.update(INTERFACE_NOTES)
    base.validate_preconditions = validate_preconditions
    base.DEFAULT_QUALIFICATION = DEFAULT_QUALIFICATION
    base.DEFAULT_OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT
    base.main()


if __name__ == "__main__":
    main()
