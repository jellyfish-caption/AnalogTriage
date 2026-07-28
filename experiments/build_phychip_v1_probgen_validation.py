"""Build the validation-only corpus used to agreement-gate PhyChip probes.

Every deterministic variant is evaluated and retained. No variant is selected
or dropped based on its verdict. The resulting candidates are disjoint from
the scored round-0 population and are used only for ProbGen validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = PROJECT_ROOT / "experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments import phychip_v1_expanded_adapter as adapter
from experiments import phychip_v1_full_routing as routing


DEFAULT_SCOPE = Path("experiments/phychip_v1_probgen_scope.json")
DEFAULT_OUTPUT = Path("runs/probgen_validation")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def scaled_candidate(
    candidate: str,
    *,
    all_w: float = 1.0,
    all_r: float = 1.0,
    one_index: int | None = None,
    one_multiplier: float = 1.0,
) -> str:
    knobs = routing.candidate_knobs(candidate)
    values: list[float] = []
    for index, knob in enumerate(knobs):
        multiplier = all_w if knob.kind == "W" else all_r
        if one_index == index:
            multiplier *= one_multiplier
        value = min(knob.upper, max(knob.lower, knob.base * multiplier))
        values.append(math.log10(value))
    return routing.materialize(candidate, knobs, values)


def registered_variants(contract: Any) -> list[tuple[str, str, str]]:
    """Return (name, family, candidate) without observing any checker result."""
    reference = contract.reference_dut
    variants: list[tuple[str, str, str]] = [("reference", "reference", reference)]

    for multiplier, label in (
        (0.75, "0p75"),
        (0.90, "0p90"),
        (0.95, "0p95"),
        (1.05, "1p05"),
        (1.10, "1p10"),
        (1.25, "1p25"),
        (0.50, "0p50"),
        (2.00, "2p00"),
    ):
        variants.append(
            (
                f"all_widths_x{label}",
                "registered_numeric_grid",
                scaled_candidate(reference, all_w=multiplier),
            )
        )

    if any(knob.kind == "R" for knob in routing.candidate_knobs(reference)):
        for multiplier, label in (
            (0.75, "0p75"),
            (0.90, "0p90"),
            (0.95, "0p95"),
            (1.05, "1p05"),
            (1.10, "1p10"),
            (1.25, "1p25"),
            (0.50, "0p50"),
            (2.00, "2p00"),
        ):
            variants.append(
                (
                    f"all_resistors_x{label}",
                    "registered_numeric_grid",
                    scaled_candidate(reference, all_r=multiplier),
                )
            )

    for index, knob in enumerate(routing.candidate_knobs(reference)):
        for multiplier, label in (
            (0.1, "0p1"),
            (0.5, "0p5"),
            (2.0, "2p0"),
            (10.0, "10p0"),
        ):
            variants.append(
                (
                    f"{knob.kind.lower()}_{knob.name.lower()}_x{label}",
                    "registered_single_knob_grid",
                    scaled_candidate(
                        reference,
                        one_index=index,
                        one_multiplier=multiplier,
                    ),
                )
            )

    for mutation in contract.mutations:
        variants.append(
            (
                f"qualification_{mutation.name}",
                f"qualification_{mutation.kind}",
                adapter.apply_mutation(reference, mutation),
            )
        )

    unique: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for name, family, candidate in variants:
        digest = sha256_text(candidate)
        if digest in seen:
            continue
        seen.add(digest)
        unique.append((name, family, candidate))
    return unique


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", type=Path, default=DEFAULT_SCOPE)
    parser.add_argument("--dataset", type=Path, default=adapter.DEFAULT_DATASET)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ngspice")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    scope_path = args.scope if args.scope.is_absolute() else PROJECT_ROOT / args.scope
    dataset_path = (
        args.dataset if args.dataset.is_absolute() else PROJECT_ROOT / args.dataset
    )
    output_root = (
        args.output_root
        if args.output_root.is_absolute()
        else PROJECT_ROOT / args.output_root
    )
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    task_ids = [str(item) for item in scope["task_ids"]]
    rows, _ = adapter.load_rows(dataset_path)
    registration: dict[str, list[dict[str, Any]]] = {}
    for task_id in task_ids:
        registration[task_id] = [
            {
                "name": name,
                "family": family,
                "candidate_sha256": sha256_text(candidate),
            }
            for name, family, candidate in registered_variants(adapter.TASKS[task_id])
        ]

    if args.preflight:
        print(
            json.dumps(
                {
                    "status": "PREFLIGHT_PROBGEN_VALIDATION_OK",
                    "task_ids": task_ids,
                    "variant_counts": {
                        task_id: len(items)
                        for task_id, items in registration.items()
                    },
                    "registration": registration,
                },
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return

    if args.ngspice is None:
        parser.error("--ngspice is required unless --preflight is used")
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite validation root: {output_root}")
    output_root.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    for task_id in task_ids:
        contract = adapter.TASKS[task_id]
        for ordinal, (name, family, candidate) in enumerate(
            registered_variants(contract), start=1
        ):
            artifact_dir = output_root / task_id / name
            result = adapter.evaluate_candidate(
                contract,
                rows[task_id],
                candidate,
                args.ngspice,
                artifact_dir,
                args.timeout,
            )
            records.append(
                {
                    "task_id": task_id,
                    "ordinal": ordinal,
                    "name": name,
                    "family": family,
                    "candidate_path": str(
                        (artifact_dir / "candidate.sp").relative_to(PROJECT_ROOT)
                    ),
                    "candidate_sha256": sha256_text(candidate),
                    "result": result,
                }
            )

    counts: dict[str, dict[str, int]] = {}
    for task_id in task_ids:
        counter = Counter(
            str(item["result"]["verdict"])
            for item in records
            if item["task_id"] == task_id
        )
        counts[task_id] = {
            state: int(counter[state]) for state in ("PASS", "FAIL", "ERROR")
        }
    gate = all(
        states["PASS"] >= 3
        and states["FAIL"] >= 3
        and states["ERROR"] == 0
        for states in counts.values()
    )
    summary = {
        "schema_version": 1,
        "campaign_id": "phychip-v1-probgen-validation",
        "validation_only": True,
        "formal_population_excluded": True,
        "variant_policy": (
            "All registered reference, numeric-grid, single-knob, and "
            "qualification-mutation variants are retained without outcome selection."
        ),
        "task_ids": task_ids,
        "registration": registration,
        "records": records,
        "counts": counts,
        "minimum_class_gate": {"PASS": 3, "FAIL": 3, "ERROR": 0},
        "all_tasks_meet_class_gate": gate,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_root / "summary.json", summary)
    print(json.dumps({"counts": counts, "gate": gate}, indent=2, sort_keys=True))
    raise SystemExit(0 if gate else 2)


if __name__ == "__main__":
    main()
