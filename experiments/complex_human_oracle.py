"""Prepare and validate the frozen Complex-B human-oracle annotation packet.

This experiment is an information upper bound, not another VLM arm.  A human
annotator sees only the frozen round-0 code, waveform, task criteria, and raw
solver/checker facts.  The annotator must not inspect any retry outcome from the
previous factorial runs.

The completed annotation is injected into the main LLM together with the same
raw route facts used by the numeric-only control.  This distinguishes:

* information extraction (is there useful morphology beyond scalar margins?);
* cross-modal localization (can the observation be tied to an element/node?);
* execution (can the main LLM carry out a correct structural action?).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_FACTORIAL_MANIFEST = Path(
    "experiments/prevalence_logs/complex_multimodal_factorial_manifest.json"
)
DEFAULT_ROOT = Path("experiments/complex_human_oracle")
SOURCE_ROOT = DEFAULT_ROOT / "source_artifacts"
ANNOTATION_ROOT = DEFAULT_ROOT / "annotations"
PACKET_MANIFEST = DEFAULT_ROOT / "manifest.json"
ANNOTATION_GUIDE = DEFAULT_ROOT / "ANNOTATION_GUIDE.md"
TASK_NAMES = {
    22: "RC phase-shift oscillator",
    23: "Wien-bridge oscillator",
    28: "Schmitt trigger",
}

# These four cases lack a complete frozen round-0 code+waveform pair.  The
# exclusion was decided from artifact availability, not from arm outcomes.
EXCLUSIONS = {
    (22, 4): "round-0 code or waveform missing; prior simulation-error treatment hole",
    (22, 6): "round-0 code or waveform missing; prior no-usable-figure treatment hole",
    (22, 19): "round-0 code or waveform missing; prior simulation-error treatment hole",
    (23, 11): "round-0 code or waveform missing; prior simulation-error treatment hole",
}

REQUIRED_TEXT_FIELDS = (
    "visual_failure_class",
    "localized_hypothesis",
    "exact_structural_edit",
    "predicted_checker_change",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _artifact_paths(task: int, index: int) -> dict[str, Path]:
    result_dir = (
        SOURCE_ROOT
        / "gpt-5.4-mini__cx_exp10"
        / f"p{task}"
        / str(index)
    )
    seed_dir = (
        SOURCE_ROOT
        / "experiments"
        / "prevalence_logs"
        / "complex_multimodal_factorial"
        / "seeds"
    )
    return {
        "code": result_dir / f"p{task}_{index}_0.py",
        "figure": result_dir / f"p{task}_{index}_0_figure.png",
        "route_marker": result_dir / "exp10_routec_0",
        "seed": seed_dir / f"p{task}_{index}_round0.md",
    }


def _annotation_template(task: int, index: int, case: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "task": task,
        "index": index,
        "round0_sha256": case["round0_sha256"],
        "annotation_status": "pending",
        "annotator": "",
        "blinding": {
            "did_not_view_prior_retry_outputs": None,
            "did_not_view_prior_arm_outcomes": None,
            "used_only_packet_code_waveform_and_route_facts": None,
        },
        "visual_failure_class": "",
        "visual_observations": [],
        "information_not_in_scalar_facts": [],
        "localized_hypothesis": "",
        "exact_structural_edit": "",
        "predicted_checker_change": "",
        "confidence": None,
        "notes": "",
    }


def prepare_packet(
    factorial_manifest: Path = DEFAULT_FACTORIAL_MANIFEST,
    root: Path = DEFAULT_ROOT,
) -> dict[str, Any]:
    global DEFAULT_ROOT, SOURCE_ROOT, ANNOTATION_ROOT, PACKET_MANIFEST, ANNOTATION_GUIDE
    DEFAULT_ROOT = root
    SOURCE_ROOT = root / "source_artifacts"
    ANNOTATION_ROOT = root / "annotations"
    PACKET_MANIFEST = root / "manifest.json"
    ANNOTATION_GUIDE = root / "ANNOTATION_GUIDE.md"

    manifest = json.loads(factorial_manifest.read_text(encoding="utf-8"))
    ANNOTATION_ROOT.mkdir(parents=True, exist_ok=True)
    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for source_case in manifest["cases"]:
        task = int(source_case["task"])
        index = int(source_case["index"])
        key = (task, index)
        paths = _artifact_paths(task, index)
        missing = [name for name, path in paths.items() if not path.is_file()]

        if key in EXCLUSIONS or missing:
            excluded.append(
                {
                    "task": task,
                    "index": index,
                    "reason": EXCLUSIONS.get(key, f"missing artifacts: {missing}"),
                    "missing": missing,
                }
            )
            continue

        seed_sha = sha256_file(paths["seed"])
        if seed_sha != source_case["sha256"]:
            raise RuntimeError(
                f"seed hash mismatch for p{task}/{index}: "
                f"{seed_sha} != {source_case['sha256']}"
            )
        marker = paths["route_marker"].read_text(encoding="utf-8")
        if "label=B" not in marker:
            raise RuntimeError(f"non-B route marker in p{task}/{index}")

        case = {
            "task": task,
            "index": index,
            "round0_sha256": seed_sha,
            "code_path": paths["code"].as_posix(),
            "code_sha256": sha256_file(paths["code"]),
            "figure_path": paths["figure"].as_posix(),
            "figure_sha256": sha256_file(paths["figure"]),
            "route_marker_path": paths["route_marker"].as_posix(),
            "route_marker_sha256": sha256_file(paths["route_marker"]),
            "route_facts": marker,
            "seed_path": paths["seed"].as_posix(),
            "annotation_path": (ANNOTATION_ROOT / f"p{task}_{index}.json").as_posix(),
        }
        annotation_path = Path(case["annotation_path"])
        if not annotation_path.exists():
            annotation_path.write_text(
                json.dumps(
                    _annotation_template(task, index, case),
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
        eligible.append(case)

    counts = {
        str(task): sum(case["task"] == task for case in eligible)
        for task in (22, 23, 28)
    }
    packet = {
        "schema_version": 1,
        "design": (
            "pre-registered human information upper bound on complete frozen "
            "round-0 Complex-B artifacts"
        ),
        "selection_rule": (
            "include every case with round-0 code, waveform, seed, and B route "
            "marker; exclude only artifact-incomplete cases before annotation"
        ),
        "annotator_blinding": (
            "annotator may inspect only packet code/waveform/route facts and task "
            "criteria, never previous retry outputs or arm outcomes"
        ),
        "factorial_manifest": factorial_manifest.as_posix(),
        "factorial_manifest_sha256": sha256_file(factorial_manifest),
        "counts": counts,
        "eligible_total": len(eligible),
        "excluded_total": len(excluded),
        "excluded": excluded,
        "cases": eligible,
    }
    PACKET_MANIFEST.write_text(
        json.dumps(packet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    guide = [
        "# Complex-B Human-Oracle Annotation Guide",
        "",
        "This is a human information upper-bound experiment, not a VLM run.",
        "Annotate every eligible case before any new retry is executed.",
        "",
        "Blinding rule: inspect only the linked frozen round-0 code, waveform, "
        "and route facts. Do not inspect prior retry code, prior success files, "
        "factorial arm outcomes, or the structured-analysis summary.",
        "",
        "For each JSON file:",
        "",
        "1. Set `annotation_status` to `complete` and identify the human annotator.",
        "2. Set all three blinding declarations to `true`.",
        "3. Describe waveform morphology that is not already stated by the scalar facts.",
        "4. Localize one plausible cause to an exact element/node in the frozen code.",
        "5. Specify one directly executable structural edit, not a value-only retune.",
        "6. Predict which checker criterion should improve and give confidence in [0, 1].",
        "",
        "Run `python -B experiments/complex_human_oracle.py --validate` after annotation.",
        "The human arm cannot start until all 23 files validate.",
        "",
        "## Eligible cases",
        "",
    ]
    for case in eligible:
        task = int(case["task"])
        index = int(case["index"])
        code_rel = Path(case["code_path"]).relative_to(root).as_posix()
        figure_rel = Path(case["figure_path"]).relative_to(root).as_posix()
        annotation_rel = Path(case["annotation_path"]).relative_to(root).as_posix()
        guide.extend(
            [
                f"### p{task}/{index} — {TASK_NAMES[task]}",
                "",
                f"- [Waveform]({figure_rel})",
                f"- [Frozen round-0 code]({code_rel})",
                f"- [Annotation JSON]({annotation_rel})",
                "",
                "```text",
                case["route_facts"].rstrip(),
                "```",
                "",
            ]
        )
    ANNOTATION_GUIDE.write_text("\n".join(guide), encoding="utf-8")
    return packet


def load_annotation(path: Path, expected_task: int, expected_index: int) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if int(data.get("schema_version", 0)) != 1:
        raise ValueError(f"{path}: unsupported schema_version")
    if int(data.get("task", -1)) != expected_task or int(data.get("index", -1)) != expected_index:
        raise ValueError(
            f"{path}: expected p{expected_task}/{expected_index}, "
            f"got p{data.get('task')}/{data.get('index')}"
        )
    if data.get("annotation_status") != "complete":
        raise ValueError(f"{path}: annotation_status must be 'complete'")
    if not str(data.get("annotator", "")).strip():
        raise ValueError(f"{path}: annotator is required")

    blinding = data.get("blinding")
    if not isinstance(blinding, dict) or not all(value is True for value in blinding.values()):
        raise ValueError(f"{path}: every blinding declaration must be true")
    for field in REQUIRED_TEXT_FIELDS:
        if not str(data.get(field, "")).strip():
            raise ValueError(f"{path}: non-empty {field} is required")
    for field in ("visual_observations", "information_not_in_scalar_facts"):
        value = data.get(field)
        if not isinstance(value, list) or not value or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            raise ValueError(f"{path}: {field} must be a non-empty list of strings")
    confidence = data.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0.0 <= float(confidence) <= 1.0:
        raise ValueError(f"{path}: confidence must be between 0 and 1")
    return data


def format_payload(data: dict[str, Any]) -> str:
    visual = "\n".join(f"- {item.strip()}" for item in data["visual_observations"])
    residual = "\n".join(
        f"- {item.strip()}" for item in data["information_not_in_scalar_facts"]
    )
    return (
        "Human-oracle upper-bound feedback (frozen before this retry):\n"
        f"Waveform failure class: {data['visual_failure_class'].strip()}\n"
        f"Visual observations:\n{visual}\n"
        "Additional information not already contained in the scalar checker facts:\n"
        f"{residual}\n"
        f"Localized hypothesis: {data['localized_hypothesis'].strip()}\n"
        f"Exact structural edit: {data['exact_structural_edit'].strip()}\n"
        f"Predicted checker change: {data['predicted_checker_change'].strip()}\n"
        f"Human confidence: {float(data['confidence']):.2f}\n"
        "Use this as an information upper bound. Apply the stated structural edit "
        "in the complete rewritten code; do not merely retune component values."
    )


def load_and_format(path: str | Path, task: int, index: int) -> tuple[str, str]:
    annotation_path = Path(path)
    data = load_annotation(annotation_path, task, index)
    return format_payload(data), sha256_json(data)


def validate_packet(root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    completed = 0
    errors: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for case in manifest["cases"]:
        task = int(case["task"])
        index = int(case["index"])
        path = Path(case["annotation_path"])
        try:
            data = load_annotation(path, task, index)
            hashes[f"p{task}/{index}"] = sha256_json(data)
            completed += 1
        except Exception as exc:
            errors.append(
                {
                    "task": task,
                    "index": index,
                    "annotation_path": str(path),
                    "error": str(exc),
                }
            )
    return {
        "eligible": len(manifest["cases"]),
        "completed": completed,
        "ready": completed == len(manifest["cases"]),
        "annotation_hashes": hashes,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--factorial-manifest", type=Path, default=DEFAULT_FACTORIAL_MANIFEST)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--format", type=Path)
    parser.add_argument("--task", type=int)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()

    modes = int(args.prepare) + int(args.validate) + int(args.format is not None)
    if modes != 1:
        parser.error("choose exactly one of --prepare, --validate, or --format")
    if args.prepare:
        result = prepare_packet(args.factorial_manifest, args.root)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.validate:
        result = validate_packet(args.root)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        raise SystemExit(0 if result["ready"] else 2)
    if args.task is None or args.index is None:
        parser.error("--format requires --task and --index")
    payload, digest = load_and_format(args.format, args.task, args.index)
    print(payload)
    print(f"\nannotation_sha256={digest}")


if __name__ == "__main__":
    main()
