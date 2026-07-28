"""Generate and agreement-freeze probes for the three-task PhyChip scope.

The LLM sees the pinned checker source and a measurement-only toolbox contract.
It never sees a formal candidate, a formal outcome, or an oracle verdict during
execution.  Canonical probe files are created only after exact agreement on the
entire prospectively registered validation-only corpus.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = PROJECT_ROOT / "experiments"
for path in (EXPERIMENTS, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

TASK_IDS = [
    "tier0-current-mirror-l2-v01",
    "tier0-cs-stage-l2-v01",
    "tier0-diff-pair-l2-v01",
]
DEFAULT_OUTPUT_ROOT = Path("experiments/generated_probes/phychip_v1")
MIN_PER_CLASS = 3

TOOLBOX_DOC = """Available measurement-only toolbox:

    from experiments import phychip_v1_probe_toolbox as T
    raw = T.measure(TASK_ID, candidate_path)

`raw` contains only status, returncode, stdout, stderr, combined, and task_id.
It never executes or exposes the checker. Parse the named measurements from
raw["combined"]. If status is not "ok", return verdict="ERROR".
"""

CONTRACT = """Write one self-contained Python module defining:

    def probe(candidate_path: str) -> dict

The returned dict must contain:
- verdict: exactly "PASS", "FAIL", or "ERROR";
- report: a short factual measurement/threshold report useful to an analog designer;
- margins: a dict of continuous signed margins (positive means the criterion passes).

Replicate the checker decision exactly, including strict versus inclusive bounds.
If ngspice status is "ok" but a measurement is absent and the checker therefore
returns False, the probe verdict must be "FAIL", not "ERROR". Reserve "ERROR"
only for toolbox/simulator execution failure where no checker-equivalent decision
can be made.
Use only `import re`, `import math`, and the exact toolbox import shown above.
Do not use open(), pathlib, subprocess, eval(), exec(), compile(), introspection,
network calls, or any file access. Do not print. Respond with one Python code block.
"""

PROMPT = """Generate an agreement probe from the official checker below.

## Official checker source
```python
{checker}
```

## Toolbox
{toolbox}

## Contract
{contract}
{feedback}
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return blocks[-1].strip() + "\n" if blocks else None


def contract_violations(code: str, task_id: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]
    problems: list[str] = []
    toolbox_imports = 0
    exact_task_names: set[str] = set()
    valid_measure_call = False
    forbidden_calls = {"open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "globals", "locals"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value == task_id:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    exact_task_names.add(target.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in {"re", "math"}:
                    problems.append(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            exact = (
                node.module == "experiments"
                and len(node.names) == 1
                and node.names[0].name == "phychip_v1_probe_toolbox"
                and node.names[0].asname == "T"
            )
            if exact:
                toolbox_imports += 1
            else:
                problems.append(f"forbidden import-from: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in forbidden_calls:
                problems.append(f"forbidden call: {node.func.id}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "T"
            and node.func.attr == "measure"
        ):
            if not node.args:
                problems.append("T.measure is missing the task ID argument")
            else:
                first = node.args[0]
                exact = (
                    isinstance(first, ast.Constant) and first.value == task_id
                ) or (
                    isinstance(first, ast.Name) and first.id in exact_task_names
                )
                if exact:
                    valid_measure_call = True
                else:
                    problems.append("T.measure task ID is not the frozen literal")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "T":
            if node.attr not in {"measure", "MeasurementError"}:
                problems.append(f"forbidden toolbox attribute: T.{node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "formal_round0" in node.value or "99377" in node.value:
                problems.append("formal-population reference is forbidden")
    if toolbox_imports != 1:
        problems.append("missing or duplicate exact toolbox import")
    if not valid_measure_call:
        problems.append("probe does not call the frozen task ID")
    return sorted(set(problems))


def load_module(path: Path, name: str) -> Any:
    loader = SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    if spec is None:
        raise ImportError(f"cannot build module spec: {path}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def load_dataset_checkers(path: Path) -> dict[str, str]:
    checkers: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = str(row["id"])
            if task_id in TASK_IDS:
                checkers[task_id] = str(row["spec_check_python"])
    if set(checkers) != set(TASK_IDS):
        raise RuntimeError("dataset checker set does not match frozen task scope")
    return checkers


def validation_labels(summary: dict[str, Any], task_id: str) -> list[tuple[Path, bool, str]]:
    if summary.get("validation_only") is not True or summary.get("formal_population_excluded") is not True:
        raise RuntimeError("summary is not a registered validation-only corpus")
    if summary.get("all_tasks_meet_class_gate") is not True:
        raise RuntimeError("validation corpus class gate is not green")
    labels: list[tuple[Path, bool, str]] = []
    for record in summary.get("records", []):
        if record.get("task_id") != task_id:
            continue
        verdict = str(record.get("result", {}).get("verdict"))
        if verdict not in {"PASS", "FAIL"}:
            raise RuntimeError(f"validation record is undecidable: {task_id}/{record.get('name')}: {verdict}")
        candidate_path = PROJECT_ROOT / str(record["candidate_path"])
        if not candidate_path.is_file():
            raise FileNotFoundError(f"validation candidate missing: {candidate_path}")
        labels.append((candidate_path, verdict == "PASS", str(record["candidate_sha256"])))
    positives = sum(truth for _, truth, _ in labels)
    negatives = len(labels) - positives
    if positives < MIN_PER_CLASS or negatives < MIN_PER_CLASS:
        raise RuntimeError(f"{task_id}: need >=3/3 labels, got {positives}/{negatives}")
    return labels


def validate_probe(labels: list[tuple[Path, bool, str]], probe: Any) -> tuple[bool, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for path, truth, candidate_sha in labels:
        try:
            result = probe(str(path))
            verdict = str(result.get("verdict", "")).upper()
            prediction: bool | str = verdict == "PASS" if verdict in {"PASS", "FAIL"} else f"ERROR:{verdict or 'EMPTY'}"
            report = result.get("report")
            margins = result.get("margins")
        except Exception as exc:
            prediction = f"CRASH:{type(exc).__name__}:{exc}"
            report = None
            margins = None
        rows.append(
            {
                "candidate_path": str(path.relative_to(PROJECT_ROOT)),
                "candidate_sha256": candidate_sha,
                "truth": truth,
                "prediction": prediction,
                "agreement": prediction is truth,
                "report": report,
                "margins": margins,
            }
        )
    return all(row["agreement"] for row in rows), rows


def feedback_for(rows: list[dict[str, Any]]) -> str:
    mismatches = [row for row in rows if not row["agreement"]]
    lines = ["\n## Validation feedback from the previous attempt"]
    for row in mismatches[:8]:
        lines.append(
            f"- truth={row['truth']} prediction={row['prediction']} "
            f"margins={row['margins']} sample={row['candidate_sha256']}"
        )
    lines.append("Fix the exact measurement/threshold mismatch and resend the full module.")
    return "\n".join(lines)


def generate_task(
    *,
    task_id: str,
    checker: str,
    labels: list[tuple[Path, bool, str]],
    validation_sha256: str,
    output_root: Path,
    model: str,
    attempts: int,
) -> dict[str, Any]:
    from openai import OpenAI

    output_root.mkdir(parents=True, exist_ok=True)
    canonical = output_root / f"{task_id}_probe_gen.py"
    marker = Path(str(canonical) + ".FROZEN")
    if canonical.exists() != marker.exists():
        raise RuntimeError(f"partial frozen-probe state requires audit: {canonical}")
    if canonical.exists() and marker.exists():
        marker_payload = json.loads(marker.read_text(encoding="utf-8"))
        if marker_payload.get("validation_summary_sha256") != validation_sha256:
            raise RuntimeError(f"existing probe was frozen against different validation data: {canonical}")
        if marker_payload.get("probe_sha256") != sha256_file(canonical):
            raise RuntimeError(f"existing probe hash does not match marker: {canonical}")
        module = load_module(canonical, f"phychip_probe_resume_{hashlib.sha256(task_id.encode()).hexdigest()[:8]}")
        agreement, rows = validate_probe(labels, module.probe)
        if not agreement:
            raise RuntimeError(f"existing frozen probe no longer agrees with validation corpus: {canonical}")
        return {**marker_payload, "resumed": True, "resume_score": len(rows)}
    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )
    feedback = ""
    history: list[dict[str, Any]] = []
    for attempt in range(1, attempts + 1):
        task_toolbox = TOOLBOX_DOC + f'\nFor this module, the exact frozen TASK_ID is "{task_id}".\n'
        prompt = PROMPT.format(checker=checker, toolbox=task_toolbox, contract=CONTRACT, feedback=feedback)
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0.2,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            if "temperature" not in str(exc):
                raise
            response = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}]
            )
        code = extract_code(response.choices[0].message.content or "")
        if code is None:
            feedback = "\n## Previous attempt returned no Python code block."
            history.append({"attempt": attempt, "status": "no_code"})
            continue
        violations = contract_violations(code, task_id)
        candidate = Path(str(canonical) + f".attempt{attempt}")
        candidate.write_text(code, encoding="utf-8")
        if violations:
            feedback = "\n## Contract violations\n" + "\n".join(f"- {item}" for item in violations)
            history.append({"attempt": attempt, "status": "contract_reject", "violations": violations})
            continue
        try:
            module = load_module(candidate, f"phychip_probe_{attempt}_{hashlib.sha256(task_id.encode()).hexdigest()[:8]}")
            agreement, rows = validate_probe(labels, module.probe)
        except Exception as exc:
            feedback = f"\n## Import/validation crash\n- {type(exc).__name__}: {exc}"
            history.append({"attempt": attempt, "status": "crash", "error": feedback})
            continue
        score = sum(row["agreement"] for row in rows)
        history.append({"attempt": attempt, "status": "agreement" if agreement else "mismatch", "score": score, "total": len(rows)})
        if agreement:
            shutil.copyfile(candidate, canonical)
            marker_payload = {
                "schema_version": 1,
                "task_id": task_id,
                "model": model,
                "attempt": attempt,
                "score": score,
                "total": len(rows),
                "checker_sha256": hashlib.sha256(checker.encode("utf-8")).hexdigest(),
                "validation_summary_sha256": validation_sha256,
                "probe_sha256": sha256_file(canonical),
                "rows": rows,
                "history": history,
            }
            marker.write_text(json.dumps(marker_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
            rejected = Path(str(canonical) + ".REJECTED")
            if rejected.exists():
                rejected.unlink()
            return marker_payload
        feedback = feedback_for(rows)
    rejected = Path(str(canonical) + ".REJECTED")
    rejected.write_text(json.dumps({"task_id": task_id, "model": model, "history": history}, indent=2) + "\n", encoding="utf-8")
    raise RuntimeError(f"no generated probe reached full agreement for {task_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-summary", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("external/phy-chip-bench/v1/bench_v1.jsonl"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--task", choices=TASK_IDS, action="append")
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--attempts", type=int, default=5)
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing")
    summary_path = args.validation_summary if args.validation_summary.is_absolute() else PROJECT_ROOT / args.validation_summary
    dataset_path = args.dataset if args.dataset.is_absolute() else PROJECT_ROOT / args.dataset
    output_root = args.output_root if args.output_root.is_absolute() else PROJECT_ROOT / args.output_root
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checkers = load_dataset_checkers(dataset_path)
    selected = args.task or TASK_IDS
    results = []
    for task_id in selected:
        results.append(
            generate_task(
                task_id=task_id,
                checker=checkers[task_id],
                labels=validation_labels(summary, task_id),
                validation_sha256=sha256_file(summary_path),
                output_root=output_root,
                model=args.model,
                attempts=args.attempts,
            )
        )
    print(json.dumps({"status": "ALL_PHYCHIP_PROBES_FROZEN", "tasks": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
