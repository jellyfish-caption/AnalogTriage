"""Small round-0 generation pilot for the isolated PhyChip-v1 subset.

This script intentionally performs no retry, solver routing, or VLM call.  It
asks the model for a DUT-only SPICE subcircuit, evaluates it with the frozen
external adapter, and records PASS / FAIL / ERROR plus output-contract failures.
The pilot answers whether the adapted benchmark produces a useful population
before any method comparison is attempted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments import phychip_v1_adapter as adapter


DEFAULT_QUALIFICATION = Path(
    "experiments/phychip_v1_runs/qualification_20260717_v2/summary.json"
)
DEFAULT_OUTPUT_ROOT = Path("experiments/phychip_v1_runs/round0_pilot")

INTERFACE_NOTES = {
    "tier0-current-mirror-l2-v01": (
        "The external evaluator supplies NMOS model NMOSMOD. Port ref is the "
        "diode/reference node driven by the frozen 100 uA reference branch; "
        "port out is the output drain; port vss is ground."
    ),
    "tier0-cs-stage-l2-v01": (
        "The external evaluator supplies NMOS model NMOSMOD, the biased/AC/step "
        "input at vin, the load at vout, and the vdd/vss rails."
    ),
    "tier0-inv-amp-l2-v01": (
        "The external evaluator supplies the input source, +/-15 V rails, and "
        "the 10 kohm || 10 pF output load. Behavioral E/G sources are allowed."
    ),
    "tier0-noninv-amp-l2-v01": (
        "The external evaluator supplies the input source, +/-5 V rails, and "
        "the 10 pF output load. Behavioral E/G sources are allowed."
    ),
    "tier1-sallen-key-l3-v01": (
        "The external evaluator supplies the AC source, supply corners, output "
        "load, analyses, and all corner measurements. Behavioral E/G sources "
        "are allowed."
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def adapted_prompt(task_id: str, official_prompt: str) -> str:
    contract = adapter.TASKS[task_id]
    allowed = ", ".join(sorted(contract.allowed_devices))
    ports = " ".join(contract.ports)
    return f"""You are solving a circuit-generation benchmark task.

OFFICIAL ELECTRICAL SPECIFICATION
{official_prompt.strip()}

ADAPTED ISOLATED-DUT OUTPUT CONTRACT
This contract supersedes any request in the official text to emit a complete
testbench, analysis, model declaration, or .measure statement. The evaluator
owns the supply, stimulus, load, device model, analyses, and measurements.

Return exactly one fenced `spice` code block containing only:

.subckt DUT {ports}
... DUT elements ...
.ends DUT

The port order and names must be exact. Allowed element initials are:
{allowed}. Do not emit voltage/current sources, .model, .param, .include,
.control, .ac, .dc, .tran, .measure, .print, .plot, or any content outside the
DUT subcircuit. Do not reproduce or modify the evaluator.

Interface note: {INTERFACE_NOTES[task_id]}

Choose a complete topology and concrete component values that satisfy the
official electrical specification under the frozen external evaluator.
"""


def extract_candidate(response: str) -> str | None:
    fenced = re.findall(
        r"```(?:spice|sp|cir|netlist)?\s*\n(.*?)```",
        response,
        flags=re.IGNORECASE | re.DOTALL,
    )
    candidates = [block.strip() for block in fenced if ".subckt" in block.lower()]
    search_space = max(candidates, key=len) if candidates else response
    match = re.search(
        r"(?ims)^\s*(\.subckt\s+dut\b.*?^\s*\.ends(?:\s+dut)?\s*)$",
        search_space,
    )
    return match.group(1).strip() + "\n" if match else None


def summarize(payload: dict[str, Any]) -> dict[str, Any]:
    task_ids = payload["task_ids"]
    trials = payload["trials"]
    by_task: dict[str, dict[str, int]] = {}
    for task_id in task_ids:
        selected = [trial for trial in trials if trial["task_id"] == task_id]
        by_task[task_id] = {
            "completed": len(selected),
            "PASS": sum(trial["result"]["verdict"] == "PASS" for trial in selected),
            "FAIL": sum(trial["result"]["verdict"] == "FAIL" for trial in selected),
            "ERROR": sum(trial["result"]["verdict"] == "ERROR" for trial in selected),
            "candidate_policy_FAIL": sum(
                trial["result"].get("reason") == "candidate_policy" for trial in selected
            ),
            "no_DUT_output": sum(
                trial["result"].get("reason") == "no_dut_output" for trial in selected
            ),
            "api_ERROR": sum(
                trial["result"].get("reason") == "api_error" for trial in selected
            ),
        }
    return {
        "completed": len(trials),
        "expected": len(task_ids) * int(payload["samples_per_task"]),
        "PASS": sum(trial["result"]["verdict"] == "PASS" for trial in trials),
        "FAIL": sum(trial["result"]["verdict"] == "FAIL" for trial in trials),
        "ERROR": sum(trial["result"]["verdict"] == "ERROR" for trial in trials),
        "by_task": by_task,
    }


def persist(output_root: Path, payload: dict[str, Any]) -> None:
    payload["summary"] = summarize(payload)
    write_json(output_root / "summary.json", payload)


def call_model(
    client: Any,
    model: str,
    prompt: str,
    temperature: float,
    attempts: int,
) -> tuple[str | None, dict[str, Any], str | None]:
    last_error: str | None = None
    for attempt in range(1, attempts + 1):
        try:
            completion = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Generate the requested SPICE DUT. Obey the isolated "
                            "output contract exactly and return one code block."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            response = completion.choices[0].message.content
            if response:
                usage = {
                    "prompt_tokens": getattr(completion.usage, "prompt_tokens", None),
                    "completion_tokens": getattr(
                        completion.usage, "completion_tokens", None
                    ),
                    "api_attempt": attempt,
                }
                return response, usage, None
            last_error = "empty response"
        except Exception as exc:  # API/provider failures are recorded, never circuit FAIL.
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt < attempts:
            time.sleep(10 * attempt)
    return None, {"api_attempt": attempts}, last_error


def validate_preconditions(
    dataset: Path,
    qualification: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    rows = adapter.load_rows(dataset)
    qualification_payload = json.loads(qualification.read_text(encoding="utf-8"))
    if not qualification_payload.get("all_qualified"):
        raise RuntimeError(f"adapter qualification is not green: {qualification}")
    qualified_ids = {
        item["task_id"]
        for item in qualification_payload.get("tasks", [])
        if item.get("qualified")
    }
    if qualified_ids != set(adapter.TASKS):
        raise RuntimeError(
            f"qualification task mismatch: {sorted(qualified_ids)} != "
            f"{sorted(adapter.TASKS)}"
        )
    return rows, qualification_payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=adapter.DEFAULT_DATASET)
    parser.add_argument("--qualification", type=Path, default=DEFAULT_QUALIFICATION)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--ngspice", default="ngspice")
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--samples-per-task", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--api-attempts", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    rows, _ = validate_preconditions(args.dataset, args.qualification)
    task_ids = list(adapter.TASKS)
    prompts = {
        task_id: adapted_prompt(task_id, str(rows[task_id]["prompt"]))
        for task_id in task_ids
    }
    preflight = {
        "task_ids": task_ids,
        "dataset": str(args.dataset),
        "qualification": str(args.qualification),
        "qualification_sha256": sha256_file(args.qualification),
        "adapter_sha256": sha256_file(Path(adapter.__file__)),
        "prompt_sha256": {
            task_id: adapter.sha256_text(prompt) for task_id, prompt in prompts.items()
        },
        "expected_trials": len(task_ids) * args.samples_per_task,
    }
    if args.preflight:
        print(json.dumps(preflight, indent=2, ensure_ascii=False))
        return

    if args.samples_per_task <= 0:
        parser.error("--samples-per-task must be positive")
    if (args.output_root / "summary.json").exists():
        raise FileExistsError(
            f"refusing to overwrite an existing pilot: {args.output_root}"
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    for task_id, prompt in prompts.items():
        task_dir = args.output_root / task_id
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "adapted_prompt.txt").write_text(prompt, encoding="utf-8")

    load_dotenv(PROJECT_ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing after loading .env")
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "design": (
            "round-0 feasibility pilot; no retry, no VLM, no solver, frozen "
            "DUT-only adapter"
        ),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "temperature": args.temperature,
        "samples_per_task": args.samples_per_task,
        "task_ids": task_ids,
        "dataset": str(args.dataset),
        "expected_phychip_commit": adapter.EXPECTED_PHYCHIP_COMMIT,
        "ngspice": args.ngspice,
        "preflight": preflight,
        "trials": [],
    }
    persist(args.output_root, payload)

    for task_id in task_ids:
        contract = adapter.TASKS[task_id]
        for sample in range(args.samples_per_task):
            trial_dir = args.output_root / task_id / f"sample_{sample:03d}"
            trial_dir.mkdir(parents=True, exist_ok=False)
            print(
                f"[{len(payload['trials']) + 1}/{preflight['expected_trials']}] "
                f"{task_id} sample={sample}",
                flush=True,
            )
            response, usage, api_error = call_model(
                client,
                args.model,
                prompts[task_id],
                args.temperature,
                args.api_attempts,
            )
            if response is None:
                result = {
                    "task_id": task_id,
                    "verdict": "ERROR",
                    "reason": "api_error",
                    "detail": api_error,
                }
                candidate = None
            else:
                (trial_dir / "response.md").write_text(response, encoding="utf-8")
                candidate = extract_candidate(response)
                if candidate is None:
                    result = {
                        "task_id": task_id,
                        "verdict": "FAIL",
                        "reason": "no_dut_output",
                        "detail": "response did not contain a complete .subckt DUT block",
                    }
                else:
                    (trial_dir / "candidate.sp").write_text(candidate, encoding="utf-8")
                    result = adapter.evaluate_candidate(
                        contract,
                        rows[task_id],
                        candidate,
                        args.ngspice,
                        trial_dir / "evaluation",
                        args.timeout,
                    )
            trial = {
                "task_id": task_id,
                "sample": sample,
                "response_path": (
                    str(trial_dir / "response.md") if response is not None else None
                ),
                "candidate_path": (
                    str(trial_dir / "candidate.sp") if candidate is not None else None
                ),
                "usage": usage,
                "result": result,
            }
            payload["trials"].append(trial)
            persist(args.output_root, payload)
            print(
                f"  -> {result['verdict']} ({result.get('reason', 'unknown')})",
                flush=True,
            )

    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    persist(args.output_root, payload)
    print("# SUMMARY " + json.dumps(payload["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
