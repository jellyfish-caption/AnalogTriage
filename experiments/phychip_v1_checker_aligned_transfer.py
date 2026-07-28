"""Prospective paired AnalogPro/checker-aligned-routing confirmatory runner.

The population and protocol were registered before the independent round-0
cohort outcomes were inspected.  Both arms start from every registered
analog-3 task/sample identity.  The treatment runs the frozen 300-call
checker-aligned numerical search before each AnalogPro revision; a numerical
candidate is committed only after an independent second official-checker PASS.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = PROJECT_ROOT / "experiments"
for path in (EXPERIMENTS, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments import phychip_v1_expanded_adapter as adapter
from experiments import phychip_v1_expanded_round0 as expanded_round0
from experiments import phychip_v1_expanded_transfer as expanded_transfer
from experiments import phychip_v1_round0 as round0_base
from experiments import phychip_v1_transfer as base


CAMPAIGN_ID = "phychip-v1-analog3-checker-aligned-confirmatory-v1"
TASK_IDS = [
    "tier0-current-mirror-l2-v01",
    "tier0-cs-stage-l2-v01",
    "tier0-diff-pair-l2-v01",
]
ARMS = ("analogpro", "checker_aligned_routing")
EXPECTED_UNITS = 60
EXPECTED_SOURCE_TRIALS = 300
ROUND0_PAIRED = True
SOURCE_SAMPLING_POLICY = "shared frozen round-0 candidates across arms"
EXPECTED_SOURCE_SHA256 = "d312b10dfb29c15fa4edb62db305e37ca218e8c2e17839eeb202736479f530b2"
EXPECTED_REGISTRATION_SHA256 = "709892efb4aad300207294352c219053e91860d595b0af7d33ef556755524a5b"
DEFAULT_SOURCE = Path(
    "experiments/phychip_v1_runs/"
    "round0_checker_aligned_confirmatory15_n20_gpt-5.4-mini_99791/summary.json"
)
DEFAULT_REGISTRATION = Path(
    "experiments/phychip_v1_checker_aligned_confirmatory_registration.json"
)
DEFAULT_QUALIFICATION = Path(
    "experiments/phychip_v1_runs/qualification_all_l2l3_20260721_v2/summary.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_registered_search() -> None:
    """Install the exact expanded checker objective used by the post-hoc audit."""
    base.adapter = expanded_round0.AdapterFacade
    base.parse_measurements = expanded_transfer.parse_measurements
    base.metric_loss = expanded_transfer.metric_loss
    base.numeric_parameters = expanded_transfer.numeric_parameters
    round0_base.adapter = expanded_round0.AdapterFacade
    round0_base.INTERFACE_NOTES.update(expanded_round0.INTERFACE_NOTES)


def verify_registration(path: Path) -> dict[str, Any]:
    if sha256_file(path) != EXPECTED_REGISTRATION_SHA256:
        raise RuntimeError("confirmatory registration hash mismatch")
    registration = json.loads(path.read_text(encoding="utf-8"))
    if registration.get("campaign_id") != CAMPAIGN_ID:
        raise RuntimeError("confirmatory campaign mismatch")
    population = registration.get("confirmatory_population", {})
    if population.get("task_ids") != TASK_IDS:
        raise RuntimeError("confirmatory task population mismatch")
    if int(population.get("paired_units_per_arm", -1)) != EXPECTED_UNITS:
        raise RuntimeError("confirmatory unit count mismatch")
    paired = registration.get("paired_design", {})
    if paired.get("arms") != list(ARMS):
        raise RuntimeError("confirmatory arms mismatch")
    if int(paired.get("maximum_additional_revisions", -1)) != 2:
        raise RuntimeError("confirmatory revision allowance mismatch")
    treatment = paired.get("treatment", {})
    if int(treatment.get("search_call_cap_per_route", -1)) != 300:
        raise RuntimeError("confirmatory search budget mismatch")
    return registration


def verify_qualification(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_task = {str(item["task_id"]): item for item in payload.get("tasks", [])}
    for task_id in TASK_IDS:
        if not by_task.get(task_id, {}).get("qualified"):
            raise RuntimeError(f"adapter qualification is not green: {task_id}")


def load_source(source_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load all registered identities without conditioning on any result field."""
    if sha256_file(source_path) != EXPECTED_SOURCE_SHA256:
        raise RuntimeError("confirmatory round-0 source hash mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    summary = source.get("summary", {})
    if summary.get("completed") != EXPECTED_SOURCE_TRIALS or summary.get("expected") != EXPECTED_SOURCE_TRIALS:
        raise RuntimeError(f"confirmatory source is incomplete: {summary}")
    if source.get("model") != "gpt-5.4-mini" or source.get("temperature") != 1.0:
        raise RuntimeError("confirmatory source model/temperature mismatch")

    selected = [
        trial for trial in source.get("trials", [])
        if str(trial.get("task_id")) in TASK_IDS
    ]
    identities: set[tuple[str, int]] = set()
    counts: Counter[str] = Counter()
    for trial in selected:
        task_id = str(trial["task_id"])
        sample = int(trial["sample"])
        identity = (task_id, sample)
        if identity in identities:
            raise RuntimeError(f"duplicate source identity: {identity}")
        identities.add(identity)
        counts[task_id] += 1
        if sample not in range(20):
            raise RuntimeError(f"source sample outside registered range: {identity}")
        candidate_value = trial.get("candidate_path")
        if candidate_value:
            candidate_path = PROJECT_ROOT / str(candidate_value)
            if not candidate_path.is_file():
                raise FileNotFoundError(candidate_path)
            candidate = candidate_path.read_text(encoding="utf-8")
            if adapter.sha256_text(candidate) != trial.get("result", {}).get("candidate_sha256"):
                raise RuntimeError(f"source candidate hash mismatch: {identity}")
        elif trial.get("result", {}).get("reason") not in {"no_dut_output", "api_error"}:
            raise RuntimeError(f"source trial has unexplained missing DUT: {identity}")
        if trial.get("result", {}).get("verdict") not in {"PASS", "FAIL", "ERROR"}:
            raise RuntimeError(f"invalid source verdict: {identity}")
    expected_identities = {(task_id, sample) for task_id in TASK_IDS for sample in range(20)}
    if identities != expected_identities or counts != Counter({task_id: 20 for task_id in TASK_IDS}):
        raise RuntimeError(f"source is not the registered 60-unit population: {counts}")
    return source, selected


def project_relative(path: Path) -> str:
    resolved = path.resolve()
    if resolved != PROJECT_ROOT and PROJECT_ROOT not in resolved.parents:
        raise RuntimeError(f"artifact path escapes project root: {resolved}")
    return str(resolved.relative_to(PROJECT_ROOT))


def normalize_search_paths(search: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(search)
    for key in ("candidate_path", "best_candidate_path"):
        value = normalized.get(key)
        if value:
            normalized[key] = project_relative(Path(str(value)))
    return normalized


def payload_for_search(
    search: dict[str, Any], *, replay_mismatch: bool = False
) -> str:
    """Frozen path-conditioned payload policy for every non-committed search."""
    if replay_mismatch:
        return (
            "Routing/probe status: the numerical search reported an official-checker "
            "PASS, but the required independent replay did not reproduce PASS. Treat "
            "this as an infrastructure/search ERROR, not circuit evidence, and do not "
            "commit the numerical candidate."
        )
    return base.route_payload(search)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    states = Counter(str(record["final_result"].get("verdict")) for record in records)
    by_task: dict[str, Counter[str]] = defaultdict(Counter)
    route_events: Counter[str] = Counter()
    replay_states: Counter[str] = Counter()
    search_calls = 0
    for record in records:
        by_task[str(record["task_id"])][str(record["final_result"].get("verdict"))] += 1
        for route in record.get("routes", []):
            route_events[str(route.get("effective_route", route.get("route")))] += 1
            search_calls += int(route.get("actual_calls", 0))
            replay = route.get("independent_path_a_replay")
            if isinstance(replay, dict):
                replay_states[str(replay.get("verdict"))] += 1
    return {
        "completed": len(records),
        "expected": EXPECTED_UNITS,
        "PASS": states["PASS"],
        "FAIL": states["FAIL"],
        "ERROR": states["ERROR"],
        "by_task": {task: dict(counts) for task, counts in sorted(by_task.items())},
        "route_events": dict(sorted(route_events.items())),
        "path_a_independent_replay_states": dict(sorted(replay_states.items())),
        "official_checker_search_calls": search_calls,
    }


def run(args: argparse.Namespace) -> None:
    configure_registered_search()
    source_path = (args.source if args.source.is_absolute() else PROJECT_ROOT / args.source).resolve(strict=True)
    registration_path = (
        args.registration if args.registration.is_absolute() else PROJECT_ROOT / args.registration
    ).resolve(strict=True)
    qualification_path = (
        args.qualification if args.qualification.is_absolute() else PROJECT_ROOT / args.qualification
    ).resolve(strict=True)
    dataset_path = (args.dataset if args.dataset.is_absolute() else PROJECT_ROOT / args.dataset).resolve(strict=True)
    output_root = (args.output_root if args.output_root.is_absolute() else PROJECT_ROOT / args.output_root).resolve()
    if output_root.exists():
        existing = sorted(path.name for path in output_root.iterdir())
        if existing != ["_registration"] or not (output_root / "_registration").is_dir():
            raise FileExistsError(f"refusing to overwrite output root: {output_root}")

    verify_registration(registration_path)
    verify_qualification(qualification_path)
    source, trials = load_source(source_path)
    rows, _ = adapter.load_rows(dataset_path)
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
    payload: dict[str, Any] = {
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "arm": args.arm,
        "model": args.model,
        "temperature": args.temperature,
        "vlm_temperature": 0.0,
        "max_additional_revisions": args.revisions,
        "total_candidate_versions": args.revisions + 1,
        "checker_aligned_routing": args.arm == "checker_aligned_routing",
        "search_budget_per_failed_candidate": args.search_budget if args.arm == "checker_aligned_routing" else 0,
        "search_seed_policy": "1000 + sample index" if args.arm == "checker_aligned_routing" else None,
        "search_workers": 1 if args.arm == "checker_aligned_routing" else None,
        "path_a_independent_official_replay_required": args.arm == "checker_aligned_routing",
        "path_b_payload": "frozen budget-scoped base.route_payload" if args.arm == "checker_aligned_routing" else None,
        "path_a_replay_mismatch_payload": "frozen infrastructure/search ERROR payload" if args.arm == "checker_aligned_routing" else None,
        "round0_paired": ROUND0_PAIRED,
        "source_sampling_policy": SOURCE_SAMPLING_POLICY,
        "provider_retry_seed_locked": False,
        "source": str(args.source),
        "source_sha256": sha256_file(source_path),
        "source_summary": source["summary"],
        "registration": str(args.registration),
        "registration_sha256": sha256_file(registration_path),
        "task_ids": TASK_IDS,
        "paired_candidate_units": EXPECTED_UNITS,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "records": records,
    }
    base.write_json(output_root / "summary.json", {**payload, "summary": summarize(records)})

    for ordinal, trial in enumerate(trials, 1):
        task_id = str(trial["task_id"])
        sample = int(trial["sample"])
        case_dir = output_root / task_id / f"sample_{sample:03d}"
        case_dir.mkdir(parents=True, exist_ok=False)
        current_candidate, source_candidate_path, current_stdout, surrogate = (
            expanded_transfer.source_candidate_and_stdout(trial, task_id)
        )
        if source_candidate_path is not None:
            source_candidate_path = source_candidate_path.resolve(strict=True)
        current_result = dict(trial["result"])
        record: dict[str, Any] = {
            "ordinal": ordinal,
            "task_id": task_id,
            "sample": sample,
            "round0_candidate_path": (
                project_relative(source_candidate_path)
                if source_candidate_path is not None else None
            ),
            "round0_candidate_sha256": adapter.sha256_text(current_candidate),
            "round0_surrogate_policy": surrogate,
            "round0_result": current_result,
            "rounds": [],
            "routes": [],
        }
        print(
            f"CASE_START {ordinal}/{EXPECTED_UNITS} arm={args.arm} task={task_id} sample={sample}",
            flush=True,
        )

        if current_result.get("verdict") != "PASS":
            for revision in range(1, args.revisions + 1):
                round_dir = case_dir / f"revision_{revision}"
                round_dir.mkdir(parents=True, exist_ok=False)
                input_path = round_dir / "input_candidate.sp"
                input_path.write_text(current_candidate, encoding="utf-8", newline="\n")
                round_record: dict[str, Any] = {
                    "revision": revision,
                    "input_candidate_sha256": adapter.sha256_text(current_candidate),
                    "input_result": current_result,
                }
                routing_text: str | None = None

                if args.arm == "checker_aligned_routing":
                    search_dir = round_dir / "checker_aligned_search"
                    try:
                        raw_search = base.parameter_search(
                            task_id=task_id,
                            row=rows[task_id],
                            candidate=current_candidate,
                            ngspice=args.ngspice,
                            timeout=args.timeout,
                            budget=args.search_budget,
                            seed=1000 + sample,
                            artifact_dir=search_dir,
                        )
                        search = normalize_search_paths(raw_search)
                    except Exception as exc:
                        trace_path = search_dir / "search_trace.jsonl"
                        actual_calls = 0
                        if trace_path.is_file():
                            actual_calls = sum(
                                1 for raw in trace_path.read_text(encoding="utf-8").splitlines()
                                if raw.strip()
                            )
                        search = {
                            "route": "ERROR",
                            "effective_route": "ERROR_exception",
                            "reason": "search_exception",
                            "detail": f"{type(exc).__name__}: {exc}",
                            "budget": args.search_budget,
                            "actual_calls": actual_calls,
                            "budget_scoped": True,
                        }
                    search["search_seed"] = 1000 + sample
                    search["effective_route"] = str(search.get("effective_route", search.get("route")))

                    if search.get("route") == "A":
                        solved_path = (PROJECT_ROOT / str(search["candidate_path"])).resolve(strict=True)
                        solved = solved_path.read_text(encoding="utf-8")
                        replay_dir = round_dir / "independent_path_a_replay"
                        replay = adapter.evaluate_candidate(
                            adapter.TASKS[task_id], rows[task_id], solved,
                            args.ngspice, replay_dir, args.timeout,
                        )
                        search["independent_path_a_replay"] = replay
                        if replay.get("verdict") == "PASS":
                            search["effective_route"] = "A_checker_aligned_reverified"
                            record["routes"].append(search)
                            round_record["route"] = search
                            round_record["result"] = replay
                            record["rounds"].append(round_record)
                            current_candidate = solved
                            current_result = replay
                            replay_stdout = replay_dir / "stdout.log"
                            current_stdout = replay_stdout.read_text(encoding="utf-8", errors="replace") if replay_stdout.is_file() else ""
                            break
                        search["effective_route"] = "ERROR_path_a_replay_mismatch"
                        routing_text = payload_for_search(search, replay_mismatch=True)
                    else:
                        routing_text = payload_for_search(search)
                    search["payload_sha256"] = hashlib.sha256((routing_text or "").encode("utf-8")).hexdigest()
                    record["routes"].append(search)
                    round_record["route"] = search

                figure_path = round_dir / "diagnostic.png"
                metrics, loss, details = base.render_diagnostic_figure(
                    task_id, current_result, current_stdout, figure_path
                )
                round_record["input_metrics"] = metrics
                round_record["input_continuous_loss"] = loss
                base.write_json(
                    round_dir / "diagnostic_metrics.json",
                    {"metrics": metrics, "loss": loss, "details": details},
                )
                measured = base.compact_measurement_text(current_stdout)
                diagnosis, diagnosis_usage, diagnosis_error = base.vlm_diagnosis(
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
                        "candidate_sha256": adapter.sha256_text(current_candidate),
                    }
                    round_record["result"] = current_result
                    record["rounds"].append(round_record)
                    break
                (round_dir / "diagnosis.md").write_text(diagnosis, encoding="utf-8", newline="\n")
                prompt = base.revision_prompt(
                    task_id=task_id,
                    official_prompt=str(rows[task_id]["prompt"]),
                    candidate=current_candidate,
                    result=current_result,
                    measurements=measured,
                    diagnosis=diagnosis,
                    routing=routing_text,
                )
                (round_dir / "revision_prompt.md").write_text(prompt, encoding="utf-8", newline="\n")
                response, generation_usage, generation_error = base.api_call(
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
                        "candidate_sha256": adapter.sha256_text(current_candidate),
                    }
                    round_record["result"] = current_result
                    record["rounds"].append(round_record)
                    break
                (round_dir / "response.md").write_text(response, encoding="utf-8", newline="\n")
                proposed = base.extract_candidate(response)
                if proposed is None:
                    current_result = {
                        "verdict": "FAIL",
                        "reason": "no_dut_output",
                        "detail": "response did not contain a complete .subckt DUT block",
                        "candidate_sha256": adapter.sha256_text(current_candidate),
                    }
                    round_record["result"] = current_result
                    record["rounds"].append(round_record)
                    continue
                (round_dir / "candidate.sp").write_text(proposed, encoding="utf-8", newline="\n")
                evaluation_dir = round_dir / "evaluation"
                evaluated = adapter.evaluate_candidate(
                    adapter.TASKS[task_id], rows[task_id], proposed,
                    args.ngspice, evaluation_dir, args.timeout,
                )
                round_record["result"] = evaluated
                record["rounds"].append(round_record)
                current_candidate = proposed
                current_result = evaluated
                stdout_path = evaluation_dir / "stdout.log"
                current_stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
                if current_result.get("verdict") == "PASS":
                    break

        final_path = case_dir / "final_candidate.sp"
        final_path.write_text(current_candidate, encoding="utf-8", newline="\n")
        final_hash = adapter.sha256_text(current_candidate)
        current_result.setdefault("candidate_sha256", final_hash)
        record["final_candidate_path"] = project_relative(final_path)
        record["final_candidate_sha256"] = final_hash
        record["final_result"] = current_result
        records.append(record)
        base.append_jsonl(output_root / "case_records.jsonl", record)
        base.write_json(output_root / "summary.json", {**payload, "records": records, "summary": summarize(records)})
        print(
            f"CASE_END {ordinal}/{EXPECTED_UNITS} arm={args.arm} "
            f"verdict={current_result.get('verdict')} reason={current_result.get('reason')}",
            flush=True,
        )

    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["records"] = records
    payload["summary"] = summarize(records)
    base.write_json(output_root / "summary.json", payload)
    print("FINAL_SUMMARY " + json.dumps(payload["summary"], ensure_ascii=False, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--registration", type=Path, default=DEFAULT_REGISTRATION)
    parser.add_argument("--qualification", type=Path, default=DEFAULT_QUALIFICATION)
    parser.add_argument("--dataset", type=Path, default=adapter.DEFAULT_DATASET)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--ngspice", required=True)
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--revisions", type=int, default=2)
    parser.add_argument("--search-budget", type=int, default=300)
    parser.add_argument("--api-attempts", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.model != "gpt-5.4-mini" or args.temperature != 1.0:
        parser.error("registered model/temperature is gpt-5.4-mini at 1.0")
    if args.revisions != 2 or args.search_budget != 300:
        parser.error("registered protocol requires two revisions and search budget 300")
    if args.api_attempts != 3:
        parser.error("registered provider transport allowance is exactly three attempts")
    run(args)


if __name__ == "__main__":
    main()
