"""Expanded 15-task AnalogPro versus routing+probe transfer comparison.

The frozen five-task implementation remains unchanged.  This wrapper reuses
its API, revision, VLM, oracle-first search, and artifact logic while swapping
in the independently qualified expanded adapter and checker-aligned losses for
the ten additional task families.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments import phychip_v1_expanded_adapter as expanded
from experiments import phychip_v1_expanded_round0 as expanded_round0
from experiments import phychip_v1_transfer as base


EXPECTED_SAMPLES_PER_TASK = 20
EXPECTED_TASKS = 15
EXPECTED_UNITS = EXPECTED_SAMPLES_PER_TASK * EXPECTED_TASKS
CAMPAIGN_ID = "phychip-v1-expanded15-paired-transfer-gpt54mini-v1"
DEFAULT_SOURCE = Path("runs/round0/summary.json")
DEFAULT_QUALIFICATION = Path("runs/qualification/summary.json")
ORIGINAL_METRIC_LOSS = base.metric_loss
ORIGINAL_PARSE_MEASUREMENTS = base.parse_measurements
ORIGINAL_NUMERIC_PARAMETERS = base.numeric_parameters
ORIGINAL_SUMMARIZE = base.summarize
ORIGINAL_WRITE_JSON = base.write_json


def parse_measurements(text: str) -> dict[str, float]:
    values = ORIGINAL_PARSE_MEASUREMENTS(text)
    repeated_names = (
        "vout_dc",
        "psrr_1k",
        "psrr_1m",
        "peak_gain",
        "vref",
        "iq",
        "psrr_dc",
    )
    number = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
    for name in repeated_names:
        found = []
        for raw in re.findall(rf"(?i)\b{re.escape(name)}\s*=\s*{number}", text):
            try:
                value = float(raw)
            except ValueError:
                continue
            if math.isfinite(value):
                found.append(value)
        if found:
            values[name] = found[-1]
            if len(found) > 1:
                for index, value in enumerate(found[:9], start=1):
                    values[f"{name}_c{index}"] = value
    printed_vout = re.findall(rf"(?i)v\(vout\)\s*=\s*{number}", text)
    if printed_vout:
        try:
            values["vout_dc_print"] = float(printed_vout[-1])
        except ValueError:
            pass
    printed_i_vdd = re.findall(rf"(?i)i\(vdd\)\s*=\s*{number}", text)
    if printed_i_vdd:
        try:
            values["i_vdd"] = float(printed_i_vdd[-1])
        except ValueError:
            pass
    return values


def metric_loss(
    task_id: str, metrics: dict[str, float]
) -> tuple[float, list[dict[str, Any]]]:
    if task_id in {
        "tier0-current-mirror-l2-v01",
        "tier0-cs-stage-l2-v01",
        "tier0-inv-amp-l2-v01",
        "tier0-noninv-amp-l2-v01",
        "tier1-sallen-key-l3-v01",
    }:
        return ORIGINAL_METRIC_LOSS(task_id, metrics)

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

    def window(value: float, lower: float, upper: float) -> float:
        return base.window_loss(value, lower, upper)

    def lower(value: float, threshold: float, scale: float) -> float:
        return base.hinge_lower(value, threshold, scale)

    def upper(value: float, threshold: float, scale: float) -> float:
        return base.hinge_upper(value, threshold, scale)

    if task_id == "tier0-diff-pair-l2-v01":
        power, av = need("pwr_mw"), need("av_dc_db")
        at_bw, lo, hi = need("av_at_bw"), need("av_icmr_lo"), need("av_icmr_hi")
        if av is not None:
            add("av_dc_db", av, "41 <= x <= 47", window(av, 41.0, 47.0))
        if av is not None and at_bw is not None:
            add("bw_drop_db", av - at_bw, "<= 3", upper(av - at_bw, 3.0, 3.0))
        if power is not None:
            add("pwr_mw", power, "abs(x) <= 1.6", upper(abs(power), 1.6, 1.6))
        if av is not None and lo is not None:
            add("icmr_lo_delta", abs(lo - av), "<= 2", upper(abs(lo - av), 2.0, 2.0))
        if av is not None and hi is not None:
            add("icmr_hi_delta", abs(hi - av), "<= 2", upper(abs(hi - av), 2.0, 2.0))

    elif task_id == "tier0-summing-amp-l2-v01":
        gdc, ghf = need("gain_dc_db"), need("gain_5meg_db")
        vf, vmax, vmin = need("v_final"), need("v_max_post"), need("v_min_post")
        current = need("i_supply")
        if gdc is not None:
            add("gain_dc_db", gdc, "abs(x) <= 0.0873", upper(abs(gdc), 0.0873, 0.0873))
        if gdc is not None and ghf is not None:
            add("drop_5mhz_db", gdc - ghf, "<= 3", upper(gdc - ghf, 3.0, 3.0))
        if vf is not None:
            add("v_final", vf, "-0.105 <= x <= -0.095", window(vf, -0.105, -0.095))
        if vf is not None and vmax is not None:
            add("max_settle_error", abs(vmax - vf), "<= 0.0015", upper(abs(vmax - vf), 0.0015, 0.0015))
        if vf is not None and vmin is not None:
            add("min_settle_error", abs(vmin - vf), "<= 0.0015", upper(abs(vmin - vf), 0.0015, 0.0015))
        if current is not None:
            power_mw = abs(current) * 5.0 * 1000.0
            add("power_mw", power_mw, "< 2", upper(power_mw, 2.0, 2.0))

    elif task_id == "tier1-ldo-l2-v01":
        vdc, ripple = need("vout_dc"), need("ripple_pp")
        vf, vt, vmin = need("vout_final"), need("vout_t200"), need("vmin_step")
        if vdc is not None:
            add("vout_dc", vdc, "1.782 <= x <= 1.818", window(vdc, 1.782, 1.818))
        if ripple is not None:
            add("ripple_pp", ripple, "<= 0.005", upper(ripple, 0.005, 0.005))
        if vf is not None and vt is not None:
            add("settling_error", abs(vt - vf), "<= 0.018", upper(abs(vt - vf), 0.018, 0.018))
        if vf is not None and vmin is not None:
            add("transient_dip", vf - vmin, "<= 0.1", upper(vf - vmin, 0.1, 0.1))

    elif task_id == "tier1-buck-l2-v01":
        vout, ripple = need("vout_avg"), need("ripple_v")
        efficiency, settling = need("efficiency"), need("settle_err")
        if vout is not None:
            add("vout_avg", vout, "4.75 <= x <= 5.25", window(vout, 4.75, 5.25))
        if ripple is not None:
            add("ripple_v", ripple, "0 <= x <= 0.10", window(ripple, 0.0, 0.10))
        if efficiency is not None:
            add("efficiency", efficiency, ">= 0.80", lower(efficiency, 0.80, 0.80))
        if settling is not None:
            add("settle_err", settling, "abs(x) <= 0.10", upper(abs(settling), 0.10, 0.10))

    elif task_id == "tier1-ldo-l3-v01":
        corner_losses = []
        for corner in range(1, 10):
            vout = metrics.get(f"vout_dc_c{corner}")
            p1k = metrics.get(f"psrr_1k_c{corner}")
            p1m = metrics.get(f"psrr_1m_c{corner}")
            peak = metrics.get(f"peak_gain_c{corner}")
            if None in (vout, p1k, p1m, peak):
                loss = 100.0
            else:
                loss = (
                    window(float(vout), 2.28, 2.52)
                    + upper(float(p1k), -40.0, 20.0)
                    + upper(float(p1m), -15.0, 15.0)
                    + upper(float(peak), 6.0, 6.0)
                )
            corner_losses.append(loss)
            details.append({"metric": f"corner_{corner}", "target": "all four LDO specs; best 8/9", "violation": loss})
        return sum(sorted(corner_losses)[:8]), details

    elif task_id == "tier1-boost-l2-v01":
        vout, ripple = need("vout_avg"), need("ripple")
        efficiency, v7 = need("eff"), need("vout_7ms")
        if vout is not None:
            add("vout_avg", vout, "11.2 <= x <= 12.8", window(vout, 11.2, 12.8))
        if ripple is not None:
            add("ripple", ripple, "< 0.4", upper(ripple, 0.4, 0.4))
        if efficiency is not None:
            add("eff", efficiency, "> 0.85", lower(efficiency, 0.85, 0.85))
        if v7 is not None:
            add("vout_7ms", v7, "> 10.5", lower(v7, 10.5, 10.5))

    elif task_id == "tier1-bandgap-l3-v01":
        corner_losses = []
        for corner in range(1, 10):
            vref = metrics.get(f"vref_c{corner}")
            iq = metrics.get(f"iq_c{corner}")
            pdc = metrics.get(f"psrr_dc_c{corner}")
            p1k = metrics.get(f"psrr_1k_c{corner}")
            p1m = metrics.get(f"psrr_1m_c{corner}")
            if None in (vref, iq, pdc, p1k, p1m):
                loss = 100.0
            else:
                loss = (
                    window(float(vref), 1.2425, 1.2575)
                    + window(float(iq), 0.0, 200e-6)
                    + lower(float(pdc), 50.0, 50.0)
                    + lower(float(p1k), 45.0, 45.0)
                    + lower(float(p1m), 20.0, 20.0)
                )
            corner_losses.append(loss)
            details.append({"metric": f"corner_{corner}", "target": "all five bandgap specs; best 8/9", "violation": loss})
        return sum(sorted(corner_losses)[:8]), details

    elif task_id == "tier0-diff-amp-l2-v01":
        avdb, avmag = need("av_1k"), need("av_mag_1k")
        bw, acm, offset = need("bw_pt"), need("acm_1k"), need("vout_dc_print")
        if avmag is not None:
            add("av_mag_1k", avmag, "1.96 <= x <= 2.04", window(avmag, 1.96, 2.04))
        if avdb is not None and acm is not None:
            add("cmrr_db", avdb - acm, ">= 80", lower(avdb - acm, 80.0, 80.0))
        if bw is not None:
            add("bw_pt", bw, ">= 500e3", lower(bw, 500e3, 500e3))
        if offset is not None:
            add("vout_offset", abs(offset), "<= 0.005", upper(abs(offset), 0.005, 0.005))

    elif task_id == "tier1-level-shift-l2-v01":
        voh, vol = need("voh"), need("vol")
        tplh, tphl = need("tplh"), need("tphl")
        rise, fall, current = need("tr_out"), need("tf_out"), need("iddh_avg")
        if voh is not None:
            add("voh", voh, ">= 3.25", lower(voh, 3.25, 3.25))
        if vol is not None:
            add("vol", vol, "<= 0.05", upper(vol, 0.05, 0.05))
        for name, value, cap in (("tplh", tplh, 6e-9), ("tphl", tphl, 6e-9), ("tr_out", rise, 4e-9), ("tf_out", fall, 4e-9)):
            if value is not None:
                add(name, value, f"<= {cap}", upper(value, cap, cap))
        if current is not None:
            add("iddh_avg", abs(current), "<= 50e-6", upper(abs(current), 50e-6, 50e-6))

    elif task_id == "tier1-current-sense-l2-v01":
        g1k, gdc = need("gain_1k"), need("gain_dc")
        bw, acm, iq = need("f3db"), need("acm_1k"), need("i_vdd")
        if g1k is not None:
            add("gain_1k", g1k, "19.6 <= x <= 20.4", window(g1k, 19.6, 20.4))
        if gdc is not None:
            add("gain_dc", gdc, "19.6 <= x <= 20.4", window(gdc, 19.6, 20.4))
        if bw is not None:
            add("f3db", bw, ">= 200e3", lower(bw, 200e3, 200e3))
        if g1k is not None and acm is not None:
            cmrr = 999.0 if acm <= 0 else 20.0 * math.log10(g1k / acm)
            add("cmrr_db", cmrr, ">= 80", lower(cmrr, 80.0, 80.0))
        if iq is not None:
            add("iq", abs(iq), "<= 600e-6", upper(abs(iq), 600e-6, 600e-6))

    else:
        raise KeyError(task_id)

    return sum(float(item["violation"]) for item in details), details


def numeric_parameters(candidate: str):
    parameters = ORIGINAL_NUMERIC_PARAMETERS(candidate)
    occupied = {(item.start, item.end) for item in parameters}
    offset = 0
    for line in candidate.splitlines(keepends=True):
        stripped = line.strip()
        if stripped and not stripped.startswith(("*", ".")) and stripped[0].upper() == "L":
            tokens = list(re.finditer(r"\S+", stripped))
            if len(tokens) >= 4:
                token = tokens[3]
                value = base.parse_spice_number(token.group(0))
                line_start = offset + (len(line) - len(line.lstrip()))
                span = (line_start + token.start(), line_start + token.end())
                if value not in (None, 0.0) and span not in occupied:
                    parameters.append(
                        base.NumericParameter(
                            start=span[0],
                            end=span[1],
                            base=float(value),
                            kind="L",
                            name=tokens[0].group(0),
                            lower_log10=-9.0,
                            upper_log10=0.0,
                        )
                    )
        offset += len(line)
    return sorted(parameters, key=lambda item: item.start)


def load_and_verify_source(source_path: Path):
    source = json.loads(source_path.read_text(encoding="utf-8"))
    summary = source.get("summary", {})
    if summary.get("completed") != EXPECTED_UNITS or summary.get("expected") != EXPECTED_UNITS:
        raise RuntimeError(f"unexpected expanded source summary: {summary}")
    if source.get("model") != "gpt-5.4-mini" or source.get("temperature") != 1.0:
        raise RuntimeError("expanded source model/temperature mismatch")
    if source.get("samples_per_task") != EXPECTED_SAMPLES_PER_TASK:
        raise RuntimeError("expanded source samples-per-task mismatch")
    if set(source.get("task_ids", [])) != set(expanded.TASKS):
        raise RuntimeError("expanded source task set mismatch")
    trials = source.get("trials", [])
    identities: set[tuple[str, int]] = set()
    per_task: Counter[str] = Counter()
    for trial in trials:
        identity = (str(trial["task_id"]), int(trial["sample"]))
        if identity in identities:
            raise RuntimeError(f"duplicate source trial: {identity}")
        identities.add(identity)
        per_task[identity[0]] += 1
        candidate_value = trial.get("candidate_path")
        if candidate_value:
            candidate_path = PROJECT_ROOT / candidate_value
            if not candidate_path.is_file():
                raise FileNotFoundError(candidate_path)
            candidate = candidate_path.read_text(encoding="utf-8")
            if expanded.sha256_text(candidate) != trial["result"].get("candidate_sha256"):
                raise RuntimeError(f"source candidate hash mismatch: {candidate_path}")
            stdout_path = candidate_path.parent / "evaluation" / "stdout.log"
            if not stdout_path.is_file() and trial["result"].get("reason") != "candidate_policy":
                raise FileNotFoundError(stdout_path)
        elif trial["result"].get("reason") not in {"no_dut_output", "api_error"}:
            raise RuntimeError(f"source trial has unexplained missing DUT candidate: {identity}")
    if len(identities) != EXPECTED_UNITS:
        raise RuntimeError(f"expected {EXPECTED_UNITS} unique starts, got {len(identities)}")
    if set(per_task.values()) != {EXPECTED_SAMPLES_PER_TASK}:
        raise RuntimeError(f"source per-task counts mismatch: {per_task}")
    return source, trials


def summarize(records, expected):
    return ORIGINAL_SUMMARIZE(records, EXPECTED_UNITS)


def write_json(path: Path, payload: Any) -> None:
    if isinstance(payload, dict) and payload.get("campaign_id") == "phychip-v1-paired-transfer-gpt54mini-v1":
        payload = dict(payload)
        payload["campaign_id"] = CAMPAIGN_ID
        payload["qualified_task_count"] = EXPECTED_TASKS
        payload["paired_candidate_units"] = EXPECTED_UNITS
    ORIGINAL_WRITE_JSON(path, payload)


def empty_contract_candidate(task_id: str) -> str:
    ports = " ".join(expanded.TASKS[task_id].ports)
    return f".subckt DUT {ports}\n.ends DUT\n"


def source_candidate_and_stdout(
    trial: dict[str, Any], task_id: str
) -> tuple[str, Path | None, str, str | None]:
    candidate_value = trial.get("candidate_path")
    if not candidate_value:
        return (
            empty_contract_candidate(task_id),
            None,
            "",
            "empty_contract_for_missing_round0_output",
        )
    candidate_path = PROJECT_ROOT / str(candidate_value)
    candidate = candidate_path.read_text(encoding="utf-8")
    stdout_path = candidate_path.parent / "evaluation" / "stdout.log"
    stdout = (
        stdout_path.read_text(encoding="utf-8", errors="replace")
        if stdout_path.is_file()
        else ""
    )
    return candidate, candidate_path, stdout, None


def run(args: Any) -> None:
    adapter = expanded_round0.AdapterFacade
    source_path = args.source if args.source.is_absolute() else PROJECT_ROOT / args.source
    qualification_path = (
        args.qualification
        if args.qualification.is_absolute()
        else PROJECT_ROOT / args.qualification
    )
    output_root = (
        args.output_root
        if args.output_root.is_absolute()
        else PROJECT_ROOT / args.output_root
    )
    if output_root.exists():
        existing = sorted(path.name for path in output_root.iterdir())
        if existing != ["_registration"] or not (output_root / "_registration").is_dir():
            raise FileExistsError(f"refusing to overwrite output root: {output_root}")
    qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
    qualified_task_ids = qualification.get("qualified_task_ids")
    if qualified_task_ids is None:
        qualified_task_ids = [
            str(item["task_id"])
            for item in qualification.get("tasks", [])
            if item.get("qualified")
        ]
    qualification_green = qualification.get(
        "all_qualified",
        qualification.get("all_eligible_qualified", False),
    )
    if not qualification_green:
        raise RuntimeError("expanded adapter qualification is not green")
    if not set(expanded.TASKS).issubset(set(qualified_task_ids)):
        raise RuntimeError("requested transfer task scope is not fully qualified")
    source, trials = load_and_verify_source(source_path)
    rows = adapter.load_rows(
        args.dataset if args.dataset.is_absolute() else PROJECT_ROOT / args.dataset
    )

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
        "campaign_id": "phychip-v1-expanded15-paired-transfer-gpt54mini-v1",
        "arm": args.arm,
        "model": args.model,
        "temperature": args.temperature,
        "vlm_temperature": 0.0,
        "max_additional_revisions": args.revisions,
        "total_candidate_versions": args.revisions + 1,
        "solver_budget_per_failed_candidate": (
            args.solver_budget if args.arm == "routing_probe" else 0
        ),
        "solver_seed_policy": "sample index + 1000 * revision; deterministic",
        "round0_paired": True,
        "provider_retry_seed_locked": False,
        "qualified_task_count": EXPECTED_TASKS,
        "paired_candidate_units": EXPECTED_UNITS,
        "source": str(args.source),
        "source_sha256": base.sha256_file(source_path),
        "source_summary": source["summary"],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "records": records,
    }
    write_json(
        output_root / "summary.json",
        {**payload, "summary": summarize(records, EXPECTED_UNITS)},
    )

    for ordinal, trial in enumerate(trials, start=1):
        task_id = str(trial["task_id"])
        sample = int(trial["sample"])
        case_dir = output_root / task_id / f"sample_{sample:03d}"
        case_dir.mkdir(parents=True, exist_ok=False)
        current_candidate, source_candidate_path, current_stdout, surrogate = (
            source_candidate_and_stdout(trial, task_id)
        )
        current_result = dict(trial["result"])
        record: dict[str, Any] = {
            "ordinal": ordinal,
            "task_id": task_id,
            "sample": sample,
            "round0_candidate_path": (
                str(source_candidate_path.relative_to(PROJECT_ROOT))
                if source_candidate_path is not None
                else None
            ),
            "round0_candidate_sha256": adapter.sha256_text(current_candidate),
            "round0_surrogate_policy": surrogate,
            "round0_result": current_result,
            "rounds": [],
            "searches": [],
        }
        print(
            f"CASE_START {ordinal}/{EXPECTED_UNITS} arm={args.arm} "
            f"task={task_id} sample={sample}",
            flush=True,
        )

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
                    search = base.parameter_search(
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
                        solved = (
                            round_dir / "parameter_search" / "solved_candidate.sp"
                        ).read_text(encoding="utf-8")
                        verify_dir = round_dir / "path_a_materialized_evaluation"
                        verified = adapter.evaluate_candidate(
                            adapter.TASKS[task_id],
                            rows[task_id],
                            solved,
                            args.ngspice,
                            verify_dir,
                            args.timeout,
                        )
                        round_record["path_a_verification"] = verified
                        if verified.get("verdict") == "PASS":
                            current_candidate = solved
                            current_result = verified
                            current_stdout = (
                                verify_dir / "stdout.log"
                            ).read_text(encoding="utf-8", errors="replace")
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
                    routing_text = base.route_payload(search)

                figure_path = round_dir / "diagnostic.png"
                metrics, loss, details = base.render_diagnostic_figure(
                    task_id, current_result, current_stdout, figure_path
                )
                round_record["input_metrics"] = metrics
                round_record["input_continuous_loss"] = loss
                write_json(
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
                    }
                    record["rounds"].append(round_record)
                    break
                (round_dir / "diagnosis.md").write_text(
                    diagnosis, encoding="utf-8", newline="\n"
                )
                prompt = base.revision_prompt(
                    task_id=task_id,
                    official_prompt=str(rows[task_id]["prompt"]),
                    candidate=current_candidate,
                    result=current_result,
                    measurements=measured,
                    diagnosis=diagnosis,
                    routing=routing_text,
                )
                (round_dir / "revision_prompt.md").write_text(
                    prompt, encoding="utf-8", newline="\n"
                )
                response, generation_usage, generation_error = base.api_call(
                    client,
                    model=args.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Revise the SPICE DUT using the simulator feedback. "
                                "Obey the isolated-DUT contract exactly."
                            ),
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
                (round_dir / "response.md").write_text(
                    response, encoding="utf-8", newline="\n"
                )
                proposed = base.extract_candidate(response)
                if proposed is None:
                    current_result = {
                        "verdict": "FAIL",
                        "reason": "no_dut_output",
                        "detail": (
                            "response did not contain a complete .subckt DUT block"
                        ),
                    }
                    round_record["result"] = current_result
                    record["rounds"].append(round_record)
                    continue
                (round_dir / "candidate.sp").write_text(
                    proposed, encoding="utf-8", newline="\n"
                )
                evaluation_dir = round_dir / "evaluation"
                evaluated = adapter.evaluate_candidate(
                    adapter.TASKS[task_id],
                    rows[task_id],
                    proposed,
                    args.ngspice,
                    evaluation_dir,
                    args.timeout,
                )
                round_record["result"] = evaluated
                record["rounds"].append(round_record)
                current_candidate = proposed
                current_result = evaluated
                stdout_path = evaluation_dir / "stdout.log"
                current_stdout = (
                    stdout_path.read_text(encoding="utf-8", errors="replace")
                    if stdout_path.is_file()
                    else ""
                )
                if current_result.get("verdict") == "PASS":
                    break

        final_path = case_dir / "final_candidate.sp"
        final_path.write_text(current_candidate, encoding="utf-8", newline="\n")
        record["final_candidate_path"] = str(final_path.relative_to(PROJECT_ROOT))
        record["final_candidate_sha256"] = adapter.sha256_text(current_candidate)
        record["final_result"] = current_result
        records.append(record)
        base.append_jsonl(output_root / "case_records.jsonl", record)
        write_json(
            output_root / "summary.json",
            {**payload, "records": records, "summary": summarize(records, EXPECTED_UNITS)},
        )
        print(
            f"CASE_END {ordinal}/{EXPECTED_UNITS} arm={args.arm} "
            f"verdict={current_result.get('verdict')} "
            f"reason={current_result.get('reason')}",
            flush=True,
        )

    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["records"] = records
    payload["summary"] = summarize(records, EXPECTED_UNITS)
    write_json(output_root / "summary.json", payload)
    print(
        "FINAL_SUMMARY "
        + json.dumps(payload["summary"], ensure_ascii=False, sort_keys=True),
        flush=True,
    )


def main() -> None:
    base.adapter = expanded_round0.AdapterFacade
    base.adapted_prompt = base.adapted_prompt
    # The imported prompt function closes over its own module globals.
    from experiments import phychip_v1_round0 as round0_base

    round0_base.adapter = expanded_round0.AdapterFacade
    round0_base.INTERFACE_NOTES.update(expanded_round0.INTERFACE_NOTES)
    base.TASK_IDS = list(expanded.TASKS)
    base.DEFAULT_SOURCE = DEFAULT_SOURCE
    base.DEFAULT_QUALIFICATION = DEFAULT_QUALIFICATION
    base.parse_measurements = parse_measurements
    base.metric_loss = metric_loss
    base.numeric_parameters = numeric_parameters
    base.load_and_verify_source = load_and_verify_source
    base.summarize = summarize
    base.write_json = write_json
    base.run = run
    base.main()


if __name__ == "__main__":
    main()
