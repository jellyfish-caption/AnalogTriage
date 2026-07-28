"""Oracle-grounded numerical-versus-structural routing for Complex tasks.

Complex Path A requires three consistent observations: the search evaluation
passes the checker-aligned margin oracle, the materialized circuit passes that
oracle again, and the complete candidate passes its embedded checker inside an
isolated verification sandbox. A finite search miss is Path B evidence only
within the recorded variables, bounds, seed, and exact evaluation budget.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

from experiments import exp10_complex as C

_CUT = "simulator = circuit.simulator()"


@dataclass
class ComplexRouteDecision:
    label: str  # A / B / VERIFY_FAIL / ERROR / unsupported
    prompt: str | None
    solved_code: str | None
    info: str
    metadata: dict | None = None


def _circ_part(full_src):
    if _CUT not in full_src:
        return None
    return full_src.split(_CUT)[0] + _CUT + "\n"


def _prepare_relative_output_dirs(code_text, sandbox):
    """Create literal savefig parents inside an isolated verification sandbox."""
    sandbox = os.path.realpath(sandbox)
    tree = ast.parse(code_text)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        is_savefig = (
            isinstance(func, ast.Attribute) and func.attr == "savefig"
        ) or (
            isinstance(func, ast.Name) and func.id == "savefig"
        )
        if not is_savefig:
            continue
        arg = node.args[0]
        if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
            continue
        output_path = arg.value
        if os.path.isabs(output_path):
            raise ValueError(f"absolute savefig path is unsafe: {output_path}")
        target = os.path.realpath(os.path.join(sandbox, output_path))
        if os.path.commonpath([sandbox, target]) != sandbox:
            raise ValueError(f"savefig path escapes sandbox: {output_path}")
        os.makedirs(os.path.dirname(target), exist_ok=True)


def run_full_candidate(code_text, rundir, timeout=240):
    """Execute a complete candidate in a disposable verification sandbox."""
    rundir = os.path.abspath(rundir)
    os.makedirs(rundir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="_exp10cx_verify_", dir=rundir) as sandbox:
        _prepare_relative_output_dirs(code_text, sandbox)
        script_path = os.path.join(sandbox, "_full_checker_trial.py")
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write(code_text)
        env = os.environ.copy()
        python_paths = [rundir, os.getcwd()]
        if env.get("PYTHONPATH"):
            python_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(python_paths)
        return subprocess.run(
            [sys.executable, "-u", os.path.basename(script_path)],
            cwd=sandbox,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )


def verify_full_candidate(code_text, rundir):
    """Run the embedded checker and preserve PASS/FAIL/ERROR separately."""
    try:
        result = run_full_candidate(code_text, rundir, timeout=240)
        verdict = (
            "PASS"
            if result.returncode == 0
            else ("FAIL" if result.returncode == 2 else "ERROR")
        )
        return {
            "verdict": verdict,
            "returncode": int(result.returncode),
            "stdout_tail": result.stdout[-4000:],
            "stderr_tail": result.stderr[-4000:],
        }
    except Exception as exc:
        return {
            "verdict": "ERROR",
            "returncode": None,
            "stdout_tail": "",
            "stderr_tail": f"{type(exc).__name__}: {exc}",
        }


def _verify_full(code_text, rundir):
    """Compatibility wrapper: True only for an explicit checker PASS."""
    return verify_full_candidate(code_text, rundir)["verdict"] == "PASS"


def _measure(task_type, circuit_src, rundir):
    if task_type == "Oscillator":
        amplitude, peaks, period_variation, checker_pass = C.osc_margin(
            circuit_src, rundir
        )
        return {
            "amplitude": float(amplitude),
            "peaks": int(peaks),
            "period_variation": float(period_variation),
            "checker_pass": bool(checker_pass),
        }
    if task_type == "Schmitt":
        swing, hysteresis, rise, fall, checker_pass = C.schmitt_margin(
            circuit_src, rundir
        )
        return {
            "swing": float(swing),
            "hysteresis": float(hysteresis),
            "rise": int(rise),
            "fall": int(fall),
            "checker_pass": bool(checker_pass),
        }
    raise ValueError(f"unsupported task type: {task_type}")


def _metrics_text(task_type, metrics):
    if not metrics:
        return "no valid metrics"
    if task_type == "Oscillator":
        return (
            f"amplitude={float(metrics['amplitude']):.3g} V, "
            f"peaks={int(metrics['peaks'])}, "
            f"period_variation={float(metrics['period_variation']):.3g}"
        )
    if task_type == "Schmitt":
        return (
            f"swing={float(metrics['swing']):.3g} V, "
            f"rising_crossing={bool(metrics['rise'])}, "
            f"falling_crossing={bool(metrics['fall'])}, "
            f"hysteresis={float(metrics['hysteresis']):.3g} V"
        )
    return str(metrics)


def _parse_search_policy(task_type):
    legacy_name = (
        "EXP10_OSC_BUDGET"
        if task_type == "Oscillator"
        else "EXP10_SCHMITT_BUDGET"
    )
    max_evaluations = int(
        os.getenv("EXP10_CX_MAX_EVALS", os.getenv(legacy_name, "300"))
    )
    raw_checkpoints = os.getenv("EXP10_CX_CHECKPOINTS", "60,120,300")
    checkpoints = sorted(
        {
            int(item.strip())
            for item in raw_checkpoints.split(",")
            if item.strip() and int(item.strip()) <= max_evaluations
        }
    )
    if max_evaluations not in checkpoints:
        checkpoints.append(max_evaluations)
    return {
        "seed": int(os.getenv("EXP10_CX_SEED", "0")),
        "max_evaluations": max_evaluations,
        "checkpoints": sorted(set(checkpoints)),
        "bounds_log10_ohm": [2.0, 7.0],
        "pass_only_early_stop": True,
    }


def _artifact_paths(rundir, route_id):
    suffix = "search" if route_id is None else str(route_id)
    # Keep exact-search artifacts outside the exp10_routec_* namespace because
    # existing evaluators and route-once guards treat that namespace as route
    # decision markers only.
    stem = os.path.join(rundir, f"exp10_cxsearch_{suffix}")
    return stem + "_de_trace.jsonl", stem + "_search.json"


def _handwritten_artifact_paths(rundir, route_id):
    suffix = "search" if route_id is None else str(route_id)
    stem = os.path.join(rundir, f"exp10_cxhand_{suffix}")
    return stem + "_trace.jsonl", stem + "_search.json"


def _write_json(path, payload):
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_path, path)


def _append_jsonl(path, payload):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"
        )


def _handwritten_search_budget(task_type):
    defaults = {
        "LowPass": 12,
        "HighPass": 12,
        "BandPass": 12,
        "BandStop": 12,
        "Comparator": 6,
        "Adder": 6,
        "Subtractor": 6,
        "Mixer": 4,
        "Integrator": 3,
        "Differentiator": 3,
    }
    return int(
        os.getenv(
            "EXP10_CX_HAND_MAX_EVALS",
            str(defaults[task_type]),
        )
    )


def _handwritten_prompt(task_type, policy, search):
    from experiments import exp10_complex_facts as F

    actual = int(search["actual_evaluations"])
    valid = int(search["valid_evaluations"])
    errors = int(search["candidate_errors"])
    no_tunables = not search["tunable_names"]["R"] and not search["tunable_names"]["C"]
    if no_tunables:
        search_scope = (
            "The candidate exposes no circuit.R/circuit.C constructor values to "
            "the registered numerical adapter."
        )
    else:
        search_scope = (
            f"No checker-passing R/C assignment was found among {actual} "
            f"pre-registered deterministic candidates (valid FAIL={valid}, "
            f"candidate ERROR={errors})."
        )
    return (
        "exp10 routing result: "
        + search_scope
        + " This is budget-scoped evidence that the registered numerical repair "
        "was not found, not proof that the topology is mathematically infeasible. "
        "The hand-written family adapter extracted the following facts from the "
        "official checker run:\n\n"
        + F.facts_text(search["original_facts"])
        + "\n\nMake a concrete structural correction targeted at these failed "
        f"{task_type} criteria; do not merely repeat the same topology with cosmetic "
        "renaming. Correct component values as needed and rewrite the complete code."
    )


def _route_handwritten_family(task_type, full, rundir, route_id):
    """Exact-oracle finite value search plus hand-written checker-fact payload."""
    from experiments import exp10_complex_facts as F

    os.makedirs(rundir, exist_ok=True)
    max_evaluations = _handwritten_search_budget(task_type)
    trace_path, summary_path = _handwritten_artifact_paths(rundir, route_id)
    if os.path.exists(trace_path):
        raise FileExistsError(
            f"refusing to overwrite hand-written search trace: {trace_path}"
        )

    original_run = verify_full_candidate(full, rundir)
    original_facts = F.extract_facts(
        task_type,
        original_run["stdout_tail"],
        original_run["stderr_tail"],
        original_run["returncode"],
    )
    tunables = F.tunable_names(full)
    policy = {
        "kind": "deterministic_family_rc_candidates",
        "max_evaluations": max_evaluations,
        "pass_only_early_stop": True,
        "materialized_si_values": True,
        "official_checker_is_only_oracle": True,
    }
    search = {
        "schema_version": 1,
        "task_type": task_type,
        "route_id": route_id,
        "adapter": "handwritten_checker_facts",
        "policy": policy,
        "original_facts": original_facts,
        "original_verification": original_run,
        "tunable_names": tunables,
        "trace_path": trace_path,
        "summary_path": summary_path,
        "actual_evaluations": 0,
        "valid_evaluations": 0,
        "candidate_errors": 0,
    }

    if original_facts["verdict"] == "PASS":
        search["classification"] = "A_found"
        search["termination"] = "original_oracle_pass"
        _write_json(summary_path, search)
        return ComplexRouteDecision(
            "A",
            None,
            full,
            "original values passed isolated full checker",
            search,
        )
    if original_facts["verdict"] == "ERROR":
        search["classification"] = "ERROR_ORIGINAL_CHECKER"
        search["termination"] = "original_checker_error"
        _write_json(summary_path, search)
        return ComplexRouteDecision(
            "ERROR",
            None,
            None,
            "original checker did not return PASS/FAIL",
            search,
        )

    assignments = F.candidate_assignments(
        task_type, full, max_evaluations=max_evaluations
    )
    for evaluation, values in enumerate(assignments, start=1):
        candidate = F.apply_values(full, values)
        candidate_run = verify_full_candidate(candidate, rundir)
        facts = F.extract_facts(
            task_type,
            candidate_run["stdout_tail"],
            candidate_run["stderr_tail"],
            candidate_run["returncode"],
        )
        record = {
            "evaluation": evaluation,
            "values_si": values,
            "facts": facts,
        }
        _append_jsonl(trace_path, record)
        search["actual_evaluations"] += 1
        if facts["verdict"] == "ERROR":
            search["candidate_errors"] += 1
            continue
        search["valid_evaluations"] += 1
        if facts["verdict"] != "PASS":
            continue

        reverification = verify_full_candidate(candidate, rundir)
        search["solved_values_si"] = values
        search["first_pass_evaluation"] = evaluation
        search["full_reverification"] = reverification
        if reverification["verdict"] == "PASS":
            search["classification"] = "A_found"
            search["termination"] = "oracle_pass_early_stop"
            _write_json(summary_path, search)
            return ComplexRouteDecision(
                "A",
                None,
                candidate,
                (
                    f"hand-written family search found exact checker PASS at "
                    f"evaluation={evaluation}"
                ),
                search,
            )
        if reverification["verdict"] == "FAIL":
            search["classification"] = "VERIFY_FAIL"
            label = "VERIFY_FAIL"
        else:
            search["classification"] = "ERROR_FULL_CHECKER"
            label = "ERROR"
        search["termination"] = "materialized_reverification_failed"
        _write_json(summary_path, search)
        return ComplexRouteDecision(
            label,
            None,
            None,
            search["termination"],
            search,
        )

    if assignments and search["valid_evaluations"] == 0:
        search["classification"] = "ERROR_NO_VALID_ORACLE_EVALUATIONS"
        search["termination"] = "all_candidate_checker_runs_errored"
        _write_json(summary_path, search)
        return ComplexRouteDecision(
            "ERROR",
            None,
            None,
            search["termination"],
            search,
        )

    search["classification"] = "B_candidate_search_not_found"
    search["termination"] = (
        "no_registered_rc_tunables"
        if not assignments
        else "deterministic_candidate_cap"
    )
    prompt = _handwritten_prompt(task_type, policy, search)
    _write_json(summary_path, search)
    return ComplexRouteDecision(
        "B",
        prompt,
        None,
        (
            f"{search['classification']}; actual_calls="
            f"{search['actual_evaluations']}; valid="
            f"{search['valid_evaluations']}; errors={search['candidate_errors']}"
        ),
        search,
    )


def _budget_scoped_prompt(task_type, policy, search):
    best_metrics = (search.get("best") or {}).get("metrics")
    original_metrics = search.get("original_metrics")
    actual = int(search.get("actual_evaluations", 0))
    valid = int(search.get("valid_evaluations", 0))
    errors = int(search.get("candidate_measurement_errors", 0))
    shared = (
        "exp10 routing result: no oracle-passing resistor assignment was found "
        f"within this finite search (seed={policy['seed']}, actual calls={actual}, "
        f"valid measurements={valid}, measurement errors={errors}, resistor bounds "
        "100 ohm to 10 Mohm). This is budget-scoped evidence that numerical repair "
        "was not found, not a proof that the topology is mathematically infeasible. "
        f"Original measurements: {_metrics_text(task_type, original_metrics)}. "
        f"Best measured search candidate: {_metrics_text(task_type, best_metrics)}. "
    )
    if task_type == "Oscillator":
        criteria = (
            "Oracle criteria are amplitude > 5e-6 V, more than 2 oscillation "
            "peaks, and period variation < 0.2. Prioritize a concrete structural "
            "change that creates and sustains the required feedback loop, while "
            "also correcting component values as needed. Rewrite the complete code."
        )
    else:
        criteria = (
            "Oracle criteria are output swing >= 2.5 V, both rising and falling "
            "threshold crossings, and hysteresis > 0.01 V. Prioritize a concrete "
            "structural feedback change, while also correcting component values as "
            "needed. Rewrite the complete code."
        )
    return shared + criteria


def _raw_trace_unavailable_prompt(task_type, policy):
    shared = (
        "exp10 routing result: no oracle-passing resistor assignment was found "
        f"within the frozen exact-call search (seed={policy['seed']}, "
        f"actual-call cap={policy['max_evaluations']}, resistor bounds 100 ohm "
        "to 10 Mohm). The raw transient for this failed candidate could not be "
        "generated, so no checker-derived scalar diagnostics or waveform "
        "samples are available for this attempt. This remains budget-scoped "
        "evidence that numerical repair was not found, not proof that the "
        "topology is mathematically infeasible. "
    )
    if task_type == "Oscillator":
        action = (
            "Make a concrete structural change that creates and sustains the "
            "required feedback loop, while correcting component values as "
            "needed. Rewrite the complete code."
        )
    else:
        action = (
            "Make a concrete structural feedback change that can produce "
            "bidirectional switching and hysteresis, while correcting "
            "component values as needed. Rewrite the complete code."
        )
    return shared + action


def route_complex(
    task_type,
    code_path,
    rundir,
    route_id=None,
    payload_mode="facts",
):
    if payload_mode not in ("facts", "raw_trace"):
        raise ValueError(f"unsupported payload_mode={payload_mode}")
    with open(code_path, encoding="utf-8") as handle:
        full = handle.read()
    circuit = _circ_part(full)
    if circuit is None:
        return ComplexRouteDecision(
            "unsupported", None, None, "no simulator cut line"
        )
    from experiments import exp10_complex_facts as F
    if task_type in F.SUPPORTED_TASK_TYPES:
        if payload_mode != "facts":
            raise ValueError(
                f"{task_type} hand-written adapter supports payload_mode=facts only"
            )
        return _route_handwritten_family(
            task_type, full, rundir, route_id
        )
    if task_type not in ("Oscillator", "Schmitt"):
        return ComplexRouteDecision(
            "unsupported", None, None, f"no solver for task_type={task_type}"
        )

    os.makedirs(rundir, exist_ok=True)
    policy = _parse_search_policy(task_type)
    trace_path, summary_path = _artifact_paths(rundir, route_id)
    original_metrics = _measure(task_type, circuit, rundir)
    search = {
        "schema_version": 1,
        "task_type": task_type,
        "route_id": route_id,
        "policy": policy,
        "original_metrics": original_metrics,
        "baseline_oracle_calls": 1,
        "trace_path": trace_path,
        "summary_path": summary_path,
    }

    if bool(original_metrics["checker_pass"]):
        full_verification = verify_full_candidate(full, rundir)
        search.update(
            {
                "classification": (
                    "A_found"
                    if full_verification["verdict"] == "PASS"
                    else (
                        "VERIFY_FAIL"
                        if full_verification["verdict"] == "FAIL"
                        else "ERROR_FULL_CHECKER"
                    )
                ),
                "termination": "original_oracle_pass",
                "actual_evaluations": 0,
                "valid_evaluations": 0,
                "candidate_measurement_errors": 0,
                "full_verification": full_verification,
            }
        )
        _write_json(summary_path, search)
        if search["classification"] == "A_found":
            return ComplexRouteDecision(
                "A",
                None,
                full,
                "original values passed margin and isolated full checker",
                search,
            )
        label = (
            "VERIFY_FAIL"
            if search["classification"] == "VERIFY_FAIL"
            else "ERROR"
        )
        return ComplexRouteDecision(label, None, None, search["classification"], search)

    de = C.exact_de_search(
        task_type,
        circuit,
        rundir,
        max_evaluations=policy["max_evaluations"],
        seed=policy["seed"],
        checkpoints=policy["checkpoints"],
        trace_path=trace_path,
    )
    search.update(de)
    first_pass = de.get("first_pass")

    if first_pass:
        values = {
            str(name): float(value)
            for name, value in first_pass["values_ohm"].items()
        }
        solved_circuit = C.apply_r_values(circuit, values)
        solved_full = C.apply_r_values(full, values)
        margin_reverification = _measure(task_type, solved_circuit, rundir)
        search["solved_values_ohm"] = values
        search["margin_reverification"] = margin_reverification
        search["verification_oracle_calls"] = 1
        if not bool(margin_reverification["checker_pass"]):
            search["classification"] = "VERIFY_FAIL"
            search["verification_reason"] = "materialized_margin_did_not_pass"
            _write_json(summary_path, search)
            return ComplexRouteDecision(
                "VERIFY_FAIL",
                None,
                None,
                "search PASS failed materialized margin remeasurement",
                search,
            )

        full_verification = verify_full_candidate(solved_full, rundir)
        search["full_verification"] = full_verification
        if full_verification["verdict"] == "PASS":
            search["classification"] = "A_found"
            _write_json(summary_path, search)
            rounded = {name: round(value, 1) for name, value in values.items()}
            return ComplexRouteDecision(
                "A",
                None,
                solved_full,
                (
                    f"solved R={rounded}; first_pass_eval="
                    f"{first_pass['evaluation']}; actual_calls={de['actual_evaluations']}"
                ),
                search,
            )
        if full_verification["verdict"] == "FAIL":
            search["classification"] = "VERIFY_FAIL"
            search["verification_reason"] = "embedded_checker_exit_2"
            label = "VERIFY_FAIL"
        else:
            search["classification"] = "ERROR_FULL_CHECKER"
            search["verification_reason"] = "embedded_checker_runtime_error"
            label = "ERROR"
        _write_json(summary_path, search)
        return ComplexRouteDecision(label, None, None, search["classification"], search)

    if de["termination"] == "no_tunable_resistors":
        search["classification"] = "B_candidate_search_not_found"
        search["classification_reason"] = "no_tunable_circuit_R_values"
        label = "B"
    elif (
        de["termination"] == "exact_evaluation_cap"
        and int(de["valid_evaluations"]) > 0
    ):
        search["classification"] = "B_candidate_search_not_found"
        label = "B"
    elif (
        de["termination"] == "exact_evaluation_cap"
        and int(de["valid_evaluations"]) == 0
    ):
        search["classification"] = "ERROR_NO_VALID_ORACLE_EVALUATIONS"
        label = "ERROR"
    else:
        search["classification"] = "ERROR_SEARCH_TERMINATION"
        search["classification_reason"] = de["termination"]
        label = "ERROR"

    prompt = None
    if label == "B":
        if payload_mode == "facts":
            prompt = _budget_scoped_prompt(task_type, policy, search)
        else:
            try:
                from experiments import exp10_raw_transient

                prompt, raw_trace = exp10_raw_transient.capture_raw_transient(
                    task_type,
                    circuit,
                    rundir,
                    route_id=route_id,
                )
                search["payload_mode"] = "raw_trace"
                search["raw_trace"] = {
                    "artifact_path": raw_trace["artifact_path"],
                    "original_sample_count": raw_trace[
                        "original_sample_count"
                    ],
                    "transmitted_sample_count": raw_trace[
                        "transmitted_sample_count"
                    ],
                    "columns": raw_trace["columns"],
                    "history_policy": raw_trace["history_policy"],
                    "payload_contains_checker_metrics": False,
                }
            except Exception as exc:
                # Payload availability is distinct from the solver-backed A/B
                # decision. Preserve Path B so later retries remain in the
                # raw-arm sanitization/refresh flow, while withholding both
                # checker-derived scalar facts and unavailable waveform data.
                search["raw_trace_status"] = "unavailable"
                search["raw_trace_error"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                prompt = _raw_trace_unavailable_prompt(task_type, policy)
    search.setdefault("payload_mode", payload_mode)
    _write_json(summary_path, search)
    return ComplexRouteDecision(
        label,
        prompt,
        None,
        (
            f"{search['classification']}; actual_calls={de['actual_evaluations']}; "
            f"valid={de['valid_evaluations']}; "
            f"errors={de['candidate_measurement_errors']}"
        ),
        search,
    )


def write_marker(path, decision):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"label={decision.label}\ninfo={decision.info}\n")
        if decision.metadata:
            handle.write(
                "metadata_json="
                + json.dumps(decision.metadata, ensure_ascii=False, sort_keys=True)
                + "\n"
            )
        if decision.prompt:
            handle.write("prompt=\n" + decision.prompt + "\n")
