"""Checker-aligned smooth objectives for complex-task numerical search."""
import json, os, re, sys, subprocess, tempfile, time

_MARGIN_TB = None

def _margin_tb():
    global _MARGIN_TB
    if _MARGIN_TB is None:
        _MARGIN_TB = open("problem_check/Oscillator_margin.py").read().replace(
            "[FIGURE_PATH]", "_m").replace("[BIAS_VOLTAGE]", "2.5")
    return _MARGIN_TB

def osc_margin(circuit_src, rundir):
    """Return the official oscillator measurements and exit verdict."""
    code = "import math\n" + circuit_src + "\n" + _margin_tb()
    p = os.path.join(rundir, "_margin_trial.py")
    with open(p, "w") as f:
        f.write(code)
    try:
        r = subprocess.run([sys.executable, "-u", "_margin_trial.py"], cwd=rundir,
                           capture_output=True, text=True, timeout=180, env=os.environ.copy())
        m = re.search(r"amp=([\d.eE+-]+) peaks=(\d+) pv=([\d.eE+-]+)", r.stdout)
        if m:
            return float(m.group(1)), int(m.group(2)), float(m.group(3)), (r.returncode == 0)
        return -1.0, 0, -1.0, (r.returncode == 0)
    except subprocess.TimeoutExpired:
        return -1.0, 0, -1.0, False
    finally:
        if os.path.exists(p):
            os.remove(p)


def real_checker_pass(circuit_src, rundir):
    """Return the official Oscillator.py exit verdict."""
    tb = open("problem_check/Oscillator.py").read().replace("[FIGURE_PATH]", "_ck_fig").replace("[BIAS_VOLTAGE]", "2.5")
    code = "import math\n" + circuit_src + "\n" + tb
    p = os.path.join(rundir, "_ck_trial.py")
    with open(p, "w") as f:
        f.write(code)
    try:
        r = subprocess.run([sys.executable, "-u", "_ck_trial.py"], cwd=rundir,
                           capture_output=True, text=True, timeout=180, env=os.environ.copy())
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        if os.path.exists(p):
            os.remove(p)


import numpy as np
_RPAT = re.compile(r"(circuit\.R\(\s*['\"]([^'\"]+)['\"]\s*,[^,]+,[^,]+,\s*)([^)]+)(\))")

def _osc_penalty(amp, peaks, pv):
    """Return zero exactly when all official oscillator criteria pass."""
    p = max(0.0, np.log10(5e-6) - np.log10(max(amp, 1e-15)))
    p += 1.0 * max(0.0, 3 - peaks)
    if peaks > 2 and pv >= 0:
        p += 3.0 * max(0.0, pv - 0.2)
    return p

def apply_r_values(code_src, vals):
    """Apply solved resistor values to PySpice source code."""
    def rep(m):
        name = m.group(2)
        if name in vals:
            return m.group(1) + f"{vals[name]:.6g}" + m.group(4)
        return m.group(0)
    return _RPAT.sub(rep, code_src)


def solve_osc(code_src, rundir, budget_evals=150, seed=0):
    """Search resistor values against the checker-aligned oscillator objective."""
    from scipy.optimize import differential_evolution
    names = [m.group(2) for m in _RPAT.finditer(code_src)]
    if not names:
        return None
    def apply(vals):
        it = iter(vals)
        return _RPAT.sub(lambda m: m.group(1) + f"{10**next(it):.6g}" + m.group(4), code_src)
    def obj(x):
        amp, peaks, pv, _ = osc_margin(apply(x), rundir)
        return _osc_penalty(amp, peaks, pv)
    bounds = [(2.0, 7.0)] * len(names)
    res = differential_evolution(obj, bounds, maxiter=max(3, budget_evals // (len(bounds) * 6)),
                                 popsize=6, seed=seed, polish=False, init="sobol", tol=1e-4)
    amp, peaks, pv, ok = osc_margin(apply(res.x), rundir)
    return dict(names=names, vals={names[i]: 10**res.x[i] for i in range(len(names))},
                amp=amp, peaks=peaks, pv=pv, checker_pass=ok)


# ============================================================================
# Schmitt-trigger objective using the official testbench measurements.
# ============================================================================
_SCHMITT_TB = None

def _schmitt_tb():
    global _SCHMITT_TB
    if _SCHMITT_TB is None:
        _SCHMITT_TB = open("problem_check/Schmitt_margin.py").read().replace("[FIGURE_PATH]", "_sm")
    return _SCHMITT_TB

def schmitt_margin(circuit_src, rundir):
    """Return the official Schmitt-trigger measurements and exit verdict."""
    code = "import math\n" + circuit_src + "\n" + _schmitt_tb()
    p = os.path.join(rundir, "_schmitt_trial.py")
    with open(p, "w") as f:
        f.write(code)
    try:
        r = subprocess.run([sys.executable, "-u", "_schmitt_trial.py"], cwd=rundir,
                           capture_output=True, text=True, timeout=180, env=os.environ.copy())
        m = re.search(r"EXP10_SCHMITT swing=([\d.eE+-]+) hyst=([\d.eE+-]+) rise=(\d) fall=(\d)", r.stdout)
        if m:
            return (float(m.group(1)), float(m.group(2)), int(m.group(3)), int(m.group(4)),
                    r.returncode == 0)
        return -1.0, -1.0, 0, 0, (r.returncode == 0)
    except subprocess.TimeoutExpired:
        return -1.0, -1.0, 0, 0, False
    finally:
        if os.path.exists(p):
            os.remove(p)

def _schmitt_penalty(swing, hyst, rise, fall):
    """Return zero exactly when all official Schmitt-trigger criteria pass."""
    p = max(0.0, 2.5 - swing) / 2.5
    if not rise:
        p += 1.0
    if not fall:
        p += 1.0
    if rise and fall and hyst >= 0:
        p += 10.0 * max(0.0, 0.01 - hyst)
    return p

def solve_schmitt(code_src, rundir, budget_evals=100, seed=0):
    """Search resistor values against the checker-aligned Schmitt objective."""
    from scipy.optimize import differential_evolution
    names = [m.group(2) for m in _RPAT.finditer(code_src)]
    if not names:
        return None
    def apply(vals):
        it = iter(vals)
        return _RPAT.sub(lambda m: m.group(1) + f"{10**next(it):.6g}" + m.group(4), code_src)
    def obj(x):
        sw, hy, ri, fa, _ = schmitt_margin(apply(x), rundir)
        return _schmitt_penalty(sw, hy, ri, fa)
    bounds = [(2.0, 7.0)] * len(names)
    res = differential_evolution(obj, bounds, maxiter=max(3, budget_evals // (len(bounds) * 6)),
                                 popsize=6, seed=seed, polish=False, init="sobol", tol=1e-4)
    sw, hy, ri, fa, ok = schmitt_margin(apply(res.x), rundir)
    return dict(names=names, vals={names[i]: 10**res.x[i] for i in range(len(names))},
                swing=sw, hyst=hy, rise=ri, fall=fa, checker_pass=ok)


class OraclePassFound(RuntimeError):
    """Internal signal used to stop exact-call DE at the first oracle PASS."""


class EvaluationBudgetReached(RuntimeError):
    """Internal signal used to enforce an exact oracle-call cap."""


def _exact_metrics(task_type, source, rundir):
    if task_type == "Oscillator":
        amp, peaks, pv, checker_pass = osc_margin(source, rundir)
        return {
            "amplitude": float(amp),
            "peaks": int(peaks),
            "period_variation": float(pv),
            "checker_pass": bool(checker_pass),
        }
    if task_type == "Schmitt":
        swing, hyst, rise, fall, checker_pass = schmitt_margin(source, rundir)
        return {
            "swing": float(swing),
            "hysteresis": float(hyst),
            "rise": int(rise),
            "fall": int(fall),
            "checker_pass": bool(checker_pass),
        }
    raise ValueError(f"unsupported exact-search task type: {task_type}")


def _exact_measurement_error(task_type, metrics):
    if task_type == "Oscillator":
        return float(metrics["amplitude"]) < 0
    if task_type == "Schmitt":
        return float(metrics["swing"]) < 0
    raise ValueError(f"unsupported exact-search task type: {task_type}")


def _exact_penalty(task_type, metrics):
    if _exact_measurement_error(task_type, metrics):
        return 1.0e9
    if task_type == "Oscillator":
        return float(
            _osc_penalty(
                float(metrics["amplitude"]),
                int(metrics["peaks"]),
                float(metrics["period_variation"]),
            )
        )
    if task_type == "Schmitt":
        return float(
            _schmitt_penalty(
                float(metrics["swing"]),
                float(metrics["hysteresis"]),
                int(metrics["rise"]),
                int(metrics["fall"]),
            )
        )
    raise ValueError(f"unsupported exact-search task type: {task_type}")


def exact_de_search(
    task_type,
    code_src,
    rundir,
    *,
    max_evaluations=300,
    seed=0,
    checkpoints=(60, 120, 300),
    trace_path=None,
    measure_fn=None,
):
    """Run one exact-call DE trajectory with PASS-only early stopping.

    Every attempted transient measurement, including a measurement error,
    consumes one evaluation. On the miss side, the objective guard is the only
    permitted stop: optimizer convergence is disabled and unresolved searches
    must reach ``max_evaluations``.
    """
    from scipy.optimize import differential_evolution

    max_evaluations = int(max_evaluations)
    checkpoints = sorted({int(item) for item in checkpoints})
    if max_evaluations <= 0:
        raise ValueError("max_evaluations must be positive")
    if not checkpoints or checkpoints[0] <= 0:
        raise ValueError("checkpoints must contain positive integers")
    if checkpoints[-1] > max_evaluations:
        raise ValueError("largest checkpoint exceeds max_evaluations")

    names = [match.group(2) for match in _RPAT.finditer(code_src)]
    if not names:
        return {
            "seed": int(seed),
            "resistor_names": [],
            "bounds_log10_ohm": [2.0, 7.0],
            "max_evaluations": max_evaluations,
            "actual_evaluations": 0,
            "valid_evaluations": 0,
            "candidate_measurement_errors": 0,
            "elapsed_seconds": 0.0,
            "termination": "no_tunable_resistors",
            "first_pass": None,
            "best": None,
            "checkpoint_snapshots": {},
            "optimizer_result": None,
            "trace_path": os.fspath(trace_path) if trace_path else None,
        }
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate resistor names are unsupported: {names}")

    if trace_path is not None:
        trace_path = os.path.abspath(os.fspath(trace_path))
        os.makedirs(os.path.dirname(trace_path), exist_ok=True)
        if os.path.exists(trace_path):
            raise FileExistsError(f"refusing to overwrite exact-search trace: {trace_path}")

    started = time.monotonic()
    evaluations = 0
    valid_evaluations = 0
    candidate_errors = 0
    best = None
    found = None
    snapshots = {}
    optimizer_result = None
    termination = "unknown"

    def snapshot(label):
        snapshots[str(label)] = {
            "evaluation": evaluations,
            "elapsed_seconds": time.monotonic() - started,
            "best": best,
        }

    def append_record(record):
        if trace_path is None:
            return
        with open(trace_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def objective(vector):
        nonlocal evaluations, valid_evaluations, candidate_errors, best, found
        if evaluations >= max_evaluations:
            raise EvaluationBudgetReached

        evaluations += 1
        values = {names[i]: 10 ** float(vector[i]) for i in range(len(names))}
        candidate_source = apply_r_values(code_src, values)
        metrics = (
            measure_fn(candidate_source, rundir)
            if measure_fn is not None
            else _exact_metrics(task_type, candidate_source, rundir)
        )
        is_candidate_error = _exact_measurement_error(task_type, metrics)
        candidate_errors += int(is_candidate_error)
        valid_evaluations += int(not is_candidate_error)
        score = _exact_penalty(task_type, metrics)
        record = {
            "evaluation": evaluations,
            "elapsed_seconds": time.monotonic() - started,
            "values_ohm": values,
            "metrics": metrics,
            "penalty": score,
            "candidate_measurement_error": bool(is_candidate_error),
        }
        append_record(record)

        if best is None or score < float(best["penalty"]):
            best = record
        if evaluations in checkpoints:
            snapshot(evaluations)
        if bool(metrics["checker_pass"]):
            found = record
            raise OraclePassFound
        if evaluations >= max_evaluations:
            raise EvaluationBudgetReached
        return score

    try:
        result = differential_evolution(
            objective,
            [(2.0, 7.0)] * len(names),
            maxiter=max_evaluations,
            popsize=6,
            seed=int(seed),
            polish=False,
            init="sobol",
            tol=-1.0,
            atol=-1.0,
            updating="immediate",
            workers=1,
        )
        optimizer_result = {
            "success": bool(result.success),
            "message": str(result.message),
            "nit": int(result.nit),
            "nfev": int(result.nfev),
            "fun": float(result.fun),
        }
        termination = "optimizer_returned"
    except OraclePassFound:
        termination = "oracle_pass_early_stop"
    except EvaluationBudgetReached:
        termination = "exact_evaluation_cap"

    if str(evaluations) in snapshots:
        snapshots["final"] = snapshots[str(evaluations)]
    else:
        snapshot("final")

    return {
        "seed": int(seed),
        "resistor_names": names,
        "bounds_log10_ohm": [2.0, 7.0],
        "max_evaluations": max_evaluations,
        "actual_evaluations": evaluations,
        "valid_evaluations": valid_evaluations,
        "candidate_measurement_errors": candidate_errors,
        "elapsed_seconds": time.monotonic() - started,
        "termination": termination,
        "first_pass": found,
        "best": best,
        "checkpoint_snapshots": snapshots,
        "optimizer_result": optimizer_result,
        "trace_path": trace_path,
    }


if __name__ == "__main__":
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rundir = os.path.join(ROOT, "experiments", "exp4_verify_out")
    base = open(os.path.join(rundir, "rfb_390k.py")).read()
    cut = "simulator = circuit.simulator()"
    circ = base.split(cut)[0] + cut + "\n"
    print("Rfb(k) | smooth amplitude margin | official checker")
    print("-" * 45)
    for rfb in [390, 560, 680, 760, 900, 1200]:
        src = circ.replace("390@u_kΩ", f"{rfb}@u_kΩ")
        amp = osc_margin(src, rundir)
        ok = real_checker_pass(src, rundir)
        print(f"{rfb:>5}k | {amp:>13.6e} | {'PASS' if ok else 'FAIL'}")
