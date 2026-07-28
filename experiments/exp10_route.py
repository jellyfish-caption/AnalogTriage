"""Minimal online routing helpers for exp10.

This module keeps baseline behavior unchanged unless run.py opts in via --exp10_route.
It provides two capabilities:
1. classify a failed basic-task netlist into A / A_proxy_only / B using exp10;
2. materialize a Path-A solved artifact or build a retry prompt for Path-B-light / Path-B-hard.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from experiments import exp10_prevalence as P
from experiments import exp10_solve as S
from experiments import exp10_structural_diag as D


@dataclass
class RouteDecision:
    label: str
    task_id: int | None
    sol: dict | None
    prompt: str | None
    diagnosis: str | None = None  # the raw structural-diagnosis report (for tracing/logging)


PATH_A_MARKER = (
    "exp10 routing: this topology is parameter-fixable. "
    "A numerically solved parameter set already passes the task checker."
)

# Generic fallbacks, used only when the structural classifier finds no concrete defect.
PATH_B_LIGHT_GENERIC = (
    "exp10 routing result: the current topology can be biased into a viable operating point, "
    "but it still fails the true task function. Keep the overall topology close to the current one, "
    "and make only targeted structural edits around the failing branch (for example, mirror/output/load connections). "
    "Do not only retune resistor values, widths, or bias voltages. Please rewrite the corrected complete code."
)
PATH_B_HARD_GENERIC = (
    "exp10 routing result: no viable parameter setting was found for the current topology. "
    "Treat this as a structural failure. Do not preserve the current topology; redesign the core circuit structure first, "
    "then choose reasonable device values. Please rewrite the corrected complete code."
)


def _diagnosis_report(netlist_path: str, task_id: int | None) -> str | None:
    """Run the structural classifier; return the human/LLM-readable report, or None if it
    found nothing concrete (so the caller can fall back to the generic prompt)."""
    try:
        defects = D.diagnose(netlist_path, task_id)
    except Exception:
        return None
    if not defects:
        return None
    return D.format_report(defects)


def _bias_report(netlist_path: str, sol: dict | None) -> str | None:
    """Solver-localized bias diagnosis: at the solver's best-effort parameters, which
    transistors still cannot be brought into saturation. Deeper than connectivity --
    catches the 'connected but unbiasable' cases the structural parser calls CLEAN."""
    if not sol:
        return None
    try:
        ckt = S.parse_sp(netlist_path)
        volt = S.run_op(ckt, sol)
        regions = S.device_regions(ckt, volt)
    except Exception:
        return None
    stuck = [r for r in regions if r.get("region") != "sat"]
    if not stuck:
        return None
    lines = []
    for r in stuck:
        if r["region"] == "node-missing":
            lines.append(f"- {r['name']}: a terminal node is disconnected from the rest of the circuit.")
        else:
            lines.append(
                f"- {r['name']} ({r['type'].upper()}): stuck in {r['region'].upper()} "
                f"(Vgs={r['vgs']:.2f} V, Vds={r['vds']:.2f} V, Vth={r['vth']:.2f} V); "
                f"cannot be driven into saturation."
            )
    return "\n".join(lines)


# Ablation control: same routing trigger + same solver-B gating, but the message is a GENERIC
# bias nudge with NO device names / no op-point numbers. Tests whether the specific op-point
# localization is load-bearing, or whether just "it's a structural bias problem" gets the same uplift.
PATH_B_GENERIC_BIAS = (
    "exp10 routing result: a numerical solver swept all device values (transistor widths, resistor "
    "values, bias voltages) and could NOT bias the current topology into a working operating point -- "
    "some transistors cannot be brought into saturation under any parameter setting. This is a "
    "structural biasing problem, not a value problem. Change the circuit structure so the transistors "
    "can actually be biased into saturation, then rewrite the corrected complete code."
)


def _path_b_bias_prompt(report: str) -> str:
    # Raw, factual (no reasoning demand): tell the model exactly which devices are stuck.
    return (
        "exp10 routing result: a numerical solver swept all device values (transistor widths, "
        "resistor values, bias voltages) and could NOT bring the following transistors into "
        "saturation under ANY parameter setting -- their bias point is structurally stuck:\n\n"
        f"{report}\n\n"
        "This is a structural biasing problem, not a value problem. Change the circuit structure "
        "so these transistors can actually be biased into saturation, then rewrite the corrected "
        "complete code."
    )


def _path_b_hard_prompt(report: str) -> str:
    return (
        "exp10 routing result: an exhaustive numerical parameter search found NO viable device "
        "values for the current topology, so this is a structural failure (not a value problem). "
        "A structural analysis of the netlist reports the following concrete connectivity defects:\n\n"
        f"{report}\n\n"
        "Fix these structural/connectivity problems first (reconnect the indicated floating nodes, "
        "complete the broken transistor stacks, restore the missing mirror connection, remove misplaced "
        "diode connections), then choose reasonable device values. Please rewrite the corrected complete code."
    )


def _path_b_light_prompt(report: str) -> str:
    return (
        "exp10 routing result: the current topology can be biased into a viable operating point, but it "
        "still fails the true task function. A structural analysis of the netlist reports the following "
        "concrete issues:\n\n"
        f"{report}\n\n"
        "Make targeted structural edits to fix these while keeping the rest of the topology close to the "
        "current one. Do not only retune resistor values, widths, or bias voltages. "
        "Please rewrite the corrected complete code."
    )


def _path_b_connectivity_only_prompt(report: str) -> str:
    # pure ①: connectivity defect list ONLY, no solver/redirect framing (no "no values work / it's structural not value").
    return (
        "A structural analysis of the netlist reports the following connectivity defects:\n\n"
        f"{report}\n\n"
        "Fix these structural/connectivity problems (reconnect floating nodes, complete broken "
        "transistor stacks, restore the mirror connection, remove misplaced diodes), then rewrite "
        "the corrected complete code."
    )


def _path_b_all_prompt(conn_report: str | None, bias_report: str | None) -> str:
    # ①②③: solver-redirect framing + op-point localization + connectivity list.
    parts = [
        "exp10 routing result: a numerical solver swept all device values and could NOT bias this "
        "topology into a working operating point -- this is a structural failure, not a value problem."
    ]
    if bias_report:
        parts.append("Transistors that cannot be brought into saturation:\n" + bias_report)
    if conn_report:
        parts.append("Connectivity defects found by structural analysis:\n" + conn_report)
    parts.append(
        "Fix these structural problems (reconnect/complete the indicated devices so the stuck "
        "transistors can be biased), then rewrite the corrected complete code."
    )
    return "\n\n".join(parts)


_GEN_PROBE_CACHE = {}
_OPAMP_PROBE_CACHE = {}

_TASK_TO_GENERATED_PROBE = {
    **{
        task_id: (
            "amplifier",
            "experiments/generated_probes/amplifier_ac_probe_gen.py",
        )
        for task_id in (1, 2, 3, 4, 5, 14, 15)
    },
    **{
        task_id: (
            "inverter",
            "experiments/generated_probes/inverter_probe_gen.py",
        )
        for task_id in (6, 7)
    },
    **{
        task_id: (
            "current_mirror",
            "experiments/generated_probes/mirror_probe_gen.py",
        )
        for task_id in (8, 17)
    },
    **{
        task_id: (
            "opamp",
            "experiments/generated_probes/opamp_ac_probe_gen.py",
        )
        for task_id in (16, 18, 20, 21)
    },
}


def _format_probe_value(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _family_probe_report(netlist_path: str, task_id: int | None) -> str | None:
    """Run the frozen generated probe registered for this Basic checker family."""
    registered = _TASK_TO_GENERATED_PROBE.get(task_id)
    if registered is None:
        return None
    family, path = registered
    if not os.path.exists(path + ".FROZEN"):
        if os.getenv("EXP10_REQUIRE_FROZEN_PROBES") == "1":
            raise RuntimeError(
                f"required generated probe is not frozen for p{task_id}: {path}"
            )
        return None
    try:
        import importlib.util
        if path not in _GEN_PROBE_CACHE:
            from importlib.machinery import SourceFileLoader
            module_name = "exp10_generated_probe_" + family
            loader = SourceFileLoader(module_name, path)
            spec = importlib.util.spec_from_loader(module_name, loader)
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            _GEN_PROBE_CACHE[path] = mod
        out = _GEN_PROBE_CACHE[path].probe(netlist_path)
    except Exception:
        if os.getenv("EXP10_REQUIRE_FROZEN_PROBES") == "1":
            raise
        return None

    if "verdict" in out:
        verdict = str(out.get("verdict", "")).upper()
        if verdict == "ERROR":
            # ERROR is an explicit frozen-probe contract state, not a circuit
            # verdict.  Defer to the normal checker feedback just as the
            # pre-registered toolbox protocol requires.  Strict mode still
            # fail-closes for a missing/unloadable/unfrozen probe or a malformed
            # response; it must not turn a valid measurement ERROR into a
            # campaign-level crash.
            return None
        if verdict == "":
            if os.getenv("EXP10_REQUIRE_FROZEN_PROBES") == "1":
                raise RuntimeError(
                    f"generated {family} probe returned an empty verdict "
                    f"for p{task_id}"
                )
            return None
    elif "pass" in out:
        verdict = "PASS" if bool(out.get("pass")) else "FAIL"
    else:
        if os.getenv("EXP10_REQUIRE_FROZEN_PROBES") == "1":
            raise RuntimeError(
                f"generated {family} probe returned no verdict for p{task_id}"
            )
        return None

    report = _format_probe_value(out.get("report", ""))
    margins = _format_probe_value(out.get("margins", {}))
    return (
        f"Frozen generated {family} probe verdict: {verdict}.\n"
        f"Measured checker-aligned facts: {report}\n"
        f"Continuous margins: {margins}"
    )


def _gen_probe_report(netlist_path: str) -> str | None:
    """EXP10_PROBE_IMPL=gen: 用 LLM 生成并冻结的探针(agreement 验证过)产报告。
    与手写版的差别 = 少机制解读句(只有测量值 vs 阈值)——正是要对照的语义层。"""
    try:
        import importlib.util
        path = "experiments/generated_probes/mirror_probe_gen.py"
        if not os.path.exists(path + ".FROZEN"):
            return None
        if path not in _GEN_PROBE_CACHE:
            from importlib.machinery import SourceFileLoader
            loader = SourceFileLoader("mirror_probe_gen_rt", path)
            spec = importlib.util.spec_from_loader("mirror_probe_gen_rt", loader)
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            _GEN_PROBE_CACHE[path] = mod
        out = _GEN_PROBE_CACHE[path].probe(netlist_path)
        rep = out.get("report")
        return rep if rep else None
    except Exception:
        return None


def _opamp_dc_probe_report(netlist_path: str) -> str | None:
    """Return a generated opamp dc_screen report only for definite FAIL cases."""
    try:
        import importlib.util
        path = "experiments/generated_probes/opamp_probe_gen.py"
        if not os.path.exists(path + ".FROZEN"):
            return None
        if path not in _OPAMP_PROBE_CACHE:
            from importlib.machinery import SourceFileLoader
            loader = SourceFileLoader("opamp_probe_gen_rt", path)
            spec = importlib.util.spec_from_loader("opamp_probe_gen_rt", loader)
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            _OPAMP_PROBE_CACHE[path] = mod
        out = _OPAMP_PROBE_CACHE[path].probe(netlist_path)
        if str(out.get("verdict", "")).upper() != "FAIL":
            return None
        rep = out.get("report") or "Generated opamp DC screen returned FAIL."
        return "Generated opamp DC screen verdict: FAIL.\n" + rep
    except Exception:
        return None


def _mirror_probe_report(netlist_path: str) -> str | None:
    """Functional measurements for current-mirror A_proxy cases (raw facts, one factual
    interpretation line per pattern; no reasoning demand)."""
    if os.getenv("EXP10_PROBE_IMPL") == "gen":
        rep = _family_probe_report(
            netlist_path, P._task_id_from_path(netlist_path)
        )
        if rep:
            return rep
        # 生成探针不可用时回退手写(并继续走下面原路)
    try:
        from experiments.exp10_mirror_probe import probe, LOADS
        r = probe(netlist_path)
    except Exception:
        return None
    if "currents" not in r or not r.get("currents") or r.get("pattern", "").startswith(("SIM", "NO_")):
        return None
    cur = ", ".join(f"{c*1e6:.1f}" for c in r["currents"])
    lines = [
        f"Measured output current at load resistances {LOADS} Ohm: [{cur}] uA (Iref = {r['iref']*1e6:.0f} uA).",
        f"Tracking test: with Iref changed to 1.55 mA, I_out = {1e3*(r.get('i_rep') or 0):.2f} mA (a true mirror should give ~1.55 mA).",
    ]
    if r["pattern"].startswith(("NO_TRACK","OUTPUT_BLIND")):
        lines.append(
            "The output current does NOT respond to Iref at all: the output-side gate voltage appears to come from "
            "a fixed bias source instead of the diode-connected reference, so the mirror never tracks. "
            "Derive the output gate voltage from the reference branch (diode node)."
        )
    elif r["pattern"] == "HIGH_VARIATION":
        lines.append(
            "The output current varies strongly with the load: the output is NOT a high-impedance "
            "current source (the output device behaves resistively). Restructure the output branch so it "
            "holds a constant current across loads."
        )
    elif r["pattern"] == "ZERO_OUTPUT":
        lines.append("No current flows in the output branch at all.")
    return "\n".join(lines)


def _path_b_probeonly_prompt(report: str) -> str:
    # B 层载荷=仅功能测量;redirect 框架与其它臂逐字一致。
    return (
        "exp10 routing result: a numerical parameter search found NO viable device values for the "
        "current topology -- this is a structural failure, not a value problem. Functional "
        "measurements of the circuit as-is:\n\n"
        f"{report}\n\n"
        "Change the circuit structure accordingly (do not only retune resistor values, widths, or "
        "bias voltages), then rewrite the corrected complete code."
    )


def _path_b_probe_prompt(report: str) -> str:
    return (
        "exp10 routing result: the current topology CAN be biased (a viable operating point exists), "
        "but it fails the functional test. Functional measurements of your circuit:\n\n"
        f"{report}\n\n"
        "Fix the structure accordingly (do not only retune values), then rewrite the corrected complete code."
    )


def classify_failure(netlist_path: str) -> RouteDecision:
    # pure ① (connectivity_only): no solver, just connectivity hints on failure.
    if os.getenv("EXP10_ROUTE_B_MODE") == "connectivity_only":
        task_id = P._task_id_from_path(netlist_path)
        report = _diagnosis_report(netlist_path, task_id)
        prompt = _path_b_connectivity_only_prompt(report) if report else None
        return RouteDecision(label="conn_only", task_id=task_id, sol=None, prompt=prompt, diagnosis=report)

    label, sol, task_id = P.classify(netlist_path)
    prompt = None
    report = None
    if label == "A_proxy_only":
        # EXP10_ROUTE_APROXY_MODE=probe (L10e): A_proxy 是"可偏置但功能错"——连通/op-point 在此
        # 结构性失声(最后一公里静默区)。探针给功能级测量+一句事实解读(raw,无 reasoning)。
        # =planner (L10f→): 在探针测量之上加 LLM 因果推理(CAUSE/EDIT/PREDICTION),失败回退 probe。
        apx_mode = os.getenv("EXP10_ROUTE_APROXY_MODE")
        if apx_mode in ("probe", "planner"):
            report = (
                _family_probe_report(netlist_path, task_id)
                if os.getenv("EXP10_PROBE_IMPL") == "gen"
                else (
                    _mirror_probe_report(netlist_path)
                    if task_id in (8, 17)
                    else None
                )
            )
            prompt = _path_b_probe_prompt(report) if report else PATH_B_LIGHT_GENERIC
            if apx_mode == "planner" and report and task_id in (8, 17):
                from experiments import exp10_planner as PL
                analysis = PL.planner_analysis(netlist_path, task_id, report, _bias_report(netlist_path, sol))
                if analysis:
                    report = analysis
                    prompt = PL.build_retry_prompt(analysis)
        else:
            report = _diagnosis_report(netlist_path, task_id)
            prompt = _path_b_light_prompt(report) if report else PATH_B_LIGHT_GENERIC
    elif label == "B":
        opamp_probe_mode = os.getenv("EXP10_ROUTE_OPAMP_DCSCREEN")
        if task_id in (18, 20) and opamp_probe_mode in ("gen", "gen_only"):
            report = _opamp_dc_probe_report(netlist_path)
            if report:
                prompt = _path_b_probeonly_prompt(report)
                return RouteDecision(label=label, task_id=task_id, sol=sol, prompt=prompt, diagnosis=report)
            if opamp_probe_mode == "gen_only":
                return RouteDecision(label=label, task_id=task_id, sol=sol, prompt=None, diagnosis=None)

        # EXP10_ROUTE_B_MODE: "bias"(默认,求解器 op-point 定位卡住的管,L5) 或
        # "connectivity"(旧的连通性诊断,L2c)。
        mode = os.getenv("EXP10_ROUTE_B_MODE", "bias")
        if mode == "probe_only":
            # 消息内容分解臂(iii): redirect 框架恒定,载荷只有功能测量(无 op-point 定位)。
            probe_rep = (
                _family_probe_report(netlist_path, task_id)
                if os.getenv("EXP10_PROBE_IMPL") == "gen"
                else (
                    _mirror_probe_report(netlist_path)
                    if task_id in (8, 17)
                    else None
                )
            )
            report = probe_rep
            prompt = _path_b_probeonly_prompt(probe_rep) if probe_rep else PATH_B_HARD_GENERIC
        elif mode == "planner":
            # B 层 planner:把 Path-B 的精确 op-point 定位(+探针测量)喂独立推理调用。
            biasrep = _bias_report(netlist_path, sol)
            probe_rep = (
                _family_probe_report(netlist_path, task_id)
                if os.getenv("EXP10_PROBE_IMPL") == "gen"
                else (
                    _mirror_probe_report(netlist_path)
                    if task_id in (8, 17)
                    else None
                )
            )
            from experiments import exp10_planner as PL
            analysis = PL.planner_analysis(netlist_path, task_id, probe_rep, biasrep, biasable=False)
            if analysis:
                report = analysis
                prompt = PL.build_retry_prompt(analysis, biasable=False)
            else:
                report = biasrep
                prompt = _path_b_bias_prompt(biasrep) if biasrep else PATH_B_HARD_GENERIC
        elif mode == "all":
            # ①②③: redirect framing + op-point localization + connectivity list.
            conn = _diagnosis_report(netlist_path, task_id)
            biasrep = _bias_report(netlist_path, sol)
            report = _path_b_all_prompt(conn, biasrep)
            prompt = report if (conn or biasrep) else PATH_B_HARD_GENERIC
        elif mode == "generic_bias":
            # ablation: keep solver-B gating, strip the specific localization content.
            prompt = PATH_B_GENERIC_BIAS
        elif mode == "bias":
            biasrep = _bias_report(netlist_path, sol)
            report = biasrep
            # 终版(缺漏1): B 层同时带功能测量——器件级原因(op-point)+功能级后果(探针)。
            probe_rep = (
                _family_probe_report(netlist_path, task_id)
                if os.getenv("EXP10_PROBE_IMPL") == "gen"
                else (
                    _mirror_probe_report(netlist_path)
                    if task_id in (8, 17)
                    else None
                )
            )
            if report and probe_rep:
                report = report + "\n\nFunctional measurements of the circuit as-is:\n" + probe_rep
            elif probe_rep:
                report = probe_rep
            if report and probe_rep is not None and not biasrep:
                prompt = _path_b_probeonly_prompt(report)
            else:
                prompt = _path_b_bias_prompt(report) if report else PATH_B_HARD_GENERIC
        else:
            report = _diagnosis_report(netlist_path, task_id)
            prompt = _path_b_hard_prompt(report) if report else PATH_B_HARD_GENERIC
    return RouteDecision(label=label, task_id=task_id, sol=sol, prompt=prompt, diagnosis=report)


def solved_pyspice_code(netlist_path: str, sol: dict) -> str:
    ckt = S.parse_sp(netlist_path)
    return P.emit_pyspice_from_solved_sp(ckt, sol, include_simulator=True)


def solved_spice_text(netlist_path: str, sol: dict) -> str:
    ckt = S.parse_sp(netlist_path)
    solved = S.build_netlist(ckt, sol)
    lines = []
    for line in solved.splitlines():
        if line.strip().lower().startswith('.control'):
            break
        if line.strip().startswith('* exp10 solve'):
            continue
        lines.append(line)
    return "\n".join(lines).rstrip() + "\n"


def write_path_a_success(netlist_path: str, sol: dict, solved_code_path: str, solved_netlist_path: str):
    # Route A success: persist a clean solved candidate so the online experiment can stop
    # without re-asking the LLM to rewrite a circuit that exp10 already repaired.
    code = solved_pyspice_code(netlist_path, sol)
    netlist = solved_spice_text(netlist_path, sol)
    with open(solved_code_path, 'w') as f:
        f.write(code)
    with open(solved_netlist_path, 'w') as f:
        f.write(netlist)


def write_route_marker(path: str, decision: RouteDecision):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(f"label={decision.label}\n")
        f.write(f"task_id={decision.task_id}\n")
        if decision.prompt:
            f.write("prompt=\n")
            f.write(decision.prompt + "\n")
