"""Native checker replay and task-family helpers used by AnalogTriage.

The historical ``exp10`` filename is retained for import compatibility. This
module is part of the released routing implementation, not a separate reported
experiment.
"""
import os
import re
import subprocess
import sys

try:
    from experiments import exp10_solve as S
except ModuleNotFoundError:
    # Support direct execution from the experiments directory.
    import exp10_solve as S

TASK_TO_CHECKER = {
    1: "Amplifier",
    2: "Amplifier",
    3: "Amplifier",
    4: "Amplifier",
    5: "Amplifier",
    6: "Inverter",
    7: "Inverter",
    8: "CurrentMirror",
    14: "Amplifier",
    15: "Amplifier",
    16: "Opamp",
    17: "CurrentMirror",
    18: "Opamp",
    20: "Opamp",
    21: "Opamp",
}


def _checker_name_for_task(task_id):
    checker = TASK_TO_CHECKER.get(task_id)
    # Audit hook (2026-06-30): allow offline prevalence re-evaluation to swap in a
    # fixed CurrentMirror oracle for p8/p17 without mutating the original baseline checker.
    if checker == "CurrentMirror":
        return os.getenv("EXP10_CURRENTMIRROR_CHECKER", checker)
    return checker

UNIT_MULT = {
    "t": 1e12,
    "g": 1e9,
    "meg": 1e6,
    "k": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
    "": 1.0,
}


def _to_float(token):
    s = token.strip().lower()
    # Strip physical-unit suffixes while preserving SPICE magnitude prefixes.
    s = s.replace("ohm", "")
    s = re.sub(r"^([+-]?[\d.]+(?:e[+-]?\d+)?)(meg|[tgkmunpf]?)(a|v|f|h)$", r"\1\2", s)

    m = re.match(r"^([+-]?[\d.]+(?:e[+-]?\d+)?)(meg|[tgkmunpf]?)$", s)
    if not m:
        return float(s)
    return float(m.group(1)) * UNIT_MULT[m.group(2)]


def _node_expr(node):
    n = node.strip()
    if n.lower() in ("0", "gnd"):
        return "circuit.gnd"
    return repr(n)


def _model_to_py(line):
    t = line.split()
    if len(t) < 3:
        return None
    name = t[1]
    mtype = "pmos" if "pmos" in line.lower() else "nmos"
    inside = ""
    mm = re.search(r"\((.*)\)", line)
    if mm:
        inside = mm.group(1)

    kwargs = []
    for key, val in re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([+-]?[\d.]+(?:e[+-]?\d+)?)", inside):
        k = key.lower()
        import keyword
        if keyword.iskeyword(k):
            k = k + "_"
        kwargs.append(f"{k}={val}")

    if kwargs:
        return f"circuit.model({name!r}, {mtype!r}, {', '.join(kwargs)})"
    return f"circuit.model({name!r}, {mtype!r})"


def emit_pyspice_from_solved_sp(ckt, sol, include_simulator=True):
    solved_sp = S.build_netlist(ckt, sol)
    raw_lines = solved_sp.splitlines()

    py = [
        "from PySpice.Spice.Netlist import Circuit",
        "from PySpice.Unit import *",
        "circuit = Circuit('solved')",
    ]

    for line in raw_lines:
        s = line.strip()
        if (not s) or s.startswith("*"):
            continue
        if s.lower().startswith(".control"):
            break

        c = s[0].lower()
        tok = s.split()

        if c == ".":
            if s.lower().startswith(".model"):
                mdl = _model_to_py(s)
                if mdl:
                    py.append(mdl)
            continue

        if c == "v" and len(tok) >= 4:
            name, np_node, nm_node, val = tok[0], tok[1], tok[2], tok[3]
            inst = name[1:] if len(name) > 1 else name
            fv = _to_float(val)
            if np_node.lower().startswith("vin") or nm_node.lower().startswith("vin"):
                py.append(
                    f"circuit.V({inst!r}, {_node_expr(np_node)}, {_node_expr(nm_node)}, \"dc {fv} ac 1n\")"
                )
            else:
                py.append(
                    f"circuit.V({inst!r}, {_node_expr(np_node)}, {_node_expr(nm_node)}, {fv})"
                )
            continue

        if c == "i" and len(tok) >= 4:
            name, np_node, nm_node, val = tok[0], tok[1], tok[2], tok[3]
            inst = name[1:] if len(name) > 1 else name
            fv = _to_float(val)
            py.append(f"circuit.I({inst!r}, {_node_expr(np_node)}, {_node_expr(nm_node)}, {fv})")
            continue

        if c == "r" and len(tok) >= 4:
            name, n1, n2, val = tok[0], tok[1], tok[2], tok[3]
            inst = name[1:] if len(name) > 1 else name
            fv = _to_float(val)
            py.append(f"circuit.R({inst!r}, {_node_expr(n1)}, {_node_expr(n2)}, {fv})")
            continue

        if c == "c" and len(tok) >= 4:
            name, n1, n2, val = tok[0], tok[1], tok[2], tok[3]
            inst = name[1:] if len(name) > 1 else name
            fv = _to_float(val)
            py.append(f"circuit.C({inst!r}, {_node_expr(n1)}, {_node_expr(n2)}, {fv})")
            continue

        if c == "m" and len(tok) >= 6:
            name, d, g, src, b, model = tok[:6]
            inst = name[1:] if len(name) > 1 else name
            lval = 1e-6
            wval = 50e-6
            for p in tok[6:]:
                if "=" not in p:
                    continue
                k, v = p.split("=", 1)
                if k.lower() == "l":
                    lval = _to_float(v)
                elif k.lower() == "w":
                    wval = _to_float(v)
            py.append(
                f"circuit.MOSFET({inst!r}, {_node_expr(d)}, {_node_expr(g)}, {_node_expr(src)}, {_node_expr(b)}, "
                f"model={model!r}, w={wval}, l={lval})"
            )
            continue

    if include_simulator:
        py.append("simulator = circuit.simulator()")
    return "\n".join(py)


def emit_tier2_from_solved_sp(ckt, sol, checker_name):
    # Keep a clean candidate emitter separate from the Tier-2 harness so exp10 can
    # optionally materialize a routed "Path-A success" artifact without re-asking the LLM.
    py = [emit_pyspice_from_solved_sp(ckt, sol), "import sys"]
    py.append(open(f"problem_check/{checker_name}.py", "r").read())
    return "\n".join(py)


def _task_id_from_path(sp_path):
    b = os.path.basename(sp_path)
    m = re.match(r"p(\d+)_", b)
    if m:
        return int(m.group(1))
    m2 = re.search(r"/p(\d+)/", sp_path)
    if m2:
        return int(m2.group(1))
    return None


def tier2(ckt, sol, task_id, case_tag="case"):
    checker = _checker_name_for_task(task_id)
    if checker is None:
        return None

    code = emit_tier2_from_solved_sp(ckt, sol, checker)
    keep = os.getenv("EXP10_KEEP_TIER2", "0") == "1"
    if keep:
        out_dir = "experiments/prevalence_logs/tier2_tmp"
        os.makedirs(out_dir, exist_ok=True)
        p = os.path.join(out_dir, f"p{task_id}_{case_tag}_tier2_check.py")
    else:
        p = f"experiments/_t2tmp_p{task_id}.py"
    with open(p, "w") as f:
        f.write(code)

    try:
        r = subprocess.run(
            [sys.executable, "-u", p],
            capture_output=True,
            text=True,
            timeout=90,
            env=os.environ.copy(),
        )
        # Preserve PASS, FAIL, and checker-crash as distinct outcomes.
        if r.returncode == 0:
            return True
        if r.returncode == 2:
            return False
        return None
    except Exception:
        return None
    finally:
        if (not keep) and os.path.exists(p):
            os.remove(p)


def classify(sp):
    task_id = _task_id_from_path(sp)
    ckt = S.parse_sp(sp)
    if not ckt["mos"]:
        return "noparse", None, task_id
    case_tag = os.path.splitext(os.path.basename(sp))[0]

    # Replay the original candidate before numerical search.
    has_checker = _checker_name_for_task(task_id) is not None

    t0 = tier2(ckt, {}, task_id, case_tag=case_tag + "_t0")
    if t0 is True:
        return "already_correct", {}, task_id
    _, _, sol, pen = S.solve(sp, budget=400, seed=0,
                             workers=int(os.getenv("EXP10_SOLVE_WORKERS", "-1")))

    # The official checker, rather than the saturation proxy, decides success.
    t2 = tier2(ckt, sol, task_id, case_tag=case_tag)
    if t2 is True:
        return "A", sol, task_id
    if t2 is False:
        return ("A_proxy_only" if pen < 1e-3 else "B"), sol, task_id
    if not has_checker:
        return ("A_tier2_na" if pen < 1e-3 else "B"), sol, task_id
    return "oracle_crash", sol, task_id
