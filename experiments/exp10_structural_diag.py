"""exp10 structural defect classifier (Path-B foundation, K6.1).

Motivation (EXPERIMENT_LOG.md J/K): find-value dies on structure-bottleneck tasks
(p17 current mirror, genuine-A=0; retry recovers 0 structural failures). After the
exp10 solver labels a netlist B (no viable parameters), the right use is NOT auto-fix
but emitting a **precise structural diagnosis package** to feed Path-B (K5): tell the
model which node floats / which stack is broken / diode misplaced / mirror unconnected /
cascode level missing -- far more precise than baseline's generic "redesign".

Two layers:
  L1 = task-agnostic connectivity-graph analysis (floating / dangling / undriven) -- no spec.
  L2 = spec-aware topology comparison (per task expected topology: mirror link, cascode
       level, diode placement, device count).

Faithful principle: parse only, never mutate the netlist; every rule is explainable and
checked against ground truth. Calibrated on 7 hand-verified p17 B netlists (0,1,2,4,7,12,18)
+ A_proxy (14), and must not false-positive on the 12 fixed-checker-passing netlists.

NOTE: the diagnosis strings are English on purpose -- they become the Path-B prompt sent to
the LLM.

Usage:
  python experiments/exp10_structural_diag.py <netlist.sp>              # single, print report
  python experiments/exp10_structural_diag.py --batch 'glob/*.sp'       # batch
"""
from __future__ import annotations

import glob
import sys
from collections import defaultdict

try:
    from experiments import exp10_solve as S
except ModuleNotFoundError:
    import exp10_solve as S

GND = {"0", "gnd"}


# ---------------------------------------------------------------------------
# Connectivity model
# ---------------------------------------------------------------------------
def _build_graph(ckt):
    """Per-net terminal roles: which devices connect and via which terminal.

    roles: mos_d / mos_s / mos_g / mos_b, res, vsrc, isrc.
    """
    net = defaultdict(lambda: {"mos_d": [], "mos_s": [], "mos_g": [], "mos_b": [],
                               "res": [], "vsrc": [], "isrc": []})
    for m in ckt["mos"]:
        net[m["d"]]["mos_d"].append(m["name"])
        net[m["s"]]["mos_s"].append(m["name"])
        net[m["g"]]["mos_g"].append(m["name"])
        net[m["b"]]["mos_b"].append(m["name"])
    for r in ckt["res"]:
        net[r["n1"]]["res"].append(r["name"])
        net[r["n2"]]["res"].append(r["name"])
    for n, v in ckt["vsrc"].items():
        net[v["np"]]["vsrc"].append(n)
        net[v["nm"]]["vsrc"].append(n)
    for line in ckt["verbatim"]:
        t = line.split()
        if t and t[0][0].lower() == "i" and len(t) >= 3:
            net[t[1]]["isrc"].append(t[0])
            net[t[2]]["isrc"].append(t[0])
    return net


def _rails(ckt, net):
    """rail = gnd, plus any voltage-source node tied to gnd (a supply rail such as Vdd)."""
    rails = set(GND)
    for n, v in ckt["vsrc"].items():
        a, b = v["np"], v["nm"]
        if a in GND:
            rails.add(b)
        if b in GND:
            rails.add(a)
    return rails


def _driven(net, rails, g):
    """A net counts as driven if it is a rail, a voltage-source node, an I-source node,
    or the drain of some MOS (a diode node d=g qualifies via its own drain)."""
    if g in rails:
        return True
    info = net[g]
    return bool(info["vsrc"] or info["isrc"] or info["mos_d"])


# ---------------------------------------------------------------------------
# L1: task-agnostic connectivity defects
# ---------------------------------------------------------------------------
def diag_layer1(ckt, net, rails):
    defects = []
    for n, r in net.items():
        if n in rails:
            continue
        n_d, n_s, n_g = len(r["mos_d"]), len(r["mos_s"]), len(r["mos_g"])
        n_chan = n_d + n_s
        has_lowz = bool(r["res"] or r["vsrc"] or r["isrc"])

        # (A) floating source / broken cascode stack: node only used as MOS source,
        #     no transistor drain beneath it and no R/V/I to define its level.
        #     Exception: a source-follower (that MOS's drain is a rail AND its gate is
        #     driven) actively drives this node -> not floating.
        if n_s >= 1 and n_d == 0 and not has_lowz:
            src_mos = [m for m in ckt["mos"] if m["s"] == n]
            follower = any(m["d"] in rails and _driven(net, rails, m["g"]) for m in src_mos)
            if not follower:
                devs = sorted(set(r["mos_s"]))
                defects.append({
                    "kind": "floating_source",
                    "sev": 3,
                    "net": n,
                    "devs": devs,
                    "msg": (f"Node {n} is used only as the source of MOS {','.join(devs)}; "
                            f"no transistor drain connects below it and no resistor/source "
                            f"defines its level => broken cascode stack / floating source "
                            f"(this node should connect to the drain of a lower transistor or to ground)."),
                })
                continue

        # (B) dangling drain: node only on a single MOS drain, nothing else.
        if n_d == 1 and n_s == 0 and n_g == 0 and not has_lowz:
            devs = sorted(set(r["mos_d"]))
            defects.append({
                "kind": "dangling_drain",
                "sev": 3,
                "net": n,
                "devs": devs,
                "msg": (f"Node {n} is used only as the drain of MOS {','.join(devs)} with no "
                        f"other connection => dangling drain (missing upper stacked transistor "
                        f"or load; the drain current has nowhere to go)."),
            })
            continue

        # (C) undriven gate bias: node drives only MOS gates, no channel terminal, and its
        #     only low-impedance tie is resistor(s) to a single rail (no diode/current
        #     reference). Exception: resistors to >=2 distinct rails = a real divider bias.
        if n_g >= 1 and n_chan == 0 and not r["vsrc"] and not r["isrc"]:
            devs = sorted(set(r["mos_g"]))
            if r["res"]:
                rail_ends = set()
                for rr in ckt["res"]:
                    if rr["name"] in r["res"]:
                        other = rr["n2"] if rr["n1"] == n else rr["n1"]
                        if other in rails:
                            rail_ends.add(other)
                if len(rail_ends) >= 2:
                    continue  # resistor divider -> a defined bias, not undriven
                defects.append({
                    "kind": "undriven_gate_bias",
                    "sev": 2,
                    "net": n,
                    "devs": devs,
                    "msg": (f"Gate-bias node {n} is pulled to a rail through a resistor only, "
                            f"with no diode/current reference to anchor its level => the gate "
                            f"voltage driving MOS {','.join(devs)} is not current-anchored "
                            f"(it floats toward the rail)."),
                })
            else:
                defects.append({
                    "kind": "floating_gate",
                    "sev": 3,
                    "net": n,
                    "devs": devs,
                    "msg": (f"Gate node {n} connects only to the gate of MOS {','.join(devs)} "
                            f"with no driver => the gate potential is fully floating."),
                })
    return defects


# ---------------------------------------------------------------------------
# L2: spec-aware. Each task registers its own expected-topology spec + judge.
# ---------------------------------------------------------------------------
# Cascode current mirror (p17): 4 MOS; input side 2 stacked & diode-connected building the
# reference; output side 2 stacked mirroring; output bottom gate must tie to the input mirror
# (diode) node; at least one cascode level (sources not all on a rail).
CASCODE_MIRROR_SPEC = {
    "n_mos": 4,
    "circuit": "cascode current mirror",
    "requires_diode_input": True,
    "requires_cascode": True,
    "requires_mirror_link": True,
}


def _is_diode(m):
    return m["d"] == m["g"]


def _channel_branch(ckt, seed_nets, rails):
    """Spread from seed nets along MOS channel (drain/source) but NOT across rails
    (otherwise both branches merge through gnd); return the MOS in that branch."""
    frontier = {n for n in seed_nets if n not in rails}
    branch, seen_net = [], set()
    changed = True
    while changed:
        changed = False
        for m in ckt["mos"]:
            if m in branch:
                continue
            if m["d"] in frontier or m["s"] in frontier:
                branch.append(m)
                for term in (m["d"], m["s"]):
                    if term not in rails and term not in seen_net:
                        frontier.add(term); seen_net.add(term); changed = True
    return branch


def _iref_node(ckt, rails):
    """Non-rail terminal of the Iref current source (reference-current injection node)."""
    for line in ckt["verbatim"]:
        t = line.split()
        if t and t[0].lower().startswith("iref") and len(t) >= 3:
            for n in (t[1], t[2]):
                if n not in rails:
                    return n
    return None


def _output_nets(net):
    return {n for n in net if "iout" in n.lower() or "vout" in n.lower()}


def diag_layer2_cascode_mirror(ckt, net, rails, spec=CASCODE_MIRROR_SPEC):
    defects = []
    mos = ckt["mos"]

    if len(mos) != spec["n_mos"]:
        defects.append({
            "kind": "device_count",
            "sev": 4,
            "net": None, "devs": [],
            "msg": (f"MOS count = {len(mos)}, expected {spec['n_mos']} (a cascode current "
                    f"mirror needs 2 stacked at the input and 2 stacked at the output) => "
                    f"missing/extra devices."),
        })

    diodes = [m for m in mos if _is_diode(m)]
    diode_nets = {m["g"] for m in diodes}

    if spec["requires_diode_input"] and not diodes:
        defects.append({
            "kind": "no_diode_reference",
            "sev": 4,
            "net": None, "devs": [],
            "msg": ("No diode-connected (d=g) transistor => the current mirror has no input "
                    "reference to establish the gate voltage that gets mirrored."),
        })

    if spec["requires_cascode"]:
        all_src_rail = all(m["s"] in rails for m in mos)
        if all_src_rail and mos:
            defects.append({
                "kind": "missing_cascode_level",
                "sev": 3,
                "net": None,
                "devs": [m["name"] for m in mos],
                "msg": ("Every MOS source ties directly to a rail (gnd/Vdd) => no cascode "
                        "stacking; this degenerates to a simple mirror. Expected 2 stacked "
                        "transistors per side (upper source on the lower drain)."),
            })

    out_nets = _output_nets(net)
    if spec["requires_mirror_link"] and diodes and out_nets:
        iref_n = _iref_node(ckt, rails)
        in_branch = _channel_branch(ckt, [iref_n] if iref_n else [], rails)
        out_branch = _channel_branch(ckt, out_nets, rails)
        in_diode_nets = {m["g"] for m in in_branch if _is_diode(m)}
        out_gate_nets = {m["g"] for m in out_branch}
        if in_diode_nets and out_branch and not (out_gate_nets & in_diode_nets):
            defects.append({
                "kind": "missing_mirror_link",
                "sev": 4,
                "net": None,
                "devs": [m["name"] for m in out_branch],
                "msg": (f"The output-branch gates ({','.join(sorted(out_gate_nets))}) of "
                        f"{','.join(m['name'] for m in out_branch)} do not connect to the "
                        f"input-branch diode reference node ({','.join(sorted(in_diode_nets))}) "
                        f"=> the input current is not copied to the output (mirror link "
                        f"missing; input and output are two independent branches)."),
            })

    for m in diodes:
        if m["d"] in out_nets:
            defects.append({
                "kind": "diode_at_output",
                "sev": 3,
                "net": m["d"],
                "devs": [m["name"]],
                "msg": (f"Output transistor {m['name']} is diode-connected (d=g={m['d']}) => "
                        f"the output node is clamped to a diode drop and is no longer a "
                        f"high-impedance current source (diode misplaced; it belongs on the "
                        f"input side only)."),
            })

    return defects


# ---------------------------------------------------------------------------
# Top level. TASK_L2 maps task_id -> (judge, spec). Only register a task once its
# expected-topology spec is written; p8 (simple current source, not cascode) is
# intentionally NOT registered -> it gets L1 only.
# ---------------------------------------------------------------------------
TASK_L2 = {
    17: (diag_layer2_cascode_mirror, CASCODE_MIRROR_SPEC),
}


def _task_id_from_path(path):
    import re
    m = re.search(r"/p(\d+)/", path) or re.search(r"[pP](\d+)_", path)
    return int(m.group(1)) if m else None


def diagnose(sp_path, task_id=None):
    ckt = S.parse_sp(sp_path)
    net = _build_graph(ckt)
    rails = _rails(ckt, net)
    defects = diag_layer1(ckt, net, rails)
    if task_id is None:
        task_id = _task_id_from_path(sp_path)
    l2 = TASK_L2.get(task_id)
    if l2:
        judge, spec = l2
        defects += judge(ckt, net, rails, spec)
    seen, uniq = set(), []
    for d in sorted(defects, key=lambda x: -x["sev"]):
        key = (d["kind"], d["net"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(d)
    return uniq


def format_report(defects, path=None):
    if not defects:
        return ("Structural diagnosis: no clear structural defect found (likely a pure "
                "parameter problem, or a failure mode not covered by this diagnosis).")
    lines = []
    if path:
        lines.append(f"# Structural diagnosis: {path}")
    for i, d in enumerate(defects, 1):
        lines.append(f"[{i}] ({d['kind']}, sev={d['sev']}) {d['msg']}")
    return "\n".join(lines)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--batch":
        if len(args) != 2:
            raise SystemExit(
                "usage: python experiments/exp10_structural_diag.py "
                "--batch 'PATH_PATTERN'"
            )
        pattern = args[1]
        for p in sorted(glob.glob(pattern)):
            ds = diagnose(p)
            kinds = ",".join(d["kind"] for d in ds) or "(clean)"
            print(f"{p}\t{len(ds)}\t{kinds}")
    else:
        if len(args) != 1:
            raise SystemExit(
                "usage: python experiments/exp10_structural_diag.py CANDIDATE.sp"
            )
        p = args[0]
        print(format_report(diagnose(p), p))
