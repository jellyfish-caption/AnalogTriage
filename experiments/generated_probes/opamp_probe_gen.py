import copy
import re
import math
from experiments import exp10_solve as S


def probe(sp_path: str) -> dict:
    ckt = S.parse_sp(sp_path)

    # DC operating point
    volt = S.run_op(ckt, {})
    if volt is None:
        return {
            "verdict": "FAIL",
            "report": "DC operating point simulation failed; the circuit cannot be evaluated.",
            "margins": {"op_success": 0.0},
        }

    mos_list = ckt.get("mos", [])
    mos_names = [m["name"] for m in mos_list]

    # Screen 1: checker requires every MOSFET's internal drain current @m[id] >= 1e-5.
    # We cannot measure @id with the available plumbing, but we can conservatively FAIL
    # when the DC node voltages prove a MOSFET is in cutoff for the given model type.
    #
    # For an nMOS: cutoff if Vgs <= Vth (using source as reference).
    # For a pMOS: cutoff if Vsg <= |Vth|, equivalently Vgs >= Vth (Vth is typically negative).
    #
    # This is a sufficient condition for the checker's current test to fail.
    cutoff_evidence = []
    margins = {
        "op_success": 1.0,
        "mos_cutoff_margin": {},
        "mos_vgs": {},
        "mos_vth": {},
        "mos_type": {},
        "mos_nodes": {},
    }

    for m in mos_list:
        name = m["name"]
        d = str(m["d"]).lower()
        g = str(m["g"]).lower()
        s = str(m["s"]).lower()
        b = str(m["b"]).lower()
        model = str(m["model"])
        model_info = ckt.get("models", {}).get(model, {})
        mtype = str(model_info.get("type", "")).lower()
        vth = model_info.get("vth", None)

        vd = float(volt.get(d, 0.0))
        vg = float(volt.get(g, 0.0))
        vs = float(volt.get(s, 0.0))

        vgs = vg - vs
        vsg = vs - vg

        margins["mos_vgs"][name] = vgs
        margins["mos_vth"][name] = vth
        margins["mos_type"][name] = mtype
        margins["mos_nodes"][name] = {"d": d, "g": g, "s": s, "b": b, "vd": vd, "vg": vg, "vs": vs}

        if vth is None:
            # If model threshold is unavailable, we cannot make a cutoff determination.
            margins["mos_cutoff_margin"][name] = None
            continue

        if mtype == "nmos":
            # Positive margin means safely on; negative/zero means cutoff or at threshold.
            margin = vgs - float(vth)
            margins["mos_cutoff_margin"][name] = margin
            if margin <= 0.0:
                cutoff_evidence.append(
                    f"{name}: nMOS cutoff evidence, Vgs={vgs:.6g} V <= Vth={float(vth):.6g} V"
                )
        elif mtype == "pmos":
            # For pMOS, use Vsg - |Vth| as on-margin.
            margin = vsg - abs(float(vth))
            margins["mos_cutoff_margin"][name] = margin
            if margin <= 0.0:
                cutoff_evidence.append(
                    f"{name}: pMOS cutoff evidence, Vsg={vsg:.6g} V <= |Vth|={abs(float(vth)):.6g} V"
                )
        else:
            margins["mos_cutoff_margin"][name] = None

    if cutoff_evidence:
        return {
            "verdict": "FAIL",
            "report": "DC operating point proves cutoff for at least one MOSFET: " + "; ".join(cutoff_evidence),
            "margins": margins,
        }

    # Additional conservative screen: if any MOS gate/source/drain node is missing from the
    # operating point result, we cannot prove pass/fail, so defer.
    missing_nodes = []
    for m in mos_list:
        for node_name in (str(m["d"]).lower(), str(m["g"]).lower(), str(m["s"]).lower(), str(m["b"]).lower()):
            if node_name not in volt:
                missing_nodes.append(f"{m['name']}:{node_name}")
    if missing_nodes:
        return {
            "verdict": "DEFER",
            "report": "DC operating point exists, but some MOS nodes are unavailable in the result: "
                      + ", ".join(sorted(set(missing_nodes))),
            "margins": margins,
        }

    # We cannot measure the checker's internal @m[id] currents or AC gains with the available tools.
    # If no MOSFET is provably cut off from DC evidence, defer.
    return {
        "verdict": "DEFER",
        "report": "DC evidence does not prove any MOSFET is in cutoff; the checker's AC/current criteria cannot be fully screened.",
        "margins": margins,
    }
