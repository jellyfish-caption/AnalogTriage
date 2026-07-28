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
            "report": "DC operating point could not be simulated; checker would fail.",
            "margins": {"op_simulatable": 0.0},
        }

    mos = ckt.get("mos", [])
    mos_names = [m["name"] for m in mos]

    # Checker's first gate: every MOSFET must have Id >= 1e-5.
    # We cannot measure @m[id] with the available plumbing, so we use a conservative
    # DC screen based on node voltages and device type.
    #
    # For an NMOS, if Vgs <= Vth (using parsed model threshold when available),
    # it is certainly in cutoff in a simple DC sense.
    # For a PMOS, if Vsg <= |Vth|, likewise certainly cutoff.
    #
    # If we cannot prove cutoff from DC node voltages, we must DEFER.
    margins = {
        "op_simulatable": 1.0,
    }
    report_lines = []
    definite_fail = False

    models = ckt.get("models", {})

    for m in mos:
        name = m["name"]
        d = str(m["d"]).lower()
        g = str(m["g"]).lower()
        s = str(m["s"]).lower()
        b = str(m["b"]).lower()
        model_name = str(m["model"])
        model = models.get(model_name, {})
        mtype = str(model.get("type", "")).lower()
        vth = model.get("vth", None)

        vd = volt.get(d, None)
        vg = volt.get(g, None)
        vs = volt.get(s, None)
        vb = volt.get(b, None)

        if vd is None or vg is None or vs is None or vb is None:
            raise RuntimeError(f"unsupported measurement: missing node voltage for MOSFET {name}")

        vgs = vg - vs
        vds = vd - vs
        vbs = vb - vs
        vgd = vg - vd
        vsg = vs - vg

        # Conservative cutoff screen using threshold if available.
        if vth is None:
            cutoff_margin = None
        else:
            if mtype == "nmos":
                cutoff_margin = vgs - float(vth)
            elif mtype == "pmos":
                cutoff_margin = vsg - abs(float(vth))
            else:
                cutoff_margin = None

        margins[f"{name}.vd"] = vd
        margins[f"{name}.vg"] = vg
        margins[f"{name}.vs"] = vs
        margins[f"{name}.vb"] = vb
        margins[f"{name}.vgs"] = vgs
        margins[f"{name}.vds"] = vds
        margins[f"{name}.vbs"] = vbs
        if cutoff_margin is not None:
            margins[f"{name}.cutoff_margin"] = cutoff_margin

        if cutoff_margin is not None and cutoff_margin <= 0:
            definite_fail = True
            report_lines.append(
                f"{name}: {mtype} cutoff screen triggered (Vgs-Vth={cutoff_margin:.6g} <= 0)"
                if mtype == "nmos"
                else f"{name}: {mtype} cutoff screen triggered (Vsg-|Vth|={cutoff_margin:.6g} <= 0)"
            )
        else:
            if cutoff_margin is None:
                report_lines.append(f"{name}: insufficient model data for cutoff screen; DC cannot rule out pass")
            else:
                report_lines.append(
                    f"{name}: cutoff screen not triggered (margin={cutoff_margin:.6g}); DC cannot rule out pass"
                )

    if definite_fail:
        return {
            "verdict": "FAIL",
            "report": "DC evidence proves at least one MOSFET is in cutoff; checker would fail.\n"
                      + "\n".join(report_lines),
            "margins": margins,
        }

    return {
        "verdict": "DEFER",
        "report": "DC operating point does not conclusively violate the checker's MOS current requirement.\n"
                  "AC gain check is unsupported by this probe, so the true checker must decide.\n"
                  + "\n".join(report_lines),
        "margins": margins,
    }
