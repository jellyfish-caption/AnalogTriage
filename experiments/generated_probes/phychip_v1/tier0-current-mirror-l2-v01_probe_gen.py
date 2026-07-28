import re
import math
from experiments import phychip_v1_probe_toolbox as T

TASK_ID = "tier0-current-mirror-l2-v01"


def _find_val(text: str, name: str):
    pattern = r'(?i)\b' + re.escape(name) + r'\s*=\s*(-?\d+\.?\d*(?:[eE][-+]?\d+)?)'
    m = re.search(pattern, text)
    if m is None:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def probe(candidate_path: str) -> dict:
    raw = T.measure(TASK_ID, candidate_path)

    if raw.get("status") != "ok":
        return {
            "verdict": "ERROR",
            "report": "measurement failed or unavailable",
            "margins": {},
        }

    combined = raw.get("combined", "")

    iout_p9 = _find_val(combined, "iout_p9")
    rout = _find_val(combined, "rout")
    match_err = _find_val(combined, "match_err")
    comp_err = _find_val(combined, "comp_err")

    if any(v is None for v in (iout_p9, rout, match_err, comp_err)):
        return {
            "verdict": "ERROR",
            "report": "missing one or more required measurements: iout_p9, rout, match_err, comp_err",
            "margins": {},
        }

    m_match = 0.01 - abs(match_err)
    m_rout = rout - 500e3
    m_comp = 0.02 - abs(comp_err)
    m_iout = min(iout_p9 - 90e-6, 110e-6 - iout_p9)

    pass_all = (
        abs(match_err) < 0.01
        and rout >= 500e3
        and abs(comp_err) < 0.02
        and (90e-6 < iout_p9 < 110e-6)
    )

    report = (
        f"iout_p9={iout_p9:.6g} A, rout={rout:.6g} ohm, "
        f"match_err={match_err:.6g}, comp_err={comp_err:.6g}"
    )

    return {
        "verdict": "PASS" if pass_all else "FAIL",
        "report": report,
        "margins": {
            "match_err_margin": m_match,
            "rout_margin": m_rout,
            "comp_err_margin": m_comp,
            "iout_p9_margin": m_iout,
        },
    }
