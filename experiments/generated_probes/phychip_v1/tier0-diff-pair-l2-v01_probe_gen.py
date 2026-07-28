import re
import math
from experiments import phychip_v1_probe_toolbox as T


TASK_ID = "tier0-diff-pair-l2-v01"


def _grab(name: str, text: str):
    m = re.search(
        r'\b' + re.escape(name) + r'\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)',
        text,
    )
    return float(m.group(1)) if m else None


def probe(candidate_path: str) -> dict:
    raw = T.measure(TASK_ID, candidate_path)

    if raw.get("status") != "ok":
        return {
            "verdict": "ERROR",
            "report": f"measurement failed: status={raw.get('status')}, returncode={raw.get('returncode')}",
            "margins": {},
        }

    combined = raw.get("combined", "")

    pwr_mw = _grab("pwr_mw", combined)
    av_dc_db = _grab("av_dc_db", combined)
    av_at_bw = _grab("av_at_bw", combined)
    av_icmr_lo = _grab("av_icmr_lo", combined)
    av_icmr_hi = _grab("av_icmr_hi", combined)

    vals = [pwr_mw, av_dc_db, av_at_bw, av_icmr_lo, av_icmr_hi]
    if any(v is None for v in vals):
        margins = {
            "pwr_mw_le_1p6": (1.6 - pwr_mw) if pwr_mw is not None else float("-inf"),
            "av_dc_db_in_41_47": (
                min(av_dc_db - 41.0, 47.0 - av_dc_db) if av_dc_db is not None else float("-inf")
            ),
            "bw_500k_within_3db": (
                3.0 - (av_dc_db - av_at_bw) if (av_dc_db is not None and av_at_bw is not None) else float("-inf")
            ),
            "icmr_lo_within_2db": (
                2.0 - abs(av_icmr_lo - av_dc_db)
                if (av_icmr_lo is not None and av_dc_db is not None)
                else float("-inf")
            ),
            "icmr_hi_within_2db": (
                2.0 - abs(av_icmr_hi - av_dc_db)
                if (av_icmr_hi is not None and av_dc_db is not None)
                else float("-inf")
            ),
        }
        return {
            "verdict": "FAIL",
            "report": "missing measurement(s) in simulator output",
            "margins": margins,
        }

    m1 = min(av_dc_db - 41.0, 47.0 - av_dc_db)
    m2 = 3.0 - (av_dc_db - av_at_bw)
    m3 = 1.6 - abs(pwr_mw)
    m4 = 2.0 - abs(av_icmr_lo - av_dc_db)
    m5 = 2.0 - abs(av_icmr_hi - av_dc_db)

    pass_all = (
        (41.0 <= av_dc_db <= 47.0)
        and ((av_dc_db - av_at_bw) <= 3.0)
        and (abs(pwr_mw) <= 1.6)
        and (abs(av_icmr_lo - av_dc_db) <= 2.0)
        and (abs(av_icmr_hi - av_dc_db) <= 2.0)
    )

    verdict = "PASS" if pass_all else "FAIL"
    report = (
        f"Av_dc={av_dc_db:.3f} dB (41..47), "
        f"Av@500kHz={av_at_bw:.3f} dB, "
        f"Pwr={pwr_mw:.3f} mW (<=1.6), "
        f"ICMR_lo={av_icmr_lo:.3f} dB, ICMR_hi={av_icmr_hi:.3f} dB"
    )

    return {
        "verdict": verdict,
        "report": report,
        "margins": {
            "av_dc_db_in_41_47": m1,
            "bw_500k_within_3db": m2,
            "pwr_mw_le_1p6": m3,
            "icmr_lo_within_2db": m4,
            "icmr_hi_within_2db": m5,
        },
    }
