import re
import math
from experiments import phychip_v1_probe_toolbox as T

TASK_ID = "tier0-cs-stage-l2-v01"


def _grab(name: str, stdout: str):
    m = re.search(
        r'^\s*' + re.escape(name) + r'\s*=\s*([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)',
        stdout,
        re.M,
    )
    return float(m.group(1)) if m else None


def probe(candidate_path: str) -> dict:
    raw = T.measure(TASK_ID, candidate_path)

    if raw.get("status") != "ok":
        return {
            "verdict": "ERROR",
            "report": "toolbox/simulator execution failed",
            "margins": {},
        }

    stdout = raw.get("combined", "") or raw.get("stdout", "") or ""

    gdb_1k = _grab("gdb_1k", stdout)
    gdb_2meg = _grab("gdb_2meg", stdout)
    ivdd = _grab("ivdd_dc", stdout)
    v_init = _grab("vout_init", stdout)
    v_at450 = _grab("vout_at450", stdout)
    v_final = _grab("vout_final", stdout)

    if None in (gdb_1k, gdb_2meg, ivdd, v_init, v_at450, v_final):
        return {
            "verdict": "FAIL",
            "report": "missing one or more required measurements",
            "margins": {},
        }

    gain_vv = 10.0 ** (gdb_1k / 20.0)
    power_w = 5.0 * abs(ivdd)
    step_size = v_final - v_init
    error_at_250ns = abs(v_at450 - v_final)

    m_gain_low = gain_vv - 9.0
    m_gain_high = 11.0 - gain_vv
    m_flatness = 3.0 - (gdb_1k - gdb_2meg)
    m_power = 3.0e-3 - power_w
    m_step = abs(step_size) - 1e-6
    m_settle = 0.01 * abs(step_size) - error_at_250ns

    passed = (
        (9.0 <= gain_vv <= 11.0)
        and ((gdb_1k - gdb_2meg) <= 3.0)
        and (power_w <= 3.0e-3)
        and (abs(step_size) >= 1e-6)
        and (error_at_250ns <= 0.01 * abs(step_size))
    )

    verdict = "PASS" if passed else "FAIL"

    report = (
        f"gain={gain_vv:.4g} V/V, flatness={gdb_1k - gdb_2meg:.4g} dB, "
        f"power={power_w:.4g} W, step={step_size:.4g} V, "
        f"settling_error={error_at_250ns:.4g} V"
    )

    return {
        "verdict": verdict,
        "report": report,
        "margins": {
            "gain_low": m_gain_low,
            "gain_high": m_gain_high,
            "flatness": m_flatness,
            "power": m_power,
            "step": m_step,
            "settling": m_settle,
        },
    }
