from experiments import exp10_ac_toolbox as A


def probe(sp_path: str) -> dict:
    try:
        measured = A.measure_opamp(sp_path)
    except A.MeasurementError as e:
        return {
            "verdict": "ERROR",
            "report": f"Measurement could not be completed: {e}",
            "margins": {},
        }

    currents = measured["currents"]
    id_min = measured["id_min"]
    cm_gain = measured["cm_gain"]
    dm_gain = measured["dm_gain"]
    gain_separation = measured["gain_separation"]

    # Checker thresholds / logic
    id_threshold = 1e-5
    gain_sep_threshold = 1e-5
    required_dm_gain = 1e-5

    # Reproduce checker decision exactly
    id_ok = id_min >= id_threshold
    gain_order_ok = cm_gain < (dm_gain - gain_sep_threshold)
    dm_ok = dm_gain > required_dm_gain

    if id_ok and gain_order_ok and dm_ok:
        verdict = "PASS"
        failed = []
    else:
        verdict = "FAIL"
        failed = []
        if not id_ok:
            failed.append("operating-point current check failed: at least one MOSFET drain current is < 1e-5 A")
        if not gain_order_ok:
            failed.append("common-mode gain is not smaller than differential-mode gain by at least 1e-5")
        if not dm_ok:
            failed.append("differential-mode gain is smaller than or equal to 1e-5")

    report_parts = [
        f"Measured drain currents (A): {currents}",
        f"Minimum drain current (A): {id_min}",
        f"Common-mode gain at 100 Hz: {cm_gain}",
        f"Differential-mode gain at 100 Hz: {dm_gain}",
    ]
    if verdict == "PASS":
        report_parts.append("All checker criteria satisfied.")
    else:
        report_parts.append("Failed criteria: " + "; ".join(failed))

    margins = {
        "currents_A": currents,
        "id_min_A": id_min,
        "cm_gain": cm_gain,
        "dm_gain": dm_gain,
        "gain_separation": gain_separation,
        "id_margin_A": id_min - id_threshold,
        "gain_order_margin": (dm_gain - gain_sep_threshold) - cm_gain,
        "dm_gain_margin": dm_gain - required_dm_gain,
    }

    return {
        "verdict": verdict,
        "report": " ".join(report_parts),
        "margins": margins,
    }
