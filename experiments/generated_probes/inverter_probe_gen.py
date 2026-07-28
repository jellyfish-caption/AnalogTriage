from experiments import exp10_ac_toolbox as A


def probe(sp_path: str) -> dict:
    """
    Re-implements the checker decision exactly using A.measure_inverter(sp_path).

    Returns a dict with:
      - verdict: "PASS", "FAIL", or "ERROR"
      - report: factual human-readable summary
      - margins: measured values, thresholds, and continuous margins for each criterion
    """
    try:
        measured = A.measure_inverter(sp_path)
    except A.MeasurementError as e:
        return {
            "verdict": "ERROR",
            "report": f"Deterministic measurement could not be completed: {e}",
            "margins": {},
        }

    vout2 = float(measured["vout_at_vin_high_v"])
    vout3 = float(measured["vout_at_vin_low_v"])

    thr_mid = 2.5
    thr_swing = 1.0

    cond_high = vout2 <= thr_mid
    cond_low = vout3 >= thr_mid
    cond_swing = (vout3 - vout2) >= thr_swing

    pass_check = cond_high and cond_low and cond_swing

    margins = {
        "measured": {
            "vout_at_vin_high_v": vout2,
            "vout_at_vin_low_v": vout3,
            "output_swing_v": float(measured["output_swing_v"]),
            "output_name": measured.get("output_name"),
            "vin_source_name": measured.get("vin_source_name"),
        },
        "thresholds": {
            "vout_at_vin_high_v_max": thr_mid,
            "vout_at_vin_low_v_min": thr_mid,
            "output_swing_v_min": thr_swing,
        },
        "margins": {
            # Positive or zero means the criterion is satisfied.
            "vout_at_vin_high_v_margin": thr_mid - vout2,   # checker: vout2 <= 2.5
            "vout_at_vin_low_v_margin": vout3 - thr_mid,    # checker: vout3 >= 2.5
            "output_swing_v_margin": (vout3 - vout2) - thr_swing,  # checker: vout3 - vout2 >= 1.0
        },
        "conditions": {
            "vout_at_vin_high_v_le_2p5": cond_high,
            "vout_at_vin_low_v_ge_2p5": cond_low,
            "output_swing_ge_1p0": cond_swing,
        },
    }

    if pass_check:
        verdict = "PASS"
        report = (
            "The circuit functions correctly.\n"
            f"When input is 5V, output is {vout2:.2f}V.\n"
            f"When input is 0V, output is {vout3:.2f}V.\n"
        )
    else:
        verdict = "FAIL"
        report = (
            "The circuit does not function correctly.\n"
            "It can not invert the input voltage.\n"
            f"When input is 5V, output is {vout2:.2f}V.\n"
            f"When input is 0V, output is {vout3:.2f}V.\n"
            "Please fix the wrong operating point.\n"
        )

    return {
        "verdict": verdict,
        "report": report,
        "margins": margins,
    }
