from experiments import exp10_ac_toolbox as A


def probe(sp_path: str) -> dict:
    """
    Re-implements the benchmark checker's decision logic using only
    A.measure_amplifier(sp_path), and returns graded margins plus a factual report.
    """
    try:
        measured = A.measure_amplifier(sp_path)
    except A.MeasurementError as e:
        return {
            "verdict": "ERROR",
            "report": {
                "error": "MeasurementError",
                "message": str(e),
            },
            "margins": {},
        }

    currents = measured.get("currents", {})
    id_min = measured.get("id_min", None)
    gain = measured.get("gain", None)
    frequency_hz = measured.get("frequency_hz", None)
    ac_magnitude = measured.get("ac_magnitude", None)
    output_node = measured.get("output_node", None)
    vin_source = measured.get("vin_source", None)

    # Checker thresholds
    id_threshold = 1e-5
    gain_threshold = 1e-5

    # Reproduce checker decision exactly:
    # 1) all MOSFET drain currents must be >= 1e-5
    # 2) gain must be > 1e-5
    id_pass = (id_min is not None) and (id_min >= id_threshold)
    gain_pass = (gain is not None) and (gain > gain_threshold)

    verdict = "PASS" if (id_pass and gain_pass) else "FAIL"

    margins = {
        "currents": currents,
        "id_min": id_min,
        "gain": gain,
        "frequency_hz": frequency_hz,
        "ac_magnitude": ac_magnitude,
        "output_node": output_node,
        "vin_source": vin_source,
        "thresholds": {
            "id_min_ge": id_threshold,
            "gain_gt": gain_threshold,
        },
        "continuous_margins": {
            # Positive means passing, zero/negative means failing.
            "id_min_margin": None if id_min is None else (id_min - id_threshold),
            "gain_margin": None if gain is None else (gain - gain_threshold),
        },
    }

    report = {
        "id_check": {
            "pass": id_pass,
            "id_min": id_min,
            "threshold": id_threshold,
            "comparison": "id_min >= 1e-5",
        },
        "gain_check": {
            "pass": gain_pass,
            "gain": gain,
            "threshold": gain_threshold,
            "comparison": "gain > 1e-5",
        },
        "factual": {
            "frequency_hz": frequency_hz,
            "output_node": output_node,
            "vin_source": vin_source,
            "ac_magnitude": ac_magnitude,
        },
    }

    return {
        "verdict": verdict,
        "report": report,
        "margins": margins,
    }
