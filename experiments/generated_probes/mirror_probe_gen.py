import copy
import re
from experiments import exp10_solve as S


def probe(sp_path: str) -> dict:
    ckt = S.parse_sp(sp_path)
    tol = 1e-6
    load_resistances = [100, 300, 500, 750, 1000]

    def _lower(x):
        return str(x).lower()

    def _node_voltage(volt, node):
        s = _lower(node)
        if s in ("0", "gnd"):
            return 0.0
        return float(volt[s])

    def _pick_load_resistor():
        output_candidates = {"vout", "iout", "out", "output"}
        exact = []
        loose = []
        for r in ckt.get("res", []):
            nodes = [_lower(r["n1"]), _lower(r["n2"])]
            if any(n in output_candidates for n in nodes):
                loose.append(r)
                if "vdd" in nodes or "0" in nodes or "gnd" in nodes:
                    exact.append(r)
        if exact:
            return exact[0]
        if loose:
            return loose[0]
        return ckt["res"][0] if ckt.get("res") else None

    def _resistor_current_abs(volt, resistor, resistance):
        v1 = _node_voltage(volt, resistor["n1"])
        v2 = _node_voltage(volt, resistor["n2"])
        return abs(v1 - v2) / resistance

    if not ckt.get("res"):
        return {
            "pass": False,
            "report": "No resistor found for CurrentMirror evaluation.",
            "margins": {"error": "no resistor"},
        }

    resistor = _pick_load_resistor()
    if resistor is None:
        return {
            "pass": False,
            "report": "No resistor found for CurrentMirror evaluation.",
            "margins": {"error": "no resistor"},
        }

    currents = []
    for r_load in load_resistances:
        params = {"R:" + resistor["name"]: r_load}
        volt = S.run_op(ckt, params)
        if volt is None:
            return {
                "pass": False,
                "report": f"Operating point simulation failed while testing load {r_load} ohm.",
                "margins": {"simulation_failure_at_ohms": r_load},
            }
        currents.append(_resistor_current_abs(volt, resistor, r_load))

    current_variations = [abs(currents[i + 1] - currents[i]) for i in range(4)]
    min_variation = min(current_variations)
    min_current = min(currents)

    current_source_pass = not (min_variation >= tol or min_current <= 1e-5)

    iin_name = None
    for element in ckt.get("verbatim", []):
        m = re.match(r"\s*I(\S+)", element)
        if m:
            name = m.group(1).split()[0]
            if "ref" in name.lower():
                iin_name = "I" + name
                break

    if not current_source_pass:
        report = (
            f"Load currents were {currents[0]:.6g}, {currents[1]:.6g}, {currents[2]:.6g}, "
            f"{currents[3]:.6g}, {currents[4]:.6g} A; min adjacent variation = "
            f"{min_variation:.6g} A (threshold < {tol:.1e} A required) and min current = "
            f"{min_current:.6g} A (must be > 1.0e-5 A)."
        )
        return {
            "pass": False,
            "report": report,
            "margins": {
                "currents_a": currents,
                "adjacent_variations_a": current_variations,
                "min_adjacent_variation_a": min_variation,
                "min_current_a": min_current,
                "variation_passes": min_variation < tol,
                "current_passes": min_current > 1e-5,
            },
        }

    if iin_name is None:
        report = (
            f"Load currents were {currents[0]:.6g}, {currents[1]:.6g}, {currents[2]:.6g}, "
            f"{currents[3]:.6g}, {currents[4]:.6g} A and met the current-source variation test; "
            f"no Iref source was found, so the checker would pass."
        )
        return {
            "pass": True,
            "report": report,
            "margins": {
                "currents_a": currents,
                "adjacent_variations_a": current_variations,
                "min_adjacent_variation_a": min_variation,
                "min_current_a": min_current,
                "replication_test_skipped": True,
            },
        }

    ckt2 = copy.deepcopy(ckt)
    found = False
    for line in ckt2.get("verbatim", []):
        if line.strip().startswith(iin_name):
            toks = line.split()
            if len(toks) >= 4:
                toks[-1] = "0.00155"
                idx = ckt2["verbatim"].index(line)
                ckt2["verbatim"][idx] = " ".join(toks)
                found = True
            break

    if not found:
        report = (
            f"Load currents were {currents[0]:.6g}, {currents[1]:.6g}, {currents[2]:.6g}, "
            f"{currents[3]:.6g}, {currents[4]:.6g} A and met the current-source variation test; "
            f"could not edit Iref source for replication check."
        )
        return {
            "pass": False,
            "report": report,
            "margins": {
                "currents_a": currents,
                "adjacent_variations_a": current_variations,
                "min_adjacent_variation_a": min_variation,
                "min_current_a": min_current,
                "error": "could not edit Iref source",
            },
        }

    volt2 = S.run_op(ckt2, {"R:" + resistor["name"]: 500})
    if volt2 is None:
        return {
            "pass": False,
            "report": "Operating point simulation failed during Iref replication check at 500 ohm load.",
            "margins": {"simulation_failure_at_ohms": 500},
        }

    current_500 = _resistor_current_abs(volt2, resistor, 500)
    replication_delta = abs(current_500 - currents[2])

    passed = replication_delta >= tol
    if passed:
        report = (
            f"Load currents were {currents[0]:.6g}, {currents[1]:.6g}, {currents[2]:.6g}, "
            f"{currents[3]:.6g}, {currents[4]:.6g} A; adjacent variation min = "
            f"{min_variation:.6g} A (> {tol:.1e} A required), min current = "
            f"{min_current:.6g} A (> 1.0e-5 A required), and Iref replication delta at 500 ohm = "
            f"{replication_delta:.6g} A (must be >= {tol:.1e} A to pass)."
        )
    else:
        report = (
            f"Load currents were {currents[0]:.6g}, {currents[1]:.6g}, {currents[2]:.6g}, "
            f"{currents[3]:.6g}, {currents[4]:.6g} A; adjacent variation min = "
            f"{min_variation:.6g} A (> {tol:.1e} A required), min current = "
            f"{min_current:.6g} A (> 1.0e-5 A required), but Iref replication at 500 ohm matched "
            f"within {replication_delta:.6g} A (< {tol:.1e} A), so the checker would fail."
        )

    return {
        "pass": passed,
        "report": report,
        "margins": {
            "currents_a": currents,
            "adjacent_variations_a": current_variations,
            "min_adjacent_variation_a": min_variation,
            "min_current_a": min_current,
            "replication_current_500_a": current_500,
            "replication_reference_current_500_a": currents[2],
            "replication_delta_a": replication_delta,
            "variation_threshold_a": tol,
            "min_current_threshold_a": 1e-5,
            "replication_threshold_a": tol,
        },
    }
