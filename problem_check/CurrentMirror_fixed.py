"""Fixed CurrentMirror checker for audited offline re-evaluation.

Changes vs. the original CurrentMirror.py (2026-06-30):
1. Prefer the resistor attached to the output node/supply rail instead of blindly
   sweeping the first resistor in the circuit. This avoids testing helper/bias resistors.
2. Make the load-current check direction-invariant by using abs(Vdrop/R), so current
   sign convention does not create false negatives.
3. In the final Iref-replication check, use the actual 500-ohm load value consistently
   for both simulation and current computation. The original code set 500 ohms but still
   divided by the stale loop variable from the previous sweep iteration.
"""

load_resistances = [100, 300, 500, 750, 1000]
currents = []

import PySpice.Spice.BasicElement
import sys

resistors = [e for e in circuit.elements if isinstance(e, PySpice.Spice.BasicElement.Resistor)]
if not resistors:
    print("No resistor found for CurrentMirror evaluation.")
    sys.exit(2)


def _norm_nodes(resistor):
    return [str(n).lower() for n in resistor.nodes]


def _pick_load_resistor():
    # Audit fix: prefer the resistor connected to the declared output node and a rail,
    # instead of the first resistor, which is often a helper/bias element in larger LLM circuits.
    output_candidates = {"vout", "iout", "out", "output"}
    exact = []
    loose = []
    for resistor in resistors:
        nodes = _norm_nodes(resistor)
        if any(node in output_candidates for node in nodes):
            loose.append(resistor)
            if "vdd" in nodes or "0" in nodes or "gnd" in nodes:
                exact.append(resistor)
    if exact:
        return exact[0]
    if loose:
        return loose[0]
    return resistors[0]


def _node_voltage(analysis, node):
    # ground-safe lookup (2026-07-10): PySpice analysis has no entry for the ground node;
    # analysis['0'] raises IndexError, which silently turned "pass" into "fail" for any
    # circuit whose load resistor has a grounded terminal (e.g. "Rload Iout 0").
    s = str(node).lower()
    if s in ("0", "gnd"):
        return 0.0
    return float(analysis[s][0])


def _resistor_current_abs(analysis, resistor, resistance):
    node1, node2 = resistor.nodes
    return abs(_node_voltage(analysis, node1) - _node_voltage(analysis, node2)) / resistance


resistor = _pick_load_resistor()

for r_load in load_resistances:
    resistor.resistance = r_load
    analysis = simulator.operating_point()
    current = _resistor_current_abs(analysis, resistor, r_load)
    currents.append(current)

for r_load, current in zip(load_resistances, currents):
    print(f"Load: {r_load}, Current: {current}")

tolerance = 1e-6
current_variations = [abs(currents[i + 1] - currents[i]) for i in range(4)]

if min(current_variations) >= tolerance or min(currents) <= 1e-5:
    print("The circuit does not function correctly as a current source.")
    sys.exit(2)

iin_name = None
for element in circuit.elements:
    if "ref" in element.name.lower():
        iin_name = element.name
        break

if iin_name is None:
    print("The circuit functions correctly as a current source within the given tolerance.")
    sys.exit(0)

circuit.element(iin_name).dc_value = "0.00155"
simulator = circuit.simulator()

# Audit fix: keep the load value and current computation consistent at 500 ohms.
resistor.resistance = 500
analysis = simulator.operating_point()
current = _resistor_current_abs(analysis, resistor, 500)

if abs(current - currents[2]) < tolerance:
    print("The circuit does not as a current source because it cannot replicate the Iref current.")
    sys.exit(2)

print("The circuit functions correctly as a current source within the given tolerance.")
sys.exit(0)
