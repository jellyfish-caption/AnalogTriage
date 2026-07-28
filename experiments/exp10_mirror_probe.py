"""Functional probe for current-mirror A_proxy cases: WHY does the oracle reject them?
Measures (with the netlist's ORIGINAL params): output current at 5 loads, vs Iref, plus
a replication test (set Iref=1.55mA, does I_out track?). Classifies the failure pattern."""
import copy, re, sys
from experiments import exp10_solve as S

LOADS = [100, 300, 500, 750, 1000]

def _iref(ckt):
    for li, line in enumerate(ckt["verbatim"]):
        t = line.split()
        if t and t[0].lower().startswith("iref") and len(t) >= 4:
            m = re.match(r"([\d.eE+-]+)\s*([a-zA-Z]*)", t[3])
            mult = {"ua":1e-6,"u":1e-6,"ma":1e-3,"m":1e-3,"a":1.0,"":1.0}
            return float(m.group(1))*mult.get(m.group(2).lower(),1.0), li, t
    return None, None, None

def _load_res(ckt):
    for r in ckt["res"]:
        if "iout" in (r["n1"]+r["n2"]).lower() or "vout" in (r["n1"]+r["n2"]).lower():
            return r
    return ckt["res"][0] if ckt["res"] else None

def probe(sp):
    ckt = S.parse_sp(sp)
    iref, li, t = _iref(ckt)
    lr = _load_res(ckt)
    if iref is None or lr is None:
        return {"pattern": "NO_IREF_OR_LOAD"}
    cur = []
    for r in LOADS:
        volt = S.run_op(ckt, {"R:"+lr["name"]: float(r)})
        if not volt: cur.append(None); continue
        v1, v2 = volt.get(lr["n1"].lower()), volt.get(lr["n2"].lower())
        cur.append(None if v1 is None or v2 is None else (v1-v2)/r)
    if any(c is None for c in cur):
        return {"pattern": "SIM_FAIL", "currents": cur}
    acur = [abs(c) for c in cur]
    variations = [abs(acur[i+1]-acur[i]) for i in range(4)]
    # replication: Iref -> 1.55mA, R=500
    ck2 = copy.deepcopy(ckt)
    t2 = list(t); t2[3] = "0.00155"; ck2["verbatim"][li] = " ".join(t2)
    volt = S.run_op(ck2, {"R:"+lr["name"]: 500.0})
    irep = None
    if volt:
        v1, v2 = volt.get(lr["n1"].lower()), volt.get(lr["n2"].lower())
        if v1 is not None and v2 is not None: irep = abs(v1-v2)/500.0
    res = {"iref": iref, "currents": acur, "min_var": min(variations),
           "min_cur": min(acur), "ratio": (sum(acur)/5)/iref if iref else None, "i_rep": irep}
    # classify (checker: min_var<1e-6 AND min_cur>1e-5; replication |i-1.55m|<=0.25m)
    if res["min_cur"] < 1e-5: res["pattern"] = "ZERO_OUTPUT"
    elif res["min_var"] > 1e-6: res["pattern"] = "HIGH_VARIATION"
    # oracle-aligned (2026-07-10): the checker's replication test only requires the output to
    # CHANGE when Iref changes (>=1uA delta vs the 500-ohm reading); it does NOT require ~1.55mA.
    elif irep is not None and abs(irep - acur[2]) < 1e-6: res["pattern"] = "OUTPUT_BLIND(no response to Iref)"
    else: res["pattern"] = "PASSES_PROBE(false-kill?)"
    return res

if __name__ == "__main__":
    for sp in sys.argv[1:]:
        r = probe(sp)
        cur = ",".join(f"{c*1e6:.1f}" for c in r.get("currents", [])) if r.get("currents") and None not in r["currents"] else "-"
        print(f"{sp.split('global_')[1]:<42} {r['pattern']:<28} I(uA)@loads=[{cur}] "
              f"minvar={r.get('min_var',0):.2e} ratio={r.get('ratio',0) or 0:.2f} irep={1e3*(r.get('i_rep') or 0):.2f}mA")
