"""exp6 —— 假设模型(Hypothesis-Partner / predict-verify 环),basic 任务版。

机制(对应 CODMAS 的 Articulator+Hypothesis Partner,移植到模拟工作点):
  ① HYPOTHESIS:下笔前让模型对每个 MOSFET 预测工作区(可证伪命题)。
  ② INSTRUMENT:op-point 仪器从 netlist+op.txt 实测每器件 Vgs/Vds/区(复用 baseline 已生成的产物)。
  ③ RECONCILE:预测 vs 实测并排,标出被推翻的假设 = 根因定位。
  ④ DKI:通用 MOSFET 偏置 playbook(领域知识,非任务定制),帮弱模型把"诊断"落成"修法"。
  ⑤ PLAN-ANCHOR:反馈里要求保留拓扑(plan),只允许偏置假设被实测推翻 → 防回声室。

接入(run.py work(),全部 flag 门控 + 惰性 import,--exp6 关时本文件不被 import,baseline 零影响):
  - 生成 prompt 末尾 += hypothesis_block()(仅 basic 任务)
  - warning(工作点)失败分支:把模板化 warning_message 换成 build_reconcile(...)
  - 成功判据/dc_sweep/check_netlist/check_function 全部沿用 baseline → 对比公平

Demo-0 验证(p2/mini,op-point 口径):单发 0/10;exp6+DKI+深 retry 7/10(详见 EXPERIMENT_LOG)。
功能成功率由 baseline 的 check_function 判(本文件不碰判据)。
"""
import os
import re

VTH = 0.5  # 与 run.py check_netlist 一致

HYPOTHESIS_BLOCK = """

## STEP 1 — DESIGN HYPOTHESIS (do this BEFORE writing any code)
You must first commit to a falsifiable prediction about the DC operating point of your
circuit, then write code consistent with it. Output a section EXACTLY in this format:

<HYPOTHESIS>
TOPLEVEL: <one sentence: the intended topology and expected DC behavior, e.g. each common-source
stage inverts and provides gain; every transistor stays in saturation at its DC bias point>
M1: REGION=saturation; REASON=<short physical reason, name the V_GS/V_DS condition you rely on>
M2: REGION=saturation; REASON=<...>
... (one line per MOSFET you will instantiate; use the SAME device names you use in code)
</HYPOTHESIS>

Rules:
- Every transistor meant to amplify MUST be predicted as `saturation` (state why its V_DS will
  exceed V_GS - V_TH, with V_TH = 0.5 V).
- Use device names M1, M2, ... and reuse those exact names in the code.

## STEP 2 — CODE
Then write the complete code as instructed above.
"""

DKI_PLAYBOOK = """
General MOSFET DC-biasing principles to apply (these are universal, not specific to this task):
- TRIODE means the drain collapsed too low (V_DS < V_GS - V_TH): the load is too strong or the
  device draws too much current. Raise the drain DC by reducing current (smaller W, larger L, or a
  weaker/larger load resistor) OR lower that device's gate DC.
- CUTOFF means V_GS < V_TH: the gate DC reference is too low. The node driving this gate is not at
  a high-enough DC level, or the source sits too high.
- A common-source stage's output DC is V_DD - I_D*R. This DC level is generally NOT the correct DC
  gate voltage for the next stage. Directly wiring one stage's drain to the next stage's gate
  (direct DC coupling) almost always mis-biases the downstream device. Do not keep retrying the
  same direct-coupling topology.
- To bias multi-device chains correctly, use one of: (a) an explicit inter-stage DC level-shift
  (a bias voltage source, or stacking the next device's source on the previous drain with its gate
  biased above it); (b) AC coupling (a series capacitor) between stages plus an INDEPENDENT gate
  bias (resistor divider or bias source) so each device's DC operating point is set on its own,
  decoupled from the previous stage's output DC; (c) current-source / active loads that set the
  output DC independently of the resistor drop.
- Choose the smallest change that lets ALL devices satisfy their intended region simultaneously,
  rather than only the device you just looked at.
"""

_PLAN_ANCHOR = (
    "Keep the TOPLEVEL plan (the topology/circuit you intended to build). Do NOT redesign from "
    "scratch and do NOT rewrite your plan to excuse this result. Identify exactly which device "
    "assumption was falsified (predicted region != measured region), explain the minimal physical "
    "cause, apply the smallest fix that moves the offending device(s) into the intended region, "
    "then output an updated <HYPOTHESIS> block and the complete corrected code."
)


def hypothesis_block():
    return HYPOTHESIS_BLOCK


def extract_hypothesis(answer):
    """抓 <HYPOTHESIS> 块,解析每行 'M..: REGION=...' -> {device: region}。"""
    m = re.search(r"<HYPOTHESIS>(.*?)</HYPOTHESIS>", answer, re.DOTALL | re.IGNORECASE)
    raw = m.group(1).strip() if m else ""
    pred = {}
    for line in raw.split("\n"):
        mm = re.match(r"\s*(M\w+)\s*:\s*REGION\s*=\s*(\w+)", line, re.IGNORECASE)
        if mm:
            pred[mm.group(1).upper()] = mm.group(2).lower()
    return pred


def _parse_op(op_path):
    v = {"0": 0.0, "gnd": 0.0}
    if not os.path.exists(op_path):
        return v
    for line in open(op_path):
        parts = line.split()
        if len(parts) >= 2:
            try:
                v[parts[0].lower()] = float(parts[1])
            except ValueError:
                pass
    return v


def _classify(mos_type, vgs, vds, vth=VTH):
    if mos_type == "NMOS":
        if vgs < vth:
            return "cutoff"
        return "saturation" if vds >= (vgs - vth) else "triode"
    vsg, vsd = -vgs, -vds
    if vsg < vth:
        return "cutoff"
    return "saturation" if vsd >= (vsg - vth) else "triode"


def measure_regions(netlist_path, volt):
    """解析 netlist 的 M 行 + op 电压,算每器件实测区。镜像 run.py check_netlist 的 Vgs/Vds 逻辑。"""
    devices = []
    if not netlist_path or not os.path.exists(netlist_path):
        return devices
    for line in open(netlist_path):
        s = line.strip()
        if not s or s.startswith(".") or s[0].upper() != "M":
            continue
        parts = s.split()
        if len(parts) < 6:
            continue
        name, drain, gate, source, bulk, model = parts[:6]
        mos_type = "NMOS" if "nmos" in model.lower() else "PMOS"
        try:
            vd, vg, vs = volt[drain.lower()], volt[gate.lower()], volt[source.lower()]
        except KeyError:
            continue
        vgs, vds = vg - vs, vd - vs
        devices.append({"name": name.upper(), "type": mos_type,
                        "region": _classify(mos_type, vgs, vds), "vgs": vgs, "vds": vds})
    return devices


def build_reconcile(answer, netlist_path, op_path, dki=True):
    """组装 predict-verify 反馈。无法解析(无假设/无器件)时返回 None,调用方回退到 baseline warning。"""
    pred = extract_hypothesis(answer)
    devices = measure_regions(netlist_path, _parse_op(op_path))
    if not devices:
        return None

    rows = ["  DEVICE  TYPE   PREDICTED      MEASURED       Vgs       Vds",
            "  " + "-" * 62]
    mism = []
    for d in devices:
        p = pred.get(d["name"], "(none)")
        flag = ""
        if p != "(none)" and p != d["region"]:
            flag = "  <-- MISMATCH"; mism.append((d["name"], p, d["region"]))
        elif d["region"] != "saturation":
            flag = "  <-- not in saturation"; mism.append((d["name"], p, d["region"]))
        rows.append(f"  {d['name']:<7} {d['type']:<5}  {p:<13} {d['region']:<13}  "
                    f"{d['vgs']:+7.3f}  {d['vds']:+7.3f}{flag}")
    table = "\n".join(rows)

    has_pred = bool(pred)

    if mism:
        if has_pred:
            verdict = "Falsified assumptions:\n" + "\n".join(
                f"  - {n}: you predicted '{p}', but it actually operates in '{m}'." for n, p, m in mism)
        else:
            verdict = "Devices not in their intended region:\n" + "\n".join(
                f"  - {n}: actually operates in '{m}' (an amplifying device should be in 'saturation')."
                for n, _p, m in mism)
    else:
        verdict = "(no per-device mismatch; the operating point check still flags an issue — re-examine node names / load.)"

    if has_pred:
        intro = ("According to a DC operating-point measurement of YOUR circuit, the hypothesis you "
                 "committed to does NOT hold. Your prediction vs. what was actually measured:\n")
        anchor = _PLAN_ANCHOR
    else:
        intro = ("According to a DC operating-point measurement of YOUR circuit, the operating point "
                 "check failed. Here is what was actually measured for each device:\n")
        anchor = (
            "Keep the circuit/topology you intended to build. Do NOT redesign from scratch. Identify "
            "exactly which device is in the wrong region, explain the minimal physical cause, apply the "
            "smallest fix that moves the offending device(s) into the intended region, then output the "
            "complete corrected code.")
    parts = [intro, table, "", verdict, "", anchor]
    if dki:
        parts += ["", DKI_PLAYBOOK]
    return "\n".join(parts)
