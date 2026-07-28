"""exp10 prevalence: 对失败电路做 A/B 分类，并补齐 Tier-2 真功能验证。

A 判据：Tier-1(op-point penalty≈0) + Tier-2(对应 task 的 problem_check 通过)
B 判据：Tier-1 在预算内找不到可行解

用法示例：
  python experiments/exp10_prevalence.py "gpt-5.4-mini_retry_5/p2/*/p2_*_0_netlist.sp" 20
  python experiments/exp10_prevalence.py "gpt-5.4-mini_retry_5/p18/*/p18_*_0_netlist.sp" 20
"""
import glob
import os
import re
import subprocess
import sys
from collections import Counter

try:
    from experiments import exp10_solve as S
except ModuleNotFoundError:
    # 允许直接执行：python experiments/exp10_prevalence.py ...
    import exp10_solve as S

TASK_TO_CHECKER = {
    1: "Amplifier",
    2: "Amplifier",
    3: "Amplifier",
    4: "Amplifier",
    5: "Amplifier",
    6: "Inverter",
    7: "Inverter",
    8: "CurrentMirror",
    14: "Amplifier",
    15: "Amplifier",
    16: "Opamp",
    17: "CurrentMirror",
    18: "Opamp",
    20: "Opamp",
    21: "Opamp",
}


def _checker_name_for_task(task_id):
    checker = TASK_TO_CHECKER.get(task_id)
    # Audit hook (2026-06-30): allow offline prevalence re-evaluation to swap in a
    # fixed CurrentMirror oracle for p8/p17 without mutating the original baseline checker.
    if checker == "CurrentMirror":
        return os.getenv("EXP10_CURRENTMIRROR_CHECKER", checker)
    return checker

UNIT_MULT = {
    "t": 1e12,
    "g": 1e9,
    "meg": 1e6,
    "k": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
    "": 1.0,
}


def _to_float(token):
    s = token.strip().lower()
    # exp10 prevalence fix (2026-06-30):
    # Tier-2 重建时需要兼容 SPICE 字面量里的物理量后缀,例如 100uA / 5V / 10kOhm。
    # 之前只处理了 Ohm 和少量 V,会把 100uA 留成 "100ua" 进而触发 ValueError。
    # 这里统一先剥掉物理量后缀,只保留数量级前缀,避免把 p17 的有效样本误记为 err:ValueError。
    s = s.replace("ohm", "")
    s = re.sub(r"^([+-]?[\d.]+(?:e[+-]?\d+)?)(meg|[tgkmunpf]?)(a|v|f|h)$", r"\1\2", s)

    m = re.match(r"^([+-]?[\d.]+(?:e[+-]?\d+)?)(meg|[tgkmunpf]?)$", s)
    if not m:
        return float(s)
    return float(m.group(1)) * UNIT_MULT[m.group(2)]


def _node_expr(node):
    n = node.strip()
    if n.lower() in ("0", "gnd"):
        return "circuit.gnd"
    return repr(n)


def _model_to_py(line):
    t = line.split()
    if len(t) < 3:
        return None
    name = t[1]
    mtype = "pmos" if "pmos" in line.lower() else "nmos"
    inside = ""
    mm = re.search(r"\((.*)\)", line)
    if mm:
        inside = mm.group(1)

    kwargs = []
    for key, val in re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([+-]?[\d.]+(?:e[+-]?\d+)?)", inside):
        k = key.lower()
        # 保留字修复(2026-07-10): SPICE 参数名撞 Python 关键字(如 lambda=0.02)会让生成代码
        # SyntaxError → tier2 异常 → 误判 False。PySpice 约定用尾下划线(lambda_)。
        import keyword
        if keyword.iskeyword(k):
            k = k + "_"
        # level 在 PySpice 中可作为数值参数；其余也直接传递
        kwargs.append(f"{k}={val}")

    if kwargs:
        return f"circuit.model({name!r}, {mtype!r}, {', '.join(kwargs)})"
    return f"circuit.model({name!r}, {mtype!r})"


def emit_pyspice_from_solved_sp(ckt, sol, include_simulator=True):
    solved_sp = S.build_netlist(ckt, sol)
    raw_lines = solved_sp.splitlines()

    py = [
        "from PySpice.Spice.Netlist import Circuit",
        "from PySpice.Unit import *",
        "circuit = Circuit('solved')",
    ]

    for line in raw_lines:
        s = line.strip()
        if (not s) or s.startswith("*"):
            continue
        if s.lower().startswith(".control"):
            break

        c = s[0].lower()
        tok = s.split()

        if c == ".":
            if s.lower().startswith(".model"):
                mdl = _model_to_py(s)
                if mdl:
                    py.append(mdl)
            continue

        if c == "v" and len(tok) >= 4:
            name, np_node, nm_node, val = tok[0], tok[1], tok[2], tok[3]
            inst = name[1:] if len(name) > 1 else name
            fv = _to_float(val)
            if np_node.lower().startswith("vin") or nm_node.lower().startswith("vin"):
                py.append(
                    f"circuit.V({inst!r}, {_node_expr(np_node)}, {_node_expr(nm_node)}, \"dc {fv} ac 1n\")"
                )
            else:
                py.append(
                    f"circuit.V({inst!r}, {_node_expr(np_node)}, {_node_expr(nm_node)}, {fv})"
                )
            continue

        if c == "i" and len(tok) >= 4:
            name, np_node, nm_node, val = tok[0], tok[1], tok[2], tok[3]
            inst = name[1:] if len(name) > 1 else name
            fv = _to_float(val)
            py.append(f"circuit.I({inst!r}, {_node_expr(np_node)}, {_node_expr(nm_node)}, {fv})")
            continue

        if c == "r" and len(tok) >= 4:
            name, n1, n2, val = tok[0], tok[1], tok[2], tok[3]
            inst = name[1:] if len(name) > 1 else name
            fv = _to_float(val)
            py.append(f"circuit.R({inst!r}, {_node_expr(n1)}, {_node_expr(n2)}, {fv})")
            continue

        if c == "c" and len(tok) >= 4:
            name, n1, n2, val = tok[0], tok[1], tok[2], tok[3]
            inst = name[1:] if len(name) > 1 else name
            fv = _to_float(val)
            py.append(f"circuit.C({inst!r}, {_node_expr(n1)}, {_node_expr(n2)}, {fv})")
            continue

        if c == "m" and len(tok) >= 6:
            name, d, g, src, b, model = tok[:6]
            inst = name[1:] if len(name) > 1 else name
            lval = 1e-6
            wval = 50e-6
            for p in tok[6:]:
                if "=" not in p:
                    continue
                k, v = p.split("=", 1)
                if k.lower() == "l":
                    lval = _to_float(v)
                elif k.lower() == "w":
                    wval = _to_float(v)
            py.append(
                f"circuit.MOSFET({inst!r}, {_node_expr(d)}, {_node_expr(g)}, {_node_expr(src)}, {_node_expr(b)}, "
                f"model={model!r}, w={wval}, l={lval})"
            )
            continue

    if include_simulator:
        py.append("simulator = circuit.simulator()")
    return "\n".join(py)


def emit_tier2_from_solved_sp(ckt, sol, checker_name):
    # Keep a clean candidate emitter separate from the Tier-2 harness so exp10 can
    # optionally materialize a routed "Path-A success" artifact without re-asking the LLM.
    py = [emit_pyspice_from_solved_sp(ckt, sol), "import sys"]
    py.append(open(f"problem_check/{checker_name}.py", "r").read())
    return "\n".join(py)


def _task_id_from_path(sp_path):
    b = os.path.basename(sp_path)
    m = re.match(r"p(\d+)_", b)
    if m:
        return int(m.group(1))
    m2 = re.search(r"/p(\d+)/", sp_path)
    if m2:
        return int(m2.group(1))
    return None


def tier2(ckt, sol, task_id, case_tag="case"):
    checker = _checker_name_for_task(task_id)
    if checker is None:
        return None

    code = emit_tier2_from_solved_sp(ckt, sol, checker)
    keep = os.getenv("EXP10_KEEP_TIER2", "0") == "1"
    if keep:
        out_dir = "experiments/prevalence_logs/tier2_tmp"
        os.makedirs(out_dir, exist_ok=True)
        p = os.path.join(out_dir, f"p{task_id}_{case_tag}_tier2_check.py")
    else:
        p = f"experiments/_t2tmp_p{task_id}.py"
    with open(p, "w") as f:
        f.write(code)

    try:
        r = subprocess.run(
            [sys.executable, "-u", p],
            capture_output=True,
            text=True,
            timeout=90,
            env=os.environ.copy(),
        )
        # 判决口径(2026-07-13): 三态,别把崩溃洗成功能失败。
        # rc==0 真通过; rc==2 checker 主动判失败(sys.exit(2)); 其余(rc==1 崩溃/异常)= 未裁决。
        if r.returncode == 0:
            return True
        if r.returncode == 2:
            return False
        return None
    except Exception:
        return None  # 超时/崩溃 = oracle 未裁决,绝不等同功能失败
    finally:
        if (not keep) and os.path.exists(p):
            os.remove(p)


def classify(sp):
    task_id = _task_id_from_path(sp)
    ckt = S.parse_sp(sp)
    if not ckt["mos"]:
        return "noparse", None, task_id
    case_tag = os.path.splitext(os.path.basename(sp))[0]

    # Tier-0 (oracle-first, 2026-07-10): 判决只归真 oracle。先用【原始参数】直接过真 checker。
    # 动机: run.py 的 warning 门(op-point 启发式)会假杀功能正确的电路(I4 个例;
    # global p17 量化 ~25-35% 的 live 失败其实功能已对),对这类电路任何"改结构"建议
    # 都是破坏性的。命中即短路成功,且省掉整个 DE 搜索。
    has_checker = _checker_name_for_task(task_id) is not None

    t0 = tier2(ckt, {}, task_id, case_tag=case_tag + "_t0")
    if t0 is True:
        return "already_correct", {}, task_id
    # t0 False(真失败) / None(崩溃或无checker) → 继续求解

    _, _, sol, pen = S.solve(sp, budget=400, seed=0,
                             workers=int(os.getenv("EXP10_SOLVE_WORKERS", "-1")))

    # oracle 判决 best-effort 参数(不设 penalty 门):全饱和只是搜索梯度,不是成功判据——
    # 存在"不全饱和但功能通过"的电路(本次 p17 假杀 4 例即证),penalty>=1e-3 直接判 B
    # 会把它们误判成结构失败。
    t2 = tier2(ckt, sol, task_id, case_tag=case_tag)
    if t2 is True:
        return "A", sol, task_id
    if t2 is False:
        return ("A_proxy_only" if pen < 1e-3 else "B"), sol, task_id
    # t2 is None: oracle 未给判决。区分"无 checker"与"崩溃"(判决口径 bug 根源)。
    if not has_checker:
        # 该任务无对应 checker → 退回 op-point 代理口径(旧判据)
        return ("A_tier2_na" if pen < 1e-3 else "B"), sol, task_id
    # 有 checker 却崩溃(rc=1/超时): 绝不伪造功能失败判决。单独标注 oracle_crash,
    # 上游(exp10_route)对未知 label 不产 retry 提示 → 回落 baseline,不做破坏性改结构。
    return "oracle_crash", sol, task_id


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "gpt-5.4-mini_retry_5/p2/*/p2_*_0_netlist.sp"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    sps = sorted(glob.glob(pat))[:limit]

    c = Counter()
    print(f"# prevalence on {len(sps)} circuits ({pat})", flush=True)
    print("", flush=True)
    for sp in sps:
        try:
            cls, _sol, task_id = classify(sp)
        except Exception as e:
            cls, task_id = f"err:{type(e).__name__}", _task_id_from_path(sp)
        c[cls] += 1
        print(f"  {cls:<14} p{task_id if task_id is not None else '?':<2} {sp}", flush=True)

    print("", flush=True)
    print(f"# 汇总: {dict(c)}", flush=True)
    print(
        "# A(参数瓶颈,过真Tier-2)={}  B(无可行解/结构)={}  A_proxy_only(代理过,真Tier-2挂)={}  "
        "A_tier2_na(无对应checker)={}  oracle_crash(checker崩溃,未裁决)={}  noparse={}".format(
            c["A"], c["B"], c["A_proxy_only"], c["A_tier2_na"], c["oracle_crash"], c["noparse"]
        ),
        flush=True
    )


if __name__ == "__main__":
    main()
