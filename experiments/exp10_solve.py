"""exp10 求解器 / prevalence 分流器(op-point 版,raw ngspice 在环)。

给失败电路的 netlist(.sp):冻拓扑、抽可调参数(R 值 / MOSFET W / 偏置源 V),
差分进化搜"所有管同时在正确区(饱和)"的解。
  - 找到(penalty≈0) → A(参数瓶颈,结构可救,模型没找到值)。
  - 搜不到 → B(在[界,预算]内无可行解 → 结构性,需改拓扑/加元件)。

忠实原则:除 R/W/V 三类可调量外,所有行(I 源、C、.model、bulk 连接…)逐字保留 → Tier-1 不失真。
NMOS/PMOS 按 .model 类型 + vto 分别判区。
注意:op-point 代理判据;真 A 须另过 Tier-2(check_function)。
"""
import os, re, sys, subprocess, tempfile
# 注意:numpy/scipy 仅 solve() 需要,延迟到函数内导入,
# 好让 parse_sp 等纯解析函数(如 exp10_structural_diag)在无 scipy 环境也能用。

def _res_val(tok):
    m = re.match(r"([\d.eE+-]+)(meg|k|m|g|t)?", tok.lower())
    mult = {"k":1e3,"meg":1e6,"m":1e-3,"g":1e9,"t":1e12,None:1.0}
    return float(m.group(1))*mult.get(m.group(2),1.0) if m else 1e3

def parse_sp(path):
    raw_text = open(path).read()   # H3: 保留原文,供 run_raw 重建忠实 deck(AC/器件内部量)
    models, mos, res, vsrc, verbatim = {}, [], [], {}, []
    vdd = 5.0
    for raw in raw_text.splitlines(True):
        l = raw.rstrip("\n")
        if not l.strip(): continue
        t = l.split(); c = l[0].lower()
        if l.lower().startswith(".model"):
            name = t[1]; typ = "pmos" if "pmos" in l.lower() else "nmos"
            vto = re.search(r"vto\s*=\s*([-\d.eE+]+)", l.lower())
            models[name] = {"type": typ, "vth": abs(float(vto.group(1))) if vto else 0.5}
            verbatim.append(l)
        elif c == "m" and len(t) >= 6:
            w = re.search(r"w\s*=\s*([\d.eE+-]+)", l); ll = re.search(r"l\s*=\s*([\d.eE+-]+)", l)
            mos.append({"name": t[0], "d": t[1], "g": t[2], "s": t[3], "b": t[4], "model": t[5],
                        "w": float(w.group(1)) if w else 50e-6, "l": float(ll.group(1)) if ll else 1e-6})
        elif c == "r" and len(t) >= 4:
            res.append({"name": t[0], "n1": t[1], "n2": t[2], "val": _res_val(t[3])})
        elif c == "v" and len(t) >= 4:
            try: v = float(t[3])
            except: v = 0.0
            vsrc[t[0]] = {"np": t[1], "nm": t[2], "val": v}
            if t[0].lower() == "vdd": vdd = v
        else:
            verbatim.append(l)   # I 源 / C / 其它 → 逐字保留
    return {"models": models, "mos": mos, "res": res, "vsrc": vsrc, "verbatim": verbatim, "vdd": vdd,
            "raw_text": raw_text}

def build_netlist(ckt, params):
    out = ["* exp10 solve"]
    for n, v in ckt["vsrc"].items():
        out.append(f"{n} {v['np']} {v['nm']} {params.get('V:'+n, v['val'])}")
    for m in ckt["mos"]:
        w = params.get("W:"+m["name"], m["w"])
        out.append(f"{m['name']} {m['d']} {m['g']} {m['s']} {m['b']} {m['model']} l={m['l']:.3e} w={w:.4e}")
    for r in ckt["res"]:
        out.append(f"{r['name']} {r['n1']} {r['n2']} {params.get('R:'+r['name'], r['val']):.4e}")
    out += ckt["verbatim"]
    out += [".control", "op", "print all", ".endc", ".end"]
    return "\n".join(out)

def run_op(ckt, params):
    txt = build_netlist(ckt, params)
    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as f:
        f.write(txt); p = f.name
    try:
        r = subprocess.run(["ngspice", "-b", p], capture_output=True, text=True, timeout=20)
        volt = {"0": 0.0, "gnd": 0.0}
        for line in r.stdout.split("\n"):
            mm = re.match(r"\s*([\w#.:]+)\s*=\s*([-\d.eE+]+)\s*$", line)
            if mm:
                try: volt[mm.group(1).lower()] = float(mm.group(2))
                except: pass
        return volt
    except subprocess.TimeoutExpired:
        return None
    finally:
        os.unlink(p)

def run_raw(netlist_text, timeout=20):
    """通用原语: 跑一个完整 ngspice deck(batch),返回 stdout 文本;失败返回 None。
    供生成探针自行构造任意分析(ac/tran/dc)用——测量 API 由此覆盖 oracle 的全部分析类型。"""
    import subprocess, tempfile, os as _os
    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as f:
        f.write(netlist_text); p = f.name
    try:
        r = subprocess.run(["ngspice", "-b", p], capture_output=True, text=True, timeout=timeout)
        return r.stdout
    except Exception:
        return None
    finally:
        _os.unlink(p)


def region_penalty(ckt, volt):
    """每管离饱和多远(>=0;0=饱和)。NMOS/PMOS 分别判。"""
    if not volt: return 1e6
    pen = 0.0
    for m in ckt["mos"]:
        mt = ckt["models"].get(m["model"], {"type": "nmos", "vth": 0.5})
        try:
            vg, vs, vd = volt[m["g"].lower()], volt[m["s"].lower()], volt[m["d"].lower()]
        except KeyError:
            return 1e6
        vth = mt["vth"]
        if mt["type"] == "nmos":
            vgs, vds = vg - vs, vd - vs
        else:  # pmos: 反号
            vgs, vds = vs - vg, vs - vd
        ov = vgs - vth
        if ov <= 0:                 # cutoff
            pen += (vth - vgs) + 0.5
        elif vds < ov:              # triode
            pen += (ov - vds) + 0.05
    return pen

class _RegionObjective:
    """Top-level, picklable objective for differential_evolution(workers=...).

    A lambda closure can't be pickled across worker processes, so the decode state
    (names/islog/tie) lives here instead. Each __call__ runs one ngspice op-point.
    """
    def __init__(self, ckt, names, islog, tie):
        self.ckt, self.names, self.islog, self.tie = ckt, names, islog, tie

    def decode(self, x):
        d = {self.names[i]: (10 ** x[i] if self.islog[i] else x[i]) for i in range(len(x))}
        if "V:_CM" in d:                       # 共模电压同时灌给所有 tie 输入
            for n in self.tie:
                d["V:" + n] = d["V:_CM"]
        return d

    def __call__(self, x):
        return region_penalty(self.ckt, run_op(self.ckt, self.decode(x)))


def device_regions(ckt, volt):
    """每个 MOS 在给定 op-point 下的工作区 + 电学量。用于 B 判定后定位"哪个管卡住"。
    region ∈ {sat, triode, cutoff, node-missing}。"""
    out = []
    for m in ckt["mos"]:
        mt = ckt["models"].get(m["model"], {"type": "nmos", "vth": 0.5})
        rec = {"name": m["name"], "type": mt["type"], "g": m["g"], "s": m["s"], "d": m["d"]}
        try:
            vg, vs, vd = volt[m["g"].lower()], volt[m["s"].lower()], volt[m["d"].lower()]
        except (KeyError, TypeError):
            rec["region"] = "node-missing"; out.append(rec); continue
        vth = mt["vth"]
        if mt["type"] == "nmos":
            vgs, vds = vg - vs, vd - vs
        else:
            vgs, vds = vs - vg, vs - vd
        ov = vgs - vth
        rec.update(vgs=vgs, vds=vds, vth=vth, ov=ov)
        rec["region"] = "sat" if (ov > 0 and vds >= ov) else ("cutoff" if ov <= 0 else "triode")
        out.append(rec)
    return out


def solve(sp_path, budget=400, seed=0, workers=1):
    import numpy as np
    from scipy.optimize import differential_evolution
    ckt = parse_sp(sp_path)
    vs = {n.lower(): n for n in ckt["vsrc"]}
    # opamp 输入须共模:Vinp/Vinn 绑成一个 knob,别让 solver 造假差分
    tie = [vs[n] for n in ("vinp", "vinn", "vin") if n in vs and n != "vdd"]
    free_v = [n for n in ckt["vsrc"] if n.lower() != "vdd" and n not in tie]
    knobs = ([("R:"+r["name"], 1e2, 1e7, True) for r in ckt["res"]] +
             [("W:"+m["name"], 1e-6, 5e-3, True) for m in ckt["mos"]] +
             [("V:"+n, 0.0, ckt["vdd"], False) for n in free_v] +
             ([("V:_CM", 0.0, ckt["vdd"], False)] if tie else []))
    if not knobs: return ckt, [], {}, region_penalty(ckt, run_op(ckt, {}))
    names = [k[0] for k in knobs]
    bounds = [(np.log10(k[1]), np.log10(k[2])) if k[3] else (k[1], k[2]) for k in knobs]
    islog = [k[3] for k in knobs]
    obj = _RegionObjective(ckt, names, islog, tie)
    # workers!=1 需要 updating='deferred'(每代评估完再更新);单 op-point ~169ms,
    # 并行到多核可把一次 A/B 判定从 ~21s 降到几秒。deferred 会略改收敛路径,
    # 但 A/B 判据(penalty 阈值 1e-3)对此鲁棒(已在 8 真失败 + A 例上核对标签不翻)。
    updating = "deferred" if workers != 1 else "immediate"
    res = differential_evolution(obj, bounds, maxiter=max(5, budget//(len(bounds)*5+1)),
                                 popsize=14, seed=seed, tol=1e-7, polish=False, init="sobol",
                                 workers=workers, updating=updating)
    return ckt, names, obj.decode(res.x), res.fun

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python experiments/exp10_solve.py CANDIDATE.sp")
    sp = sys.argv[1]
    ckt = parse_sp(sp)
    tcount = {t: sum(1 for m in ckt["mos"] if ckt["models"].get(m["model"],{}).get("type")==t) for t in ("nmos","pmos")}
    print(f"# {sp}")
    print(f"# 器件 {len(ckt['mos'])} (NMOS {tcount['nmos']}/PMOS {tcount['pmos']})  R {len(ckt['res'])}  V {list(ckt['vsrc'])}  其它行 {len(ckt['verbatim'])}")
    v0 = run_op(ckt, {})
    print(f"# 原始 penalty = {region_penalty(ckt, v0):.3f}  节点: " +
          ", ".join(f"{k}={x:.2f}" for k,x in (v0 or {}).items() if k not in ('0','gnd') and '#' not in k))
