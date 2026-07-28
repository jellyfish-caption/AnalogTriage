"""exp10 structural planner — function-level causal reasoning for the A_proxy silent zone.

定位(L10e 轨迹数据钉死的靶):A_proxy = "可偏置但功能错" = 最后一公里静默区。
此处 op-point 无 stuck 可报、连通 clean、53% 的 unrecovered 轨迹在此死亡;
raw 探针提示(L10f)有正信号但 HIGH_VARIATION 类仍 2/12。planner 是这一层的
reasoning 升级:吃实测(探针功能测量 + op-point 器件态),产出

  ① CAUSE   为什么功能失败(每句必须引用实测数)   —— 防幻觉:只许谈测到的量
  ② EDIT    最小定向结构修改(点名器件/节点)
  ③ PREDICTION 改后测量应变成什么(数值,可证伪)   —— harness 可验证,对不上即打回

与已死的 exp6 hook① 的本质区别:那是生成前凭空承诺(无 grounding、无校验);
这是对死亡现场实测做因果推理,且预测立即可被仿真检验。

planner 与主 LLM 分工:planner 只做诊断推理(不写代码),其输出拼进 retry prompt
喂主 LLM 重写。模型可用 EXP10_PLANNER_MODEL 覆盖(默认同主模型)。
"""
from __future__ import annotations

import os

_TASK_CACHE = {}


def _task_desc(task_id):
    if task_id in _TASK_CACHE:
        return _TASK_CACHE[task_id]
    desc = ""
    try:
        for line in open("problem_set.tsv"):
            t = line.rstrip("\n").split("\t")
            if t and t[0] == str(task_id):
                desc = t[2]
                break
    except Exception:
        pass
    _TASK_CACHE[task_id] = desc
    return desc


STATUS_BIASABLE = "even though it is biasable (a viable DC operating point exists)"
STATUS_UNBIASABLE = ("and a numerical solver sweeping ALL device values (widths, resistors, bias voltages) "
                     "could not bring the listed transistors into saturation -- the bias failure is structural")

PLANNER_PROMPT = """You are an analog circuit failure analyst. A candidate circuit for the task below FAILED the functional test, {status}. Analyze strictly from the measured facts; do not invent numbers.

## Task
{task}

## Candidate netlist
```
{netlist}
```

## Measured facts (ngspice simulation, ground truth)
{facts}

Respond in exactly three short sections:
1. CAUSE — the physical mechanism of the functional failure. Every claim must cite a measured number above.
2. EDIT — the minimal concrete structural change, naming devices and nodes explicitly (e.g. "reconnect M4's gate from Vbias to node N1").
3. PREDICTION — what the measurements above should become after the edit (numbers).
Under 200 words total. No code."""


def build_facts(probe_report: str | None, bias_report: str | None, extra: str | None = None) -> str:
    parts = []
    if probe_report:
        parts.append("Functional measurements:\n" + probe_report)
    if bias_report:
        parts.append("Operating-point states:\n" + bias_report)
    else:
        parts.append("Operating-point states: all transistors can reach saturation (no stuck device).")
    if extra:
        parts.append(extra)
    return "\n\n".join(parts)


def planner_analysis(netlist_path: str, task_id: int, probe_report: str | None,
                     bias_report: str | None = None, biasable: bool = True) -> str | None:
    """One offline-ish LLM call: measured facts -> CAUSE/EDIT/PREDICTION text. None on failure."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"),
                        base_url=os.getenv("OPENAI_BASE_URL") or None)
        model = os.getenv("EXP10_PLANNER_MODEL", "gpt-5.4-mini")
        prompt = PLANNER_PROMPT.format(
            status=STATUS_BIASABLE if biasable else STATUS_UNBIASABLE,
            task=_task_desc(task_id) or f"task {task_id}",
            netlist=open(netlist_path).read().strip(),
            facts=build_facts(probe_report, bias_report),
        )
        r = client.chat.completions.create(
            model=model, temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
        )
        text = (r.choices[0].message.content or "").strip()
        return text or None
    except Exception:
        return None


def build_retry_prompt(analysis: str, biasable: bool = True) -> str:
    lead = ("the current topology can be biased, but it fails the functional test."
            if biasable else
            "no parameter setting can bias the current topology -- this is a structural failure.")
    return (
        f"exp10 routing result: {lead} "
        "An automated analysis of the measured behavior:\n\n"
        f"{analysis}\n\n"
        "Apply the suggested structural edit (do not only retune resistor values, widths, or bias "
        "voltages), then rewrite the corrected complete code."
    )
