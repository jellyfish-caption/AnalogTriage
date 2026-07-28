"""Measured-fact planner used by the reported p17 boundary ablation.

The planner receives generated-probe measurements and device operating-point
facts. It returns a causal diagnosis, a concrete edit, and a falsifiable
prediction for the coding agent. It does not generate circuit code.

The historical ``exp10`` filename is retained for import compatibility.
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
