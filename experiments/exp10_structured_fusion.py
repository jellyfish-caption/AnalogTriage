"""Structured waveform-plus-transient-facts prompt for Complex-B retries.

The deterministic router owns the checker-aligned measurements and the main retry
still receives those raw facts verbatim. The VLM must ground any structural
hypothesis in the same facts instead of replacing them with free-form description.
"""
from __future__ import annotations


def build_prompt(task: str, normal_vout: str, testbench: str,
                 raw_code: str, route_prompt: str) -> str:
    return f"""You are auditing a failed analog circuit using BOTH its waveform image and
checker-aligned numeric transient measurements. The numeric block below was produced by a
deterministic simulator tool and is authoritative. The image is supplementary evidence.

TASK
{task}

EXPECTED OUTPUT / TESTBENCH CONTEXT
{normal_vout}
{testbench}

AUTHORITATIVE TRANSIENT FACTS AND ROUTING RESULT
{route_prompt}

CANDIDATE CIRCUIT CODE
```python
{raw_code}
```

Return exactly these four short sections:

MEASURED FACTS CITED
- Copy every numeric/boolean oracle criterion from the authoritative block, preserving values,
  units, inequalities, and pass/fail direction. Do not invent measurements from the image.

WAVEFORM EVIDENCE
- State only qualitative image evidence that agrees or conflicts with those measured facts.

STRUCTURAL HYPOTHESIS AND EDIT
- Because exhaustive resistor-value search could not pass the checker, do not propose value-only
  retuning. Name the most likely structural cause, then specify a concrete edit using exact
  element and node names from the candidate code (what to add/remove/reconnect and where).

VERIFIABLE PREDICTION
- Predict which cited checker criterion should change after that edit and in which direction.

Keep the complete response under 280 words. Separate observation from inference. If the image
cannot distinguish two causes, say so and choose one edit that is directly testable.
"""