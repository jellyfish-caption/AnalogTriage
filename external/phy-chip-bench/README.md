---
license: cc-by-nc-sa-4.0
language:
- en
tags:
- analog-circuit-design
- spice
- ngspice
- verifiable-rewards
- rlvr
- evaluation
pretty_name: PhyChip Circuit-Design Benchmark
size_categories:
- n<1K
configs:
- config_name: v1
  data_files: v1/bench_v1.jsonl
- config_name: v2
  data_files: v2/bench_v2.jsonl
---

# PhyChip Circuit-Design Benchmark (v1 + v2)

A contamination-controlled benchmark for **natural-language-to-SPICE analog
circuit design**, graded by simulation rather than text match. Each problem is a
specification in plain English; a model must emit a SPICE netlist that, when run
through `ngspice`, reproduces the reference circuit's measured figures-of-merit
(FOMs) within tolerance.

This repo holds two independent, decontaminated test sets:

| Config | Problems | Levels (L1 / L2 / L3) | Role |
|---|---|---|---|
| `v1` | 40 | 23 / 12 / 5 | Primary held-out test set |
| `v2` | 46 | 28 / 13 / 5 | Fresh, independently generated companion |

> **Evaluation only.** These sets are quarantined from all training data. Do not
> fine-tune on them. Each row carries decontamination metadata (see below).

## Difficulty levels

- **L1 — compile-only.** The reference netlist must simulate cleanly in
  `ngspice`. Grading checks that the candidate produces a valid, simulable
  circuit of the correct device class.
- **L2 / L3 — spec-graded.** A per-circuit measurement harness extracts FOMs
  (gain, bandwidth, CMRR, ripple, vout, cutoff, hysteresis, …) from both the
  candidate and the reference through the **same** `ngspice` deck. A problem is
  passed iff every reference FOM is matched within **±30 %** (relative). L3 adds
  multi-corner / multi-spec structure on top of L2.

Grading against the *reference's measured FOMs* (not the prompt's stated
numbers) makes the test robust to a model that designs a valid alternative
topology, as long as it meets the same measured behavior.

## Schema

```json
{
  "id": "tier0-inv-amp-l2-v90",
  "tier": 0,
  "circuit_type": "inverting-amplifier",
  "level": 2,
  "input_ports": ["Vin"],
  "output_ports": ["Vout"],
  "prompt": "Design an inverting amplifier ... about -7.0 V/V ... 474 kHz ...",
  "reference_netlist": "* ...\n.end",
  "spec_check_python": "def measure(...): ...",
  "compile_only_ok": false,
  "_validation": {"sim": "...", "train_overlap": 0.04, "eval_overlap": 0.0}
}
```

`v1` rows additionally carry generation/verification provenance
(`verify_passed`, `attempts`, `gen_seconds`, …).

## Decontamination

Every prompt is checked with 8-gram overlap against (a) the full local training
corpus (≈87k rows across SFT / RLVR / GRPO pools) and (b) the other eval sets.
Rows are blocked at ≥0.40 overlap, on any exact prompt match, or if a reference
netlist appears verbatim in training.

- **v2 max prompt 8-gram overlap vs training: 0.125** (mean ≈0.004); none above
  the 0.40 block threshold.
- No exact prompt or verbatim-netlist matches in either set.

## v2 provenance and repair

v2 is the cleaned release of the second-generation set. An independent audit
found two defects in the raw 50-problem draft, both addressed here:

1. **Malformed numeric literals** (e.g. `9.1.4k`, `0.6.5u`, `1e-9.1`, `-{VDD}`)
   injected by a text-mutation step into 17 of the L2/L3 reference netlists,
   causing genuine prompt/reference drift. All 17 references were regenerated so
   that prompt targets and measured FOMs agree, and the validator now hard-fails
   any malformed literal.
2. **Degenerate gold references.** 4 problems whose reference circuit failed its
   own named function were dropped (a "unity buffer" measuring −291 dB; a
   differentiator with an undefined unity-gain frequency; a boost converter at
   0.13 % efficiency; a current-sense amp at 1.7 nV/V gain). Such a reference
   would unfairly fail a *correct* implementation, so it is not a valid grading
   target.

The remaining 46 problems each pass a four-gate pipeline: **schema →
simulate/gradeable (ngspice) → decontaminate → well-posedness** (the reference's
headline FOM must be finite and physically plausible). `v2/validation.json` and
`v2/wellposedness.json` record the per-row outcomes.

## Usage

```python
from datasets import load_dataset

v1 = load_dataset("NithinReddyG/phy-chip-bench", "v1", split="train")
v2 = load_dataset("NithinReddyG/phy-chip-bench", "v2", split="train")

row = v2[0]
print(row["prompt"])
# Run the candidate + row["reference_netlist"] through ngspice with
# row["spec_check_python"]; pass iff all reference FOMs match within ±30%.
```

## License

`CC-BY-NC-SA-4.0`. Research and educational use. The reference netlists and
measurement harnesses are programmatically generated from parametric templates
and validated with `ngspice`; no copyrighted or vendor-EULA content is included.
