# Implementation map

This directory contains the method implementation and the small number of
boundary ablations reported in the paper. It does not contain exploratory
branches, model transcripts, scheduler logs, or scored result directories.

## Why some files are named `exp10_*`

`exp10` was the internal development tag under which the routing pipeline was
frozen. It does not denote a separate benchmark, task split, or method variant.
The filenames remain unchanged to preserve imports and the provenance of the
released implementation. Reviewer-facing commands use `--analogtriage`;
`--exp10_route` is only a compatibility alias.

## Native AnalogCoder-Pro path

| File | Role in AnalogTriage |
| --- | --- |
| `exp10_route.py` | Basic-task failure-state router and evidence assembly |
| `exp10_solve.py` | Bounded numerical search over widths, resistors, and biases |
| `exp10_prevalence.py` | Native checker replay and task-family mapping |
| `exp10_mirror_probe.py` | Current-mirror measurement helper |
| `exp10_structural_diag.py` | Auxiliary connectivity diagnosis |
| `exp10_route_complex.py` | Complex-task routing and retry payload |
| `exp10_complex.py` | Complex-task numerical search |
| `exp10_complex_facts.py` | Checker-derived transient facts for Complex tasks |

`run.py --analogtriage` is the entry point. The router first replays the
official checker. A candidate found by bounded numerical search is committed
only after an independent checker pass. Otherwise, the coding agent receives
task-family evidence for structural retry or topology repair.

## Reported boundary ablations

| File | Paper role |
| --- | --- |
| `exp10_planner.py` | Measured-fact planner evaluated on p17 |
| `exp10_raw_transient.py` | Raw-transient payload boundary |
| `exp10_structured_fusion.py` | Facts-plus-waveform structured diagnosis |

These files are retained because their outcomes are discussed in the paper.
They are not required for the default AnalogTriage path.

## ProbGen

| File or directory | Role |
| --- | --- |
| `phychip_v1_probe_toolbox.py` | Candidate-independent measurement API |
| `build_phychip_v1_probgen_validation.py` | Deterministic validation-only corpus builder |
| `phychip_v1_generate_probes.py` | Checker-to-probe compiler and agreement gate |
| `generated_probes/` | Canonical frozen probes used at runtime |
| `phychip_v1_probgen_scope.json` | Three-task validation scope and class gate |

Probe generation is offline. It is not invoked during a scored candidate run.
For every registered task, the validation corpus must contain at least three
official-checker PASS instances and three FAIL instances, with no ERROR
instances. The corpus is excluded from the scored round-0 population. See
`README_REPRODUCE.md` for the exact build and generation commands.

## PhyChip path

`phychip_v1_expanded_adapter.py` qualifies the public 17-task L2/L3 snapshot.
`phychip_v1_checker_aligned_round0.py` and
`phychip_v1_checker_aligned_transfer.py` are the reviewer-facing entry points
for the paper's three-task, 60-candidate paired study. They accept fresh
round-0 data and contain no historical cohort hash.

The unprefixed `phychip_v1_adapter.py`, `phychip_v1_round0.py`, and
`phychip_v1_transfer.py` provide shared implementation. The expanded round-0
and transfer modules provide the broader task-compatible implementation used
by the three-task wrappers. The device-level routing and ProbGen scope is
listed in `phychip_v1_probgen_scope.json`.

## Removed development branches

The anonymous artifact omits the early `exp3`, `exp4`, and `exp6` branches, the
minimal-scaffold control, the human-oracle upper bound, and the archived
cohort-specific registration packet. None is required by the final method.
The old campaign runner depended on private result directories and a fixed
source hash; it is replaced by the fresh three-task wrapper above.
