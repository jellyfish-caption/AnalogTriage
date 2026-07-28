# Pinned PhyChip-v1 snapshot

This directory contains only the public PhyChip-v1 JSONL file used by the
paper. It is a benchmark input, not an AnalogTriage result directory.

- Upstream dataset: `NithinReddyG/phy-chip-bench`
- Upstream revision: `91e086fb5d32a3dbecdbd4e8530dc4ec96d05ef7`
- Included file: `v1/bench_v1.jsonl`
- Included rows: 40
- Included L2/L3 rows: 17
- License: CC-BY-NC-SA-4.0

Each row contains a natural-language task, a reference SPICE netlist, and the
task-specific Python checker. AnalogTriage's expanded adapter evaluates all 17
L2/L3 rows for eligibility. The device-level checker-aligned and ProbGen paths
use the three strict transistor-level tasks registered in
`experiments/phychip_v1_probgen_scope.json`.

The upstream v2 files and upstream documentation are intentionally not copied
into this code-only snapshot.
