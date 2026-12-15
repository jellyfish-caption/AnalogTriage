# AnalogTriage

This anonymous repository contains the implementation of AnalogTriage. Its
release boundary follows the public AnalogCoder-Pro repository: runnable method
code, prompts, task definitions, checkers, benchmark adapters, and small
reference examples are included; historical model transcripts and bulk
experiment outputs are not.

## Contents

- `run.py`: the native AnalogCoder-Pro workflow with the AnalogTriage routing
  path enabled by `--analogtriage`.
- `experiments/`: routing, bounded numerical repair, topology-repair prompts,
  ProbGen probes, PhyChip adapters, and unit tests.
- `experiments/README.md`: a reviewer-facing map from implementation files to
  the method and reported boundary ablations.
- `problem_set.tsv`, `problem_check/`, and `sample_design/`: native task
  descriptions, checkers, and reference examples.
- `external/phy-chip-bench/v1/`: the pinned public PhyChip-v1 snapshot used by
  the transfer workflow.
- `README_REPRODUCE.md`: environment setup and fresh-run commands.

## Quick verification

Create the reference environment:

```bash
conda env create -f environment.yml
conda activate analogtriage-review
```

Then run the API-free release gate and unit tests:

```bash
python scripts/verify_release.py
python -m pytest -q
```

Tests requiring ngspice skip when the simulator is unavailable. A complete
provider rerun requires an API credential and incurs external cost; see
`README_REPRODUCE.md`.

## Credentials and generated outputs

No credential is included. Set `OPENAI_API_KEY` and, if needed,
`OPENAI_BASE_URL` in the process environment. The release has no command-line
API-key option. Do not commit a `.env` file. New candidates, simulator traces,
and run summaries are written under `runs/`, which is ignored by Git.

## Release scope

The repository retains only the final method, the boundary ablations reported
in the paper, and validation builders. Early `exp3`, `exp4`, and `exp6`
branches and cohort-specific runners were removed because they are neither
part of the final method nor runnable without historical private outputs.

Some method files retain the prefix `exp10_`. This is a historical internal
tag, not an additional experiment. The mapping is documented in
`experiments/README.md`.

This review snapshot does not grant a redistribution license. A public release
license will be selected separately from the double-blind submission.


## Citation

The [extended paper (with technical appendix)](AnalogTriage.pdf) is available here. If you use AnalogTriage, please cite:

```bibtex
@inproceedings{li2027analogtriage,
  title     = {AnalogTriage: Repair-Routing Orchestration for Analog Circuit Generation with LLM Agents},
  author    = {Li, Yundeng and Zhao, Yuxin and Zhang, Zhiqin and Lin, Zhuoyi and Cao, Zhiguang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
