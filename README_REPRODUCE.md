# Reproduction Guide

## 1. Environment

The reference environment uses Python 3.10, PySpice 1.5, and ngspice 36:

```bash
conda env create -f environment.yml
conda activate analogtriage-review
```

`ngspice` must be available as an executable. Set `NGSPICE_BIN` if it is not
on `PATH`.

## 2. API-free checks

```bash
python scripts/verify_release.py
python -m pytest -q
```

The first command checks the release scope, benchmark snapshot, generated-probe
freeze markers, file hashes, and common credential or identity patterns. The
tests exercise routing, numerical-repair, probe, and adapter contracts without
calling a model provider. Simulator-dependent tests skip if ngspice is absent.

You can also inspect the 17 PhyChip L2/L3 tasks without an API call:

```bash
python experiments/phychip_v1_expanded_adapter.py --list
```

## 3. Fresh AnalogTriage runs

Provider runs incur external cost. Keep credentials outside the repository:

```bash
export OPENAI_API_KEY="<set in your shell>"
export OPENAI_BASE_URL="<optional compatible endpoint>"
export NGSPICE_BIN="$(command -v ngspice)"
```

PowerShell uses process-scoped variables:

```powershell
$env:OPENAI_API_KEY = "<set in your shell>"
$env:OPENAI_BASE_URL = "<optional compatible endpoint>"
$env:NGSPICE_BIN = (Get-Command ngspice).Source
```

### 3.1 Native AnalogCoder-Pro task

The following command runs one native task instance with AnalogTriage enabled:

```bash
python run.py \
  --model gpt-5.4-mini \
  --task_id 17 \
  --num_per_task 1 \
  --num_of_retry 3 \
  --analogtriage \
  --function_first \
  --use_fixed_checker \
  --output_suffix review_smoke
```

`--analogtriage` is the reviewer-facing switch. The legacy
`--exp10_route` spelling remains an equivalent compatibility alias. Native
outputs are written under `runs/native/`; keep the `--output_suffix` unique for
each run.

### 3.2 PhyChip transfer

First qualify the candidate-independent adapters and checkers:

```bash
python experiments/phychip_v1_expanded_adapter.py \
  --qualify \
  --dataset external/phy-chip-bench/v1/bench_v1.jsonl \
  --artifact-root runs/qualification \
  --ngspice "$NGSPICE_BIN"
```

Generate the paper's fresh three-task, 60-candidate round-0 population:

```bash
python experiments/phychip_v1_checker_aligned_round0.py \
  --dataset external/phy-chip-bench/v1/bench_v1.jsonl \
  --qualification runs/qualification/summary.json \
  --output-root runs/checker_aligned_round0 \
  --ngspice "$NGSPICE_BIN" \
  --model gpt-5.4-mini \
  --samples-per-task 20 \
  --temperature 1.0
```

Run AnalogTriage on those candidates:

```bash
python experiments/phychip_v1_checker_aligned_transfer.py \
  --arm routing_probe \
  --source runs/checker_aligned_round0/summary.json \
  --qualification runs/qualification/summary.json \
  --dataset external/phy-chip-bench/v1/bench_v1.jsonl \
  --output-root runs/analogtriage \
  --ngspice "$NGSPICE_BIN" \
  --model gpt-5.4-mini \
  --temperature 1.0 \
  --revisions 2 \
  --solver-budget 300 \
  --api-attempts 3
```

Use `--arm analogpro` and a separate output directory for the corresponding
control. Both arms consume the same round-0 summary. The fresh wrappers retain
the paper's three-task scope and 300-call search budget but do not bind a
historical cohort hash. Provider-side sampling seeds are unavailable, so a
fresh run is an independent replication rather than a bitwise replay.

## 4. Regenerating ProbGen probes

The repository already contains the frozen probes used by the runtime.
Regeneration is optional and incurs provider cost. It is a two-stage offline
procedure: first build an outcome-blind validation corpus, then compile the
checker into a probe and agreement-gate it on that corpus.

Inspect the deterministic validation registration without invoking ngspice:

```bash
python experiments/build_phychip_v1_probgen_validation.py --preflight
```

Build and label the validation-only circuits with the official checkers:

```bash
python experiments/build_phychip_v1_probgen_validation.py \
  --dataset external/phy-chip-bench/v1/bench_v1.jsonl \
  --output-root runs/probgen_validation \
  --ngspice "$NGSPICE_BIN"
```

For every registered task, the gate requires at least three `PASS` and three
`FAIL` instances and no `ERROR` instance. The builder creates all registered
reference, numeric-grid, single-knob, and qualification-mutation variants
before observing their labels; it does not select examples by outcome. These
circuits are validation-only and excluded from the scored round-0 population.

Compile and freeze fresh probes in a new output directory:

```bash
python experiments/phychip_v1_generate_probes.py \
  --validation-summary runs/probgen_validation/summary.json \
  --dataset external/phy-chip-bench/v1/bench_v1.jsonl \
  --output-root runs/generated_probes \
  --model gpt-5.4-mini \
  --attempts 5
```

The generator exposes the checker source, the candidate-independent
measurement toolbox, and the probe contract to the model. It writes a
canonical probe and `.FROZEN` marker only after full checker agreement. Failed
attempts never replace the canonical probe.

The public PhyChip workflow above provides the self-contained end-to-end
ProbGen regeneration path. The native AnalogCoder-Pro route consumes the
included frozen probes. Historical native validation candidates are outside
this code-only release because they are drawn from prior model runs; they are
not needed to execute AnalogTriage.

## 5. Release boundary

The repository does not contain historical API responses, successful-candidate
directories, scheduler logs, token ledgers, or bulk experiment results. Those
files are not required to execute the method and may contain nonportable or
sensitive metadata. All newly generated outputs remain under `runs/`.

`PASS`, `FAIL`, and `ERROR` remain distinct. Exhausting the bounded numerical
search records an unresolved search miss; it does not establish topology
infeasibility.
