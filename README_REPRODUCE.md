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

## 3. Fresh AnalogTriage run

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

First qualify the candidate-independent adapters and checkers:

```bash
python experiments/phychip_v1_expanded_adapter.py \
  --qualify \
  --dataset external/phy-chip-bench/v1/bench_v1.jsonl \
  --artifact-root runs/qualification \
  --ngspice "$NGSPICE_BIN"
```

Generate a fresh round-0 population:

```bash
python experiments/phychip_v1_expanded_round0.py \
  --dataset external/phy-chip-bench/v1/bench_v1.jsonl \
  --qualification runs/qualification/summary.json \
  --output-root runs/round0 \
  --ngspice "$NGSPICE_BIN" \
  --model gpt-5.4-mini \
  --samples-per-task 20 \
  --temperature 1.0
```

Run AnalogTriage on those candidates:

```bash
python experiments/phychip_v1_expanded_transfer.py \
  --arm routing_probe \
  --source runs/round0/summary.json \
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
control. Provider-side sampling seeds are unavailable, so a fresh run is an
independent replication rather than a bitwise replay.

## 4. Release boundary

The repository does not contain historical API responses, successful-candidate
directories, scheduler logs, token ledgers, or bulk experiment results. Those
files are not required to execute the method and may contain nonportable or
sensitive metadata. All newly generated outputs remain under `runs/`.

`PASS`, `FAIL`, and `ERROR` remain distinct. Exhausting the bounded numerical
search records an unresolved search miss; it does not establish topology
infeasibility.
