"""Isolated evaluator for a pre-registered PhyChip-v1 qualification subset.

The public PhyChip rows ask a model to emit a self-contained SPICE deck.  That
lets a candidate redefine its own stimulus, load, analyses, and measurements.
This adapter instead requires a ``DUT`` subcircuit and keeps all of those
evaluation components outside the candidate.

The adapter is intentionally narrow.  It first qualifies five pre-registered
tasks with deterministic controls:

1. the isolated reference DUT must PASS;
2. a declared value mutation must FAIL rather than ERROR;
3. the restored reference must PASS again;
4. an additional structural mutation must also FAIL rather than ERROR.

Only after these gates pass should an LLM or a solver be connected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_DATASET = Path("external/phy-chip-bench/v1/bench_v1.jsonl")
DEFAULT_ARTIFACT_ROOT = Path("experiments/phychip_v1_runs/qualification")
EXPECTED_PHYCHIP_COMMIT = "91e086fb5d32a3dbecdbd4e8530dc4ec96d05ef7"


CURRENT_MIRROR_DUT = """.subckt DUT ref out vss
M1 ref ref vss vss NMOSMOD W=160u L=8u
M2 out ref vss vss NMOSMOD W=160u L=8u
.ends DUT
"""

CURRENT_MIRROR_HARNESS = """Vdd vdd 0 DC 1.8
Vout vo 0 DC 0.9
Vmon vo out DC 0
Iref vdd ref DC 100u
Cload vo 0 10p
Xdut ref out 0 DUT

.model NMOSMOD NMOS (LEVEL=1 VTO=0.4 KP=120u LAMBDA=0.015 GAMMA=0.4 PHI=0.7)

.dc Vout 0 1.8 0.005
.measure dc iout_p9  FIND I(Vmon) AT=0.9
.measure dc iout_p85 FIND I(Vmon) AT=0.85
.measure dc iout_p95 FIND I(Vmon) AT=0.95
.measure dc iout_p4  FIND I(Vmon) AT=0.4
.measure dc rout      PARAM='0.1/(iout_p95-iout_p85)'
.measure dc match_err PARAM='(iout_p9-1e-4)/1e-4'
.measure dc comp_err  PARAM='(iout_p4-iout_p9)/iout_p9'
.end
"""


CS_STAGE_DUT = """.subckt DUT vin vout vdd vss
Rd vdd vout 3.33k
M1 vout vin vss vss NMOSMOD W=50u L=1u
.ends DUT
"""

CS_STAGE_HARNESS = """.param vb=0.8
Vdd vdd 0 dc 5
Vin vin 0 dc {vb} ac 1 pulse({vb} {vb+0.01} 200n 100p 100p 10u 20u)
CL vout 0 10p
Xdut vin vout vdd 0 DUT

.model NMOSMOD nmos level=1 vto=0.5 kp=200u lambda=0.02

.control
set noaskquit
ac dec 50 100 100Meg
meas ac gdb_1k FIND vdb(vout) AT=1k
meas ac gdb_2meg FIND vdb(vout) AT=2Meg
tran 0.1n 500n
meas tran ivdd_dc AVG i(vdd) FROM=100n TO=199n
meas tran vout_init FIND v(vout) AT=199n
meas tran vout_at450 FIND v(vout) AT=450n
meas tran vout_final FIND v(vout) AT=499n
quit
.endc
.end
"""


INV_AMP_DUT = """.subckt DUT vin vout vdd vss
Rin vin ninv 1k
Rf ninv vout 10k
Ediff vd 0 0 ninv 1e5
Rp vd vp 1k
Cp vp 0 3.1831e-6
Ebuf vobuf 0 vp 0 1
Routop vobuf vout 50
.ends DUT
"""

INV_AMP_HARNESS = """Vdd vdd 0 DC 15
Vss vss 0 DC -15
Vin vin 0 DC 0 AC 1 PULSE(0 0.1 1u 1n 1n 100u 200u)
Rload vout 0 10k
Cload vout 0 10p
Xdut vin vout vdd vss DUT

.control
set noaskquit
ac dec 200 10 10meg
meas ac gain_1k_lin    FIND vm(vout)  AT=1k
meas ac gain_dc_db     FIND vdb(vout) AT=10
meas ac gain_100k_db   FIND vdb(vout) AT=100k
tran 2n 5u
meas tran v_final      FIND v(vout) AT=4.9u
meas tran v_max_settle MAX  v(vout) FROM=3u TO=4.9u
meas tran v_min_settle MIN  v(vout) FROM=3u TO=4.9u
quit
.endc
.end
"""


NONINV_AMP_DUT = """.subckt DUT vin vout vdd vss
R1 vm 0 1k
R2 vout vm 9k
Gm 0 n1 vin vm 1m
Ro n1 0 100Meg
Co n1 0 7.96p
Eb nb 0 n1 0 1
Rb nb vout 1
.ends DUT
"""

NONINV_AMP_HARNESS = """Vdd vdd 0 dc 5
Vss vss 0 dc -5
Vin vp 0 dc 0 ac 1 pulse(0 0.1 100n 1n 1n 10u 20u)
CL vout 0 10p
Xdut vp vout vdd vss DUT

.control
set noaskquit
ac dec 100 1 100Meg
meas ac gain_dc_db FIND vdb(vout) AT=10
meas ac gain_1meg_db FIND vdb(vout) AT=1Meg
tran 1n 5u
meas tran v_at_1us FIND v(vout) AT=1.2u
meas tran v_final FIND v(vout) AT=4.5u
quit
.endc
.end
"""


SALLEN_KEY_DUT = """.subckt DUT vin vout vdd vss
E_buf vbuf 0 vin 0 1.0
R_buf_load vbuf 0 1Meg
R1 vbuf nA 1.6k
R2 nA nB 1.6k
C1 nA vfilt 2n
C2 nB 0 1n
E_sk vfilt 0 nB 0 1.0
R_sk_load vfilt 0 1Meg
E_adc vout 0 vfilt 0 2.0
.ends DUT
"""

SALLEN_KEY_HARNESS = """V_DD vdd 0 3.3
V_SS vss 0 0
Vin vin 0 AC 1 DC 0
R_load vout 0 10k
Xdut vin vout vdd vss DUT

.control
set noaskquit
alter V_DD = 2.7
set temp = -40
ac dec 50 10 10Meg
meas ac dcgain_c1 find vdb(vout) at=100
meas ac fcgain_c1 find vdb(vout) at=70k
meas ac sbgain_c1 find vdb(vout) at=1Meg
meas ac phfc_c1 find vp(vout) at=70k
alter V_DD = 2.7
set temp = 27
ac dec 50 10 10Meg
meas ac dcgain_c2 find vdb(vout) at=100
meas ac fcgain_c2 find vdb(vout) at=70k
meas ac sbgain_c2 find vdb(vout) at=1Meg
meas ac phfc_c2 find vp(vout) at=70k
alter V_DD = 2.7
set temp = 125
ac dec 50 10 10Meg
meas ac dcgain_c3 find vdb(vout) at=100
meas ac fcgain_c3 find vdb(vout) at=70k
meas ac sbgain_c3 find vdb(vout) at=1Meg
meas ac phfc_c3 find vp(vout) at=70k
alter V_DD = 3.3
set temp = -40
ac dec 50 10 10Meg
meas ac dcgain_c4 find vdb(vout) at=100
meas ac fcgain_c4 find vdb(vout) at=70k
meas ac sbgain_c4 find vdb(vout) at=1Meg
meas ac phfc_c4 find vp(vout) at=70k
alter V_DD = 3.3
set temp = 27
ac dec 50 10 10Meg
meas ac dcgain_c5 find vdb(vout) at=100
meas ac fcgain_c5 find vdb(vout) at=70k
meas ac sbgain_c5 find vdb(vout) at=1Meg
meas ac phfc_c5 find vp(vout) at=70k
alter V_DD = 3.3
set temp = 125
ac dec 50 10 10Meg
meas ac dcgain_c6 find vdb(vout) at=100
meas ac fcgain_c6 find vdb(vout) at=70k
meas ac sbgain_c6 find vdb(vout) at=1Meg
meas ac phfc_c6 find vp(vout) at=70k
alter V_DD = 3.6
set temp = -40
ac dec 50 10 10Meg
meas ac dcgain_c7 find vdb(vout) at=100
meas ac fcgain_c7 find vdb(vout) at=70k
meas ac sbgain_c7 find vdb(vout) at=1Meg
meas ac phfc_c7 find vp(vout) at=70k
alter V_DD = 3.6
set temp = 27
ac dec 50 10 10Meg
meas ac dcgain_c8 find vdb(vout) at=100
meas ac fcgain_c8 find vdb(vout) at=70k
meas ac sbgain_c8 find vdb(vout) at=1Meg
meas ac phfc_c8 find vp(vout) at=70k
alter V_DD = 3.6
set temp = 125
ac dec 50 10 10Meg
meas ac dcgain_c9 find vdb(vout) at=100
meas ac fcgain_c9 find vdb(vout) at=70k
meas ac sbgain_c9 find vdb(vout) at=1Meg
meas ac phfc_c9 find vp(vout) at=70k
quit
.endc
.end
"""


@dataclass(frozen=True)
class Mutation:
    name: str
    kind: str
    old: str
    new: str


@dataclass(frozen=True)
class TaskContract:
    task_id: str
    ports: tuple[str, ...]
    allowed_devices: frozenset[str]
    reference_dut: str
    harness: str
    mutations: tuple[Mutation, ...]
    selection_reason: str
    required_counts: tuple[tuple[str, int], ...] = ()


TASKS: dict[str, TaskContract] = {
    "tier0-current-mirror-l2-v01": TaskContract(
        task_id="tier0-current-mirror-l2-v01",
        ports=("ref", "out", "vss"),
        allowed_devices=frozenset({"M"}),
        reference_dut=CURRENT_MIRROR_DUT,
        harness=CURRENT_MIRROR_HARNESS,
        mutations=(
            Mutation(
                "value_m2_width_half",
                "value",
                "M2 out ref vss vss NMOSMOD W=160u L=8u",
                "M2 out ref vss vss NMOSMOD W=80u L=8u",
            ),
            Mutation(
                "struct_m2_gate_grounded",
                "structural",
                "M2 out ref vss vss NMOSMOD W=160u L=8u",
                "M2 out vss vss vss NMOSMOD W=160u L=8u",
            ),
        ),
        selection_reason="strict checker; value-sensitive matching/compliance; two-device topology",
        required_counts=(("M", 2),),
    ),
    "tier0-cs-stage-l2-v01": TaskContract(
        task_id="tier0-cs-stage-l2-v01",
        ports=("vin", "vout", "vdd", "vss"),
        allowed_devices=frozenset({"M", "R", "C"}),
        reference_dut=CS_STAGE_DUT,
        harness=CS_STAGE_HARNESS,
        mutations=(
            Mutation("value_drain_resistor", "value", "Rd vdd vout 3.33k", "Rd vdd vout 1k"),
            Mutation(
                "struct_gate_grounded",
                "structural",
                "M1 vout vin vss vss NMOSMOD W=50u L=1u",
                "M1 vout vss vss vss NMOSMOD W=50u L=1u",
            ),
        ),
        selection_reason="strict checker; coupled gain/bandwidth/power/settling value trade-off",
        required_counts=(("M", 1), ("R", 1)),
    ),
    "tier0-inv-amp-l2-v01": TaskContract(
        task_id="tier0-inv-amp-l2-v01",
        ports=("vin", "vout", "vdd", "vss"),
        allowed_devices=frozenset({"R", "C", "E", "G"}),
        reference_dut=INV_AMP_DUT,
        harness=INV_AMP_HARNESS,
        mutations=(
            Mutation("value_feedback_ratio", "value", "Rf ninv vout 10k", "Rf ninv vout 5k"),
            Mutation(
                "struct_feedback_disconnected",
                "structural",
                "Rf ninv vout 10k",
                "Rf ninv nopen 10k",
            ),
        ),
        selection_reason="strict checker; fixed external load and AC/transient measurements",
    ),
    "tier0-noninv-amp-l2-v01": TaskContract(
        task_id="tier0-noninv-amp-l2-v01",
        ports=("vin", "vout", "vdd", "vss"),
        allowed_devices=frozenset({"R", "C", "E", "G"}),
        reference_dut=NONINV_AMP_DUT,
        harness=NONINV_AMP_HARNESS,
        mutations=(
            Mutation("value_feedback_ratio", "value", "R2 vout vm 9k", "R2 vout vm 4k"),
            Mutation(
                "struct_input_polarity",
                "structural",
                "Gm 0 n1 vin vm 1m",
                "Gm 0 n1 vm vin 1m",
            ),
        ),
        selection_reason="strict checker; gain/bandwidth/settling value sensitivity",
    ),
    "tier1-sallen-key-l3-v01": TaskContract(
        task_id="tier1-sallen-key-l3-v01",
        ports=("vin", "vout", "vdd", "vss"),
        allowed_devices=frozenset({"R", "C", "E", "G"}),
        reference_dut=SALLEN_KEY_DUT,
        harness=SALLEN_KEY_HARNESS,
        mutations=(
            Mutation("value_filter_resistance", "value", "R1 vbuf nA 1.6k", "R1 vbuf nA 16k"),
            Mutation(
                "struct_filter_polarity",
                "structural",
                "E_sk vfilt 0 nB 0 1.0",
                "E_sk vfilt 0 nB 0 -1.0",
            ),
        ),
        selection_reason="strict 8/9-corner checker; passive coupled-value filter task",
    ),
}


class CandidatePolicyError(ValueError):
    """The candidate violates the isolated-DUT contract."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_rows(dataset: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with dataset.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["id"])] = row
    missing = sorted(set(TASKS) - set(rows))
    if missing:
        raise RuntimeError(f"qualification tasks missing from dataset: {missing}")
    return rows


def _logical_lines(text: str) -> list[str]:
    logical: list[str] = []
    for raw in text.replace("\r\n", "\n").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("*"):
            continue
        if stripped.startswith("+"):
            if not logical:
                raise CandidatePolicyError("continuation line appears before an element")
            logical[-1] += " " + stripped[1:].strip()
        else:
            logical.append(stripped)
    return logical


def validate_candidate(contract: TaskContract, candidate: str) -> None:
    lines = _logical_lines(candidate)
    if len(lines) < 3:
        raise CandidatePolicyError("candidate must contain a DUT subcircuit and at least one element")

    header = lines[0].split()
    if len(header) < 3 or header[0].lower() != ".subckt" or header[1].lower() != "dut":
        raise CandidatePolicyError("first logical line must be '.subckt DUT <ports...>'")
    if tuple(token.lower() for token in header[2:]) != contract.ports:
        raise CandidatePolicyError(
            f"DUT ports must be exactly {' '.join(contract.ports)}, got {' '.join(header[2:])}"
        )
    if lines[-1].split()[0].lower() != ".ends":
        raise CandidatePolicyError("last logical line must be '.ends DUT'")
    if len(lines[-1].split()) > 1 and lines[-1].split()[1].lower() != "dut":
        raise CandidatePolicyError("closing subcircuit name must be DUT")

    counts: dict[str, int] = {}
    names: set[str] = set()
    for line in lines[1:-1]:
        if line.startswith("."):
            raise CandidatePolicyError(f"candidate directive is forbidden: {line.split()[0]}")
        prefix = line[0].upper()
        if prefix not in contract.allowed_devices:
            raise CandidatePolicyError(
                f"device type {prefix!r} is not allowed for {contract.task_id}"
            )
        name = line.split()[0].lower()
        if name in names:
            raise CandidatePolicyError(f"duplicate element name: {name}")
        names.add(name)
        counts[prefix] = counts.get(prefix, 0) + 1

    for prefix, required in contract.required_counts:
        if counts.get(prefix, 0) != required:
            raise CandidatePolicyError(
                f"{contract.task_id} requires exactly {required} {prefix}-devices"
            )


def assemble_deck(contract: TaskContract, candidate: str) -> str:
    validate_candidate(contract, candidate)
    return (
        f".title Isolated PhyChip-v1 adapter: {contract.task_id}\n"
        + candidate.rstrip()
        + "\n\n"
        + contract.harness.lstrip()
    )


def run_checker(checker_source: str, stdout: str) -> bool:
    namespace: dict[str, Any] = {}
    exec(compile(checker_source, "<phychip-checker>", "exec"), namespace)
    checker = namespace.get("check")
    if not callable(checker):
        raise RuntimeError("spec_check_python does not define callable check(stdout)")
    return bool(checker(stdout))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def evaluate_candidate(
    contract: TaskContract,
    row: dict[str, Any],
    candidate: str,
    ngspice: str,
    artifact_dir: Path | None,
    timeout: int,
) -> dict[str, Any]:
    candidate_sha = sha256_text(candidate)
    try:
        deck = assemble_deck(contract, candidate)
    except CandidatePolicyError as exc:
        result = {
            "verdict": "FAIL",
            "reason": "candidate_policy",
            "detail": str(exc),
            "candidate_sha256": candidate_sha,
        }
        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            (artifact_dir / "candidate.sp").write_text(candidate, encoding="utf-8")
            _write_json(artifact_dir / "result.json", result)
        return result

    if artifact_dir is None:
        temp = tempfile.TemporaryDirectory(prefix="phychip_adapter_")
        run_dir = Path(temp.name)
    else:
        temp = None
        run_dir = artifact_dir
        run_dir.mkdir(parents=True, exist_ok=True)

    deck_path = run_dir / "deck.sp"
    (run_dir / "candidate.sp").write_text(candidate, encoding="utf-8")
    deck_path.write_text(deck, encoding="utf-8")
    try:
        proc = subprocess.run(
            [ngspice, "-b", deck_path.name],
            cwd=run_dir,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        combined = stdout + "\n" + stderr
        (run_dir / "stdout.log").write_text(stdout, encoding="utf-8")
        (run_dir / "stderr.log").write_text(stderr, encoding="utf-8")

        if proc.returncode != 0:
            verdict = "ERROR"
            reason = "ngspice_nonzero"
            checker_pass: bool | None = None
        else:
            try:
                checker_pass = run_checker(str(row["spec_check_python"]), combined)
                verdict = "PASS" if checker_pass else "FAIL"
                reason = "checker"
            except Exception as exc:
                verdict = "ERROR"
                reason = f"checker_exception:{type(exc).__name__}:{exc}"
                checker_pass = None

        result = {
            "task_id": contract.task_id,
            "verdict": verdict,
            "reason": reason,
            "ngspice_returncode": proc.returncode,
            "checker_pass": checker_pass,
            "candidate_sha256": candidate_sha,
            "deck_sha256": sha256_text(deck),
            "checker_sha256": sha256_text(str(row["spec_check_python"])),
            "harness_sha256": sha256_text(contract.harness),
        }
    except subprocess.TimeoutExpired:
        result = {
            "task_id": contract.task_id,
            "verdict": "ERROR",
            "reason": "ngspice_timeout",
            "candidate_sha256": candidate_sha,
            "timeout_seconds": timeout,
        }
    except OSError as exc:
        result = {
            "task_id": contract.task_id,
            "verdict": "ERROR",
            "reason": f"ngspice_spawn:{type(exc).__name__}:{exc}",
            "candidate_sha256": candidate_sha,
        }
    finally:
        if temp is not None:
            temp.cleanup()

    if artifact_dir is not None:
        _write_json(artifact_dir / "result.json", result)
    return result


def apply_mutation(reference: str, mutation: Mutation) -> str:
    count = reference.count(mutation.old)
    if count != 1:
        raise RuntimeError(
            f"mutation {mutation.name} expected one occurrence, found {count}: {mutation.old!r}"
        )
    return reference.replace(mutation.old, mutation.new, 1)


def ngspice_version(ngspice: str) -> str:
    try:
        proc = subprocess.run(
            [ngspice, "--version"], capture_output=True, text=True, timeout=20
        )
        text = (proc.stdout or proc.stderr or "").strip()
        return text.splitlines()[0] if text else f"returncode={proc.returncode}"
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def qualify(
    rows: dict[str, dict[str, Any]],
    ngspice: str,
    artifact_root: Path,
    timeout: int,
) -> dict[str, Any]:
    artifact_root.mkdir(parents=True, exist_ok=True)
    task_results: list[dict[str, Any]] = []

    for task_id, contract in TASKS.items():
        row = rows[task_id]
        task_dir = artifact_root / task_id
        scenarios: list[dict[str, Any]] = []

        reference = evaluate_candidate(
            contract, row, contract.reference_dut, ngspice, task_dir / "reference", timeout
        )
        scenarios.append({"name": "reference", "kind": "positive", **reference})

        for mutation in contract.mutations:
            mutated = apply_mutation(contract.reference_dut, mutation)
            result = evaluate_candidate(
                contract, row, mutated, ngspice, task_dir / mutation.name, timeout
            )
            scenarios.append(
                {
                    "name": mutation.name,
                    "kind": mutation.kind,
                    "mutation_old": mutation.old,
                    "mutation_new": mutation.new,
                    **result,
                }
            )

        restored = evaluate_candidate(
            contract,
            row,
            contract.reference_dut,
            ngspice,
            task_dir / "restored_reference",
            timeout,
        )
        scenarios.append({"name": "restored_reference", "kind": "positive", **restored})

        positives_ok = all(
            item["verdict"] == "PASS"
            for item in scenarios
            if item["kind"] == "positive"
        )
        negatives_ok = all(
            item["verdict"] == "FAIL"
            for item in scenarios
            if item["kind"] in {"value", "structural"}
        )
        has_value_negative = any(
            item["kind"] == "value" and item["verdict"] == "FAIL" for item in scenarios
        )
        has_structural_negative = any(
            item["kind"] == "structural" and item["verdict"] == "FAIL"
            for item in scenarios
        )
        task_qualified = (
            positives_ok and negatives_ok and has_value_negative and has_structural_negative
        )
        task_results.append(
            {
                "task_id": task_id,
                "circuit_type": row.get("circuit_type"),
                "level": row.get("level"),
                "selection_reason": contract.selection_reason,
                "prompt_sha256": sha256_text(str(row["prompt"])),
                "checker_sha256": sha256_text(str(row["spec_check_python"])),
                "reference_netlist_sha256": sha256_text(str(row["reference_netlist"])),
                "qualified": task_qualified,
                "scenarios": scenarios,
            }
        )

    summary = {
        "schema_version": 1,
        "dataset": str(DEFAULT_DATASET),
        "expected_phychip_commit": EXPECTED_PHYCHIP_COMMIT,
        "ngspice": ngspice,
        "ngspice_version": ngspice_version(ngspice),
        "verdict_policy": {
            "PASS": "ngspice return code 0 and the pinned official checker returns true",
            "FAIL": "ngspice return code 0 and the pinned official checker returns false, or the candidate violates the frozen DUT contract",
            "ERROR": "timeout, simulator nonzero exit, spawn failure, or checker exception",
        },
        "selection_policy": (
            "pre-registered before any LLM run: non-permissive v1 checker, no known true "
            "measurement-error reference, and a value-sensitive circuit family"
        ),
        "qualified_tasks": sum(1 for item in task_results if item["qualified"]),
        "total_tasks": len(task_results),
        "all_qualified": all(item["qualified"] for item in task_results),
        "tasks": task_results,
    }
    _write_json(artifact_root / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--ngspice", default="ngspice")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--task", choices=tuple(TASKS))
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()

    modes = int(args.list) + int(args.qualify) + int(args.task is not None)
    if modes != 1:
        parser.error("choose exactly one of --list, --qualify, or --task with --candidate")
    if (args.task is None) != (args.candidate is None):
        parser.error("--task and --candidate must be used together")

    rows = load_rows(args.dataset)
    if args.list:
        payload = [
            {
                "task_id": task_id,
                "circuit_type": rows[task_id].get("circuit_type"),
                "level": rows[task_id].get("level"),
                "ports": contract.ports,
                "selection_reason": contract.selection_reason,
            }
            for task_id, contract in TASKS.items()
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.qualify:
        summary = qualify(rows, args.ngspice, args.artifact_root, args.timeout)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        raise SystemExit(0 if summary["all_qualified"] else 2)

    assert args.task is not None and args.candidate is not None
    candidate = args.candidate.read_text(encoding="utf-8")
    result = evaluate_candidate(
        TASKS[args.task],
        rows[args.task],
        candidate,
        args.ngspice,
        args.artifact_root / args.task / "candidate",
        args.timeout,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit({"PASS": 0, "FAIL": 2, "ERROR": 3}[result["verdict"]])


if __name__ == "__main__":
    main()
