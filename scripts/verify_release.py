#!/usr/bin/env python3
"""Verify the code-only anonymous release without using a provider API."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
BINARY_SUFFIXES = {
    ".gif",
    ".jpg",
    ".jpeg",
    ".pdf",
    ".png",
    ".pyc",
    ".zip",
}
SENSITIVE_PATTERNS = {
    "secret_token": re.compile(
        r"(?i)(?:"
        r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{12,}|"
        r"github_pat_[A-Za-z0-9_]{12,}|"
        r"gh[opsu]_[A-Za-z0-9]{12,}|"
        r"hf_[A-Za-z0-9]{12,}|"
        r"xox[baprs]-[A-Za-z0-9-]{10,}|"
        r"AKIA[0-9A-Z]{16}"
        r")"
    ),
    "email": re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    "windows_user_path": re.compile(
        r"""(?ix)[A-Z]:[\\/]Users[\\/][^\\/\s"']+"""
    ),
    "cluster_path": re.compile(r"""(?ix)/""" + r"""projects/[^\s"']+"""),
    "private_ip": re.compile(
        r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b"
    ),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_normalized_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def artifact_sha256(path: Path) -> str:
    try:
        return sha256_normalized_text(path)
    except (UnicodeDecodeError, OSError):
        return sha256(path)


def check_credentials() -> None:
    env_files = [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and (path.name == ".env" or path.name.startswith(".env."))
    ]
    require(not env_files, f"credential file present: {env_files}")

    findings: dict[str, list[str]] = {}
    for path in ROOT.rglob("*"):
        if (
            not path.is_file()
            or ".git" in path.parts
            or path.suffix.lower() in BINARY_SUFFIXES
            or path.resolve() == Path(__file__).resolve()
        ):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for category, pattern in SENSITIVE_PATTERNS.items():
            if pattern.search(text):
                findings.setdefault(category, []).append(
                    path.relative_to(ROOT).as_posix()
                )
    require(not findings, f"possible sensitive content: {dict(findings)}")


def check_release_scope() -> None:
    forbidden_directories = (
        "artifacts",
        "paper",
        "experiments/phychip_v1_runs",
    )
    for relative in forbidden_directories:
        require(
            not (ROOT / relative).exists(),
            f"historical-output directory present: {relative}",
        )
    forbidden_names = {
        "case_records.jsonl",
        "token_summary_final.txt",
    }
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        require(path.name not in forbidden_names, f"historical output present: {path}")
        require(
            "bfinal" not in path.as_posix().lower(),
            f"bfinal artifact present: {path}",
        )


def check_code_and_benchmark() -> None:
    required = (
        "run.py",
        "problem_set.tsv",
        "experiments/exp10_route.py",
        "experiments/exp10_solve.py",
        "experiments/build_phychip_v1_probgen_validation.py",
        "experiments/phychip_v1_expanded_adapter.py",
        "experiments/phychip_v1_checker_aligned_round0.py",
        "experiments/phychip_v1_checker_aligned_transfer.py",
        "experiments/phychip_v1_probe_toolbox.py",
        "external/phy-chip-bench/v1/bench_v1.jsonl",
    )
    for relative in required:
        require((ROOT / relative).is_file(), f"required file missing: {relative}")

    dataset = ROOT / "external/phy-chip-bench/v1/bench_v1.jsonl"
    rows = [
        json.loads(line)
        for line in dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    require(len(rows) == 40, f"unexpected PhyChip-v1 row count: {len(rows)}")
    require(
        len({str(row["id"]) for row in rows}) == len(rows),
        "duplicate PhyChip-v1 task IDs",
    )
    require(
        sum(int(row["level"]) >= 2 for row in rows) == 17,
        "unexpected PhyChip-v1 L2/L3 count",
    )

    probe_root = ROOT / "experiments/generated_probes/phychip_v1"
    frozen = sorted(probe_root.glob("*_probe_gen.py.FROZEN"))
    require(len(frozen) == 3, f"unexpected frozen PhyChip probe count: {len(frozen)}")

    qualification = probe_root / "structural_diag_qualification.json"
    qualification_marker = Path(str(qualification) + ".QUALIFIED")
    marker_payload = json.loads(qualification_marker.read_text(encoding="utf-8"))
    require(
        marker_payload.get("summary_sha256")
        == sha256_normalized_text(qualification),
        "structural-diagnosis qualification hash mismatch",
    )


def check_manifest() -> None:
    manifest_path = ROOT / "ARTIFACT_MANIFEST.sha256"
    if not manifest_path.is_file():
        return
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = ROOT / relative
        require(path.is_file(), f"manifest file missing: {relative}")
        require(
            artifact_sha256(path) == expected,
            f"manifest hash mismatch: {relative}",
        )


def main() -> None:
    check_credentials()
    check_release_scope()
    check_code_and_benchmark()
    check_manifest()
    print(
        "RELEASE_OK credentials=clean scope=code-only "
        "benchmark=verified manifest=verified"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"RELEASE_FAILED {exc}", file=sys.stderr)
        raise
