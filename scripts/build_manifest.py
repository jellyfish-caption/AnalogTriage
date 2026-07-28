#!/usr/bin/env python3
"""Write deterministic SHA-256 entries for the anonymous review artifact."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "ARTIFACT_MANIFEST.sha256"
SKIP_NAMES = {OUTPUT.name}
SKIP_DIRS = {".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", "__pycache__"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def artifact_sha256(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    except (UnicodeDecodeError, OSError):
        text = None
    if text is not None:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    rows = []
    for path in ROOT.rglob("*"):
        if (
            not path.is_file()
            or any(part in SKIP_DIRS for part in path.parts)
            or path.name in SKIP_NAMES
            or path.suffix.lower() in SKIP_SUFFIXES
        ):
            continue
        rows.append((path.relative_to(ROOT).as_posix(), artifact_sha256(path)))
    OUTPUT.write_text(
        "".join(f"{digest}  {relative}\n" for relative, digest in sorted(rows)),
        encoding="utf-8",
    )
    print(f"MANIFEST_OK files={len(rows)}")


if __name__ == "__main__":
    main()
