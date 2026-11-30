"""Identify source code loaded by a running website, independently of data files."""
from __future__ import annotations

import hashlib
from pathlib import Path


def runtime_revision(root: Path) -> str:
    root = Path(root).resolve()
    paths = [root / "main.py", root / "web/dist/index.html"]
    for directory in ("backend", "core", "experiments"):
        paths.extend((root / directory).rglob("*.py"))
    records = []
    for path in sorted((p for p in paths if p.is_file()), key=lambda p: p.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(relative + "\0" + digest + "\n")
    return hashlib.sha256("".join(records).encode("utf-8")).hexdigest()
