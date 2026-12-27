"""Filesystem helpers shared by the server setup scripts."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import uuid

RESTORE_PENDING = ".state_restore_pending.json"


def require_complete_restore(root: Path) -> None:
    if inside(root, RESTORE_PENDING).exists():
        raise RuntimeError("Restore is incomplete; rerun pull for the same revision and selection first.")


def inside(root: Path, relative: str) -> Path:
    """Reject traversal, Windows drive paths, and links escaping the workspace."""
    path = PurePosixPath(relative)
    if (not relative or path.is_absolute() or ".." in path.parts
            or "\\" in relative or ":" in relative or str(path) != relative):
        raise ValueError(f"Unsafe relative path: {relative!r}")
    target = root / relative
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Symbolic link in state path: {relative}")
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes workspace: {relative}")
    return target


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


CANONICAL_INPUTS = ("data/processed/temporal/scaler.npz",
                    "data/processed/temporal/split_source.json") + tuple(
    name
    for split in ("train", "val", "test")
    for name in (
        f"data/processed/preprocessing/{split}_accounts.parquet",
        f"data/processed/preprocessing/{split}_tokenized.parquet",
        f"data/processed/temporal/{split}_sequences.npz",
        f"data/processed/temporal/{split}_account_ids.json",
    )
)


def canonical_fingerprint(root: Path) -> str:
    digest = hashlib.sha256()
    for relative in CANONICAL_INPUTS:
        digest.update(f"{relative}:{sha256(inside(root, relative))}\n".encode())
    return digest.hexdigest()
