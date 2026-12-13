"""Lineage records: what produced each artefact of an OEL round, and frozen copies for later use.

Every stage writes `lineage.json` into its output folder: the stage, its settings, the files it read
(with SHA-256 hashes, a fingerprint that changes when a file changes), the files it wrote, the git
commit and the time. Later stages copy the input records into their own, so the chain from base
model to adapter can be read from the last record alone.

`freeze` copies chosen files into a read-only folder with a manifest of their hashes. E2 loads the
lessons and prefixes of E1-lite only through `verify`, so it fails loudly if anything changed.
"""

import hashlib
import json
import os
import shutil
import socket
import stat
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bdi.paths import REPO_ROOT

RECORD = "lineage.json"
MANIFEST = "manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state() -> dict:
    def git(*args: str) -> str:
        result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
        return result.stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def _files(paths: Mapping[str, Path | str]) -> dict:
    return {name: {"path": str(p), "sha256": sha256(Path(p))} for name, p in paths.items()}


def nearest_record(path: Path) -> Path | None:
    """The lineage record of the stage that wrote `path`: in its folder or the one above.

    A freeze manifest is its own record.
    """
    path = Path(path)
    if path.name == MANIFEST:
        return path
    for folder in (path.parent, path.parent.parent):
        if (folder / RECORD).exists():
            return folder / RECORD
    return None


def write_record(
    out_dir: Path,
    stage: str,
    settings: Mapping[str, Any],
    inputs: Mapping[str, Path | str] = {},  # noqa: B006 (never mutated)
    outputs: Mapping[str, Path | str] = {},  # noqa: B006
    model: Mapping[str, Any] | None = None,
) -> Path:
    """Write `out_dir/lineage.json`.

    The lineage record of each input (`nearest_record`) is kept, so the chain of stages can be read
    from the last record alone. A freeze manifest holds the lineage of the frozen files.
    """
    parents = {}
    for name, p in inputs.items():
        record = nearest_record(p)
        if record is not None and record.exists() and record.parent != out_dir:
            parents[name] = json.loads(record.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "stage": stage,
        "time": datetime.now(UTC).isoformat(),
        "host": socket.gethostname(),
        "git": git_state(),
        "model": dict(model or {}),
        "settings": dict(settings),
        "inputs": _files(inputs),
        "outputs": _files(outputs),
        "parents": parents,
    }
    path = out_dir / RECORD
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    return path


def freeze(files: Mapping[str, Path | str], dest: Path, note: str = "") -> Path:
    """Copy `files` (name -> path) into `dest`, write a manifest of hashes, make it all read-only.

    Lineage records next to the sources are copied too. Refuses to overwrite an existing freeze.
    """
    if (dest / MANIFEST).exists():
        raise FileExistsError(f"already frozen: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    entries, lineage = {}, {}
    for name, src in files.items():
        src = Path(src)
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        entries[name] = {"source": str(src), "sha256": sha256(target)}
        if (record := nearest_record(src)) is not None:
            lineage[str(record.parent)] = json.loads(record.read_text())
    manifest = {
        "time": datetime.now(UTC).isoformat(),
        "git": git_state(),
        "note": note,
        "files": entries,
        "lineage": lineage,
    }
    (dest / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    for path in [dest / MANIFEST, *(dest / name for name in files)]:
        os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return dest / MANIFEST


def frozen_models(manifest_path: Path) -> set[str]:
    """The models that made a freeze's files: `model.path` of every stage in its lineage."""
    manifest = json.loads(Path(manifest_path).read_text())
    models: set[str] = set()

    def walk(record: Mapping[str, Any]) -> None:
        if path := (record.get("model") or {}).get("path"):
            models.add(path)
        for parent in (record.get("parents") or {}).values():
            walk(parent)

    for record in (manifest.get("lineage") or {}).values():
        walk(record)
    return models


def verify(manifest_path: Path) -> dict[str, Path]:
    """The frozen files (name -> path), after checking every hash against the manifest."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    files = {}
    for name, entry in manifest["files"].items():
        path = manifest_path.parent / name
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"frozen file changed: {path}")
        files[name] = path
    return files
