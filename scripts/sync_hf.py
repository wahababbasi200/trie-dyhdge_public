"""Versioned, checksum-verified backups to a private HF dataset repository.

Set HF_STATE_REPO=<account>/trie-dyhdge-state and HF_TOKEN (or log in).
Stop all state writers before push/pull. Each push publishes one commit with
a manifest. Default pulls exclude archival language models, even if uploaded.
Use --revision <commit SHA> to restore a particular backup, --exclude <glob>
to skip large files a restore does not need (repeatable), and --stage-dir <path>
to keep a slow download resumable across attempts.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import fnmatch
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from scripts.state_utils import (
    CANONICAL_INPUTS, RESTORE_PENDING, atomic_json, inside,
    require_complete_restore, sha256,
)

MANIFEST = "state_manifest.json"
RECEIPT = ".state_snapshot.json"
STATE_DIRS = (
    "dataset", "data/configs", "data/processed/preprocessing",
    "data/processed/temporal", "data/processed/eda",
    "data/processed/structural", "data/processed/graph",
    "results/semantic_encoder", "results/temporal_encoder", "results/baselines",
    "results/fusion", "results/structural_encoder", "results/step1_merged_eda",
    "results/figures", "results/setup", "results/legacy_split",
    # IBM-AML (Track B). The prepared inputs are what Colab restores; the raw
    # CSVs stay out deliberately — they are 510 MB and recoverable from Kaggle,
    # and split_config.json records their checksums so a re-download can be
    # verified against what the caches were actually built from.
    "data/processed/ibm_aml", "data/processed/ibm_aml_semantic",
    "data/processed/ibm_aml_temporal", "results/ibm_aml",
)
# Datasets added after notebooks 13-16 were pinned keep their state in a repository of
# their own. Those notebooks resolve the NEWEST main-repository manifest and reject every
# path they do not manage, so a single eth_phish file there would break any rerun of them.
DEDICATED_REPOS = {
    "data/processed/eth_phish": "wahababbasi200/trie-dyhdge-eth-state",
    "results/eth_phish": "wahababbasi200/trie-dyhdge-eth-state",
    "data/processed/saml_d": "wahababbasi200/trie-dyhdge-saml-state",
    "results/saml_d": "wahababbasi200/trie-dyhdge-saml-state",
}
STATE_DIRS = STATE_DIRS + tuple(DEDICATED_REPOS)
ARCHIVAL_DIRS = tuple(
    f"results/semantic_encoder/model_artifacts/{model}"
    for model in ("distilbert_frozen", "distilbert_ft", "fasttext")
)


def under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + "/")


def owner(path: str) -> str | None:
    """The dedicated repository a path must live in, or None for the main state repository."""
    return next((repo for directory, repo in DEDICATED_REPOS.items() if under(path, directory)), None)


def belongs(path: str, repo_id: str) -> bool:
    """A dedicated directory lives only in its own repository; everything else only in the main one."""
    dedicated = repo_id if repo_id in DEDICATED_REPOS.values() else None
    return owner(path) == dedicated


def selected(path: str, archival: bool = False, only: str | None = None) -> bool:
    return (any(under(path, p) for p in STATE_DIRS)
            and (archival or not any(under(path, p) for p in ARCHIVAL_DIRS))
            and (only is None or under(path, only)))


def excluded(path: str, patterns: tuple[str, ...] = ()) -> bool:
    """True when a glob excludes this path from a restore.

    Patterns match the whole POSIX-relative path, and `*` crosses directory
    separators, so "*.npz" and "results/ibm_aml/fusion/*" both work. Exclusion
    applies to `pull` only: what a backup contains is never narrowed by it, so
    nothing can be silently dropped from the Hub.
    """
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def collect_files(root: Path, archival: bool = False,
                  only: str | None = None) -> dict[str, Path]:
    files = {}
    for directory in STATE_DIRS:
        local = inside(root, directory)
        if local.is_symlink():
            raise ValueError(f"State cannot contain symbolic links: {directory}")
        for path in sorted(local.rglob("*")) if local.exists() else []:
            relative = path.relative_to(root).as_posix()
            inside(root, relative)
            if path.is_symlink():
                raise ValueError(f"State cannot contain symbolic links: {relative}")
            if path.is_file() and selected(relative, archival, only):
                files[relative] = path
    return files


def git_state(root: Path) -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    return {"commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain"))}


def push(repo_id: str, archival: bool = False, *, root: Path = PROJECT_ROOT,
         dry_run: bool = False, only: str | None = None) -> str | None:
    """Publish managed state.

    A full push demands the complete PaySim canonical inputs, so a partial tree
    can never overwrite a complete backup. That guard makes a full push
    impossible on a runtime holding only one dataset -- which is exactly the
    IBM-AML Colab case, where it meant no training could be backed up at all.

    `only` takes a scoped, additive backup of one managed directory instead.
    It is safe because the commit contains no deletions, so everything outside
    the scope survives untouched.

    A scoped push MERGES its entries into the single `state_manifest.json`
    rather than writing a sidecar. The sidecar version was worse than useless:
    `pull` only ever reads the full manifest, so scoped backups uploaded fine
    and could never be restored -- a runtime death still lost everything, which
    is the exact failure the scoped push existed to prevent. Merging keeps one
    source of truth, leaves untouched entries (and their checksums) intact
    because the commit deletes nothing, and makes `pull --only <dir>` work.
    """
    from huggingface_hub import CommitOperationAdd, HfApi

    require_complete_restore(root)
    if only is not None and not any(under(only, p) for p in STATE_DIRS):
        raise ValueError(f"--only must name a managed state directory: {only!r}")
    if only is not None and not belongs(only, repo_id):
        raise ValueError(f"{only!r} is kept in {owner(only) or 'the main state repository'}, "
                         f"not in {repo_id}")

    def select() -> dict[str, Path]:
        return {p: f for p, f in collect_files(root, archival, only).items() if belongs(p, repo_id)}

    files = select()
    if only is None:
        missing = set(("dataset/paysim.csv",) + CANONICAL_INPUTS) - set(files)
        if missing:
            raise RuntimeError(f"Missing required PaySim state: {sorted(missing)}; "
                               "refusing to publish a partial backup. Pass "
                               "--only <dir> for a deliberate scoped backup.")
    elif not files:
        raise RuntimeError(f"Nothing to back up under {only!r}.")
    size = sum(p.stat().st_size for p in files.values())
    print(f"Selected {len(files)} files, {size / 1024**3:.2f} GiB for {repo_id}")
    if dry_run:
        return None

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(repo_id, repo_type="dataset")
    if not info.private:
        raise RuntimeError("State repository is public; make it private before uploading.")
    # Temporary disk space equal to the selected state size is required.
    with tempfile.TemporaryDirectory(prefix="thesis-state-") as temp:
        stage = Path(temp)
        manifest = {"version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
                    "git": git_state(root), "archival": archival,
                    "scope": only, "files": {}}
        stamps = {}
        for relative, source in files.items():
            before = source.stat()
            target = inside(stage, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            stamps[relative] = (before.st_size, before.st_mtime_ns)
            manifest["files"][relative] = {"size": target.stat().st_size,
                                             "sha256": sha256(target)}
        if set(select()) != set(files):
            raise RuntimeError("State files changed during backup; stop writers and retry.")
        for relative, source in files.items():
            now = source.stat()
            if (now.st_size, now.st_mtime_ns) != stamps[relative]:
                raise RuntimeError(f"File changed during backup: {relative}; stop writers and retry.")
        operations = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(stage / p))
                      for p in files]
        if only is not None:
            # Merge into the existing manifest: entries outside this scope are
            # still present in the repo (the commit deletes nothing), so their
            # recorded checksums stay valid.
            from huggingface_hub import hf_hub_download
            try:
                previous = json.loads(Path(hf_hub_download(
                    repo_id, MANIFEST, repo_type="dataset",
                    revision=info.sha)).read_text(encoding="utf-8"))
                carried = dict(previous.get("files", {}))
            except Exception as exc:
                logger_note = f"no previous manifest to merge ({type(exc).__name__})"
                print(f"  {logger_note}; writing a scope-only manifest")
                carried = {}
            carried.update(manifest["files"])
            manifest["files"] = carried
            print(f"  manifest: {len(manifest['files'])} entries "
                  f"({len(files)} from this scope)")
        operations.append(CommitOperationAdd(path_in_repo=MANIFEST,
                          path_or_fileobj=json.dumps(manifest, indent=2).encode()))
        commit = api.create_commit(repo_id=repo_id, repo_type="dataset",
                                   operations=operations,
                                   commit_message="state: verified project snapshot",
                                   parent_commit=info.sha)
    scope_note = "" if only is None else f" (scoped: {only})"
    print(f"Backup complete{scope_note}: {repo_id}@{commit.oid}")
    print(f"Code commit: {manifest['git']['commit']} (dirty={manifest['git']['dirty']})")
    if manifest["git"]["dirty"]:
        print("Commit and push local code changes before abandoning this machine.")
    return commit.oid


def validate_manifest(manifest: dict, root: Path) -> None:
    if manifest.get("version") != 1 or not isinstance(manifest.get("files"), dict):
        raise ValueError("Unsupported state manifest; make a new backup with this script.")
    if not manifest["files"]:
        raise ValueError("Empty state manifest.")
    for relative, entry in manifest["files"].items():
        inside(root, relative)
        if not selected(relative, archival=True):
            raise ValueError(f"Manifest contains an unmanaged path: {relative}")
        if (not isinstance(entry.get("size"), int) or entry["size"] < 0
                or len(entry.get("sha256", "")) != 64
                or any(c not in "0123456789abcdef" for c in entry["sha256"])):
            raise ValueError(f"Invalid checksum metadata: {relative}")


def check_files(root: Path, entries: dict) -> None:
    for relative, entry in entries.items():
        path = inside(root, relative)
        if not path.is_file() or path.stat().st_size != entry["size"] or sha256(path) != entry["sha256"]:
            raise RuntimeError(f"Missing or corrupt snapshot file: {relative}")


def _comparable(transaction: dict) -> dict:
    """Normalise a restore transaction before comparing two of them.

    `exclude` was added after the first pending markers shipped, so a marker
    written by an older version has no such key. Without this, upgrading would
    make every interrupted restore unresumable and demand a fresh destination.
    """
    return {**transaction, "exclude": sorted(transaction.get("exclude") or [])}


def restore(stage: Path, root: Path, entries: dict, *, transaction: dict, archival: bool = False,
            only: str | None = None, replace: bool = False,
            exclude: tuple[str, ...] = ()) -> None:
    """Verify first; preserve conflicts in a local archive when --replace is set."""
    pending = inside(root, RESTORE_PENDING)
    if (pending.exists()
            and _comparable(json.loads(pending.read_text(encoding="utf-8")))
            != _comparable(transaction)):
        raise RuntimeError("A different restore is incomplete. Retry its repository, revision, "
                           "--only selection, and --archival setting, or use a fresh destination.")
    check_files(stage, entries)
    # Excluded paths are deliberately unmanaged by this restore: a local file
    # the caller asked to skip is not a conflict, and must not be archived.
    existing = {p: f for p, f in collect_files(root, archival).items()
                if selected(p, archival, only) and not excluded(p, exclude)}
    conflicts = [p for p, f in existing.items()
                 if p not in entries or sha256(f) != entries[p]["sha256"]]
    if any(under(p, "dataset") for p in conflicts):
        raise RuntimeError("Raw dataset differs from the snapshot. Restore to a fresh directory.")
    if conflicts and not replace:
        raise RuntimeError(f"{len(conflicts)} local files conflict or are absent from the snapshot. "
                           "Use a fresh directory or --replace to archive them before restoring.")
    backup = f"results/restore_backups/{uuid.uuid4().hex}"
    for relative in entries:
        target = inside(root, relative)
        if target.is_dir():
            raise RuntimeError(f"Expected a file, found a directory: {relative}")
    atomic_json(pending, transaction)
    for relative in conflicts:
        target = inside(root, f"{backup}/{relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        inside(root, relative).rename(target)
    for relative in entries:
        target = inside(root, relative)
        if target.exists() and sha256(target) == entries[relative]["sha256"]:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copyfile(inside(stage, relative), temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    check_files(root, entries)
    if conflicts:
        print(f"Previous local files preserved in {backup}")


def pull(repo_id: str, only: str | None = None, *, root: Path = PROJECT_ROOT,
         revision: str = "main", archival: bool = False, replace: bool = False,
         exclude: tuple[str, ...] = (), stage_dir: Path | None = None) -> str:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    # Resolve once: manifest and files must come from the SAME immutable commit.
    commit = HfApi().repo_info(repo_id, repo_type="dataset", revision=revision).sha
    manifest_path = hf_hub_download(repo_id, MANIFEST, repo_type="dataset", revision=commit)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    validate_manifest(manifest, root)
    entries = {p: e for p, e in manifest["files"].items()
               if selected(p, archival, only) and not excluded(p, exclude)}
    if not entries:
        raise RuntimeError("No snapshot files match the selection."
                           + (f" Exclusions: {list(exclude)}" if exclude else ""))
    transaction = {"version": 1, "repo": repo_id, "revision": commit,
                   "only": only, "archival": archival, "exclude": sorted(exclude)}
    # A throwaway staging directory discards everything downloaded so far when
    # the transfer fails, which on a slow link means losing hours to one DNS
    # blip. `stage_dir` is caller-owned and survives, so snapshot_download
    # resumes from the files already there. The caller removes it once the
    # restore is verified.
    if stage_dir is None:
        staging = tempfile.TemporaryDirectory(prefix="thesis-restore-")
    else:
        stage_dir.mkdir(parents=True, exist_ok=True)
        staging = contextlib.nullcontext(str(stage_dir))
    with staging as temp:
        stage = Path(temp)
        snapshot_download(repo_id, repo_type="dataset", revision=commit,
                          local_dir=stage, allow_patterns=list(entries))
        restore(stage, root, entries, transaction=transaction,
                archival=archival, only=only, replace=replace, exclude=exclude)
    atomic_json(root / RECEIPT, {"repo": repo_id, "revision": commit,
                              "manifest": {**manifest, "files": entries}})
    (root / RESTORE_PENDING).unlink(missing_ok=True)
    print(f"Restore verified: {len(entries)} files from {repo_id}@{commit}")
    print(f"Matching code: {manifest['git']['commit']} (dirty={manifest['git']['dirty']})")
    return commit


def verify(root: Path) -> None:
    require_complete_restore(root)
    receipt = json.loads((root / RECEIPT).read_text(encoding="utf-8"))
    validate_manifest(receipt["manifest"], root)
    check_files(root, receipt["manifest"]["files"])
    print(f"Snapshot checksums passed: {receipt['repo']}@{receipt['revision']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["push", "pull", "verify"])
    parser.add_argument("--repo", default=os.environ.get("HF_STATE_REPO"))
    parser.add_argument("--archival", action="store_true", help="include archival language models")
    parser.add_argument("--only",
                        help="one managed state directory. On pull, restore just it; "
                             "on push, take a scoped additive backup (no PaySim "
                             "completeness requirement, separate manifest).")
    parser.add_argument("--revision", default="main", help="pull only: backup commit SHA or branch")
    parser.add_argument("--dest", type=Path, help="pull/verify destination (default: project root)")
    parser.add_argument("--replace", action="store_true", help="pull only: archive conflicting local state")
    parser.add_argument("--exclude", action="append", metavar="GLOB", default=[],
                        help="pull only, repeatable: skip matching paths "
                             "(e.g. --exclude '*.npz' to leave out embedding exports)")
    parser.add_argument("--stage-dir", type=Path,
                        help="pull only: keep the download staged here so an "
                             "interrupted transfer resumes instead of restarting")
    parser.add_argument("--dry-run", action="store_true", help="push only: list size without contacting HF")
    args = parser.parse_args()
    if args.action != "verify" and not args.repo:
        parser.error("Set HF_STATE_REPO=<account>/trie-dyhdge-state or pass --repo.")
    if args.action != "pull" and (args.replace or args.revision != "main"
                                  or args.exclude or args.stage_dir):
        parser.error("--replace, --revision, --exclude and --stage-dir are pull options.")
    if args.action == "verify" and args.only:
        parser.error("--only is a push/pull option.")
    if args.action != "push" and args.dry_run:
        parser.error("--dry-run is a push option.")
    if args.action == "push" and args.dest:
        parser.error("--dest is a pull/verify option.")
    if args.only:
        inside(PROJECT_ROOT, args.only)
        if not any(under(args.only, p) for p in STATE_DIRS):
            parser.error("--only must name a managed state directory.")
    root = args.dest.resolve() if args.dest else PROJECT_ROOT
    if args.action == "push":
        push(args.repo, args.archival, dry_run=args.dry_run, only=args.only)
    elif args.action == "pull":
        pull(args.repo, args.only, root=root, revision=args.revision,
             archival=args.archival, replace=args.replace,
             exclude=tuple(args.exclude), stage_dir=args.stage_dir)
    else:
        verify(root)


if __name__ == "__main__":
    main()
