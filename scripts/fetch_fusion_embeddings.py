"""
fetch_fusion_embeddings.py
--------------------------
Download the encoder embedding exports needed to *train* fusion heads locally,
at the pinned final snapshot, with SHA-256 verification of every file.

The completed analysis download (`src/fusion/analyze_results.py`) deliberately
fetched validation and test only — it reproduced predictions and never trained.
Re-running fusion needs `train.npz` as well, which is roughly 4.7x larger per
seed and is not in the local verification cache.

Read-only with respect to the remote: this script downloads and verifies. It
never uploads, and it never writes into `results/fusion/embeddings/`, so the
in-repo export tree and the v1 results stay untouched.

Usage:
    python scripts/fetch_fusion_embeddings.py                    # all 5 seeds
    python scripts/fetch_fusion_embeddings.py --seeds 42 123     # a subset
    python scripts/fetch_fusion_embeddings.py --dry-run          # sizes only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import ssl
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPO = "wahababbasi200/trie-dyhdge-state"
REVISION = "a439af64d4bb9956255f4ed206186bcef76cf0ac"

SEEDS = (42, 123, 456, 256, 789)
VIEWS = ("semantic", "temporal")
SPLITS = ("train", "val", "test")

# Default into the existing verified analysis cache: it already holds the val/test
# exports at this same revision, so only the train splits are actually fetched
# (~1.1 GiB instead of ~1.5 GiB). Adding files is additive — the analysis receipt
# lists its own inputs and re-verifies them independently.
DEFAULT_DEST = (PROJECT_ROOT / "results" / "verification" /
                "colab_2026-09-14" / "fusion_complete")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def required_files(seeds=SEEDS) -> list:
    """Embedding exports only — no raw dataset, no model weights, no metrics."""
    names = []
    for seed in seeds:
        for view in VIEWS:
            base = f"results/fusion/embeddings/{view}/seed_{seed}"
            names += [f"{base}/{split}.npz" for split in SPLITS]
            names.append(f"{base}/meta.json")
    return names


def _trust_windows_roots(folder: Path) -> None:
    """Add Windows' trusted roots without disabling certificate verification."""
    if os.name != "nt" or os.environ.get("REQUESTS_CA_BUNDLE"):
        return
    import certifi
    ca = folder / "trusted_ca.pem"
    ca.write_text(
        Path(certifi.where()).read_text(encoding="ascii") + "\n" +
        "\n".join(ssl.DER_cert_to_PEM_cert(c)
                  for c in ssl.create_default_context().get_ca_certs(binary_form=True)),
        encoding="ascii")
    os.environ["REQUESTS_CA_BUNDLE"] = str(ca)


def fetch_embeddings(dest: Path, seeds=SEEDS, dry_run: bool = False,
                     workers: int = 4) -> Path:
    from huggingface_hub import hf_hub_download

    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    _trust_windows_roots(dest)

    def fetch(name: str) -> Path:
        return Path(hf_hub_download(REPO, name, repo_type="dataset",
                                    revision=REVISION, local_dir=dest))

    manifest = json.loads(fetch("state_manifest.json").read_text(encoding="utf-8"))["files"]
    names = required_files(seeds)
    missing = [n for n in names if n not in manifest]
    if missing:
        raise RuntimeError(f"Not in the pinned snapshot manifest: {missing[:5]}")

    total = sum(manifest[n]["size"] for n in names)
    have = sum(manifest[n]["size"] for n in names if (dest / n).is_file())
    print(f"Snapshot {REVISION[:12]}  |  {len(names)} files, {total / 2**30:.2f} GiB total"
          f"  |  {have / 2**30:.2f} GiB already cached", flush=True)
    if dry_run:
        for name in names:
            mark = "cached" if (dest / name).is_file() else "      "
            print(f"  {mark}  {manifest[name]['size'] / 2**20:>8.1f} MiB  {name}")
        return dest

    def download_and_verify(item):
        i, name = item
        path = dest / name
        if not path.is_file():
            print(f"Downloading {i}/{len(names)}: {name}", flush=True)
            path = fetch(name)
        if path.stat().st_size != manifest[name]["size"] or digest(path) != manifest[name]["sha256"]:
            raise RuntimeError(f"Snapshot hash mismatch: {path}. Stop; do not train on this file.")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(download_and_verify, enumerate(names, 1)))

    receipt = dest / "embeddings_receipt.json"
    receipt.write_text(json.dumps({"repo": REPO, "revision": REVISION,
                                   "seeds": list(seeds), "verified_files": names},
                                  indent=2), encoding="utf-8")
    root = dest / "results" / "fusion" / "embeddings"
    print(f"\nAll {len(names)} files verified against the pinned manifest.")
    print(f"Receipt: {receipt}")
    print(f"\nPass this to the trainer:\n  --embeddings-root {root}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--dry-run", action="store_true",
                        help="List files and sizes without downloading.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    fetch_embeddings(args.dest, seeds=tuple(args.seeds),
                     dry_run=args.dry_run, workers=args.workers)


if __name__ == "__main__":
    main()
