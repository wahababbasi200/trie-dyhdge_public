"""
multignn_progress.py
--------------------
Live progress for the Multi-GNN benchmark, without touching its computation.

`multignn_bench.py` is hashed into each run's protocol identity, so editing it
would orphan a run in progress. This entry point wraps the run's data loaders
in an observer that yields exactly the same batches, in the same order, and
prints progress after each one is processed. Then it runs the unchanged CLI:

    python -m src.ibm_aml.multignn_progress train --seed 42 --epochs 100 --minutes 20

After a training call it also prints the seed's status: epochs done, minutes
per epoch, best validation AP and how many epochs at most remain.
"""
from __future__ import annotations

import sys
import time

from src.ibm_aml import multignn_bench as mb

LABELS = {"train": "training", "val": "validation", "test_corrected": "corrected test",
          "test_full": "full test"}


def gpu_peak():
    import torch
    if not torch.cuda.is_available():
        return ""
    return f" | GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB"


class ProgressLoader:
    """Iterates the wrapped loader unchanged; reports every 10% or 2 minutes."""

    def __init__(self, loader, label, every_fraction=0.1, every_seconds=120,
                 clock=time.monotonic, report=None):
        self._loader, self._label = loader, label
        self._fraction, self._seconds, self._clock = every_fraction, every_seconds, clock
        self._report = report or (lambda line: print(line, flush=True))

    def __getattr__(self, name):          # loader.data and anything else the loops read
        return getattr(self._loader, name)

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        total = len(self._loader)
        step = max(1, round(total * self._fraction))
        start = last = self._clock()
        for index, batch in enumerate(self._loader, 1):
            yield batch                     # the caller processes it before we report
            now = self._clock()
            if index == total or index % step == 0 or now - last >= self._seconds:
                elapsed = now - start
                left = elapsed / index * (total - index)
                self._report(f"  {self._label}: {index}/{total} batches ({100 * index / total:.0f}%)"
                             f" | {elapsed / 60:.1f} min elapsed, ~{left / 60:.1f} min left{gpu_peak()}")
                last = now


def install():
    """Wrap `prepare` so every run it builds reports progress."""
    original = mb.prepare
    if getattr(original, "_reports_progress", False):
        return

    def prepare(root, seed, device):
        started = time.monotonic()
        print(f"Preparing seed {seed}: transactions, 4 graphs, loaders and model ...", flush=True)
        run = original(root, seed, device)
        run.loaders = {name: ProgressLoader(loader, f"seed {seed} {LABELS[name]}")
                       for name, loader in run.loaders.items()}
        batches = ", ".join(f"{LABELS[n]} {len(l)}" for n, l in run.loaders.items())
        print(f"Prepared in {(time.monotonic() - started) / 60:.1f} min. Batches per pass: {batches}", flush=True)
        return run

    prepare._reports_progress = True
    mb.prepare = prepare


def seed_status(seed, root=mb.ROOT):
    """One line on how far a seed's training has got."""
    import torch
    state_file = mb.output_root(root) / f"seed_{seed}" / mb.SEED_STATE
    if not state_file.exists():
        return f"seed {seed}: no completed epoch yet"
    state = torch.load(state_file, map_location="cpu", weights_only=False)  # this run's own file
    history = state["history"]
    minutes = sum(h["seconds"] for h in history) / len(history) / 60
    remaining = min(mb.MAX_EPOCHS - state["epoch"], mb.PATIENCE - state["since_best"])
    return (f"seed {seed}: {state['epoch']} epochs done, {minutes:.1f} min per epoch; best validation "
            f"account AP {state['best_ap']:.4f} at epoch {state['best_ap_epoch']}; "
            f"{state['since_best']}/{mb.PATIENCE} epochs without improvement; at most {remaining} more epochs "
            f"(~{remaining * minutes / 60:.1f} h) before this seed stops")


def main():
    install()
    mb.main()
    if len(sys.argv) > 1 and sys.argv[1] == "train" and "--seed" in sys.argv:
        print(seed_status(int(sys.argv[sys.argv.index("--seed") + 1])), flush=True)


if __name__ == "__main__":
    main()
