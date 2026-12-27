"""
loss_pilot.py
-------------
Loss pilot for the SAML-D encoders, registered in docs/SAML_D_LOSS_PILOT.md.

The registered encoders train with binary cross-entropy whose positives are weighted by
negatives / positives (241 on SAML-D). The pipeline audit (docs/SAML_D_PIPELINE_AUDIT_2026-11-16.md)
found the encoders under-fitted and, on a tabular network, that this weight alone costs 0.14
validation AP. This pilot asks whether the same holds for the encoders themselves.

For the temporal (BiLSTM) and structural (DirGINE) views and seed 42 it trains
    weighted     the registered loss (control), re-run in the pilot's own session
    unweighted   the same loss with a positive weight of 1 (treatment)
through the REGISTERED training functions, src.saml_d.encoders.train_temporal and
train_structural. Those functions read `pos_weight` and `SPLITS` from their module when they run;
`patched()` swaps those names for one run and restores them, so nothing else differs from the
registered code and the registered files keep their recorded hash. Train and validation only: the
test sequences cannot be loaded and no snapshot may contain a test period (both guarded).

Outputs under results/saml_d/loss_pilot_v1/:
    <loss>/encoders/<view>/seed_42/results.json   as the registered runs write it (train, val)
    <loss>/encoders/<view>/seed_42/pilot.json     the weight the loss received and the read-out
    summary.json                                   the registered checks and the decision
Embeddings, the best state and the best validation predictions are deleted once a run is
recorded: the pilot reads validation AP only, and any rerun belongs to a new scope.

Commands:
    train <view> <loss>
    status
    summarize
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import atomic_json  # noqa: E402
from src.saml_d import encoders as enc  # noqa: E402

INPUTS = enc.INPUTS
SCOPE = ROOT / "results" / "saml_d" / "loss_pilot_v1"
VIEWS = ("temporal", "structural")
LOSSES = ("weighted", "unweighted")          # control first
SEED = 42
PILOT_SPLITS = ("train", "val")
MIN_GAIN = 0.05                               # registered margin on validation AP
CHECKS = {"L1": "temporal", "L2": "structural"}
# Own-head validation AP of the registered seed-42 runs (results/saml_d/three_view_v1), for comparison.
REGISTERED_VAL_AP = {"temporal": 0.3340, "structural": 0.6318}
HEAVY = ("embeddings.npz", "best_val.npz", "best_state.pt", "checkpoint.pt")
DECISIONS = {
    2: "both views improve: propose Amendment 1 (the unweighted loss for every encoder and head, scope three_view_v2)",
    1: "one view improves: report the pilot; no rerun follows automatically",
    0: "neither view improves: report three_view_v1 with the audit as a stated limit",
}


def code_sha256():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run_dir(scope, view, loss, seed=SEED):
    return enc.run_dir(Path(scope) / loss, view, seed)


def pilot_config(view, loss, config=None):
    return {**(config or enc.CONFIG[view]), "pilot_loss": loss, "pilot_splits": list(PILOT_SPLITS)}


@contextlib.contextmanager
def patched(loss, inputs_dir=INPUTS):
    """Swap the names the registered training functions read at call time: the loss weight, the list
    of splits, and two loaders that now refuse the test period. Yields a dict that records the
    weight the loss received. Everything is restored on exit, also after an error."""
    if loss not in LOSSES:
        raise ValueError(f"Unknown loss: {loss}")
    split_config = json.loads((Path(inputs_dir) / "split_config.json").read_text(encoding="utf-8"))
    test_periods = set(split_config["sample_periods"]["test"])
    saved = {name: getattr(enc, name) for name in ("pos_weight", "SPLITS", "load_sequences", "snapshot")}
    used = {}

    def weight(labels, device):
        value = (saved["pos_weight"](labels, device) if loss == "weighted"
                 else torch.tensor(1.0, dtype=torch.float32, device=device))
        used["pos_weight"] = float(value)
        return value

    def sequences(directory, split):
        if split not in PILOT_SPLITS:
            raise RuntimeError(f"The loss pilot must not load the {split} sequences")
        return saved["load_sequences"](directory, split)

    def snapshot(edges, periods, num_accounts, scaler=None):
        if test_periods & set(periods):
            raise RuntimeError("The loss pilot must not build a snapshot of a test period")
        return saved["snapshot"](edges, periods, num_accounts, scaler)

    enc.pos_weight, enc.SPLITS, enc.load_sequences, enc.snapshot = weight, PILOT_SPLITS, sequences, snapshot
    try:
        yield used
    finally:
        for name, value in saved.items():
            setattr(enc, name, value)


def run(view, loss, inputs_dir=INPUTS, scope=SCOPE, config=None, device=None, log=print):
    """One pilot run. Returns its record, or None when it is already recorded."""
    if view not in VIEWS:
        raise ValueError(f"The pilot covers {VIEWS}, not {view}")
    cfg = pilot_config(view, loss, config)
    directory = run_dir(scope, view, loss)
    record = directory / "pilot.json"
    ident = enc.identity(view, SEED, inputs_dir, cfg)
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8"))["identity"] != ident:
            raise RuntimeError(f"{directory} was produced by a different configuration, input set or code version")
        return None
    with patched(loss, inputs_dir) as used:
        enc.TRAINERS[view](SEED, inputs_dir=inputs_dir, scope=Path(scope) / loss, config=cfg, device=device, log=log)
    result = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    if set(result["metrics"]) != set(PILOT_SPLITS):
        raise RuntimeError(f"{directory}: scored {sorted(result['metrics'])}, the pilot allows {PILOT_SPLITS} only")
    received = used.get("pos_weight")
    if received is None or (loss == "unweighted" and received != 1.0) or (loss == "weighted" and not received > 1.0):
        raise RuntimeError(f"{view} {loss}: the loss received a positive weight of {received}")
    atomic_json(record, {
        "identity": ident, "pilot_code_sha256": code_sha256(), "view": view, "loss": loss, "seed": SEED,
        "pos_weight_used": received, "best_epoch": result["best_epoch"], "epochs_run": len(result["history"]),
        "val_ap": result["best_val_ap"], "train_ap": result["metrics"]["train"]["ap"],
        "val": result["metrics"]["val"], "history": result["history"]})
    for name in HEAVY:
        (directory / name).unlink(missing_ok=True)
    return json.loads(record.read_text(encoding="utf-8"))


def records(scope=SCOPE):
    out = {}
    for view in VIEWS:
        for loss in LOSSES:
            path = run_dir(scope, view, loss) / "pilot.json"
            if path.exists():
                out[(view, loss)] = json.loads(path.read_text(encoding="utf-8"))
    return out


def status(scope=SCOPE):
    done = records(scope)
    for view in VIEWS:
        for loss in LOSSES:
            row = done.get((view, loss))
            print(f"{view:10s} {loss:10s} " + (f"val AP {row['val_ap']:.4f}, best epoch {row['best_epoch']} of "
                                               f"{row['epochs_run']}" if row else "not run"))
    return len(done)


def summarize(scope=SCOPE):
    done = records(scope)
    missing = [f"{view} {loss}" for view in VIEWS for loss in LOSSES if (view, loss) not in done]
    if missing:
        raise RuntimeError(f"Runs missing: {missing}")
    checks = {}
    for cid, view in CHECKS.items():
        control, treatment = done[(view, "weighted")], done[(view, "unweighted")]
        gain = treatment["val_ap"] - control["val_ap"]
        checks[cid] = {
            "statement": f"{view}: validation AP, unweighted - weighted >= {MIN_GAIN}",
            "weighted": control["val_ap"], "unweighted": treatment["val_ap"], "gain": gain,
            "passed": bool(gain >= MIN_GAIN), "registered_seed_42_run": REGISTERED_VAL_AP[view],
            "train_ap": {"weighted": control["train_ap"], "unweighted": treatment["train_ap"]},
            "best_epoch_of_epochs_run": {"weighted": [control["best_epoch"], control["epochs_run"]],
                                         "unweighted": [treatment["best_epoch"], treatment["epochs_run"]]}}
    summary = {"registration": "docs/SAML_D_LOSS_PILOT.md", "seed": SEED, "scored_on": list(PILOT_SPLITS),
               "min_gain": MIN_GAIN, "checks": checks,
               "decision": DECISIONS[sum(c["passed"] for c in checks.values())],
               "note": "One seed, validation only, exploratory. three_view_v1 stays the registered result."}
    atomic_json(Path(scope) / "summary.json", summary)
    for cid, c in checks.items():
        print(f"{cid} {c['statement']}: weighted {c['weighted']:.4f}, unweighted {c['unweighted']:.4f}, "
              f"gain {c['gain']:+.4f} -> {'PASSED' if c['passed'] else 'FAILED'} "
              f"(registered seed-42 run: {c['registered_seed_42_run']:.4f})")
    print("Decision:", summary["decision"])
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "status", "summarize"])
    parser.add_argument("view", nargs="?", choices=VIEWS)
    parser.add_argument("loss", nargs="?", choices=LOSSES)
    args = parser.parse_args(argv)
    if args.command == "status":
        status()
    elif args.command == "summarize":
        summarize()
    else:
        if args.view is None or args.loss is None:
            parser.error("train needs VIEW and LOSS")
        start = time.time()
        record = run(args.view, args.loss, log=lambda m: print(m, flush=True))
        if record is None:
            print(f"[{enc.stamp()}] {args.view} {args.loss}: already recorded, skipped", flush=True)
        else:
            print(f"[{enc.stamp()}] DONE {args.view} {args.loss} in {(time.time() - start) / 60:.1f} min: "
                  f"positive weight {record['pos_weight_used']:.1f}, best epoch {record['best_epoch']} of "
                  f"{record['epochs_run']}, val AP {record['val_ap']:.4f}, train AP {record['train_ap']:.4f}",
                  flush=True)


if __name__ == "__main__":
    main()
