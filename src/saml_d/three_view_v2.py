"""
three_view_v2.py
----------------
Amendment 1 of the SAML-D three-view study (docs/SAML_D_THREE_VIEW.md, "Amendment 1"): the
registered study again with ONE change, the loss without a class weight.

The registered encoders and fusion heads train with binary cross-entropy whose positives are
weighted by negatives / positives (241 on SAML-D). The loss pilot
(docs/SAML_D_LOSS_PILOT_RESULTS_2026-11-17.md) showed that this weight held the BiLSTM and DirGINE
back. Here every encoder and every head trains with a positive weight of 1, for the five registered
seeds, in a new scope. three_view_v1 stays the registered result.

No registered file is edited (src/saml_d/encoders.py, src/saml_d/fusion.py and the B4E files they
import are hash-pinned). This module calls the registered functions and swaps only what the loss
receives:
    encoders   the trainers in src.saml_d.encoders read `pos_weight` from their module when they
               run; `unweighted_encoder()` swaps that name for one run (the pilot's mechanism)
    heads      src.eth_phish.fusion.train_head builds its criterion from `nn.BCEWithLogitsLoss`;
               `unweighted_head()` swaps that module's `nn` for a stand-in whose only difference is
               that this criterion receives a weight of 1
Every run records the weight the registered rule would have given and the weight it trained with.

Carried over from three_view_v1 and never retrained:
    MLM backbones   pretraining has no labels and no class weight. A semantic run starts from
                    v1's backbone of the same seed. If v1's backbone is not on disk, the registered
                    pretraining runs again for that seed. The run records which happened
    baselines       no baseline is part of the change; all 25 runs are copied, with their hashes

Outputs under results/saml_d/three_view_v2/, laid out as three_view_v1, plus
    encoders/<view>/seed_<s>/loss.json        the weight, written before the first training step
    encoders/<view>/seed_<s>/amendment.json   the run's seal
    baselines/copied_from_v1.json
    v2_vs_v1.csv, contrasts_v1_v2.csv, amendment_checks.json

Commands:
    prepare                check the v1 reference files, copy the v1 baselines, list the MLM backbones
    train VIEW --seed S    one encoder run; a completed run is skipped
    heads [--seed S]       every subset's head (for one seed, or all); completed ones are skipped
    analyze                the registered analysis on this scope, then v2 against v1 and the checks
    status                 what is complete
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eth_phish import fusion as b4e_fusion  # noqa: E402
from src.eth_phish import metrics as M  # noqa: E402
from src.provenance import atomic_json, json_hash, sha256  # noqa: E402
from src.saml_d import encoders as enc  # noqa: E402
from src.saml_d import fusion as fu  # noqa: E402

INPUTS = enc.INPUTS
V1_SCOPE = enc.SCOPE
SCOPE = ROOT / "results" / "saml_d" / "three_view_v2"
VIEWS, SEEDS = enc.VIEWS, enc.SEEDS
AMENDMENT = 1
LOSS = "unweighted"
# The final backup of three_view_v1 (docs/SAML_D_THREE_VIEW_RESULTS_2026-11-16.md) and the sha256 of
# its per_seed.csv (results/analysis/saml_d_review_2026-11-16/review.json).
V1_REVISION = "4cf8da4ead25a5fcdba2be7261b0fc02b2b38e30"
V1_PER_SEED_SHA256 = "d3d29c1a508955677cdbcc3c8502be4d0cec5a9b716461ca56cd99a0d217b880"
LOSS_RECORD, SEAL = "loss.json", "amendment.json"
BACKBONE, BACKBONE_NOTE = "mlm_backbone", "copied_from_three_view_v1.json"
BASELINE_NOTE = "copied_from_v1.json"
ENCODER_MODELS = tuple(f"encoder_{view}" for view in fu.LETTER.values())
COMPARED = ENCODER_MODELS + fu.SUBSETS
# Amendment checks on validation AP, v2 - v1 paired by seed: (model, the verdict that passes).
# U4 (the semantic encoder) is reported without a prediction: BERT was not piloted.
CHECKS = {"U2": ("encoder_temporal", "adds"), "U3": ("encoder_structural", "adds"),
          "U4": ("encoder_semantic", None), "U5": ("STG", "adds")}
# The loss pilot's unweighted seed-42 runs (docs/SAML_D_LOSS_PILOT_RESULTS_2026-11-17.md, printed to four
# decimals). The pilot's BiLSTM control reproduced its registered run exactly, so v2's seed-42 BiLSTM
# should reproduce the pilot's treatment (R2); DirGINE moved 0.036 between sessions, so it is reported only.
PILOT_VAL_AP = {"temporal": 0.7140, "structural": 0.8262}
R2_TOLERANCE = 0.005


def code_sha256():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def v2_config(view, config=None):
    """The registered configuration plus the amendment's two labels; nothing a trainer reads changes."""
    return {**(config or enc.CONFIG[view]), "amendment": AMENDMENT, "loss": LOSS}


# ── Encoders ─────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def unweighted_encoder(record_path):
    """Swap the name the registered trainers read for the loss weight. The stand-in returns 1 and
    writes, before the first training step, the weight the registered rule gives for the same
    labels. The name is restored on exit, also after an error."""
    saved = enc.pos_weight

    def weight(labels, device):
        registered = float(saved(labels, device))
        atomic_json(record_path, {"loss": LOSS, "pos_weight_used": 1.0, "registered_pos_weight": registered,
                                  "train_samples": int(len(labels)), "train_positives": int(np.asarray(labels).sum())})
        return torch.tensor(1.0, dtype=torch.float32, device=device)

    enc.pos_weight = weight
    try:
        yield
    finally:
        enc.pos_weight = saved


def backbone_files(directory):
    return {p.name: sha256(p) for p in sorted(Path(directory).iterdir()) if p.is_file() and p.name != BACKBONE_NOTE}


def has_backbone(directory):
    directory = Path(directory)
    return (directory / "config.json").exists() and any(
        (directory / name).exists() for name in ("model.safetensors", "pytorch_model.bin"))


def place_backbone(v1_scope, directory, seed, log=print):
    """Put v1's MLM backbone of this seed where the registered trainer looks for one, so it skips
    the pretraining. The copy carries a note with every file's sha256 and appears in one rename.
    Without a v1 backbone nothing is placed and the trainer pretrains as registered."""
    target = Path(directory) / BACKBONE
    if (target / "config.json").exists():
        return
    source = enc.run_dir(v1_scope, "semantic", seed) / BACKBONE
    if not has_backbone(source):
        log(f"semantic seed {seed}: no three_view_v1 MLM backbone at {source}; the registered pretraining runs again")
        return
    temporary = Path(directory) / f".{BACKBONE}.{uuid.uuid4().hex}.tmp"
    shutil.copytree(source, temporary)
    atomic_json(temporary / BACKBONE_NOTE, {"source": f"three_view_v1 semantic seed {seed}",
                                            "files": backbone_files(temporary)})
    if target.exists():                                   # a folder an interrupted pretraining left without a model
        shutil.rmtree(target)
    os.replace(temporary, target)
    log(f"semantic seed {seed}: MLM backbone of three_view_v1 reused (pretraining has no class weight)")


def backbone_record(directory):
    target = Path(directory) / BACKBONE
    files = backbone_files(target)
    note = target / BACKBONE_NOTE
    if not note.exists():
        return {"source": "pretrained_in_three_view_v2", "files": files}
    if read_json(note)["files"] != files:
        raise RuntimeError(f"{target} no longer matches the three_view_v1 backbone it was copied from")
    return {"source": "three_view_v1", "files": files}


def seal(directory, view, ident):
    """The run's amendment record, built from the loss record the stand-in wrote. A run without a
    loss record of weight 1 was not trained by this module and is refused."""
    directory = Path(directory)
    if not (directory / LOSS_RECORD).exists():
        raise RuntimeError(f"{directory}: no {LOSS_RECORD}; this run was not trained by the amendment module")
    loss = read_json(directory / LOSS_RECORD)
    if loss.get("pos_weight_used") != 1.0 or not loss.get("registered_pos_weight", 0.0) > 1.0:
        raise RuntimeError(f"{directory}: the loss received {loss.get('pos_weight_used')} "
                           f"(registered {loss.get('registered_pos_weight')})")
    if (directory / SEAL).exists():
        recorded = read_json(directory / SEAL)
        if recorded["identity"] != ident:
            raise RuntimeError(f"{directory / SEAL} belongs to a different configuration, input set or code version")
        return recorded
    result = read_json(directory / "results.json")
    record = {"amendment": AMENDMENT, "identity": ident, "module_sha256": code_sha256(), **loss,
              "best_epoch": result["best_epoch"], "epochs_run": len(result["history"]),
              "max_epochs": ident["config"]["max_epochs"], "val_ap": result["best_val_ap"]}
    if view == "semantic":
        record["mlm_backbone"] = backbone_record(directory)
    atomic_json(directory / SEAL, record)
    return record


def run_encoder(view, seed, inputs_dir=INPUTS, scope=SCOPE, v1_scope=V1_SCOPE, config=None, device=None, log=print):
    """One amended encoder run through the registered trainer. Returns its seal, or None when the
    run was already complete."""
    if view not in VIEWS:
        raise ValueError(f"Unknown view: {view}")
    cfg = v2_config(view, config)
    ident = enc.identity(view, seed, inputs_dir, cfg)
    directory = enc.run_dir(scope, view, seed)
    done = enc.completed(scope, view, seed, ident)
    if not done:
        directory.mkdir(parents=True, exist_ok=True)
        if view == "semantic":
            place_backbone(v1_scope, directory, seed, log)
        with unweighted_encoder(directory / LOSS_RECORD):
            enc.TRAINERS[view](seed, inputs_dir=inputs_dir, scope=scope, config=cfg, device=device, log=log)
    record = seal(directory, view, ident)
    return None if done else record


def encoder_done(scope, view, seed, inputs_dir=INPUTS, config=None):
    ident = enc.identity(view, seed, inputs_dir, v2_config(view, config))
    return enc.completed(scope, view, seed, ident) and (enc.run_dir(scope, view, seed) / SEAL).exists()


# ── Fusion heads ─────────────────────────────────────────────────────────────

class NNWithoutClassWeight:
    """Stands in for `torch.nn` inside src.eth_phish.fusion while a head trains. Every name
    resolves to torch.nn's, except that BCEWithLogitsLoss replaces the weight it is given by 1
    and notes the weight it was given."""

    def __init__(self, seen):
        self.seen = seen

    def __getattr__(self, name):
        return getattr(torch.nn, name)

    def BCEWithLogitsLoss(self, pos_weight=None, **kwargs):
        if pos_weight is None:
            raise RuntimeError("train_head passed no class weight: the amendment's swap no longer fits the head code")
        self.seen.append(float(pos_weight))
        return torch.nn.BCEWithLogitsLoss(pos_weight=torch.ones_like(pos_weight), **kwargs)


@contextlib.contextmanager
def unweighted_head():
    """Swap `nn` in the head's module for one head. Yields the list of weights train_head asked for."""
    saved, seen = b4e_fusion.nn, []
    b4e_fusion.nn = NNWithoutClassWeight(seen)
    try:
        yield seen
    finally:
        b4e_fusion.nn = saved


def heads(scope=SCOPE, subsets=fu.SUBSETS, seeds=SEEDS, device=None):
    """The registered heads loop (src.saml_d.fusion.heads) with the criterion's weight swapped.
    Files are written as the registered loop writes them, plus the loss fields in metrics.json."""
    scope = Path(scope)
    config_hash = json_hash(fu.HEAD)
    for seed in seeds:
        cache = {}
        for subset in subsets:
            directory = scope / "fusion" / subset / f"seed_{seed}"
            if (directory / "metrics.json").exists():
                recorded = read_json(directory / "metrics.json")
                if recorded["config_hash"] != config_hash or recorded.get("loss") != LOSS:
                    raise RuntimeError(f"{directory} was trained with a different head configuration or loss")
                continue
            for letter in subset:
                if letter not in cache:
                    if not (enc.run_dir(scope, fu.LETTER[letter], seed) / SEAL).exists():
                        raise RuntimeError(f"{fu.LETTER[letter]} seed {seed} is not a sealed three_view_v2 run; "
                                           "train it first")
                    cache[letter] = b4e_fusion.load_view(scope, fu.LETTER[letter], seed)
            data = b4e_fusion.assemble([cache[letter] for letter in subset])
            with unweighted_head() as seen:
                best, history = b4e_fusion.train_head(data, seed, cfg=fu.HEAD, device=device)
            if len(seen) != 1 or not seen[0] > 1.0:
                raise RuntimeError(f"head {subset} seed {seed}: expected one class weight above 1, saw {seen}")
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(directory / "predictions.npz",
                                **{f"{s}_scores": best[s].astype(np.float32) for s in ("val", "test")},
                                **{f"{s}_account_ids": data[s][0] for s in ("val", "test")},
                                **{f"{s}_labels": data[s][2] for s in ("val", "test")})
            atomic_json(directory / "metrics.json", {
                "val": M.alert_metrics(data["val"][2], best["val"]), "test": M.alert_metrics(data["test"][2], best["test"]),
                "selected": {"epoch": best["epoch"], "step": best["step"]}, "history": history,
                "config": fu.HEAD, "config_hash": config_hash, "amendment": AMENDMENT, "loss": LOSS,
                "pos_weight_used": 1.0, "registered_pos_weight": seen[0]})
            print(f"head {subset} seed {seed}: val AP {best['ap']:.4f}", flush=True)


# ── Carried over from three_view_v1 ──────────────────────────────────────────

def v1_frame(v1_scope=V1_SCOPE, expected_sha256=V1_PER_SEED_SHA256):
    """three_view_v1's per_seed.csv, refused unless it is the file the v1 results doc was written from."""
    path = Path(v1_scope) / "per_seed.csv"
    if not path.exists():
        raise RuntimeError(f"{path} is missing: restore three_view_v1's analysis files (revision {V1_REVISION[:8]})")
    found = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if found != expected_sha256:
        raise RuntimeError(f"{path} has sha256 {found}; the reported three_view_v1 results have {expected_sha256}")
    return pd.read_csv(path)


def baseline_files():
    return [f"{name}/seed_{seed}/{file}" for name in fu.BASELINES for seed in SEEDS
            for file in ("predictions.npz", "metrics.json")]


def copy_baselines(v1_scope=V1_SCOPE, scope=SCOPE, frame=None):
    """Copy v1's 25 baseline runs into this scope (the grid and the configuration too, when present)
    and record every file's sha256. With `frame` (v1's per_seed.csv), each copied run's AP must be
    the one v1 reported."""
    source, target = Path(v1_scope) / "baselines", Path(scope) / "baselines"
    missing = [f for f in baseline_files() if not (source / f).exists()]
    if missing:
        raise RuntimeError(f"three_view_v1 baselines missing under {source}: {missing[:4]}"
                           f"{' ...' if len(missing) > 4 else ''}")
    record = {}
    for file in baseline_files() + [f for f in ("xgb_grid.json", "config.json") if (source / f).exists()]:
        digest = sha256(source / file)
        destination = target / file
        if destination.exists():
            if sha256(destination) != digest:
                raise RuntimeError(f"{destination} differs from the three_view_v1 file it should be a copy of")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
            shutil.copyfile(source / file, temporary)
            os.replace(temporary, destination)
        record[file] = digest
    if frame is not None:
        reported = frame.set_index(["model", "seed", "split"])["ap"]
        for name in fu.BASELINES:
            for seed in SEEDS:
                metrics = read_json(target / name / f"seed_{seed}" / "metrics.json")
                for split in ("val", "test"):
                    if abs(metrics[split]["ap"] - reported[(name, seed, split)]) > 1e-12:
                        raise RuntimeError(f"baseline {name} seed {seed} {split}: AP {metrics[split]['ap']} is not "
                                           f"the {reported[(name, seed, split)]} that three_view_v1 reported")
    atomic_json(target / BASELINE_NOTE, {"source": "results/saml_d/three_view_v1/baselines",
                                         "v1_revision": V1_REVISION, "files": record})
    return record


def prepare(v1_scope=V1_SCOPE, scope=SCOPE, expected_sha256=V1_PER_SEED_SHA256):
    frame = v1_frame(v1_scope, expected_sha256)
    record = copy_baselines(v1_scope, scope, frame)
    print(f"three_view_v1 per_seed.csv verified; {len(record)} baseline files in {Path(scope) / 'baselines'}")
    reused = [seed for seed in SEEDS if has_backbone(enc.run_dir(v1_scope, "semantic", seed) / BACKBONE)]
    print(f"MLM backbones of three_view_v1 on disk: {len(reused)} of {len(SEEDS)} {reused}")
    for seed in SEEDS:
        if seed not in reused:
            print(f"  seed {seed}: no backbone, the registered MLM pretraining will run again (about 1.2 T4-hours)")
    return reused


# ── Analysis ─────────────────────────────────────────────────────────────────

def missing_runs(scope=SCOPE, inputs_dir=INPUTS):
    scope = Path(scope)
    out = [f"encoder {view} seed {seed}" for view in VIEWS for seed in SEEDS
           if not encoder_done(scope, view, seed, inputs_dir)]
    for subset in fu.SUBSETS:
        for seed in SEEDS:
            path = scope / "fusion" / subset / f"seed_{seed}" / "metrics.json"
            if not path.exists() or read_json(path).get("loss") != LOSS:
                out.append(f"head {subset} seed {seed}")
    if not (scope / "baselines" / BASELINE_NOTE).exists():
        out.append("baselines (run prepare)")
    return out


def ap_by_seed(frame, split):
    return frame[frame.split == split].pivot(index="seed", columns="model", values="ap").loc[list(SEEDS)]


def compare(v1, v2):
    """Each encoder and head: AP of v2 minus v1, paired by seed, on validation and test. The copied
    baselines must be identical in the two frames."""
    rows = []
    for split in ("val", "test"):
        a, b = ap_by_seed(v1, split), ap_by_seed(v2, split)
        for name in fu.BASELINES:
            if not np.allclose(a[name].to_numpy(), b[name].to_numpy(), rtol=0, atol=1e-12):
                raise RuntimeError(f"baseline {name} differs between three_view_v1 and three_view_v2 on {split}")
        for model in COMPARED:
            rows.append({"model": model, "split": split, "v1_mean": float(a[model].mean()),
                         "v2_mean": float(b[model].mean()), **M.paired((b[model] - a[model]).to_numpy())})
    return pd.DataFrame(rows)


def contrast_table(v1, v2):
    """The seven registered contrasts under v1 and under v2, side by side."""
    rows = []
    for split in ("test", "val"):
        first, second = fu.contrasts(v1, split), fu.contrasts(v2, split)
        for cid in fu.CONTRASTS:
            row = {"id": cid, "contrast": first[cid]["contrast"], "split": split}
            for label, c in (("v1", first[cid]), ("v2", second[cid])):
                row.update({f"{label}_mean": c["mean_delta"], f"{label}_ci95_low": c["ci95_low"],
                            f"{label}_ci95_high": c["ci95_high"], f"{label}_positive_seeds": c["positive_seeds"],
                            f"{label}_verdict": c["verdict"]})
            row["same_verdict"] = first[cid]["verdict"] == second[cid]["verdict"]
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate_amendment(scope, table, verdicts):
    scope = Path(scope)
    seals = {(view, seed): read_json(enc.run_dir(scope, view, seed) / SEAL) for view in VIEWS for seed in SEEDS}
    head_weights = [read_json(scope / "fusion" / subset / f"seed_{seed}" / "metrics.json")
                    for subset in fu.SUBSETS for seed in SEEDS]
    used = [s["pos_weight_used"] for s in seals.values()] + [h["pos_weight_used"] for h in head_weights]
    registered = [s["registered_pos_weight"] for s in seals.values()] + [h["registered_pos_weight"] for h in head_weights]
    checks = {"U1": {"statement": "every encoder and head trained with a positive weight of 1",
                     "runs": len(used), "registered_weight_min": min(registered), "registered_weight_max": max(registered),
                     "passed": bool(len(used) == len(VIEWS) * len(SEEDS) + len(fu.SUBSETS) * len(SEEDS)
                                    and all(w == 1.0 for w in used) and min(registered) > 1.0)}}
    val = table[table.split == "val"].set_index("model")
    for cid, (model, wanted) in CHECKS.items():
        row = {key: value.item() if hasattr(value, "item") else value for key, value in val.loc[model].items()}
        checks[cid] = {"statement": f"{model}: validation AP, v2 - v1, paired by seed"
                                    + (f" is '{wanted}'" if wanted else " (reported, no prediction)"), **row}
        if wanted:
            checks[cid]["passed"] = bool(row["verdict"] == wanted)
    temporal, structural = seals[("temporal", 42)]["val_ap"], seals[("structural", 42)]["val_ap"]
    checks["R2"] = {"statement": f"v2 BiLSTM seed 42 reproduces the pilot's unweighted run within {R2_TOLERANCE} "
                                 "validation AP (a miss means the environment differs; reported, not a stop)",
                    "v2": temporal, "pilot": PILOT_VAL_AP["temporal"], "gap": temporal - PILOT_VAL_AP["temporal"],
                    "passed": bool(abs(temporal - PILOT_VAL_AP["temporal"]) <= R2_TOLERANCE),
                    "structural_seed_42": {"v2": structural, "pilot": PILOT_VAL_AP["structural"],
                                           "gap": structural - PILOT_VAL_AP["structural"]}}
    test = verdicts[verdicts.split == "test"].set_index("id")
    readings = {cid: {"contrast": str(test.loc[cid, "contrast"]), "v1": str(test.loc[cid, "v1_verdict"]),
                      "v2": str(test.loc[cid, "v2_verdict"]),
                      "reading": "same under both losses" if bool(test.loc[cid, "same_verdict"])
                      else "depends on the training loss: report both"} for cid in fu.CONTRASTS}
    return {"checks": checks, "readings_test": readings,
            "at_epoch_limit": [f"{view} seed {seed}" for (view, seed), s in seals.items()
                               if s["best_epoch"] == s["max_epochs"]],
            "mlm_backbones": {str(seed): seals[("semantic", seed)]["mlm_backbone"]["source"] for seed in SEEDS},
            "note": "Amendment 1 of docs/SAML_D_THREE_VIEW.md. Post-hoc: the loss was changed after the test period "
                    "of three_view_v1 was read. three_view_v1 stays the registered result. Seed intervals only."}


def analyze(scope=SCOPE, v1_scope=V1_SCOPE, inputs=INPUTS, expected_sha256=V1_PER_SEED_SHA256):
    scope = Path(scope)
    missing = missing_runs(scope, inputs)
    if missing:
        raise RuntimeError(f"three_view_v2 is incomplete: {missing[:6]}{' ...' if len(missing) > 6 else ''}")
    v1 = v1_frame(v1_scope, expected_sha256)
    registered_checks = fu.analyze(scope=scope, inputs=inputs)       # the registered analysis, unchanged
    v2 = pd.read_csv(scope / "per_seed.csv")
    table, verdicts = compare(v1, v2), contrast_table(v1, v2)
    table.to_csv(scope / "v2_vs_v1.csv", index=False)
    verdicts.to_csv(scope / "contrasts_v1_v2.csv", index=False)
    amendment = evaluate_amendment(scope, table, verdicts)
    atomic_json(scope / "amendment_checks.json", amendment)

    print("\n===== Amendment 1: three_view_v2 (unweighted loss) against three_view_v1 =====")
    print("AP, v2 - v1, paired by seed (t 95% interval, 4 df):")
    for _, r in table.iterrows():
        print(f"  {r['split']:4s} {r['model']:18s} v1 {r['v1_mean']:.4f}  v2 {r['v2_mean']:.4f}  "
              f"delta {r['mean_delta']:+.4f} [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] "
              f"{r['positive_seeds']}/{r['n_seeds']} {r['verdict']}")
    print("Registered contrasts (AP):")
    for _, r in verdicts.iterrows():
        print(f"  {r['split']:4s} {r['id']} {r['contrast']:14s} "
              f"v1 {r['v1_mean']:+.4f} [{r['v1_ci95_low']:+.4f}, {r['v1_ci95_high']:+.4f}] {r['v1_verdict']:12s} | "
              f"v2 {r['v2_mean']:+.4f} [{r['v2_ci95_low']:+.4f}, {r['v2_ci95_high']:+.4f}] {r['v2_verdict']:12s} "
              f"{'same' if r['same_verdict'] else 'DIFFERS'}")
    for cid, check in amendment["checks"].items():
        outcome = "reported" if "passed" not in check else "PASSED" if check["passed"] else "FAILED"
        detail = (f"delta {check['mean_delta']:+.4f} [{check['ci95_low']:+.4f}, {check['ci95_high']:+.4f}], "
                  f"{check['verdict']}" if "mean_delta" in check
                  else f"v2 {check['v2']:.4f}, pilot {check['pilot']:.4f}, gap {check['gap']:+.4f}" if "gap" in check
                  else f"{check['runs']} runs")
        print(f"{cid} {check['statement']}: {detail} -> {outcome}")
    print("Registered checks re-evaluated on three_view_v2:",
          {cid: c.get("passed", c.get("verdict")) for cid, c in registered_checks.items()})
    print("Runs whose best epoch is the epoch limit:", amendment["at_epoch_limit"] or "none")
    print("MLM backbones:", amendment["mlm_backbones"])
    return amendment


def status(scope=SCOPE, inputs_dir=INPUTS):
    scope = Path(scope)
    for view in VIEWS:
        done = [seed for seed in SEEDS if encoder_done(scope, view, seed, inputs_dir)]
        print(f"{view}: {len(done)}/{len(SEEDS)} complete {done}")
    done = sum((scope / "fusion" / subset / f"seed_{seed}" / "metrics.json").exists()
               for subset in fu.SUBSETS for seed in SEEDS)
    print(f"fusion heads: {done}/{len(fu.SUBSETS) * len(SEEDS)} complete")
    print("baselines:", "copied from three_view_v1" if (scope / "baselines" / BASELINE_NOTE).exists() else "not copied")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "train", "heads", "analyze", "status"])
    parser.add_argument("view", nargs="?", choices=VIEWS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare()
    elif args.command == "status":
        status()
    elif args.command == "heads":
        heads(seeds=(args.seed,) if args.seed else SEEDS)
    elif args.command == "analyze":
        analyze()
    else:
        if args.view is None or args.seed is None:
            parser.error("train needs VIEW and --seed")
        import logging
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
        start = time.time()
        record = run_encoder(args.view, args.seed, log=lambda m: print(m, flush=True))
        if record is None:
            print(f"[{enc.stamp()}] {args.view} seed {args.seed}: already complete, skipped", flush=True)
        else:
            print(f"[{enc.stamp()}] DONE {args.view} seed {args.seed} in {(time.time() - start) / 60:.1f} min: "
                  f"positive weight {record['pos_weight_used']:.1f} (registered {record['registered_pos_weight']:.1f}), "
                  f"best epoch {record['best_epoch']} of {record['epochs_run']}, val AP {record['val_ap']:.4f}, "
                  f"embeddings saved", flush=True)


if __name__ == "__main__":
    main()
