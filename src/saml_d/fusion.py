"""
fusion.py
---------
Fusion heads and the registered analysis of the SAML-D three-view study
(docs/SAML_D_THREE_VIEW.md).

Heads: for every non-empty subset of {S, T, G}, the frozen 128-d embeddings of the same seed are
standardised (train statistics), concatenated and fed to the B4E head (src/eth_phish/fusion.py,
IBM-AML's concat_reference_v1): Linear(d, 128) - ReLU - Dropout(0.3) - Linear(128, 1), Adam with
weight decay 1e-5, learning rate 3e-4 with 100 warm-up steps, batch 512, at most 12 epochs
evaluated 4 times per epoch, stopping after 8 evaluations without a validation AP gain. The
evaluation with the best validation AP is kept; test is only scored.

The analysis also breaks recall in the top 1,000 down by typology, by role (receiver / sender) and
by whether the account was positive in an earlier period. typology.parquet is read here and
nowhere else; no model ever sees it. That breakdown is descriptive.

Commands:
    heads [--seed S]   train every subset's head (for one seed, or all); completed ones are skipped
    analyze            per-seed metrics, paired contrasts, registered checks, recall breakdown
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eth_phish import metrics as M  # noqa: E402
from src.eth_phish.fusion import HEAD, assemble, load_view, train_head  # noqa: E402
from src.provenance import atomic_json, json_hash  # noqa: E402
from src.saml_d.encoders import INPUTS, SCOPE, SEEDS, run_dir  # noqa: E402

LETTER = {"S": "semantic", "T": "temporal", "G": "structural"}
SUBSETS = tuple("".join(c) for n in (1, 2, 3) for c in itertools.combinations("STG", n))
BASELINES = ("xgb_hop", "xgb_own", "xgb_w30", "lr_hop", "count_n")
CONTRASTS = {                     # registered, test AP, paired by seed
    "C1": ("ST", "T"),            # primary: does symbolic encoding add over a numeric encoder of the same events?
    "C2": ("STG", "TG"),          # ... and once the graph is present?
    "C3": ("TG", "T"),            # does the graph add over the temporal view?
    "C4": ("STG", "ST"),          # does the graph add over both sequence views?
    "C5": ("STG", "xgb_hop"),     # the full fusion against the strongest tree (nominal pairing)
    "C6": ("S", "T"),             # representation alone (RQ1)
    "C7": ("STG", "G"),           # do the sequence views add anything once the graph is present?
}
A1_MIN_VAL_AP = 0.05
BUDGET = 1000


def heads(scope=SCOPE, subsets=SUBSETS, seeds=SEEDS, device=None):
    scope = Path(scope)
    config_hash = json_hash(HEAD)
    for seed in seeds:
        cache = {}
        for subset in subsets:
            directory = scope / "fusion" / subset / f"seed_{seed}"
            if (directory / "metrics.json").exists():
                if json.loads((directory / "metrics.json").read_text(encoding="utf-8"))["config_hash"] != config_hash:
                    raise RuntimeError(f"{directory} was trained with a different head configuration")
                continue
            for letter in subset:
                if letter not in cache:
                    cache[letter] = load_view(scope, LETTER[letter], seed)
            data = assemble([cache[letter] for letter in subset])
            best, history = train_head(data, seed, cfg=HEAD, device=device)
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(directory / "predictions.npz",
                                **{f"{s}_scores": best[s].astype(np.float32) for s in ("val", "test")},
                                **{f"{s}_account_ids": data[s][0] for s in ("val", "test")},
                                **{f"{s}_labels": data[s][2] for s in ("val", "test")})
            atomic_json(directory / "metrics.json", {
                "val": M.alert_metrics(data["val"][2], best["val"]), "test": M.alert_metrics(data["test"][2], best["test"]),
                "selected": {"epoch": best["epoch"], "step": best["step"]}, "history": history,
                "config": HEAD, "config_hash": config_hash})
            print(f"head {subset} seed {seed}: val AP {best['ap']:.4f}", flush=True)


# ── Analysis ─────────────────────────────────────────────────────────────────

def score_files(scope=SCOPE):
    """(model, seed) -> (file, kind). kind: 'encoder' (embeddings.npz with *_probs) or 'scores'."""
    scope = Path(scope)
    out = {}
    for seed in SEEDS:
        for view in LETTER.values():
            out[(f"encoder_{view}", seed)] = (run_dir(scope, view, seed) / "embeddings.npz", "encoder")
        for subset in SUBSETS:
            out[(subset, seed)] = (scope / "fusion" / subset / f"seed_{seed}" / "predictions.npz", "scores")
        for name in BASELINES:
            out[(name, seed)] = (scope / "baselines" / name / f"seed_{seed}" / "predictions.npz", "scores")
    return out


def per_seed_frame(scope=SCOPE):
    scope = Path(scope)
    rows = []
    for seed in SEEDS:
        for view in LETTER.values():
            m = json.loads((run_dir(scope, view, seed) / "results.json").read_text(encoding="utf-8"))["metrics"]
            rows += [{"model": f"encoder_{view}", "seed": seed, "split": s, **m[s]} for s in ("val", "test")]
        for subset in SUBSETS:
            m = json.loads((scope / "fusion" / subset / f"seed_{seed}" / "metrics.json").read_text(encoding="utf-8"))
            rows += [{"model": subset, "seed": seed, "split": s, **m[s]} for s in ("val", "test")]
        for name in BASELINES:
            m = json.loads((scope / "baselines" / name / f"seed_{seed}" / "metrics.json").read_text(encoding="utf-8"))
            rows += [{"model": name, "seed": seed, "split": s, **m[s]} for s in ("val", "test")]
    return pd.DataFrame(rows)


def contrasts(frame, split="test", metric="ap"):
    out = {}
    pivot = frame[frame.split == split].pivot(index="seed", columns="model", values=metric).loc[list(SEEDS)]
    for cid, (left, right) in CONTRASTS.items():
        out[cid] = {"contrast": f"{left} - {right}", **M.paired((pivot[left] - pivot[right]).to_numpy())}
    return out


def evaluate_checks(frame, test_contrasts):
    val = frame[frame.split == "val"].groupby("model")["ap"].mean()
    encoders = {v: float(val[f"encoder_{v}"]) for v in LETTER.values()}
    checks = {"A1": {"encoder_val_ap": encoders, "threshold": A1_MIN_VAL_AP,
                     "passed": all(ap >= A1_MIN_VAL_AP for ap in encoders.values())}}
    c1 = test_contrasts["C1"]
    checks["R1"] = {"C1": c1["contrast"], "verdict": c1["verdict"],
                    "reading": {"adds": "the symbolic view adds over a numeric encoder of the same events",
                                "not detected": "no symbolic gain over a numeric encoder of the same events",
                                "hurts": "the numeric encoder of the same events is better"}[c1["verdict"]]}
    test = frame[frame.split == "test"].groupby("model")["ap"].mean()
    checks["P1"] = {"statement": "standalone T head >= standalone S head (test AP)",
                    "T": float(test["T"]), "S": float(test["S"]), "passed": bool(test["T"] >= test["S"])}
    checks["P2"] = {"statement": "C3 (TG - T) adds", "verdict": test_contrasts["C3"]["verdict"],
                    "passed": test_contrasts["C3"]["verdict"] == "adds"}
    checks["P3"] = {"statement": "C5 (STG - xgb_hop) is not 'adds'", "verdict": test_contrasts["C5"]["verdict"],
                    "passed": test_contrasts["C5"]["verdict"] != "adds"}
    checks["P4"] = {"statement": "C7 (STG - G) is not 'adds'", "verdict": test_contrasts["C7"]["verdict"],
                    "passed": test_contrasts["C7"]["verdict"] != "adds"}
    return checks


def typology_group(name):
    if not name:
        return ""
    return "behavioural_change" if name.startswith("Behavioural") else "structure"


def recall_breakdown(scope=SCOPE, inputs=INPUTS, budget=BUDGET):
    """Recall in the top `budget` per model, seed and split, by typology, group, role and recurrence."""
    meta = pd.read_parquet(Path(inputs) / "typology.parquet").set_index("sample_id")
    rows = []
    for (model, seed), (path, kind) in score_files(scope).items():
        data = np.load(path)
        for split in ("val", "test"):
            ids = data[f"{split}_account_ids"]
            scores = data[f"{split}_probs"] if kind == "encoder" else data[f"{split}_scores"]
            hit = np.zeros(len(ids), dtype=bool)
            hit[M.top_k(scores, budget)] = True
            m = meta.loc[ids]
            if not np.array_equal(m["label"].to_numpy(), np.asarray(data[f"{split}_labels"]).astype(np.int8)):
                raise RuntimeError(f"{path}: labels disagree with typology.parquet")
            pos = m["label"].to_numpy() == 1
            frame = pd.DataFrame({"hit": hit[pos], "typology": m["typology"].to_numpy()[pos],
                                  "role_receiver": m["role_receiver"].to_numpy()[pos],
                                  "role_sender": m["role_sender"].to_numpy()[pos],
                                  "prior_positive": m["prior_positive"].to_numpy()[pos]})
            frame["group"] = frame["typology"].map(typology_group)
            for by in ("typology", "group", "role_receiver", "role_sender", "prior_positive"):
                for value, g in frame.groupby(by):
                    rows.append({"model": model, "seed": seed, "split": split, "by": by, "value": str(value),
                                 "positives": len(g), "recall": float(g["hit"].mean())})
    return pd.DataFrame(rows)


def analyze(scope=SCOPE, inputs=INPUTS):
    scope = Path(scope)
    frame = per_seed_frame(scope)
    frame.to_csv(scope / "per_seed.csv", index=False)
    cols = ["ap", "roc_auc", "p_at_100", "p_at_500", "r_at_1000"]
    summary = frame.groupby(["split", "model"])[cols].agg(["mean", "std"])
    summary.to_csv(scope / "summary.csv")
    test_c, val_c = contrasts(frame, "test"), contrasts(frame, "val")
    pd.DataFrame([{"id": k, "split": s, **v} for s, c in (("test", test_c), ("val", val_c)) for k, v in c.items()]
                 ).to_csv(scope / "contrasts.csv", index=False)
    checks = evaluate_checks(frame, test_c)
    breakdown = recall_breakdown(scope, inputs)
    breakdown.to_csv(scope / "recall_breakdown.csv", index=False)
    (breakdown.groupby(["split", "by", "value", "model"])[["positives", "recall"]].mean()
     .to_csv(scope / "recall_breakdown_summary.csv"))
    atomic_json(scope / "checks.json", {"checks": checks, "contrasts_test": test_c, "contrasts_val": val_c,
                                        "note": "Registered in docs/SAML_D_THREE_VIEW.md. Seed intervals only."})
    pd.set_option("display.width", 220)
    print(summary.loc["test"].round(4).to_string())
    print(json.dumps({"contrasts_test": test_c, "checks": checks}, indent=1, default=float))
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["heads", "analyze"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args(argv)
    if args.command == "heads":
        heads(seeds=(args.seed,) if args.seed else SEEDS)
    else:
        analyze()


if __name__ == "__main__":
    main()
