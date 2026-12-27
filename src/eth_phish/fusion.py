"""
fusion.py
---------
Fusion heads and the registered analysis of the B4E three-view study
(docs/ETH_PHISH_THREE_VIEW.md).

Heads: for every non-empty subset of {S, T, G}, the frozen 128-d embeddings of the same seed
are standardised (train statistics), concatenated and fed to the head of IBM-AML's
concat_reference_v1: Linear(d, 128) - ReLU - Dropout(0.3) - Linear(128, 1), Adam with weight
decay 1e-5, learning rate 3e-4 with 100 warm-up steps, batch 512, at most 12 epochs evaluated
4 times per epoch, stopping after 8 evaluations without a validation AP gain. The evaluation
with the best validation AP is kept; test is only scored.

Commands:
    heads [--seed S]   train every subset's head (for one seed, or all); completed ones are skipped
    analyze            per-seed metrics, paired contrasts, registered checks -> summary files
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eth_phish import metrics as M  # noqa: E402
from src.eth_phish.encoders import SCOPE, SEEDS, run_dir  # noqa: E402
from src.provenance import atomic_json, json_hash, sha256  # noqa: E402

LETTER = {"S": "semantic", "T": "temporal", "G": "structural"}
SUBSETS = tuple("".join(c) for n in (1, 2, 3) for c in itertools.combinations("STG", n))
HEAD = dict(hidden=128, dropout=0.3, lr=3e-4, warmup_steps=100, weight_decay=1e-5, batch_size=512,
            max_epochs=12, evals_per_epoch=4, patience_evals=8)
CONTRASTS = {                     # registered, test AP, paired by seed
    "C1": ("ST", "T"),            # U2: does the symbolic view add over a numeric encoder of the same events?
    "C2": ("STG", "TG"),          # ... and once the graph is present?
    "C3": ("TG", "T"),            # does the graph add over the temporal view?
    "C4": ("STG", "ST"),          # does the graph add over both sequence views?
    "C5": ("STG", "xgb_full"),    # the full fusion against the strongest tree (nominal pairing)
    "C6": ("S", "T"),             # representation alone (RQ1)
}
A1_MIN_VAL_AP = 0.05
SPLITS = ("train", "val", "test")


def load_view(scope, view, seed):
    directory = run_dir(scope, view, seed)
    result = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    if sha256(directory / "embeddings.npz") != result["embeddings_sha256"]:
        raise RuntimeError(f"{directory}: embeddings.npz does not match results.json")
    data = np.load(directory / "embeddings.npz")
    return {s: (data[f"{s}_account_ids"], data[f"{s}_embeddings"], data[f"{s}_labels"]) for s in SPLITS}


def assemble(views):
    """Concatenate standardised view embeddings, after checking every view lists the same accounts."""
    out = {}
    for split in SPLITS:
        ids, labels = views[0][split][0], views[0][split][2]
        for v in views[1:]:
            if not (np.array_equal(v[split][0], ids) and np.array_equal(v[split][2], labels)):
                raise ValueError(f"Views disagree on the {split} accounts or labels")
        out[split] = [ids, [v[split][1] for v in views], labels]
    for k in range(len(views)):
        train = out["train"][1][k]
        mean, std = train.mean(0), train.std(0)
        std = np.where(std < 1e-8, 1.0, std)
        for split in SPLITS:
            out[split][1][k] = (out[split][1][k] - mean) / std
    return {s: (out[s][0], np.concatenate(out[s][1], axis=1).astype(np.float32), out[s][2]) for s in SPLITS}


class Head(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_head(data, seed, cfg=None, device=None):
    """Returns validation and test probabilities at the evaluation with the best validation AP."""
    cfg = cfg or HEAD                    # read at call time: the hash heads() records must match
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    x_tr, y_tr = torch.from_numpy(data["train"][1]), torch.from_numpy(data["train"][2].astype(np.float32))
    model = Head(x_tr.shape[1], cfg["hidden"], cfg["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / cfg["warmup_steps"]))
    n_pos = float(y_tr.sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y_tr) - n_pos) / max(n_pos, 1.0), device=device))
    steps = int(np.ceil(len(y_tr) / cfg["batch_size"]))
    eval_at = set(np.linspace(steps / cfg["evals_per_epoch"], steps, cfg["evals_per_epoch"]).round().astype(int))
    generator = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def score(split):
        model.eval()
        x = torch.from_numpy(data[split][1]).to(device)
        probs = torch.cat([torch.sigmoid(model(x[i:i + 65536])) for i in range(0, len(x), 65536)])
        model.train()
        return probs.cpu().numpy()

    best = {"ap": -1.0}
    stale, history = 0, []
    for epoch in range(1, cfg["max_epochs"] + 1):
        order = torch.randperm(len(y_tr), generator=generator)
        for step in range(1, steps + 1):
            idx = order[(step - 1) * cfg["batch_size"]: step * cfg["batch_size"]]
            optimizer.zero_grad()
            loss = criterion(model(x_tr[idx].to(device)), y_tr[idx].to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
            if step in eval_at:
                val = score("val")
                ap = M.average_precision(data["val"][2], val)
                history.append({"epoch": epoch, "step": step, "val_ap": ap})
                if ap > best["ap"]:
                    best = {"ap": ap, "epoch": epoch, "step": step, "val": val, "test": score("test")}
                    stale = 0
                else:
                    stale += 1
                if stale >= cfg["patience_evals"]:
                    return best, history
    return best, history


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
        for name in ("xgb_full", "xgb_w30", "rf", "lr"):
            m = json.loads((scope / "baselines" / name / f"seed_{seed}" / "metrics.json").read_text(encoding="utf-8"))
            rows += [{"model": name, "seed": seed, "split": s, **m[s]} for s in ("val", "test")]
    return pd.DataFrame(rows)


def contrasts(frame, split="test", metric="ap"):
    out = {}
    pivot = frame[frame.split == split].pivot(index="seed", columns="model", values=metric).loc[list(SEEDS)]
    for cid, (left, right) in CONTRASTS.items():
        out[cid] = {"contrast": f"{left} - {right}", **M.paired((pivot[left] - pivot[right]).to_numpy())}
    return out


def evaluate_checks(frame, test_contrasts, fit_path=None):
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
    checks["P3"] = {"statement": "C5 (STG - xgb_full) is not 'adds'", "verdict": test_contrasts["C5"]["verdict"],
                    "passed": test_contrasts["C5"]["verdict"] != "adds"}
    if fit_path is not None and Path(fit_path).exists():
        fit = json.loads(Path(fit_path).read_text(encoding="utf-8"))["feasibility_population_60_20_20"]
        ratio = fit["time_only"]["val_ap_mean"] / fit["val_prevalence"]
        checks["A3"] = {"time_only_val_ap": fit["time_only"]["val_ap_mean"], "val_prevalence": fit["val_prevalence"],
                        "ratio": ratio, "passed": ratio <= 2.0}
    return checks


def analyze(scope=SCOPE):
    scope = Path(scope)
    frame = per_seed_frame(scope)
    frame.to_csv(scope / "per_seed.csv", index=False)
    cols = ["ap", "roc_auc", "p_at_100", "p_at_500", "r_at_1000"]
    summary = frame.groupby(["split", "model"])[cols].agg(["mean", "std"])
    summary.to_csv(scope / "summary.csv")
    test_c, val_c = contrasts(frame, "test"), contrasts(frame, "val")
    pd.DataFrame([{"id": k, "split": s, **v} for s, c in (("test", test_c), ("val", val_c)) for k, v in c.items()]
                 ).to_csv(scope / "contrasts.csv", index=False)
    checks = evaluate_checks(frame, test_c, ROOT / "results" / "eth_phish" / "dataset_fit" / "fit.json")
    atomic_json(scope / "checks.json", {"checks": checks, "contrasts_test": test_c, "contrasts_val": val_c,
                                        "note": "Registered in docs/ETH_PHISH_THREE_VIEW.md. Seed intervals only."})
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
