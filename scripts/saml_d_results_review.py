r"""
saml_d_results_review.py
------------------------
Independent check and descriptive follow-up of the SAML-D three-view results
(docs/SAML_D_THREE_VIEW.md, registered c6d687c). Nothing here is registered and nothing here
changes a registered outcome.

  check       per_seed.csv is complete; every fusion head and baseline is rescored from its saved
              predictions and compared with per_seed.csv; labels and account ids are identical in
              every prediction file; the seven registered contrasts are recomputed from
              per_seed.csv and compared with contrasts.csv. The encoders' own heads are not
              rescored (their scores live in the 13 GB embedding exports).
  contrasts   descriptive paired contrasts (t 95% interval over the five seeds, 4 df), test and
              validation, with the registered wording rule.
  recall      recall in the top 1,000 by typology group, role, recurrence and typology (mean over
              seeds), read from recall_breakdown_summary.csv.
  bootstrap   how the test contrasts move when the test accounts are resampled, not only the
              training seeds. "accounts": resample test samples with replacement within each
              class (prevalence fixed), trained models fixed. "both": also resample the five
              seeds, paired by index. Conditions: the observed test accounts treated as
              independent within class; no retraining or reselection; five seeds. "share > 0" is
              the fraction of resamples above zero, not a probability. AP uses sklearn's tie
              handling (one step per distinct score) with the bootstrap counts as weights.

Writes, to --out (default results/analysis/saml_d_review_2026-11-16/): review.json,
descriptive_contrasts.csv, recall_by_group.csv, bootstrap_test.json and bootstrap_test.npz (refuses
to overwrite the bootstrap files). The same code checks Amendment 1's scope (three_view_v2), whose
baselines are copies of v1's.

Usage:
    .\.venv310\Scripts\python.exe scripts/saml_d_results_review.py --scope <three_view_v1> [--bootstrap 1000]
    .\.venv310\Scripts\python.exe scripts/saml_d_results_review.py --scope results/saml_d/three_view_v2         --out results/analysis/saml_d_v2_review_2026-11-20 --bootstrap 1000
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.eth_phish import metrics as M  # noqa: E402
from src.provenance import atomic_json, sha256  # noqa: E402

OUT = ROOT_DIR / "results" / "analysis" / "saml_d_review_2026-11-16"
SEEDS = (42, 123, 456, 256, 789)
HEADS = ("S", "T", "G", "ST", "SG", "TG", "STG")
BASE = ("xgb_hop", "xgb_own", "xgb_w30", "lr_hop", "count_n")
ENCODERS = ("encoder_semantic", "encoder_temporal", "encoder_structural")
REGISTERED = {
    "C1": ("ST", "T"), "C2": ("STG", "TG"), "C3": ("TG", "T"), "C4": ("STG", "ST"),
    "C5": ("STG", "xgb_hop"), "C6": ("S", "T"), "C7": ("STG", "G"),
}
DESCRIPTIVE = {
    "D1": ("SG", "G", "Does S add to G?"),
    "D2": ("TG", "G", "Does T add to G?"),
    "D3": ("STG", "SG", "Does T add once S and G are present?"),
    "D4": ("ST", "S", "Does T add to S?"),
    "D5": ("SG", "S", "Does G add to S?"),
    "D6": ("STG", "xgb_own", "Full fusion against the own-activity tree (no hop)"),
    "D7": ("G", "xgb_own", "Graph view alone against the own-activity tree"),
    "D8": ("ST", "xgb_w30", "Both sequence views against a tree on the same 30 events"),
    "D9": ("S", "xgb_w30", "S against a tree on the same 30 events"),
    "D10": ("T", "xgb_w30", "T against a tree on the same 30 events"),
    "D11": ("STG", "lr_hop", "Full fusion against logistic regression (own + hop)"),
    "D12": ("xgb_hop", "xgb_own", "What one hop adds to the tree"),
    "D13": ("SG", "xgb_hop", "Best fusion mean against the one-hop tree"),
    "D14": ("xgb_own", "xgb_w30", "Whole window against the last 30 events, same tree"),
    "D15": ("TG", "xgb_hop", "T + G fusion against the one-hop tree"),
}
METRICS = ("ap", "roc_auc", "p_at_100", "p_at_500", "p_at_1000", "r_at_1000")
RNG_SEED = 20261116


def paired(deltas):
    d = np.asarray(deltas, dtype=np.float64)
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / np.sqrt(n)
    low, high = mean - half, mean + half
    verdict = "adds" if low > 0 else "hurts" if high < 0 else "not detected"
    return {"n_seeds": n, "positive_seeds": int((d > 0).sum()), "mean_delta": mean, "sd": sd,
            "ci95_low": low, "ci95_high": high, "verdict": verdict}


def prediction_file(scope, model, seed):
    kind = "fusion" if model in HEADS else "baselines"
    return scope / kind / model / f"seed_{seed}" / "predictions.npz"


def check(scope, frame):
    counts = frame.groupby(["model", "split"]).size()
    expected = {(m, s) for m in HEADS + BASE + ENCODERS for s in ("val", "test")}
    complete = set(counts.index) == expected and bool((counts == len(SEEDS)).all())
    indexed = frame.set_index(["model", "seed", "split"])
    worst = {k: 0.0 for k in METRICS}
    reference, files, dtypes = {}, 0, {}
    for model in HEADS + BASE:
        for seed in SEEDS:
            z = np.load(prediction_file(scope, model, seed))
            dtypes[model] = str(z["test_scores"].dtype)
            for split in ("val", "test"):
                ids, labels = z[f"{split}_account_ids"], z[f"{split}_labels"]
                if split not in reference:
                    reference[split] = (ids.copy(), labels.copy())
                if not (np.array_equal(ids, reference[split][0]) and np.array_equal(labels, reference[split][1])):
                    raise RuntimeError(f"{model} seed {seed} {split}: ids or labels differ from the first file")
                got = M.alert_metrics(labels, z[f"{split}_scores"])
                row = indexed.loc[(model, seed, split)]
                for k in METRICS:
                    worst[k] = max(worst[k], abs(got[k] - float(row[k])))
            files += 1
    saved = pd.read_csv(scope / "contrasts.csv").set_index(["id", "split"])
    contrast_gap = 0.0
    for split in ("test", "val"):
        pivot = frame[frame.split == split].pivot(index="seed", columns="model", values="ap").loc[list(SEEDS)]
        for cid, (left, right) in REGISTERED.items():
            mine = paired((pivot[left] - pivot[right]).to_numpy())
            row = saved.loc[(cid, split)]
            if mine["verdict"] != row["verdict"]:
                raise RuntimeError(f"{cid} {split}: verdict {mine['verdict']} != saved {row['verdict']}")
            for k in ("mean_delta", "ci95_low", "ci95_high"):
                contrast_gap = max(contrast_gap, abs(mine[k] - float(row[k])))
    return {"per_seed_complete": complete, "prediction_files_rescored": files,
            "max_abs_gap_vs_per_seed": worst, "score_dtype": dtypes,
            "ids_and_labels_identical_across_files": True,
            "test_positives": int(reference["test"][1].sum()), "test_n": int(len(reference["test"][1])),
            "val_positives": int(reference["val"][1].sum()), "val_n": int(len(reference["val"][1])),
            "registered_contrasts_max_abs_gap": contrast_gap, "registered_verdicts_match": True}


def descriptive(frame):
    rows = []
    for split in ("test", "val"):
        pivot = frame[frame.split == split].pivot(index="seed", columns="model", values="ap").loc[list(SEEDS)]
        for cid, (left, right, question) in DESCRIPTIVE.items():
            rows.append({"id": cid, "split": split, "contrast": f"{left} - {right}", "question": question,
                         **paired((pivot[left] - pivot[right]).to_numpy())})
    return pd.DataFrame(rows)


def recall_tables(scope):
    summary = pd.read_csv(scope / "recall_breakdown_summary.csv")
    return summary[summary.split == "test"].pivot_table(index=["by", "value", "positives"], columns="model",
                                                       values="recall").reset_index()


def prepare(scores, labels):
    """Rank once. AP only needs, per positive, the weighted counts at the end of its tie group."""
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    group_end = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])       # last index of each tie group
    positions = np.flatnonzero(np.asarray(labels)[order] == 1)               # ranks of the positives
    ends = group_end[np.searchsorted(group_end, positions)]                  # each positive's group end
    upto = np.searchsorted(positions, ends, side="right") - 1                # last positive at or before it
    return order.astype(np.int32), positions, ends, upto


def weighted_ap(prepared, weights):
    """sklearn's average precision with sample weights: sum over positives of w * TP / N at the tie-group end."""
    order, positions, ends, upto = prepared
    w = weights[order]
    seen = np.cumsum(w)[ends]
    w_pos = w[positions]
    tp = np.cumsum(w_pos)[upto]
    keep = w_pos > 0
    return float((w_pos[keep] * tp[keep] / seen[keep]).sum() / w_pos.sum())


def bootstrap(scope, replicates, out=OUT):
    from sklearn.metrics import average_precision_score
    summary_file, replicate_file = out / "bootstrap_test.json", out / "bootstrap_test.npz"
    if summary_file.exists() or replicate_file.exists():
        raise RuntimeError(f"{summary_file.name} or {replicate_file.name} exists; refusing to overwrite")
    models = HEADS + BASE[:4]
    prepared, labels = {}, None
    for model in models:
        for seed in SEEDS:
            z = np.load(prediction_file(scope, model, seed))
            labels = z["test_labels"].astype(int)
            prepared[(model, seed)] = prepare(z["test_scores"], labels)
    rng = np.random.default_rng(RNG_SEED)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)

    def draw():
        w = np.zeros(len(labels), dtype=np.float64)
        w[pos] = np.bincount(rng.integers(0, len(pos), len(pos)), minlength=len(pos))
        w[neg] = np.bincount(rng.integers(0, len(neg), len(neg)), minlength=len(neg))
        return w

    check_rng = np.random.default_rng(1)
    agreement = 0.0
    for model, seed in (("STG", 42), ("xgb_hop", 123), ("S", 256)):
        w = np.bincount(check_rng.integers(0, len(labels), len(labels)), minlength=len(labels)).astype(float)
        z = np.load(prediction_file(scope, model, seed))
        reference = average_precision_score(labels, z["test_scores"].astype(np.float64), sample_weight=w)
        agreement = max(agreement, abs(weighted_ap(prepared[(model, seed)], w) - reference))
    ones = np.ones(len(labels))
    point = np.array([[weighted_ap(prepared[(m, s)], ones) for s in SEEDS] for m in models])
    ap = np.empty((replicates, len(models), len(SEEDS)))
    seed_draws = rng.integers(0, len(SEEDS), (replicates, len(SEEDS)))
    start = time.time()
    for b in range(replicates):
        w = draw()
        for i, model in enumerate(models):
            for j, seed in enumerate(SEEDS):
                ap[b, i, j] = weighted_ap(prepared[(model, seed)], w)
        if (b + 1) % 100 == 0:
            print(f"bootstrap {b + 1}/{replicates}  {time.time() - start:.0f}s", flush=True)
    index = {m: i for i, m in enumerate(models)}
    result = {}
    pairs = {**REGISTERED, **{k: v[:2] for k, v in DESCRIPTIVE.items()}}
    for cid, (left, right) in pairs.items():
        delta = ap[:, index[left], :] - ap[:, index[right], :]              # (B, seeds)
        accounts = delta.mean(axis=1)
        both = np.take_along_axis(delta, seed_draws, axis=1).mean(axis=1)
        observed = point[index[left]] - point[index[right]]
        result[cid] = {"contrast": f"{left} - {right}", "observed_mean": float(observed.mean()),
                    "seed_t": paired(observed),
                    "accounts_ci95": [float(np.percentile(accounts, 2.5)), float(np.percentile(accounts, 97.5))],
                    "accounts_share_above_zero": float((accounts > 0).mean()),
                    "both_ci95": [float(np.percentile(both, 2.5)), float(np.percentile(both, 97.5))],
                    "both_share_above_zero": float((both > 0).mean())}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(replicate_file, ap=ap, models=np.array(models), seeds=np.array(SEEDS),
                        seed_draws=seed_draws, point=point)
    atomic_json(summary_file, {"replicates": replicates, "rng_seed": RNG_SEED, "models": list(models),
                               "weighted_ap_max_gap_vs_sklearn": agreement, "contrasts": result,
                               "replicates_sha256": sha256(replicate_file),
                               "note": "Exploratory; not registered. See the module docstring for what the "
                                       "intervals condition on."})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scope", type=Path, default=ROOT_DIR / "results" / "saml_d" / "three_view_v1")
    parser.add_argument("--bootstrap", type=int, default=0, help="replicates; 0 skips the bootstrap")
    parser.add_argument("--out", type=Path, default=OUT, help="output directory")
    args = parser.parse_args()
    scope, out = args.scope, args.out
    frame = pd.read_csv(scope / "per_seed.csv")
    out.mkdir(parents=True, exist_ok=True)
    checked = check(scope, frame)
    table = descriptive(frame)
    table.to_csv(out / "descriptive_contrasts.csv", index=False)
    recall = recall_tables(scope)
    recall.to_csv(out / "recall_by_group.csv", index=False)
    summary = (frame.groupby(["split", "model"])[["ap", "p_at_100", "p_at_500", "p_at_1000", "r_at_1000"]]
               .agg(["mean", "std"]))
    atomic_json(out / "review.json", {
        "scope": str(scope), "per_seed_sha256": sha256(scope / "per_seed.csv"),
        "contrasts_sha256": sha256(scope / "contrasts.csv"), "checks_sha256": sha256(scope / "checks.json"),
        "check": checked, "descriptive_contrasts": table.to_dict(orient="records"),
        "note": "Descriptive contrasts are not registered. Seed intervals only."})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(checked)
    print(summary.round(4).to_string())
    print(table.drop(columns=["question", "n_seeds"]).round(4).to_string(index=False))
    print(recall.round(3).to_string(index=False))
    if args.bootstrap:
        for cid, row in bootstrap(scope, args.bootstrap, out).items():
            print(cid, row["contrast"], f"{row['observed_mean']:+.4f}",
                  "accounts", [round(v, 4) for v in row["accounts_ci95"]],
                  "both", [round(v, 4) for v in row["both_ci95"]])


if __name__ == "__main__":
    main()
