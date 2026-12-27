"""
typology_recall.py
------------------
Which laundering typologies each view catches, registered in
docs/IBM_AML_TYPOLOGY_RECALL.md before any per-typology score was computed.

Groups come from IBM's HI-Small_Patterns.txt (370 attempts, 8 typologies), matched
one to one to HI-Small_Trans.csv. Scores are the saved account predictions of the
Multi-GNN benchmark, the Multi-PNA fusion heads and the window evaluation; nothing
is trained here.

Commands:
    groups    labels only: group sizes per window
    fetch     download the pinned predictions, record their sha256
    analyze   recall@1000 and group AUC per group, paired contrasts, checks T1-T4
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ibm_aml import multipna_view as mpv
from src.provenance import atomic_json, sha256

FINGERPRINT = mpv.FINGERPRINT
STATE_REPO = mpv.STATE_REPO
REVISION = "a967f6f5a4dcab9cf0bdf73d2d6499db1bbbb5a6"
PATTERNS = "data/ibm_aml/HI-Small_Patterns.txt"
OUTPUT_SCOPE = os.environ.get("TRIE_TYPOLOGY_OUTPUT",
                              f"results/ibm_aml/evaluations/{FINGERPRINT}/typology_recall_v1")
BENCHMARK = f"results/ibm_aml/benchmarks/{FINGERPRINT}/multignn_pna_b4096_v1"
FUSION = f"results/ibm_aml/fusion_runs/{FINGERPRINT}/multipna_view_v2"
WINDOW_EVAL = f"results/ibm_aml/evaluations/{FINGERPRINT}/pretail_v1"
SEEDS = (42, 123, 456, 256, 789)
K = 1000
WINDOWS = {  # minute bounds (exclusive, inclusive] and the instance table
    "test_corrected": (11716, 14399, "data/processed/ibm_aml/eval_windows/pretail_v1/labels.parquet"),
    "val": (9535, 11716, "data/processed/ibm_aml/val_accounts.parquet"),
}
TYPOLOGIES = ("BIPARTITE", "CYCLE", "FAN-IN", "FAN-OUT", "GATHER-SCATTER", "RANDOM", "SCATTER-GATHER", "STACK")
RECEIVER_GROUPS = tuple(f"R:{t}" for t in TYPOLOGIES) + ("R:none",)
HEADS = ("P", "TP", "SP", "STP")
CONTEXT = ("T", "TG", "STG")
CONTRASTS = (("TP", "P"), ("SP", "P"), ("STP", "TP"), ("STP", "P"), ("P", "MultiPNA_recv"),
             ("MultiPNA_recv", "STG"), ("MultiPNA_inv", "TP"))


# ── Patterns and groups (labels only) ────────────────────────────────────────

def parse_patterns(path):
    """One row per pattern transaction: attempt number, typology, timestamp, accounts, amount."""
    rows, attempt, typology = [], -1, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            attempt += 1
            typology = line.split(" - ", 1)[1].split(":")[0].strip()
        elif line.startswith("END LAUNDERING ATTEMPT"):
            typology = None
        elif line and line[0].isdigit():
            if typology is None:
                raise ValueError(f"Pattern transaction outside an attempt: {line}")
            f = line.split(",")
            rows.append({"attempt": attempt, "typology": typology, "ts": pd.Timestamp(f[0].replace("/", "-")),
                         "src": f"{f[1]}_{f[2]}", "dst": f"{f[3]}_{f[4]}", "amt_recv": float(f[5])})
    frame = pd.DataFrame(rows)
    unknown = set(frame["typology"]) - set(TYPOLOGIES)
    if unknown:
        raise ValueError(f"Unknown typologies: {sorted(unknown)}")
    return frame


def match_patterns(tx, patterns):
    """Attach each pattern transaction's minute `t`; every one must be a laundering row, one to one."""
    key = ["ts", "src", "dst", "amt"]
    left = patterns.assign(amt=patterns["amt_recv"].round(2))
    if left.duplicated(key).any():
        raise ValueError("The same transaction appears twice in the pattern file")
    right = tx.assign(amt=tx["amt_recv"].round(2))[key + ["t", "is_laundering"]]
    candidates = right.merge(left[key], on=key)
    if candidates.duplicated(key).any():
        raise ValueError("A pattern transaction matches more than one CSV row")
    matched = left.merge(candidates, on=key, how="left", validate="1:1")
    if matched["t"].isna().any() or (matched["is_laundering"] != 1).any():
        raise ValueError("Pattern transactions missing from the CSV or not labelled laundering")
    matched["t"] = matched["t"].astype(np.int64)
    return matched.drop(columns="amt")


def window_groups(tx, matched, lo, hi, accounts):
    """Boolean masks over `accounts` (the window's instance ids) for every registered group."""
    accounts = pd.Index(accounts)
    window = tx[(tx["t"] > lo) & (tx["t"] <= hi)]
    laundering = window[window["is_laundering"] == 1]
    patterns = matched[(matched["t"] > lo) & (matched["t"] <= hi)]
    receivers = set(laundering["dst"])
    if not receivers <= set(accounts):
        raise ValueError("A laundering receiver is not an instance of the window")

    def mask(ids):
        return accounts.isin(list(ids))

    groups = {f"R:{t}": mask(patterns.loc[patterns["typology"] == t, "dst"]) for t in TYPOLOGIES}
    patterned = set(patterns["dst"])
    groups["R:none"] = mask(receivers - patterned)
    groups["R:pattern"] = mask(patterned)
    sender_only = mask(set(laundering["src"]) - receivers)
    groups["S"] = sender_only
    for t in TYPOLOGIES:
        groups[f"S:{t}"] = sender_only & mask(patterns.loc[patterns["typology"] == t, "src"])
    groups["_positive"] = mask(receivers)
    groups["_clean_negative"] = ~(mask(receivers) | mask(set(laundering["src"])))
    return groups


def load_groups(root=ROOT):
    from src.ibm_aml.preprocessing import load_transactions
    root = Path(root)
    tx = load_transactions()
    matched = match_patterns(tx, parse_patterns(root / PATTERNS))
    out = {}
    for window, (lo, hi, table) in WINDOWS.items():
        accounts = pd.read_parquet(root / table).index.astype(str)
        groups = window_groups(tx, matched, lo, hi, accounts)
        positives = int(pd.read_parquet(root / table)["is_fraud_receiver"].sum())
        if int(groups["_positive"].sum()) != positives:
            raise ValueError(f"{window}: recomputed receiver positives differ from the table")
        out[window] = (accounts, groups)
    return out


# ── Metrics ──────────────────────────────────────────────────────────────────

def recall_at_k(scores, member, k=K):
    """Share of a group among the k highest scores (stable sort, table order breaks ties)."""
    member = np.asarray(member, dtype=bool)
    if not member.any():
        return float("nan")
    top = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")[:k]
    return float(member[top].sum() / member.sum())


def group_auc(scores, member, negative):
    """P(member score > negative score), ties counted as half."""
    from scipy.stats import rankdata
    scores = np.asarray(scores, dtype=np.float64)
    member, negative = np.asarray(member, dtype=bool), np.asarray(negative, dtype=bool)
    if not member.any() or not negative.any():
        return float("nan")
    pooled = np.concatenate([scores[member], scores[negative]])
    ranks = rankdata(pooled)[:member.sum()]
    m, n = member.sum(), negative.sum()
    return float((ranks.sum() - m * (m + 1) / 2) / (m * n))


# ── Inputs ───────────────────────────────────────────────────────────────────

def input_files():
    """(score name, seed, window) -> (relative path, array name)."""
    files = {}
    for seed in SEEDS:
        for window in WINDOWS:
            bench = f"{BENCHMARK}/seed_{seed}/predictions_{window}.npz"
            files[("MultiPNA_recv", seed, window)] = (bench, "scores")
            files[("MultiPNA_inv", seed, window)] = (bench, "involved_scores")
            for head in HEADS:
                files[(head, seed, window)] = (f"{FUSION}/heads/{head}/seed_{seed}/predictions_{window}.npz", "probs")
        for head in CONTEXT:
            files[(head, seed, "test_corrected")] = (f"{WINDOW_EVAL}/fusion/{head}/seed_{seed}/predictions.npz", "probs")
    return files


def fetch(root=ROOT, revision=REVISION):
    """Download the pinned prediction files; never overwrite a local file that differs."""
    import shutil
    from huggingface_hub import hf_hub_download
    root = Path(root)
    record = {}
    for path in sorted({p for p, _ in input_files().values()}):
        local = root / path
        cached = Path(hf_hub_download(STATE_REPO, path, repo_type="dataset", revision=revision))
        if local.exists() and sha256(local) != sha256(cached):
            raise RuntimeError(f"Local {path} differs from the pinned revision; not overwriting it")
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, local)
        record[path] = sha256(local)
    out = root / OUTPUT_SCOPE
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "inputs.json", {"repo": STATE_REPO, "revision": revision, "sha256": record})
    print(f"{len(record)} files at {STATE_REPO}@{revision[:12]}")
    return record


def load_scores(root, accounts, path, array):
    with np.load(Path(root) / path, allow_pickle=False) as data:
        ids, values = data["account_ids"].astype(str), data[array].astype(np.float64)
    series = pd.Series(values, index=ids)
    if series.index.duplicated().any():
        raise ValueError(f"Duplicate account ids in {path}")
    aligned = series.reindex(accounts)
    if aligned.isna().any() or len(series) != len(accounts):
        raise ValueError(f"{path} does not cover the window's instances exactly")
    return aligned.to_numpy()


# ── Analysis ─────────────────────────────────────────────────────────────────

def analyze(root=ROOT):
    root = Path(root)
    out = root / OUTPUT_SCOPE
    inputs = json.loads((out / "inputs.json").read_text(encoding="utf-8"))
    for path, digest in inputs["sha256"].items():
        if sha256(root / path) != digest:
            raise RuntimeError(f"{path} changed since fetch")
    windows = load_groups(root)
    rows = []
    for (model, seed, window), (path, array) in sorted(input_files().items(), key=str):
        accounts, groups = windows[window]
        scores = load_scores(root, accounts, path, array)
        for name, member in groups.items():
            if name.startswith("_"):
                continue
            rows.append({"window": window, "model": model, "seed": seed, "group": name,
                         "size": int(member.sum()), "recall_at_1000": recall_at_k(scores, member),
                         "group_auc": group_auc(scores, member, groups["_clean_negative"])})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "per_seed.csv", index=False)
    summary = (frame.groupby(["window", "group", "model"])
               .agg(size=("size", "first"), recall_mean=("recall_at_1000", "mean"),
                    recall_sd=("recall_at_1000", "std"), auc_mean=("group_auc", "mean"))
               .reset_index())
    summary.to_csv(out / "summary.csv", index=False)

    contrasts = []
    for window in WINDOWS:
        sub = frame[frame.window == window]
        for group in sub.group.unique():
            values = sub[sub.group == group].pivot(index="seed", columns="model", values="recall_at_1000")
            for left, right in CONTRASTS:
                if left in values and right in values:
                    delta = (values[left] - values[right]).loc[list(SEEDS)].to_numpy()
                    if np.isnan(delta).any():
                        continue
                    stats = mpv.paired(delta)
                    stats["mean_delta"] = stats.pop("mean_delta_ap")    # here a recall difference
                    contrasts.append({"window": window, "group": group, "contrast": f"{left} - {right}",
                                      **stats, "per_seed": delta.round(6).tolist()})
    pd.DataFrame(contrasts).drop(columns="per_seed").to_csv(out / "contrasts.csv", index=False)

    checks = evaluate_checks(summary, contrasts)
    atomic_json(out / "checks.json", {
        "checks": checks, "k": K, "seeds": list(SEEDS), "revision": inputs["revision"],
        "note": "Registered in docs/IBM_AML_TYPOLOGY_RECALL.md. Seed intervals only; groups are small; "
                "the test period was inspected before, so results are exploratory."})
    report(summary, contrasts, checks)
    return checks


def evaluate_checks(summary, contrasts):
    test = summary[summary.window == "test_corrected"].set_index(["group", "model"])["recall_mean"]
    groups = [g for g in RECEIVER_GROUPS]
    t1 = {"none": test[("R:none", "MultiPNA_recv")], "pattern": test[("R:pattern", "MultiPNA_recv")]}
    wins = [g for g in groups if test[(g, "MultiPNA_recv")] > test[(g, "STG")]]
    t3 = next(c for c in contrasts if c["window"] == "test_corrected" and c["group"] == "S"
              and c["contrast"] == "MultiPNA_inv - TP")

    def candidates(contrast):
        found = []
        for g in groups:
            c_test = next(c for c in contrasts if c["window"] == "test_corrected" and c["group"] == g
                          and c["contrast"] == contrast)
            c_val = next(c for c in contrasts if c["window"] == "val" and c["group"] == g
                         and c["contrast"] == contrast)
            if c_test["verdict"] == "adds" and c_val["mean_delta"] > 0:
                found.append(g)
        return found

    temporal, semantic = candidates("TP - P"), candidates("STP - TP")
    return {
        "T1": {**{k: float(v) for k, v in t1.items()}, "passed": bool(t1["none"] < t1["pattern"])},
        "T2": {"groups_won": wins, "count": len(wins), "of": len(groups), "passed": len(wins) >= 8},
        "T3": {"mean": t3["mean_delta"], "ci95": [t3["ci95_low"], t3["ci95_high"]],
               "verdict": t3["verdict"], "passed": t3["verdict"] == "adds"},
        "T4": {"temporal_candidates": temporal, "semantic_candidates": semantic,
               "passed": len(temporal) <= 1 and len(semantic) <= 1},
    }


def report(summary, contrasts, checks):
    pd.set_option("display.width", 220)
    order = ["MultiPNA_recv", "MultiPNA_inv", *HEADS, *CONTEXT]
    for window in WINDOWS:
        sub = summary[summary.window == window]
        table = sub.pivot(index="group", columns="model", values="recall_mean")
        table = table[[m for m in order if m in table]].round(3)
        table.insert(0, "size", sub.groupby("group")["size"].first())
        print(f"\nRecall@{K}, mean over seeds, {window}")
        print(table.to_string())
    print("\nPaired contrasts on recall@1000, corrected window (mean, 95% CI, positive seeds)")
    for c in contrasts:
        if c["window"] == "test_corrected" and not c["group"].startswith("S:"):
            print(f"  {c['group']:18s} {c['contrast']:20s} {c['mean_delta']:+.3f} "
                  f"[{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}] {c['positive_seeds']}/{c['n_seeds']} {c['verdict']}")
    print("\nChecks:", json.dumps(checks, indent=1, default=float))


def show_groups(root=ROOT):
    for window, (accounts, groups) in load_groups(root).items():
        print(f"{window}: {len(accounts):,} instances")
        for name, member in groups.items():
            print(f"  {name:20s} {int(member.sum()):7,d}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["groups", "fetch", "analyze"])
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args(argv)
    if args.command == "groups":
        show_groups()
    elif args.command == "fetch":
        fetch(revision=args.revision)
    else:
        analyze()


if __name__ == "__main__":
    main()
