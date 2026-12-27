"""Read-only, CPU analysis of the final PaySim snapshot; never trains or uploads."""
from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = "wahababbasi200/trie-dyhdge-state"
REVISION = "a439af64d4bb9956255f4ed206186bcef76cf0ac"
SEEDS = (42, 123, 456, 256, 789)
STRATEGIES = ("concat", "gated", "weighted")
BASELINES = ("xgboost", "random_forest", "logistic_regression", "svm", "tabnet", "fttransformer")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def required_files():
    names = [f"results/baselines/{m}/results_summary.json" for m in BASELINES]
    names += ["results/temporal_encoder/results_summary.json",
              "results/semantic_encoder/bert_scratch_five_seed_summary.json"]
    for seed in SEEDS:
        for view in ("semantic", "temporal"):
            names += [f"results/fusion/embeddings/{view}/seed_{seed}/{f}"
                      for f in ("meta.json", "val.npz", "test.npz")]
        for strategy in STRATEGIES:
            names += [f"results/fusion/pairwise/{strategy}/seed_{seed}/{f}"
                      for f in ("fusion_model.pt", "results.json")]
    return names


def prepare_snapshot(folder):
    """Download only analysis inputs at an immutable revision and check SHA256."""
    from huggingface_hub import hf_hub_download
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    # Include Windows' trusted public roots while retaining certificate verification.
    if os.name == "nt" and not os.environ.get("REQUESTS_CA_BUNDLE"):
        import certifi
        ca = folder / "trusted_ca.pem"
        ca.write_text(Path(certifi.where()).read_text(encoding="ascii") + "\n" +
                      "\n".join(ssl.DER_cert_to_PEM_cert(c)
                                for c in ssl.create_default_context().get_ca_certs(binary_form=True)),
                      encoding="ascii")
        os.environ["REQUESTS_CA_BUNDLE"] = str(ca)
    def fetch(name):
        return Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION,
                                   local_dir=folder))
    manifest = read_json(fetch("state_manifest.json"))["files"]
    names = required_files()
    total = sum(manifest[n]["size"] for n in names)
    print(f"Analysis inputs: {len(names)} files, {total / 2**20:.1f} MiB total; cached files reused.", flush=True)
    def download_and_verify(item):
        i, name = item
        path = folder / name
        if not path.is_file():
            print(f"Downloading {i}/{len(names)}: {name}", flush=True)
            path = fetch(name)
        if path.stat().st_size != manifest[name]["size"] or digest(path) != manifest[name]["sha256"]:
            raise RuntimeError(f"Snapshot hash mismatch: {path}. Stop; do not analyze this file.")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download_and_verify, enumerate(names, 1)))
    (folder / "analysis_receipt.json").write_text(json.dumps({
        "repo": REPO, "revision": REVISION, "verified_files": names}, indent=2), encoding="utf-8")
    print("All analysis inputs verified.", flush=True)
    return folder


def load_pair(folder, seed, split):
    views = []
    for view in ("semantic", "temporal"):
        with np.load(Path(folder) / f"results/fusion/embeddings/{view}/seed_{seed}/{split}.npz",
                     allow_pickle=False) as z:
            data = {k: z[k] for k in ("account_ids", "embeddings", "probs", "labels")}
        ids, x, p, y = (data[k] for k in ("account_ids", "embeddings", "probs", "labels"))
        n = len(ids)
        if (not n or ids.shape != (n,) or x.shape != (n, 128) or p.shape != (n,) or
                y.shape != (n,) or len(np.unique(ids)) != n or
                not np.array_equal(ids, np.sort(ids)) or not np.isfinite(x).all() or
                not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all() or
                not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2):
            raise ValueError(f"Invalid exported arrays: {view}/{seed}/{split}")
        views.append(data)
    if any(not np.array_equal(views[0][key], views[1][key]) for key in ("account_ids", "labels")):
        raise ValueError(f"Encoder alignment mismatch: {seed}/{split}")
    return views


def fusion_scores(path, strategy, sem, tem):
    import torch
    from src.fusion.train_fusion import ConcatFusion, GatedFusion, WeightedSumFusion
    # Called only after immutable-snapshot hash verification; these trusted project
    # checkpoints include NumPy scaler arrays and need the full checkpoint loader.
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["strategy"] != strategy:
        raise ValueError("Checkpoint strategy mismatch")
    state = saved["state_dict"]
    layers = sorted((int(k.split(".")[1]), v.shape[0]) for k, v in state.items()
                    if re.fullmatch(r"head\.\d+\.weight", k))
    if not layers or layers[-1][1] != 1:
        raise ValueError("Invalid fusion head")
    xs = []
    for view, x in (("sem", sem), ("tem", tem)):
        mean, std = (np.asarray(saved[f"scaler_{view}"][k]) for k in ("mean", "std"))
        if mean.shape != (128,) or std.shape != (128,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or not (std > 0).all():
            raise ValueError("Invalid saved training scaler")
        xs.append(np.asarray((x - mean) / std, dtype=np.float32))
    cls = {"concat": ConcatFusion, "gated": GatedFusion, "weighted": WeightedSumFusion}[strategy]
    model = cls(128, [n for _, n in layers[:-1]], 0.0).cpu().eval()
    model.load_state_dict(state, strict=True)
    with torch.inference_mode():
        return np.concatenate([torch.sigmoid(model(*[torch.from_numpy(x[i:i+4096]) for x in xs])).numpy()
                               for i in range(0, len(sem), 4096)])


def error_overlap(y, semantic_pred, temporal_pred, fusion_pred):
    """Count errors at frozen validation thresholds, including class-specific errors."""
    sem, tem, fus = semantic_pred != y, temporal_pred != y, fusion_pred != y
    result = {}
    for label, mask in (("all", np.ones(len(y), dtype=bool)), ("fraud", y == 1), ("normal", y == 0)):
        result[label] = {name: int(np.count_nonzero(mask & condition)) for name, condition in {
            "both_encoders_correct": ~sem & ~tem, "semantic_only_wrong": sem & ~tem,
            "temporal_only_wrong": ~sem & tem, "both_encoders_wrong": sem & tem,
            "fusion_corrected_temporal": tem & ~fus, "fusion_introduced_vs_temporal": ~tem & fus,
            "fusion_corrected_both": sem & tem & ~fus, "fusion_errors": fus,
        }.items()}
    return result


def model_metrics(folder):
    root = Path(folder)
    sources = {m: f"results/baselines/{m}/results_summary.json" for m in BASELINES}
    sources.update(BERT="results/semantic_encoder/bert_scratch_five_seed_summary.json",
                   BiLSTM="results/temporal_encoder/results_summary.json")
    result = {}
    for model, name in sources.items():
        entries = read_json(root / name)["per_seed"]
        result[model] = {int(re.search(r"(\d+)$", key).group(1)): value for key, value in entries.items()}
    for strategy in STRATEGIES:
        result[strategy] = {s: read_json(root / f"results/fusion/pairwise/{strategy}/seed_{s}/results.json") for s in SEEDS}
    for model, entries in result.items():
        if set(entries) != set(SEEDS):
            raise ValueError(f"Expected all five seeds: {model}")
        for metrics in entries.values():
            if metrics["test_threshold"] != metrics["val_threshold"]:
                raise ValueError(f"Test threshold differs from validation: {model}")
    return result


def analyze(folder, output, figures):
    """Verify the cached inputs again, then regenerate plots and an error report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from sklearn.metrics import average_precision_score, precision_recall_curve
    from src.semantic_encoder.training.evaluate import compute_metrics
    folder, output, figures = map(Path, (folder, output, figures))
    receipt = read_json(folder / "analysis_receipt.json")
    if receipt["revision"] != REVISION or receipt["repo"] != REPO:
        raise ValueError("Analysis requires the pinned final snapshot")
    manifest = read_json(folder / "state_manifest.json")["files"]
    for name in required_files():
        if digest(folder / name) != manifest[name]["sha256"]:
            raise ValueError(f"Input changed since verification: {name}")
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    status_path = output / "analysis_status.json"
    status_path.write_text(json.dumps({"revision": REVISION, "status": "running"}), encoding="utf-8")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    metrics = model_metrics(folder)
    selected = max(STRATEGIES, key=lambda m: np.mean([v["val_pr_auc"] for v in metrics[m].values()]))
    table = []
    for model, entries in metrics.items():
        row = {"model": model, "n_seeds": len(entries)}
        for key in ("val_pr_auc", "test_pr_auc", "test_roc_auc", "test_f1", "test_precision", "test_recall"):
            values = [v[key] for v in entries.values()]
            row[key + "_mean"], row[key + "_std"] = float(np.mean(values)), float(np.std(values, ddof=0))
        table.append(row)
    table.sort(key=lambda r: r["test_pr_auc_mean"], reverse=True)
    plots = {}
    for split in ("val", "test"):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
        axes.flat[-1].axis("off")
        plots[split] = fig, axes
    records = []
    canonical = {}
    for seed_index, seed in enumerate(SEEDS):
        for split in ("val", "test"):
            print(f"CPU analysis: seed {seed}, {split}", flush=True)
            sem, tem = load_pair(folder, seed, split)
            y, ids = sem["labels"], sem["account_ids"]
            if split not in canonical:
                canonical[split] = (ids.copy(), y.copy())
            if not np.array_equal(ids, canonical[split][0]) or not np.array_equal(y, canonical[split][1]):
                raise ValueError("Accounts or labels differ across seeds")
            if len(canonical) == 2 and np.intersect1d(canonical["val"][0], canonical["test"][0]).size:
                raise ValueError("Validation/test account overlap")
            scores = {"BERT": sem["probs"], "BiLSTM": tem["probs"]}
            for strategy in STRATEGIES:
                scores[strategy] = fusion_scores(folder / f"results/fusion/pairwise/{strategy}/seed_{seed}/fusion_model.pt",
                                                  strategy, sem["embeddings"], tem["embeddings"])
            predictions, checks = {}, {}
            axis = plots[split][1].flat[seed_index]
            for model, probabilities in scores.items():
                reference = metrics[model][seed]
                threshold = reference["val_threshold"]
                actual = compute_metrics(y, probabilities, threshold=threshold)
                difference = float(actual["pr_auc"] - reference[f"{split}_pr_auc"])
                if abs(difference) > 0.0001:
                    raise ValueError(f"PR-AUC reproduction mismatch: {model}/{seed}/{split}: {difference}")
                predictions[model] = probabilities >= threshold
                checks[model] = {"metrics": actual, "pr_auc_difference": difference,
                                 "confusion_count_differences": {k: int(actual[k] - reference[f"{split}_{k}"])
                                                                for k in ("tp", "fp", "fn", "tn")}}
                p, r, _ = precision_recall_curve(y, probabilities)
                axis.plot(r, p, label=f"{model}: AP={average_precision_score(y, probabilities):.4f}", linewidth=1.2)
            axis.axhline(float(y.mean()), color="gray", linestyle=":", linewidth=1)
            axis.set(title=f"Seed {seed}", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
            axis.legend(fontsize=7, loc="lower left")
            overlap = {m: error_overlap(y, predictions["BERT"], predictions["BiLSTM"], predictions[m]) for m in STRATEGIES}
            records.append({"seed": seed, "split": split, "checks": checks, "overlap": overlap})
            np.savez_compressed(output / f"predictions_seed_{seed}_{split}.npz", account_ids=ids,
                                labels=y, **scores)
    for split, (fig, _) in plots.items():
        fig.suptitle(f"PaySim {split}: saved checkpoints, CPU inference (AP = average precision)")
        for extension in ("png", "pdf"):
            fig.savefig(figures / f"precision_recall_{split}.{extension}", dpi=180)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.barh([r["model"] for r in table][::-1], [r["test_pr_auc_mean"] for r in table][::-1],
            xerr=[r["test_pr_auc_std"] for r in table][::-1], capsize=3)
    ax.set(xlim=(0, 1), xlabel="Test average precision: five-seed mean ± population SD", title="PaySim model comparison")
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"model_comparison.{extension}", dpi=180)
    plt.close(fig)
    import sklearn
    report = {"repo": REPO, "revision": REVISION, "std_ddof": 0, "selected_by_mean_validation_ap": selected,
              "torch_version": torch.__version__, "numpy_version": np.__version__,
              "sklearn_version": sklearn.__version__,
              "analysis_source_sha256": digest(Path(__file__)),
              "fusion_source_sha256": digest(Path(__file__).with_name("train_fusion.py")),
              "models": table, "per_seed_metrics": metrics, "prediction_checks_and_overlap": records}
    (output / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# PaySim results analysis", "", f"Snapshot: `{REVISION}`. CPU inference; no retraining.", "",
             "PR-AUC means average precision here. All five seeds are retained; SD uses ddof=0.", "",
             "| Model | Test AP mean ± SD | Test ROC-AUC | Test F1 |", "|---|---:|---:|---:|"]
    for r in table:
        lines.append(f"| {r['model']} | {r['test_pr_auc_mean']:.6f} ± {r['test_pr_auc_std']:.6f} | {r['test_roc_auc_mean']:.6f} | {r['test_f1_mean']:.6f} |")
    lines += ["", f"Fusion strategy with highest mean validation AP: **{selected}**. This is not a significance test.", "",
              "## Error complementarity", "", "Counts below use each model's saved validation threshold. Fraud errors are false negatives; normal-account errors are false positives.", "",
              "| Seed | Split | Fusion | Temporal errors corrected | New errors vs temporal | Both encoders wrong, corrected |", "|---|---|---|---:|---:|---:|"]
    for row in records:
        for strategy, values in row["overlap"].items():
            v = values["all"]
            lines.append(f"| {row['seed']} | {row['split']} | {strategy} | {v['fusion_corrected_temporal']} | {v['fusion_introduced_vs_temporal']} | {v['fusion_corrected_both']} |")
    lines += ["", "## Interpretation limits", "",
              "Fusion improves on the learned standalone encoders in mean test AP; XGBoost and Random Forest remain stronger in this snapshot. These are PaySim pairwise results, not a completed triple-encoder or cross-dataset evaluation.", "",
              "Baseline comparison uses saved metrics; baseline prediction scores were not available for PR plots. PR curves show individual seeds, not an ensemble. Test results must not be used to retune thresholds or select new configurations.", "",
              "CPU/GPU numerical differences may change near-threshold decisions. analysis.json records AP differences and every confusion-count difference; an AP difference above 0.0001 stops analysis. Aggregate table entries retain the original saved metrics.", "",
              "See analysis.json for class-specific error counts, thresholds, and reproduction checks; predictions_seed_* files contain account IDs, labels and scores, not causal explanations."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    status_path.write_text(json.dumps({"revision": REVISION, "status": "complete"}), encoding="utf-8")
    print(f"ANALYSIS COMPLETE: {output / 'REPORT.md'}", flush=True)
    return report
