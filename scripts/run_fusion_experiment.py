"""
run_fusion_experiment.py
------------------------
Drive fusion re-runs and write the comparison report.

Two modes, matching the two steps in
`docs/PAYSIM_FUSION_GAP_DIAGNOSIS_2026-09-17.md` §4:

  step-a  (default)  Run exactly two pre-specified configurations — `control`
                     (v1 semantics) and `stable` (the diagnosed fix) — over all
                     three strategies and all five seeds. Two configurations,
                     fixed in advance, so nothing is being selected on test.

  search             Run a set of configurations from a JSON spec and rank them
                     by mean VALIDATION AP across all five seeds. Seed explains
                     87.7% of test-AP variance, so a shortlist screened on one
                     or two seeds is close to a coin flip; every configuration
                     here is scored on the full seed set.

The report prints test AP because the runs are finished and the number belongs
in the record, but ranking is always by validation. `search` mode refuses to
name a winner by test AP.

Usage:
    python scripts/run_fusion_experiment.py --mode step-a \
        --embeddings-root results/verification/fusion_train_embeddings/results/fusion/embeddings
    python scripts/run_fusion_experiment.py --report-only
    python scripts/run_fusion_experiment.py --mode search --spec configs/fusion_search.json \
        --embeddings-root <root>
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.train_fusion_v2 import CONFIGS, FusionConfig, FUSION_ROOT, run

SEEDS = [42, 123, 456, 256, 789]
STRATEGIES = ["concat", "gated", "weighted"]

# v1 five-seed test AP, for context only. Never a selection target.
V1_TEST_AP = {"concat": 0.941755, "gated": 0.939778, "weighted": 0.941429}
XGBOOST_TEST_AP = 0.961881


def load_spec(path: Path) -> List[FusionConfig]:
    """A JSON list of objects, each a FusionConfig field mapping including 'name'."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    configs = []
    for entry in raw:
        entry = dict(entry)
        if "hidden_dims" in entry:
            entry["hidden_dims"] = tuple(entry["hidden_dims"])
        configs.append(FusionConfig(**entry))
    names = [c.name for c in configs]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate config names in {path}: {names}")
    return configs


def collect(experiment: str) -> Dict[str, Dict[str, Dict[int, dict]]]:
    """results[config][strategy][seed] = metrics, read off disk."""
    root = FUSION_ROOT / experiment
    results: Dict[str, Dict[str, Dict[int, dict]]] = {}
    for rf in sorted(root.glob("*/*/seed_*/results.json")):
        metrics = json.loads(rf.read_text(encoding="utf-8"))
        config = rf.parents[2].name
        strategy = rf.parents[1].name
        seed = int(rf.parent.name.removeprefix("seed_"))
        results.setdefault(config, {}).setdefault(strategy, {})[seed] = metrics
    return results


def _stats(values: List[float]) -> Dict[str, float]:
    return {"mean": statistics.fmean(values),
            "sd": statistics.pstdev(values),
            "min": min(values),
            "max": max(values)}


def summarise(results: Dict) -> Dict:
    """Per config+strategy aggregates, plus the val-only selection-health gate."""
    summary: Dict = {}
    for config, per_strategy in results.items():
        block: Dict = {"per_strategy": {}, "n_runs": 0}
        all_val, all_test, all_evals_before, all_frac = [], [], [], []
        for strategy, per_seed in per_strategy.items():
            if len(per_seed) < len(SEEDS):
                pass  # partial runs are reported, flagged by n_seeds below
            val = [m["val_pr_auc"] for m in per_seed.values()]
            test = [m["test_pr_auc"] for m in per_seed.values()]
            # How many validation measurements happened before the selected one.
            # The v1 pathology is this being 0: the optimum sits at the first
            # measurement with nothing observed before it.
            evals_before = [
                sum(1 for p in m.get("val_curve", []) if p["step"] < m["best_step"])
                if "val_curve" in m else max(0, int(m.get("best_epoch", 1)) - 1)
                for m in per_seed.values()
            ]
            frac = [m.get("selected_fraction", float("nan")) for m in per_seed.values()]
            block["per_strategy"][strategy] = {
                "n_seeds": len(per_seed),
                "val_pr_auc": _stats(val),
                "test_pr_auc": _stats(test),
                "per_seed": {s: {"val_pr_auc": m["val_pr_auc"],
                                 "test_pr_auc": m["test_pr_auc"],
                                 "best_epoch": m.get("best_epoch"),
                                 "evals_before_selection": e}
                             for (s, m), e in zip(sorted(per_seed.items()), evals_before)},
                "min_evals_before_selection": min(evals_before),
            }
            all_val += val
            all_test += test
            all_evals_before += evals_before
            all_frac += [f for f in frac if f == f]
            block["n_runs"] += len(per_seed)
        block["pooled_val_pr_auc"] = _stats(all_val)
        block["pooled_test_pr_auc"] = _stats(all_test)
        block["mean_seed_sd_val"] = statistics.fmean(
            b["val_pr_auc"]["sd"] for b in block["per_strategy"].values())
        block["mean_seed_sd_test"] = statistics.fmean(
            b["test_pr_auc"]["sd"] for b in block["per_strategy"].values())
        block["min_evals_before_selection"] = min(all_evals_before) if all_evals_before else 0
        block["runs_selecting_at_first_eval"] = sum(1 for e in all_evals_before if e == 0)
        n_evals = [len(m.get("val_curve", [])) or m.get("n_evals", 0)
                   for per_seed in per_strategy.values() for m in per_seed.values()]
        block["mean_evals_per_run"] = statistics.fmean(n_evals) if n_evals else 0.0
        summary[config] = block
    return summary


def gate(summary: Dict) -> Dict:
    """
    Pre-registered acceptance gate for step A. Validation- and trace-only:
    no criterion reads test AP, so passing it cannot be an artefact of having
    looked at the test split.
    """
    if not {"control", "stable"} <= summary.keys():
        return {"evaluated": False,
                "reason": "needs both 'control' and 'stable' runs"}
    control, stable = summary["control"], summary["stable"]
    checks = {
        "G1_no_run_selects_at_first_eval": {
            "criterion": "every stable run has >= 3 validation measurements before "
                         "its selected checkpoint",
            "control_value": control["min_evals_before_selection"],
            "stable_value": stable["min_evals_before_selection"],
            "passed": stable["min_evals_before_selection"] >= 3,
        },
        "G2_val_seed_sd_not_worse": {
            "criterion": "mean across-seed SD of validation AP does not increase",
            "control_value": control["mean_seed_sd_val"],
            "stable_value": stable["mean_seed_sd_val"],
            "passed": stable["mean_seed_sd_val"] <= control["mean_seed_sd_val"] + 1e-6,
        },
        "G3_enough_resolution": {
            "criterion": "stable averages >= 10 validation measurements per run",
            "control_value": control["mean_evals_per_run"],
            "stable_value": stable["mean_evals_per_run"],
            "passed": stable["mean_evals_per_run"] >= 10,
        },
    }
    return {"evaluated": True,
            "passed": all(c["passed"] for c in checks.values()),
            "checks": checks}


def write_report(experiment: str, summary: Dict, gate_result: Dict, mode: str) -> Path:
    root = FUSION_ROOT / experiment
    root.mkdir(parents=True, exist_ok=True)
    (root / "comparison.json").write_text(
        json.dumps({"experiment": experiment, "mode": mode,
                    "summary": summary, "gate": gate_result}, indent=2),
        encoding="utf-8")

    L = [f"# Fusion experiment `{experiment}`", "",
         "PR-AUC is average precision; SD is population SD across seeds (ddof=0).", "",
         "**Configurations are ranked by validation AP only.** Test AP appears because "
         "the runs are complete and the number belongs in the record. It was not used "
         "to choose anything.", ""]

    L += ["## Aggregate", "",
          "| Config | Strategy | n | Val AP mean ± SD | Test AP mean ± SD | min evals before selection |",
          "|---|---|---:|---:|---:|---:|"]
    for config in sorted(summary):
        for strategy in sorted(summary[config]["per_strategy"]):
            b = summary[config]["per_strategy"][strategy]
            L.append(
                f"| {config} | {strategy} | {b['n_seeds']} | "
                f"{b['val_pr_auc']['mean']:.4f} ± {b['val_pr_auc']['sd']:.4f} | "
                f"{b['test_pr_auc']['mean']:.4f} ± {b['test_pr_auc']['sd']:.4f} | "
                f"{b['min_evals_before_selection']} |")
    L += ["", f"Reference — v1 test AP: " +
          ", ".join(f"{k} {v:.4f}" for k, v in V1_TEST_AP.items()) +
          f"; XGBoost {XGBOOST_TEST_AP:.4f}.", ""]

    L += ["## Per seed", ""]
    for config in sorted(summary):
        L += [f"### {config}", "",
              "| Strategy | " + " | ".join(f"seed {s}" for s in SEEDS) + " |",
              "|---|" + "---:|" * len(SEEDS)]
        for strategy in sorted(summary[config]["per_strategy"]):
            per_seed = summary[config]["per_strategy"][strategy]["per_seed"]
            cells = [f"{per_seed[s]['test_pr_auc']:.4f}" if s in per_seed else "—"
                     for s in SEEDS]
            L.append(f"| {strategy} | " + " | ".join(cells) + " |")
        L += ["", "Test AP. Selected-checkpoint epoch per seed:", ""]
        for strategy in sorted(summary[config]["per_strategy"]):
            per_seed = summary[config]["per_strategy"][strategy]["per_seed"]
            epochs = ", ".join(
                f"{s}: {per_seed[s]['best_epoch']:.2f}" if s in per_seed else f"{s}: —"
                for s in SEEDS)
            L.append(f"- {strategy} — {epochs}")
        L.append("")

    L += ["## Pre-registered gate (step A)", ""]
    if not gate_result.get("evaluated"):
        L += [f"Not evaluated: {gate_result.get('reason')}", ""]
    else:
        L += ["Validation- and training-trace-only. No criterion reads test AP.", "",
              "| Check | Criterion | control | stable | Result |",
              "|---|---|---:|---:|---|"]
        for name, c in gate_result["checks"].items():
            L.append(f"| {name} | {c['criterion']} | {c['control_value']:.5g} | "
                     f"{c['stable_value']:.5g} | {'PASS' if c['passed'] else 'FAIL'} |")
        L += ["", f"**Overall: {'PASS' if gate_result['passed'] else 'FAIL'}**", ""]

    if mode == "search":
        ranked = sorted(summary.items(),
                        key=lambda kv: kv[1]["pooled_val_pr_auc"]["mean"], reverse=True)
        L += ["## Search ranking (validation AP, pooled over all seeds)", "",
              "| Rank | Config | Pooled val AP | Pooled test AP (record only) |",
              "|---:|---|---:|---:|"]
        for i, (config, b) in enumerate(ranked, 1):
            L.append(f"| {i} | {config} | {b['pooled_val_pr_auc']['mean']:.4f} | "
                     f"{b['pooled_test_pr_auc']['mean']:.4f} |")
        L += ["", f"Selected by validation: **{ranked[0][0]}**.", ""]

    path = root / "COMPARISON.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="step-a", choices=["step-a", "search"])
    parser.add_argument("--experiment", default="pairwise_v2")
    parser.add_argument("--spec", type=Path, help="JSON config list, required for --mode search")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--strategies", nargs="+", default=STRATEGIES)
    parser.add_argument("--embeddings-root", type=Path, default=None)
    parser.add_argument("--report-only", action="store_true",
                        help="Rebuild the report from results already on disk.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.experiment == "pairwise":
        parser.error("'pairwise' holds the v1 results; choose another --experiment name.")

    if not args.report_only:
        if args.mode == "step-a":
            configs = [CONFIGS["control"], CONFIGS["stable"]]
        else:
            if not args.spec:
                parser.error("--mode search requires --spec")
            configs = load_spec(args.spec)
        for config in configs:
            print(f"\n=== config: {config.name} ({config.fingerprint()}) ===", flush=True)
            run(config, args.seeds, args.strategies,
                experiment=args.experiment, embeddings_root=args.embeddings_root,
                overwrite=args.overwrite)

    results = collect(args.experiment)
    if not results:
        sys.exit(f"No results under {FUSION_ROOT / args.experiment}")
    summary = summarise(results)
    gate_result = gate(summary)
    path = write_report(args.experiment, summary, gate_result, args.mode)
    print(f"\nReport → {path}")
    if gate_result.get("evaluated"):
        print(f"Pre-registered gate: {'PASS' if gate_result['passed'] else 'FAIL'}")


if __name__ == "__main__":
    main()
