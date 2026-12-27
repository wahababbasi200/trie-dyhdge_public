"""
graph_builder.py
----------------
Build per-split transaction-graph snapshots for the structural encoder.

Accounts are nodes; transactions are directed edges in a multigraph (parallel
edges are kept — collapsing them would destroy exactly the repetition signal
the structural view exists to capture).

Leakage rule (MASTER_PLAN, binding): when producing embeddings or predictions
for split S, the graph contains only edges at or before the end of S's window,
and node features are recomputed from those edges alone. Three snapshots
therefore exist per dataset, one per split boundary.

Dataset adapters normalise raw transactions into an `EdgeTable`: a frame with
`src`, `dst`, `t` plus declared feature columns, and four column roles that
tell the feature builder what to do with each —

    numeric_cols      log1p-scaled scalars (amounts)
    cyclical_cols     {column: period} -> sin/cos pair (hour of day, weekday)
    categorical_cols  one-hot against a TRAIN-fitted vocabulary
    binary_cols       already 0/1 (currency mismatch, cross-bank)

so PaySim and IBM-AML share one code path with different feature declarations.

Feature scaling: a `FeatureSpec` is fitted on the TRAIN snapshot's raw features
only and applied to all three snapshots, mirroring ViewScaler in the fusion code.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")

PAYSIM_PREPROCESSING = PROJECT_ROOT / "data" / "processed" / "preprocessing"
PAYSIM_FILTERED = PAYSIM_PREPROCESSING / "paysim_filtered.parquet"
IBM_AML_RAW = PROJECT_ROOT / "data" / "ibm_aml" / "HI-Small_Trans.csv"
IBM_AML_PROCESSED = PROJECT_ROOT / "data" / "processed" / "ibm_aml"

NODE_FEATURE_NAMES = (
    "in_degree",
    "out_degree",
    "in_amount_total",
    "out_amount_total",
    "in_amount_mean",
    "out_amount_mean",
    "unique_in_counterparties",
    "unique_out_counterparties",
    "active_span",
    "recency",
)


# ── Normalised inputs ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EdgeTable:
    """Transactions normalised to a dataset-independent shape.

    `frame` must carry src (str), dst (str), t (int64, monotone time index)
    and every column named in the four role tuples below.
    """

    frame: pd.DataFrame
    numeric_cols: tuple = ("amount",)
    cyclical_cols: Mapping[str, int] = field(default_factory=dict)
    categorical_cols: tuple = ()
    binary_cols: tuple = ()

    def __post_init__(self):
        required = {"src", "dst", "t", *self.numeric_cols, *self.cyclical_cols,
                    *self.categorical_cols, *self.binary_cols}
        missing = required - set(self.frame.columns)
        if missing:
            raise ValueError(f"EdgeTable missing columns: {sorted(missing)}")
        if "amount" not in self.numeric_cols:
            raise ValueError("'amount' must be a numeric column (node features use it)")


def load_paysim_edges(path: Path | None = None) -> EdgeTable:
    """PaySim adapter. `step` is hours from simulation start."""
    path = PAYSIM_FILTERED if path is None else Path(path)
    df = pd.read_parquet(path, columns=["step", "type", "amount", "nameOrig", "nameDest"])
    step = df["step"].astype(np.int64)
    frame = pd.DataFrame({
        "src": df["nameOrig"].astype(str),
        "dst": df["nameDest"].astype(str),
        "t": step,
        "amount": df["amount"].astype(np.float64),
        "hour": step % 24,
        "dow": (step // 24) % 7,
        "type": df["type"].astype(str),
    })
    return EdgeTable(frame=frame, numeric_cols=("amount",),
                     cyclical_cols={"hour": 24, "dow": 7},
                     categorical_cols=("type",))


def load_ibm_aml_edges(
    path: Path | None = None,
    rates: Optional[Dict[str, float]] = None,
    train_boundary: Optional[int] = None,
) -> EdgeTable:
    """IBM-AML adapter.

    Accounts are unique only as (bank, account) — the CSV has two columns
    literally named 'Account', which pandas reads as 'Account' and
    'Account.1'. `t` is minutes since the first transaction.

    Amounts are converted to the reference currency before anything else
    touches them. This matters more here than for the other views: node
    features *sum* amounts (`in_amount_total`, `out_amount_mean`, …), and
    summing raw amounts across 15 currencies adds yen to bitcoin. Rates are
    derived from the train window only — see `src/ibm_aml/fx.py`, which
    measured the generator's rates as fixed (median cv 0.000481).

    Currency *identity* is deliberately not expanded into 15 edge features the
    way it is in the numeric sequences: edge_dim drives GAT attention memory,
    which is already the binding constraint, and the structural view's job is
    topology. The graph still sees `currency_mismatch`.
    """
    path = IBM_AML_RAW if path is None else Path(path)
    df = pd.read_csv(
        path,
        dtype={"From Bank": str, "Account": str, "To Bank": str, "Account.1": str,
               "Receiving Currency": "category", "Payment Currency": "category",
               "Payment Format": "category", "Is Laundering": np.int8},
        parse_dates=["Timestamp"],
    )
    df.columns = ["ts", "from_bank", "from_acct", "to_bank", "to_acct",
                  "amt_recv", "curr_recv", "amt_paid", "curr_paid", "fmt", "is_laundering"]
    from src.ibm_aml import fx

    ts = df["ts"]
    df["t"] = ((ts - ts.min()).dt.total_seconds() // 60).astype(np.int64)
    if rates is None:
        if train_boundary is None:
            train_boundary = split_boundaries(load_canonical_split("ibm_aml"))["train"]
        rates = fx.derive_rates(df[df["t"] <= train_boundary])
    amount = fx.to_reference(df, rates)

    frame = pd.DataFrame({
        "src": df["from_bank"].astype(str) + "_" + df["from_acct"].astype(str),
        "dst": df["to_bank"].astype(str) + "_" + df["to_acct"].astype(str),
        "t": df["t"],
        "amount": amount,
        "hour": ts.dt.hour.astype(np.int64),
        "dow": ts.dt.dayofweek.astype(np.int64),
        "fmt": df["fmt"].astype(str),
        "currency_mismatch": (df["curr_recv"].astype(str)
                              != df["curr_paid"].astype(str)).astype(np.float64),
        "cross_bank": (df["from_bank"].astype(str)
                       != df["to_bank"].astype(str)).astype(np.float64),
    })
    return EdgeTable(frame=frame, numeric_cols=("amount",),
                     cyclical_cols={"hour": 24, "dow": 7},
                     categorical_cols=("fmt",),
                     binary_cols=("currency_mismatch", "cross_bank"))


DATASET_ADAPTERS = {"paysim": load_paysim_edges, "ibm_aml": load_ibm_aml_edges}


def load_canonical_split(dataset: str = "paysim",
                         root: Path | None = None) -> Dict[str, pd.DataFrame]:
    """The canonical split tables — the same parquets every pipeline loads."""
    if root is None:
        root = PAYSIM_PREPROCESSING if dataset == "paysim" else IBM_AML_PROCESSED
    root = Path(root)
    out = {}
    for split in SPLITS:
        path = root / f"{split}_accounts.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"Canonical split file missing: {path}. For IBM-AML run "
                f"`python -m src.ibm_aml.preprocessing` first.")
        out[split] = pd.read_parquet(path)
    return out


def split_boundaries(split_accounts: Dict[str, pd.DataFrame]) -> Dict[str, int]:
    """Per-split time boundary.

    A split table may declare its window end explicitly in a `window_end`
    column (the IBM-AML window-instance design, where an account's own last
    activity is NOT the split boundary). Otherwise the boundary is the latest
    activity of any account in the split — the PaySim design, where canonical
    membership was cut on `last_step`.
    """
    bounds, floor = {}, None
    for split in SPLITS:
        table = split_accounts[split]
        if "window_end" in table.columns:
            ends = table["window_end"].unique()
            if len(ends) != 1:
                raise ValueError(
                    f"Split '{split}' declares {len(ends)} window_end values; "
                    "every instance in a window shares one boundary.")
            boundary = int(ends[0])
        else:
            boundary = int(table["last_step"].max())
        if floor is not None and boundary < floor:
            raise ValueError(
                f"Split boundaries are not monotone: {split} ends at {boundary} "
                f"before the previous split's {floor}.")
        bounds[split] = boundary
        floor = boundary
    return bounds


# ── Snapshot construction ────────────────────────────────────────────────────

@dataclass
class GraphSnapshot:
    """One time-bounded graph with raw (unscaled) features.

    Tensors:
        edge_index      (2, E) int64 — directed src -> dst
        edge_attr       (E, F_e) float32 — raw edge features
        x               (N, F_n) float32 — raw node features
        labeled_index   (L,) int64 — node positions of the split's accounts
        y               (L,) float32 — receiver-side labels for those nodes
    """

    split: str
    boundary: int
    node_ids: np.ndarray            # (N,) account id strings, sorted
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    labeled_index: torch.Tensor
    y: torch.Tensor
    labeled_account_ids: np.ndarray
    edge_feature_names: List[str] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)


def _node_features(edges: pd.DataFrame, node_ids: np.ndarray, boundary: int) -> np.ndarray:
    """10-d per-node statistics from the snapshot's edges only (raw scale)."""
    idx = pd.Index(node_ids)
    feats = pd.DataFrame(0.0, index=idx, columns=list(NODE_FEATURE_NAMES))

    incoming = edges.groupby("dst").agg(
        in_degree=("src", "size"),
        in_amount_total=("amount", "sum"),
        in_amount_mean=("amount", "mean"),
        unique_in_counterparties=("src", "nunique"),
        in_first=("t", "min"),
        in_last=("t", "max"),
    )
    outgoing = edges.groupby("src").agg(
        out_degree=("dst", "size"),
        out_amount_total=("amount", "sum"),
        out_amount_mean=("amount", "mean"),
        unique_out_counterparties=("dst", "nunique"),
        out_first=("t", "min"),
        out_last=("t", "max"),
    )
    for table in (incoming, outgoing):
        common = [c for c in table.columns if c in feats.columns]
        aligned = table.reindex(idx)
        feats.loc[:, common] = aligned[common].fillna(0.0).to_numpy()

    first = pd.concat([incoming.get("in_first"), outgoing.get("out_first")], axis=1).min(axis=1)
    last = pd.concat([incoming.get("in_last"), outgoing.get("out_last")], axis=1).max(axis=1)
    first = first.reindex(idx)
    last = last.reindex(idx)
    seen = last.notna()
    feats.loc[seen, "active_span"] = (last[seen] - first[seen]).to_numpy()
    feats.loc[seen, "recency"] = (boundary - last[seen]).to_numpy()

    # Heavy-tailed totals/means to log scale before standardisation.
    for col in ("in_amount_total", "out_amount_total", "in_amount_mean", "out_amount_mean"):
        feats[col] = np.log1p(feats[col])

    return feats.to_numpy(dtype=np.float32)


def _edge_features(
    table: EdgeTable,
    edges: pd.DataFrame,
    categories: Dict[str, List[str]],
    boundary: int,
) -> tuple:
    """Raw edge features + their names, driven by the EdgeTable's column roles.

    Categorical vocabularies come from `categories` (fitted on the train
    window) so all snapshots agree on dimensionality; unseen categories map
    to all-zeros rather than silently adding a column.
    """
    cols: List[np.ndarray] = []
    names: List[str] = []

    for col in table.numeric_cols:
        cols.append(np.log1p(edges[col].to_numpy(np.float64)))
        names.append(f"log_{col}")

    for col, period in table.cyclical_cols.items():
        angle = edges[col].to_numpy(np.float64) * (2 * np.pi / period)
        cols.append(np.sin(angle))
        names.append(f"{col}_sin")
        cols.append(np.cos(angle))
        names.append(f"{col}_cos")

    cols.append(edges["t"].to_numpy(np.float64) / max(boundary, 1))
    names.append("t_relative")

    for col in table.categorical_cols:
        values = edges[col].to_numpy()
        for cat in categories[col]:
            cols.append((values == cat).astype(np.float64))
            names.append(f"{col}={cat}")

    for col in table.binary_cols:
        cols.append(edges[col].to_numpy(np.float64))
        names.append(col)

    return np.stack(cols, axis=1).astype(np.float32), names


def build_snapshot(
    table: EdgeTable,
    split: str,
    boundary: int,
    split_accounts: pd.DataFrame,
    categories: Dict[str, List[str]],
) -> GraphSnapshot:
    """Build one time-bounded snapshot. Deterministic for identical inputs."""
    edges = table.frame[table.frame["t"] <= boundary]
    if edges.empty:
        raise ValueError(f"No edges at or before boundary {boundary} for split '{split}'.")

    labeled_ids = split_accounts.index.to_numpy().astype(str)
    node_ids = np.unique(np.concatenate([
        edges["src"].to_numpy(), edges["dst"].to_numpy(), labeled_ids]))

    positions = pd.Series(np.arange(len(node_ids)), index=node_ids)
    edge_index = torch.from_numpy(np.stack([
        positions[edges["src"].to_numpy()].to_numpy(),
        positions[edges["dst"].to_numpy()].to_numpy(),
    ]).astype(np.int64))

    x = torch.from_numpy(_node_features(edges, node_ids, boundary))
    edge_attr_np, edge_names = _edge_features(table, edges, categories, boundary)
    edge_attr = torch.from_numpy(edge_attr_np)

    labeled_index = torch.from_numpy(positions[labeled_ids].to_numpy().astype(np.int64))
    y = torch.from_numpy(
        split_accounts["is_fraud_receiver"].to_numpy().astype(np.float32))

    logger.info("[%s] snapshot: %d nodes, %d edges (t <= %d), %d labeled (%d positive)",
                split, len(node_ids), edge_index.shape[1], boundary,
                len(labeled_ids), int(y.sum()))
    return GraphSnapshot(
        split=split, boundary=boundary, node_ids=node_ids, x=x,
        edge_index=edge_index, edge_attr=edge_attr,
        labeled_index=labeled_index, y=y, labeled_account_ids=labeled_ids,
        edge_feature_names=edge_names)


# ── Scaling (fitted on train only) ───────────────────────────────────────────

@dataclass
class FeatureSpec:
    """Standardisation statistics fitted on the TRAIN snapshot only, plus the
    categorical vocabularies (also train-fitted) so every snapshot produces
    identically shaped features."""

    node_mean: np.ndarray
    node_std: np.ndarray
    edge_mean: np.ndarray
    edge_std: np.ndarray
    categories: Dict[str, List[str]]

    @classmethod
    def fit(cls, train_snapshot: GraphSnapshot,
            categories: Dict[str, List[str]]) -> "FeatureSpec":
        x = train_snapshot.x.numpy()
        e = train_snapshot.edge_attr.numpy()
        return cls(
            node_mean=x.mean(axis=0), node_std=x.std(axis=0) + 1e-8,
            edge_mean=e.mean(axis=0), edge_std=e.std(axis=0) + 1e-8,
            categories=categories)

    def apply(self, snapshot: GraphSnapshot) -> GraphSnapshot:
        snapshot.x = torch.from_numpy(
            ((snapshot.x.numpy() - self.node_mean) / self.node_std).astype(np.float32))
        snapshot.edge_attr = torch.from_numpy(
            ((snapshot.edge_attr.numpy() - self.edge_mean) / self.edge_std).astype(np.float32))
        return snapshot


def fit_categories(table: EdgeTable, train_boundary: int) -> Dict[str, List[str]]:
    """Categorical vocabularies from the train window only, sorted for determinism."""
    train_edges = table.frame[table.frame["t"] <= train_boundary]
    return {col: sorted(train_edges[col].unique().tolist())
            for col in table.categorical_cols}


# ── Top level ────────────────────────────────────────────────────────────────

def build_all_snapshots(
    table: EdgeTable,
    split_accounts: Optional[Dict[str, pd.DataFrame]] = None,
    dataset: str = "paysim",
) -> Dict[str, GraphSnapshot]:
    """Build the three scaled snapshots. Everything derived from train only:
    categorical vocabularies and feature statistics never see val/test."""
    split_accounts = split_accounts or load_canonical_split(dataset)
    bounds = split_boundaries(split_accounts)
    categories = fit_categories(table, bounds["train"])

    snapshots = {
        split: build_snapshot(table, split, bounds[split], split_accounts[split],
                              categories)
        for split in SPLITS
    }
    spec = FeatureSpec.fit(snapshots["train"], categories)
    for split in SPLITS:
        spec.apply(snapshots[split])
    return snapshots
