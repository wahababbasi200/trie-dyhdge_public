"""
encoders.py
-----------
The three view encoders of the SAML-D study (docs/SAML_D_THREE_VIEW.md). GPU runs happen on
Colab through notebook 21; the tests run every path on tiny synthetic inputs on the CPU.

    temporal    BiLSTMClassifier (src/temporal_encoder) on the 15-d event vectors
    semantic    BERT from scratch: MLM on the token sequences of the period-2 train samples
                (src/semantic_encoder/models/bert_scratch_model), then fine-tuning on every
                train sample with the projection + MLP head of DistilBERTClassifier, on random
                batches (the B4E amendment-1 lesson)
    structural  DirGINE (forward and reverse GINE convolutions with edge features and an ego
                vector) on each sample's window snapshot. The train graph is the disjoint union of
                the two train windows (periods 0-1 and 1-2), so every training sample is one node

The generic machinery (epoch loop with resume, backups, progress lines, early stopping, export with
the re-scoring check, DirGINE) is imported from src/eth_phish/encoders.py, which the B4E study
froze. The run identity hashes both files.

Hyperparameters are the project's fixed settings, as on B4E. Nothing is tuned on SAML-D. Each run
trains one view for one seed, keeps the epoch with the best validation AP, and exports every
sample's 128-d embedding, probability and label for train, validation and test:
    <scope>/encoders/<view>/seed_<s>/embeddings.npz and results.json
(the arrays are named *_account_ids for compatibility; they hold sample ids).

Commands:
    verify                 inputs match inputs.json
    train VIEW --seed S    train and export one run; a completed run is skipped
    status                 completed runs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eth_phish import encoders as base  # noqa: E402
from src.eth_phish import metrics as M  # noqa: E402
from src.eth_phish.encoders import (DirGINE, Progress, encode, epoch_loop, finish, gpu_note,  # noqa: E402,F401
                                    length_batches, load_sequences, load_tokens, pad, pos_weight,
                                    random_batches, set_seed, stamp)
from src.provenance import json_hash, sha256  # noqa: E402

INPUTS = ROOT / "data" / "processed" / "saml_d" / "v1"
SCOPE = ROOT / "results" / "saml_d" / "three_view_v1"
VIEWS = ("temporal", "semantic", "structural")
SEEDS = (42, 123, 456, 256, 789)
SPLITS = ("train", "val", "test")
MLM_PERIODS = (2,)
DAY = 86400
CONFIG = {
    "temporal": {"hidden_size": 128, "num_layers": 2, "output_dim": 128, "lstm_dropout": 0.2,
                 "mlp_hidden_dims": [256, 128], "mlp_dropout": 0.3, "lr": 1e-3, "batch_size": 128,
                 "max_epochs": 50, "patience": 5},
    "semantic": {"hidden_size": 128, "num_hidden_layers": 4, "num_attention_heads": 4, "intermediate_size": 512,
                 "max_length": 216, "mlm_epochs": 15, "mlm_lr": 5e-4, "mlm_batch_size": 128, "mlm_probability": 0.15,
                 "mlm_periods": list(MLM_PERIODS), "cls_projection_dim": 128, "mlp_hidden_dims": [256, 128],
                 "dropout": 0.3, "ft_lr_backbone": 1e-4, "ft_lr_head": 1e-3, "batch_size": 128, "max_epochs": 15,
                 "patience": 5},
    "structural": {"hidden": 128, "layers": 2, "dropout": 0.2, "fanout": [25, 10], "batch_size": 2048,
                   "lr": 1e-3, "weight_decay": 1e-5, "max_epochs": 30, "patience": 5,
                   "mlp_hidden_dims": [256, 128], "mlp_dropout": 0.3},
}
NODE_FEATURES = ("log_in_degree", "log_out_degree", "log_in_amount", "log_out_amount", "in_cross_share",
                 "out_cross_share", "cash_share", "now_share", "log_active_days")


# ── Shared ───────────────────────────────────────────────────────────────────

def code_hash():
    """sha256 of this file and the imported B4E machinery, LF line endings (Windows and Colab agree)."""
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(base.__file__)):
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def run_dir(scope, view, seed):
    return Path(scope) / "encoders" / view / f"seed_{seed}"


def identity(view, seed, inputs_dir, config):
    record = json.loads((Path(inputs_dir) / "inputs.json").read_text(encoding="utf-8"))
    return {"dataset": "saml_d", "view": view, "seed": seed, "config": config,
            "inputs": json_hash(record["files"]), "code": code_hash()}


def completed(scope, view, seed, ident):
    directory = run_dir(scope, view, seed)
    results, emb = directory / "results.json", directory / "embeddings.npz"
    if not (results.exists() and emb.exists()):
        return False
    recorded = json.loads(results.read_text(encoding="utf-8"))
    if recorded.get("identity") != ident:
        raise RuntimeError(f"{directory} was produced by a different configuration, input set or code version")
    if sha256(emb) != recorded["embeddings_sha256"]:
        raise RuntimeError(f"{emb} does not match its results.json")
    return True


def start_run(view, seed, inputs_dir, scope, config, log):
    """(directory, identity), or None when the run is already complete."""
    ident = identity(view, seed, inputs_dir, config)
    if completed(scope, view, seed, ident):
        log(f"{view} seed {seed}: already complete")
        return None
    directory = run_dir(scope, view, seed)
    directory.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    return directory, ident


# ── Temporal: BiLSTM ─────────────────────────────────────────────────────────

def train_temporal(seed, inputs_dir=INPUTS, scope=SCOPE, config=None, device=None, log=print):
    from torch.utils.data import DataLoader, TensorDataset
    from src.temporal_encoder.models.bilstm_model import BiLSTMClassifier
    cfg = config or CONFIG["temporal"]
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = start_run("temporal", seed, inputs_dir, scope, cfg, log)
    if started is None:
        return None
    directory, ident = started
    data = {s: load_sequences(inputs_dir, s) for s in SPLITS}
    log(f"[{stamp()}] temporal seed {seed}: BiLSTM on {len(data['train'][0]):,} train samples ({device})")
    model = BiLSTMClassifier(input_dim=data["train"][1].shape[2], hidden_size=cfg["hidden_size"],
                             num_layers=cfg["num_layers"], output_dim=cfg["output_dim"],
                             lstm_dropout=cfg["lstm_dropout"], mlp_hidden_dims=tuple(cfg["mlp_hidden_dims"]),
                             mlp_dropout=cfg["mlp_dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight(data["train"][3], device))
    generator = torch.Generator().manual_seed(seed)

    def tensors(split):
        _, xs, ls, ys = data[split]
        return TensorDataset(torch.from_numpy(xs), torch.from_numpy(ls), torch.from_numpy(ys.astype(np.float32)))

    def train_epoch(epoch):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, n = 0.0, 0
        batches = DataLoader(tensors("train"), batch_size=cfg["batch_size"], shuffle=True,
                             generator=generator, num_workers=0)
        progress = Progress(len(batches), f"temporal epoch {epoch}")
        for i, (xb, lb, yb) in enumerate(batches, 1):
            progress.step(i)
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb, lb), yb)
            loss.backward()
            optimizer.step()
            total, n = total + loss.item() * len(yb), n + len(yb)
        return total / n

    @torch.no_grad()
    def predict(split):
        model.eval()
        embs, probs = [], []
        for xb, lb, _ in DataLoader(tensors(split), batch_size=4 * cfg["batch_size"], num_workers=0):
            emb = model.get_embedding(xb.to(device), lb)
            embs.append(emb.cpu())
            probs.append(torch.sigmoid(model.classifier(emb).squeeze(-1)).cpu())
        return torch.cat(embs).numpy(), torch.cat(probs).numpy()

    def validate():
        emb, probs = predict("val")
        return M.average_precision(data["val"][3], probs), emb, probs

    stopper, history = epoch_loop(directory, model, optimizer, train_epoch, validate,
                                  cfg["max_epochs"], cfg["patience"], log, label=f"temporal seed {seed}")
    exports = {}
    for split in SPLITS:
        emb, probs = predict(split)
        exports[split] = (data[split][0], emb, probs, data[split][3])
    return finish(directory, ident, exports, stopper, history, exports["val"][2], strict=True)


# ── Semantic: BERT from scratch ──────────────────────────────────────────────

def sample_periods(inputs_dir):
    import pandas as pd
    samples = pd.read_parquet(Path(inputs_dir) / "samples.parquet", columns=["sample_id", "period"])
    return dict(zip(samples["sample_id"].to_numpy(), samples["period"].to_numpy()))


def train_semantic(seed, inputs_dir=INPUTS, scope=SCOPE, config=None, device=None, log=print):
    from src.semantic_encoder.models.bert_scratch_model import build_scratch_tokenizer, pretrain_mlm_scratch
    from src.semantic_encoder.models.distilbert_model import DistilBERTClassifier
    cfg = config or CONFIG["semantic"]
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = start_run("semantic", seed, inputs_dir, scope, cfg, log)
    if started is None:
        return None
    directory, ident = started
    vocab = json.loads((Path(inputs_dir) / "semantic" / "tokenizer_config.json").read_text(encoding="utf-8"))["vocab"]
    data = {s: load_tokens(inputs_dir, s) for s in SPLITS}

    backbone = directory / "mlm_backbone"
    if not (backbone / "config.json").exists():
        periods = sample_periods(inputs_dir)
        texts = [t for sid, t in zip(data["train"][0], data["train"][1]) if periods[sid] in cfg["mlm_periods"]]
        log(f"[{stamp()}] semantic seed {seed}: MLM pretraining, {cfg['mlm_epochs']} epochs on "
            f"{len(texts):,} train sequences of periods {cfg['mlm_periods']} ({device})")
        mlm_backup = base.Backup()
        pretrain_mlm_scratch(texts, backbone, cfg, seed=seed, device=device,
                             checkpoint_path=directory / "mlm_checkpoint", vocab=vocab,
                             input_fingerprint=ident["inputs"], on_epoch_end=lambda epoch: mlm_backup.maybe())
        mlm_backup.maybe(force=True)
    set_seed(seed)
    tokenizer = build_scratch_tokenizer(vocab)
    ids = {s: encode(tokenizer, data[s][1], cfg["max_length"]) for s in SPLITS}
    unk = tokenizer.convert_tokens_to_ids("[UNK]")
    if any(unk in x for s in SPLITS for x in ids[s][:1000]):
        raise RuntimeError("Token sequences contain [UNK]: the vocabulary does not cover the inputs")
    model = DistilBERTClassifier(model_name=str(backbone), cls_projection_dim=cfg["cls_projection_dim"],
                                 hidden_dims=tuple(cfg["mlp_hidden_dims"]), dropout=cfg["dropout"]).to(device)
    optimizer = torch.optim.Adam([
        {"params": model.bert.parameters(), "lr": cfg["ft_lr_backbone"]},
        {"params": list(model.projection.parameters()) + list(model.mlp_head.parameters()), "lr": cfg["ft_lr_head"]},
    ])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight(data["train"][2], device))
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    y_train = torch.tensor(data["train"][2], dtype=torch.float32)
    log(f"[{stamp()}] semantic seed {seed}: fine-tuning on {len(ids['train']):,} train samples, random batches")

    def train_epoch(epoch):
        model.train()
        total, n = 0.0, 0
        batches = random_batches(len(ids["train"]), cfg["batch_size"], seed, epoch)
        progress = Progress(len(batches), f"semantic epoch {epoch}")
        for i, batch in enumerate(batches, 1):
            progress.step(i)
            xb, mb = pad([ids["train"][j] for j in batch])
            yb = y_train[batch].to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(xb.to(device), mb.to(device))
            loss = criterion(logits.float(), yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total, n = total + loss.item() * len(batch), n + len(batch)
        return total / n

    @torch.no_grad()
    def predict(split):
        model.eval()
        n = len(ids[split])
        emb, probs = np.zeros((n, cfg["cls_projection_dim"]), np.float32), np.zeros(n, np.float32)
        for batch in length_batches([len(x) for x in ids[split]], 4 * cfg["batch_size"]):
            xb, mb = pad([ids[split][j] for j in batch])
            with torch.autocast(device_type=device.type, enabled=use_amp):
                hidden = model.bert(input_ids=xb.to(device), attention_mask=mb.to(device)).last_hidden_state[:, 0, :]
                projected = model.projection(hidden)
                logit = model.mlp_head(projected).squeeze(-1)
            emb[batch] = projected.float().cpu().numpy()
            probs[batch] = torch.sigmoid(logit.float()).cpu().numpy()
        return emb, probs

    def validate():
        emb, probs = predict("val")
        return M.average_precision(data["val"][2], probs), emb, probs

    stopper, history = epoch_loop(directory, model, optimizer, train_epoch, validate,
                                  cfg["max_epochs"], cfg["patience"], log, label=f"semantic seed {seed}")
    exports = {}
    for split in SPLITS:
        emb, probs = predict(split)
        exports[split] = (data[split][0], emb, probs, data[split][2])
    return finish(directory, ident, exports, stopper, history, exports["val"][2], strict=True)


# ── Structural: directed GINE on window snapshots ────────────────────────────

def node_features(src, dst, ts, edge_attr, now, num_nodes):
    """NODE_FEATURES from one window's edges only. edge_attr columns follow inputs.EDGE_FEATURE_NAMES."""
    import pandas as pd
    from src.saml_d.inputs import EDGE_FEATURE_NAMES

    def count(index, weights=None):
        return np.bincount(index, weights=weights, minlength=num_nodes)
    col = {name: k for k, name in enumerate(EDGE_FEATURE_NAMES)}
    attr = edge_attr.astype(np.float64)
    amount = np.expm1(attr[:, col["log_amount"]])
    cross = attr[:, col["cross_border"]]
    cash = attr[:, col["pay_cash_deposit"]] + attr[:, col["pay_cash_withdrawal"]]
    now = np.asarray(now, dtype=np.float64)
    out_deg, in_deg = count(src), count(dst)
    both = np.maximum(out_deg + in_deg, 1)
    stamps = pd.Series(np.r_[ts, ts]).groupby(np.r_[src, dst])
    span = (stamps.max() - stamps.min()).reindex(range(num_nodes), fill_value=0).to_numpy()
    return np.column_stack([
        np.log1p(in_deg), np.log1p(out_deg), np.log1p(count(dst, amount)), np.log1p(count(src, amount)),
        count(dst, cross) / np.maximum(in_deg, 1), count(src, cross) / np.maximum(out_deg, 1),
        (count(src, cash) + count(dst, cash)) / both, (count(src, now) + count(dst, now)) / both,
        np.log1p(span / DAY)]).astype(np.float32)


def load_graph(inputs_dir):
    import pandas as pd
    edges = np.load(Path(inputs_dir) / "graph" / "edges.npz")
    samples = pd.read_parquet(Path(inputs_dir) / "samples.parquet")
    split_config = json.loads((Path(inputs_dir) / "split_config.json").read_text(encoding="utf-8"))
    return ({k: edges[k] for k in ("src", "dst", "timestamp", "period", "edge_attr")}, samples,
            int(split_config["num_accounts"]), {s: tuple(p) for s, p in split_config["sample_periods"].items()})


def snapshot(edges, periods, num_accounts, scaler=None):
    """Disjoint union of the windows of `periods` (periods k-1 and k each). Copy c holds window
    periods[c] on nodes c * num_accounts + account. Edges carry an in_label_period flag."""
    from torch_geometric.data import Data
    srcs, dsts, attrs, xs = [], [], [], []
    for c, k in enumerate(periods):
        keep = np.flatnonzero((edges["period"] == k - 1) | (edges["period"] == k))
        src, dst = edges["src"][keep].astype(np.int64), edges["dst"][keep].astype(np.int64)
        now = (edges["period"][keep] == k).astype(np.float32)
        attr = edges["edge_attr"][keep].astype(np.float32)
        xs.append(node_features(src, dst, edges["timestamp"][keep], attr, now, num_accounts))
        srcs.append(src + c * num_accounts)
        dsts.append(dst + c * num_accounts)
        attrs.append(np.column_stack([attr, now]))
    src, dst, attr, x = np.concatenate(srcs), np.concatenate(dsts), np.concatenate(attrs), np.concatenate(xs)
    if scaler is None:
        active = x[:, 0] + x[:, 1] > 0
        scaler = (x[active].mean(0), x[active].std(0) + 1e-6)
    x = (x - scaler[0]) / scaler[1]
    n = len(src)
    data = Data(x=torch.from_numpy(x.astype(np.float32)),
                edge_index=torch.from_numpy(np.stack([np.r_[src, dst], np.r_[dst, src]])),
                edge_attr=torch.from_numpy(np.r_[attr, attr].astype(np.float32)), num_nodes=len(x))
    data.edge_is_reverse = torch.cat([torch.zeros(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool)])
    return data, scaler


def sample_nodes(members, periods, num_accounts):
    """The node of each sample in its split's snapshot."""
    copy = members["period"].map({k: c for c, k in enumerate(periods)}).to_numpy().astype(np.int64)
    return copy * num_accounts + members["account"].to_numpy().astype(np.int64)


def train_structural(seed, inputs_dir=INPUTS, scope=SCOPE, config=None, device=None, log=print):
    from torch_geometric.loader import NeighborLoader
    cfg = config or CONFIG["structural"]
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = start_run("structural", seed, inputs_dir, scope, cfg, log)
    if started is None:
        return None
    directory, ident = started
    edges, samples, num_accounts, sample_periods_ = load_graph(inputs_dir)
    graphs, scaler = {}, None
    for split in SPLITS:                                  # train first: its scaler is applied to all
        graphs[split], scaler = snapshot(edges, sample_periods_[split], num_accounts, scaler)
        log(f"  [{stamp()}] structural seed {seed}: {split} snapshot, {graphs[split].num_edges // 2:,} edges, "
            f"{graphs[split].num_nodes:,} nodes")
    members = {s: samples[samples["split"] == s].sort_values("sample_id").reset_index(drop=True) for s in SPLITS}
    model = DirGINE(len(NODE_FEATURES), graphs["train"].edge_attr.shape[1], cfg["hidden"], cfg["layers"],
                    cfg["dropout"], tuple(cfg["mlp_hidden_dims"]), cfg["mlp_dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight(members["train"]["label"], device))
    labels = {s: torch.tensor(members[s]["label"].to_numpy(), dtype=torch.float32) for s in SPLITS}

    loaders = {}
    for split in SPLITS:
        nodes = torch.from_numpy(sample_nodes(members[split], sample_periods_[split], num_accounts))
        data = graphs[split]
        data.y_index = torch.full((data.num_nodes,), -1, dtype=torch.long)
        data.y_index[nodes] = torch.arange(len(nodes))
        loaders[split] = NeighborLoader(data, num_neighbors=cfg["fanout"], batch_size=cfg["batch_size"],
                                        input_nodes=nodes, shuffle=split == "train")

    def forward(batch):
        b = batch.to(device)
        return model.embed(b.x, b.edge_index, b.edge_attr, b.edge_is_reverse, b.batch_size)

    def train_epoch(epoch):
        model.train()
        torch.manual_seed(seed * 1000 + epoch)
        total, n = 0.0, 0
        progress = Progress(len(loaders["train"]), f"structural epoch {epoch}")
        for i, batch in enumerate(loaders["train"], 1):
            progress.step(i)
            rows = batch.y_index[:batch.batch_size]
            optimizer.zero_grad()
            logit = model.head(forward(batch)).squeeze(-1)
            loss = criterion(logit, labels["train"][rows].to(device))
            loss.backward()
            optimizer.step()
            total, n = total + loss.item() * len(rows), n + len(rows)
        return total / n

    @torch.no_grad()
    def predict(split):
        model.eval()
        count = len(members[split])
        emb, probs = np.zeros((count, cfg["hidden"]), np.float32), np.zeros(count, np.float32)
        torch.manual_seed(seed)                              # fixed sampling seed for scoring
        for batch in loaders[split]:
            rows = batch.y_index[:batch.batch_size].numpy()
            e = forward(batch)
            emb[rows] = e.cpu().numpy()
            probs[rows] = torch.sigmoid(model.head(e).squeeze(-1)).cpu().numpy()
        return emb, probs

    def validate():
        emb, probs = predict("val")
        return M.average_precision(members["val"]["label"], probs), emb, probs

    stopper, history = epoch_loop(directory, model, optimizer, train_epoch, validate,
                                  cfg["max_epochs"], cfg["patience"], log, label=f"structural seed {seed}")
    exports = {}
    for split in SPLITS:
        emb, probs = predict(split)
        exports[split] = (members[split]["sample_id"].to_numpy(), emb, probs, members[split]["label"].to_numpy())
    return finish(directory, ident, exports, stopper, history, exports["val"][2], strict=False,
                  extra={"node_features": list(NODE_FEATURES),
                         "snapshot_edges": {s: graphs[s].num_edges // 2 for s in SPLITS}})


TRAINERS = {"temporal": train_temporal, "semantic": train_semantic, "structural": train_structural}


def verify(inputs_dir=INPUTS):
    record = json.loads((Path(inputs_dir) / "inputs.json").read_text(encoding="utf-8"))
    bad = [f for f, d in record["files"].items() if sha256(Path(inputs_dir) / f) != d]
    if bad:
        raise RuntimeError(f"Inputs differ from inputs.json: {bad}")
    print(f"{len(record['files'])} input files verified; CUDA available: {torch.cuda.is_available()}")


def status(scope=SCOPE, inputs_dir=INPUTS):
    for view in VIEWS:
        done = [s for s in SEEDS if completed(scope, view, s, identity(view, s, inputs_dir, CONFIG[view]))]
        print(f"{view}: {len(done)}/{len(SEEDS)} complete {done}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["verify", "train", "status"])
    parser.add_argument("view", nargs="?", choices=VIEWS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args(argv)
    if args.command == "verify":
        verify()
    elif args.command == "status":
        status()
    else:
        if args.view is None or args.seed is None:
            parser.error("train needs VIEW and --seed")
        import logging
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
        start = time.time()
        metrics = TRAINERS[args.view](args.seed, log=lambda m: print(m, flush=True))
        if metrics is None:
            print(f"[{stamp()}] {args.view} seed {args.seed}: already complete, skipped", flush=True)
        else:
            result = json.loads((run_dir(SCOPE, args.view, args.seed) / "results.json").read_text(encoding="utf-8"))
            print(f"[{stamp()}] DONE {args.view} seed {args.seed} in {(time.time() - start) / 60:.1f} min: "
                  f"best epoch {result['best_epoch']} of {len(result['history'])}, "
                  f"val AP {result['best_val_ap']:.4f}, embeddings saved", flush=True)


if __name__ == "__main__":
    main()
