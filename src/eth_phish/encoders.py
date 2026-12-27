"""
encoders.py
-----------
The three view encoders of the B4E study (docs/ETH_PHISH_THREE_VIEW.md). GPU runs happen on
Colab through notebook 18; the tests run every path on tiny synthetic inputs on the CPU.

    temporal    BiLSTMClassifier (src/temporal_encoder) on the 13-d event vectors
    semantic    BERT from scratch: MLM on the train split's token sequences
                (src/semantic_encoder/models/bert_scratch_model), then fine-tuning with the
                projection + MLP head of DistilBERTClassifier
    structural  DirGINE: forward and reverse GINE convolutions with edge features and an ego
                flag, neighbour-sampled on each split's snapshot (edges at or before its cut)

Hyperparameters are the project's fixed settings (configs/experiment_config.yaml: training,
bilstm, bert_scratch, gat sampling). Nothing is tuned on B4E. Each run trains one view for one
seed, keeps the epoch with the best validation AP, and exports every account's 128-d
embedding, probability and label for train, validation and test:
    <scope>/encoders/<view>/seed_<s>/embeddings.npz and results.json

A run resumes from its last epoch checkpoint. If TRIE_BACKUP_CMD is set (a JSON list of
arguments, run without a shell), it runs after an epoch at most every BACKUP_MINUTES, including
during BERT's MLM phase, so a Colab disconnect loses little.

Amendment 1 (2026-11-05, docs/ETH_PHISH_THREE_VIEW.md): v1 fine-tuned BERT on length-sorted
batches; because the token table is ordered by account id and phishers have the lowest ids, whole
batches were phishers and 98% had none, and training diverged. BERT now fine-tunes on random
batches with Adam, as the project's original trainer does. Outputs go to three_view_v2.

Validation predictions are saved at the selected epoch and exported as they were computed.
The graph view samples neighbours, so re-scoring could differ slightly; the deterministic views
(temporal, semantic) are re-scored at export and must reproduce the selected AP within 1e-3.

Commands:
    verify                 inputs match inputs.json
    train VIEW --seed S    train and export one run; a completed run is skipped
    status                 completed runs
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eth_phish import metrics as M  # noqa: E402
from src.provenance import atomic_json, atomic_torch_save, json_hash, sha256  # noqa: E402

INPUTS = ROOT / "data" / "processed" / "eth_phish" / "v1"
SCOPE = ROOT / "results" / "eth_phish" / "three_view_v2"     # amendment 1; v1 is the failed attempt
VIEWS = ("temporal", "semantic", "structural")
SEEDS = (42, 123, 456, 256, 789)
SPLITS = ("train", "val", "test")
BACKUP_MINUTES = 10
CONFIG = {
    "temporal": {"hidden_size": 128, "num_layers": 2, "output_dim": 128, "lstm_dropout": 0.2,
                 "mlp_hidden_dims": [256, 128], "mlp_dropout": 0.3, "lr": 1e-3, "batch_size": 128,
                 "max_epochs": 50, "patience": 5},
    "semantic": {"hidden_size": 128, "num_hidden_layers": 4, "num_attention_heads": 4, "intermediate_size": 512,
                 "max_length": 216, "mlm_epochs": 15, "mlm_lr": 5e-4, "mlm_batch_size": 128, "mlm_probability": 0.15,
                 "cls_projection_dim": 128, "mlp_hidden_dims": [256, 128], "dropout": 0.3,
                 "ft_lr_backbone": 1e-4, "ft_lr_head": 1e-3, "batch_size": 128, "max_epochs": 15, "patience": 5},
    "structural": {"hidden": 128, "layers": 2, "dropout": 0.2, "fanout": [25, 10], "batch_size": 2048,
                   "lr": 1e-3, "weight_decay": 1e-5, "max_epochs": 30, "patience": 5,
                   "mlp_hidden_dims": [256, 128], "mlp_dropout": 0.3},
}
NODE_FEATURES = ("log_in_degree", "log_out_degree", "log_in_value", "log_out_value",
                 "out_zero_share", "out_call_share", "log_active_days")


# ── Shared ───────────────────────────────────────────────────────────────────

def code_hash():
    """sha256 of this file with LF line endings, so Windows and Colab agree."""
    import hashlib
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run_dir(scope, view, seed):
    return Path(scope) / "encoders" / view / f"seed_{seed}"


def identity(view, seed, inputs_dir, config):
    record = json.loads((Path(inputs_dir) / "inputs.json").read_text(encoding="utf-8"))
    return {"view": view, "seed": seed, "config": config, "inputs": json_hash(record["files"]), "code": code_hash()}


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


def stamp():
    """Wall-clock time for status lines (Colab runs in UTC)."""
    return time.strftime("%H:%M UTC", time.gmtime())


def gpu_note():
    """Peak GPU memory since the last call, for spotting a creep towards out-of-memory."""
    if not torch.cuda.is_available():
        return ""
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    torch.cuda.reset_peak_memory_stats()
    return f" · GPU peak {peak:.1f} GB"


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pos_weight(labels, device):
    labels = np.asarray(labels)
    return torch.tensor((labels == 0).sum() / max(int(labels.sum()), 1), dtype=torch.float32, device=device)


class Backup:
    """Run TRIE_BACKUP_CMD (a JSON argument list) after an epoch, at most every BACKUP_MINUTES."""

    def __init__(self):
        raw = os.environ.get("TRIE_BACKUP_CMD")
        self.command = json.loads(raw) if raw else None
        if self.command is not None and not (isinstance(self.command, list)
                                             and all(isinstance(a, str) for a in self.command)):
            raise ValueError("TRIE_BACKUP_CMD must be a JSON list of strings")
        self.last = time.time()

    def maybe(self, force=False):
        if self.command and (force or time.time() - self.last >= BACKUP_MINUTES * 60):
            t0 = time.time()
            result = subprocess.run(self.command, capture_output=True, text=True)
            if result.returncode:
                print(result.stdout[-2000:], result.stderr[-2000:], flush=True)
                raise subprocess.CalledProcessError(result.returncode, self.command[:3])
            found = [w for w in result.stdout.split() if "@" in w and len(w.split("@")[-1]) == 40]
            revision = found[-1].split("@")[-1][:12] if found else "?"
            print(f"  [{stamp()}] backed up ({revision}, {time.time() - t0:.0f} s)", flush=True)
            self.last = time.time()


class Progress:
    """Print a line every 10% of an epoch's batches (long Colab steps must not run silently)."""

    def __init__(self, total, label):
        self.total, self.label, self.start = max(int(total), 1), label, time.time()
        self.marks = {int(self.total * k / 10) for k in range(1, 10)}

    def step(self, i):
        if i in self.marks:
            print(f"    {self.label}: {100 * i // self.total}% ({time.time() - self.start:.0f} s)", flush=True)


class EarlyStopping:
    """Best-by-validation-AP state with patience, saved in the epoch checkpoint."""

    def __init__(self, patience, best_ap=-1.0, best_epoch=0, bad=0):
        self.patience, self.best_ap, self.best_epoch, self.bad = patience, best_ap, best_epoch, bad

    def step(self, ap, epoch):
        if ap > self.best_ap:
            self.best_ap, self.best_epoch, self.bad = ap, epoch, 0
            return True
        self.bad += 1
        return False

    @property
    def stop(self):
        return self.bad >= self.patience

    def state(self):
        return {"best_ap": self.best_ap, "best_epoch": self.best_epoch, "bad": self.bad}


def epoch_loop(directory, model, optimizer, train_epoch, validate, max_epochs, patience, log, label="run"):
    """Shared loop: resume, train, validate, keep the best state and its validation predictions,
    checkpoint each epoch. `validate()` returns (AP, embeddings, probabilities)."""
    ckpt, best, best_val = directory / "checkpoint.pt", directory / "best_state.pt", directory / "best_val.npz"
    stopper, start, history = EarlyStopping(patience), 1, []
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        stopper = EarlyStopping(patience, **saved["stopper"])
        start, history = saved["epoch"] + 1, saved["history"]
        log(f"  [{stamp()}] {label} · resumed after epoch {saved['epoch']} "
            f"(best val AP {stopper.best_ap:.4f} at epoch {stopper.best_epoch})")
    backup = Backup()
    for epoch in range(start, max_epochs + 1):
        if stopper.stop:
            break
        t0 = time.time()
        loss = train_epoch(epoch)
        ap, emb, probs = validate()
        improved = stopper.step(ap, epoch)
        if improved:
            atomic_torch_save(model.state_dict(), best)
            np.savez(best_val, embeddings=emb, probs=probs, ap=np.float64(ap))
        history.append({"epoch": epoch, "loss": loss, "val_ap": ap, "seconds": round(time.time() - t0, 1)})
        atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                           "stopper": stopper.state(), "history": history}, ckpt)
        log(f"  [{stamp()}] {label} · epoch {epoch}/{max_epochs}: loss {loss:.4f}, val AP {ap:.4f}"
            f"{' * best' if improved else ''} · no gain {stopper.bad}/{patience}{gpu_note()} ({time.time() - t0:.0f} s)")
        backup.maybe()
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
    return stopper, history


def finish(directory, ident, exports, stopper, history, recomputed_val_probs, strict, extra=None):
    """Write embeddings.npz (every split) and results.json. Validation is exported from the
    selected epoch's saved predictions; `recomputed_val_probs` must reproduce its AP within 1e-3
    when `strict` (deterministic views)."""
    saved = np.load(directory / "best_val.npz")
    if abs(float(saved["ap"]) - stopper.best_ap) > 1e-12:
        raise RuntimeError("best_val.npz does not belong to the selected epoch")
    ids, _, _, labels = exports["val"]
    exports = {**exports, "val": (ids, saved["embeddings"], saved["probs"], labels)}
    recomputed_ap = M.average_precision(labels, recomputed_val_probs)
    gap = abs(recomputed_ap - stopper.best_ap)
    if strict and gap > 1e-3:
        raise RuntimeError(f"Re-scored validation AP {recomputed_ap:.5f} differs from the selected epoch's "
                           f"{stopper.best_ap:.5f}")
    arrays = {}
    metrics = {}
    for split, (ids, emb, probs, labels) in exports.items():
        arrays[f"{split}_account_ids"] = np.asarray(ids, dtype=np.int64)
        arrays[f"{split}_embeddings"] = np.asarray(emb, dtype=np.float32)
        arrays[f"{split}_probs"] = np.asarray(probs, dtype=np.float32)
        arrays[f"{split}_labels"] = np.asarray(labels, dtype=np.int8)
        metrics[split] = M.alert_metrics(labels, probs)
    emb_path = directory / "embeddings.npz"
    np.savez_compressed(emb_path, **arrays)
    atomic_json(directory / "results.json", {
        "identity": ident, "best_epoch": stopper.best_epoch, "best_val_ap": stopper.best_ap,
        "rescored_val_ap": recomputed_ap, "rescored_val_ap_gap": gap, "metrics": metrics, "history": history,
        "embeddings_sha256": sha256(emb_path), **(extra or {})})
    for name in ("checkpoint.pt",):
        (directory / name).unlink(missing_ok=True)
    return metrics


# ── Temporal: BiLSTM ─────────────────────────────────────────────────────────

def load_sequences(inputs_dir, split):
    data = np.load(Path(inputs_dir) / "temporal" / f"{split}_sequences.npz")
    scaler = np.load(Path(inputs_dir) / "temporal" / "scaler.npz")
    seq = data["sequences"].astype(np.float32)
    lengths = data["lengths"]
    seq = (seq - scaler["mean"]) / scaler["std"]
    seq[np.arange(seq.shape[1])[None, :] >= lengths[:, None]] = 0.0     # padding stays exactly zero
    return data["account_ids"], seq, lengths, data["labels"]


def train_temporal(seed, inputs_dir=INPUTS, scope=SCOPE, config=None, device=None, log=print):
    from torch.utils.data import DataLoader, TensorDataset
    from src.temporal_encoder.models.bilstm_model import BiLSTMClassifier
    cfg = config or CONFIG["temporal"]
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    directory = run_dir(scope, "temporal", seed)
    ident = identity("temporal", seed, inputs_dir, cfg)
    if completed(scope, "temporal", seed, ident):
        log(f"temporal seed {seed}: already complete")
        return None
    directory.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    data = {s: load_sequences(inputs_dir, s) for s in SPLITS}
    log(f"[{stamp()}] temporal seed {seed}: BiLSTM on {len(data['train'][0]):,} train accounts ({device})")
    model = BiLSTMClassifier(input_dim=data["train"][1].shape[2], hidden_size=cfg["hidden_size"],
                             num_layers=cfg["num_layers"], output_dim=cfg["output_dim"],
                             lstm_dropout=cfg["lstm_dropout"], mlp_hidden_dims=tuple(cfg["mlp_hidden_dims"]),
                             mlp_dropout=cfg["mlp_dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight(data["train"][3], device))
    _, x, lengths, y = data["train"]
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

def load_tokens(inputs_dir, split):
    import pandas as pd
    frame = pd.read_parquet(Path(inputs_dir) / "semantic" / f"{split}_tokenized.parquet")
    return frame["account_id"].to_numpy(), frame["tokens"].tolist(), frame["label"].to_numpy()


def encode(tokenizer, texts, max_length):
    enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
    return enc["input_ids"]


def random_batches(n, batch_size, seed, epoch):
    """Training batches drawn at random each epoch, as the project's original BERT trainer does
    (DataLoader shuffle). Reseeded per epoch, so a resumed run draws the same batches."""
    order = np.random.default_rng(seed * 1000 + epoch).permutation(n)
    return [order[i:i + batch_size] for i in range(0, n, batch_size)]


def length_batches(lengths, batch_size, generator=None):
    """Batches of similar length (sorted chunks, shuffled chunk order) to limit padding."""
    order = np.argsort(np.asarray(lengths), kind="stable")
    chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if generator is not None:
        chunks = [chunks[i] for i in generator.permutation(len(chunks))]
    return chunks


def pad(ids_list, pad_id=0):
    width = max(len(x) for x in ids_list)
    ids = torch.full((len(ids_list), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids_list), width), dtype=torch.long)
    for row, x in enumerate(ids_list):
        ids[row, :len(x)] = torch.tensor(x)
        mask[row, :len(x)] = 1
    return ids, mask


def train_semantic(seed, inputs_dir=INPUTS, scope=SCOPE, config=None, device=None, log=print):
    from src.semantic_encoder.models.bert_scratch_model import build_scratch_tokenizer, pretrain_mlm_scratch
    from src.semantic_encoder.models.distilbert_model import DistilBERTClassifier
    cfg = config or CONFIG["semantic"]
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    directory = run_dir(scope, "semantic", seed)
    ident = identity("semantic", seed, inputs_dir, cfg)
    if completed(scope, "semantic", seed, ident):
        log(f"semantic seed {seed}: already complete")
        return None
    directory.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((Path(inputs_dir) / "semantic" / "tokenizer_config.json").read_text(encoding="utf-8"))["vocab"]
    data = {s: load_tokens(inputs_dir, s) for s in SPLITS}

    backbone = directory / "mlm_backbone"
    if not (backbone / "config.json").exists():
        log(f"[{stamp()}] semantic seed {seed}: MLM pretraining, {cfg['mlm_epochs']} epochs on "
            f"{len(data['train'][1]):,} train sequences ({device})")
        mlm_backup = Backup()
        pretrain_mlm_scratch(data["train"][1], backbone, cfg, seed=seed, device=device,
                             checkpoint_path=directory / "mlm_checkpoint", vocab=vocab,
                             input_fingerprint=ident["inputs"], on_epoch_end=lambda epoch: mlm_backup.maybe())
        mlm_backup.maybe(force=True)
    set_seed(seed)
    tokenizer = build_scratch_tokenizer(vocab)
    ids = {s: encode(tokenizer, data[s][1], cfg["max_length"]) for s in SPLITS}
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
    log(f"[{stamp()}] semantic seed {seed}: fine-tuning on {len(ids['train']):,} train accounts, random batches")

    def train_epoch(epoch):
        model.train()
        total, n = 0.0, 0
        batches = random_batches(len(ids["train"]), cfg["batch_size"], seed, epoch)
        progress = Progress(len(batches), f"semantic epoch {epoch}")
        for i, batch in enumerate(batches, 1):
            progress.step(i)
            xb, mb = pad([ids["train"][i] for i in batch])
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
            xb, mb = pad([ids[split][i] for i in batch])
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


# ── Structural: directed GINE on time-bounded snapshots ──────────────────────

class DirGINE(nn.Module):
    """Two GINE convolutions per layer, one over forward edges and one over reversed edges
    (reverse message passing), with edge features and a learned ego vector on the seed nodes."""

    def __init__(self, in_dim, edge_dim, hidden=128, layers=2, dropout=0.2, mlp_hidden_dims=(256, 128),
                 mlp_dropout=0.3):
        super().__init__()
        from torch_geometric.nn import GINEConv

        def mlp():
            return nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))

        self.inp = nn.Linear(in_dim, hidden)
        self.ego = nn.Parameter(torch.zeros(hidden))
        self.fwd = nn.ModuleList([GINEConv(mlp(), edge_dim=edge_dim) for _ in range(layers)])
        self.rev = nn.ModuleList([GINEConv(mlp(), edge_dim=edge_dim) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(layers)])
        self.dropout = dropout
        dims = [hidden] + list(mlp_hidden_dims)
        head = []
        for a, b in zip(dims[:-1], dims[1:]):
            head += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(mlp_dropout)]
        self.head = nn.Sequential(*head, nn.Linear(dims[-1], 1))

    def embed(self, x, edge_index, edge_attr, is_reverse, n_seed):
        h = self.inp(x)
        ego = torch.zeros_like(h)
        ego[:n_seed] = self.ego
        h = h + ego
        fwd, rev = ~is_reverse, is_reverse
        for conv_f, conv_r, norm in zip(self.fwd, self.rev, self.norm):
            out = conv_f(h, edge_index[:, fwd], edge_attr[fwd]) + conv_r(h, edge_index[:, rev], edge_attr[rev])
            h = h + nn.functional.dropout(torch.relu(norm(out)), self.dropout, self.training)
        return h[:n_seed]

    def forward(self, x, edge_index, edge_attr, is_reverse, n_seed):
        return self.head(self.embed(x, edge_index, edge_attr, is_reverse, n_seed)).squeeze(-1)


def node_features(src, dst, ts, edge_attr, num_nodes):
    """NODE_FEATURES from the snapshot's edges only."""
    def count(index, weights=None):
        return np.bincount(index, weights=weights, minlength=num_nodes)
    value = np.expm1(edge_attr[:, 0].astype(np.float64))            # log_value is column 0
    zero = edge_attr[:, 1].astype(np.float64)
    plain = edge_attr[:, 2].astype(np.float64)                       # call_plain is column 2
    import pandas as pd
    out_deg, in_deg = count(src), count(dst)
    both = pd.Series(np.r_[ts, ts]).groupby(np.r_[src, dst])
    span = (both.max() - both.min()).reindex(range(num_nodes), fill_value=0).to_numpy()
    active = span / 86400.0
    out_safe = np.maximum(out_deg, 1)
    return np.column_stack([np.log1p(in_deg), np.log1p(out_deg), np.log1p(count(dst, value)),
                            np.log1p(count(src, value)), count(src, zero) / out_safe,
                            (out_deg - count(src, plain)) / out_safe, np.log1p(active)]).astype(np.float32)


def load_graph(inputs_dir):
    import pandas as pd
    edges = np.load(Path(inputs_dir) / "graph" / "edges.npz")
    accounts = pd.read_parquet(Path(inputs_dir) / "accounts.parquet")
    return {k: edges[k] for k in ("src", "dst", "timestamp", "edge_attr")}, accounts


def snapshot(edges, cut, num_nodes, scaler=None):
    """Data for the edges at or before `cut`: forward and reversed copies, flagged."""
    from torch_geometric.data import Data
    n = int(np.searchsorted(edges["timestamp"], cut, side="right"))
    src, dst, ts = edges["src"][:n].astype(np.int64), edges["dst"][:n].astype(np.int64), edges["timestamp"][:n]
    attr = edges["edge_attr"][:n].astype(np.float32)
    x = node_features(src, dst, ts, attr, num_nodes)
    if scaler is None:
        active = x[:, 0] + x[:, 1] > 0
        scaler = (x[active].mean(0), x[active].std(0) + 1e-6)
    x = (x - scaler[0]) / scaler[1]
    edge_index = torch.from_numpy(np.stack([np.r_[src, dst], np.r_[dst, src]]))
    edge_attr = torch.from_numpy(np.r_[attr, attr])
    is_reverse = torch.cat([torch.zeros(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool)])
    data = Data(x=torch.from_numpy(x), edge_index=edge_index, edge_attr=edge_attr, num_nodes=num_nodes)
    data.edge_is_reverse = is_reverse          # "edge" in the name: sliced with the sampled edges
    return data, scaler


def train_structural(seed, inputs_dir=INPUTS, scope=SCOPE, config=None, device=None, log=print):
    from torch_geometric.loader import NeighborLoader
    cfg = config or CONFIG["structural"]
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    directory = run_dir(scope, "structural", seed)
    ident = identity("structural", seed, inputs_dir, cfg)
    if completed(scope, "structural", seed, ident):
        log(f"structural seed {seed}: already complete")
        return None
    directory.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    edges, accounts = load_graph(inputs_dir)
    num_nodes = int(max(edges["src"].max(), edges["dst"].max(), accounts["account_id"].max())) + 1
    cuts = accounts.groupby("split")["cut"].first().to_dict()
    graphs, scaler = {}, None
    for split in SPLITS:                                  # train first: its scaler is applied to all
        graphs[split], scaler = snapshot(edges, cuts[split], num_nodes, scaler)
        log(f"  [{stamp()}] structural seed {seed}: {split} snapshot, {graphs[split].num_edges // 2:,} edges at or before the cut")
    members = {s: accounts[accounts["split"] == s] for s in SPLITS}
    model = DirGINE(len(NODE_FEATURES), graphs["train"].edge_attr.shape[1], cfg["hidden"], cfg["layers"],
                    cfg["dropout"], tuple(cfg["mlp_hidden_dims"]), cfg["mlp_dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight(members["train"]["label"], device))
    labels = {s: torch.tensor(members[s]["label"].to_numpy(), dtype=torch.float32) for s in SPLITS}

    loaders = {}
    for split in SPLITS:
        nodes = torch.from_numpy(members[split]["account_id"].to_numpy().astype(np.int64))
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
        exports[split] = (members[split]["account_id"].to_numpy(), emb, probs, members[split]["label"].to_numpy())
    return finish(directory, ident, exports, stopper, history, exports["val"][2], strict=False,
                  extra={"node_features": list(NODE_FEATURES), "snapshot_edges": {s: graphs[s].num_edges // 2 for s in SPLITS}})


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
        print(f"{view}: {len(done)}/5 complete {done}")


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
