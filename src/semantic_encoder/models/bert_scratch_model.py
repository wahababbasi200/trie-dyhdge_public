"""
bert_scratch_model.py
---------------------
From-scratch domain-BERT training.

Unlike `distilbert_model.py`, this does NOT load pretrained weights or an
English WordPiece tokenizer. Instead:

  • A word-level tokenizer is built directly over the 34-token domain
    vocabulary from `src/data/tokenizer.py:VOCAB`. Every domain token
    (AMT_HIGH, BAL_EXACT_DEBIT, SEG_MICRO, …) and every special
    ([CLS], [SEP], [PAD], [MASK], [UNK]) maps to exactly one ID — no
    subword splitting.
  • A small BertConfig is instantiated with `vocab_size == len(tokenizer)`
    so the embedding matrix is correct from the start; no `add_tokens`
    or `resize_token_embeddings` dance is needed.
  • Weights are random-initialised. MLM domain pretraining does ALL the
    representation learning; there is no English prior to fall back on.

After `pretrain_mlm_scratch()` finishes, the backbone + tokenizer are saved
under `save_path`. The existing `train_distilbert()` in `distilbert_model.py`
can then load this directory like any other HuggingFace model and run the
fine-tune loop — `AutoModel.from_pretrained` / `AutoTokenizer.from_pretrained`
both work transparently on the saved PreTrainedTokenizerFast + BertModel.
"""

from __future__ import annotations

import json as _json
import logging
from pathlib import Path
from typing import List, Optional

import torch

from src import amp_compat
from torch.utils.data import DataLoader
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    BertConfig,
    BertForMaskedLM,
    DataCollatorForLanguageModeling,
    PreTrainedTokenizerFast,
)

from src.semantic_encoder.data.tokenizer import VOCAB
from src.semantic_encoder.models.distilbert_model import MLMDataset

logger = logging.getLogger(__name__)


# ─── Tokenizer ───────────────────────────────────────────────────────────────

def build_scratch_tokenizer(vocab: Optional[List[str]] = None) -> PreTrainedTokenizerFast:
    """
    Word-level tokenizer over the closed domain vocabulary.

    Every token in the serialised token string (including literal [CLS] and
    [SEP] that were emitted by the sequence builder) maps to exactly one ID.
    No post-processor is configured, so calling the tokenizer does NOT add
    extra [CLS]/[SEP] — the strings already contain them.

    `vocab` defaults to PaySim's 34 tokens. IBM-AML publishes its own 36-token
    vocabulary in `tokenizer_config.json`; pass it through, because 13 of those
    tokens (FMT_*, CUR_*, BANK_*, ROLE_*) do not exist in PaySim's and would
    otherwise all collapse to [UNK].
    """
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    domain = [t for t in (VOCAB if vocab is None else vocab) if t not in specials]
    vocab_list = specials + domain
    vocab_dict = {t: i for i, t in enumerate(vocab_list)}

    tk = Tokenizer(models.WordLevel(vocab=vocab_dict, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()

    return PreTrainedTokenizerFast(
        tokenizer_object=tk,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )


def build_scratch_config(cfg_scratch: dict, vocab_size: int) -> BertConfig:
    """Small BertConfig with the domain vocabulary wired in."""
    return BertConfig(
        vocab_size=vocab_size,
        hidden_size=cfg_scratch.get("hidden_size", 128),
        num_hidden_layers=cfg_scratch.get("num_hidden_layers", 4),
        num_attention_heads=cfg_scratch.get("num_attention_heads", 4),
        intermediate_size=cfg_scratch.get("intermediate_size", 512),
        max_position_embeddings=cfg_scratch.get("max_length", 256),
        type_vocab_size=2,
        pad_token_id=0,
    )


# ─── MLM domain pretraining from scratch ─────────────────────────────────────

def pretrain_mlm_scratch(
    train_token_strings: List[str],
    save_path: "str | Path",
    cfg_scratch: dict,
    seed: int = 42,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional["str | Path"] = None,
    vocab: Optional[List[str]] = None,
    input_fingerprint: Optional[str] = None,
    on_epoch_end=None,
) -> str:
    """
    Random-init a small BERT and train it on the domain MLM objective.

    All representation learning happens here — there is no pretrained English
    prior. The vocabulary is closed (~39 tokens) so MLM converges fast even
    on limited epochs.

    Returns
    -------
    str : path to the directory containing the saved backbone + tokenizer,
          ready for `AutoModel.from_pretrained(...)` and fine-tuning.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    from src.provenance import checkpoint_identity, atomic_torch_save, atomic_json
    if checkpoint_path is not None:
        checkpoint_identity(checkpoint_path, input_fingerprint,
                            {'phase': 'mlm', 'seed': seed, 'config': cfg_scratch, 'vocab': vocab})
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    tokenizer = build_scratch_tokenizer(vocab)
    config = build_scratch_config(cfg_scratch, tokenizer.vocab_size)

    mlm_epochs = cfg_scratch.get("mlm_epochs", 15)
    mlm_lr = cfg_scratch.get("mlm_lr", 5e-4)
    mlm_batch_size = cfg_scratch.get("mlm_batch_size", 128)
    mlm_probability = cfg_scratch.get("mlm_probability", 0.15)
    max_length = cfg_scratch.get("max_length", 256)

    logger.info(
        "From-scratch BERT: vocab=%d hidden=%d layers=%d heads=%d ff=%d max_len=%d",
        config.vocab_size, config.hidden_size, config.num_hidden_layers,
        config.num_attention_heads, config.intermediate_size, max_length,
    )

    model = BertForMaskedLM(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Scratch BERT params: %.2fM", n_params / 1e6)

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability,
    )
    dataset = MLMDataset(train_token_strings, tokenizer, max_length)
    loader = DataLoader(
        dataset,
        batch_size=mlm_batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=2,
        persistent_workers=True,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=mlm_lr)
    scaler = amp_compat.grad_scaler(enabled=device.type == "cuda")

    # Checkpoint resume
    start_epoch = 1
    _ckpt_dir = None
    if checkpoint_path is not None:
        _ckpt_dir = Path(checkpoint_path)
        _ckpt_dir.mkdir(parents=True, exist_ok=True)
        _prog = _ckpt_dir / "progress.json"
        _ckpt = _ckpt_dir / "checkpoint.pt"
        if _prog.exists() and _ckpt.exists():
            _state = _json.loads(_prog.read_text())
            # A checkpoint built from different inputs must not be resumed:
            # the rebuild changes token sequences without changing their shape.
            _recorded = _state.get("input_fingerprint")
            if (input_fingerprint is not None and _recorded != input_fingerprint):
                raise RuntimeError(
                    f"MLM checkpoint at {_ckpt} was built from inputs "
                    f"{_recorded}, current inputs are {input_fingerprint}. "
                    "Delete this seed's checkpoint directory and retrain.")
            _epoch_done = _state.get("epoch_done", 0)
            # Even a completed epoch checkpoint must be loaded: interruption
            # can happen before backbone/tokenizer export, leaving an empty or
            # partial save_path. Re-export below without repeating an epoch.
            if _epoch_done > 0:
                logger.info(
                    "Resuming scratch MLM from epoch %d/%d",
                    _epoch_done + 1, mlm_epochs,
                )
                _saved = torch.load(_ckpt, map_location=device)
                model.load_state_dict(_saved["model_state"])
                optimizer.load_state_dict(_saved["optimizer_state"])
                if _saved.get("scaler_state"):
                    scaler.load_state_dict(_saved["scaler_state"])
                start_epoch = _saved.get("epoch_done", _epoch_done) + 1

    use_amp = device.type == "cuda"
    model.train()
    for epoch in range(start_epoch, mlm_epochs + 1):
        total_loss = 0.0
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad()
            with amp_compat.autocast(enabled=use_amp):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            scaler.scale(outputs.loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += outputs.loss.item()
        avg_loss = total_loss / len(loader)
        logger.info("Scratch MLM epoch %d/%d  loss=%.4f", epoch, mlm_epochs, avg_loss)

        if _ckpt_dir is not None:
            atomic_torch_save(
                {
                    "epoch_done": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                },
                _ckpt_dir / "checkpoint.pt",
            )
            atomic_json(_ckpt_dir / "progress.json", {"epoch_done": epoch, "input_fingerprint": input_fingerprint})
        if on_epoch_end is not None:
            on_epoch_end(epoch)        # e.g. a periodic backup, after the epoch's checkpoint is on disk

    # Save backbone (BertModel) and tokenizer — AutoModel / AutoTokenizer
    # will load this directory transparently for the fine-tune phase.
    model.bert.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    logger.info("Scratch BERT backbone + tokenizer saved → %s", save_path)
    return str(save_path)
