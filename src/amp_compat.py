"""
amp_compat.py
-------------
Mixed-precision helpers that work across the torch versions this project meets.

`torch.cuda.amp.GradScaler` / `autocast` are deprecated and warn on every
construction in torch >= 2.4, which buried real log lines during Colab runs.
The replacement `torch.amp.*` API takes an explicit device type — but it only
arrived in torch 2.3, and `infra/requirements-train.txt` pins **torch 2.2.0**,
which does not expose it. Colab, meanwhile, ships something newer again.

So neither API alone is correct everywhere: the new one breaks the declared
training environment, the old one warns on the environment actually in use.
These wrappers pick whichever exists, so the same source runs unchanged on
2.2 (pinned), 2.3 (local tests) and 2.8 (Colab).
"""

from __future__ import annotations

import torch

__all__ = ["grad_scaler", "autocast"]


def grad_scaler(enabled: bool):
    """GradScaler for CUDA, however this torch spells it."""
    modern = getattr(torch, "amp", None)
    if modern is not None and hasattr(modern, "GradScaler"):
        try:
            return modern.GradScaler("cuda", enabled=enabled)
        except TypeError:
            pass  # torch 2.2 exposes torch.amp without the device argument
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast(enabled: bool):
    """Autocast context for CUDA, however this torch spells it."""
    modern = getattr(torch, "amp", None)
    if modern is not None and hasattr(modern, "autocast"):
        try:
            return modern.autocast("cuda", enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.autocast(enabled=enabled)
