"""Loads the openvla-oft repository's code without its heavy package imports (issue #1807).

openvla-oft's checkpoints run their remote code (modeling_prismatic.py), which imports `prismatic.training.train_utils` and `prismatic.vla.constants`;
the package's __init__ files pull in the whole training stack. This module registers bare `prismatic`, `prismatic.training`, `prismatic.vla` and
`prismatic.models` packages over a clone of https://github.com/moojink/openvla-oft (env OPENVLA_OFT, default ~/src/openvla-oft), stubs diffusers'
DDIMScheduler (only the diffusion head uses it), and patches scaled-dot-product attention to be bidirectional and unmasked: openvla-oft requires
moojink/transformers-openvla-oft, a transformers 4.40.1 fork whose Llama SDPA attention runs with is_causal=False and the last row of the causal mask
broadcast to every row (all zeros for one unpadded sequence), so every token attends to every token. The timm towers call SDPA without masks, so the
patch does not change them. `prismatic.vla.constants` picks the robot platform from the command line (LIBERO / ALOHA / BRIDGE); keep the dataset key
on the command line.
"""
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get("OPENVLA_OFT", Path.home() / "src" / "openvla-oft"))


def _package(name, path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


_package("prismatic", ROOT / "prismatic")
for sub in ("training", "vla", "models"):
    setattr(sys.modules["prismatic"], sub, _package(f"prismatic.{sub}", ROOT / "prismatic" / sub))

for name in ("diffusers", "diffusers.schedulers", "diffusers.schedulers.scheduling_ddim"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["diffusers.schedulers.scheduling_ddim"].DDIMScheduler = object

_sdpa = F.scaled_dot_product_attention


def _bidirectional(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
    return _sdpa(query, key, value, attn_mask=None, dropout_p=dropout_p, is_causal=False, **kwargs)


F.scaled_dot_product_attention = _bidirectional

from prismatic.models.action_heads import L1RegressionActionHead  # noqa: E402,F401
from prismatic.models.film_vit_wrapper import FiLMedPrismaticVisionBackbone  # noqa: E402,F401
from prismatic.models.projectors import ProprioProjector  # noqa: E402,F401
from prismatic.vla import constants  # noqa: E402,F401


def load_state(path):
    """A DDP checkpoint's state dict without the "module." prefix."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
