"""Loads openvla-mini's code (MiniVLA, issue #1911) without its training-stack imports.

openvla-mini (https://github.com/Stanford-ILIAD/openvla-mini; clone in ~/src/openvla-mini or $OPENVLA_MINI) runs MiniVLA through
`prismatic.models.load.load_vla` and `OpenVLA.predict_action`. Its package __init__ files pull in the RLDS data pipeline (dlimp, TensorFlow): this
module registers a bare `prismatic.vla` package so that `prismatic.vla.action_tokenizer` imports alone, and sets PRISMATIC_DATA_ROOT (a dataset config
reads it at import time). The VQ action tokenizers import `vqvae.vqvae` from vq_bet_official (https://github.com/jayLEE0301/vq_bet_official; clone in
~/src/vq_bet_official or $VQ_BET), which brings its own vector_quantize_pytorch. timm.create_model is patched to skip the pretrained DINOv2 / SigLIP
download (the checkpoint overwrites every tower weight), or to the tiny towers of tiny_vits.py for checkpoints of mk_tiny_minivla.py.
"""
import os
import sys
import types
from pathlib import Path

ROOT = Path(os.environ.get("OPENVLA_MINI", Path.home() / "src" / "openvla-mini"))
VQ_BET = Path(os.environ.get("VQ_BET", Path.home() / "src" / "vq_bet_official"))
os.environ.setdefault("PRISMATIC_DATA_ROOT", "/nonexistent")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(VQ_BET))

import timm  # noqa: E402

_create = timm.create_model


def use_tiny_towers():
    """Builds the towers as tiny_vits.py's (checkpoints of mk_tiny_minivla.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tiny_vits import tiny

    def create(name, pretrained=False, **kwargs):
        # openvla-mini takes each tower's normalization from timm's data config: give the tiny towers the real ones' (SigLIP: 0.5, DINOv2: ImageNet).
        model = tiny(name, **kwargs)
        half = "siglip" in name
        model.pretrained_cfg = dict(getattr(model, "pretrained_cfg", None) or {}, mean=(0.5,) * 3 if half else (0.485, 0.456, 0.406),
                                    std=(0.5,) * 3 if half else (0.229, 0.224, 0.225), interpolation="bicubic", crop_pct=1.0)
        return model

    timm.create_model = create


def _no_download(name, pretrained=False, **kwargs):
    return _create(name, pretrained=False, **kwargs)


timm.create_model = _no_download

_vla = types.ModuleType("prismatic.vla")
_vla.__path__ = [str(ROOT / "prismatic" / "vla")]
sys.modules["prismatic.vla"] = _vla  # before prismatic/__init__, which imports prismatic.models → prismatic.vla.action_tokenizer

from prismatic.models.load import load_vla  # noqa: E402,F401
from prismatic.vla.action_tokenizer import ACTION_TOKENIZERS, VQActionTokenizer  # noqa: E402,F401
