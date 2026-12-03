"""Native signed unions of the Illustrious-XL v2 mid-block RAW adapters."""
from contextlib import nullcontext
import json

import torch
from torch import nn
from safetensors import safe_open

from .model import IDENTITY

MODEL = "illustrious-xl-v2"
RAW_PROFILE = "illustrious-xl-v2-unified-v17-epsilon"
_RAW_PROFILES = (RAW_PROFILE, "illustrious-xl-v2-empf-epsilon")
RUNTIME_IDENTITY = dict(IDENTITY, unet_dtype="bfloat16", clip_dtype="float16", vae_dtype="float32")


def _projection_layout():
    """The fixed ten-transformer-block SDXL mid block, without allocating its base weights."""
    block = nn.Module()
    for idx in range(10):
        for attention in ("attn1", "attn2"):
            for projection in ("to_q", "to_k", "to_v", "to_out.0"):
                name = f"transformer_blocks.{idx}.{attention}.{projection}"
                width = 2048 if attention == "attn2" and projection in ("to_k", "to_v") else 1280
                parent = block
                *parts, leaf = name.split(".")
                for part in parts:
                    if part not in parent._modules:
                        parent.add_module(part, nn.Module())
                    parent = parent.get_submodule(part)
                parent.add_module(leaf, nn.Linear(width, 1280, bias=False, device="meta"))
    return block


def load_leaf(path, block, *, identity=RUNTIME_IDENTITY):
    from lumen_studio.particles import ParticleAdapter
    with safe_open(str(path), framework="pt") as handle:
        meta = json.loads((handle.metadata() or {}).get("anima", "{}"))
    if (meta.get("model_identity") != identity or meta.get("weights") != "live"
            or meta.get("normalization") not in (
                {"profile": profile, "ema_decay": None} for profile in _RAW_PROFILES
            )):
        raise ValueError("expected an Illustrious-XL v2.0 RAW adapter")
    # Adapter construction initializes weights before the native schema validates
    # and replaces them. Loading a file should preserve caller RNG state.
    with torch.random.fork_rng(devices=[]):
        adapter = ParticleAdapter(block)
    adapter.load_export(str(path), model_identity=identity)
    return adapter.eval()


def merge(request):
    from particle_slider_merging.union import write_union
    if request["model"] != MODEL:
        raise ValueError(f"expected model {MODEL}")
    block = _projection_layout()
    def validate(path, model):
        load_leaf(path, block)
        return RUNTIME_IDENTITY
    return write_union(request, validate=validate)


def load_rack(path, block, device, *, identity):
    """Expand one saved union (or one RAW file) into a product-native rack."""
    with safe_open(str(path), framework="pt") as handle:
        merged = "particle_slider_union" in (handle.metadata() or {})
    if merged:
        from particle_slider_merging.union import open_union
        entries = open_union(path, model=MODEL)
    else:
        entries = nullcontext(((path, 1.),))
    with entries as sources:
        return [(load_leaf(source, block, identity=identity).to(device), strength) for source, strength in sources]
