"""Native Illustrious RAW adapters and signed unions, including historical mid-block fits."""
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import json

import torch
from torch import nn
from safetensors import safe_open

from .model import IDENTITY

MODEL = "illustrious-xl-v2"
RAW_PROFILE = "illustrious-xl-v2-unified-v22-epsilon"
_V21_RAW_PROFILE = "illustrious-xl-v2-unified-v21-epsilon"
_V20_RAW_PROFILE = "illustrious-xl-v2-unified-v20-epsilon"
_V17_RAW_PROFILE = "illustrious-xl-v2-unified-v17-epsilon"
_PAIRED_RELEASE = {
    RAW_PROFILE: "0.20.0",
    _V21_RAW_PROFILE: "0.19.1",
    _V20_RAW_PROFILE: "0.18.1",
    _V17_RAW_PROFILE: "0.17.0",
}
_RAW_PROFILES = (*_PAIRED_RELEASE, "illustrious-xl-v2-empf-epsilon")
RUNTIME_IDENTITY = dict(IDENTITY, unet_dtype="bfloat16", clip_dtype="float16", vae_dtype="float32")


# Archived anima-2b-v2 (cycle28) RAWs keep their format; fresh fits use joint2.
PAIRED_FORMAT = "illustrious-xl-v2-paired-form-v1"
JOINT2_FORMAT = "illustrious-xl-v2-joint2-v1"
PAIRED_FORMATS = (JOINT2_FORMAT, PAIRED_FORMAT)


def _paired_profile(key):
    """The core paired profile for a paired RAW format or a formulation stamp."""
    from particle_sliders.paired_profiles import ARCHIVED, FRESH, PROFILES
    profiles = {JOINT2_FORMAT: PROFILES[FRESH], PAIRED_FORMAT: PROFILES[ARCHIVED], **PROFILES}
    if key not in profiles:
        raise ValueError(f"Unknown Illustrious paired formulation {key!r}")
    return profiles[key]


class PairedAdapter(nn.Module):
    def __init__(self, block, *, formulation=None):
        super().__init__()
        from particle_sliders.paired_profiles import FRESH
        profile = _paired_profile(FRESH if formulation is None else formulation)
        self.formulation = profile.name
        layers = [(name, module) for name, module in block.named_modules()
                  if isinstance(module, nn.Linear) and name.endswith(("to_q", "to_k", "to_v", "to_out.0"))]
        if not layers:
            raise ValueError("No native Illustrious attention projections")
        self.names = [name for name, _ in layers]
        self.particles, net = profile.bank()
        if net is not None:
            # joint2: one shared mixing net for every branch, owned and saved here once.
            self.net = net
        self.branches = nn.ModuleList(profile.new_branch(layer.in_features, layer.out_features, net)
                                      for _, layer in layers)

    @property
    def format(self):
        from particle_sliders import joint2
        return JOINT2_FORMAT if self.formulation == joint2.PROFILE else PAIRED_FORMAT

    def export(self, path, *, model_identity, normalization, manifest_hash, step):
        from safetensors.torch import save_file
        geometry = _paired_profile(self.formulation).geometry
        if len(manifest_hash) != 64 or normalization.get("ema_decay") is not None:
            raise ValueError("Expected a provenance-bound RAW export")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(format=self.format, architecture=geometry(), targets=self.names, weights="live",
                    normalization=normalization, model_identity=model_identity, manifest_sha256=manifest_hash, step=step)
        with TemporaryDirectory(dir=path.parent) as temp:
            candidate = Path(temp) / "raw"
            save_file({k: v.detach().cpu().contiguous() for k,v in self.state_dict().items()},
                      str(candidate), metadata={"anima": json.dumps(meta, sort_keys=True)})
            os.link(candidate, path)


def _metadata(path):
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return json.loads((handle.metadata() or {}).get("anima", "{}"))


@lru_cache(maxsize=1)
def _full_layout():
    """Create only the pinned native U-Net structure and sizes for offline merge validation."""
    from diffusers import UNet2DConditionModel
    from importlib.resources import files
    config = json.loads(files(__package__).joinpath("unet-config.json").read_text())
    with torch.device("meta"):
        return UNet2DConditionModel.from_config(config)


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
    meta = _metadata(path)
    paired = meta.get("format") in PAIRED_FORMATS
    expected = [dict(profile=p, ema_decay=None) for p in _RAW_PROFILES]
    if paired:
        profile = _paired_profile(meta["format"])
        normalization = meta.get("normalization")
        label = normalization.get("profile") if isinstance(normalization, dict) else None
        # Both the native paired writer and Vibe bind this label to the trainer.
        if not isinstance(label, str) or label not in _PAIRED_RELEASE:
            raise ValueError("Unknown Illustrious paired RAW profile")
        geometry = profile.geometry(pg_version=_PAIRED_RELEASE[label])
        expected.append(dict(profile=label, ema_decay=None, formulation=profile.name, geometry=geometry))
    if (meta.get("model_identity") != identity or meta.get("weights") != "live"
            or meta.get("normalization") not in expected):
        raise ValueError("expected an Illustrious-XL v2.0 RAW adapter")
    if not paired:
        # Historical mid-block RAWs only; lumen_studio.particles checks its own stamp on import.
        from lumen_studio.particles import ParticleAdapter
    with torch.random.fork_rng(devices=[]):
        adapter = PairedAdapter(block, formulation=profile.name) if paired else ParticleAdapter(block)
    if paired:
        from lumen_studio.checkpoint_validation import validated_tensor_state
        from safetensors.torch import load_file
        if meta.get("architecture") != geometry or meta.get("targets") != adapter.names:
            raise ValueError("Incompatible Illustrious paired attention geometry")
        adapter.load_state_dict(validated_tensor_state(load_file(str(path)), adapter.state_dict()), strict=True)
    else:
        adapter.load_export(str(path), model_identity=identity)
    return adapter.eval()


def merge(request):
    from particle_slider_merging.union import write_union
    if request["model"] != MODEL:
        raise ValueError(f"expected model {MODEL}")
    block = _projection_layout()
    def validate(path, model):
        paired = _metadata(path).get("format") in PAIRED_FORMATS
        load_leaf(path, _full_layout() if paired else block)
        return dict(RUNTIME_IDENTITY, targets="unet.all_attention") if paired else RUNTIME_IDENTITY
    return write_union(request, validate=validate)


def load_rack(path, runtime):
    """Expand one saved union (or one RAW file) into a product-native rack."""
    with safe_open(str(path), framework="pt") as handle:
        merged = "particle_slider_union" in (handle.metadata() or {})
    if merged:
        from particle_slider_merging.union import open_union
        entries = open_union(path, model=MODEL)
    else:
        entries = nullcontext(((path, 1.),))
    with entries as sources:
        loaded = []
        for source, strength in sources:
            paired = _metadata(source).get("format") in PAIRED_FORMATS
            block = runtime.projection_block(paired)
            if loaded and block is not loaded[0][0]:
                raise ValueError("Mixed mid-block and full-U-Net leaves require separate mixers")
            loaded.append((block, load_leaf(source, block, identity=runtime.identity).to(runtime.device), strength))
        return loaded
