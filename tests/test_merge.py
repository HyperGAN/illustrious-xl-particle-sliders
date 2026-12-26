"""Exercise signed leaf routing and fail-closed cohort selection without a CUDA model."""
import json

import pytest
import torch
from torch import nn
from lumen_studio.particles import Mixer, ParticleAdapter
from particle_slider_merging.task import merge as run_merge

from illustrious_sliders import merging
from illustrious_sliders.runtime import Runtime


@pytest.mark.parametrize("profile", ["particle-joint2-r16-v1", "anima-2b-v2"])
@pytest.mark.parametrize("release,label", [
    ("0.17.0", "unified-v17"), ("0.18.0", "unified-v20"), ("0.18.1", "unified-v20"),
    ("0.19.0", "unified-v21"), ("0.19.1", "unified-v21"), ("0.20.0", "unified-v22"), ("0.20.1", "unified-v22"),
])
def test_paired_raw_replays_only_its_recorded_geometry(tmp_path, profile, release, label):
    from safetensors.torch import save_file
    from particle_sliders.paired_profiles import paired_profile

    block = nn.Module()
    block.to_q = nn.Linear(8, 6, bias=False)
    adapter = merging.PairedAdapter(block, formulation=profile)
    with torch.no_grad():
        adapter.branches[0].up.weight.normal_()
    geometry = paired_profile(profile).geometry(pg_version=release)
    normalization = dict(profile=f"illustrious-xl-v2-{label}-epsilon", ema_decay=None)
    meta = dict(format=adapter.format, architecture=geometry, targets=adapter.names, weights="live",
                model_identity=merging.RUNTIME_IDENTITY, normalization=normalization)
    path = tmp_path / "paired.safetensors"
    for extended in (False, True):
        if extended:
            normalization.update(formulation=profile, geometry=geometry)
        save_file(adapter.state_dict(), path, metadata={"anima": json.dumps(meta)})
        loaded = merging.load_leaf(path, block)
        for key, value in adapter.state_dict().items():
            assert torch.equal(loaded.state_dict()[key], value)
    meta["architecture"] = dict(geometry, preset="unified_v21" if label != "unified-v21" else "unified_v22")
    save_file(adapter.state_dict(), path, metadata={"anima": json.dumps(meta)})
    with pytest.raises(ValueError, match="geometry"):
        merging.load_leaf(path, block)


def test_signed_native_merge_keeps_source_clouds_and_reloads_through_runtime(tmp_path, monkeypatch):
    block = nn.Module()
    block.to_q = nn.Linear(8, 6, bias=False)
    monkeypatch.setattr(merging, "_projection_layout", lambda: block)
    files, refs = [], []
    for idx, profile in enumerate(("illustrious-xl-v2-empf-epsilon", merging.RAW_PROFILE)):
        source = ParticleAdapter(block)
        with torch.no_grad():
            source.branches[0].up.weight.normal_()
        path = tmp_path / f"source{idx}.safetensors"
        source.export(path, model_identity=merging.RUNTIME_IDENTITY,
                      normalization=dict(profile=profile, ema_decay=None),
                      manifest_hash="f"*64, step=1)
        files.append(path)
        refs.append(source)
    out = tmp_path / "merge.safetensors"
    receipt = run_merge(merging.MODEL, list(zip(files, [-.5, 1.5])), out, provider=merging.merge)
    assert receipt["leaf_count"] == 2
    runtime = Runtime.__new__(Runtime)
    runtime.identity = merging.RUNTIME_IDENTITY
    runtime.device = torch.device("cpu")
    runtime.block = block
    runtime.mixer = Mixer(block)
    runtime.load_raw(out)
    x = torch.randn(4, 8)
    for strength in (0, .25, 1, -1):
        with runtime.mixer.scales({k:strength * w for k,w in runtime.slider_weights.items()}):
            result = block.to_q(x)
        unchanged = torch.nn.functional.linear(x, block.to_q.weight)
        reference = sum(w * strength * s.branches[0](x, s.particles) for s, w in zip(refs, [-.5, 1.5]))
        torch.testing.assert_close(result, unchanged + reference)
    # Loading an ordinary leaf replaces the previous union.
    runtime.load_raw(files[0])
    assert runtime.slider_weights == {"slider": 1.}
    with pytest.raises(ValueError, match="illustrious-xl-v2"):
        merging.merge({"model":"illustrious-xl"})
