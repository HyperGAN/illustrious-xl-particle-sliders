import json

from PIL import Image
import pytest
import torch
from torch import nn

from lumen_studio.particles import Mixer
from particle_sliders.engine import _hash

from illustrious_sliders import cli, vibe
from illustrious_sliders.runtime import RAW_PROFILE, Runtime
from illustrious_sliders.training import TeacherRow


class TinySDXL(Runtime):
    def __init__(self):
        self.device = torch.device("cpu")
        self.identity = {"model": "Tiny SDXL CPU fixture"}
        self.block = nn.Module()
        self.block.to_q = nn.Linear(4, 4).eval().requires_grad_(False)
        self.mixer = Mixer(self.block)
        self.slider_weights = {"slider": 1.}

    def encode(self, prompt, size):
        value = 1. if prompt == "positive" else 0.
        return (torch.zeros(1, 1), torch.tensor([[value]]), torch.zeros(1, 1)), None

    def predict(self, sample, time, condition, strength=0.):
        with self.mixer.scales({"slider": strength}):
            values = sample.movedim(1, -1) + condition[1].squeeze(0) * time
            return self.block.to_q(values).movedim(-1, 1)

    @torch.no_grad()
    def render(self, prompt, seed, *, steps, size, strength=0., observe=None):
        condition, _ = self.encode(prompt, size)
        latent = torch.linspace(-.5, .5, 64).reshape(1, 4, 4, 4)
        for index in range(steps):
            time = torch.tensor(index + 1.)
            latent = latent + .1 * self.predict(latent, time, condition, strength)
            if observe is not None:
                observe(index, latent, time, condition, self.predict(latent, time, condition, strength))
        return Image.new("RGB", (4, 4)), {"steps": steps}


@pytest.mark.parametrize("policy", ["paired-up-v2", "raw"])
def test_cli_train_uses_unified_v22_and_exports_live_adapter(tmp_path, monkeypatch, policy):
    from particle_sliders.export_v2 import verify_receipt
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        runtime = TinySDXL()
    base = _hash(runtime.block.state_dict())
    monkeypatch.setattr("illustrious_sliders.runtime.Runtime", lambda model: runtime)
    observed = []
    render = runtime.render
    def capture(*args, **kwargs):
        if kwargs.get("strength"):
            observed.append(_hash(runtime.mixer.adapters["slider"].state_dict()))
        return render(*args, **kwargs)
    monkeypatch.setattr(runtime, "render", capture)
    out = tmp_path / "trained"
    flags = ["--export-policy", "raw"] if policy == "raw" else []
    cli.main(["train", "fixture", "plain", str(out), "--treatment", "positive", "--steps", "2", *flags])

    start = torch.load(out / "FULL0.pt", weights_only=True)
    end = torch.load(out / "FULL1.pt", weights_only=True)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["export_policy"] == policy
    assert manifest["particlegan"] == "0.20.1"
    assert manifest["formulation"] == "particle-joint2-r16-v1"
    assert manifest["geometry"]["spectral_norm"] == "fixed-stateless"
    assert manifest["geometry"]["shared_net"] is True
    assert end["network"]["particles"].shape == (256, 4)
    assert manifest["preset"] == "unified_v22"
    assert manifest["ema_decay"] is None
    assert end["config"]["recipe"]["critic_formulation"] == "unified_v22"
    assert end["config"]["recipe"]["ema_decay"] == 0.
    assert end["completed_steps"] == 1
    assert _hash(start["network"]) != _hash(end["network"])
    assert _hash(runtime.block.state_dict()) == base
    assert not runtime.mixer.adapters and not runtime.mixer.handles

    runtime.load_raw(out / "RAW1.safetensors")
    loaded = runtime.mixer.adapters["slider"].state_dict()
    assert observed == [_hash(loaded)]
    if policy == "raw":
        assert _hash(loaded) == _hash(end["network"])
        assert not list(out.glob("*.export-v2.json"))
    else:
        receipt = verify_receipt(out / "RAW1.safetensors")
        assert receipt["report"]["num_groups"] == 1
        assert (_hash(loaded) == _hash(end["network"])) == (receipt["status"] == "identity")
    assert RAW_PROFILE == vibe.VibeHost.raw_profile == "illustrious-xl-v2-unified-v22-epsilon"


def test_vibe_game_resumes_unified_v22_exactly(monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        runtime = TinySDXL()
    monkeypatch.setattr(vibe, "Runtime", lambda model: runtime)
    host = vibe.VibeHost("fixture")
    plain, positive = host.encode("plain"), host.encode("positive")
    sample = torch.linspace(-.5, .5, 64).reshape(1, 4, 4, 4)
    rows = [
        TeacherRow(sample, time, plain, runtime.predict(sample, time, plain),
                   runtime.predict(sample, time, positive))
        for time in (torch.tensor(1.), torch.tensor(2.))
    ]
    conditions = torch.stack([host.features(row.condition, row.timestep, i, 0) for i, row in enumerate(rows)])
    assert host.rates == pytest.approx((.00075, .009, .03))
    assert host.legacy_rates == pytest.approx((.014, .021, .0406))
    with host.game(rows, conditions, None, 31, 2, {}) as (game, _, _, initialization):
        assert torch.equal(game.evaluate(0), rows[0].neutral)
        assert game.step()["step"] == 1
        halfway = game.state_dict()
        assert game.step()["step"] == 2
        final = game.state_dict()
    initial = dict(adapter=halfway["network"], critic=halfway["critic"], initialization=initialization)
    with host.game(rows, conditions, initial, 31, 2, {}) as (game, _, _, _):
        game.load_state_dict(halfway)
        assert game.step()["step"] == 2
        assert _hash(game.state_dict()) == _hash(final)
    assert not runtime.mixer.adapters and not runtime.mixer.handles


@pytest.mark.parametrize("profile", ["joint2", "anima_v2"])
def test_native_paired_raw_union_and_full_unet_placement(tmp_path, monkeypatch, profile):
    # Fresh fits export joint2; archived anima-2b-v2 (cycle28) RAWs keep loading beside them.
    from importlib import import_module
    from particle_slider_merging.task import merge as run_merge
    from illustrious_sliders import merging
    from types import SimpleNamespace
    source_profile = import_module(f"particle_sliders.{profile}")
    geometry = source_profile.geometry

    def attention():
        m = nn.Module()
        for key in ("to_q", "to_k", "to_v"):
            m.add_module(key, nn.Linear(4, 4))
        m.to_out = nn.Sequential(nn.Linear(4, 4))
        return m

    unet = nn.Module()
    unet.mid_block = nn.Module()
    unet.mid_block.attentions = nn.ModuleList([attention()])
    unet.down = attention()
    runtime = Runtime.__new__(Runtime)
    runtime.identity, runtime.device = merging.RUNTIME_IDENTITY, torch.device("cpu")
    runtime.pipe = SimpleNamespace(unet=unet)
    runtime.block = unet.mid_block.attentions[0]
    runtime.mixer = Mixer(runtime.block)
    monkeypatch.setattr(merging, "_full_layout", lambda: unet)
    path = tmp_path / "raw.safetensors"
    trained = merging.PairedAdapter(unet, formulation=None if profile == "joint2" else source_profile.PROFILE)
    assert trained.formulation == source_profile.PROFILE
    with torch.no_grad():
        for branch in trained.branches:
            branch.up.weight.normal_()
    trained.export(path, normalization=dict(profile=merging.RAW_PROFILE, ema_decay=None),
                   manifest_hash="c"*64, step=1, model_identity=runtime.identity)
    assert merging._metadata(path)["architecture"] == geometry()
    assert merging._metadata(path)["format"] == (merging.JOINT2_FORMAT if profile == "joint2" else merging.PAIRED_FORMAT)
    # Reconstruct a v17 file with the same tensor layout and check both parts of its stamp.
    from safetensors.torch import load_file, save_file

    older = tmp_path / "older.safetensors"
    meta = merging._metadata(path)
    meta["normalization"]["profile"] = "illustrious-xl-v2-unified-v17-epsilon"
    save_file(load_file(path), older, metadata={"anima": json.dumps(meta)})
    with pytest.raises(ValueError, match="geometry"):
        merging.load_leaf(older, unet, identity=runtime.identity)
    meta["architecture"]["preset"] = "unified_v17"
    save_file(load_file(path), older, metadata={"anima": json.dumps(meta)})
    assert merging.load_leaf(older, unet, identity=runtime.identity).formulation == source_profile.PROFILE
    runtime.load_raw(path)
    assert runtime.mixer.adapters["slider"].formulation == source_profile.PROFILE
    assert runtime.block is unet and len(runtime.mixer.handles) == 8
    x = torch.rand(2,4)
    with runtime.mixer.scales({"slider":1}):
        observed = unet.down.to_q(x)
    baseline = unet.down.to_q(x)
    assert not torch.equal(observed,baseline)
    # Signed union reload reproduces the source at its declared gain.
    union = tmp_path / "union.safetensors"
    run_merge(merging.MODEL, [(path,-.5),(path,1.)], union, provider=merging.merge)
    runtime.load_raw(union)
    with runtime.mixer.scales(runtime.slider_weights):
        torch.testing.assert_close(unet.down.to_q(x), baseline + .5*(observed-baseline))
