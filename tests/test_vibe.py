from io import BytesIO

import pytest
from PIL import Image
import torch
from torch import nn

from lumen_studio.particles import Mixer
from particle_sliders import joint2
from particle_sliders_vibe import image_run, image_workflow, read_json, write_json
from illustrious_sliders import cli, vibe
from illustrious_sliders.merging import PairedAdapter


class FixtureReader:
    writer = {"provider": "test", "model": "cpu"}
    config = {"name": "synthetic image fixture"}

    def decide(self, role, images, state, questions):
        with Image.open(BytesIO(images[0])) as image:
            effect, refused_structure, _ = image.getpixel((0, 0))
        if "effect" in questions:
            return {"effect": effect / 255}
        if "broken_structure" in questions and refused_structure:
            return None
        return {key: float(key == "matched") for key in questions}


@pytest.mark.parametrize("outcome", ["zero_gain", "confirmation_refused", "passes"])
def test_public_vibe_requires_heldout_gain_before_export(tmp_path, monkeypatch, outcome):
    # Carry a real RAW through the product loader, and substitute tiny CPU images
    # for denoising. The installed image workflow runs search, both panels and export.
    block = nn.Module()
    block.to_q = nn.Linear(8, 8)
    mixer = Mixer(block)
    identity = {"model": "CPU fixture"}
    raw = tmp_path / "RAW448.safetensors"
    PairedAdapter(block).export(
        raw,
        model_identity=identity,
        normalization={"profile": vibe.VibeHost.raw_profile, "ema_decay": None,
                       "formulation": joint2.PROFILE, "geometry": joint2.geometry()},
        manifest_hash="a" * 64,
        step=448,
    )
    for suffix in (".engine.json", ".scoped.json"):
        write_json(raw.with_suffix(suffix), {"sha256": image_run.pin(raw)["sha256"]})

    def picture(prompt, strength):
        effect = 255 if strength > 0 and outcome != "zero_gain" else 0
        refused = 255 if strength > 0 and outcome == "confirmation_refused" and prompt == "confirmation" else 0
        return Image.new("RGB", (256, 256), (effect, refused, 0))

    runtime = vibe.Runtime.__new__(vibe.Runtime)
    runtime.block = block
    runtime.device = torch.device("cpu")
    runtime.identity = identity
    runtime.mixer = mixer

    def render(prompt, seed, *, strength, **options):
        return picture(prompt, strength), {}

    runtime.render = render
    monkeypatch.setattr(vibe, "Runtime", lambda model: runtime)

    splits = ("search", "ranking", "confirmation")
    grid = {s: [{"id": s, "neutral": s, "seed": i}] for i, s in enumerate(splits)}
    monkeypatch.setattr(image_run, "author_grid", lambda *args, **kwargs: grid)
    monkeypatch.setattr(image_workflow, "collect", lambda run: {"kept": {}})
    monkeypatch.setattr(image_workflow, "train", lambda run, shards, reader: image_run.pin(raw))
    monkeypatch.delenv("NANOGPT_API_KEY", raising=False)
    directory = tmp_path / "run"
    args = ["--vibe", "soft evening light", "--model", "fixture", "--output", str(directory)]
    if outcome == "passes":
        cli.main(args, provider=FixtureReader())
        result = read_json(directory / "result.json")
        assert result["ranking"]["score"] == result["confirmation"]["score"] == 1
        exported = directory / "slider" / "soft-evening-light.safetensors"
        assert image_run.pin(exported)["sha256"] == image_run.pin(raw)["sha256"]
        assert read_json(exported.parent / "use.json")["alpha"] == 1 / 32
    else:
        reason = "No intact strength improved" if outcome == "zero_gain" else "failed confirmation"
        with pytest.raises(ValueError, match=reason):
            cli.main(args, provider=FixtureReader())
        assert not (directory / "slider").exists()
        if outcome == "confirmation_refused":
            assert read_json(directory / "ranking.json")["score"] == 1
            assert read_json(directory / "confirmation.json")["status"] == "unmeasured"
    assert not mixer.adapters and not mixer.handles
