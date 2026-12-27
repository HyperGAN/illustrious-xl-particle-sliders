from io import BytesIO

import pytest
import torch
from lumen_studio.particles import Mixer
from particle_sliders import joint2
from particle_sliders_vibe import image_run, image_workflow, read_json, write_json
from particle_sliders_vibe.image_targets import TrainingRows
from PIL import Image
from torch import nn

from illustrious_sliders import cli, vibe
from illustrious_sliders.merging import PairedAdapter


class FixtureReader:
    def __init__(self):
        self.writer = {"provider": "test", "model": "cpu"}
        self.config = {"name": "synthetic image fixture"}

    def decide(self, role, images, state, questions):
        with Image.open(BytesIO(images[0])) as image:
            effect, refused_structure, _ = image.getpixel((0, 0))
        if "effect" in questions:
            return {"effect": effect / 255}
        if "broken_structure" in questions and refused_structure:
            return None
        return {key: float(key == "matched") for key in questions}


@pytest.fixture
def cpu_vibe(tmp_path, monkeypatch):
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

    runtime = vibe.Runtime.__new__(vibe.Runtime)
    runtime.block = block
    runtime.device = torch.device("cpu")
    runtime.identity = identity
    runtime.mixer = mixer

    monkeypatch.setattr(vibe, "Runtime", lambda model: runtime)

    splits = ("search", "ranking", "confirmation")
    grid = {s: [{"id": s, "neutral": s, "seed": i}] for i, s in enumerate(splits)}
    monkeypatch.setattr(image_run, "author_grid", lambda *args, **kwargs: grid)
    monkeypatch.delenv("NANOGPT_API_KEY", raising=False)
    return runtime, grid, raw


@pytest.mark.parametrize("outcome", ["zero_gain", "confirmation_refused", "passes"])
def test_public_vibe_requires_heldout_gain_before_export(tmp_path, monkeypatch, cpu_vibe, outcome):
    runtime, _, raw = cpu_vibe

    def render(prompt, seed, *, strength, **options):
        effect = 255 if strength > 0 and outcome != "zero_gain" else 0
        refused = 255 if strength > 0 and outcome == "confirmation_refused" and prompt == "confirmation" else 0
        return Image.new("RGB", (256, 256), (effect, refused, 0)), {}

    runtime.render = render
    monkeypatch.setattr(image_workflow, "collect", lambda run: {"kept": {}})
    monkeypatch.setattr(image_workflow, "train", lambda run, shards, reader: image_run.pin(raw))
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
    assert not runtime.mixer.adapters and not runtime.mixer.handles


@pytest.mark.parametrize("finish_early", [False, True])
def test_public_vibe_reviews_before_freezing_targets(tmp_path, monkeypatch, cpu_vibe, finish_early):
    runtime, grid, raw = cpu_vibe
    # Ordinary scores favor glare. Only the first two scenes have another
    # positive-gain treatment, both below the initial admission threshold.
    fields = {"park-00 dusk": 80, "park-00 dusk cue": 180, "park-01 dusk": 60}
    grid["teaching"] = []
    for i in range(16):
        name = f"park-{i:02d}"
        fields[f"{name} glare"] = 240
        options = [
            {"positive": f"{name} {p}", "explicit": f"{name} {p} cue"}
            for p in ("glare", "dusk", "unchanged")
        ]
        grid["teaching"].append({
            "id": name, "neutral": name, "seed": 10 + i, "framing": "wide", "treatments": options,
        })

    renders, reviews = [], []

    def encode(prompt, size):
        value = torch.tensor([[float(fields.get(prompt, 0))]])
        return (value, value, value), None

    def render(prompt, seed, *, size, steps, strength=0., observe=None, **options):
        renders.append((prompt, seed, observe is not None))
        condition, _ = encode(prompt, size)
        if observe:
            for step in range(steps):
                observe(step, torch.zeros(1), torch.tensor(step), condition, condition[0])
        effect = 255 if strength else fields.get(prompt, 0)
        return Image.new("RGB", (256, 256), (effect, 0, seed)), {}

    runtime.render = render
    runtime.encode = encode
    runtime.predict = lambda sample, time, condition: condition[0]

    class ReviewReader(FixtureReader):
        def decide(self, role, images, state, questions):
            if "useful" not in questions:
                return super().decide(role, images, state, questions)
            assert role == "judge" and len(images) == 2
            with Image.open(BytesIO(images[0])) as off, Image.open(BytesIO(images[1])) as on:
                effect, _, seed = on.getpixel((0, 0))
                assert off.getpixel((0, 0)) == (0, 0, seed)
            reviews.append(effect)
            if finish_early and effect == 60:
                return None
            return {"useful": float(effect == 80)}

    def train(run, shards, reader):
        # The real capture mixes the selected positive with its own explicit
        # cue at 35% on both the neutral and treated sampler trajectories.
        rows = TrainingRows(run.host, shards)
        assert len(shards) == 16
        assert rows[0].target.item() == rows[rows.count - 1].target.item() == 115
        return image_run.pin(raw)

    monkeypatch.setattr(image_workflow, "train", train)
    directory = tmp_path / "reviewed"
    args = ["--vibe", "evening light", "--model", "fixture", "--output", str(directory)]
    provider = ReviewReader()
    if finish_early:
        with pytest.raises(RuntimeError, match="unmeasured"):
            cli.main([*args, "--review-teachers"], provider=provider)
        assert not (directory / "targets").exists()
        cli.main([*args, "--finish-review-early"], provider=provider)
    else:
        cli.main([*args, "--review-teachers"], provider=provider)

    assert reviews == [80, 240, 60]
    teachers = read_json(directory / "teachers.json")
    assert teachers["teacher_review"]["finished_early"] is finish_early
    assert teachers["teacher_review"]["replaced"] == 1
    assert teachers["teacher_review"]["checked"] == (2 if finish_early else 3)
    assert teachers["kept"]["park-00"]["explicit"] == "park-00 dusk cue"
    assert teachers["kept"]["park-01"]["positive"] == "park-01 glare"
    teaching = [r for r in renders if r[0].startswith("park-")]
    captures = [r for r in teaching if r[2]]
    assert len(teaching) - len(captures) == 16 * 4  # OFF plus three options
    assert len(captures) == 16 * 2
    assert captures[:2] == [("park-00", 10, True), ("park-00 dusk", 10, True)]
    exported = directory / "slider" / "evening-light.safetensors"
    assert image_run.pin(exported)["sha256"] == image_run.pin(raw)["sha256"]
    gallery = directory / "teachers.html"
    page = gallery.read_text()
    assert "Candidate 1 · Replaced after review" in page
    assert "Candidate 2 · Selected after review" in page

    # Reopen without repeating the opt-in flag. Rebuild the comparison from disk.
    receipt = read_json(directory / "teacher-review.json")
    gallery.unlink()
    renders.clear()
    provider.decide = lambda *args: pytest.fail("Replayed run requested a new judgment")
    cli.main(args, provider=provider)
    assert not renders
    assert read_json(directory / "teacher-review.json") == receipt
    assert gallery.read_text() == page
