"""The measured native box must not follow a change in publisher or recipe."""
from importlib.resources import files
import json

from illustrious_sliders.model import SHA256
from illustrious_sliders.training import PROFILE
from illustrious_sliders.vibe import VibeHost


def test_measured_prompt_pair_box():
    catalog = json.loads(files("illustrious_sliders").joinpath("modal-boxes.json").read_text())
    assert catalog["schema"] == "particle-slider-modal-boxes-v1"
    native = VibeHost.profile
    assert list(catalog["profiles"]) == [native["product"]]
    entry = catalog["profiles"][native["product"]]
    assert entry["box"] == dict(gpu="A10", cpu=1, memory=4096)
    assert entry["workload"] == dict(
        checkpoint_sha256=SHA256, trainer="illustrious-prompt-pair", formulation=PROFILE,
        size=native["size"], sampling_steps=native["steps"], cfg=native["guidance"],
        precision="bf16", batch_size=2, updates=16,
    )
