"""Native SDXL host for the shared image-vibe workflow."""
from particle_sliders.anima_v2 import PROFILE

from .merging import RAW_PROFILE
from .runtime import Runtime


class VibeHost:
    training_formulation = PROFILE
    profile = dict(product="illustrious-xl-v2", size=768, steps=20, guidance=5., sampler="EulerDiscrete")

    def __init__(self, model):
        self.runtime = Runtime(model)

    def render(self, prompt, seed, strength):
        return self.runtime.render(prompt, seed, size=self.profile["size"], steps=self.profile["steps"],
                                   guidance=self.profile["guidance"], strength=strength)[0]

    legacy_rates = (.014, .021, .0406)
    legacy_rate_source = "ParticleGAN 0.16.0 Unified v17 starting rates, unqualified on Illustrious"
    rates = (.00075, .009, .03)
    rate_source = "Anima V2 starting rates for Illustrious-XL v2.0"
    raw_profile = RAW_PROFILE

    def encode(self, prompt):
        return self.runtime.encode(prompt, self.profile["size"])[0]

    def observe(self, prompt, seed, callback):
        p = self.profile
        return self.runtime.render(prompt, seed, size=p["size"], steps=p["steps"],
                                   guidance=p["guidance"], observe=callback)[0]

    def features(self, condition, time, position, trajectory):
        import torch
        return torch.cat((condition[1][0].float(), time.reshape(1).float() / 1000))

    def training_row(self, record, neutral, positive):
        from .training import TeacherRow
        dev = self.runtime.device
        return TeacherRow(record["sample"].to(dev), record["time"].to(dev),
                          tuple(t.to(dev) for t in neutral), record["neutral"], record["target"])

    def attach(self, path):
        self.runtime.load_raw(path)

    def game(self, rows, conditions, initial, seed, horizon, overrides, *, formulation=training_formulation):
        from .training import game_for
        return game_for(self.runtime, rows, conditions, initial=initial, seed=seed, horizon=horizon,
                        overrides=overrides, ema_decay=None, formulation=formulation)
