"""Native SDXL host for the shared image character-vibe process."""
from .runtime import Runtime


class VibeHost:
    profile = dict(product="illustrious-xl-v2", size=768, steps=20, guidance=5., sampler="EulerDiscrete")

    def __init__(self, model):
        self.runtime = Runtime(model)

    def render(self, prompt, seed, strength):
        return self.runtime.render(prompt, seed, size=self.profile["size"], steps=self.profile["steps"],
                                   guidance=self.profile["guidance"], strength=strength)[0]

    # The Anima pirate-captain recipe is the starting point for this new base.
    rates = (.00075, .009, .03)
    rate_source = "Anima character-vibe starting recipe, unqualified on Illustrious"
    raw_profile = "illustrious-xl-v2-empf-epsilon"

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

    def game(self, rows, conditions, initial, seed, horizon, overrides):
        from contextlib import contextmanager
        import torch
        from .training import ConditionalPG0101, FieldCritic, NativeResponse, ParticleAdapter, _initialize

        @contextmanager
        def opened():
            rt = self.runtime
            with torch.random.fork_rng(devices=[rt.device.index or 0]):
                torch.manual_seed(seed)
                adapter = ParticleAdapter(rt.block).to(rt.device)
                critic = FieldCritic(4, conditions.shape[-1]).to(rt.device)
                if initial is None:
                    report = _initialize(adapter, critic, seed, rt.identity)
                else:
                    adapter.load_state_dict(initial["adapter"])
                    critic.load_state_dict(initial["critic"])
                    report = initial["initialization"]
            rt.mixer.add("slider", adapter)
            try:
                game = ConditionalPG0101(NativeResponse(rt, adapter), rows, critic, conditions=conditions,
                                         particles=adapter.particles, preset="empf", seed=seed, total_steps=horizon,
                                         optimizer_dense_profile="recipe", batch_size=2, ema_decay=None,
                                         recipe_overrides=overrides)
                yield game, adapter, critic, report
            finally:
                rt.mixer.close()
        return opened()
