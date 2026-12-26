"""Fit full-attention paired or historical mid-block adapters to native SDXL epsilon fields."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from importlib.metadata import version
import math
from pathlib import Path

import torch
from torch import nn
from particle_sliders.engine import ConditionalParticleGAN
from particle_sliders.export_v2 import EXPORT_V2, RAW, export_weights, write_receipt
from particle_sliders.field_critic import FieldCritic
from particle_sliders.initialization import ComponentInitialization, initialize_fresh_components
from particlegan import init as pg_init

from .runtime import RAW_PROFILE
from .merging import PairedAdapter
from particle_sliders.joint2 import PG_VERSION, PRESET, PROFILE, RESPONSE_SCALE, SIGMA, geometry
from particle_sliders.paired_profiles import ARCHIVED, paired_conditions, paired_profile, seeded


@dataclass(frozen=True)
class TeacherRow:
    sample: torch.Tensor
    timestep: torch.Tensor
    condition: tuple
    neutral: torch.Tensor
    target: torch.Tensor


class NativeResponse:
    def __init__(self, runtime, adapter):
        self.runtime = runtime
        self.network = adapter

    def metadata(self):
        return dict(model=self.runtime.identity, response="SDXL epsilon on Euler scaled model input")

    def generated(self, row):
        return self.runtime.predict(row.sample, row.timestep, row.condition, strength=1.)


def _initialize(adapter, critic, seed, identity):
    # A holder exposes just the one existing bank parameter to the shared initializer.
    bank = nn.Module()
    bank.register_parameter("particles", adapter.particles)
    scopes = {"critic": ComponentInitialization(critic, "keep")}

    def qr(name, layer, key, distribution):
        derived = int.from_bytes(sha256(f"illustrious-v2:{seed}:{name}.{key}".encode()).digest()[:8],
                                 "big") % (2**63)
        scopes[name] = ComponentInitialization(layer, "deterministic_orthogonal", {key: derived},
                                               {key: distribution})

    qr("bank", bank, "particles", pg_init.R2Normal(0., 1.))
    for name, branch in zip(adapter.names, adapter.branches):
        bound = 1. / math.sqrt(branch.down.in_features)
        qr(name + ".down", branch.down, "weight", pg_init.Uniform(-bound, bound))
        scopes[name + ".up"] = ComponentInitialization(branch.up, "keep")
        scopes[name + ".router"] = ComponentInitialization(branch.routed, "keep")
    return initialize_fresh_components(scopes, cohort_id=f"illustrious-v2-{seed}", source_identity=identity,
                                       completed_steps=0, restored_from=None, optimizers=()).as_dict()


def _save(data, path):
    with path.open("xb") as f:
        torch.save(data, f)


@contextmanager
def game_for(runtime, rows, conditions, *, seed, horizon, initial=None, overrides=None, ema_decay=None, formulation=PROFILE):
    if ema_decay is not None:
        raise ValueError("Illustrious-XL requires RAW weights and ema_decay=None")
    if runtime.mixer.adapters:
        raise ValueError("training needs an unmodified native runtime")
    # Fresh fits train the joint2 winner; archived anima-2b-v2 (cycle28) FULLs resume on the revision that wrote them.
    if formulation not in (PROFILE, ARCHIVED, None):
        raise ValueError(f"Unknown Illustrious training formulation {formulation}")
    paired = formulation is not None
    if paired and version("particlegan") != PG_VERSION:
        raise ValueError(f"Illustrious paired training requires stock ParticleGAN {PG_VERSION}")
    runtime.select_block(runtime.projection_block(paired))
    devices = [runtime.device.index or 0] if runtime.device.type == "cuda" else []
    with seeded(seed, devices):
        if paired:
            profile = paired_profile(formulation)
            adapter = PairedAdapter(runtime.block, formulation=formulation).to(runtime.device)
            critic = profile.critic(4).to(runtime.device)
        else:
            # Historical mid-block line only; lumen_studio.particles checks its own stamp on import.
            from lumen_studio.particles import ParticleAdapter
            adapter = ParticleAdapter(runtime.block).to(runtime.device)
            critic = FieldCritic(4, conditions.shape[-1]).to(runtime.device)
        if initial is None and paired:
            initialization = profile.module.initialize_fresh(adapter, critic, particles=adapter.particles, seed=seed,
                                                             cohort_id=f"illustrious-v2-{seed}",
                                                             source_identity=runtime.identity)
        elif initial is None:
            initialization = _initialize(adapter, critic, seed, runtime.identity)
        else:
            adapter.load_state_dict(initial["adapter"], strict=True)
            critic.load_state_dict(initial["critic"], strict=True)
            initialization = initial["initialization"]
    try:
        runtime.mixer.add("slider", adapter)
        engine = ConditionalParticleGAN
        options = {}
        if paired:
            engine = profile.game
            options.update(response_scale=RESPONSE_SCALE, sigma=SIGMA)
            conditions = None if callable(getattr(rows, "conditions", None)) else paired_conditions(rows)
        game = engine(
            NativeResponse(runtime, adapter), rows, critic, conditions=conditions,
            particles=adapter.particles, preset=PRESET, seed=seed, total_steps=horizon,
            optimizer_dense_profile="recipe", batch_size=2, recipe_overrides=overrides, **options,
        )
        if game.recipe.reg_every != 1 or game.recipe.ema_decay != 0.:
            raise ValueError("Illustrious-XL requires a regularizer each update and RAW weights")
        yield game, adapter, critic, initialization
    finally:
        runtime.mixer.close()


def fit(runtime, plain, treatment, out, *, seed=31, size=768, steps=20, updates=1, ema_decay=None,
        export_policy=EXPORT_V2):
    if export_policy not in (EXPORT_V2, RAW):
        raise ValueError("Expected paired-up-v2 or raw export policy")
    if ema_decay is not None:
        raise ValueError("Illustrious-XL requires RAW weights and ema_decay=None")
    if runtime.mixer.adapters:
        raise ValueError("fresh training needs an unmodified native runtime")
    if plain == treatment or not plain.strip() or not treatment.strip() or steps < 2 or updates < 1:
        raise ValueError("provide distinct prompts, at least two sampler steps and a positive update budget")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    positive, _ = runtime.encode(treatment, size)
    rows = []
    positions = sorted({steps // 4, 3 * steps // 4})

    def capture(index, sample, time, condition, neutral):
        if index in positions:
            target = runtime.predict(sample, time, positive)
            if not torch.isfinite(target).all() or torch.equal(target, neutral):
                raise ValueError("native teacher is nonfinite or has zero response")
            rows.append(TeacherRow(sample, time, condition, neutral, target))

    image, schedule = runtime.render(plain, seed, size=size, steps=steps, observe=capture)
    image.save(out / "OFF.png")
    manifest = dict(model=runtime.identity, plain=plain, treatment=treatment, seed=seed, schedule=schedule,
                    positions=positions, updates=updates, ema_decay=None, preset=PRESET, geometry=geometry(), formulation=PROFILE,
                    particlegan=version("particlegan"), export_policy=export_policy)
    manifest_bytes = json.dumps(manifest, indent=2, allow_nan=False).encode()
    (out / "manifest.json").write_bytes(manifest_bytes)
    _save([vars(row) for row in rows], out / "teachers.pt")
    from .vibe import VibeHost
    g, d, bank = VibeHost.rates
    overrides = dict(lr=g, d_lr_mult=d/g, prior_lr_mult=bank/g)
    with game_for(runtime, rows, None, seed=seed, horizon=updates, overrides=overrides, ema_decay=None) as (
        game, adapter, _, initialization
    ):
        (out / "initialization.json").write_text(json.dumps(initialization, indent=2))
        before = [game.evaluate(i) for i in range(len(rows))]
        if not all(torch.equal(field, row.neutral) for field, row in zip(before, rows)):
            raise ValueError("zero-output initialization differs from native baseline")
        _save(game.state_dict(), out / "FULL0.pt")
        for step in range(1, updates + 1):
            metrics = game.step()
            full = out / f"FULL{step}.pt"
            _save(game.state_dict(), full)
            raw = out / f"RAW{step}.safetensors"
            # Both sampled time positions belong to the same prompt.
            with export_weights(game, policy=export_policy, groups=[0] * len(rows)) as receipt:
                adapter.export(raw, model_identity=runtime.identity,
                               normalization=dict(profile=RAW_PROFILE, ema_decay=None),
                               manifest_hash=sha256(manifest_bytes).hexdigest(), step=step)
                if step == updates:
                    delta = [float((game.evaluate(i) - field).abs().max()) for i, field in enumerate(before)]
                    image, schedule = runtime.render(plain, seed, size=size, steps=steps, strength=1.)
            if export_policy == EXPORT_V2:
                with full.open("rb") as stream:
                    write_receipt(raw, dict(receipt, training_sha256=file_digest(stream, "sha256").hexdigest()))
            with (out / "updates.jsonl").open("a") as f:
                f.write(json.dumps(metrics, allow_nan=False) + "\n")
        calls = game.opt_d.record.calls
        if not all(math.isfinite(v) and v > 0 for v in delta) or calls != updates:
            raise RuntimeError("expected finite trained responses and one regularizer call per update")
        image.save(out / "ON.png")
        (out / "response.json").write_text(json.dumps(dict(updates=game.completed_steps, zero_output_equal=True,
            response_shape=list(rows[0].target.shape), target_positions=positions, max_abs_ON_minus_OFF=delta,
            regularizer_calls=calls, targets=len(adapter.names), schedule=schedule), indent=2))
