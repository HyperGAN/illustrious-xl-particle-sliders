"""Native SDXL Euler sampling with independent conditional slider strength."""
import json
import math

import torch
from diffusers import StableDiffusionXLPipeline
from lumen_studio.particles import Mixer, ParticleAdapter
from safetensors import safe_open

from .model import FILENAME, IDENTITY, verify

RAW_PROFILE = "illustrious-xl-v2-empf-epsilon"


class Runtime:
    def __init__(self, root, device="cuda:0"):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Illustrious-XL requires CUDA")
        root = verify(root)
        self.pipe = StableDiffusionXLPipeline.from_single_file(
            str(root / FILENAME), config=str(root / "sdxl-config"), local_files_only=True,
            torch_dtype=torch.float16, add_watermarker=False,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        for name in ("unet", "text_encoder", "text_encoder_2", "vae"):
            getattr(self.pipe, name).eval().requires_grad_(False)
        # The spatial critic's small field gradients underflowed in the FP16
        # U-Net. Use BF16 for both sides of the bound denoiser and FP32 for decode.
        self.pipe.unet.to(dtype=torch.bfloat16)
        self.identity = dict(IDENTITY, unet_dtype="bfloat16", clip_dtype="float16", vae_dtype="float32")
        self.pipe.vae.to(dtype=torch.float32)
        self.block = self.pipe.unet.mid_block.attentions[0]
        self.mixer = Mixer(self.block)

    def load_raw(self, path):
        with safe_open(path, framework="pt") as file:
            meta = json.loads(file.metadata()["anima"])
        if (meta.get("model_identity") != self.identity or meta.get("weights") != "live"
                or meta.get("normalization") != dict(profile=RAW_PROFILE, ema_decay=None)):
            raise ValueError("expected an Illustrious-XL v2.0 RAW adapter")
        adapter = ParticleAdapter(self.block).to(self.device)
        adapter.load_export(path, model_identity=self.identity)
        self.mixer.add("slider", adapter.eval())

    @torch.no_grad()
    def encode(self, prompt, size):
        pos, neg, pooled, neg_pooled = self.pipe.encode_prompt(prompt, device=self.device)
        pos, neg, pooled, neg_pooled = (t.to(self.pipe.unet.dtype) for t in (pos, neg, pooled, neg_pooled))
        ids = pos.new_tensor([[size, size, 0, 0, size, size]])
        return (pos, pooled, ids), (neg, neg_pooled, ids)

    def predict(self, sample, time, condition, strength=0.0):
        text, pooled, ids = condition
        with self.mixer.scales({"slider": strength}):
            return self.pipe.unet(sample, time, encoder_hidden_states=text,
                                  added_cond_kwargs={"text_embeds": pooled, "time_ids": ids},
                                  return_dict=False)[0].float()

    @torch.no_grad()
    def render(self, prompt, seed, *, size=768, steps=20, guidance=5., strength=0.,
               gains=None, observe=None):
        if size < 64 or size % 64 or type(steps) != int or steps < 1:
            raise ValueError("expected positive steps and a size divisible by 64")
        if not math.isfinite(guidance) or guidance < 1 or not math.isfinite(strength):
            raise ValueError("invalid guidance or slider strength")
        if strength and "slider" not in self.mixer.adapters:
            raise ValueError("nonzero strength requires a loaded RAW adapter")
        gains = [1.] * steps if gains is None else gains
        if len(gains) != steps or any(not math.isfinite(g) or g < 0 or
                                      not math.isfinite(strength * g) for g in gains):
            raise ValueError("expected a finite nonnegative gain for each native interval")
        cond, neg = self.encode(prompt, size)
        scheduler = self.pipe.scheduler.from_config(self.pipe.scheduler.config)
        scheduler.set_timesteps(steps, device=self.device)
        latent_size = size // self.pipe.vae_scale_factor
        shape = (1, self.pipe.unet.config.in_channels, latent_size, latent_size)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        latent = torch.randn(shape, device=self.device, dtype=cond[0].dtype,
                             generator=generator) * scheduler.init_noise_sigma
        for index, time in enumerate(scheduler.timesteps):
            sample = scheduler.scale_model_input(latent, time)
            positive = self.predict(sample, time, cond, strength * gains[index])
            if observe is not None:
                observe(index, sample, time, cond, positive)
            negative = self.predict(sample, time, neg)
            guided = negative + guidance * (positive - negative)
            latent = scheduler.step(guided.to(latent.dtype), time, latent, return_dict=False)[0]
        pixels = self.pipe.vae.decode(latent.float() / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
        if not torch.isfinite(pixels).all():
            raise FloatingPointError("nonfinite native decode")
        image = self.pipe.image_processor.postprocess(pixels, output_type="pil")[0]
        receipt = dict(seed=seed, prompt=prompt, size=size, steps=steps, guidance=guidance,
                       sigmas=scheduler.sigmas.tolist(), step_gains=list(gains),
                       strengths=[strength * gain for gain in gains])
        return image, receipt
