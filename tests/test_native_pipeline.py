"""Run the pinned Diffusers and Transformers SDXL classes with tiny random weights on CPU."""
import pytest
import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from particle_sliders.routed_mixer import Mixer
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from illustrious_sliders.merging import PairedAdapter, _full_layout
from illustrious_sliders.runtime import Runtime


def tokenizer():
    letters = "abcdefghijklmnopqrstuvwxyz"
    vocab = {token: index for index, token in enumerate([*letters, *(letter + "</w>" for letter in letters)])}
    # The end token needs the highest ID: this CLIP config pools at the largest input ID.
    vocab |= {"<|startoftext|>": len(vocab), "<|endoftext|>": len(vocab) + 1}
    return CLIPTokenizer(vocab=vocab, merges=[], model_max_length=77)


@pytest.fixture
def runtime():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        text = CLIPTextConfig(
            bos_token_id=0, eos_token_id=2, pad_token_id=1, vocab_size=1000, hidden_size=32,
            intermediate_size=37, num_attention_heads=4, num_hidden_layers=5, projection_dim=32)
        pipe = StableDiffusionXLPipeline(
            unet=UNet2DConditionModel(
                block_out_channels=(2, 4), layers_per_block=2, sample_size=32, in_channels=4, out_channels=4,
                down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), attention_head_dim=(2, 4),
                use_linear_projection=True, addition_embed_type="text_time", addition_time_embed_dim=8,
                transformer_layers_per_block=(1, 2), projection_class_embeddings_input_dim=80,
                cross_attention_dim=64, norm_num_groups=1),
            scheduler=EulerDiscreteScheduler(
                beta_start=0.00085, beta_end=0.012, steps_offset=1, beta_schedule="scaled_linear",
                timestep_spacing="leading"),
            vae=AutoencoderKL(
                block_out_channels=[32, 64], in_channels=3, out_channels=3, latent_channels=4, sample_size=128,
                down_block_types=["DownEncoderBlock2D"] * 2, up_block_types=["UpDecoderBlock2D"] * 2),
            text_encoder=CLIPTextModel(text), text_encoder_2=CLIPTextModelWithProjection(text),
            tokenizer=tokenizer(), tokenizer_2=tokenizer(), add_watermarker=False)
    pipe.set_progress_bar_config(disable=True)
    for name in ("unet", "text_encoder", "text_encoder_2", "vae"):
        getattr(pipe, name).eval().requires_grad_(False)
    pipe.unet.to(dtype=torch.bfloat16)
    # Runtime itself needs CUDA and the verified checkpoint. Everything after loading is shared.
    value = Runtime.__new__(Runtime)
    value.device, value.pipe = torch.device("cpu"), pipe
    value.block = pipe.unet
    value.mixer = Mixer(value.block)
    value.slider_weights = {"slider": 1.}
    pipe.unet.enable_gradient_checkpointing(gradient_checkpointing_func=value.checkpoint_with_slider)
    yield value
    value.mixer.close()


def test_real_pipeline_encodes_and_renders(runtime):
    cond, neg = runtime.encode("a red cat", 64)
    for text, pooled, ids in (cond, neg):
        assert text.shape == (1, 77, 64) and pooled.shape == (1, 32) and ids.shape == (1, 6)
        assert text.dtype == pooled.dtype == torch.bfloat16
    assert not torch.equal(cond[0], runtime.encode("a blue cat", 64)[0][0])
    image, receipt = runtime.render("a red cat", 3, size=64, steps=2)
    assert image.size == (64, 64) and len(receipt["sigmas"]) == 3


def test_slider_trains_through_native_checkpointing(runtime):
    cond, _ = runtime.encode("a red cat", 64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        adapter = PairedAdapter(runtime.pipe.unet)
        sample = torch.randn(1, 4, 8, 8, dtype=torch.bfloat16)
        runtime.mixer.add("slider", adapter)
        time = torch.tensor(500.)
        off = runtime.predict(sample, time, cond)
        assert torch.equal(runtime.predict(sample, time, cond, 1.), off)
        with torch.no_grad():
            for branch in adapter.branches:
                branch.up.weight.normal_(std=.1)
    on = runtime.predict(sample, time, cond, 1.)
    assert torch.isfinite(on).all() and not torch.equal(on, off)
    on.square().mean().backward()
    assert all(branch.up.weight.grad is not None for branch in adapter.branches)


def test_packaged_unet_config_builds_every_attention_target():
    assert len(PairedAdapter(_full_layout()).names) == 560
