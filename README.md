# Illustrious-XL Particle Sliders

Train and render a routed attention adapter for OnomaAI’s Illustrious-XL v2.0 Stable. The SDXL bridge uses both CLIP encoders, pooled text, size conditioning and native Euler intervals. A BF16 U-Net applies the adapter to the conditional prediction at each step. The negative branch runs at strength zero. The VAE decodes in FP32. [Publisher checkpoint](https://huggingface.co/OnomaAIResearch/Illustrious-XL-v2.0/tree/69459c1fe6f46db41ab31e6114f05acc0e06bcaa)

## Run

Use Python 3.11+ with a CUDA-enabled PyTorch installation and a BF16-capable GPU. The measured 768 px training run peaked at 12,278 MiB on an RTX A6000. The wheels in `vendor/` provide the shared engine, routed adapter and character-vibe workflow. [Resource measurements](MEMORY.md)

```sh
python -m pip install --find-links ./vendor .
illustrious-xl-particle-sliders download ./models/illustrious
illustrious-xl-particle-sliders train ./models/illustrious 'an adult navigator in a blue jacket on a ship deck' ./trial --treatment 'an adult pirate captain in a tricorn and red coat on a ship deck' --updates 1
illustrious-xl-particle-sliders render ./models/illustrious 'an adult navigator in a blue jacket on a ship deck' result.png --adapter ./trial/RAW1.safetensors --strength 1
```

Training captures two frozen epsilon targets along the plain prompt’s trajectory. It fits rank-eight routed branches on the 80 attention projections in the middle U-Net block with ParticleGAN 0.10.1 stock EMPF, batch two and one critic regularizer call per update. The output directory must be new. It contains teacher fields, an initialization receipt, full game states, a RAW adapter, a prompt and schedule manifest, and matched images. Use the same seed, size and step count for replay. Defaults are seed 31, 768 px, 20 steps and CFG 5.

Rendering accepts `--step-gains` as a JSON array with one multiplier per Euler interval. The PNG records the native sigmas and resolved strengths. Omit the adapter for the baseline.

## Response proof

Zero-output initialization reproduced both frozen baseline fields exactly. After one update, the maximum absolute epsilon change was 0.0234375 at interval index 5 and 0.037109375 at index 15. A fresh process loaded the RAW and reproduced both OFF and ON PNGs byte for byte.

The two held-out subjects kept their original outfits under constant, early and late strength. The unattended Pirate Captain fit below completed a separate 448-update run using 17 qualified scenes. [Measured proof and samples](evidence/README.md)


### Train a character vibe

Provide a character or wardrobe phrase. The trainer compares three outfits per scene,
checks for an intact subject, and keeps qualified teachers across fresh-seed rounds.
It freezes the selected pairs on both native sampler trajectories, fits 448 raw EMPF
updates, then selects a constant strength on four characters. Use `--measure` to
also score eight ranking and sixteen confirmation cases.

```sh
illustrious-xl-particle-sliders --vibe "pirate captain" --measure
```

The native model defaults to `/mnt/nvme/sliders/model-cache/illustrious-xl-v2.0`.
Set `ILLUSTRIOUS_MODEL` or pass `--model` to override it. Supply the NanoGPT
Decisions credential in `NANOGPT_API_KEY` and the U²-Net model in
`~/.u2net/u2net.onnx` or `U2NET_MODEL`. The model SHA-256 is
`8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491`.
If OpenCV lives in another environment, set `PARTICLE_VIBE_MATTE_PYTHON` to
its Python executable. Repeating the command resumes the same output directory.
The `slider/` directory contains the RAW weights, both provenance sidecars,
the selected strength in `use.json` and twelve matched samples in `samples.jpg`.
Open `teachers.html` in the run directory to see each starting image, its three
candidates and which one qualified across all rounds.

On Pirate Captain, all eight strength settings scored zero across the four search characters. Strength 0.75 won the tie. The ranking panel had 0 of 8 working costumes and confirmation had 0 of 16. The structure check flagged the tea-house drawing with the slider both off and on, and left eight other held-out edits uncertain. [OFF/ON samples](evidence/pirate-captain-448/samples.jpg) · [Measured scores](evidence/pirate-captain-448/measurement.json)

## Merge RAW adapters

Install the shared `particle-slider-merging` 0.2 package and this product's
`merge` extra alongside the pinned native runtime. The shared
merge module can run in this native wheel environment or through
`particle-slider merge` in the current core CLI.
Select `illustrious-xl-v2` to verify the recorded v2 checkpoint identity and
all 80 target projections. A merge keeps each RAW adapter's particle routing
and signed coefficient inside one safetensors file.

```sh
python -m particle_slider_merging.task --model illustrious-xl-v2 --slider first.safetensors 1 --slider second.safetensors -0.5 --out blend.safetensors
illustrious-xl-particle-sliders render ./models/illustrious 'an adult navigator' blend.png --adapter blend.safetensors --strength 1
```
