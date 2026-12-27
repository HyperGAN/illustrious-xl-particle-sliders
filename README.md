# Illustrious-XL Particle Sliders

Train and render a routed attention adapter for OnomaAI’s Illustrious-XL v2.0 Stable. The SDXL bridge uses both CLIP encoders, pooled text, size conditioning and native Euler intervals. A BF16 U-Net applies the adapter to the conditional prediction at each step. The negative branch runs at strength zero. The VAE decodes in FP32. [Publisher checkpoint](https://huggingface.co/OnomaAIResearch/Illustrious-XL-v2.0/tree/69459c1fe6f46db41ab31e6114f05acc0e06bcaa)

## Run

For a 16-update prompt pair, see the [measured Modal settings](MEMORY.md#modal-prompt-pair-training) and [packaged launcher configuration](src/illustrious_sliders/modal-boxes.json).

Use Python 3.11+ with a CUDA-enabled PyTorch installation and a BF16-capable GPU. A historical 768 px mid-block training run peaked at 12,278 MiB on an RTX A6000. The full-attention default has a separate memory profile. Install the pinned dependencies from the project metadata. [Resource measurements](MEMORY.md)

```sh
python -m pip install .
illustrious-xl-particle-sliders download ./models/illustrious
illustrious-xl-particle-sliders train ./models/illustrious 'an adult navigator in a blue jacket on a ship deck' ./trial --treatment 'an adult pirate captain in a tricorn and red coat on a ship deck' --updates 1
illustrious-xl-particle-sliders render ./models/illustrious 'an adult navigator in a blue jacket on a ship deck' result.png --adapter ./trial/RAW1.safetensors --strength 1
```

Training captures two frozen epsilon targets along the plain prompt’s trajectory. Fresh prompt-pair and Vibe fits use `particle-joint2-r16-v1`, the current leaderboard winner, on all 560 U-Net attention Q/K/V/output projections: rank 16, alpha 8, a shared 256 × 4 particle bank and one shared width-384 mixing net. The joint2 critic reads each [candidate, target, neutral] epsilon triplet per position in one width-128 spectrally normalized encoder and scores `0.5 * (J(c, t, n) - J(t, c, n))`, mean-pooled, so the target itself scores exactly zero. Training uses Particle Sliders Core 0.20.1 and `unified_v22` on ParticleGAN 0.20.1, sigma 0.15, batch two and RAW weights. Archived `anima-2b-v2` (cycle28) RAW files and historical rank-eight mid-block RAW files retain their original loaders. Resume historical FULLs in their recorded runtime. The output directory must be new. It contains teacher fields, an initialization receipt, full game states, a RAW adapter, a prompt and schedule manifest, and matched images. Use the same seed, size and step count for replay. Defaults are seed 31, 768 px, 20 steps and CFG 5.

Rendering accepts `--step-gains` as a JSON array with one multiplier per Euler interval. The PNG records the native sigmas and resolved strengths. Omit the adapter for the baseline.

## Response proof

The explicit `train` command defaults to `--export-policy paired-up-v2`.
Each `RAW{step}.safetensors` export uses both frozen epsilon responses from
the same prompt. This single-prompt run cannot estimate prompt-level
cross-validation. Its `.export-v2.json` receipt records the available checks.
`ON.png` and the final response measurements use the delivered adapter.
`FULL{step}.pt` preserves the unmodified game. Use `--export-policy raw` to
measure the original live adapter. The measurements below predate calibration.

Zero-output initialization reproduced both frozen baseline fields exactly. After one update, the maximum absolute epsilon change was 0.0234375 at interval index 5 and 0.037109375 at index 15. A fresh process loaded the RAW and reproduced both OFF and ON PNGs byte for byte.

The two held-out subjects kept their original outfits under constant, early and late strength. The unattended Pirate Captain fit below completed a separate 448-update run using 17 qualified scenes. [Measured proof and samples](evidence/README.md). These runs predate the joint2 port and used earlier profiles.


### Train a visual effect slider

Version 0.2.0 adds paired teacher review through [Vibe 0.5.0](https://github.com/HyperGAN/particle-sliders/blob/vibe-v0.5.0/docs/vibe.md#paired-teacher-review).
Use a separate environment for Illustrious XL. It pins its own Diffusers
and Transformers versions and the Anima adapter for historical RAW files.

Provide a phrase such as `soft evening light` or `pirate captain`. The trainer
compares three treatments per teaching scene and checks the effect, structure
and consistency with the unedited image. It requests more scenes as needed
until 16 qualify. The trainer captures the full response field on both native
trajectories and checks rendered images during the 448-update EMPF fit.

```sh
illustrious-xl-particle-sliders --vibe "soft evening light" --measure
```

For an optional second look before training, start a fresh run with
`--review-teachers`. The judge compares existing image pairs and can replace a
weak example with a clearer one. Review adds judge calls and uses no extra
renders. Open `teachers.html` to see which selections changed.

```sh
illustrious-xl-particle-sliders --model ./models/illustrious \
  --vibe "soft evening light" --review-teachers --measure --output ./evening-reviewed
```

Repeat the command to resume. To end a paused review, append
`--finish-review-early`. This keeps only replacements supported by saved
answers and stops further review charges. Training and evaluation still
incur their usual costs.

A replacement needs both a clear rejection of the original (≤0.25) and
a clearly approved edit (≥0.75). The edit may come from another scene
but must retain its own matched subject, original, cue and seed. Review
cannot add a scene twice or admit a failed image. These checks target
teacher quality. Use the ranking and confirmation scores from `--measure`
to assess each trained slider. Improvement on finished Illustrious XL
images has yet to be established.

For OpenAI judging, pass `--judge-provider openai` and set a budget
with `--budget-usd`. Repeat the budget arguments on resume. The default
NanoGPT judge does not support that ledger.

The native model defaults to `/mnt/nvme/sliders/model-cache/illustrious-xl-v2.0`.
Set `ILLUSTRIOUS_MODEL` or pass `--model` to override it. The default prompt
writer and image judges use `NANOGPT_API_KEY`. Python callers can pass their
run-scoped provider to `illustrious_sliders.cli.main(argv, provider=provider)`.
Repeating the command resumes the same output directory. Resuming a character-v1 run starts the new workflow
in its `scene-v2/` subdirectory.

Teacher targets retain the winning prompt and seed. A resumed fit reuses saved
intact or failed checkpoint screens. If a screen still needs a judgment, it
continues from its saved matched renders.

Strength search uses four matched scenes. An edit must improve on its baseline
and pass the eight-scene ranking and sixteen-scene confirmation panels before
the trainer writes `slider/`. The workflow saves the RAW, selected strength,
and matched case prompts and seeds before testing the candidate on each held-out
panel. A retry uses those saved inputs and fills in any missing judgments. The
`--measure` option prints the panel scores.
The export includes RAW weights, provenance sidecars, the selected strength in
`use.json` and twelve matched samples in `samples.jpg`. Open `teachers.html`
in the run directory to inspect the candidate images and selections.

The vendored image workflow was built from
[particle-sliders at b71e407](https://github.com/HyperGAN/particle-sliders/tree/b71e407b709ee721b894dbe562d498f1c7bc63f3/packages/particle-sliders-vibe).

Under the earlier character-only workflow, all eight Pirate Captain strength settings scored zero across the four search characters. The previous workflow selected 0.75 on that tie. The current workflow rejects this result. The ranking panel had 0 of 8 working costumes and confirmation had 0 of 16. The structure check flagged the tea-house drawing with the slider both off and on, and left eight other held-out edits uncertain. [OFF/ON samples](evidence/pirate-captain-448/samples.jpg) · [Measured scores](evidence/pirate-captain-448/measurement.json)

## Merge RAW adapters

Install the standalone package from the Particle Sliders checkout alongside this
product's pinned runtime using
`python -m pip install --find-links ./vendor '.[merge]' /path/to/particle-sliders/packages/particle-slider-merging`. The shared
merge module can run in this native wheel environment or through
`particle-slider merge` in the current core CLI.
Select `illustrious-xl-v2` to verify the recorded v2 checkpoint identity and
all 80 target projections. A merge keeps each RAW adapter's particle routing
and signed coefficient inside one safetensors file.

```sh
python -m particle_slider_merging.task --model illustrious-xl-v2 --slider first.safetensors 1 --slider second.safetensors -0.5 --out blend.safetensors
illustrious-xl-particle-sliders render ./models/illustrious 'an adult navigator' blend.png --adapter blend.safetensors --strength 1
```
