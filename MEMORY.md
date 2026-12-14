# Measured memory

These native RTX A6000 runs used 768 × 768 images, batch-one rendering, 20 Euler steps and CFG 5. Training used batch two and held two 4 × 96 × 96 response targets. The VAE, U-Net and both text encoders stayed on CUDA for model computation.

| Run | Peak process GPU memory | Peak owned host RSS |
| --- | ---: | ---: |
| FP16 U-Net baseline | 10,730 MiB | 4.68 GiB |
| FP16 one-update attempt with zero output response | 12,270 MiB | 3.85 GiB |
| BF16 U-Net response proof | 12,278 MiB | 5.03 GiB |
| BF16 fresh RAW replay and schedule panel | 10,740 MiB | 5.51 GiB |

The checkpoint uses 6,938,040,674 bytes on disk. Workers had a 16 GiB CUDA allocator cap, 18 GiB monitored process GPU cap and 16 GiB RSS cap. The guard enforced free-memory floors of 5 GiB on the active card and 47 GiB on the host. Peak readings depend on the profile, runtime and sampling cadence.

## Modal prompt pair training

For this short 768 px job, use **one A10, one physical CPU core and
4096 MiB of host memory**. The [packaged box](src/illustrious_sliders/modal-boxes.json)
sets the CPU and memory requests equal to the limits. Select it only for
the publisher checkpoint verified by `model.verify`, a native prompt pair,
20 Euler intervals, CFG 5, BF16 U-Net, batch two and 16 fresh joint2
updates. The product's regular training defaults are unchanged.

To reproduce the training shape, mount a verified model directory from
CPU preparation and use a fresh output path on the GPU worker.

```sh
illustrious-xl-particle-sliders train "$MODEL" "$BASELINE" "$OUTPUT" \
  --treatment "$TARGET" --seed 42 --size 768 --steps 20 --updates 16
```

These trials ran on 2026-12-14 with a prepared image and checkpoint.
The first update includes model verification and loading, frozen targets,
initialization and one optimizer update. Submission includes queueing.
Worker totals include FULL saves, RAW reload and matched renders.

| A10 cores / host RAM | Seed | First update in worker | From submission | Time in worker | Test scenes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 12 GiB | 42 | 57 s | 60 s | 317 s | 4 |
| 0.5 / 6 GiB | 42 | 61 s | 64 s | 320 s | 4 |
| 1 / 6 GiB | 74 | 63 s | 97 s | 420 s | 8 |
| 1 / 4 GiB | 42 | 65 s | 146 s | 330 s | 4 |
| 1 / 4 GiB | 74 | 64 s | 66 s | 412 s | 8 |

The smallest repeated setting was 4 GiB. Both runs reserved up to
11,626 MiB in the CUDA allocator. Mapped files count toward process RSS,
which can exceed the Modal host memory setting. Size longer jobs, other
image dimensions, concurrent workers and Vibe searches separately.

The teacher compared color and monochrome descriptions of a fishing
village. After loading RAW16, the first zero-strength image matched the
unloaded pixels exactly in each run. On the two 4 GiB panels, strength
3 reduced color on 4 of 4 and 6 of 8 new prompt and seed pairs respectively.
Average reductions were 14.5% and 5.2%, measured as the mean of per-scene
relative changes in mean pixel RGB range against strength zero. Two scenes
on the second panel gained a little color. This test measures a color
direction for one prompt pair and does not establish general style quality.
