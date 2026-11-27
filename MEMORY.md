# Measured memory

These native RTX A6000 runs used 768 × 768 images, batch-one rendering, 20 Euler steps and CFG 5. Training used batch two and held two 4 × 96 × 96 response targets. The VAE, U-Net and both text encoders stayed on CUDA for model computation.

| Run | Peak process GPU memory | Peak owned host RSS |
| --- | ---: | ---: |
| FP16 U-Net baseline | 10,730 MiB | 4.68 GiB |
| FP16 one-update attempt with zero output response | 12,270 MiB | 3.85 GiB |
| BF16 U-Net response proof | 12,278 MiB | 5.03 GiB |
| BF16 fresh RAW replay and schedule panel | 10,740 MiB | 5.51 GiB |

The checkpoint uses 6,938,040,674 bytes on disk. Workers had a 16 GiB CUDA allocator cap, 18 GiB monitored process GPU cap and 16 GiB RSS cap. The guard enforced free-memory floors of 5 GiB on the active card and 47 GiB on the host. Peak readings depend on the profile, runtime and sampling cadence.
