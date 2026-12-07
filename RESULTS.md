# Results and ablations

All numbers below were produced by the scripts in `scripts/` with the released
code. No reference outputs or paired supervision are used.

## WFI test set (107 frames, 1280×1024 grid)

SWD / MMD are distribution distances between the output and real NIR-IIb frames,
computed on four-orientation Gabor magnitude descriptors (lower is better); SSIM
is computed against the bicubically upsampled NIR-IIa input, so 1.0 means "the
method changes nothing". MUSIQ / NIMA / MANIQA are no-reference IQA scores.

| method | SWD ↓ | MMD ↓ | SSIM ↑ | MUSIQ ↑ | NIMA ↑ | MANIQA ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| CinCGAN | 0.2033 | 0.00177 | 0.9535 | 24.81 | 4.213 | 0.8915 |
| CycleGAN | 0.2412 | 0.00171 | 0.7186 | 21.49 | 3.971 | 0.8730 |
| DKP | 0.3710 | 0.00334 | 0.8776 | 23.73 | 4.253 | 0.9068 |
| ZSSR | 0.3909 | 0.00566 | 0.9774 | 21.95 | 4.365 | 0.9127 |
| UNSB | 0.4127 | 0.01175 | 0.7695 | 22.61 | 4.392 | 0.8700 |
| CycleSR | 0.6274 | 0.00693 | 0.8968 | 24.18 | 4.072 | 0.8354 |
| DSGAN | 0.7195 | 0.00670 | 0.9345 | 27.78 | 4.129 | 0.8485 |
| **DTFSR** | **0.0963** | **0.00136** | 0.9018 | 24.78 | **4.489** | **0.9382** |

## LSM test set (320×256 → 640×512)

| method | PSNR ↑ | SSIM ↑ | RMSE ↓ | LPIPS ↓ |
| --- | --- | --- | --- | --- |
| **DTFSR** | **22.73** | **0.7020** | **22.32** | **0.2314** |

The NIR-IIa frames are first bicubically upsampled to the 640×512 grid; the
network then performs scattering suppression and structural enhancement on that
grid. No learned upsampler is involved.

## Ablation, 20k budget (WFI, 640 grid, 107 test frames)

One term is removed per row, everything else is identical. `full` is the
paper's 640-grid model at 20k steps.

| row | SWD ↓ | ΔSWD | MMD ↓ | SSIM ↑ | MUSIQ ↑ | NIMA ↑ | MANIQA ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | 0.0816 | — | 0.00246 | 0.9298 | 25.84 | 4.421 | 0.8999 |
| w/o top-hat | 0.0964 | +0.0148 | 0.00253 | 0.9425 | 26.97 | 4.330 | 0.8941 |
| w/o gate | 0.0770 | −0.0046 | 0.00251 | 0.9386 | 25.02 | 4.358 | 0.9021 |
| w/o structure (content+edge+cycle) | 0.0830 | +0.0013 | 0.00265 | 0.4389 | 20.93 | 4.173 | 0.7530 |
| cycle only (content/edge off) | 0.1020 | +0.0204 | 0.00415 | 0.8371 | 28.86 | 4.326 | 0.8606 |
| w/o appearance (hist+hf+bright) | 0.3033 | +0.2217 | 0.00600 | 0.9826 | 29.17 | 4.587 | 0.9085 |
| w/o vessel | 0.0720 | −0.0096 | 0.00254 | 0.9351 | 22.44 | 4.295 | 0.8926 |
| teacher only (no adapter) | 0.3563 | +0.2746 | 0.00586 | 0.7961 | 21.14 | 4.206 | 0.8010 |

Reading:

* The appearance terms dominate the distribution: without them the model becomes
  a near-copy of the input (SSIM 0.98) whose gradient statistics are 3.7×
  further from NIR-IIb.
* The structure terms keep the anatomy: removing them destroys SSIM (0.44) while
  the distribution stays at parity.
* The cycle term is the backbone of structural fidelity: keeping only cycle
  recovers SSIM 0.84 versus 0.44 with no structure term at all, and removing
  only cycle (6k budget) is much more damaging than removing content or edge.
* Top-hat conditioning buys NIR-IIb-distribution adherence and faster structural
  convergence (at 4k budget the gradient mismatch is 0.67 without it versus 0.47
  with it), not higher IQA scores.
* Perceptual scores move in the opposite direction for several removals; they are
  reported as secondary evidence only.

## Appearance split (6k budget)

| row | SWD ↓ | MMD ↓ | SSIM ↑ | MUSIQ ↑ | NIMA ↑ | MANIQA ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| w/o hist | 0.3114 | 0.02973 | 0.7405 | 32.09 | 4.818 | 0.9084 |
| w/o hf | 0.1020 | 0.00184 | 0.8346 | 30.00 | 4.711 | 0.9058 |
| w/o bright-hf | 0.1082 | 0.00212 | 0.8478 | 29.48 | 4.860 | 0.9098 |

The histogram term carries the appearance group; the two high-frequency terms act
on texture rather than on the global intensity law.
