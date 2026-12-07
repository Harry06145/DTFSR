# DTFSR

**Unpaired Cross-Window Prior Guidance via Frozen-Teacher Residual Adaptation for NIR-II Fluorescence Imaging Super-Resolution**

Official PyTorch implementation of the paper. DTFSR enhances NIR-IIa fluorescence
frames by transferring the low-scattering structural prior of the NIR-IIb window,
without requiring paired or pixel-aligned cross-window data.

* A **flow-matching teacher** is trained on NIR-IIb frames only and then frozen; it
  carries the target-window generative prior.
* A compact **gated residual adapter** (≈2.5 M parameters) predicts the residual
  velocity field between the two windows from the NIR-IIa frame and its multi-scale
  white top-hat features.
* A **reverse cycle generator** and four alignment-free statistics (intensity
  histogram, global high-pass, bright-region high-pass, perivascular contrast)
  keep the input anatomy while moving the appearance statistics toward NIR-IIb.

Everything is trained on unpaired data: no A/B correspondence is assumed anywhere.

---

## Method

### Gated residual adapter

The student velocity field is

```
v_S(z, t | a) = v_T(z, t) + g(t) · m(a) · Δv_φ([z_t ; Φ(a) ; a], t)
```

with `v_T` the frozen teacher, `Φ(a)` the multi-scale white top-hat stack
(scales 7/12/20 px at the 640 grid, 14/24/40 at 1280) plus a Gaussian low-pass
background channel, `m(a) = 1[‖a‖₁ > 0]` the null indicator, and

```
g(t) = smoothstep(clip((t - t_lo) / (t_hi - t_lo), 0, 1)).
```

The adapter output convolution is zero-initialised, so `v_S ≡ v_T` at
initialisation, and `m(a) = 0` keeps the null branch bitwise identical to the
teacher at every step.

### Differentiable rollout

Translation starts from the NIR-IIa frame rather than from noise:

```
z⁰ = (1 - t_s) a + t_s ε,   zᵏ⁻¹ = zᵏ + Δₖ v_S(zᵏ, tₖ | a),   ẑ = zᴷ
```

with `t_s = 0.4`, `K = 2` steps during training and `K = 4` at inference. Each
step is gradient-checkpointed, so the rollout fits the same memory budget as a
single forward pass.

### Training objective

The released code implements exactly the six terms of the paper,

```
L = w_cond  L_cond
  + w_cycle L_cycle
  + w_hist  L_hist
  + w_hf    L_hf
  + w_bright L_bright
  + w_vessel L_vessel
```

| term | definition | weight |
| --- | --- | --- |
| `L_cond` | `‖v_S(z_t, t_c \| a) − (ε − b)‖²`, `t_c ~ U[t_min, t_max]` | 1.0 |
| `L_cycle` | `‖G_BA(ẑ) − a‖₁` | 0.5 |
| `L_hist` | W1 distance between sorted-pixel curves of `ẑ` and real `b` | 0.2 |
| `L_hf` | `\|std(H₅ẑ) − std(H₅b)\|`, `H₅` a 5×5 high-pass | 0.5 |
| `L_bright` | `[σ_{M(a)}(H₅ẑ) − σ_{M(b)}(H₅b)]₊`, `M` the top-2 % bright mask (σ_blur = 8, or 16 at 1280) | 0.5 |
| `L_vessel` | `[ρ − c(ẑ)]₊`, `c = (μ_V − μ_Ann) / (\|μ_V\| + \|μ_Ann\| + 0.15)`, `ρ = 0.78` | 0.2 |

`L_hist / L_hf / L_bright` are alignment-free statistics of the NIR-IIb appearance;
`L_vessel` uses the vessel support of the input frame (multi-scale top-hat,
q = 0.998 quantile, 6 px annulus), so it is also valid without A/B correspondence.
No adversarial critic is used.

---

## Repository layout

```
DTFSR/
├── configs/
│   ├── teacher_wfi.yaml        # flow-matching teacher on NIR-IIb (WFI)
│   ├── student_wfi_2x.yaml     # adapter student, 640x512 -> 1280x1024
│   ├── teacher_lsm_ft.yaml     # optional adaptation to light-sheet microscopy
│   └── student_lsm.yaml        # adapter student, 320x256 -> 640x512
├── nir_translate/
│   ├── config.py               # dataclass configuration
│   ├── data.py                 # unpaired dataset + image loading / resizing
│   ├── tophat.py               # multi-scale white top-hat bank, vessel support
│   ├── losses.py               # the five alignment-free terms + L_cycle
│   ├── reverse.py              # reverse generator G_BA
│   ├── common.py               # model / checkpoint / AMP helpers
│   ├── distributed.py          # torchrun helpers
│   ├── utils.py                # EMA, CSV logger, SSIM/PSNR helpers
│   └── models/                 # U-Net, Gaussian diffusion utilities
├── flow_matching_teacher/      # teacher training and sampling
├── flow_matching_student/
│   ├── adapter.py              # ConditionalResidualStudent (frozen backbone + adapter)
│   ├── fm_utils.py             # L_cond, the six-term objective, SDEdit rollout
│   └── train_student.py        # student training entry point
└── scripts/
    ├── prepare_data.py         # build the unpaired data layout
    ├── eval_test_2x.py         # test-split inference + statistics
    ├── metrics6.py             # the paper's six metrics (SWD/MMD/SSIM + 3 IQA)
    ├── metrics_2x.py           # light-weight CPU alternative (W1/KS/SSIM)
    ├── infer_fm_single.py      # single-frame inference (16-bit + preview)
    ├── train_teacher.sh
    ├── train_student.sh
    └── evaluate.sh
```

---

## Installation

```bash
conda create -n dtfsr python=3.10 -y
conda activate dtfsr
pip install -r requirements.txt
```

`torch >= 2.1` is required (bf16 autocast and `torch.utils.checkpoint` are
used). All experiments in the paper were run on NVIDIA RTX 4090 (24 GB).

The six-metric evaluation (`scripts/metrics6.py`) additionally needs

```bash
pip install pyiqa timm opencv-python scipy
```

and the three no-reference IQA checkpoints (NIMA-VGG16/AVA, MUSIQ-SPAQ,
MANIQA-PIPAL), which are not redistributed here; put them in one folder and set
`DTFSR_IQA_WEIGHTS=/path/to/iqa_weights`. `scripts/metrics_2x.py` is a
torch-free CPU alternative that reports CDF-W1 / KS / SSIM / gradient statistics
only.

## Data

Two public NIR-II datasets are used; we do not redistribute them.

* **WFI** (wide-field, in vivo): Ma et al., *Deep learning for in vivo
  near-infrared imaging*, PNAS 118 (2021).
* **LSM** (light-sheet microscopy): Wang et al., *Light-sheet microscopy in the
  near-infrared II window*, Nature Methods 16 (2019).

The loader expects `<root>/<split>/<A|B>/*.png` with `split ∈ {train, val, test}`.
`scripts/prepare_data.py` builds this layout (random split, 8-bit grayscale PNG):

```bash
python scripts/prepare_data.py --a-frames /data/wfi/A --b-frames /data/wfi/B \
    --out /data/wfi_unpaired --val-frac 0.1 --test-frac 0.1
```

The two windows are treated as **unpaired**: A and B frames never show the same
scene, and file names are intentionally unrelated.

## Training

Teacher (NIR-IIb prior), 22k steps at 512×640, batch 4/GPU:

```bash
NGPU=4 bash scripts/train_teacher.sh configs/teacher_wfi.yaml
```

Student (adapter), 6k steps at 1280×1024, batch 2/GPU, lr 1e-4:

```bash
# point train.teacher_ckpt in the config to the trained teacher
NGPU=4 bash scripts/train_student.sh configs/student_wfi_2x.yaml
```

The student run takes ≈10.6 h on four RTX 4090 (≈6.3 s/step) and writes
`runs/<exp_name>/{checkpoints,log.csv,samples,config.json}`. Checkpoints contain
the adapter, its EMA, the reverse generator and the optimiser states, so
`train.resume` can continue an interrupted run.

Light-sheet microscopy: first adapt the teacher (`configs/teacher_lsm_ft.yaml`,
3k steps, lr 3e-5), then train the adapter from that teacher
(`configs/student_lsm.yaml`, 6k steps).

## Inference

Single frame (writes 16-bit, 8-bit and side-by-side previews):

```bash
python scripts/infer_fm_single.py \
  --config configs/student_wfi_2x.yaml \
  --student runs/student_wfi_2x/checkpoints/fm_student_step006000.pt \
  --input /path/to/frame.png --out-dir out/ --weights ema
```

Batch evaluation on the test split:

```bash
ROOT=/data/wfi_unpaired bash scripts/evaluate.sh \
  runs/student_wfi_2x/checkpoints/fm_student_step006000.pt configs/student_wfi_2x.yaml
```

## Results

Numbers below are produced by `scripts/metrics6.py`: SWD/MMD are sliced
Wasserstein / RBF-MMD distances on four-orientation Gabor descriptors between the
output and real NIR-IIb frames, SSIM is computed against the bicubically
upsampled NIR-IIa input, and MUSIQ/NIMA/MANIQA are no-reference IQA scores.

WFI test set (107 frames, 1280×1024 grid):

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

LSM test set (320×256 → 640×512): PSNR **22.73 dB**, SSIM **0.7020**,
RMSE **22.32**, LPIPS **0.2314**, all best among the compared methods.

Ablation (WFI, 640 grid, 20k steps; removing one term at a time) and the
budget-sweep analysis are summarised in [`docs/RESULTS.md`](docs/RESULTS.md).
Note that the ablation was run on the 640-grid variant for compute reasons; its
numbers are internally consistent but not directly comparable to the 1280-grid
numbers above.

## Pretrained weights

| model | file | notes |
| --- | --- | --- |
| WFI teacher | `fm_teacher_best.pt` | 22k steps, 512×640 |
| WFI student | `fm_student_step006000.pt` | 6k steps, 1280×1024 |
| LSM teacher | `fm_teacher_lsm.pt` | 3k fine-tuning steps |
| LSM student | `fm_student_lsm.pt` | 6k steps, 640×512 |

Download links will be added upon publication; drop the files anywhere and point
`train.teacher_ckpt` / `--student` at them.

## Citation

```bibtex
@article{li2026dtfsr,
  title   = {Unpaired Cross-Window Prior Guidance via Frozen-Teacher Residual Adaptation for NIR-II Fluorescence Imaging Super-Resolution},
  author  = {Li, Hao and Zhao, Jinze and Huang, Qiushi and Tian, Jie and Hu, Zhenhua},
  journal = {Expert Systems with Applications},
  year    = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).

## Contact

Hao Li — lihao253@mials.ucas.ac.cn
Zhenhua Hu — zhenhua.hu@ia.ac.cn
