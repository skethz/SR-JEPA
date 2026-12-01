# SR-JEPA: Lightweight Multi-Scale Image Super-Resolution via Joint-Embedding Predictive Learning

> **Abstract:** We propose the Super-Resolution Joint-Embedding Predictive Architecture (*SR-JEPA*), a lightweight multi-scale super-resolution (SR) framework that learns a single encoder shared across scales through joint-embedding predictive learning. Although state-of-the-art fixed-scale methods achieve high peak signal-to-noise ratio (PSNR), they require a separately trained model for each SR scale, whereas existing multi-scale methods generally remain behind the strongest fixed-scale methods in reconstruction quality. To enable high-PSNR multi-scale SR with a lightweight model, SR-JEPA introduces a high-resolution (HR) latent predictor that maps the online low-resolution (LR) representation to the corresponding HR representation extracted by an HR encoder. This joint-embedding prediction objective encourages the shared LR encoder to preserve HR-predictive information across scales. On standard benchmarks, SR-JEPA outperforms a recent state-of-the-art fixed-scale method by up to **0.35 dB** in PSNR while using **37.9%** fewer parameters and **33.3%** fewer FLOPs and achieving **82.7%** lower latency.

![SR-JEPA architecture and Grouped History Attention](assets/architecture.png)

## 📑 Contents

1. [Installation](#️-installation)
2. [Pretrained Models](#-pretrained-models)
3. [Inference and Evaluation](#-inference-and-evaluation)
4. [Training](#-training)
5. [Results](#-results)
6. [Efficiency Profiling](#️-efficiency-profiling)
7. [Model Overview](#model-overview)
8. [Citation](#citation)

## ⚙️ Installation

Python 3.11 or newer and PyTorch 2.9.1 are supported by the release interfaces. A CUDA-enabled NVIDIA GPU is recommended; FP32 CPU inference is also available.

```bash
git clone https://github.com/skethz/SR-JEPA.git
cd SR-JEPA
conda create -n srjepa python=3.12 -y
conda activate srjepa
pip install -r requirements.txt
```

Select a CUDA build of PyTorch appropriate for your system using the [official installation instructions](https://pytorch.org/get-started/locally/).

## 🧩 Pretrained Models

Download the two reference checkpoints from the [GitHub release](https://github.com/skethz/SR-JEPA/releases/tag/reference-checkpoints):

```bash
gh release download reference-checkpoints --repo skethz/SR-JEPA \
  --pattern '*.pth' --dir checkpoints
python -m tools.check_checkpoints
```

Weights are release assets; cloning the repository downloads the code and configurations.

| Task | Native scales | Configuration | Checkpoint |
| --- | --- | --- | --- |
| Classical SR | ×2, ×3, ×4 in one model | [srjepa-classical.json](configs/srjepa-classical.json) | `srjepa_classical_sr.pth` |
| Lightweight SR | ×2, ×3, ×4 in one model | [srjepa-lightweight.json](configs/srjepa-lightweight.json) | `srjepa_lightweight_sr.pth` |

Every learned checkpoint tensor is checked when loading. Byte sizes and SHA-256 hashes are recorded in the [manifest](checkpoints/manifest.json). The [checkpoint guide](docs/checkpoints.md) records the training histories and measured results of these particular weights.

## 🔧 Inference and Evaluation

Run classical ×4 SR on a directory of LR images:

```bash
python -m tools.infer \
  --config configs/srjepa-classical.json \
  --checkpoint checkpoints/srjepa_classical_sr.pth \
  --scale 4 --input /path/to/LR --output outputs/classical_x4
```

Use `--scale 2` or `--scale 3` with the **same checkpoint** for the other native scales. For lightweight SR, select `srjepa-lightweight.json` and `srjepa_lightweight_sr.pth`.

Add `--hr /path/to/HR` to calculate Y-channel PSNR and SSIM. The tool accepts matching filenames, DIV2K pairs such as `0001x4.png` / `0001.png`, and benchmark pairs such as `baby_LRBI_x4.png` / `baby_HR_x4.png`. Results are saved as PNGs with a `metrics.json` report. A single input image is also supported.

Classical and lightweight configurations use whole-image inference. Use `--tile 256 --tile-overlap 32` when memory is limited, or `--device cpu` for CPU inference.

Quality evaluation uses FP32, TF32 off, EMA weights, no self-ensemble, rounded 8-bit output, and Y-channel metrics with a border equal to the scale. The released-checkpoint pipeline uses reflection padding; `--padding flip` selects flip-concatenation padding for comparisons requiring that convention. Tiling and padding can affect scores. See [evaluation conventions](docs/evaluation.md).

## 🔥 Training

The included trainer implements joint pixel reconstruction and latent prediction with the shared encoder. Prepare training-only DIV2K + Flickr2K (DF2K) HR images and MATLAB-bicubic LR images at ×2, ×3, and ×4, then pack them into aligned LMDBs:

```bash
python -m tools.prepare_lmdb \
  --hr /path/to/DF2K/HR \
  --lr-x2 /path/to/DF2K/LR/X2 \
  --lr-x3 /path/to/DF2K/LR/X3 \
  --lr-x4 /path/to/DF2K/LR/X4 \
  --output data/DF2K
```

Start from scratch on one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.train \
  --opt configs/train-srjepa-classical.json --dist false
```

Or use eight GPUs with global batch size 32:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc_per_node=8 -m tools.train \
  --opt configs/train-srjepa-classical.json --dist true
```

| Setting | Classical JEPA recipe |
| --- | --- |
| Data / total updates | DF2K / 500,000 |
| Normal LR patch / global batch | 64×64 / 32 |
| 12-update cycle | 9 reconstruction-only + 3 JEPA updates; pixel loss on all 12 |
| Aligned JEPA HR patch | 192×192, with matched ×2/×3/×4 views |
| Optimizers | Muon for encoder linear matrices; Adam for remaining parameters |
| Learning rate | 2×10⁻⁴; halved at 250k / 400k / 450k / 475k |
| EMA momentum | 0.996 → 0.9999, cosine |
| Maximum latent-loss weight | μ_max = 1; ramp starts at 500 over 1,500 updates |
| Gradient control | 10% latent-gradient ratio cap; cosine threshold −0.1 |
| Precision | BF16 autocast with FP32 parameters |

The [training guide](docs/training.md) covers data layout, resuming, validation, and the lightweight configuration. These are portable joint-training recipes. The downloaded reference weights have separate pixel/SWT training histories, documented in [checkpoint details](docs/checkpoints.md).

## 📊 Results

The tables below compare 21 fixed-scale and multi-scale methods at each of ×2, ×3, and ×4. Each benchmark cell shows PSNR (dB) / SSIM.

✓ includes both discrete-scale and arbitrary-scale models; ✗ requires a separately pretrained model for each scale. **Bold** and <ins>underlined</ins> scores mark the best and second-best results, respectively. SR-JEPA's efficiency values are also bolded. A dash denotes an unreported value. Memory is shown in MiB.

### ×2 classical SR

| Method | Multi-Scale | Params (M) | FLOPs (G) | Latency (ms) | Memory (MiB) | Set5 | Set14 | BSD100 | Urban100 | Manga109 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SwinIR | ✗ | 11.8 | 102.7 | 28.6 | 138.5 | 38.42 / 0.9623 | 34.46 / 0.9250 | 32.53 / 0.9041 | 33.81 / 0.9427 | 39.92 / 0.9797 |
| CAT-A | ✗ | 16.5 | 155.0 | 83.7 | 281.5 | 38.51 / 0.9626 | 34.78 / 0.9265 | 32.59 / 0.9047 | 34.26 / 0.9440 | 40.10 / 0.9805 |
| ART | ✗ | 16.4 | 151.1 | 46.0 | 170.9 | 38.56 / 0.9629 | 34.59 / 0.9267 | 32.58 / 0.9048 | 34.30 / 0.9452 | 40.24 / 0.9808 |
| HAT | ✗ | 20.6 | 203.4 | 48.1 | 273.1 | 38.63 / 0.9630 | 34.86 / 0.9274 | 32.62 / 0.9053 | 34.45 / 0.9466 | 40.26 / 0.9809 |
| SRFormer | ✗ | 10.4 | 103.2 | 34.2 | 175.1 | 38.51 / 0.9627 | 34.44 / 0.9253 | 32.57 / 0.9046 | 34.09 / 0.9449 | 40.07 / 0.9802 |
| IPG | ✗ | 18.1 | 273.6 | 70.2 | 529.7 | 38.61 / <ins>0.9632</ins> | 34.73 / 0.9270 | 32.60 / 0.9052 | 34.48 / 0.9464 | 40.24 / <ins>0.9810</ins> |
| ATD | ✗ | 21.8 | 258.5 | 63.9 | 222.1 | 38.61 / 0.9629 | <ins>34.92</ins> / <ins>0.9275</ins> | <ins>32.64</ins> / 0.9054 | 34.73 / 0.9476 | 40.35 / <ins>0.9810</ins> |
| MambaIR | ✗ | 20.4 | 221.0 | 44.1 | 248.7 | 38.57 / 0.9627 | 34.67 / 0.9261 | 32.58 / 0.9048 | 34.15 / 0.9446 | 40.28 / 0.9806 |
| MambaIRv2 | ✗ | 22.9 | 223.0 | 81.2 | 223.4 | <ins>38.65</ins> / 0.9631 | 34.89 / <ins>0.9275</ins> | 32.62 / 0.9053 | 34.49 / 0.9468 | <ins>40.42</ins> / <ins>0.9810</ins> |
| PFT | ✗ | 19.6 | 183.5 | 176.2 | 621.2 | **38.68** / **0.9635** | **35.00** / **0.9280** | **32.67** / **0.9058** | **34.90** / **0.9490** | **40.49** / **0.9815** |
| VDSR | ✓ | 0.7 | 21.8 | - | - | 37.53 / 0.9587 | 33.03 / 0.9124 | 31.90 / 0.8960 | 30.76 / 0.9140 | - / - |
| MDSR | ✓ | 8.0 | 53.3 | - | - | 38.11 / 0.9602 | 33.85 / 0.9198 | 32.29 / 0.9007 | 32.84 / 0.9347 | - / - |
| MS-LapSRN | ✓ | 0.2 | 12.4 | 4.5 | 44.3 | 37.78 / 0.960 | 33.28 / 0.915 | 32.05 / 0.898 | 31.15 / 0.919 | 37.78 / 0.976 |
| MDCN | ✓ | 15.6 | 107.4 | - | - | 38.19 / 0.9612 | 33.86 / 0.9202 | 32.32 / 0.9014 | 32.92 / 0.9355 | 39.09 / 0.9780 |
| RDN-LIIF | ✓ | 22.3 | 225.6 | - | - | 38.17 / - | 33.97 / - | 32.32 / - | 32.87 / - | - / - |
| ArbRCAN | ✓ | 16.9 | 128.5 | 84.5 | 181.1 | 38.26 / - | 34.09 / - | 32.39 / - | 33.14 / - | 39.37 / - |
| RDN-LTE | ✓ | 22.5 | 208.5 | 20.0 | 225.6 | 38.23 / - | 34.09 / - | 32.36 / - | 33.04 / - | - / - |
| RDN-CiaoSR | ✓ | 23.4 | 348.2 | 25.3 | 1021.9 | 38.29 / - | 34.22 / - | 32.41 / - | 33.30 / 0.938 | 39.51 / - |
| RDN-SRNO | ✓ | 22.8 | 206.4 | 19.1 | 334.0 | 38.32 / - | 34.27 / - | 32.43 / - | 33.33 / - | - / - |
| RDN-GSASR | ✓ | 41.2 | 628.0 | 78.7 | 729.4 | 38.38 / 0.9621 | 34.16 / 0.9226 | 32.43 / 0.9029 | 33.53 / 0.9406 | 39.17 / 0.9784 |
| **SR-JEPA** | ✓ | **12.3** | **120.7** | **33.0** | **627.7** | 38.55 / 0.9627 | 34.83 / 0.9273 | **32.67** / <ins>0.9057</ins> | <ins>34.79</ins> / <ins>0.9484</ins> | 40.38 / 0.9808 |

### ×3 classical SR

| Method | Multi-Scale | Params (M) | FLOPs (G) | Latency (ms) | Memory (MiB) | Set5 | Set14 | BSD100 | Urban100 | Manga109 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SwinIR | ✗ | 11.9 | 104.2 | 26.1 | 138.9 | 34.97 / 0.9318 | 30.93 / 0.8534 | 29.46 / 0.8145 | 29.75 / 0.8826 | 35.12 / 0.9537 |
| CAT-A | ✗ | 16.6 | 156.5 | 93.5 | 282.8 | 35.06 / 0.9326 | 31.04 / 0.8538 | 29.52 / 0.8160 | 30.12 / 0.8862 | 35.38 / 0.9546 |
| ART | ✗ | 16.6 | 152.7 | 45.4 | 170.9 | 35.07 / 0.9325 | 31.02 / 0.8541 | 29.51 / 0.8159 | 30.10 / 0.8871 | 35.39 / 0.9548 |
| HAT | ✗ | 20.8 | 205.0 | 48.5 | 274.4 | 35.07 / 0.9329 | 31.08 / 0.8555 | 29.54 / 0.8167 | 30.23 / 0.8896 | 35.53 / 0.9552 |
| SRFormer | ✗ | 10.6 | 104.9 | 35.0 | 175.9 | 35.02 / 0.9323 | 30.94 / 0.8540 | 29.48 / 0.8156 | 30.04 / 0.8865 | 35.26 / 0.9543 |
| IPG | ✗ | 18.3 | 275.2 | 72.9 | 530.6 | 35.10 / 0.9332 | 31.10 / 0.8554 | 29.53 / 0.8168 | 30.36 / 0.8901 | 35.53 / 0.9554 |
| ATD | ✗ | 22.0 | 260.1 | 63.4 | 223.0 | 35.11 / 0.9330 | 31.13 / 0.8556 | 29.57 / 0.8176 | 30.46 / 0.8917 | 35.63 / 0.9558 |
| MambaIR | ✗ | 20.6 | 222.6 | 42.9 | 248.6 | 35.08 / 0.9323 | 30.99 / 0.8536 | 29.51 / 0.8157 | 29.93 / 0.8841 | 35.43 / 0.9546 |
| MambaIRv2 | ✗ | 23.1 | 224.5 | 82.0 | 224.1 | **35.18** / **0.9334** | 31.12 / <ins>0.8557</ins> | 29.55 / 0.8169 | 30.28 / 0.8905 | 35.61 / 0.9556 |
| PFT | ✗ | 19.8 | 185.0 | 174.5 | 621.9 | <ins>35.15</ins> / <ins>0.9333</ins> | <ins>31.16</ins> / **0.8561** | <ins>29.58</ins> / <ins>0.8178</ins> | <ins>30.56</ins> / <ins>0.8931</ins> | <ins>35.67</ins> / <ins>0.9560</ins> |
| VDSR | ✓ | 0.7 | 49.0 | - | - | 33.66 / 0.9213 | 29.77 / 0.8314 | 28.82 / 0.7976 | 27.14 / 0.8279 | - / - |
| MDSR | ✓ | 8.0 | 54.8 | - | - | 34.66 / 0.9280 | 30.44 / 0.8452 | 29.25 / 0.8091 | 28.79 / 0.8655 | - / - |
| MS-LapSRN | ✓ | 0.2 | 62.0 | 7.1 | 78.1 | 34.06 / 0.924 | 29.97 / 0.835 | 28.93 / 0.802 | 27.47 / 0.837 | 32.68 / 0.939 |
| MDCN | ✓ | 15.6 | 113.6 | - | - | 34.69 / 0.9294 | 30.54 / 0.8470 | 29.26 / 0.8095 | 28.83 / 0.8662 | 34.17 / 0.9485 |
| RDN-LIIF | ✓ | 22.3 | 282.6 | - | - | 34.68 / - | 30.53 / - | 29.26 / - | 28.82 / - | - / - |
| ArbRCAN | ✓ | 16.9 | 129.0 | 81.4 | 282.4 | 34.76 / - | 30.64 / - | 29.32 / - | 28.98 / - | 34.55 / - |
| RDN-LTE | ✓ | 22.5 | 241.2 | 25.0 | 311.3 | 34.72 / - | 30.58 / - | 29.30 / - | 28.97 / - | - / - |
| RDN-CiaoSR | ✓ | 23.4 | 530.8 | 39.4 | 1752.3 | 34.85 / - | 30.65 / - | 29.34 / - | 29.17 / 0.871 | 34.57 / - |
| RDN-SRNO | ✓ | 22.8 | 239.4 | 22.5 | 602.1 | 34.84 / - | 30.71 / - | 29.37 / - | 29.14 / - | - / - |
| RDN-GSASR | ✓ | 41.2 | 628.0 | 79.3 | 729.7 | 34.90 / 0.9313 | 30.74 / 0.8511 | 29.36 / 0.8131 | 29.35 / 0.8760 | 34.26 / 0.9507 |
| **SR-JEPA** | ✓ | **12.3** | **122.2** | **29.3** | **627.9** | 35.07 / 0.9327 | **31.24** / <ins>0.8557</ins> | **29.61** / **0.8181** | **30.80** / **0.8945** | **35.82** / **0.9562** |

### ×4 classical SR

| Method | Multi-Scale | Params (M) | FLOPs (G) | Latency (ms) | Memory (MiB) | Set5 | Set14 | BSD100 | Urban100 | Manga109 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SwinIR | ✗ | 11.9 | 107.7 | 27.6 | 139.7 | 32.92 / 0.9044 | 29.09 / 0.7950 | 27.92 / 0.7489 | 27.45 / 0.8254 | 32.03 / 0.9260 |
| CAT-A | ✗ | 16.6 | 160.0 | 84.9 | 282.1 | 33.08 / 0.9052 | 29.18 / 0.7960 | 27.99 / 0.7510 | 27.89 / 0.8339 | 32.39 / 0.9285 |
| ART | ✗ | 16.5 | 156.1 | 44.0 | 172.1 | 33.04 / 0.9051 | 29.16 / 0.7958 | 27.97 / 0.7510 | 27.77 / 0.8321 | 32.31 / 0.9283 |
| HAT | ✗ | 20.8 | 208.4 | 48.9 | 274.2 | 33.04 / 0.9056 | 29.23 / 0.7973 | 28.00 / 0.7517 | 27.97 / 0.8368 | 32.48 / 0.9292 |
| SRFormer | ✗ | 10.5 | 108.5 | 33.0 | 176.2 | 32.93 / 0.9041 | 29.08 / 0.7953 | 27.94 / 0.7502 | 27.68 / 0.8311 | 32.21 / 0.9271 |
| IPG | ✗ | 17.0 | 268.5 | 58.6 | 522.9 | **33.15** / <ins>0.9062</ins> | 29.24 / 0.7973 | 27.99 / 0.7519 | 28.13 / 0.8392 | 32.53 / 0.9300 |
| ATD | ✗ | 22.0 | 263.5 | 62.1 | 222.8 | <ins>33.14</ins> / 0.9061 | 29.25 / 0.7976 | <ins>28.02</ins> / 0.7524 | <ins>28.22</ins> / <ins>0.8414</ins> | <ins>32.65</ins> / <ins>0.9308</ins> |
| MambaIR | ✗ | 20.6 | 226.0 | 46.9 | 249.8 | 33.03 / 0.9046 | 29.20 / 0.7961 | 27.98 / 0.7503 | 27.68 / 0.8287 | 32.32 / 0.9272 |
| MambaIRv2 | ✗ | 23.1 | 228.0 | 86.0 | 224.6 | <ins>33.14</ins> / 0.9057 | 29.23 / 0.7975 | 28.00 / 0.7511 | 27.89 / 0.8344 | 32.57 / 0.9295 |
| PFT | ✗ | 19.8 | 188.5 | 176.7 | 621.8 | **33.15** / **0.9065** | <ins>29.29</ins> / <ins>0.7978</ins> | <ins>28.02</ins> / <ins>0.7527</ins> | 28.20 / 0.8412 | 32.63 / 0.9306 |
| VDSR | ✓ | 0.7 | 87.1 | - | - | 31.35 / 0.8838 | 28.01 / 0.7674 | 27.29 / 0.7251 | 25.18 / 0.7524 | - / - |
| MDSR | ✓ | 8.0 | 58.3 | - | - | 32.50 / 0.8973 | 28.72 / 0.7857 | 27.72 / 0.7418 | 26.67 / 0.8041 | - / - |
| MS-LapSRN | ✓ | 0.2 | 62.0 | 7.2 | 78.4 | 31.74 / 0.889 | 28.26 / 0.774 | 27.43 / 0.731 | 25.51 / 0.768 | 29.54 / 0.897 |
| MDCN | ✓ | 15.6 | 127.1 | - | - | 32.48 / 0.8985 | 28.83 / 0.7879 | 27.74 / 0.7423 | 26.69 / 0.8049 | 31.10 / 0.9163 |
| RDN-LIIF | ✓ | 22.3 | 362.5 | - | - | 32.50 / - | 28.80 / - | 27.74 / - | 26.68 / - | - / - |
| ArbRCAN | ✓ | 16.9 | 129.7 | 86.1 | 424.3 | 32.55 / - | 28.87 / - | 27.76 / - | 26.68 / - | 31.36 / - |
| RDN-LTE | ✓ | 22.5 | 287.0 | 29.0 | 312.4 | 32.61 / - | 28.88 / - | 27.77 / - | 26.81 / - | - / - |
| RDN-CiaoSR | ✓ | 23.4 | 786.5 | 55.4 | 1753.3 | 32.66 / - | 28.93 / - | 27.83 / - | 27.11 / 0.814 | 31.57 / - |
| RDN-SRNO | ✓ | 22.8 | 285.7 | 27.5 | 976.0 | 32.69 / - | 28.97 / - | 27.83 / - | 26.98 / - | - / - |
| RDN-GSASR | ✓ | 41.2 | 628.0 | 76.8 | 730.1 | 32.83 / 0.9027 | 28.96 / 0.7922 | 27.84 / 0.7471 | 27.15 / 0.8177 | 31.31 / 0.9208 |
| **SR-JEPA** | ✓ | **12.3** | **125.7** | **30.6** | **628.2** | 33.06 / 0.9036 | **29.39** / **0.7982** | **28.10** / **0.7538** | **28.55** / **0.8453** | **32.87** / **0.9311** |

The full comparison is also available as [structured benchmark data](benchmarks/classical_sr_comparison.json).

![Urban100 ×4 PSNR versus FLOPs](assets/efficiency.png)

Scores for the downloadable 2M-update classical checkpoint and 1M-update lightweight checkpoint are listed separately in [reference-checkpoint results](docs/checkpoints.md#measured-reference-checkpoint-results).

## ⏱️ Efficiency Profiling

Native ×2/×3/×4 inference costs on an NVIDIA GH200 with FP32, TF32 off, batch one, and 64×64 LR input:

| Scale | Inference parameters | FLOPs | Latency | Peak memory |
| --- | --- | --- | --- | --- |
| ×2 | 12.3M | 120.7G | 33.0 ms | 627.7 MiB |
| ×3 | 12.3M | 122.2G | 29.3 ms | 627.9 MiB |
| ×4 | 12.3M | 125.7G | 30.6 ms | 628.2 MiB |

Measure operation counts locally:

```bash
python -m tools.profile \
  --config configs/srjepa-classical.json \
  --checkpoint checkpoints/srjepa_classical_sr.pth --scale 4 \
  --counts-only --output outputs/classical_x4_counts.json
```

Measure CUDA latency and memory:

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.profile \
  --config configs/srjepa-classical.json \
  --checkpoint checkpoints/srjepa_classical_sr.pth --scale 4 \
  --input-size 64 --output outputs/classical_x4_runtime.json
```

The tool runs three independent processes, each with 50 warm-up and 200 timed iterations. It selects the median run by mean latency and reports that run's peak allocated memory in MiB. Counts use fvcore with FLOPs = 2×MACs and expose unsupported operations in the report. Runtime values depend on hardware, software, and execution details; see [profiling details](docs/evaluation.md#efficiency).

## Model Overview

| Component | Classical | Lightweight |
| --- | --- | --- |
| Native scales | ×2/×3/×4 | ×2/×3/×4 |
| Stages × blocks | 6×6 | 4×6 |
| Feature channels | 192 | 60 |
| Attention window / heads | 64 / 6 | 16 / 6 |
| PSA reduction | 4 | 2 |
| GHA groups | 6 | 6 |
| Reconstruction | PixelShuffle | Direct PixelShuffle |

Core implementations are [the shared encoder and GHA](models/network_srjepa.py), [multi-scale SR and its objective](models/network_multiscale_srjepa.py), and [latent predictors](models/lejepa.py).

For checks:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Citation

```bibtex
@misc{srjepa2026,
  title = {SR-JEPA: Lightweight Multi-Scale Image Super-Resolution via Joint-Embedding Predictive Learning},
  author = {Seungki Hong},
  year = {2026},
  howpublished = {Code repository},
  url = {https://github.com/skethz/SR-JEPA}
}
```
