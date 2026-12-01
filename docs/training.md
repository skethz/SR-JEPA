# Training SR-JEPA

Run all commands from the repository root. `tools.train` wraps the existing scale-balanced trainer; it supports a single GPU and PyTorch distributed data parallel.

## Data

Use training-only DIV2K and Flickr2K images. Prepare aligned bicubic LR images separately at each scale, using MATLAB's bicubic resize convention. The LMDB packer stores the supplied PNG bytes without resizing or changing image values.

Corresponding HR/LR images must have matching relative paths. DIV2K's `0001x2.png` naming is normalized to `0001`. When combining datasets, retain dataset subdirectories such as `DIV2K/0001.png` and `Flickr2K/0001.png` to avoid collisions.

```text
data/DF2K/
  HR.lmdb/
  LR_X2.lmdb/
  LR_X3.lmdb/
  LR_X4.lmdb/
```

Each LMDB includes `meta_info.txt`, with identical sorted keys across the four stores. Each sample must be large enough for a 64×64 LR crop at all three scales. Benchmark images and validation images must not be part of training data.

Validate data without starting training:

```bash
python -m tools.train --opt configs/train-srjepa-classical.json \
  --dist false --validate-data-only
```

## Configuration and schedule

`configs/train-srjepa-classical.json` defines a 500K-update joint-training recipe. `configs/train-srjepa-lightweight.json` applies the same recipe to the smaller architecture. Both start from scratch, disable the optional token dictionary, and use μ_max=1 with no SIGReg term.

Each 12-update cycle contains nine normal pixel-reconstruction updates (×2, ×3, ×4 repeated three times) followed by three aligned JEPA updates. The latter use a shared 192×192 HR crop identity and the matching LR crops at each scale. Every update retains the RGB L1 reconstruction loss.

The shared predictor has depth 2 and window side 4. The prediction weight starts at update 500 and ramps over 1,500 updates. The controller computes pixel/prediction gradient norms and their cosine at the shared encoder latent. It caps the weighted prediction gradient at 10% of the pixel gradient and gates it off below cosine −0.1. EMA momentum follows a cosine schedule from 0.996 to 0.9999.

The global batch is 32 for every scale and for aligned JEPA updates. DDP divides it among ranks; use a GPU count that divides 32. Activation checkpointing is enabled to reduce memory. For a smaller global batch, explicitly override both schedules:

```bash
CUDA_VISIBLE_DEVICES=0 python -m tools.train \
  --opt configs/train-srjepa-classical.json --dist false \
  --batch-sizes 4 4 4 --aligned-batch-size 4 --workers 4
```

This changes the training recipe; it is not gradient accumulation preserving batch 32.

## Validation and resuming

Automatic validation is disabled until benchmark files are installed. To enable it, set `train.checkpoint_test` to a positive interval and `validation.test_root` to a directory containing:

```text
benchmarks/
  HR/Set5/x2/*_HR_x2.png
  LR/LRBI/Set5/x2/*_LRBI_x2.png
  ... same layout for x3 and x4
```

The `validation.benchmarks` list can include Set5, Set14, BSD100, Urban100, and Manga109. The MATLAB preparation helper in `tools/prepare_benchmarks.m` creates this layout.

Runs are saved under `runs/<task>/`, including option snapshots, logs, student and EMA weights, and resumable state. Re-running the same command resumes the latest complete state. Set `--task a_new_name` to start a separate run. `path.pretrained_state` can select a particular trusted local training state; it includes optimizer and RNG objects and must not come from an untrusted source.

Use `--max-steps` for a short execution check. Because the total step count also defines the EMA/cosine horizon, this is not an exact prefix of a full run. `--compile true` optionally enables compilation; the portable defaults use eager execution.

## Reference checkpoint provenance

The joint-training configs describe the JEPA recipe and are not the historical training snapshots of the downloadable weights. The reference classical/lightweight models were trained with L1 plus SWT under different schedules. See [checkpoint details](checkpoints.md).
