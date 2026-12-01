# Reference checkpoint provenance

The two released checkpoints cover classical and lightweight SR. Their training histories differ from the included 500K-update JEPA training configuration. The comparison results and scores for these downloadable checkpoints are recorded separately.

| Model | Saved weights | Stored parameters | Active inference parameters |
| --- | --- | --- | --- |
| Classical | EMA at 2,000,000 updates | 12,728,999 | 12,277,028 |
| Lightweight | EMA at 1,000,000 updates | 705,900 | 705,900 |

## Classical and lightweight

The saved training records describe from-scratch training on a dataset snapshot named `keep4`, using RGB L1 plus 0.05-weighted sym19 SWT bands on Y. The recorded objective has JEPA weight zero. These are reference reconstruction checkpoints, not checkpoints of the 500K joint-training recipe.

The classical run used effective batch 32 and a 2M-update cosine learning-rate schedule, with 5K warm-up updates and EMA momentum 0.996→0.9999. The lightweight run finished at 1M updates, with batch 36 per GPU on four GPUs and a shortened cosine schedule. Both used Muon for encoder linear matrices and Adam for the remaining parameters.

The classical state retains an inactive token-dictionary branch (451,971 parameters). The release loader validates those tensors while the model respects `active: false` during inference. All three scale adapters and reconstruction heads remain active options in one shared checkpoint.

The inference JSON files retain the architecture needed to load each checkpoint. They deliberately do not embed machine-specific data paths or masquerade as historical training configurations.

## Measured reference-checkpoint results

Values below are PSNR / SSIM, extracted from archived MATLAB evaluation records. Inference used FP32, TF32 off, whole-image manual attention, no TTA, and EMA weights. Metrics use the Y channel and a scale-pixel border.

| Model | Scale | Set5 | Set14 | BSD100 | Urban100 | Manga109 |
| --- | --- | --- | --- | --- | --- | --- |
| Classical | ×2 | 38.6486 / 0.9633 | 35.0262 / 0.9281 | 32.7004 / 0.9062 | 35.1255 / 0.9505 | 40.5455 / 0.9813 |
| Classical | ×3 | 35.1147 / 0.9334 | 31.3091 / 0.8565 | 29.5994 / 0.8183 | 30.8722 / 0.8970 | 35.7996 / 0.9567 |
| Classical | ×4 | 33.1484 / 0.9066 | 29.3652 / 0.7990 | 28.0344 / 0.7528 | 28.4516 / 0.8457 | 32.8098 / 0.9316 |
| Lightweight | ×2 | 38.2434 / 0.9615 | 34.1732 / 0.9230 | 32.4123 / 0.9027 | 33.2603 / 0.9385 | 39.5080 / 0.9788 |
| Lightweight | ×3 | 34.6956 / 0.9302 | 30.7028 / 0.8484 | 29.3207 / 0.8114 | 29.0819 / 0.8701 | 34.5991 / 0.9504 |
| Lightweight | ×4 | 32.5456 / 0.8998 | 28.9349 / 0.7888 | 27.7817 / 0.7435 | 26.8950 / 0.8091 | 31.4006 / 0.9181 |

The [machine-readable results](../benchmarks/reference_checkpoints.json) preserve full precision and MATLAB version. [Manifest hashes](../checkpoints/manifest.json) identify the exact files. These archived scores were not recomputed as part of repository packaging.
