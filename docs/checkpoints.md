# Pretrained checkpoints

The classical and lightweight checkpoints support ×2/×3/×4. They were trained with RGB L1 plus 0.05-weighted sym19 SWT bands on Y, with JEPA weight zero. Their training differs from the included 500K-update joint-training recipe; the results below apply to these downloadable weights.

| Model | Saved weights | Stored parameters | Active inference parameters |
| --- | --- | --- | --- |
| Classical | EMA at 2,000,000 updates | 12,728,999 | 12,277,028 |
| Lightweight | EMA at 1,000,000 updates | 705,900 | 705,900 |

Both models used Muon for encoder linear matrices and Adam for the remaining parameters. Classical training used batch 32, a 2M-update cosine learning-rate schedule, 5K warm-up updates, and EMA momentum 0.996→0.9999. Lightweight training used batch 36 per GPU on four GPUs and a 1M-update cosine schedule.

The classical checkpoint includes 451,971 inactive token-dictionary parameters, excluded from inference counts. All three scale adapters and reconstruction heads are included in the active parameter count.

## Measured reference-checkpoint results

Values are PSNR / SSIM from MATLAB evaluation, using FP32, TF32 off, whole-image manual attention, no TTA, and EMA weights. Metrics use the Y channel and a scale-pixel border.

| Model | Scale | Set5 | Set14 | BSD100 | Urban100 | Manga109 |
| --- | --- | --- | --- | --- | --- | --- |
| Classical | ×2 | 38.6486 / 0.9633 | 35.0262 / 0.9281 | 32.7004 / 0.9062 | 35.1255 / 0.9505 | 40.5455 / 0.9813 |
| Classical | ×3 | 35.1147 / 0.9334 | 31.3091 / 0.8565 | 29.5994 / 0.8183 | 30.8722 / 0.8970 | 35.7996 / 0.9567 |
| Classical | ×4 | 33.1484 / 0.9066 | 29.3652 / 0.7990 | 28.0344 / 0.7528 | 28.4516 / 0.8457 | 32.8098 / 0.9316 |
| Lightweight | ×2 | 38.2434 / 0.9615 | 34.1732 / 0.9230 | 32.4123 / 0.9027 | 33.2603 / 0.9385 | 39.5080 / 0.9788 |
| Lightweight | ×3 | 34.6956 / 0.9302 | 30.7028 / 0.8484 | 29.3207 / 0.8114 | 29.0819 / 0.8701 | 34.5991 / 0.9504 |
| Lightweight | ×4 | 32.5456 / 0.8998 | 28.9349 / 0.7888 | 27.7817 / 0.7435 | 26.8950 / 0.8091 | 31.4006 / 0.9181 |

Full-precision scores and MATLAB versions are available in the [benchmark data](../benchmarks/reference_checkpoints.json). The [manifest](../checkpoints/manifest.json) records checkpoint sizes, SHA-256 hashes, and matching configurations.
