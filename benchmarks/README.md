# Recorded results

- `classical_sr_comparison.json`: the complete classical SR comparison, with 21 methods at each of ×2/×3/×4 (63 rows), efficiency metrics, and PSNR/SSIM on five benchmarks. Missing values are `null`.
- `reference_checkpoints.json`: measured PSNR/SSIM for the downloadable classical 2M EMA and lightweight 1M EMA weights, extracted from the archived MATLAB evaluation records.

The comparison table and reference-checkpoint results describe different training histories. Comparison values were checked against the recorded source values. Memory is reported in MiB. See [checkpoint provenance](../docs/checkpoints.md) and [evaluation conventions](../docs/evaluation.md).

Profiling new runs writes separate JSON files under `outputs/`; recorded values are not overwritten.
