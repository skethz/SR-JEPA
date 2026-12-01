# Evaluation conventions

## Image preparation

For classical benchmarks, modcrop each original HR image to dimensions divisible by the scale and generate LR with MATLAB `imresize(HR, 1/scale, 'bicubic')`. This convention is sensitive to interpolation, antialiasing, rounding, and border handling. The included MATLAB helper preserves the existing preparation operations:

```matlab
addpath('tools');
prepare_benchmarks('/path/to/testsets', 'data/benchmarks');
```

The input directory contains `Set5`, `Set14`, `BSD100`, `Urban100`, and `Manga109`. The script creates separate HR and LRBI directories at ×2/×3/×4.

## Inference and metrics

The reference-checkpoint evaluation uses FP32, manual attention, TF32 off, batch one, and EMA weights. Classical and lightweight images are processed as whole images with no test-time augmentation. The model's native inference uses reflection padding to a window multiple and crops the output to exactly `H×scale` by `W×scale`.

The release tool explicitly applies that padding, including safe extension for images smaller than a window. `--padding flip` provides flip-concatenation padding for protocols that require it. No ensemble or rescaling is silently applied.

Predictions are clamped to [0,1], multiplied by 255, rounded, and converted to uint8. Metrics compare these saved image values with the matching HR reference. The Y conversion matches floating-point MATLAB `rgb2ycbcr`, followed by the single-precision conversion used in the reference evaluator. A border equal to the scale is removed from all sides. SSIM uses an 11×11 Gaussian window with σ=1.5; the reported dataset value is the mean of per-image scores.

The reference score tables were computed with the recorded MATLAB evaluator. The Python helper uses the same Y/PSNR convention and standard Gaussian-window SSIM; small software/backend-dependent differences can remain.

Optional tiled inference averages overlapping predictions. Tiling changes boundary context and can change output pixels relative to whole-image inference.

The released classical and lightweight reconstruction heads are native ×2/×3/×4. Native-head predictions can be resized bicubically for non-integer output scales; this CLI exposes the native heads without that resizing.

## Efficiency

`tools.profile` uses the actual requested SR head, while parameter counts include all heads and adapters stored in the multi-scale model. The classical checkpoint also stores 451,971 inactive token-dictionary parameters; these are loaded for checkpoint compatibility but excluded from the inference parameter count and execution.

Operation counts use fvcore, with FLOPs reported as twice the counted MACs. Unsupported operators are reported explicitly; elementwise operations and reshaping are generally not included in that MAC convention. Cost profiling requires an LR input side divisible by the attention window.

Runtime profiling uses CUDA, FP32, TF32 off, batch one, and the requested LR input size. Three fresh processes each perform 50 warm-up and 200 CUDA-event-timed iterations. The default report selects the run with median mean latency and gives peak allocated CUDA memory from that same run. The JSON preserves all runs and environment metadata.

The [recorded comparison](../benchmarks/classical_sr_comparison.json) provides the reference measurements. This packaged implementation uses bounded attention-mask caches; hardware, caching, library versions, and concurrent load can change measured latency and memory. Measurements on other systems may differ from the recorded GH200 values.
