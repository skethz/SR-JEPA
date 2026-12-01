# Release verification

Packaging checks were run on CPU with Python 3.13.3 and PyTorch 2.9.1.

- Both released reference files match their recorded SHA-256 hashes and sizes.
- Every learned tensor loads without missing or unexpected keys.
- Forward passes succeed for all six released model/scale combinations: classical and lightweight ×2/×3/×4.
- The regression suite covers input padding, output dimensions, missing-weight rejection, the gradient-ratio cap and cosine gate, predictor gradients with detached EMA targets, image metrics, and LMDB key normalization.
- An end-to-end check packed synthetic aligned images into LMDB, validated the data, trained a small model for a complete 12-update cycle (including all three JEPA updates), saved optimizer/EMA state, and resumed at update 13.
- The inference CLI generated four lightweight ×2 PNGs and a PSNR/SSIM report against synthetic references. These scores test the interface, not reconstruction quality.
- CPU operation counting for the released classical ×4 model reports 12,277,028 active inference parameters and 125,654,531,536 FLOPs at 64×64 LR input.

All 63 comparison rows were checked against the recorded source values, including numeric entries and missing-value markers.

Reference-checkpoint PSNR/SSIM values were extracted from existing evaluation records. Full-scale training and GPU latency/memory measurements were not rerun for this packaging check. MATLAB preparation preserves the existing code's operations but was not executed during packaging.
