"""Regression checks for checkpoint loading, padding and JEPA gradients."""

from pathlib import Path

import numpy as np
import pytest
import torch

from models.loader import build_model, load_model
from models.network_multiscale_srjepa import MultiScaleSRJEPAObjective
from tools.images import psnr_ssim
from tools.infer import pad_to_window, predict
from tools.prepare_lmdb import keyed_files
from training.train_multiscale_srjepa import _latent_gradient_controller


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(2)


def tiny_config():
    return {"name": "test", "netG": {"img_size": 8, "window_size": 8, "in_chans": 3,
            "img_range": 1, "depths": [2, 2], "embed_dim": 12, "num_heads": [3, 3],
            "psa_reduction": 2, "mlp_ratio": 1, "convffn_kernel_size": 3,
            "upsampler": "pixelshuffle", "resi_connection": "1conv",
            "historyattention": {"enable": True, "num_groups": 3}},
            "objective": {"scales": [2, 3, 4], "adapter_bottleneck": 4,
            "pixel_loss_type": "l1", "sigreg_lambda": 0,
            "predictor": {"predictor_type": "window_query", "shared_across_scales": True,
                          "predictor_heads": 3, "predictor_depth": 1, "predictor_window_size": 2}}}


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_native_shapes_and_small_inputs(scale):
    model = build_model(tiny_config()).eval()
    with torch.inference_mode():
        for height, width in [(1, 1), (5, 7), (8, 8), (9, 11)]:
            out = predict(model, torch.rand(1, 3, height, width), scale)
            assert out.shape == (1, 3, height * scale, width * scale)
            assert torch.isfinite(out).all()


def test_standard_reflect_padding_matches_torch():
    image = torch.rand(1, 3, 10, 11)
    assert torch.equal(pad_to_window(image, 8, "reflect"), torch.nn.functional.pad(image, (0, 5, 0, 6), mode="reflect"))


def test_missing_learned_tensor_is_rejected(tmp_path):
    import json
    config = tiny_config()
    path = tmp_path / "model.json"
    path.write_text(json.dumps(config))
    state = build_model(config).state_dict()
    state.pop("encoder.conv_first.weight")
    weights = tmp_path / "broken.pth"
    torch.save(state, weights)
    with pytest.raises(RuntimeError, match="Checkpoint mismatch"):
        load_model(path, weights)


def test_controller_caps_and_gates_latent_gradient():
    anchor = torch.tensor([1.0, 2.0], requires_grad=True)
    pixel = anchor.square().sum()
    positive = {"gradient_anchor": anchor, "pixel_loss": pixel, "prediction_loss": 20 * pixel}
    mu, cosine, ratio, *_ = _latent_gradient_controller(positive, 1.0, 0.1, -0.1, False)
    assert mu == pytest.approx(0.005)
    assert cosine == pytest.approx(1.0)
    assert ratio <= 0.1 + 1e-6
    negative = dict(positive, prediction_loss=-pixel)
    assert _latent_gradient_controller(negative, 1.0, 0.1, -0.1, False)[0] == 0


def test_jepa_updates_predictor_but_not_ema():
    cfg = tiny_config()
    model = MultiScaleSRJEPAObjective(cfg["netG"], cfg["objective"])
    output = model(torch.rand(1, 3, 8, 8), torch.rand(1, 3, 16, 16), 2, apply_jepa=True)
    (output["pixel_loss"] + 0.1 * output["prediction_loss"]).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.predictor.parameters())
    assert all(p.grad is None for p in model.student_ema.parameters())


def test_identical_images_have_perfect_metrics():
    image = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    psnr, ssim = psnr_ssim(image, image.copy(), 2)
    assert np.isinf(psnr)
    assert ssim == pytest.approx(1.0)


def test_lmdb_keys_preserve_dots_and_strip_scale(tmp_path):
    (tmp_path / "image.001x2.png").touch()
    assert list(keyed_files(tmp_path, scale=2)) == ["image.001"]


@pytest.mark.parametrize("kind,scales", [("classical", [2, 3, 4]), ("lightweight", [2, 3, 4])])
def test_reference_checkpoints(kind, scales):
    checkpoint = Path(f"checkpoints/srjepa_{kind}_sr.pth")
    if not checkpoint.is_file():
        pytest.skip("Download reference-checkpoints release assets to run this check")
    model, _ = load_model(f"configs/srjepa-{kind}.json", checkpoint)
    size = model.encoder.window_size
    with torch.inference_mode():
        for scale in scales:
            out = predict(model, torch.zeros(1, 3, size, size), scale)
            assert out.shape == (1, 3, size * scale, size * scale)
            assert torch.isfinite(out).all()
