"""Run SR-JEPA on an image or directory; optionally measure Y-PSNR/SSIM."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.loader import clear_mask_caches, load_model
from tools.images import EXTENSIONS, flip_pad, psnr_ssim, read_rgb, to_tensor, to_uint8, write_rgb


def pad_to_window(tensor, window, mode):
    if mode == "flip":
        return flip_pad(tensor, window)
    height, width = tensor.shape[-2:]
    target_h = (height + window - 1) // window * window
    target_w = (width + window - 1) // window * window
    # Native reflect padding for normal images; grow very small inputs safely.
    while tensor.shape[-2:] != (target_h, target_w):
        h, w = tensor.shape[-2:]
        dh = min(target_h - h, max(1, h - 1))
        dw = min(target_w - w, max(1, w - 1))
        mode_here = "replicate" if (dh and h == 1) or (dw and w == 1) else "reflect"
        tensor = F.pad(tensor, (0, dw, 0, dh), mode=mode_here)
    return tensor


def predict(model, tensor, scale, *, padding="reflect", tile=0, overlap=32):
    if scale not in model.scales:
        raise ValueError(f"Scale {scale} is not in this checkpoint's heads: {model.scales}")
    if tile < 0 or overlap < 0 or (tile and overlap >= tile):
        raise ValueError("Require tile >= 0 and 0 <= overlap < tile when tiling.")
    height, width = tensor.shape[-2:]
    window = model.encoder.window_size
    if not tile or max(height, width) <= tile:
        padded = pad_to_window(tensor, window, padding)
        return model.forward_eager(padded, scale)[..., :height * scale, :width * scale]
    tile = min(tile, height, width)
    if tile <= overlap:
        raise ValueError("The smaller input dimension must exceed tile overlap.")
    stride = tile - overlap
    starts_h = list(range(0, height - tile, stride)) + [height - tile]
    starts_w = list(range(0, width - tile, stride)) + [width - tile]
    output = tensor.new_zeros((tensor.shape[0], 3, height * scale, width * scale))
    weights = tensor.new_zeros((1, 1, height * scale, width * scale))
    for top in starts_h:
        for left in starts_w:
            patch = tensor[..., top:top + tile, left:left + tile]
            prediction = model.forward_eager(pad_to_window(patch, window, padding), scale)
            ys, xs = slice(top * scale, (top + tile) * scale), slice(left * scale, (left + tile) * scale)
            output[..., ys, xs] += prediction[..., :tile * scale, :tile * scale]
            weights[..., ys, xs] += 1
    return output / weights


def find_hr(lr_path, relative, hr_root, scale):
    stem = lr_path.stem
    candidates = [relative]
    if f"_LRBI_x{scale}" in stem:
        candidates.insert(0, relative.with_name(stem.replace(f"_LRBI_x{scale}", f"_HR_x{scale}") + ".png"))
    if stem.endswith(f"x{scale}"):
        candidates.append(relative.with_name(stem[:-len(f"x{scale}")] + ".png"))
    for candidate in candidates:
        path = hr_root / candidate
        if path.is_file():
            return path
    raise FileNotFoundError(f"No matching HR image for {lr_path} in {hr_root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=int, choices=(2, 3, 4), required=True)
    parser.add_argument("--hr", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tile", type=int, help="LR tile side; 0 means whole image. Default comes from config.")
    parser.add_argument("--tile-overlap", type=int)
    parser.add_argument("--padding", choices=("reflect", "flip"))
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    os.environ["SRJEPA_ATTENTION_BACKEND"] = "manual"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model, config = load_model(args.config, args.checkpoint, args.device)
    defaults = config.get("inference", {})
    tile = args.tile if args.tile is not None else defaults.get("tile", 0)
    overlap = args.tile_overlap if args.tile_overlap is not None else defaults.get("tile_overlap", 32)
    padding = args.padding or defaults.get("padding", "reflect")
    input_root = args.input if args.input.is_dir() else args.input.parent
    files = sorted(args.input.rglob("*")) if args.input.is_dir() else [args.input]
    files = [p for p in files if p.is_file() and p.suffix.lower() in EXTENSIONS]
    if not files:
        raise FileNotFoundError(f"No supported images in {args.input}")
    if args.output.resolve() == args.input.resolve() or args.output.resolve().is_relative_to(args.input.resolve()):
        raise ValueError("Use an output directory separate from the input tree.")
    if args.hr and (args.output.resolve() == args.hr.resolve() or args.output.resolve().is_relative_to(args.hr.resolve())):
        raise ValueError("Use an output directory separate from the HR reference tree.")
    output_names = [path.relative_to(input_root).with_suffix(".png") for path in files]
    if len(set(output_names)) != len(output_names):
        raise ValueError("Multiple input images would map to the same output PNG name.")
    records = []
    with torch.inference_mode():
        for index, path in enumerate(files, 1):
            relative = path.relative_to(input_root)
            tensor = to_tensor(read_rgb(path)).unsqueeze(0).to(args.device)
            prediction = predict(model, tensor, args.scale, padding=padding, tile=tile, overlap=overlap)
            rgb = to_uint8(prediction)
            destination = args.output / relative.with_suffix(".png")
            write_rgb(destination, rgb)
            record = {"input": str(relative), "output": str(destination.relative_to(args.output))}
            if args.hr:
                target = read_rgb(find_hr(path, relative, args.hr, args.scale))
                record["psnr_y"], record["ssim_y"] = psnr_ssim(rgb, target, args.scale)
            records.append(record)
            clear_mask_caches(model)
            print(f"[{index}/{len(files)}] {relative}", flush=True)
    report = {"model": config["name"], "scale": args.scale, "precision": "FP32", "tf32": False,
              "padding": padding, "tile": tile, "tile_overlap": overlap, "images": records}
    if args.hr:
        report["mean_psnr_y"] = float(np.mean([r["psnr_y"] for r in records]))
        report["mean_ssim_y"] = float(np.mean([r["ssim_y"] for r in records]))
        print(f"Y-PSNR {report['mean_psnr_y']:.4f} dB; Y-SSIM {report['mean_ssim_y']:.4f}")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
