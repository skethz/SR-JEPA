"""Profile native SR-JEPA inference in FP32 (TF32 off, batch one)."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import torch

from models.loader import load_model, parameter_counts


class AtScale(torch.nn.Module):
    def __init__(self, model, scale):
        super().__init__()
        self.model, self.scale = model, scale

    def forward(self, image):
        return self.model.forward_eager(image, self.scale)


def worker(args):
    os.environ["SRJEPA_ATTENTION_BACKEND"] = "manual"
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = "cpu" if args.counts_only else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for latency/memory profiling; --counts-only works on CPU.")
    model, config = load_model(args.config, args.checkpoint, device)
    if args.scale not in model.scales:
        raise ValueError(f"The model does not have an x{args.scale} head")
    if args.input_size % model.encoder.window_size:
        raise ValueError("Use an input side divisible by the attention window for cost profiling.")
    wrapped = AtScale(model, args.scale).eval()
    x = torch.zeros(1, 3, args.input_size, args.input_size, device=device)
    result = dict(model=config["name"], scale=args.scale, input_shape=list(x.shape),
                  precision="FP32", tf32=False, torch=torch.__version__, **parameter_counts(model))
    with torch.inference_mode():
        if args.counts_only:
            from fvcore.nn import FlopCountAnalysis
            counter = FlopCountAnalysis(wrapped, (x,))
            counter.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            macs = float(counter.total())
            result.update(macs=macs, flops=2 * macs, unsupported_operations=dict(counter.unsupported_ops()))
        else:
            torch.backends.cudnn.benchmark = True
            for _ in range(args.warmup):
                y = wrapped(x)
            torch.cuda.synchronize()
            del y
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.iterations)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.iterations)]
            for start, end in zip(starts, ends):
                start.record()
                y = wrapped(x)
                end.record()
            torch.cuda.synchronize()
            times = [start.elapsed_time(end) for start, end in zip(starts, ends)]
            result.update(latency_ms=statistics.mean(times), peak_memory_mib=torch.cuda.max_memory_allocated() / 2**20,
                          output_finite=bool(torch.isfinite(y).all()), gpu=torch.cuda.get_device_name(),
                          cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scale", type=int, choices=(2, 3, 4), required=True)
    parser.add_argument("--input-size", type=int, default=64)
    parser.add_argument("--output", required=True)
    parser.add_argument("--counts-only", action="store_true")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.input_size, args.runs, args.warmup, args.iterations, args.cpu_threads) < 1:
        parser.error("Sizes, runs, passes and thread counts must be positive.")
    if args.worker or args.counts_only:
        worker(args)
        return
    with tempfile.TemporaryDirectory(prefix="srjepa_profile_") as directory:
        reports = []
        for index in range(args.runs):
            output = Path(directory) / f"run_{index}.json"
            command = [sys.executable, "-m", "tools.profile", "--worker", "--config", args.config,
                       "--checkpoint", args.checkpoint, "--scale", str(args.scale),
                       "--input-size", str(args.input_size), "--output", str(output),
                       "--warmup", str(args.warmup), "--iterations", str(args.iterations),
                       "--cpu-threads", str(args.cpu_threads)]
            subprocess.run(command, check=True)
            reports.append(json.loads(output.read_text()))
    ordered = sorted(reports, key=lambda item: item["latency_ms"])
    selected = ordered[len(ordered) // 2]
    summary = dict(selected, runs=reports, warmup=args.warmup, iterations=args.iterations,
                   aggregation="Median run by mean latency; peak allocated memory from the same run")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "runs"}))


if __name__ == "__main__":
    main()
