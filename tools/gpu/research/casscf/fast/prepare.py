#!/usr/bin/env python3
"""Prepare the accelerated counterpart of an existing ABCD D measurement."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


ABCD = Path(__file__).resolve().parents[1] / "abcd"


def accelerated_input(source, recovery=False):
    data = json.loads(source.read_text())
    gpu = data["bagel"][-1]["casscf_opt"]["gpu"]
    if not gpu["enabled"] or any(gpu.get(flag, False) for flag in (
            "trial_fp32", "ozaki2", "adaptive_precision", "cumulative_recovery")):
        raise ValueError("Expected the FP64 GPU control")
    gpu.update(ozaki2=True, adaptive_precision=True)
    if recovery:
        gpu["cumulative_recovery"] = True
    return json.dumps(data, indent=2)


def projection20():
    # Use the original ABCD GPU translation unit, including its resident (L, I)
    # lease. Change only the projected product W B after spectral refinement.
    source = (ABCD / "gpu_white.cu").read_text()
    for original, replacement in [
            ("product.w = 18;", "product.w = 20;"),
            ('"spectral20/18"', '"spectral20/20"'),
            ("18-modulus kernels", "20-modulus kernels")]:
        if source.count(original) != 1:
            raise ValueError(f"ABCD source changed, check {original!r}")
        source = source.replace(original, replacement)
    return source


def build20(build, output):
    """Run the ABCD build unchanged except for the alternate whitening unit."""
    script = ABCD / "build.sh"
    source = script.read_text()
    marker = '"$here/gpu_white.cu"'
    if source.count(marker) != 1:
        raise ValueError("ABCD build changed, check location of whitening unit")
    with tempfile.TemporaryDirectory() as tmp:
        unit = Path(tmp) / "gpu_white.cu"
        unit.write_text(projection20())
        # Bash changes directory in the build script. Use an absolute path
        # and keep $0 so its repository discovery remains unchanged.
        subprocess.run(["bash", "-c", source.replace(marker, '"$FAST_WHITE"'),
                        str(script), str(build), str(output)], check=True,
                       env=dict(os.environ, FAST_WHITE=str(unit.resolve())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--input", type=Path, help="write accelerated JSON instead of the 20-modulus CUDA source")
    mode.add_argument("--build", type=Path, help="build the D20 driver against an existing CUDA build")
    parser.add_argument("--recovery", action="store_true", help="enable cumulative recovery in the new JSON")
    args = parser.parse_args()
    if args.recovery and not args.input:
        parser.error("--recovery needs --input")
    if args.build:
        build20(args.build, args.output)
    else:
        text = accelerated_input(args.input, args.recovery) if args.input else projection20()
        with args.output.open("x") as stream:
            stream.write(text)
