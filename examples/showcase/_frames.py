"""Shared headless output. Each example also runs as a single still."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import taichi_forge as ti


STYLES = ("original", "urushi", "celadon", "aurora", "ink")


def parser(description, backend, width, style):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--style", choices=STYLES, default=style, help="lighting and motion study (default: %(default)s)")
    p.add_argument("--arch", choices=["cpu", "cuda", "vulkan"], default=backend)
    p.add_argument("--width", type=int, default=width, help="output width in pixels")
    p.add_argument("--frames", type=int, default=180, help="number of frames in a full sequence")
    p.add_argument("--output", type=Path, help="PNG file or, with --sequence, a frame directory")
    p.add_argument("--sequence", action="store_true", help="emit numbered PNGs in chronological order")
    p.add_argument("--check", action="store_true", help="also run numerical checks")
    return p


def start(args, name):
    if args.width < 64 or args.frames < 2:
        raise ValueError("need width >= 64 and frames >= 2")
    args.look = STYLES.index(args.style)
    if args.output is None:
        if args.look:
            name += "_" + args.style
        args.output = Path(name if args.sequence else name + ".png")
    (args.output if args.sequence else args.output.parent).mkdir(parents=True, exist_ok=True)
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    if ti.cfg.arch == ti.vulkan:
        print(ti.tools.vulkan_runtime_diagnostics()["device"]["device_name"])


def save(args, pixels, index):
    image = Image.fromarray(np.asarray(pixels, dtype=np.uint8))
    if image.width != args.width:
        size = args.width, round(image.height * args.width / image.width)
        image = image.resize(size, Image.Resampling.LANCZOS)
    image.save(args.output / f"{index:04d}.png" if args.sequence else args.output, compress_level=2)
