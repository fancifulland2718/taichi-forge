"""Encode a numbered PNG sequence as a silent, looping WebP preview."""

import argparse
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=360)
    parser.add_argument("--fps", type=int, default=30, help="source frame rate")
    parser.add_argument("--stride", type=int, default=1, help="take every Nth source frame")
    parser.add_argument("--start", type=int, default=0, help="first frame to include")
    parser.add_argument("--hold", type=int, default=0, help="extra milliseconds at the end")
    parser.add_argument("--quality", type=int, default=76)
    args = parser.parse_args()
    paths = sorted(args.folder.glob("[0-9][0-9][0-9][0-9].png"))
    if min(args.width, args.fps, args.stride) < 1 or min(args.hold, args.start) < 0:
        parser.error("invalid width, frame rate or timing")
    indices = list(range(args.start, len(paths), args.stride))
    if len(indices) < 2:
        parser.error("need at least two numbered frames")
    if args.hold and indices[-1] != len(paths) - 1:
        indices.append(len(paths) - 1)
    frames = []
    for i in indices:
        with Image.open(paths[i]) as source:
            size = (args.width, round(args.width * source.height / source.width))
            frames.append(source.resize(size, Image.Resampling.LANCZOS))
    times = [round(i * 1000 / args.fps) for i in indices + [len(paths)]]
    durations = [b - a for a, b in zip(times, times[1:])]
    durations[-1] += args.hold
    frames[0].save(
        args.output,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        quality=args.quality,
        method=5,
    )


if __name__ == "__main__":
    main()
