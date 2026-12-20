"""Command-line interface for the document scanner.

Original code by Ammar, using OpenCV (Apache-2.0) when available.

Examples:
    python main.py --demo                 # synthetic page -> demo_output/
    python main.py photo.jpg -o scan.png  # scan a real photo (bw mode)
    python main.py photo.jpg --mode color -o scan.png
    python main.py photo.jpg --corners "120,80;760,140;700,560;110,500"
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from scanner import (HAS_OPENCV, load_image, make_demo_document, save_image,
                     scan_document)


def parse_corners(text: str) -> np.ndarray:
    try:
        points = [[float(v) for v in pair.split(",")]
                  for pair in text.split(";")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            'corners must look like "x,y;x,y;x,y;x,y"') from exc
    if len(points) != 4 or any(len(p) != 2 for p in points):
        raise argparse.ArgumentTypeError("exactly four x,y corners required")
    return np.array(points, dtype=np.float32)


def run_demo(out_dir: str, mode: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    photo, true_corners = make_demo_document()
    result, corners = scan_document(photo, mode=mode)
    before = os.path.join(out_dir, "demo_before.png")
    after = os.path.join(out_dir, "demo_after.png")
    save_image(photo, before)
    save_image(result, after)
    error = float(np.abs(corners - true_corners).max())
    print(f"backend: {'OpenCV' if HAS_OPENCV else 'NumPy/Pillow fallback'}")
    print(f"input : {before} ({photo.shape[1]}x{photo.shape[0]})")
    print(f"output: {after} ({result.shape[1]}x{result.shape[0]}, mode={mode})")
    print(f"detected corners: {corners.astype(int).tolist()}")
    print(f"max corner error vs ground truth: {error:.1f} px")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", nargs="?", help="photo of a document")
    parser.add_argument("-o", "--output", default="scan.png",
                        help="output image path (default: scan.png)")
    parser.add_argument("--mode", choices=("bw", "gray", "color"),
                        default="bw", help="enhancement mode (default: bw)")
    parser.add_argument("--corners", type=parse_corners, default=None,
                        help='manual corners "x,y;x,y;x,y;x,y" (any order)')
    parser.add_argument("--demo", action="store_true",
                        help="scan a synthetic tilted page instead of a file")
    parser.add_argument("--demo-dir", default="demo_output",
                        help="where --demo writes its images")
    args = parser.parse_args(argv)

    if args.demo:
        return run_demo(args.demo_dir, args.mode)
    if not args.input:
        parser.error("give an input image or use --demo")
    if not os.path.isfile(args.input):
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 2
    try:
        photo = load_image(args.input)
        result, corners = scan_document(photo, corners=args.corners,
                                        mode=args.mode)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("tip: pass --corners manually if detection fails",
              file=sys.stderr)
        return 1
    save_image(result, args.output)
    print(f"backend: {'OpenCV' if HAS_OPENCV else 'NumPy/Pillow fallback'}")
    print(f"corners: {corners.astype(int).tolist()}")
    print(f"saved {args.output} ({result.shape[1]}x{result.shape[0]}, "
          f"mode={args.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
