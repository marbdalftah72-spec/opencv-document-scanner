"""Manual-corners example: skip detection when you already know the page.

Automatic detection can struggle on low-contrast photos (white page on
a white desk, heavy shadows, another rectangle in frame). Instead of
failing silently, ``scan_document`` accepts explicit corners in any
order and warps exactly that quadrilateral.

Run from the repository root:

    python examples/manual_corners.py                 # synthetic page
    python examples/manual_corners.py photo.jpg \
        --corners "120,80;760,140;700,560;110,500" -o scan.png
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from main import parse_corners
from scanner import load_image, make_demo_document, save_image, scan_document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", nargs="?", help="photo (default: synthetic demo page)")
    parser.add_argument("--corners", type=parse_corners, default=None,
                        help='manual corners "x,y;x,y;x,y;x,y" (any order)')
    parser.add_argument("-o", "--output", default="scan_manual.png")
    parser.add_argument("--mode", choices=("bw", "gray", "color"), default="bw")
    args = parser.parse_args(argv)

    if args.input:
        if args.corners is None:
            parser.error("--corners is required when scanning a real photo")
        photo, corners = load_image(args.input), args.corners
    else:
        # Deliberately shuffled: order_points() inside scan_document
        # sorts them into tl / tr / br / bl for you.
        photo, true_corners = make_demo_document()
        corners = true_corners[[2, 0, 3, 1]]

    scan, used = scan_document(photo, corners=corners, mode=args.mode)
    save_image(scan, args.output)
    print(f"corners used (tl, tr, br, bl): {used.astype(int).tolist()}")
    print(f"saved {args.output} ({scan.shape[1]}x{scan.shape[0]}, mode={args.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
