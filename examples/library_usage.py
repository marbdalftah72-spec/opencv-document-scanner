"""Library usage example: scan the built-in synthetic page in all modes.

Run from the repository root:

    python examples/library_usage.py

Writes examples/output/demo_before.png plus one scan per mode
(bw / gray / color) and prints the detected corners and the corner
error against the demo page's known ground truth. No sample photo and
no OpenCV installation are required (the NumPy/Pillow fallback runs
the same API).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from scanner import HAS_OPENCV, make_demo_document, save_image, scan_document


def main() -> int:
    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)

    photo, true_corners = make_demo_document()
    save_image(photo, os.path.join(out_dir, "demo_before.png"))
    print(f"backend: {'OpenCV' if HAS_OPENCV else 'NumPy/Pillow fallback'}")
    print(f"input photo: {photo.shape[1]}x{photo.shape[0]}")

    for mode in ("bw", "gray", "color"):
        scan, corners = scan_document(photo, mode=mode)
        path = os.path.join(out_dir, f"demo_after_{mode}.png")
        save_image(scan, path)
        error = float(np.abs(corners - true_corners).max())
        print(f"mode={mode:<5} -> {path}  "
              f"({scan.shape[1]}x{scan.shape[0]}, max corner error {error:.1f} px)")

    print("detected corners (tl, tr, br, bl):", corners.astype(int).tolist())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
