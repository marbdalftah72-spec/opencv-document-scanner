# OpenCV Document Scanner

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-optional%20(recommended)-5C3EE8)
![Tests](https://img.shields.io/badge/tests-14%20passing-brightgreen)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

Turn a tilted phone photo of a page into a flat, readable scan:
detect the page outline, order its four corners, warp it straight
with a perspective transform, and enhance it to clean black-and-white,
grayscale, or colour.

Built by **Ammar Studio** — AI engineering student, Egypt.
[GitHub](https://github.com/marbdalftah72-spec) ·
[LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/)

---

## Highlights

- **Full classic-CV pipeline, no ML model** — Gaussian blur → Canny
  edges → largest four-point contour → corner ordering → homography
  warp → adaptive threshold. Every step is inspectable plain code.
- **Runs without OpenCV.** A NumPy/Pillow fallback implements the
  exact same public API (Otsu-style threshold corner finding, bilinear
  inverse-homography warp, global threshold), so the demo, the
  examples, and the whole test suite pass in minimal environments.
  The CLI always prints which backend actually ran — no silent
  degradation.
- **Fails loudly, never silently.** Blank/low-contrast images and
  implausible quadrilaterals (covering <10% or >99% of the frame) are
  rejected with a clear `ValueError`, and you can always override the
  corners manually instead of getting a quietly bad scan.
- **Self-verifying demo.** The built-in synthetic page has known
  ground-truth corners, so `python main.py --demo` prints the real
  detection error (0.0 px with the fallback, ~1 px with OpenCV on the
  demo page) — no sample photo needed to try it.
- **Library + CLI + batch example**, 14 standard-library `unittest`
  tests, zero required dependencies beyond NumPy and Pillow.

## How it works

```
photo.jpg
   │
   ▼  1. DETECT    blur → Canny edges → dilate → contours
   │               largest 4-point approxPolyDP = page outline
   │               (fallback: Otsu threshold → extreme points)
   ▼  2. ORDER     corners sorted tl / tr / br / bl
   │               by coordinate sums (x+y) and differences (y−x)
   ▼  3. WARP      perspective transform (homography) onto a
   │               rectangle sized from the quad's edge lengths
   ▼  4. ENHANCE   bw: adaptive Gaussian threshold
                   gray: histogram equalisation / contrast stretch
                   color: warped image unchanged
scan.png
```

Safety rails in `find_document_corners`: images with a total
intensity range under 30 are rejected as too low-contrast to contain
a page, and a detected quadrilateral must cover between 10% and
99.5% of the frame — anything else raises `ValueError` so the caller
can ask for manual corners.

## Installation

```bash
git clone https://github.com/marbdalftah72-spec/opencv-document-scanner.git
cd opencv-document-scanner
pip install -r requirements.txt
```

`requirements.txt` installs NumPy, Pillow, and
`opencv-python-headless` (recommended: edge-based detection and
adaptive thresholding). To run with only the fallback backend:

```bash
pip install numpy Pillow   # OpenCV is optional at runtime
```

Requires Python 3.10+ (uses `X | None` type syntax).

## Quick start

```bash
# 1) See it work — synthetic tilted page, no sample photo needed:
python main.py --demo
# backend: NumPy/Pillow fallback        (or: OpenCV)
# input : demo_output/demo_before.png (900x650)
# output: demo_output/demo_after.png (593x414, mode=bw)
# detected corners: [[170, 90], [760, 150], [700, 560], [120, 500]]
# max corner error vs ground truth: 0.0 px

# 2) Scan a real photo:
python main.py photo.jpg -o scan.png              # black-and-white
python main.py photo.jpg --mode gray -o scan.png  # grayscale
python main.py photo.jpg --mode color -o scan.png # colour

# 3) Detection struggling? Give the corners yourself (any order):
python main.py photo.jpg --corners "120,80;760,140;700,560;110,500"
```

Exit codes: `0` success, `1` scan/detection error (with a tip to pass
`--corners`), `2` input file not found.

### CLI reference

| Argument | Default | Meaning |
|---|---|---|
| `input` | — | Photo of a document (any Pillow-readable format) |
| `-o`, `--output` | `scan.png` | Output image path |
| `--mode` | `bw` | `bw` (binarised), `gray` (contrast-stretched), or `color` |
| `--corners` | auto-detect | Manual corners `"x,y;x,y;x,y;x,y"`, any order |
| `--demo` | off | Scan the synthetic tilted page instead of a file |
| `--demo-dir` | `demo_output` | Where `--demo` writes `demo_before/after.png` |

### Output modes

| Mode | OpenCV backend | Fallback backend | Best for |
|---|---|---|---|
| `bw` | Adaptive Gaussian threshold (block 21, C 10) | Global threshold at 160 | Text pages, OCR input, printing |
| `gray` | Histogram equalisation | 1–99 percentile contrast stretch | Photos/diagrams on the page |
| `color` | Warped image as-is | Warped image as-is | Stamps, highlights, colour notes |

## Use it as a library

```python
from scanner import load_image, save_image, scan_document

photo = load_image("photo.jpg")
scan, corners = scan_document(photo, mode="bw")   # auto-detect corners
save_image(scan, "scan.png")
print("page corners (tl, tr, br, bl):", corners.tolist())

# Manual corners bypass detection entirely (any order):
import numpy as np
scan, used = scan_document(
    photo,
    corners=np.array([[120, 80], [760, 140], [700, 560], [110, 500]]),
    mode="color",
)
```

Images are RGB `numpy.uint8` arrays of shape `(height, width, 3)`
(`(height, width)` after `bw`/`gray` enhancement).

### Public API (`scanner.py`)

| Function | Purpose |
|---|---|
| `scan_document(image, corners=None, mode="bw")` | Full pipeline → `(result, corners_used)` |
| `find_document_corners(image)` | Detect page corners `(4, 2)` float32, tl/tr/br/bl; raises `ValueError` if none plausible |
| `four_point_transform(image, pts, width=None, height=None)` | Warp a quadrilateral into a straight rectangle |
| `enhance_scan(image, mode="bw")` | `bw` / `gray` / `color` enhancement |
| `order_points(pts)` | Sort 4 points into tl / tr / br / bl |
| `quad_area(pts)` | Shoelace area of an ordered quadrilateral |
| `make_demo_document(width=900, height=650, seed=7)` | Synthetic tilted page + ground-truth corners |
| `load_image(path)` / `save_image(image, path)` | Pillow-based I/O |
| `HAS_OPENCV` | `True` when the OpenCV backend is active |

## Examples

Runnable, documented examples live in [`examples/`](examples/README.md)
— none needs a sample photo or OpenCV:

```bash
python examples/library_usage.py    # all 3 modes + corner error vs truth
python examples/manual_corners.py   # explicit corners, shuffled order
python examples/batch_scan.py --demo-batch   # folder batch + JSON summary
python examples/batch_scan.py photos/ --out scans/ --mode bw
```

The batch example collects per-file failures instead of aborting, and
writes `batch_summary.json` listing exactly which files need a
manual-corners retry.

## Tests

14 standard-library `unittest` tests — geometry, detection against
the demo page's ground-truth corners, warp correctness, enhancement
modes, error cases, and CLI behaviour. They pass with **and** without
OpenCV installed:

```bash
python -m unittest discover -s tests -v
# Ran 14 tests ... OK
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `image has too little contrast to contain a page` | Blank or near-uniform image. Check the file; retake with the page against a contrasting background. |
| `no document quadrilateral found in image` | Edges too weak (white page on white desk, blur, glare). Install OpenCV for edge-based detection, improve lighting, or pass `--corners` manually. |
| `detected quadrilateral covers X% of the image` | The largest rectangle found isn't the page (a table edge, a screen). Crop tighter or pass `--corners`. |
| Scan is straight but text is faint in `bw` | Uneven lighting defeats the fallback's global threshold — install OpenCV (adaptive threshold) or use `--mode gray`. |
| Corners detected but slightly inside the page | The outline/shadow was taken as the edge. Nudge with manual `--corners`. |

## Limitations (honest list)

- One page per photo; no multi-page spread splitting, no dewarping of
  curved book pages, no OCR (the `bw` output is designed to feed an
  OCR engine, but none is bundled).
- Detection assumes the page is the largest clear quadrilateral —
  busy backgrounds with bigger rectangles can win; manual corners are
  the supported escape hatch.
- The fallback detector assumes a bright page on a darker background;
  OpenCV's edge-based detector has no such assumption and is
  recommended for real photos.

## Project layout

```
opencv-document-scanner/
├── main.py                  # CLI (--demo, --mode, --corners)
├── scanner.py               # detection, warp, enhancement, demo fixture
├── examples/
│   ├── README.md            # example index
│   ├── library_usage.py     # library API, all modes, error vs truth
│   ├── manual_corners.py    # explicit-corners escape hatch
│   └── batch_scan.py        # folder batch + JSON summary
├── tests/
│   └── test_scanner.py      # 14 unittest tests
├── requirements.txt
├── NOTICE.txt               # third-party attribution
└── LICENSE                  # MIT, for this original code
```

## Attribution & licence

Original application code by **Ammar**, built using
[OpenCV](https://opencv.org/) (Apache-2.0 — https://opencv.org/license/),
[NumPy](https://numpy.org/) (BSD-3-Clause) and
[Pillow](https://python-pillow.org/) (MIT-CMU). No upstream code was
copied; this project is original code using those libraries. See
`NOTICE.txt`. This project's own code is released under the MIT
licence (`LICENSE`).
