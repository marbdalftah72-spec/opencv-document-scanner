# Examples

All examples run from the repository root and work with or without
OpenCV installed (the NumPy/Pillow fallback implements the same API).
None of them needs a sample photo — each can generate the built-in
synthetic tilted page, whose true corners are known, so you can see
the detection error instead of taking it on faith.

| Example | What it shows | Command |
|---|---|---|
| [`library_usage.py`](library_usage.py) | Using `scanner.py` as a library: scan one page in `bw`, `gray` and `color` modes, print corners + error vs ground truth | `python examples/library_usage.py` |
| [`manual_corners.py`](manual_corners.py) | Bypassing detection with explicit corners (any order) — the escape hatch for low-contrast photos | `python examples/manual_corners.py` |
| [`batch_scan.py`](batch_scan.py) | Scanning a whole folder; failures are reported per file (with a JSON summary) instead of aborting the batch | `python examples/batch_scan.py --demo-batch` |

## With your own photos

```bash
# One photo, automatic detection:
python main.py photo.jpg -o scan.png

# One photo, corners you picked yourself:
python examples/manual_corners.py photo.jpg \
    --corners "120,80;760,140;700,560;110,500" -o scan.png

# A folder of photos -> scans/ + scans/batch_summary.json
python examples/batch_scan.py photos/ --out scans/ --mode bw
```

Generated images land in `examples/output/` (library example) or the
folder passed with `--out` (batch example). Both are git-ignored.
