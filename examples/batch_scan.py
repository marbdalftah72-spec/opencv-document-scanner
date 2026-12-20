"""Batch example: scan every image in a folder, report what happened.

Detection failures are collected instead of aborting the batch, so one
bad photo never loses the rest. A JSON summary records, per file, the
output path and corners on success or the error message on failure —
those are exactly the files to retry with manual corners.

Run from the repository root:

    python examples/batch_scan.py photos/ --out scans/ --mode bw
    python examples/batch_scan.py --demo-batch        # no photos needed
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scanner import load_image, make_demo_document, save_image, scan_document

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def scan_folder(input_dir: str, out_dir: str, mode: str) -> list[dict]:
    os.makedirs(out_dir, exist_ok=True)
    report: list[dict] = []
    for name in sorted(os.listdir(input_dir)):
        if not name.lower().endswith(IMAGE_EXTENSIONS):
            continue
        src = os.path.join(input_dir, name)
        dst = os.path.join(out_dir, os.path.splitext(name)[0] + "_scan.png")
        try:
            scan, corners = scan_document(load_image(src), mode=mode)
        except (ValueError, OSError) as exc:
            report.append({"file": name, "ok": False, "error": str(exc)})
            print(f"FAIL {name}: {exc}  (retry with --corners)")
            continue
        save_image(scan, dst)
        report.append({"file": name, "ok": True, "output": dst,
                       "corners": corners.astype(int).tolist(),
                       "size": [int(scan.shape[1]), int(scan.shape[0])]})
        print(f"OK   {name} -> {dst} ({scan.shape[1]}x{scan.shape[0]})")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input_dir", nargs="?", help="folder of document photos")
    parser.add_argument("--out", default="scans", help="output folder")
    parser.add_argument("--mode", choices=("bw", "gray", "color"), default="bw")
    parser.add_argument("--demo-batch", action="store_true",
                        help="generate 3 synthetic pages (different tilts/seeds) "
                             "and batch-scan them, no photos needed")
    args = parser.parse_args(argv)

    input_dir = args.input_dir
    if args.demo_batch:
        input_dir = os.path.join(args.out, "_demo_inputs")
        os.makedirs(input_dir, exist_ok=True)
        for seed in (7, 11, 23):
            photo, _ = make_demo_document(seed=seed)
            save_image(photo, os.path.join(input_dir, f"page_seed{seed}.png"))
    elif not input_dir or not os.path.isdir(input_dir):
        parser.error("give an existing input folder or use --demo-batch")

    report = scan_folder(input_dir, args.out, args.mode)
    summary_path = os.path.join(args.out, "batch_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    ok = sum(1 for row in report if row["ok"])
    print(f"\n{ok}/{len(report)} scanned; summary: {summary_path}")
    return 0 if ok == len(report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
