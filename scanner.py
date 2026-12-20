"""Document scanner core — original code by Ammar.

Pipeline: edge detection -> largest quadrilateral contour -> corner
ordering -> perspective warp -> optional black-and-white enhancement.

OpenCV (Apache-2.0, https://opencv.org/license/) is used when it is
installed.  A small NumPy/Pillow fallback implements the same public API
(threshold-based corner finding, bilinear perspective warp, global
threshold enhancement) so the project also runs and its tests pass in
environments without OpenCV.  No upstream code is copied; this is
original application code built on top of those libraries.

Images are handled internally as RGB ``numpy.uint8`` arrays of shape
``(height, width, 3)`` (or ``(height, width)`` after enhancement).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:  # pragma: no cover - exercised when OpenCV is installed
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

__all__ = [
    "HAS_OPENCV",
    "order_points",
    "quad_area",
    "find_document_corners",
    "four_point_transform",
    "enhance_scan",
    "scan_document",
    "make_demo_document",
    "load_image",
    "save_image",
]

HAS_OPENCV = cv2 is not None


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------
def order_points(pts: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).ravel()  # y - x
    ordered[0] = pts[np.argmin(sums)]   # top-left: smallest x + y
    ordered[2] = pts[np.argmax(sums)]   # bottom-right: largest x + y
    ordered[1] = pts[np.argmin(diffs)]  # top-right: smallest y - x
    ordered[3] = pts[np.argmax(diffs)]  # bottom-left: largest y - x
    if len({tuple(p) for p in ordered}) != 4:
        raise ValueError("points do not form a quadrilateral")
    return ordered


def quad_area(pts: np.ndarray) -> float:
    """Shoelace area of an ordered quadrilateral."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def _validate_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("image must be a non-empty 2-D or 3-D array")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    return image


# ----------------------------------------------------------------------
# Corner detection
# ----------------------------------------------------------------------
def _corners_opencv(image: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    # Close small gaps so the page outline becomes one contour.
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(
            contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4:
            return order_points(approx.reshape(4, 2).astype(np.float32))
    return None


def _corners_fallback(image: np.ndarray) -> np.ndarray | None:
    """Bright-page-on-darker-background corner estimate (no OpenCV)."""
    gray = image.mean(axis=2)
    # Otsu-style threshold from the histogram.
    hist, _ = np.histogram(gray, bins=256, range=(0, 255))
    hist = hist.astype(np.float64)
    weight = np.cumsum(hist)
    mean = np.cumsum(hist * np.arange(256))
    total = weight[-1]
    if total == 0:
        return None
    between = (mean[-1] * weight - total * mean) ** 2 / (
        weight * (total - weight) + 1e-9)
    threshold = int(np.argmax(between))
    ys, xs = np.nonzero(gray > threshold)
    if len(xs) < 100:
        return None
    points = np.stack([xs, ys], axis=1).astype(np.float32)
    sums, diffs = points.sum(axis=1), points[:, 1] - points[:, 0]
    corners = np.array([
        points[np.argmin(sums)], points[np.argmin(diffs)],
        points[np.argmax(sums)], points[np.argmax(diffs)],
    ], dtype=np.float32)
    try:
        return order_points(corners)
    except ValueError:
        return None


def find_document_corners(image: np.ndarray) -> np.ndarray:
    """Return the document's four corners (tl, tr, br, bl) as float32.

    Raises ``ValueError`` when no plausible page quadrilateral is found,
    so callers can ask the user for manual corners instead of silently
    producing a bad scan.
    """
    image = _validate_image(image)
    if int(image.max()) - int(image.min()) < 30:
        raise ValueError("image has too little contrast to contain a page")
    corners = _corners_opencv(image) if HAS_OPENCV else None
    if corners is None:
        corners = _corners_fallback(image)
    if corners is None:
        raise ValueError("no document quadrilateral found in image")
    fraction = quad_area(corners) / float(image.shape[0] * image.shape[1])
    if not 0.10 <= fraction <= 0.995:
        raise ValueError(
            f"detected quadrilateral covers {fraction:.0%} of the image; "
            "expected a page covering 10%-99%")
    return corners


# ----------------------------------------------------------------------
# Perspective warp
# ----------------------------------------------------------------------
def _output_size(ordered: np.ndarray) -> tuple[int, int]:
    tl, tr, br, bl = ordered
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    return max(width, 1), max(height, 1)


def _warp_numpy(image: np.ndarray, ordered: np.ndarray,
                width: int, height: int) -> np.ndarray:
    """Bilinear perspective warp via the inverse homography (fallback)."""
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                    [0, height - 1]], dtype=np.float64)
    # Solve the 8x8 homography system dst -> ordered (inverse mapping).
    rows, rhs = [], []
    for (x, y), (u, v) in zip(dst, ordered.astype(np.float64)):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); rhs.append(u)
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y]); rhs.append(v)
    h = np.append(np.linalg.solve(np.array(rows), np.array(rhs)), 1.0)
    h = h.reshape(3, 3)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    denom = h[2, 0] * xs + h[2, 1] * ys + h[2, 2]
    src_x = (h[0, 0] * xs + h[0, 1] * ys + h[0, 2]) / denom
    src_y = (h[1, 0] * xs + h[1, 1] * ys + h[1, 2]) / denom
    x0 = np.clip(np.floor(src_x).astype(int), 0, image.shape[1] - 2)
    y0 = np.clip(np.floor(src_y).astype(int), 0, image.shape[0] - 2)
    dx = np.clip(src_x - x0, 0, 1)[..., None]
    dy = np.clip(src_y - y0, 0, 1)[..., None]
    img = image.astype(np.float64)
    top = img[y0, x0] * (1 - dx) + img[y0, x0 + 1] * dx
    bottom = img[y0 + 1, x0] * (1 - dx) + img[y0 + 1, x0 + 1] * dx
    return np.clip(top * (1 - dy) + bottom * dy, 0, 255).astype(np.uint8)


def four_point_transform(image: np.ndarray, pts: np.ndarray,
                         width: int | None = None,
                         height: int | None = None) -> np.ndarray:
    """Warp the quadrilateral ``pts`` into a straight rectangle."""
    image = _validate_image(image)
    ordered = order_points(pts)
    auto_w, auto_h = _output_size(ordered)
    width, height = width or auto_w, height or auto_h
    if HAS_OPENCV:
        dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                        [0, height - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(ordered, dst)
        return cv2.warpPerspective(image, matrix, (width, height))
    return _warp_numpy(image, ordered, width, height)


# ----------------------------------------------------------------------
# Enhancement
# ----------------------------------------------------------------------
def enhance_scan(image: np.ndarray, mode: str = "bw") -> np.ndarray:
    """Return ``image`` as ``color``, contrast-stretched ``gray``, or
    binarised ``bw`` (adaptive threshold with OpenCV, global without)."""
    image = _validate_image(image)
    if mode == "color":
        return image
    if mode not in ("gray", "bw"):
        raise ValueError(f"unknown mode {mode!r}; use color, gray or bw")
    if HAS_OPENCV:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if mode == "gray":
            return cv2.equalizeHist(gray)
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 21, 10)
    gray = image.mean(axis=2)
    if mode == "gray":
        lo, hi = np.percentile(gray, (1, 99))
        stretched = (gray - lo) * 255.0 / max(hi - lo, 1.0)
        return np.clip(stretched, 0, 255).astype(np.uint8)
    return np.where(gray > 160, 255, 0).astype(np.uint8)


# ----------------------------------------------------------------------
# Top-level API + I/O + demo fixture
# ----------------------------------------------------------------------
def scan_document(image: np.ndarray, corners: np.ndarray | None = None,
                  mode: str = "bw") -> tuple[np.ndarray, np.ndarray]:
    """Scan ``image``; returns ``(result, corners_used)``."""
    image = _validate_image(image)
    corners = (order_points(corners) if corners is not None
               else find_document_corners(image))
    warped = four_point_transform(image, corners)
    return enhance_scan(warped, mode), corners


def load_image(path: str) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def save_image(image: np.ndarray, path: str) -> None:
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)


def make_demo_document(width: int = 900, height: int = 650,
                       seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic 'photo' of a tilted page on a dark desk.

    Returns ``(image, true_corners)`` so the demo and the tests have a
    ground truth to check detection against — no sample photo needed.
    """
    rng = np.random.default_rng(seed)
    desk = np.zeros((height, width, 3), dtype=np.float64)
    gradient = np.linspace(38, 74, height)[:, None]
    desk[..., 0], desk[..., 1], desk[..., 2] = gradient, gradient * 0.92, gradient * 0.8
    desk += rng.normal(0, 4, desk.shape)
    image = Image.fromarray(np.clip(desk, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    corners = np.array([[170, 90], [760, 150], [700, 560], [120, 500]],
                       dtype=np.float32)  # tl, tr, br, bl
    draw.polygon([tuple(p) for p in corners], fill=(246, 244, 238),
                 outline=(210, 205, 195), width=3)

    def page_point(u: float, v: float) -> tuple[float, float]:
        """Bilinear point inside the page quad (u, v in 0..1)."""
        tl, tr, br, bl = corners
        top, bottom = tl + (tr - tl) * u, bl + (br - bl) * u
        p = top + (bottom - top) * v
        return float(p[0]), float(p[1])

    try:
        title_font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
        body_font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 21)
    except OSError:  # pragma: no cover - font path differs by OS
        title_font = body_font = ImageFont.load_default()
    lines = ["Perspective correction turns a tilted",
             "phone photo into a flat, readable page.",
             "", "1. Detect the page edges",
             "2. Order the four corners",
             "3. Warp with a homography",
             "4. Threshold for clean text"]
    # Draw the text on an overlay, then rotate it by the page's tilt so
    # the writing sits square on the page (and square after the warp).
    overlay = Image.new("RGBA", (620, 440), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.text((35, 25), "Lecture Notes", fill=(25, 35, 60, 255),
               font=title_font)
    for i, line in enumerate(lines):
        if line:
            odraw.text((35, 105 + i * 42), line, fill=(35, 40, 55, 255),
                       font=body_font)
    tilt = float(np.degrees(np.arctan2(corners[1][1] - corners[0][1],
                                       corners[1][0] - corners[0][0])))
    overlay = overlay.rotate(-tilt, resample=Image.BICUBIC, expand=True)
    anchor = page_point(0.04, 0.03)
    image.paste(overlay, (int(anchor[0]), int(anchor[1])), overlay)
    return np.asarray(image), corners
