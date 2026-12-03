"""Reusable, optimized computer vision operations for Smart Surveillance."""

from __future__ import annotations

from functools import lru_cache
import shutil
import subprocess
import tempfile
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import pytesseract
except ImportError:  # pragma: no cover - optional fallback to tesseract CLI
    pytesseract = None


_FACE_CASCADE: Optional[cv2.CascadeClassifier] = None
_EYE_CASCADE: Optional[cv2.CascadeClassifier] = None


def get_cascades() -> Tuple[cv2.CascadeClassifier, cv2.CascadeClassifier]:
    """Lazily load and cache Haar cascade classifiers."""
    global _FACE_CASCADE, _EYE_CASCADE
    if _FACE_CASCADE is None:
        _FACE_CASCADE = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    if _EYE_CASCADE is None:
        _EYE_CASCADE = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
    return _FACE_CASCADE, _EYE_CASCADE


def resize_aspect(frame: np.ndarray, target_width: int) -> np.ndarray:
    """Resize an image to `target_width` while preserving aspect ratio."""
    h, w = frame.shape[:2]
    if w == target_width:
        return frame
    target_height = max(1, int(round(target_width * h / w)))
    interp = cv2.INTER_AREA if target_width < w else cv2.INTER_LINEAR
    return cv2.resize(frame, (target_width, target_height), interpolation=interp)


@lru_cache(maxsize=16)
def _gamma_lut(gamma: float) -> np.ndarray:
    """Build and cache a 256-entry uint8 gamma lookup table."""
    inv_gamma = 1.0 / max(gamma, 1e-6)
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8
    )
    return table


def adjust_gamma(image: np.ndarray, gamma: float = 1.5) -> np.ndarray:
    """Apply fast LUT-based gamma correction."""
    return cv2.LUT(image, _gamma_lut(round(float(gamma), 4)))


def enhance_clahe_lab(
    frame: np.ndarray,
    clahe: Optional[cv2.CLAHE] = None,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast on the L channel in LAB color space."""
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def kmeans_segment_cv(
    image: np.ndarray, k: int = 4, max_width: int = 240, attempts: int = 3
) -> np.ndarray:
    """Fast OpenCV C++ K-Means color quantization."""
    small = resize_aspect(image, min(max_width, image.shape[1]))
    pixels = small.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, attempts, cv2.KMEANS_PP_CENTERS
    )
    quantized = centers[labels.flatten()].reshape(small.shape).astype(np.uint8)
    return quantized


def detect_faces_roi(
    frame: np.ndarray,
    person_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: Tuple[int, int] = (32, 32),
    detect_eyes: bool = False,
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
    """Detect faces using Haar Cascade, optionally restricted to person ROIs.

    Running Haar Cascade inside upper-body regions of YOLO-detected persons
    reduces compute cost and eliminates false positives on background textures.
    """
    face_cascade, eye_cascade = get_cascades()
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    h, w = gray.shape

    rois: Iterable[Tuple[int, int, int, int]]
    if person_boxes:
        # Focus on upper 60% of each detected person box
        rois = [
            (
                max(0, x1),
                max(0, y1),
                min(w, x2),
                min(h, y1 + max(1, int((y2 - y1) * 0.65))),
            )
            for (x1, y1, x2, y2) in person_boxes
            if x2 > x1 and y2 > y1
        ]
    else:
        rois = [(0, 0, w, h)]

    faces: List[Tuple[int, int, int, int]] = []
    eyes: List[Tuple[int, int, int, int]] = []

    for rx1, ry1, rx2, ry2 in rois:
        patch = gray[ry1:ry2, rx1:rx2]
        if patch.shape[0] < min_size[1] or patch.shape[1] < min_size[0]:
            continue
        detected = face_cascade.detectMultiScale(
            patch, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size
        )
        for fx, fy, fw, fh in detected:
            ax, ay = rx1 + int(fx), ry1 + int(fy)
            faces.append((ax, ay, int(fw), int(fh)))
            if detect_eyes:
                eye_roi = gray[ay : ay + int(fh) // 2, ax : ax + int(fw)]
                for ex, ey, ew, eh in eye_cascade.detectMultiScale(eye_roi, 1.1, 6):
                    eyes.append((ax + int(ex), ay + int(ey), int(ew), int(eh)))

    return faces, eyes


def _ocr_via_cli(preprocessed: np.ndarray) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
    """Fallback TSV OCR using the system `tesseract` binary when pytesseract is absent."""
    if not shutil.which("tesseract"):
        return []
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        cv2.imwrite(tmp.name, preprocessed)
        proc = subprocess.run(
            ["tesseract", tmp.name, "stdout", "--oem", "3", "--psm", "6", "tsv"],
            capture_output=True,
            text=True,
            check=False,
        )
    results = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        text = parts[11].strip()
        try:
            conf = float(parts[10])
        except ValueError:
            continue
        if text:
            bbox = (int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9]))
            results.append((text, conf, bbox))
    return results


def ocr_text(
    image: np.ndarray,
    conf_thresh: float = 40.0,
    draw: bool = True,
    upscale: float = 2.0,
) -> Tuple[str, Optional[np.ndarray]]:
    """Extract text with word-level confidence filtering.

    Avoids copying `image` when `draw=False`. Falls back to `tesseract` CLI
    if `pytesseract` is not installed.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if upscale != 1.0:
        gray = cv2.resize(gray, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    entries: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
    if pytesseract is not None:
        data = pytesseract.image_to_data(
            thresh, config="--oem 3 --psm 6", output_type=pytesseract.Output.DICT
        )
        for i, raw_text in enumerate(data["text"]):
            t = raw_text.strip()
            conf = float(data["conf"][i])
            if t:
                bbox = (
                    int(data["left"][i]),
                    int(data["top"][i]),
                    int(data["width"][i]),
                    int(data["height"][i]),
                )
                entries.append((t, conf, bbox))
    else:
        entries = _ocr_via_cli(thresh)

    out = image.copy() if draw else None
    words: List[str] = []
    inv_scale = 1.0 / max(upscale, 1e-6)
    for t, conf, (lx, ly, lw, lh) in entries:
        if conf > conf_thresh:
            words.append(t)
            if out is not None:
                x = int(lx * inv_scale)
                y = int(ly * inv_scale)
                bw = int(lw * inv_scale)
                bh = int(lh * inv_scale)
                cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 200, 0), 2)
                cv2.putText(
                    out,
                    t,
                    (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                )

    return " ".join(words), out


def compute_dense_optical_flow(
    prev_gray: np.ndarray, curr_gray: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Compute Farneback dense optical flow and return (HSV BGR visualization, mean magnitude)."""
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*prev_gray.shape, 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), float(mag.mean())


def compute_sparse_optical_flow(
    prev_gray: np.ndarray, curr_frame: np.ndarray, curr_gray: np.ndarray
) -> np.ndarray:
    """Compute Lucas-Kanade sparse optical flow arrows overlaid on `curr_frame`."""
    vis = curr_frame.copy()
    p0 = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=150, qualityLevel=0.3, minDistance=7, blockSize=7
    )
    if p0 is not None:
        p1, st, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, p0, None, winSize=(15, 15), maxLevel=2
        )
        if p1 is not None and st is not None:
            for new, old in zip(p1[st == 1], p0[st == 1]):
                a, b = new.ravel()
                c, d = old.ravel()
                cv2.arrowedLine(
                    vis, (int(c), int(d)), (int(a), int(b)), (0, 255, 0), 2, tipLength=0.4
                )
    return vis
