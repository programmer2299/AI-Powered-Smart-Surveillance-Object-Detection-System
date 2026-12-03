"""Integrated Smart Surveillance pipeline with tracking, motion, face, and OCR."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import os
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .vision_ops import detect_faces_roi, enhance_clahe_lab, ocr_text, resize_aspect


@dataclass
class SurveillanceConfig:
    """Configuration for the SmartSurveillance pipeline."""

    yolo_weights: str = "yolo11n.pt"
    width: int = 640
    conf: float = 0.35
    ocr_every: int = 30
    face_every: int = 3
    trail_len: int = 30
    min_motion_area: int = 900
    motion_alert_pct: float = 0.5
    alert_classes: Tuple[str, ...] = ("person",)
    enable_yolo: bool = True
    device: Optional[str] = None


def _select_device(requested: Optional[str]) -> str:
    """Pick the best available inference device."""
    if requested:
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class SmartSurveillance:
    """End-to-end video surveillance pipeline combining CLAHE, MOG2, YOLO+ByteTrack, Haar, and OCR."""

    def __init__(self, config: Optional[SurveillanceConfig] = None, **kwargs):
        if config is None:
            config = SurveillanceConfig(**kwargs)
        self.cfg = config
        self.device = _select_device(config.device)

        self.model = None
        if config.enable_yolo:
            try:
                from ultralytics import YOLO

                self.model = YOLO(config.yolo_weights)
            except Exception as exc:
                print(f"[SmartSurveillance] YOLO disabled (load failed: {exc})")

        self.fgbg = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=32, detectShadows=True
        )
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self.trails: Dict[int, Deque[Tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=self.cfg.trail_len)
        )
        self._id_colors: Dict[int, Tuple[int, int, int]] = {}
        self.unique_ids: Dict[int, str] = {}
        self.log: List[dict] = []
        self.ocr_log: List[dict] = []
        self.sample_frames: List[np.ndarray] = []
        self.last_faces: List[Tuple[int, int, int, int]] = []
        self.last_text: str = ""

    def _color_for_id(self, tid: int) -> Tuple[int, int, int]:
        """Return a deterministic cached BGR color for a track ID."""
        col = self._id_colors.get(tid)
        if col is None:
            rng = np.random.RandomState(tid)
            col = tuple(int(c) for c in rng.randint(60, 255, 3))
            self._id_colors[tid] = col
        return col

    def enhance(self, frame: np.ndarray) -> np.ndarray:
        """Apply LAB-space CLAHE contrast enhancement."""
        return enhance_clahe_lab(frame, clahe=self.clahe)

    def motion(self, raw_frame: np.ndarray) -> Tuple[List[Tuple[int, int, int, int]], float]:
        """Detect foreground motion on lightly denoised raw frames using MOG2."""
        denoised = cv2.GaussianBlur(raw_frame, (5, 5), 0)
        mask = self.fgbg.apply(denoised)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel)
        mask = cv2.dilate(mask, self.morph_kernel, iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [
            cv2.boundingRect(c)
            for c in cnts
            if cv2.contourArea(c) > self.cfg.min_motion_area
        ]
        motion_pct = float((mask > 0).mean() * 100.0)
        return boxes, motion_pct

    def process(self, frame: np.ndarray, idx: int) -> np.ndarray:
        """Process a single BGR frame and return the annotated visualization frame."""
        t0 = time.perf_counter()
        frame = resize_aspect(frame, self.cfg.width)
        enh = self.enhance(frame)
        view = enh.copy()

        # 1. Motion detection on denoised raw frame (avoids CLAHE noise amplification)
        m_boxes, m_pct = self.motion(frame)
        for x, y, bw, bh in m_boxes:
            cv2.rectangle(view, (x, y), (x + bw, y + bh), (0, 165, 255), 1)

        # 2. Object Detection + ByteTrack
        counts: Counter = Counter()
        person_boxes: List[Tuple[int, int, int, int]] = []
        if self.model is not None:
            results = self.model.track(
                enh,
                persist=True,
                tracker="bytetrack.yaml",
                conf=self.cfg.conf,
                device=self.device,
                half=(self.device == "cuda"),
                verbose=False,
            )
            r = results[0]
            if r.boxes is not None and r.boxes.id is not None:
                ids = r.boxes.id.int().cpu().tolist()
                xyxy = r.boxes.xyxy.cpu().numpy()
                clss = r.boxes.cls.int().cpu().tolist()
                for box, tid, cls in zip(xyxy, ids, clss):
                    x1, y1, x2, y2 = box.astype(int)
                    name = self.model.names[cls]
                    counts[name] += 1
                    self.unique_ids[tid] = name
                    if name == "person":
                        person_boxes.append((int(x1), int(y1), int(x2), int(y2)))

                    trail = self.trails[tid]
                    trail.append(((x1 + x2) // 2, (y1 + y2) // 2))
                    col = self._color_for_id(tid)
                    cv2.rectangle(view, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(
                        view,
                        f"ID{tid} {name}",
                        (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        col,
                        2,
                    )
                    if len(trail) > 1:
                        cv2.polylines(
                            view, [np.array(trail, dtype=np.int32)], False, col, 2
                        )

        # 3. ROI-guided Haar face detection (every N frames)
        if idx % self.cfg.face_every == 0:
            faces, _ = detect_faces_roi(
                enh,
                person_boxes=person_boxes if person_boxes else None,
                scale_factor=1.1,
                min_neighbors=6,
                min_size=(36, 36),
            )
            self.last_faces = faces
        for fx, fy, fw, fh in self.last_faces:
            cv2.rectangle(view, (fx, fy), (fx + fw, fy + fh), (255, 0, 0), 2)

        # 4. Periodic OCR (without redundant image copy)
        if idx % self.cfg.ocr_every == 0:
            txt, _ = ocr_text(frame, draw=False)
            self.last_text = txt[:40]
            if txt:
                self.ocr_log.append({"frame": idx, "text": txt})

        # 5. Alert logic & HUD overlay
        alert = (
            any(counts[c] > 0 for c in self.cfg.alert_classes)
            and m_pct > self.cfg.motion_alert_pct
        )
        fps = 1.0 / max(time.perf_counter() - t0, 1e-6)

        h_w = view.shape[1]
        cv2.rectangle(view, (0, 0), (h_w, 58), (20, 20, 20), -1)
        hud_top = (
            f"Frame {idx} | FPS {fps:4.1f} | Motion {m_pct:4.1f}% | "
            f"Faces {len(self.last_faces)} | Objects {sum(counts.values())}"
        )
        cv2.putText(
            view, hud_top, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
        cv2.putText(
            view,
            "OCR: " + (self.last_text or "-"),
            (8, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
        if alert:
            cv2.putText(
                view,
                "ALERT: PERSON + MOTION",
                (max(10, h_w - 260), 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )

        self.log.append(
            {
                "frame": idx,
                "fps": fps,
                "motion_pct": m_pct,
                "faces": len(self.last_faces),
                "objects": sum(counts.values()),
                "alert": int(alert),
                **{f"cls_{k}": v for k, v in counts.items()},
            }
        )
        return view

    def run(
        self,
        video_path: str,
        out_path: str = "outputs/surveillance_output.mp4",
        max_frames: int = 200,
        sample_every: int = 40,
    ) -> str:
        """Process a video file and write the annotated output video."""
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        writer: Optional[cv2.VideoWriter] = None
        i = 0
        try:
            while i < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                out = self.process(frame, i)
                if writer is None:
                    writer = cv2.VideoWriter(
                        out_path,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (out.shape[1], out.shape[0]),
                    )
                writer.write(out)
                if i % sample_every == 0:
                    self.sample_frames.append(out.copy())
                i += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        return out_path
