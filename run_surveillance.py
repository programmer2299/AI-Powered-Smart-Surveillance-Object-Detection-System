"""CLI entry point for the AI-Powered Smart Surveillance System."""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import pandas as pd

from surveillance import SmartSurveillance, SurveillanceConfig, generate_dashboard


def make_synthetic_video(
    path: str = "assets/synthetic_surveillance.mp4",
    n_frames: int = 120,
    w: int = 640,
    h: int = 360,
    fps: int = 25,
) -> str:
    """Create a synthetic demo video with moving objects and a static sign board."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_frames):
        frame = np.full((h, w, 3), 85, np.uint8)
        cv2.rectangle(frame, (0, 240), (w, h), (55, 55, 55), -1)
        cv2.rectangle(frame, (20, 20), (275, 82), (255, 255, 255), -1)
        cv2.putText(
            frame, "SPEED LIMIT 40", (30, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2
        )
        x = int(20 + i * 4) % (w - 120)
        cv2.rectangle(frame, (x, 265), (x + 110, 325), (0, 0, 200), -1)
        cv2.circle(frame, (w - 60 - (i * 2 % 480), 150), 24, (0, 200, 0), -1)
        vw.write(frame)
    vw.release()
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the AI-Powered Smart Surveillance pipeline on a video."
    )
    parser.add_argument("--video", type=str, default=None, help="Path to input video.")
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/surveillance_output.mp4",
        help="Path to annotated output video.",
    )
    parser.add_argument(
        "--dashboard",
        type=str,
        default="outputs/dashboard.png",
        help="Path to save the analytics dashboard image.",
    )
    parser.add_argument("--weights", type=str, default="yolo11n.pt", help="YOLO weights.")
    parser.add_argument("--width", type=int, default=640, help="Processing frame width.")
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO confidence.")
    parser.add_argument("--max-frames", type=int, default=200, help="Max frames.")
    parser.add_argument(
        "--no-yolo", action="store_true", help="Disable YOLO (MOG2 + Haar + OCR only)."
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate and run on a synthetic demo video.",
    )
    args = parser.parse_args()

    video_path = args.video
    if args.synthetic or not video_path:
        video_path = make_synthetic_video()

    cfg = SurveillanceConfig(
        yolo_weights=args.weights,
        width=args.width,
        conf=args.conf,
        enable_yolo=not args.no_yolo,
    )
    system = SmartSurveillance(cfg)
    out_video = system.run(video_path, out_path=args.output, max_frames=args.max_frames)

    df = pd.DataFrame(system.log).fillna(0)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/detection_log.csv", index=False)
    dash_path = generate_dashboard(df, system, out_path=args.dashboard)
    print(
        f"Processed {len(df)} frames -> video: {out_video}, dashboard: {dash_path}"
    )


if __name__ == "__main__":
    main()
