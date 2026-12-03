"""Analytics dashboard generation for Smart Surveillance."""

from __future__ import annotations

from collections import Counter
import os
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import pandas as pd


def generate_dashboard(
    df: pd.DataFrame,
    system,
    out_path: str = "outputs/dashboard.png",
    show_plot: bool = False,
) -> str:
    """Render and save the 3x3 surveillance analytics dashboard."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cls_cols = [c for c in df.columns if c.startswith("cls_")]
    totals = (
        df[cls_cols].sum().sort_values(ascending=False)
        if cls_cols
        else pd.Series(dtype=float)
    )
    id_counts = Counter(system.unique_ids.values())

    fig = plt.figure(figsize=(16, 11), facecolor="#0f172a")
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.25)
    fig.suptitle(
        "AI-Powered Smart Surveillance - Analytics Dashboard",
        fontsize=18,
        fontweight="bold",
        color="#f8fafc",
    )

    def _style_ax(ax, title: str):
        ax.set_facecolor("#1e293b")
        ax.set_title(title, color="#f1f5f9", fontsize=11, fontweight="bold", pad=8)
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")

    # Row 1: Sample processed frames
    for i in range(3):
        ax = fig.add_subplot(gs[0, i])
        if i < len(system.sample_frames):
            ax.imshow(cv2.cvtColor(system.sample_frames[i], cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"Processed Sample #{i + 1}",
                color="#f1f5f9",
                fontsize=11,
                fontweight="bold",
            )
        else:
            ax.set_facecolor("#1e293b")
            ax.text(0.5, 0.5, "No sample", ha="center", va="center", color="#94a3b8")
        ax.axis("off")

    # Row 2, Col 0: Objects over time
    ax = fig.add_subplot(gs[1, 0])
    _style_ax(ax, "Objects Detected per Frame")
    if not df.empty:
        ax.plot(df["frame"], df["objects"], color="#38bdf8", linewidth=2)
    ax.set_xlabel("Frame", color="#cbd5e1")
    ax.set_ylabel("Count", color="#cbd5e1")

    # Row 2, Col 1: Motion %
    ax = fig.add_subplot(gs[1, 1])
    _style_ax(ax, "Motion Activity (% Foreground)")
    if not df.empty:
        ax.fill_between(df["frame"], df["motion_pct"], color="#fb923c", alpha=0.55)
        ax.plot(df["frame"], df["motion_pct"], color="#f97316", linewidth=1.5)
    ax.set_xlabel("Frame", color="#cbd5e1")
    ax.set_ylabel("Motion %", color="#cbd5e1")

    # Row 2, Col 2: Class distribution
    ax = fig.add_subplot(gs[1, 2])
    _style_ax(ax, "Total Detections by Class")
    if len(totals) and totals.sum() > 0:
        ax.bar(
            [c.replace("cls_", "") for c in totals.index],
            totals.values,
            color="#34d399",
        )
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    else:
        ax.text(0.5, 0.5, "No YOLO detections", ha="center", va="center", color="#94a3b8")

    # Row 3, Col 0: Unique tracked objects
    ax = fig.add_subplot(gs[2, 0])
    ax.set_facecolor("#1e293b")
    ax.set_title(
        "Unique Tracked Objects", color="#f1f5f9", fontsize=11, fontweight="bold"
    )
    if id_counts:
        ax.pie(
            id_counts.values(),
            labels=id_counts.keys(),
            autopct="%1.0f%%",
            textprops={"color": "#f1f5f9", "fontsize": 9},
        )
    else:
        ax.text(0.5, 0.5, "No active tracks", ha="center", va="center", color="#94a3b8")
        ax.axis("off")

    # Row 3, Col 1: FPS
    ax = fig.add_subplot(gs[2, 1])
    avg_fps = df["fps"].mean() if not df.empty else 0.0
    _style_ax(ax, f"Processing Speed (Avg {avg_fps:.1f} FPS)")
    if not df.empty:
        ax.plot(df["frame"], df["fps"], color="#f43f5e", linewidth=1.8)
    ax.set_xlabel("Frame", color="#cbd5e1")
    ax.set_ylabel("FPS", color="#cbd5e1")

    # Row 3, Col 2: Summary card
    ax = fig.add_subplot(gs[2, 2])
    ax.set_facecolor("#1e293b")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Pipeline Summary", color="#f1f5f9", fontsize=11, fontweight="bold")
    frames_n = len(df)
    faces_n = int((df["faces"] > 0).sum()) if not df.empty else 0
    alerts_n = int(df["alert"].sum()) if not df.empty else 0
    avg_motion = df["motion_pct"].mean() if not df.empty else 0.0
    summary = (
        f"Frames Processed : {frames_n}\n"
        f"Unique Tracked   : {len(system.unique_ids)}\n"
        f"Frames w/ Faces  : {faces_n}\n"
        f"Alert Frames     : {alerts_n}\n"
        f"Avg Motion       : {avg_motion:.2f}%\n"
        f"OCR Hits         : {len(system.ocr_log)}\n"
        f"Device           : {system.device.upper()}"
    )
    ax.text(
        0.08,
        0.82,
        summary,
        va="top",
        family="monospace",
        fontsize=11,
        color="#e2e8f0",
        transform=ax.transAxes,
    )

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show_plot:
        plt.show()
    plt.close(fig)
    return out_path
