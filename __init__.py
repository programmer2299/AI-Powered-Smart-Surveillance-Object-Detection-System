"""AI-Powered Smart Surveillance and Object Detection System."""

from .pipeline import SmartSurveillance, SurveillanceConfig
from .vision_ops import (
    adjust_gamma,
    compute_dense_optical_flow,
    compute_sparse_optical_flow,
    detect_faces_roi,
    enhance_clahe_lab,
    kmeans_segment_cv,
    ocr_text,
    resize_aspect,
)
from .dashboard import generate_dashboard

__all__ = [
    "SmartSurveillance",
    "SurveillanceConfig",
    "adjust_gamma",
    "compute_dense_optical_flow",
    "compute_sparse_optical_flow",
    "detect_faces_roi",
    "enhance_clahe_lab",
    "generate_dashboard",
    "kmeans_segment_cv",
    "ocr_text",
    "resize_aspect",
]
