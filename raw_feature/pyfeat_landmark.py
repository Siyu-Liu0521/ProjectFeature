"""
Landmarks: py-feat based, decoupled from EmoNet.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, List, NamedTuple, Optional

import cv2
import numpy as np
import torch

try:
    from feat import Detector as FeatDetector

    PYFEAT_AVAILABLE = True
    _PYFEAT_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as e:
    FeatDetector = None  # type: ignore[misc, assignment]
    PYFEAT_AVAILABLE = False
    _PYFEAT_IMPORT_ERROR = e

try:
    from feat.utils import openface_2d_landmark_columns as _feat_lm_cols
except ImportError:
    _feat_lm_cols = None

# Consistent with feat.utils.openface_2d_landmark_columns: 68 x-coords, then 68 y-coords
PYFEAT_LANDMARK_COLUMNS: List[str] = (
    _feat_lm_cols
    if _feat_lm_cols is not None
    else [f"x_{i}" for i in range(68)] + [f"y_{i}" for i in range(68)]
)


def is_pyfeat_available() -> bool:
    return PYFEAT_AVAILABLE


def pyfeat_import_error() -> Optional[ImportError]:
    return _PYFEAT_IMPORT_ERROR


def load_pyfeat_detector(device: str = "cuda") -> Any:
    """Load py-feat Detector. Return None if not installed."""
    if not PYFEAT_AVAILABLE:
        print("py-feat not available in this Python environment. Install with: pip install py-feat")
        if _PYFEAT_IMPORT_ERROR is not None:
            print(f"  Import error: {_PYFEAT_IMPORT_ERROR}")
        import sys

        print(f"  Current Python: {sys.executable}")
        return None
    feat_device = (
        "cuda" if device.startswith("cuda") else ("mps" if device == "mps" else "cpu")
    )
    print("Loading py-feat Detector (first run may download models)...")
    return FeatDetector(device=feat_device)


def _pyfeat_detect_row(
    detector: Any, face_crop_rgb: np.ndarray, device: str = "cuda"
) -> Any:
    """Run py-feat on face crop, return first row of DataFrame/Fex (Series), or None on failure."""
    if detector is None:
        return None
    try:
        if hasattr(detector, "detect") and callable(getattr(detector, "detect", None)):
            x = (
                torch.from_numpy(face_crop_rgb)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
                .to(device)
                / 255.0
            )
            out = detector.detect(x, data_type="tensor", progress_bar=False)
        else:
            fd, path = tempfile.mkstemp(suffix=".png")
            try:
                os.close(fd)
                cv2.imwrite(path, cv2.cvtColor(face_crop_rgb, cv2.COLOR_RGB2BGR))
                out = detector.detect_image([path])
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
        if out is None or len(out) == 0:
            return None
        return out.iloc[0]
    except Exception as e:
        print(f"py-feat detection warning: {e}")
        return None


def _cell_float(val: Any) -> float:
    if val is not None and hasattr(val, "item"):
        val = val.item()
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    return float(val)


def parse_landmarks_from_row(row: Any) -> Dict[str, float]:
    """Return OpenFace 68×2 flat dict. Coords relative to input image (crop coords for single face)."""
    if row is None:
        return {}
    lm: Dict[str, float] = {}
    for col in PYFEAT_LANDMARK_COLUMNS:
        if col in row.index:
            lm[col] = _cell_float(row[col])
        else:
            lm[col] = 0.0
    return lm


def landmarks_flat_to_xy68(flat: Dict[str, float]) -> Optional[np.ndarray]:
    """Return (68, 2) float32 array. None if any coords missing."""
    xs = [flat.get(f"x_{i}") for i in range(68)]
    ys = [flat.get(f"y_{i}") for i in range(68)]
    if any(v is None for v in xs + ys):
        return None
    arr = np.zeros((68, 2), dtype=np.float32)
    arr[:, 0] = xs
    arr[:, 1] = ys
    return arr


def run_pyfeat_landmarks(
    detector: Any,
    face_crop_rgb: np.ndarray,
    device: str = "cuda",
) -> Dict[str, float]:
    """Run py-feat on face crop (RGB, HWC, 0–255), return 68-point landmarks dict."""
    row = _pyfeat_detect_row(detector, face_crop_rgb, device)
    if row is None:
        return {c: 0.0 for c in PYFEAT_LANDMARK_COLUMNS}
    return parse_landmarks_from_row(row)
