"""
Extract video landmarks: select sharpest frame every 10s, extract 68-point coords with py-feat, output JSON.

Run from project root:
  python -m raw_feature.extract_landmarks_video --video_path ./data/P1.mp4 --out_path ./output/P1_landmarks.json

  # Batch
  python -m raw_feature.extract_landmarks_video --video_dir ./data/videos --out_dir ./output/landmarks

Optional args:
  --segment_sec     Duration per segment in seconds (default 10)
  --candidate_step  Sample every N frames within segment (default 5)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

try:
    from .csv_paths import project_root as _project_root
    from .pyfeat_au import (
        landmarks_flat_to_xy68,
        load_pyfeat_detector,
        run_pyfeat_face_features,
    )
except ImportError:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from raw_feature.csv_paths import project_root as _project_root
    from raw_feature.pyfeat_au import (
        landmarks_flat_to_xy68,
        load_pyfeat_detector,
        run_pyfeat_face_features,
    )

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}


def _sharpness(frame_rgb: np.ndarray) -> float:
    """Laplacian variance: higher = sharper. Used to select best frame in segment."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _load_video(video_path: Path):
    """Return (frames_rgb_list, fps)."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, float(fps)


def _run_pyfeat_on_frame(
    detector: Any,
    frame_rgb: np.ndarray,
    device: str,
) -> Optional[List[List[int]]]:
    """Run py-feat on frame, return 68-point [[x, y], ...] int coords; None on failure."""
    out = run_pyfeat_face_features(detector, frame_rgb, device, landmarks=True)
    if not out.landmarks:
        return None
    xy68 = landmarks_flat_to_xy68(out.landmarks)
    if xy68 is None:
        return None
    # All zeros = no face detected
    if np.all(xy68 == 0):
        return None
    return [[int(round(x)), int(round(y))] for x, y in xy68.tolist()]


def extract_landmarks_from_video(
    video_path: Path,
    detector: Any,
    device: str,
    segment_sec: float = 10.0,
    candidate_step: int = 5,
) -> Dict[str, Any]:
    """Segment video by segment_sec, select sharpest frame with face in each segment
    (sample every candidate_step frames), extract 68-point landmarks.
    Return JSON-serializable dict."""
    frames, fps = _load_video(video_path)
    if not frames:
        return {"ok": False, "error": "no_frames", "video": video_path.name}

    total_frames = len(frames)
    duration_sec = total_frames / fps
    frames_per_seg = max(1, int(round(fps * segment_sec)))
    segment_starts = list(range(0, total_frames, frames_per_seg))

    result_frames: List[Dict[str, Any]] = []

    for seg_idx, seg_start in enumerate(segment_starts):
        seg_end = min(seg_start + frames_per_seg, total_frames)
        candidates = list(range(seg_start, seg_end, candidate_step))
        if not candidates:
            candidates = [seg_start]

        # Sort by sharpness first, process clearest frames (minimize py-feat calls)
        candidates_sorted = sorted(
            candidates, key=lambda i: _sharpness(frames[i]), reverse=True
        )

        best_landmarks: Optional[List[List[int]]] = None
        best_frame_idx: int = candidates[0]
        best_sharpness: float = 0.0

        for frame_idx in candidates_sorted:
            sharp = _sharpness(frames[frame_idx])
            lm = _run_pyfeat_on_frame(detector, frames[frame_idx], device)
            if lm is not None:
                best_landmarks = lm
                best_frame_idx = frame_idx
                best_sharpness = sharp
                break  # Found sharpest frame with face

        t = round(best_frame_idx / fps, 2)
        if best_landmarks is None:
            result_frames.append({
                "segment": seg_idx,
                "t": t,
                "frame_idx": best_frame_idx,
                "face_detected": False,
            })
            print(f"  seg {seg_idx} ({t}s): no face")
        else:
            result_frames.append({
                "segment": seg_idx,
                "t": t,
                "frame_idx": best_frame_idx,
                "face_detected": True,
                "sharpness": round(best_sharpness, 2),
                "landmarks": best_landmarks,
            })
            print(f"  seg {seg_idx} ({t}s): OK  sharpness={best_sharpness:.1f}")

    return {
        "ok": True,
        "video": video_path.name,
        "duration_sec": round(duration_sec, 2),
        "fps": round(fps, 3),
        "total_frames": total_frames,
        "segment_sec": segment_sec,
        "n_segments": len(result_frames),
        "landmark_n_points": 68,
        "landmark_format": "[[x, y], ...]  pixel coords in original frame",
        "frames": result_frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract video landmarks → JSON (select sharpest frame every N sec with py-feat)"
    )
    parser.add_argument("--video_path", type=str, default="", help="Single video path")
    parser.add_argument("--video_dir", type=str, default="", help="Batch: video directory")
    parser.add_argument("--out_path", type=str, default="", help="Single video output JSON path")
    parser.add_argument("--out_dir", type=str, default="", help="Batch output directory")
    parser.add_argument("--segment_sec", type=float, default=10.0, help="Segment duration in seconds (default 10)")
    parser.add_argument("--candidate_step", type=int, default=5, help="Sample every N frames (default 5)")
    parser.add_argument(
        "--device", type=str, default="",
        help="Inference device: auto-select cuda:0 (if available) or cpu if empty"
    )
    args = parser.parse_args()

    if args.device:
        device = args.device
    else:
        import torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")
    detector = load_pyfeat_detector(device)
    if detector is None:
        raise SystemExit(1)

    root = _project_root()

    if args.video_dir:
        video_dir = Path(args.video_dir)
        if not video_dir.is_absolute():
            video_dir = root / video_dir
        out_dir = Path(args.out_dir) if args.out_dir else video_dir / "landmarks_json"
        if not out_dir.is_absolute():
            out_dir = root / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        video_paths = sorted(
            p for p in video_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not video_paths:
            print(f"No video files found in {video_dir}.", file=sys.stderr)
            raise SystemExit(2)

        for vp in video_paths:
            print(f"\nProcessing: {vp.name}")
            result = extract_landmarks_from_video(
                vp, detector, device,
                segment_sec=args.segment_sec,
                candidate_step=args.candidate_step,
            )
            out_json = out_dir / f"{vp.stem}_landmarks.json"
            out_json.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"  → {out_json}  ({result.get('n_segments', '?')} segments)")

    elif args.video_path:
        vp = Path(args.video_path)
        if not vp.is_absolute():
            vp = root / vp
        if args.out_path:
            out_json = Path(args.out_path)
            if not out_json.is_absolute():
                out_json = root / out_json
        else:
            out_json = vp.with_name(vp.stem + "_landmarks.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing: {vp.name}")
        result = extract_landmarks_from_video(
            vp, detector, device,
            segment_sec=args.segment_sec,
            candidate_step=args.candidate_step,
        )
        out_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n→ {out_json}  ({result.get('n_segments', '?')} segments)")

    else:
        print("Specify --video_path or --video_dir", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
