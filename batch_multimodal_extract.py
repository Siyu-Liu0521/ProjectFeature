"""
Batch multimodal feature processing:
- Video (mp4): py-feat → landmarks JSON
- Audio (wav): egemaps_extractor.extract_egemaps_fast.extract_and_interpret → JSON
- PPG (csv): PPGfeature.extract_ppg_features.run_ppg_extraction → CSV

  python batch_multimodal_extract.py \\
    --mp4_dir ./data/videos \\
    --wav_dir ./data/audio \\
    --ppg_dir ./data/ppg \\
    --out_dir ./multimodal_out
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Set

import numpy as np
import torch

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
_VIDEO_EXTS_SORTED = sorted(VIDEO_EXTENSIONS)

# Landmark JSON
_RAW = Path(__file__).resolve().parent / "raw_feature"
if str(_RAW) not in sys.path:
    sys.path.insert(0, str(_RAW))
from pyfeat_landmark import load_pyfeat_detector
from extract_landmarks_video import extract_landmarks_from_video

# eGeMAPS: import config and calibrate
_EGEM = Path(__file__).resolve().parent / "egemaps_extractor"
if str(_EGEM) not in sys.path:
    sys.path.insert(0, str(_EGEM))
from extract_egemaps_fast import extract_and_interpret
from calibrate import load_baseline

from PPGfeature.extract_ppg_features import run_ppg_extraction  


def _find_video(mp4_dir: Path, stem: str) -> Optional[Path]:
    for ext in _VIDEO_EXTS_SORTED:
        p = mp4_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def _discover_stems_from_dir(d: Path, suffixes: Set[str]) -> Set[str]:
    out: Set[str] = set()
    for p in d.iterdir():
        if p.is_file() and p.suffix.lower() in suffixes:
            out.add(p.stem)
    return out


def _pick_primary_stems(
    mp4_dir: Optional[Path],
    wav_dir: Optional[Path],
    ppg_dir: Optional[Path],
    primary: str,
) -> Set[str]:
    if primary == "mp4" and mp4_dir:
        return _discover_stems_from_dir(mp4_dir, VIDEO_EXTENSIONS)
    if primary == "wav" and wav_dir:
        return _discover_stems_from_dir(wav_dir, {".wav"})
    if primary == "ppg" and ppg_dir:
        return _discover_stems_from_dir(ppg_dir, {".csv"})
    # auto
    if mp4_dir:
        return _discover_stems_from_dir(mp4_dir, VIDEO_EXTENSIONS)
    if wav_dir:
        return _discover_stems_from_dir(wav_dir, {".wav"})
    if ppg_dir:
        return _discover_stems_from_dir(ppg_dir, {".csv"})
    return set()


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    return obj


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch align mp4 + wav + PPG → CSV/JSON")
    ap.add_argument("--mp4_dir", type=str, default="", help="Video directory")
    ap.add_argument("--wav_dir", type=str, default="", help="WAV directory (same stem as video)")
    ap.add_argument("--ppg_dir", type=str, default="", help="PPG CSV directory (same stem as video)")
    ap.add_argument(
        "--out_dir",
        type=str,
        default="",
        help="Output directory for manifest (default: emotionsys root)",
    )
    ap.add_argument(
        "--primary",
        choices=("auto", "mp4", "wav", "ppg"),
        default="auto",
        help="Which folder's file stems to use as processing list",
    )
    ap.add_argument(
        "--require-all",
        action="store_true",
        help="Only keep stems that exist in all specified directories (unspecified directories don't constrain)",
    )
    ap.add_argument("--segment_sec", type=float, default=10.0, help="Duration per segment in seconds (default 10)")
    ap.add_argument("--candidate_step", type=int, default=5, help="Frame candidate interval within segment (default 5)")
    ap.add_argument("--device", type=str, default="", help="Inference device: auto-select cuda:0/cpu if empty")
    ap.add_argument("--ppg_force_fs", type=int, default=None)
    ap.add_argument("--ppg_warmup_sec", type=float, default=0.0)
    ap.add_argument(
        "--baseline",
        metavar="NAME",
        default=None,
        help="Use the same named baseline for all WAVs, e.g., --baseline speaker_A. "
             "Corresponds to egemaps_extractor/baseline_speaker_A.json. "
             "Defaults to baseline.json or demographic defaults when omitted.",
    )
    ap.add_argument(
        "--baseline-map",
        metavar="JSON_FILE",
        default=None,
        help="JSON file specifying different baselines per stem, format: {\"P1\": \"baseline_P1\", \"P2\": \"baseline_P2\"}. "
             "Takes precedence over --baseline.",
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    mp4_dir = Path(args.mp4_dir) if args.mp4_dir else None
    wav_dir = Path(args.wav_dir) if args.wav_dir else None
    ppg_dir = Path(args.ppg_dir) if args.ppg_dir else None

    def resolve(p: Optional[Path]) -> Optional[Path]:
        if p is None:
            return None
        return p if p.is_absolute() else root / p

    mp4_dir = resolve(mp4_dir)
    wav_dir = resolve(wav_dir)
    ppg_dir = resolve(ppg_dir)
    out_dir = resolve(Path(args.out_dir)) if args.out_dir else root

    # Fixed modality output directories
    landmarks_out_dir = root / "landmarks_out"
    ppg_out_dir = root / "ppg_out"
    audio_featureout_dir = root / "audio_featureout"
    for _d in (landmarks_out_dir, ppg_out_dir, audio_featureout_dir):
        _d.mkdir(parents=True, exist_ok=True)

    if not any(x is not None and x.is_dir() for x in (mp4_dir, wav_dir, ppg_dir)):
        print("At least one existing directory must be specified: --mp4_dir / --wav_dir / --ppg_dir")
        return 1

    stems = _pick_primary_stems(mp4_dir, wav_dir, ppg_dir, args.primary)
    if not stems:
        print("No matching files found in primary directory.")
        return 1

    # Cache video paths found during require_all filtering to avoid re-scanning in main loop
    _cached_video_paths: Dict[str, Optional[Path]] = {}
    if args.require_all:
        filtered: Set[str] = set()
        for s in stems:
            vp = _find_video(mp4_dir, s) if mp4_dir else None
            if mp4_dir:
                _cached_video_paths[s] = vp
            if mp4_dir and vp is None:
                continue
            if wav_dir and not (wav_dir / f"{s}.wav").is_file():
                continue
            if ppg_dir and not (ppg_dir / f"{s}.csv").is_file():
                continue
            filtered.add(s)
        stems = filtered

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "batch_manifest.jsonl"

    # stem → loaded baseline dict (deduped to avoid re-reading the same file)
    baseline_map: Dict[str, Any] = {}
    if args.baseline_map:
        bmap_path = Path(args.baseline_map)
        if not bmap_path.is_file():
            print(f"[WARN] --baseline-map file not found: {bmap_path}, will use --baseline or default.")
        else:
            with open(bmap_path, encoding="utf-8") as _f:
                stem_to_name: Dict[str, str] = json.load(_f)
            print(f"[INFO] Loading baseline-map: {bmap_path}, {len(stem_to_name)} mappings.")
            name_cache = {name: load_baseline(name) for name in set(stem_to_name.values())}
            baseline_map = {s: name_cache[n] for s, n in stem_to_name.items()}

    _global_baseline = load_baseline(args.baseline) if args.baseline else load_baseline()

    device = args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load py-feat Detector only if video processing is needed
    feat_detector = None
    if mp4_dir is not None:
        print(f"Loading py-feat Detector (device={device})...")
        feat_detector = load_pyfeat_detector(device)

    with open(manifest_path, "w", encoding="utf-8") as mf:
        for stem in sorted(stems):
            rec: Dict[str, Any] = {"stem": stem, "modalities": {}}

            # Video → landmarks_out/{stem}_landmarks.json
            if mp4_dir is None:
                rec["modalities"]["video"] = {"skipped": True, "reason": "mp4_dir_not_set"}
            else:
                vpath = _cached_video_paths.get(stem) if stem in _cached_video_paths else _find_video(mp4_dir, stem)
                if vpath is None:
                    rec["modalities"]["video"] = {"skipped": True, "reason": "missing_mp4"}
                else:
                    vjson = landmarks_out_dir / f"{stem}_landmarks.json"
                    try:
                        result = extract_landmarks_from_video(
                            vpath,
                            feat_detector,
                            device,
                            segment_sec=args.segment_sec,
                            candidate_step=args.candidate_step,
                        )
                        vjson.write_text(
                            json.dumps(result, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        rec["modalities"]["video"] = {
                            "ok": result.get("ok", False),
                            "json": str(vjson.resolve()),
                            "n_segments": result.get("n_segments"),
                            "fps": result.get("fps"),
                            "duration_sec": result.get("duration_sec"),
                        }
                    except Exception as e:
                        rec["modalities"]["video"] = {"ok": False, "error": str(e)}

            # WAV / eGeMAPS → audio_featureout/
            if wav_dir is None:
                rec["modalities"]["audio_egemaps"] = {
                    "skipped": True,
                    "reason": "wav_dir_not_set",
                }
            else:
                wpath = wav_dir / f"{stem}.wav"
                if not wpath.is_file():
                    rec["modalities"]["audio_egemaps"] = {
                        "skipped": True,
                        "reason": "missing_wav",
                    }
                else:
                    try:
                        _bl = baseline_map.get(stem, _global_baseline)
                        eg = extract_and_interpret(str(wpath), sample_id=stem, baseline=_bl)
                        eg_path = audio_featureout_dir / f"{stem}_egemaps.json"
                        with open(eg_path, "w", encoding="utf-8") as jf:
                            json.dump(_json_safe(eg), jf, ensure_ascii=False, indent=2)
                        rec["modalities"]["audio_egemaps"] = {
                            "ok": True,
                            "json": str(eg_path.resolve()),
                        }
                    except Exception as e:
                        rec["modalities"]["audio_egemaps"] = {
                            "ok": False,
                            "error": str(e),
                        }

            # PPG → ppg_out/<stem>/
            if ppg_dir is None:
                rec["modalities"]["ppg"] = {"skipped": True, "reason": "ppg_dir_not_set"}
            else:
                ppath = ppg_dir / f"{stem}.csv"
                if not ppath.is_file():
                    rec["modalities"]["ppg"] = {
                        "skipped": True,
                        "reason": "missing_ppg_csv",
                    }
                else:
                    try:
                        ppg_stem_dir = ppg_out_dir / stem
                        ppg_stem_dir.mkdir(parents=True, exist_ok=True)
                        pr = run_ppg_extraction(
                            ppath,
                            ppg_stem_dir,
                            force_fs=args.ppg_force_fs,
                            warmup_sec=args.ppg_warmup_sec,
                        )
                        rec["modalities"]["ppg"] = {"ok": True, "summary": pr}
                    except Exception as e:
                        rec["modalities"]["ppg"] = {"ok": False, "error": str(e)}

            mf.write(json.dumps(_json_safe(rec), ensure_ascii=False) + "\n")
            print(
                f"[OK] {stem}  "
                f"facial→landmarks_out/  ppg→ppg_out/{stem}/  audio→audio_featureout/"
            )

    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
