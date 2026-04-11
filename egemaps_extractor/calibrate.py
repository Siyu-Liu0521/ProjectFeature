"""
Speaker Baseline Calibration
=============================
Record or provide a neutral speech sample to establish a personal acoustic
baseline. All eGeMAPS thresholds in interpret_features() are then computed
RELATIVE to this baseline, making the system robust to different microphones,
recording environments, and speaker voice characteristics.

Usage — from command line:
    # Calibrate from a WAV file (recommended: 10–30s of neutral speech)
    python calibrate.py --wav path/to/neutral_speech.wav

    # Calibrate from multiple WAV files (averaged)
    python calibrate.py --wav file1.wav file2.wav file3.wav

    # Check existing baseline
    python calibrate.py --show

    # Reset baseline (fall back to population defaults)
    python calibrate.py --reset

Output:
    Saves baseline.json in the same directory as this script.
    extract_egemaps.py automatically loads it if present.

What to record for calibration:
    - 15–30 seconds of neutral, calm speech
    - Read a paragraph aloud at normal pace
    - Same device/microphone you will use for real sessions
    - Quiet room preferred but not required
"""

import os
import json
import argparse
import numpy as np
from pathlib import Path
from typing import Optional

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR    = Path(__file__).parent
BASELINE_FILE = SCRIPT_DIR / "baseline.json"
BASELINE_DIR  = SCRIPT_DIR  # baselines live alongside this script


def _baseline_path(name: Optional[str] = None) -> Path:
    """
    Resolve the path for a named (or default) baseline file.

    Rules:
      name=None              → baseline.json  (legacy default)
      name="speaker_A"       → baseline_speaker_A.json
      name="baseline_1.json" → baseline_1.json  (in BASELINE_DIR)
      name="/abs/path.json"  → treated as a literal absolute path
    """
    if name is None:
        return BASELINE_FILE
    p = Path(name)
    if p.is_absolute():
        return p
    if p.suffix == ".json":
        return BASELINE_DIR / p.name   # filename only, always in BASELINE_DIR
    return BASELINE_DIR / f"baseline_{name}.json"

# ── Fixed universal baseline ───────────────────────────────────────────────
# Derived from published norms:
#   - RAVDESS neutral utterances (Livingstone & Russo 2018)
#   - Montreal Cognitive Assessment speech corpus (natural read speech)
#   - Kay Pentax CSL clinical voice norms
#   - Patel et al. 2018 average English speaking rate (4.0–4.5 syl/s)
#
# These values represent a gender-neutral adult speaker of English at normal
# conversational distance from a standard microphone.  They are intentionally
# conservative so that clear emotional deviations (loud/fast/tense) trigger
# reliably across speakers without requiring personal calibration.
#
# Key design decisions:
#   speaking_rate 4.0 syl/s → fast threshold = 5.6, slow = 2.8
#     (captures genuinely fast speech without false positives from
#      the eGeMAPS VoicedSegmentsPerSec × 1.4 proxy estimator)
#   loudness_mean 0.22 → loud = 0.352, quiet = 0.121
#     (covers typical 16kHz laptop/headset microphone range)
#   jitter 1.0 % → elevated = 3.0 %
#     (clinical threshold for voice pathology is ~1.04%;
#      we use 3× baseline so only clear emotional tension triggers)
#   pause_ratio 0.20 → hesitant = 0.44
#     (natural English speech pause ratio is 0.15–0.25;
#      flag only when clearly above normal)

POPULATION_DEFAULTS = {
    # Pitch — gender-neutral average English speaker
    "f0_mean_hz":               175.0,   # midpoint male(120) / female(230)
    "f0_range_hz":              50.0,    # typical neutral intonation range

    # Energy — calibrated for 16kHz laptop/headset microphone
    "loudness_mean":            0.22,

    # Voice quality — clinical / Kay Pentax norms
    "jitter_mean_pct":          1.0,     # % local jitter, normal < 1.04 %
    "shimmer_mean_db":          3.0,     # dB shimmer, normal < 3.81 dB

    # Temporal — Patel et al. 2018, English conversational speech
    "speaking_rate_syl_per_sec":4.0,    # natural English: 3.5–5.0 syl/s
    "pause_ratio":              0.20,    # 15–25 % silence is normal fluency

    # Spectral — averaged across RAVDESS neutral male + female
    "alpha_ratio":              -5.0,
    "hammarberg_index":         25.0,
    "voiced_seg_rate":          3.0,

    "source":  "fixed_universal",
    "n_files": 0,
}


def load_baseline(name: Optional[str] = None) -> dict:
    """
    Load a named (or default) baseline file.

    Parameters
    ----------
    name : str or None
        - None          → baseline.json (legacy default)
        - "speaker_A"  → baseline_speaker_A.json
        - "/abs/path"  → literal file path

    Falls back to POPULATION_DEFAULTS when the file is not found.
    """
    path = _baseline_path(name)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("_baseline_name", name or "default")
        return data
    if name is not None:
        print(f"[WARN] Baseline '{name}' not found at {path}. "
              "Falling back to population defaults.")
    return POPULATION_DEFAULTS.copy()


def save_baseline(baseline: dict, name: Optional[str] = None):
    path = _baseline_path(name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2, ensure_ascii=False)
    print(f"[OK] Baseline saved to {path}")


def list_baselines() -> list[Path]:
    """Return all baseline_*.json files (plus baseline.json) in BASELINE_DIR."""
    files = sorted(BASELINE_DIR.glob("baseline*.json"))
    return files


def extract_baseline_features(wav_paths: list) -> dict:
    """
    Extract acoustic features from one or more neutral WAV files and average them.
    Returns a baseline dict in the same format as POPULATION_DEFAULTS.
    """
    # Import here to avoid circular dependency
    import librosa
    from extract_egemaps import _smile, build_feature_summary
    import soundfile as sf, tempfile

    all_features = []

    for wav_path in wav_paths:
        print(f"  Processing: {wav_path}")
        try:
            # Resample to 16kHz for openSMILE
            y, _ = librosa.load(wav_path, sr=16000, mono=True)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            sf.write(tmp_path, y, 16000)

            try:
                df  = _smile.process_file(tmp_path)
                raw = df.iloc[0].to_dict()
            finally:
                os.unlink(tmp_path)

            summary = build_feature_summary(raw, wav_path)

            # Loudness fallback (same as extract_egemaps.py)
            if summary.get("loudness_mean", 0.0) == 0.0:
                rms = float(np.sqrt(np.mean(y ** 2)))
                summary["loudness_mean"] = min(rms * 8.0, 1.0)

            all_features.append(summary)
            print(f"    F0={summary['f0_mean_hz']:.1f}Hz  "
                  f"loudness={summary['loudness_mean']:.3f}  "
                  f"pause={summary['pause_ratio']*100:.0f}%")

        except Exception as e:
            print(f"  [WARN] Failed to process {wav_path}: {e}")

    if not all_features:
        print("[ERROR] No files could be processed.")
        return None

    # Average across files
    keys = [
        "f0_mean_hz", "f0_range_hz", "loudness_mean",
        "jitter_mean", "shimmer_mean_db", "speaking_rate_syl_per_sec",
        "pause_ratio", "alpha_ratio", "hammarberg_index", "voiced_seg_rate",
    ]
    baseline = {}
    for k in keys:
        vals = [f.get(k, 0) for f in all_features if f.get(k) is not None]
        baseline[k] = round(float(np.mean(vals)), 4) if vals else 0.0

    # Rename jitter key for consistency
    baseline["jitter_mean_pct"] = round(baseline.pop("jitter_mean", 0) * 100, 4)

    baseline["source"]  = "calibrated"
    baseline["n_files"] = len(all_features)
    baseline["wav_files"] = [str(p) for p in wav_paths]

    return baseline


def compute_relative_thresholds(baseline: dict) -> dict:
    """
    Compute relative thresholds from baseline.

    Each threshold is expressed as a multiplier of the baseline value:
      - "loud" = baseline_loudness × 1.6  (60% above baseline → high arousal)
      - "quiet" = baseline_loudness × 0.6 (40% below baseline → low energy)
      etc.

    These replace the fixed values in config.py THRESHOLDS when a baseline exists.
    """
    b = baseline

    return {
        "f0_mean": {
            "low":  b["f0_mean_hz"] * 0.80,   # 20% below baseline → suppressed
            "high": b["f0_mean_hz"] * 1.20,   # 20% above baseline → elevated
        },
        "f0_range": {
            "narrow": b["f0_range_hz"] * 0.60,
            "wide":   b["f0_range_hz"] * 1.60,
        },
        "f0_trend_slope": {
            "falling": -1.5,   # absolute Hz/s — not speaker-dependent
            "rising":   1.5,
        },
        "loudness_mean": {
            "quiet": b["loudness_mean"] * 0.55,
            "loud":  b["loudness_mean"] * 1.60,
        },
        "jitter": {
            "normal":   b["jitter_mean_pct"] * 1.5,
            "elevated": b["jitter_mean_pct"] * 3.0,
        },
        "shimmer": {
            "normal":   b["shimmer_mean_db"] * 1.5,
            "elevated": b["shimmer_mean_db"] * 2.8,
        },
        "alpha_ratio": {
            "pressed": b["alpha_ratio"] - 5.0,   # 5 dB more negative → pressed
            "breathy": b["alpha_ratio"] + 5.0,   # 5 dB more positive → breathy
        },
        "hammarberg": {
            "low":  b["hammarberg_index"] * 0.65,
            "high": b["hammarberg_index"] * 1.40,
        },
        "speaking_rate": {
            "slow": b["speaking_rate_syl_per_sec"] * 0.70,
            "fast": b["speaking_rate_syl_per_sec"] * 1.40,
        },
        "pause_ratio": {
            "fluent":   b["pause_ratio"] * 0.60,
            "hesitant": b["pause_ratio"] * 2.20,
        },
        "voiced_seg_rate": {
            "fragmented": b["voiced_seg_rate"] * 0.45,
        },
    }


def show_baseline(name: Optional[str] = None):
    """Print a named (or default) baseline to stdout."""
    b = load_baseline(name)
    label = name or "default"
    print(f"\n── Baseline: {label} ──────────────────────────────────")
    print(f"Source   : {b.get('source', 'unknown')}")
    print(f"Files    : {b.get('n_files', 0)}")
    print()
    for k, v in b.items():
        if k not in ("source", "n_files", "wav_files", "_baseline_name"):
            print(f"  {k:<35} {v}")

    if b.get("source") in ("fixed_universal", "population_defaults"):
        print("\n[NOTE] Using population defaults. Run with --wav to calibrate "
              "for your voice and microphone.")
    else:
        print(f"\n[OK] Personalised baseline active.")
        thresholds = compute_relative_thresholds(b)
        print("\n── Relative thresholds that will be used ─────────────")
        for feature, vals in thresholds.items():
            print(f"  {feature}: {vals}")


# ── Entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calibrate eGeMAPS thresholds to your voice and microphone."
    )
    parser.add_argument("--wav", nargs="+", metavar="FILE",
                        help="One or more neutral speech WAV files for calibration")
    parser.add_argument("--name", metavar="NAME",
                        help="Baseline name (saves as baseline_<NAME>.json). "
                             "Omit for the default baseline.json.")
    parser.add_argument("--show",  action="store_true",
                        help="Show a baseline and its computed thresholds")
    parser.add_argument("--list",  action="store_true",
                        help="List all available baseline files")
    parser.add_argument("--reset", action="store_true",
                        help="Delete a baseline file (use --name to select which one)")
    args = parser.parse_args()

    if args.list:
        files = list_baselines()
        if not files:
            print("[INFO] No baseline files found in", BASELINE_DIR)
        else:
            print("\n── Available baselines ────────────────────────────")
            for f in files:
                stem = f.stem  # e.g. "baseline_speaker_A"
                name_part = stem[len("baseline_"):] if stem.startswith("baseline_") else stem
                tag = "(default)" if f.name == "baseline.json" else f"--name {name_part}"
                print(f"  {f.name:<40}  {tag}")

    elif args.reset:
        path = _baseline_path(args.name)
        if path.exists():
            path.unlink()
            label = args.name or "default"
            print(f"[OK] Baseline '{label}' deleted ({path}). "
                  "Population defaults will be used.")
        else:
            print(f"[INFO] No baseline file found at {path}.")

    elif args.show or (not args.wav):
        show_baseline(args.name)

    else:
        print(f"\nCalibrating from {len(args.wav)} file(s)...")
        baseline = extract_baseline_features([Path(p) for p in args.wav])
        if baseline:
            save_baseline(baseline, args.name)
            show_baseline(args.name)
            print("\n[DONE] Calibration complete. "
                  "Use --baseline", args.name or "(default)",
                  "in extract_egemaps.py.")
