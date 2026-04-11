"""
eGeMAPS Acoustic Feature Extractor + Interpreter
=================================================
Extracts 88-dim eGeMAPSv02 features from a single audio file using openSMILE,
then generates a human-readable interpretation dict suitable for LLM injection.

Usage (single file):
    from extract_egemaps import extract_and_interpret
    result = extract_and_interpret("path/to/audio.wav", label_id=4)
    print(result)

"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Optional

import opensmile
import librosa

from config import THRESHOLDS, AROUSAL_RULES, VALENCE_RULES, ID_TO_LABEL
from calibrate import load_baseline, compute_relative_thresholds


# openSMILE instance
_smile = opensmile.Smile(
    feature_set=opensmile.FeatureSet.eGeMAPSv02,
    feature_level=opensmile.FeatureLevel.Functionals,  # utterance-level: 1 row
)


# Feature name (eGeMAPSv02 column names → short keys)
# Full list: _smile.feature_names
FEATURE_ALIASES = {
    # Frequency
    "F0semitoneFrom27.5Hz_sma3nz_amean":     "f0_mean_st",
    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm":"f0_stddev_norm",
    "F0semitoneFrom27.5Hz_sma3nz_percentile20.0": "f0_p20",
    "F0semitoneFrom27.5Hz_sma3nz_percentile80.0": "f0_p80",
    "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2":   "f0_range_st",
    "F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope": "f0_rising_slope",
    "F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope":"f0_falling_slope",

    # Jitter
    "jitterLocal_sma3nz_amean":              "jitter_mean",

    # Shimmer
    "shimmerLocaldB_sma3nz_amean":           "shimmer_mean_db",

    # Loudness
    "Loudness_sma3_amean":                   "loudness_mean",
    "Loudness_sma3_stddevNorm":              "loudness_stddev_norm",
    "Loudness_sma3_percentile20.0":          "loudness_p20",
    "Loudness_sma3_percentile80.0":          "loudness_p80",
    "Loudness_sma3_pctlrange0-2":            "loudness_range",
    "Loudness_sma3_meanRisingSlope":         "loudness_rising_slope",
    "Loudness_sma3_meanFallingSlope":        "loudness_falling_slope",

    # Spectral
    "alphaRatioV_sma3nz_amean":              "alpha_ratio",
    "hammarbergIndexV_sma3nz_amean":         "hammarberg_index",
    "slopeV500-1500_sma3nz_amean":           "spectral_slope_500_1500",
    "slopeV1500-4500_sma3nz_amean":          "spectral_slope_1500_4500",

    # MFCC
    "mfcc1V_sma3nz_amean":                   "mfcc1",
    "mfcc2V_sma3nz_amean":                   "mfcc2",
    "mfcc3V_sma3nz_amean":                   "mfcc3",
    "mfcc4V_sma3nz_amean":                   "mfcc4",

    # Temporal / voicing
    "VoicedSegmentsPerSec":                  "voiced_seg_rate",
    "MeanVoicedSegmentLengthSec":            "mean_voiced_seg_len",
    "StddevVoicedSegmentLengthSec":          "stddev_voiced_seg_len",
    "MeanUnvoicedSegmentLength":             "mean_unvoiced_seg_len",
    "StddevUnvoicedSegmentLength":           "stddev_unvoiced_seg_len",
}


def extract_raw(wav_path: str) -> dict:
    """
    Run openSMILE eGeMAPSv02 on a WAV file.

    Automatically resamples to 16 kHz before processing — openSMILE eGeMAPSv02
    expects 16 kHz input. RAVDESS files are 22050 Hz and produce loudness=0
    without this resampling step.

    Returns
    -------
    dict : all 88 feature values, keys = full eGeMAPSv02 column names.
    """
    import tempfile, soundfile as sf, os as _os

    # Load and force-resample to 16 kHz (RAVDESS is 22050 Hz)
    y, _ = librosa.load(wav_path, sr=16000, mono=True)

    # Write a 16 kHz temp WAV for openSMILE
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    sf.write(tmp_path, y, 16000)

    try:
        df = _smile.process_file(tmp_path)
    finally:
        _os.unlink(tmp_path)   # always clean up

    return df.iloc[0].to_dict()


def _semitone_to_hz(st: float) -> float:
    """Convert semitones from 27.5 Hz to Hz."""
    return 27.5 * (2 ** (st / 12.0))


def _get_speaking_rate(wav_path: str) -> float:
    """
    Approximate speaking rate in syllables/sec using librosa energy envelope.
    Not in eGeMAPS directly — estimated from voiced segment density.
    Falls back to VoicedSegmentsPerSec if available.
    """
    y, sr = librosa.load(wav_path, sr=16000)
    duration = len(y) / sr
    if duration < 0.1:
        return 0.0
    # Rough syllable count from energy peaks
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=160)[0]
    peaks = np.where((rms[1:-1] > rms[:-2]) & (rms[1:-1] > rms[2:]) &
                     (rms[1:-1] > rms.mean() * 0.6))[0]
    return len(peaks) / duration


def _get_pause_ratio(wav_path: str) -> float:
    """Fraction of frames below voiced energy threshold."""
    y, sr = librosa.load(wav_path, sr=16000)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=160)[0]
    threshold = rms.max() * 0.05
    return float(np.mean(rms < threshold))


def _get_f0_trend(wav_path: str) -> tuple[float, str]:
    """
    Compute F0 linear slope (Hz/s) over the utterance.
    Returns (slope_hz_per_sec, label) where label is 'rising'/'falling'/'flat'.
    """
    y, sr = librosa.load(wav_path, sr=16000)
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=50, fmax=500,
        frame_length=1024, hop_length=160,
        sr=sr
    )
    voiced_f0 = f0[voiced_flag] if voiced_flag is not None else f0[~np.isnan(f0)]
    voiced_f0 = voiced_f0[~np.isnan(voiced_f0)]

    if len(voiced_f0) < 4:
        return 0.0, "flat"

    t = np.linspace(0, len(voiced_f0) / (sr / 160), len(voiced_f0))
    slope = float(np.polyfit(t, voiced_f0, 1)[0])

    thr = THRESHOLDS["f0_trend_slope"]
    if slope > thr["rising"]:
        label = "rising"
    elif slope < thr["falling"]:
        label = "falling"
    else:
        label = "flat"
    return slope, label


def _f0_hz_from_raw(raw: dict) -> float:
    """Convert eGeMAPS semitone F0 to Hz."""
    st = raw.get("F0semitoneFrom27.5Hz_sma3nz_amean", 0.0)
    return _semitone_to_hz(st) if st > 0 else 0.0


def build_feature_summary(raw: dict, wav_path: str) -> dict:
    """
    Build a clean, aliased feature dict with supplementary derived features.
    Returns a flat dict with human-friendly keys + values.
    """
    summary = {}

    for full_key, short_key in FEATURE_ALIASES.items():
        summary[short_key] = float(raw.get(full_key, 0.0))

    # Loudness override
    # openSMILE loudness returns 0 on some builds/sample rates.
    # Fall back to librosa RMS energy (perceptually equivalent at utterance level).
    if summary.get("loudness_mean", 0.0) == 0.0:
        y_ld, _ = librosa.load(wav_path, sr=16000, mono=True)
        rms = float(np.sqrt(np.mean(y_ld ** 2)))
        # Scale RMS to approximate openSMILE sone range (typical 0.1–0.8)
        loudness_approx = round(min(rms * 8.0, 1.0), 4)
        summary["loudness_mean"]          = loudness_approx
        summary["loudness_range"]         = round(float(np.percentile(
            librosa.feature.rms(y=y_ld, frame_length=512, hop_length=160)[0], 80
        ) - np.percentile(
            librosa.feature.rms(y=y_ld, frame_length=512, hop_length=160)[0], 20
        ) * 8.0), 4)
        summary["loudness_rising_slope"]  = 0.0
        summary["loudness_falling_slope"] = 0.0

    # Convert F0 from semitones to Hz for readability
    summary["f0_mean_hz"]  = round(_f0_hz_from_raw(raw), 1)
    summary["f0_range_hz"] = round(
        _semitone_to_hz(raw.get("F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2", 0.0)), 1
    )

    # Derived features from librosa
    summary["speaking_rate_syl_per_sec"] = round(_get_speaking_rate(wav_path), 2)
    summary["pause_ratio"]               = round(_get_pause_ratio(wav_path), 3)
    slope, trend                         = _get_f0_trend(wav_path)
    summary["f0_slope_hz_per_sec"]       = round(slope, 2)
    summary["f0_trend"]                  = trend

    return summary


def interpret_features(summary: dict, baseline: Optional[dict] = None) -> dict:
    """
    Convert numeric features into human-readable interpretation strings.

    Uses adaptive thresholds for loudness and pause_ratio so the module
    works correctly on both acted corpora (RAVDESS) and natural recordings.
    Fixed thresholds from config.py are used for F0, jitter, shimmer and
    spectral features which are more stable across recording conditions.

    Parameters
    ----------
    summary  : feature dict from build_feature_summary()
    baseline : pre-loaded baseline dict, or None to load the default.
               Pass the result of load_baseline(name=...) to select a
               specific named baseline.

    Returns a dict with keys:
        flags (list of detected acoustic events), natural_language
    """
    if baseline is None:
        baseline = load_baseline()
    T = compute_relative_thresholds(baseline)
    flags = []

    # Arousal and valence scores have been removed.
    # The system now outputs only concrete, verifiable acoustic observations
    # (flags + raw measurements) without attempting to infer emotional state.
    # The LLM receives the evidence and reasons about emotional context itself.

    _loud_quiet = T["loudness_mean"]["quiet"]
    _loud_loud  = T["loudness_mean"]["loud"]

    rate  = summary.get("speaking_rate_syl_per_sec", 4.0)
    pause = summary.get("pause_ratio", 0.0)
    _pause_hesitant = 0.55 if rate < 3.0 else (0.45 if rate < 4.5 else 0.35)

    # F0 / Pitch
    f0_hz = summary.get("f0_mean_hz", 0)
    if f0_hz > T["f0_mean"]["high"]:
        flags.append("pitch_elevated")
    elif 0 < f0_hz < T["f0_mean"]["low"]:
        flags.append("pitch_suppressed")

    f0_range = summary.get("f0_range_hz", 0)
    if f0_range > T["f0_range"]["wide"]:
        flags.append("intonation_expressive")
    elif f0_range < T["f0_range"]["narrow"]:
        flags.append("intonation_flat")

    f0_trend = summary.get("f0_trend", "flat")
    if f0_trend == "rising":
        flags.append("f0_trend_rising")
    elif f0_trend == "falling":
        flags.append("f0_trend_falling")

    # Loudness (adaptive thresholds)
    loudness = summary.get("loudness_mean", 0)
    if loudness > _loud_loud:
        flags.append("loudness_high")
    elif loudness < _loud_quiet:
        flags.append("loudness_low")

    # Jitter 
    jitter = summary.get("jitter_mean", 0) * 100  # convert to %
    if jitter > T["jitter"]["elevated"]:
        flags.append("jitter_elevated — possible emotional tension or voice tremor")

    # Shimmer 
    shimmer = summary.get("shimmer_mean_db", 0)
    if shimmer > T["shimmer"]["elevated"]:
        flags.append("shimmer_elevated — voice strain detected")

    # Alpha Ratio 
    alpha = summary.get("alpha_ratio", 0)
    if alpha < T["alpha_ratio"]["pressed"]:
        flags.append("voice_pressed — high spectral tilt, tense voice quality")
    elif alpha > T["alpha_ratio"]["breathy"]:
        flags.append("voice_breathy — relaxed or fatigued voice quality")

    # Hammarberg Index
    hamm = summary.get("hammarberg_index", 0)
    if hamm > T["hammarberg"]["high"]:
        flags.append("hammarberg_high — sharp spectral peak, vocal tension")
    elif hamm < T["hammarberg"]["low"]:
        flags.append("hammarberg_low — soft voice, low energy")

    # Speaking rate
    rate = summary.get("speaking_rate_syl_per_sec", 0)
    if rate > T["speaking_rate"]["fast"]:
        flags.append("speaking_rate_fast — possibly excited or anxious")
    elif rate < T["speaking_rate"]["slow"] and rate > 0:
        flags.append("speaking_rate_slow — possibly sad, tired, or deliberate")

    # Pause ratio (adaptive threshold) 
    if pause > _pause_hesitant:
        flags.append("pause_ratio_high — frequent pauses, possible hesitation or distress")
    elif pause < T["pause_ratio"]["fluent"]:
        flags.append("pause_ratio_low — fluent continuous speech")

    # Voiced segment rate
    vsr = summary.get("voiced_seg_rate", 0)
    if vsr < T["voiced_seg_rate"]["fragmented"] and vsr > 0:
        flags.append("voice_fragmented — broken speech segments, possible distress")

    # Natural language summary for LLM
    nl_parts = []

    # Pitch
    if "pitch_elevated" in flags:
        nl_parts.append(f"pitch is elevated ({f0_hz:.0f} Hz)")
    elif "pitch_suppressed" in flags:
        nl_parts.append(f"pitch is suppressed ({f0_hz:.0f} Hz, monotone)")

    if f0_trend == "rising":
        nl_parts.append("pitch is rising throughout the utterance")
    elif f0_trend == "falling":
        nl_parts.append("pitch is falling throughout the utterance")

    # Loudness
    if "loudness_high" in flags:
        nl_parts.append("voice is loud")
    elif "loudness_low" in flags:
        nl_parts.append("voice is quiet and low-energy")

    # Voice quality
    voice_quality_flags = [f for f in flags if any(
        k in f for k in ["jitter", "shimmer", "pressed", "breathy", "hammarberg"]
    )]
    if voice_quality_flags:
        nl_parts.append("; ".join(voice_quality_flags[:2]))

    # Rate and pauses
    if "speaking_rate_fast" in " ".join(flags):
        nl_parts.append(f"speaking quickly ({rate:.1f} syl/s)")
    elif "speaking_rate_slow" in " ".join(flags):
        nl_parts.append(f"speaking slowly ({rate:.1f} syl/s)")

    if "pause_ratio_high" in " ".join(flags):
        nl_parts.append(f"frequent pauses ({pause*100:.0f}% of utterance silent)")

    if not nl_parts:
        nl_parts.append("no strong acoustic deviations detected")

    natural_language = f"Acoustic observations: {', '.join(nl_parts)}."

    return {
        "flags":            flags,
        "natural_language": natural_language,
    }


def extract_and_interpret(
    wav_path: str,
    label_id: Optional[int] = None,
    sample_id: Optional[str] = None,
    baseline: Optional[dict] = None,
    baseline_name: Optional[str] = None,
) -> dict:
    """
    Full pipeline: WAV → eGeMAPS raw → feature summary → interpretation → JSON.

    Parameters
    ----------
    wav_path      : path to .wav file
    label_id      : ground-truth emotion label (0–7), optional
    sample_id     : utterance identifier string, optional
    baseline      : pre-loaded baseline dict (highest priority)
    baseline_name : name of a saved baseline to load, e.g. "speaker_A"
                    (ignored when `baseline` is provided directly)

    Returns

    """
    if baseline is None:
        baseline = load_baseline(baseline_name)
    raw     = extract_raw(wav_path)
    summary = build_feature_summary(raw, wav_path)
    interp  = interpret_features(summary, baseline=baseline)

    result = {
        "sample_id":      sample_id or Path(wav_path).stem,
        "wav_path":       str(wav_path),
        "baseline_used":  baseline.get("_baseline_name", baseline_name or "default"),
    }

    if label_id is not None:
        result["true_emotion"] = ID_TO_LABEL.get(label_id, str(label_id))
        result["true_label_id"] = label_id

    result["egemaps_summary"] = {k: round(v, 4) if isinstance(v, float) else v
                                  for k, v in summary.items()}
    result["egemaps_raw_88d"] = {k: round(float(v), 6) for k, v in raw.items()}
    result["interpretation"]  = interp

    return result


# Quick test 
if __name__ == "__main__":
    import argparse as _ap
    _parser = _ap.ArgumentParser(
        description="Extract and interpret eGeMAPS features from a WAV file."
    )
    _parser.add_argument("wav", help="Path to .wav file")
    _parser.add_argument("label_id", nargs="?", type=int, default=None,
                         help="Ground-truth emotion label ID (optional)")
    _parser.add_argument("--baseline", metavar="NAME",
                         help="Named baseline to use, e.g. 'speaker_A'. "
                              "Omit to use the default baseline.json (or population defaults).")
    _args = _parser.parse_args()

    out  = extract_and_interpret(_args.wav, label_id=_args.label_id,
                                 baseline_name=_args.baseline)

    print("\n" + "="*60)
    print("SAMPLE   :", out["sample_id"])
    print("BASELINE :", out["baseline_used"])
    if "true_emotion" in out:
        print("TRUE EMOTION:", out["true_emotion"])
    print("\n── Interpretation ──")
    interp = out["interpretation"]
    print("Flags   :", interp["flags"])
    print("\nNatural language:")
    print(" ", interp["natural_language"])
    print("\n── Key features ──")
    s = out["egemaps_summary"]
    print(f"  F0 mean      : {s['f0_mean_hz']} Hz")
    print(f"  F0 range     : {s['f0_range_hz']} Hz  (trend: {s['f0_trend']})")
    print(f"  Loudness     : {s['loudness_mean']:.3f}")
    print(f"  Jitter       : {s['jitter_mean']*100:.2f} %")
    print(f"  Speaking rate: {s['speaking_rate_syl_per_sec']} syl/s")
    print(f"  Pause ratio  : {s['pause_ratio']*100:.1f} %")
    print("="*60)
    print("\nFull JSON:")
    print(json.dumps({k: v for k, v in out.items() if k != "egemaps_raw_88d"},
                     indent=2, ensure_ascii=False))
