"""
eGeMAPS Extractor — Configuration
"""

import os

# Test actors (21–24) — same split as SER/FER experiments
TEST_ACTORS = [21, 22, 23, 24]

# Output — stored inside this module's own folder
OUTPUT_DIR  = os.path.join(MODULE_DIR, "outputs")
BATCH_JSONL = os.path.join(OUTPUT_DIR, "ravdess_test_egemaps.jsonl")

# ── Label map (must match SER label_map.json) ──────────────────────────────
ID_TO_LABEL = {
    0: "neutral",
    1: "calm",
    2: "happy",
    3: "sad",
    4: "angry",
    5: "fearful",
    6: "disgust",
    7: "surprise",
}

# ── Interpretation thresholds ──────────────────────────────────────────────
# Derived from RAVDESS population statistics (approximate).
# Adjust after computing your own dataset mean/std if needed.

THRESHOLDS = {

    # F0 (fundamental frequency / pitch) in Hz
    "f0_mean": {
        "low":    130,   # below → monotone / suppressed affect
        "high":   220,   # above → excited / distressed
    },
    "f0_range": {
        "narrow":  40,   # below → flat intonation
        "wide":   120,   # above → high expressivity
    },
    "f0_trend_slope": {
        "falling": -1.5, # Hz/s → sadness / resignation
        "rising":   1.5, # Hz/s → question / anxiety / anger escalation
    },

    # Loudness (openSMILE sone-scale)
    "loudness_mean": {
        "quiet":  0.20,  # below → low energy / sad / tired
        "loud":   0.55,  # above → angry / excited
    },

    # Jitter (cycle-to-cycle F0 variation) — % local jitter
    "jitter": {
        "normal": 1.0,   # below → healthy voice
        "elevated": 2.5, # above → emotional tension, possibly crying
    },

    # Shimmer (cycle-to-cycle amplitude variation) — % local shimmer
    "shimmer": {
        "normal":   4.0,
        "elevated": 9.0, # above → voice strain / high arousal
    },

    # HNR — harmonics-to-noise ratio (dB)  [not direct eGeMAPS but derivable]
    # Using Alpha Ratio as proxy (available in eGeMAPS)
    "alpha_ratio": {
        "pressed":  -8.0,  # very negative → tense / pressed voice
        "breathy":   2.0,  # positive → breathy / relaxed / sad
    },

    # Hammarberg Index (spectral peak difference between 0–2kHz and 2–5kHz)
    "hammarberg": {
        "low":  20.0,   # below → soft / breathy
        "high": 38.0,   # above → sharp / tense
    },

    # Speaking rate (syllables per second, approximated from voiced frame rate)
    "speaking_rate": {
        "slow":  3.0,   # below → sad / tired / careful
        "fast":  5.5,   # above → excited / anxious / angry
    },

    # Pause ratio (unvoiced frames / total frames)
    "pause_ratio": {
        "fluent":   0.15,  # below → confident / excited
        "hesitant": 0.30,  # above → uncertain / anxious / sad
    },

    # Voiced segment rate (number of voiced segments per second)
    "voiced_seg_rate": {
        "fragmented": 2.0,  # below → broken speech / distressed
    },
}


AROUSAL_RULES = {
    # (condition_key, direction, threshold) → arousal contribution score
    # score > 0 = high arousal,  score < 0 = low arousal
    "loudness_mean_high":  +2,
    "loudness_mean_quiet": -2,
    "f0_mean_high":        +1,
    "f0_mean_low":         -1,
    "f0_range_wide":       +1,
    "f0_range_narrow":     -1,
    "speaking_rate_fast":  +2,
    "speaking_rate_slow":  -1,
    "jitter_elevated":     +1,
    "shimmer_elevated":    +1,
    "pause_ratio_hesitant":-1,
}

VALENCE_RULES = {
    # score > 0 = positive valence,  score < 0 = negative
    "f0_trend_rising":     0,   # ambiguous
    "f0_trend_falling":    -1,
    "loudness_mean_quiet": -1,
    "pause_ratio_hesitant":-1,
    "jitter_elevated":     -1,
    "shimmer_elevated":    -1,
    "alpha_ratio_breathy":  0,  # can be positive (relaxed) or negative (sad)
    "hammarberg_high":     -1,  # tension
}
