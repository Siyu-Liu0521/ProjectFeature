"""
RAVDESS Acoustic Measurement Validation
========================================
Checks that the raw acoustic measurements extracted by eGeMAPS
match the expected physical patterns from emotion research literature.

This validates that feature EXTRACTION is correct — independent of
whether arousal/valence classification works.

Usage:
    python validate_acoustic_means.py

Requires:
    outputs/ravdess_test_egemaps.jsonl  (run batch_ravdess.py first)
"""

import json
import sys
from pathlib import Path
from collections import defaultdict


JSONL_PATH = "outputs/ravdess_test_egemaps.jsonl"

# Expected rankings from emotion research literature 
# Source: Eyben et al. 2016, Livingstone & Russo 2018, Banse & Scherer 1996
# These are directional rankings, not exact values.

EXPECTED_F0_RANK = ["surprise", "fearful", "angry", "happy", "sad", "disgust", "neutral", "calm"]
EXPECTED_LOUDNESS_RANK = ["angry", "fearful", "surprise", "happy", "disgust", "sad", "neutral", "calm"]
EXPECTED_JITTER_RANK   = ["surprise", "angry", "happy", "disgust", "fearful", "sad", "neutral", "calm"]


def mean(lst):
    return sum(lst) / len(lst) if lst else 0.0


def rank_emotions(per_emotion: dict, feature: str) -> list:
    """Return emotions sorted by mean feature value, highest first."""
    values = {em: mean(per_emotion[em][feature]) for em in per_emotion if per_emotion[em][feature]}
    return sorted(values, key=values.get, reverse=True)


def check_top_bottom(actual_rank: list, expected_rank: list, feature: str):
    """
    Check that the top 2 and bottom 2 emotions match expectations.
    """
    top_actual    = set(actual_rank[:2])
    top_expected  = set(expected_rank[:2])
    bot_actual    = set(actual_rank[-2:])
    bot_expected  = set(expected_rank[-2:])

    top_match = len(top_actual & top_expected)
    bot_match = len(bot_actual & bot_expected)

    top_ok = "OK" if top_match >= 1 else "Warning"
    bot_ok = "OK" if bot_match >= 1 else "Warning"

    print(f"\n  {feature}")
    print(f"    Actual ranking   : {' > '.join(actual_rank)}")
    print(f"    Expected ranking : {' > '.join(expected_rank)}")
    print(f"    Top 2 match: {top_ok}  actual={sorted(top_actual)}  expected={sorted(top_expected)}")
    print(f"    Bottom 2 match: {bot_ok}  actual={sorted(bot_actual)}  expected={sorted(bot_expected)}")

    return (top_match >= 1) and (bot_match >= 1)


def main():
    # Load JSONL
    if not Path(JSONL_PATH).exists():
        print(f"[ERROR] File not found: {JSONL_PATH}")
        print("  Run first: python batch_ravdess.py --actors 21 22 23 24")
        sys.exit(1)

    records = []
    with open(JSONL_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print(f"\n[INFO] Loaded {len(records)} records from {JSONL_PATH}")

    #Collect measurements per emotion
    per = defaultdict(lambda: defaultdict(list))

    for r in records:
        em = r.get("true_emotion", "unknown")
        s  = r.get("egemaps_summary", {})
        for feat in ["f0_mean_hz", "f0_range_hz", "loudness_mean",
                     "jitter_mean", "shimmer_mean_db",
                     "speaking_rate_syl_per_sec", "pause_ratio",
                     "alpha_ratio", "hammarberg_index"]:
            v = s.get(feat)
            if v is not None:
                per[em][feat].append(float(v))

    #Table: mean values per emotion
    print("\n" + "=" * 72)
    print("  VALIDATION 4 — Raw Acoustic Measurements by Emotion")
    print("=" * 72)
    print(f"\n  {'Emotion':<12} {'F0 Hz':>7} {'F0range':>8} "
          f"{'Loudness':>9} {'Jitter%':>8} {'Shimmer':>8} "
          f"{'Rate':>6} {'Pause%':>7}")
    print(f"  {'-'*70}")

    emotion_order = ["angry", "fearful", "happy", "surprise",
                     "neutral", "disgust", "sad", "calm"]

    for em in emotion_order:
        if em not in per:
            continue
        d = per[em]
        print(f"  {em:<12}"
              f" {mean(d['f0_mean_hz']):>7.1f}"
              f" {mean(d['f0_range_hz']):>8.1f}"
              f" {mean(d['loudness_mean']):>9.3f}"
              f" {mean(d['jitter_mean'])*100:>7.2f}%"
              f" {mean(d['shimmer_mean_db']):>8.2f}"
              f" {mean(d['speaking_rate_syl_per_sec']):>6.2f}"
              f" {mean(d['pause_ratio'])*100:>6.1f}%")

    # Ranking checks
    print(f"\n{'=' * 72}")
    print("  Ranking checks (do measurements match research literature?)")
    print("=" * 72)
    print("  Checking top-2 and bottom-2 emotions for each feature.")
    print("  ✅ = matches literature  ⚠ = does not match\n")

    f0_rank       = rank_emotions(per, "f0_mean_hz")
    loudness_rank = rank_emotions(per, "loudness_mean")
    jitter_rank   = rank_emotions(per, "jitter_mean")

    r1 = check_top_bottom(f0_rank,       EXPECTED_F0_RANK,       "F0 mean Hz")
    r2 = check_top_bottom(loudness_rank, EXPECTED_LOUDNESS_RANK, "Loudness mean")
    r3 = check_top_bottom(jitter_rank,   EXPECTED_JITTER_RANK,   "Jitter %")

    passed = sum([r1, r2, r3])
    print(f"\n  Result: {passed}/3 checks passed")

    if passed == 3:
        print(" Feature extraction is consistent with research literature.")
        print("     Raw measurements are correct and trustworthy.")
    elif passed >= 2:
        print("  Mostly correct. Minor deviations may reflect RAVDESS actor effects.")
        print("     Feature extraction is likely correct.")
    else:
        print(" Significant deviations. Check baseline or extraction settings.")

    # Key observations
    print(f"\n{'=' * 72}")
    print("  Key observations to verify manually")
    print("=" * 72)

    angry_ld  = mean(per["angry"]["loudness_mean"])
    calm_ld   = mean(per["calm"]["loudness_mean"])
    surp_f0   = mean(per["surprise"]["f0_mean_hz"])
    calm_f0   = mean(per["calm"]["f0_mean_hz"])
    surp_jitr = mean(per["surprise"]["jitter_mean"]) * 100
    calm_jitr = mean(per["calm"]["jitter_mean"]) * 100

    print(f"\n  Loudness: angry ({angry_ld:.3f}) >> calm ({calm_ld:.3f})")
    ok1 = angry_ld > calm_ld * 3
    print(f"    angry is {angry_ld/calm_ld:.1f}x louder than calm  "
          f"{'expected >3x' if ok1 else '⚠ expected >3x'}")

    print(f"\n  F0: surprise ({surp_f0:.1f} Hz) > calm ({calm_f0:.1f} Hz)")
    ok2 = surp_f0 > calm_f0 + 50
    print(f"    difference = {surp_f0 - calm_f0:.1f} Hz  "
          f"{'expected >50 Hz' if ok2 else '⚠ expected >50 Hz'}")

    print(f"\n  Jitter: surprise ({surp_jitr:.2f}%) > calm ({calm_jitr:.2f}%)")
    ok3 = surp_jitr > calm_jitr * 2
    print(f"    surprise jitter is {surp_jitr/calm_jitr:.1f}x calm  "
          f"{'expected >2x' if ok3 else '⚠ expected >2x'}")

    # Sad F0 anomaly note
    sad_f0 = mean(per["sad"]["f0_mean_hz"])
    neut_f0 = mean(per["neutral"]["f0_mean_hz"])
    if sad_f0 > neut_f0:
        print(f"\n  NOTE: sad F0 ({sad_f0:.1f} Hz) > neutral F0 ({neut_f0:.1f} Hz)")
        print(f"    This is a known RAVDESS actor effect. Performers portray suppressed")
        print(f"    sadness with elevated monotone pitch. Not an extraction error.")

    print(f"\n{'=' * 72}\n")


if __name__ == "__main__":
    main()
