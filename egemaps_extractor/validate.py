"""
RAVDESS Acoustic Signal Validation
====================================
Validates arousal accuracy, valence precision, and flag quality
against RAVDESS ground-truth emotion labels.

Usage:
    python validate.py
    python validate.py --jsonl outputs/ravdess_test_egemaps.jsonl
"""

import json
import argparse
from collections import defaultdict
from pathlib import Path


# Ground-truth mappings

EXPECTED_AROUSAL = {
    "angry":   "high",
    "fearful": "high",
    "happy":   "high",
    "surprise":"high",
    "neutral": "medium",
    "disgust": "medium",
    "sad":     "low",
    "calm":    "low",
}

EXPECTED_VALENCE = {
    "happy":   "positive",
    "surprise":"positive",
    "calm":    "positive",
    "neutral": "neutral",
    "sad":     "negative",
    "angry":   "negative",
    "fearful": "negative",
    "disgust": "negative",
}

HIGH_AROUSAL_EMOTIONS = {"angry", "fearful", "happy", "surprise"}
LOW_AROUSAL_EMOTIONS  = {"sad", "calm"}


# Load records 

def load_jsonl(path: str) -> list:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# Validation 1: Arousal accuracy

def validate_arousal(records: list):
    print("\n" + "=" * 60)
    print("  VALIDATION 1 — Arousal Level Accuracy")
    print("=" * 60)

    per = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in records:
        emotion  = r.get("true_emotion", "unknown")
        expected = EXPECTED_AROUSAL.get(emotion, "?")
        got      = r.get("interpretation", {}).get("arousal_level", "?")
        per[emotion]["total"]   += 1
        per[emotion]["correct"] += (expected == got)

    total_c = sum(v["correct"] for v in per.values())
    total_n = sum(v["total"]   for v in per.values())

    print(f"\n  {'Emotion':<12} {'Expected':>10} {'Correct':>8} {'Total':>6} {'Acc%':>7}  Bar")
    print(f"  {'-'*58}")
    for em in sorted(per):
        c   = per[em]["correct"]
        t   = per[em]["total"]
        exp = EXPECTED_AROUSAL.get(em, "?")
        bar = "█" * int(c / t * 12) if t else ""
        print(f"  {em:<12} {exp:>10} {c:>8} {t:>6} {c/t*100:>6.1f}%  {bar}")

    print(f"  {'-'*58}")
    print(f"  {'TOTAL':<12} {'':>10} {total_c:>8} {total_n:>6} {total_c/total_n*100:>6.1f}%")

    # Per-group summary
    high_ems = [em for em in per if EXPECTED_AROUSAL.get(em) == "high"]
    mid_ems  = [em for em in per if EXPECTED_AROUSAL.get(em) == "medium"]
    low_ems  = [em for em in per if EXPECTED_AROUSAL.get(em) == "low"]

    def group_acc(ems):
        c = sum(per[e]["correct"] for e in ems)
        t = sum(per[e]["total"]   for e in ems)
        return (c, t, c/t*100 if t else 0)

    hc, ht, ha = group_acc(high_ems)
    mc, mt, ma = group_acc(mid_ems)
    lc, lt, la = group_acc(low_ems)

    print(f"\n  Group summary:")
    print(f"    HIGH arousal emotions  : {hc}/{ht} = {ha:.1f}%")
    print(f"    MEDIUM arousal emotions: {mc}/{mt} = {ma:.1f}%")
    print(f"    LOW arousal emotions   : {lc}/{lt} = {la:.1f}%")

    return total_c / total_n if total_n else 0


# Validation 2: Valence precision

def validate_valence(records: list):
    print("\n" + "=" * 60)
    print("  VALIDATION 2 — Valence Precision")
    print("=" * 60)
    print("  (Only records where system reported a non-uncertain valence)")

    correct = uncertain = wrong = 0
    per = defaultdict(lambda: {"correct": 0, "wrong": 0, "uncertain": 0})

    for r in records:
        emotion  = r.get("true_emotion", "")
        expected = EXPECTED_VALENCE.get(emotion, "?")
        got      = r.get("interpretation", {}).get("valence_direction", "uncertain")

        if got == "uncertain":
            uncertain += 1
            per[emotion]["uncertain"] += 1
        elif got == expected:
            correct += 1
            per[emotion]["correct"] += 1
        else:
            wrong += 1
            per[emotion]["wrong"] += 1

    total = len(records)
    decided = correct + wrong

    print(f"\n  {'Emotion':<12} {'Expected':>10} {'Correct':>8} {'Wrong':>6} {'Uncertain':>10}")
    print(f"  {'-'*52}")
    for em in sorted(per):
        c = per[em]["correct"]
        w = per[em]["wrong"]
        u = per[em]["uncertain"]
        exp = EXPECTED_VALENCE.get(em, "?")
        print(f"  {em:<12} {exp:>10} {c:>8} {w:>6} {u:>10}")

    print(f"\n  Summary across all {total} samples:")
    print(f"    System gave an answer : {decided}  ({decided/total*100:.1f}%)")
    print(f"    Correct               : {correct}  ({correct/total*100:.1f}% of all samples)")
    print(f"    Wrong                 : {wrong}  ({wrong/total*100:.1f}% of all samples)")
    print(f"    Uncertain (abstained) : {uncertain}  ({uncertain/total*100:.1f}% of all samples)")
    if decided > 0:
        print(f"\n    Precision when decided: {correct/decided*100:.1f}%")
        print(f"    (= % of non-uncertain answers that were correct)")


# Validation 3: Flag quality

def validate_flags(records: list):
    print("\n" + "=" * 60)
    print("  VALIDATION 3 — Flag Quality by Arousal Group")
    print("=" * 60)
    print("  High-arousal emotions should trigger more flags than low-arousal.")

    high_flags = []
    low_flags  = []
    mid_flags  = []
    flag_freq  = defaultdict(int)

    for r in records:
        em    = r.get("true_emotion", "")
        flags = r.get("interpretation", {}).get("flags", [])
        n     = len(flags)
        for f in flags:
            flag_freq[f.split(" — ")[0]] += 1
        if em in HIGH_AROUSAL_EMOTIONS:
            high_flags.append(n)
        elif em in LOW_AROUSAL_EMOTIONS:
            low_flags.append(n)
        else:
            mid_flags.append(n)

    def avg(lst):
        return sum(lst) / len(lst) if lst else 0

    print(f"\n  Avg flags per utterance:")
    print(f"    High arousal (angry/fearful/happy/surprise): {avg(high_flags):.2f}")
    print(f"    Medium arousal (neutral/disgust)            : {avg(mid_flags):.2f}")
    print(f"    Low arousal (sad/calm)                      : {avg(low_flags):.2f}")

    diff = avg(high_flags) - avg(low_flags)
    verdict = "✓ PASS" if diff > 0 else "✗ FAIL"
    print(f"\n    Difference (high − low): {diff:+.2f}  {verdict}")
    print(f"    (Positive = system correctly more active for high arousal)")

    # Top 10 most frequent flags
    print(f"\n  Top 10 most triggered flags across all samples:")
    sorted_flags = sorted(flag_freq.items(), key=lambda x: x[1], reverse=True)[:10]
    for flag, count in sorted_flags:
        bar = "█" * int(count / sorted_flags[0][1] * 20)
        print(f"    {flag:<45} {count:>4}  {bar}")


# Validation 4: Acoustic feature means by emotion

def validate_acoustic_means(records: list):
    print("\n" + "=" * 60)
    print("  VALIDATION 4 — Acoustic Feature Means by Emotion")
    print("=" * 60)
    print("  Verifies that acoustic patterns match emotion circumplex expectations.\n")

    per = defaultdict(lambda: defaultdict(list))
    for r in records:
        em = r.get("true_emotion", "unknown")
        s  = r.get("egemaps_summary", {})
        for feat in ["f0_mean_hz", "loudness_mean", "speaking_rate_syl_per_sec",
                     "pause_ratio", "jitter_mean"]:
            val = s.get(feat)
            if val is not None:
                per[em][feat].append(val)

    def mean(lst):
        return sum(lst) / len(lst) if lst else 0

    print(f"  {'Emotion':<12} {'F0 Hz':>8} {'Loudness':>10} {'Rate syl/s':>11} "
          f"{'Pause%':>8} {'Jitter%':>8}")
    print(f"  {'-'*62}")
    for em in ["angry", "fearful", "happy", "surprise",
               "neutral", "disgust", "sad", "calm"]:
        if em not in per:
            continue
        d = per[em]
        print(f"  {em:<12}"
              f" {mean(d['f0_mean_hz']):>8.1f}"
              f" {mean(d['loudness_mean']):>10.3f}"
              f" {mean(d['speaking_rate_syl_per_sec']):>11.2f}"
              f" {mean(d['pause_ratio'])*100:>7.1f}%"
              f" {mean(d['jitter_mean'])*100:>7.2f}%")

    print(f"\n  Expected pattern (circumplex model):")
    print(f"    angry/fearful/happy/surprise → higher F0, loudness, rate")
    print(f"    sad/calm                     → lower F0, loudness, rate, more pauses")


def main():
    parser = argparse.ArgumentParser(
        description="Validate eGeMAPS acoustic signals against RAVDESS ground truth"
    )
    parser.add_argument(
        "--jsonl", default="outputs/ravdess_test_egemaps.jsonl",
        help="Path to RAVDESS JSONL output from batch_ravdess.py"
    )
    args = parser.parse_args()

    if not Path(args.jsonl).exists():
        print(f"[ERROR] File not found: {args.jsonl}")
        print("  Run first: python batch_ravdess.py --actors 21 22 23 24")
        return

    records = load_jsonl(args.jsonl)
    labeled = [r for r in records if "true_emotion" in r]
    print(f"\n[INFO] Loaded {len(records)} records, {len(labeled)} with ground-truth labels")

    if not labeled:
        print("[ERROR] No labeled records found. Check that batch_ravdess.py ran correctly.")
        return

    validate_arousal(labeled)
    validate_valence(labeled)
    validate_flags(labeled)
    validate_acoustic_means(labeled)

    print("\n" + "=" * 60)
    print("  Validation complete.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()