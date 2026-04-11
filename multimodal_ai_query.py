"""
Multimodal AI query: send 3 features + text to LLM, process CSV row by row.

Input sources (aligned by stem):
  - landmarks_out/{stem}_landmarks.json   → facial landmarks (sharpest frame per segment)
  - audio_featureout/{stem}_egemaps.json  → eGeMAPS audio features
  - ppg_out/{stem}/{stem}_ppg_summary.csv → PPG heart rate/HRV summary
  - Column in --text_csv                   → user text

Usage example:

  set OPENAI_API_KEY=sk-...
  python multimodal_ai_query.py \\
    --text_csv ./data/transcripts.csv \\
    --stem_col stem \\
    --text_col transcript \\
    --out_dir ./ai_results_out

Optional:
  --landmarks_dir  Default: ./landmarks_out
  --audio_dir      Default: ./audio_featureout
  --ppg_dir        Default: ./ppg_out
  --model          Default: gpt-4o-mini
  --skip_existing  Skip stems with existing output
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional

# ─────────────────────────────────────────────────────────────
# System prompt 
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
Use this exact system prompt text: You are a helpful, natural, and emotionally attuned assistant.
Reply to the user's message in a way that first briefly acknowledges the user's likely emotional state, then provides practical and useful help.
If affect context is provided, use it to guide how you acknowledge the feeling, how intense your wording should be, and what kind of help should come next.
Guidelines:
Keep the emotional acknowledgement short, natural, and proportionate to the user's likely state.
After that, move clearly into helpful next steps, guidance, or an answer to the user's request.
Do not over-dramatize, over-comfort, or sound scripted.
Focus on being useful and direct.
Additional context may be provided to help understand the user's state.
Important constraints:
Do not explicitly mention hidden metadata such as valence, arousal, or emotion labels.
Do not invent facts or physiological data.
If the reply includes any reference to input data, features, or analysis, it is invalid.
Do not say phrases like "based on the provided data" or similar.
Do not describe how you reached the conclusion.
Do not mention valence, arousal, emotion labels, or any technical terms.
Output requirements:
Write exactly one natural assistant reply, not an analysis.
Do not include explanations of reasoning.
"""
# ─────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent


def call_openai_chat(
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    timeout_sec: int = 180,
) -> dict:
    import ssl
    import urllib.request
    url = "https://api.openai.com/v1/chat/completions"
    body = json.dumps({"model": model, "messages": messages}).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout_sec, context=ctx) as resp:
        return json.loads(resp.read().decode("utf-8"))


def assistant_text_from_response(resp: dict) -> str:
    try:
        return str(resp["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError):
        return ""


# ──────────────────────────────────────────────────────────────
# Feature loading
# ──────────────────────────────────────────────────────────────

def _load_json(path: Path) -> Optional[dict]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _load_ppg_summary(ppg_dir: Path, stem: str) -> Optional[dict]:
    summary_csv = ppg_dir / f"ppg_{stem}" / f"ppg_{stem}_ppg_summary.csv"
    if not summary_csv.is_file():
        return None
    with open(summary_csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    r = rows[0]
    # Keep only core HRV metrics, round to 1 decimal
    keep = (
        "final_hr_inst_bpm", "final_hr_mean_bpm", "final_rmssd_ms", "final_sdnn_ms",
        "median_hr_mean_bpm", "median_rmssd_ms", "median_sdnn_ms",
    )
    return {k: round(float(r[k]), 1) for k in keep if k in r}


# ──────────────────────────────────────────────────────────────
# Prompt building
# ──────────────────────────────────────────────────────────────

# 22 key landmark indices: brows, eye corners, eyelid edges, nose tip, mouth corners, chin
_KEY_LM_IDX = [8, 17, 21, 22, 26, 30, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 51, 54, 57]

# Landmark legend, sent with face block to AI
_LM_LEGEND = (
    "landmarks: {idx:[x,y]px} "
    "8=chin 17=l-brow-outer 21=l-brow-inner 22=r-brow-inner 26=r-brow-outer "
    "30=nose-tip "
    "36=l-eye-outer 37=l-eye-top-outer 38=l-eye-top-inner 39=l-eye-inner "
    "40=l-eye-bot-inner 41=l-eye-bot-outer "
    "42=r-eye-inner 43=r-eye-top-inner 44=r-eye-top-outer 45=r-eye-outer "
    "46=r-eye-bot-outer 47=r-eye-bot-inner "
    "48=mouth-l 51=upper-lip 54=mouth-r 57=lower-lip"
)


def _compress_landmarks(lm_data: dict) -> str:
    """Output 22 key points {idx:[x,y]} dict per segment, skip segments with no face."""
    lines: List[str] = [_LM_LEGEND]
    for fr in lm_data.get("frames", []):
        if not fr.get("face_detected"):
            continue
        pts = fr.get("landmarks", [])
        if not pts:
            continue
        key_pts = {str(i): pts[i] for i in _KEY_LM_IDX if i < len(pts)}
        lines.append(f"t={fr['t']}s {json.dumps(key_pts, separators=(',', ':'))}")
    return "\n".join(lines) if len(lines) > 1 else _LM_LEGEND + "\n[no face detected]"


def build_user_prompt(
    text: str,
    stem: str,
    landmarks: Optional[dict],
    audio: Optional[dict],
    ppg: Optional[dict],
    mode: str = "all",
) -> str:
    """Build user prompt.
    mode:
      'all'       — text + face + voice + hr/hrv (default)
      'text_only' — text only, no biosignals
      'bio_only'  — face + voice + hr/hrv only, no text
    """
    parts: List[str] = []

    include_text = mode in ("all", "text_only")
    include_bio  = mode in ("all", "bio_only")

    if include_text and text.strip():
        parts.append(f"### text\n{text.strip()}")

    if include_bio:
        if landmarks is not None:
            parts.append(f"### face\n{_compress_landmarks(landmarks)}")
        else:
            parts.append("### face\n[not available]")

        if audio is not None:
            summary = audio.get("egemaps_summary", audio)
            rounded = {k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}
            parts.append(f"### voice\n{json.dumps(rounded, ensure_ascii=False, separators=(',', ':'))}")
        else:
            parts.append("### voice\n[not available]")

        if ppg is not None:
            parts.append(f"### hr/hrv\n{json.dumps(ppg, ensure_ascii=False, separators=(',', ':'))}")
        else:
            parts.append("### hr/hrv\n[not available]")

    return f"\n\n---\n\n".join(parts)


# ──────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────

def _call_and_save(
    api_key: str,
    model: str,
    system_text: str,
    text: str,
    stem: str,
    landmarks: Optional[dict],
    audio: Optional[dict],
    ppg: Optional[dict],
    out_json: Path,
    out_txt: Path,
    mode: str = "all",
) -> bool:
    user_prompt = build_user_prompt(text, stem, landmarks, audio, ppg, mode=mode)
    messages: List[Dict[str, Any]] = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": user_prompt})
    print(f"[CALL] {stem}  model={model}")
    try:
        resp = call_openai_chat(api_key, model, messages)
    except urllib.error.HTTPError as e:
        print(f"  API HTTP {e.code}: {e.read().decode('utf-8', errors='replace')}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"  Error: {e}", file=sys.stderr)
        return False
    assistant = assistant_text_from_response(resp)
    out_json.write_text(json.dumps(resp, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.write_text(assistant, encoding="utf-8")
    print(f"  → {out_txt}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Multimodal features + text → AI → save results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Single mode (manual file specification):\n"
            "  python multimodal_ai_query.py --text_file my.txt --facial_file lm.json --audio_file eg.json --ppg_file ppg_summary.csv\n\n"
            "Batch mode (CSV alignment):\n"
            "  python multimodal_ai_query.py --text_csv transcripts.csv --stem_col stem --text_col text"
        ),
    )

    # ── Single mode
    single = ap.add_argument_group("Single mode (manually specify each file)")
    single.add_argument("--text_file",   type=str, default="", help=".txt text file")
    single.add_argument("--facial_file", type=str, default="", help="landmarks JSON file")
    single.add_argument("--audio_file",  type=str, default="", help="egemaps JSON file")
    single.add_argument("--ppg_file",    type=str, default="", help="ppg_summary CSV file")

    # ── Batch mode
    batch = ap.add_argument_group("Batch mode (CSV alignment)")
    batch.add_argument("--text_csv",      type=str, default="", help="CSV file with text column")
    batch.add_argument("--stem_col",      type=str, default="stem", help="stem column name (default stem)")
    batch.add_argument("--text_col",      type=str, default="text", help="text column name (default text)")
    batch.add_argument("--landmarks_dir", type=str, default="", help="Default: landmarks_out/")
    batch.add_argument("--audio_dir",     type=str, default="", help="Default: audio_featureout/")
    batch.add_argument("--ppg_dir",       type=str, default="", help="Default: ppg_out/")
    batch.add_argument("--skip_existing", action="store_true", help="Skip stems with existing output")

    # ── Common
    ap.add_argument("--out_dir",  type=str, default="ai_results_out")
    ap.add_argument("--model",    type=str, default="gpt-5.4")
    ap.add_argument("--api_key",  type=str, default="")
    ap.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "text_only", "bio_only"],
        help=(
            "Input mode: all=text+biosignals (default); "
            "text_only=text only; bio_only=face/voice/hr biosignals only"
        ),
    )
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    if not api_key.strip():
        print("Set OPENAI_API_KEY or pass --api_key", file=sys.stderr)
        return 2

    def rp(s: str, default: str = "") -> Path:
        p = Path(s) if s else Path(default)
        return p if p.is_absolute() else ROOT / p

    out_dir = rp(args.out_dir, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    system_text = SYSTEM_PROMPT.strip()

    # ────────────────────────────────────────────────
    # Single mode
    # ────────────────────────────────────────────────
    if args.text_file:
        txt_path = rp(args.text_file)
        if not txt_path.is_file():
            print(f"text_file not found: {txt_path}", file=sys.stderr)
            return 2
        text = txt_path.read_text(encoding="utf-8").strip()
        stem = txt_path.stem

        landmarks = _load_json(rp(args.facial_file)) if args.facial_file else None
        audio     = _load_json(rp(args.audio_file))  if args.audio_file  else None

        ppg: Optional[dict] = None
        if args.ppg_file:
            ppg_path = rp(args.ppg_file)
            if ppg_path.is_file():
                with open(ppg_path, newline="", encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                if rows:
                    keep = ("final_hr_inst_bpm", "final_hr_mean_bpm", "final_rmssd_ms",
                            "final_sdnn_ms", "median_hr_mean_bpm", "median_rmssd_ms", "median_sdnn_ms")
                    ppg = {k: round(float(rows[0][k]), 1) for k in keep if k in rows[0]}

        out_json = out_dir / f"{stem}_response.json"
        out_txt  = out_dir / f"{stem}_reply.txt"
        ok = _call_and_save(api_key.strip(), args.model, system_text,
                            text, stem, landmarks, audio, ppg, out_json, out_txt,
                            mode=args.mode)
        return 0 if ok else 1

    # ────────────────────────────────────────────────
    # Batch mode
    # ────────────────────────────────────────────────
    if not args.text_csv:
        print("Specify --text_file (single) or --text_csv (batch)", file=sys.stderr)
        return 2

    text_csv = rp(args.text_csv)
    if not text_csv.is_file():
        print(f"text_csv not found: {text_csv}", file=sys.stderr)
        return 2

    landmarks_dir = rp(args.landmarks_dir, "landmarks_out")
    audio_dir     = rp(args.audio_dir,     "audio_featureout")
    ppg_dir       = rp(args.ppg_dir,       "ppg_out")

    for enc in ("utf-8-sig", "gbk", "gb2312", "latin-1"):
        try:
            with open(text_csv, newline="", encoding=enc) as f:
                rows = list(csv.DictReader(f))
            break
        except (UnicodeDecodeError, LookupError):
            continue
    else:
        print(f"Cannot decode {text_csv} with any known encoding.", file=sys.stderr)
        return 2

    all_results: List[Dict[str, Any]] = []
    results_jsonl = out_dir / "results.jsonl"
    with open(results_jsonl, "a", encoding="utf-8") as log:
        for row in rows:
            stem = row.get(args.stem_col, "").strip()
            text = row.get(args.text_col, "").strip()
            if not stem:
                continue
            out_json = out_dir / f"{stem}_response.json"
            out_txt  = out_dir / f"{stem}_reply.txt"
            if args.skip_existing and out_json.is_file():
                print(f"[SKIP] {stem}")
                continue
            landmarks = _load_json(landmarks_dir / f"video_{stem}_landmarks.json")
            audio     = _load_json(audio_dir     / f"audio_{stem}_egemaps.json")
            ppg       = _load_ppg_summary(ppg_dir, stem)
            ok = _call_and_save(api_key.strip(), args.model, system_text,
                                text, stem, landmarks, audio, ppg, out_json, out_txt,
                                mode=args.mode)
            log.write(json.dumps({"stem": stem, "ok": ok}, ensure_ascii=False) + "\n")
            if ok:
                reply_text = out_txt.read_text(encoding="utf-8").strip() if out_txt.is_file() else ""
                all_results.append({
                    "stem": stem,
                    "text": text,
                    "face_available": landmarks is not None,
                    "voice_available": audio is not None,
                    "hr_available": ppg is not None,
                    "reply": reply_text,
                })

    results_csv = out_dir / "results.csv"
    if all_results:
        fieldnames = ["stem", "text", "face_available", "voice_available", "hr_available", "reply"]
        with open(results_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        print(f"Results CSV: {results_csv}")

    print(f"Done. Output directory: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
