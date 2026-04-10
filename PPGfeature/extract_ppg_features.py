"""
Batch extract HR/HRV from MAX86140 CSV for multimodal pipeline use.
Logic consistent with ppg_folder_watcher.process_file, without directory monitoring.
"""

from __future__ import annotations

import os
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from collections import deque
from scipy.signal import butter, filtfilt, find_peaks

PPG_PREFER_DEFAULT = ["LEDC1", "LEDC2", "LEDC3", "LEDC4", "PPG", "IR", "GREEN", "RED"]


def load_max86140_csv_data(
    path: str | Path,
    *,
    warmup_sec: float = 0.0,
    ppg_prefer: Optional[List[str]] = None,
    check_flat: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, str]:
    """Parse MAX GUI CSV and return (t_sec, ppg_signal, fs_est, column_used)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    prefer = ppg_prefer or PPG_PREFER_DEFAULT
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()

    header_idx = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("timestamp"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("No header row starting with 'timestamp' found.")

    stop_idx = None
    for i in range(header_idx + 1, len(lines)):
        if lines[i].strip().lower().startswith("stop time"):
            stop_idx = i
            break
    if stop_idx is None:
        stop_idx = len(lines)

    df = pd.read_csv(StringIO("\n".join(lines[header_idx:stop_idx])))
    cols = list(df.columns)

    def bad_col(c: str) -> bool:
        cl = c.lower()
        return cl.startswith("tag") or ("ambient" in cl)

    last_err: Optional[Exception] = None
    for candidate_col in prefer:
        if candidate_col not in cols or bad_col(candidate_col):
            continue
        try:
            df2 = df.copy()
            df2["timestamp_num"] = pd.to_numeric(df2["timestamp"], errors="coerce")
            df2[candidate_col] = pd.to_numeric(df2[candidate_col], errors="coerce")
            df2 = df2.dropna(subset=["timestamp_num", candidate_col]).reset_index(drop=True)

            ts = df2["timestamp_num"].to_numpy(dtype=float)
            if np.nanmedian(ts) > 1e10:
                t = (ts - ts[0]) / 1000.0
            else:
                t = ts - ts[0]

            x = df2[candidate_col].to_numpy(dtype=float)
            if warmup_sec > 0:
                mask = t >= warmup_sec
                t = t[mask]
                x = x[mask]

            if len(t) < 10 or len(x) < 10:
                continue

            if check_flat:
                cv = np.std(x) / (np.abs(np.mean(x)) + 1e-9)
                if cv < 0.01:
                    continue

            dt = np.diff(t)
            dt = dt[(dt > 0) & np.isfinite(dt)]
            fs_est = float(1.0 / np.median(dt)) if len(dt) else float("nan")
            return t, x, fs_est, candidate_col
        except Exception as e:
            last_err = e
            continue

    raise ValueError(f"No usable PPG column available. Column names: {cols}. Last error: {last_err}")


def butter_bandpass(lowcut: float, highcut: float, fs: float, order: int = 3):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return b, a


def snap_to_standard_rate(fs_est: float) -> int:
    standard = [25, 50, 64, 100, 128, 200, 256, 400, 512]
    return min(standard, key=lambda r: abs(r - fs_est))


def compute_hr_hrv(
    t_buf: np.ndarray,
    x_buf: np.ndarray,
    fs: float,
    *,
    hr_window_sec: float = 12.0,
    hr_mean_sec: Optional[float] = 60.0,
    hrv_window_sec: float = 60.0,
    lowcut: float = 0.5,
    highcut: float = 4.0,
    min_distance_factor: float = 0.5,
    prominence_factor: float = 0.3,
    rr_min: float = 0.4,
    rr_max: float = 2.0,
) -> Optional[Tuple[float, float, float, float]]:
    if len(x_buf) < int(fs * hr_window_sec):
        return None

    x = x_buf - np.mean(x_buf)
    b, a = butter_bandpass(lowcut, highcut, fs, order=3)
    try:
        xf = filtfilt(b, a, x)
    except Exception:
        return None

    min_distance = int(min_distance_factor * fs)
    prom = max(np.std(xf) * prominence_factor, 1e-6)
    peaks, _ = find_peaks(xf, distance=min_distance, prominence=prom)
    if len(peaks) < 3:
        return None

    peak_times = t_buf[peaks]
    rr_all = np.diff(peak_times)
    now = t_buf[-1]

    hr_inst = float("nan")
    recent_peaks = peak_times[peak_times >= (now - hr_window_sec)]
    if len(recent_peaks) >= 2:
        rr = np.diff(recent_peaks)
        rr = rr[(rr > rr_min) & (rr < rr_max)]
        if len(rr) > 0:
            hr_inst = 60.0 / np.mean(rr)

    hr_mean = float("nan")
    if hr_mean_sec is not None:
        mean_peaks = peak_times[peak_times >= (now - hr_mean_sec)]
        if len(mean_peaks) >= 2:
            rr_m = np.diff(mean_peaks)
            rr_m = rr_m[(rr_m > rr_min) & (rr_m < rr_max)]
            if len(rr_m) > 0:
                hr_mean = 60.0 / np.mean(rr_m)

    end_peaks = peak_times[1:]
    hrv_mask = end_peaks >= (now - hrv_window_sec)
    rr_hrv = rr_all[hrv_mask]
    rr_hrv = rr_hrv[(rr_hrv > rr_min) & (rr_hrv < rr_max)]

    rmssd = sdnn = float("nan")
    if len(rr_hrv) >= 5:
        rmssd = float(np.sqrt(np.mean(np.diff(rr_hrv) ** 2)) * 1000.0)
        sdnn = float(np.std(rr_hrv, ddof=1) * 1000.0)

    if not any(
        np.isfinite(v)
        for v in (hr_inst, hr_mean, rmssd, sdnn)
    ):
        return None
    return hr_inst, hr_mean, rmssd, sdnn


def run_ppg_extraction(
    source_csv: str | Path,
    output_dir: str | Path,
    *,
    force_fs: Optional[int] = None,
    warmup_sec: float = 0.0,
    hr_window_sec: float = 12.0,
    hr_mean_sec: Optional[float] = 60.0,
    hrv_window_sec: float = 60.0,
) -> Dict[str, Any]:
    """
    Read a single PPG CSV and write {stem}_ppg_features.csv and {stem}_ppg_summary.csv.
    Return summary dict.
    """
    source_csv = Path(source_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t, x, fs_est, ppg_col = load_max86140_csv_data(
        source_csv, warmup_sec=warmup_sec, check_flat=True
    )

    fs = int(force_fs) if force_fs is not None else snap_to_standard_rate(fs_est)
    stem = source_csv.stem
    detailed_path = output_dir / f"{stem}_ppg_features.csv"
    summary_path = output_dir / f"{stem}_ppg_summary.csv"

    maxlen = int(fs * 120)
    x_ring: deque = deque(maxlen=maxlen)
    t_ring: deque = deque(maxlen=maxlen)

    all_hr_inst: List[float] = []
    all_hr_mean: List[float] = []
    all_rmssd: List[float] = []
    all_sdnn: List[float] = []

    last_out = (float("nan"), float("nan"), float("nan"), float("nan"))

    with open(detailed_path, "w", encoding="utf-8") as f_out:
        f_out.write("t_sec,hr_inst_bpm,hr_mean_bpm,rmssd_ms,sdnn_ms\n")
        for i in range(len(x)):
            x_ring.append(x[i])
            t_ring.append(t[i])

            if i % max(fs, 1) == 0:
                t_buf = np.array(t_ring, dtype=float)
                x_buf = np.array(x_ring, dtype=float)
                out = compute_hr_hrv(
                    t_buf,
                    x_buf,
                    float(fs),
                    hr_window_sec=hr_window_sec,
                    hr_mean_sec=hr_mean_sec,
                    hrv_window_sec=hrv_window_sec,
                )
                if out is not None:
                    last_out = out

            hr_inst, hr_mean, rmssd, sdnn = last_out
            all_hr_inst.append(hr_inst)
            all_hr_mean.append(hr_mean)
            all_rmssd.append(rmssd)
            all_sdnn.append(sdnn)
            f_out.write(f"{t[i]:.3f},{hr_inst},{hr_mean},{rmssd},{sdnn}\n")

    hr_inst, hr_mean, rmssd, sdnn = last_out
    duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    summary_data: Dict[str, Any] = {
        "source_file": source_csv.name,
        "ppg_column_used": ppg_col,
        "fs_est": fs_est,
        "fs_used": fs,
        "duration_sec": duration,
        "final_hr_inst_bpm": hr_inst,
        "final_hr_mean_bpm": hr_mean,
        "final_rmssd_ms": rmssd,
        "final_sdnn_ms": sdnn,
        "median_hr_inst_bpm": float(np.nanmedian(all_hr_inst)),
        "median_hr_mean_bpm": float(np.nanmedian(all_hr_mean)),
        "median_rmssd_ms": float(np.nanmedian(all_rmssd)),
        "median_sdnn_ms": float(np.nanmedian(all_sdnn)),
        "processed_time": datetime.now().isoformat(),
        "detailed_csv": str(detailed_path.resolve()),
        "summary_csv": str(summary_path.resolve()),
    }
    pd.DataFrame([summary_data]).to_csv(summary_path, index=False)
    return summary_data


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Single-file PPG → HR/HRV CSV")
    ap.add_argument("csv", type=Path, help="MAX86140-style CSV")
    ap.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("ppg_out"),
        help="Output directory",
    )
    ap.add_argument("--force-fs", type=int, default=None)
    ap.add_argument("--warmup-sec", type=float, default=0.0)
    args = ap.parse_args()
    s = run_ppg_extraction(
        args.csv,
        args.out,
        force_fs=args.force_fs,
        warmup_sec=args.warmup_sec,
    )
    print(s)
