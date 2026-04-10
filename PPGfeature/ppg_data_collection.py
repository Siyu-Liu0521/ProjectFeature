import os
import time
import numpy as np
import pandas as pd
from io import StringIO
from collections import deque
from datetime import datetime
from scipy.signal import butter, filtfilt, find_peaks

CSV_PATH = r"C:\projectPPG\MAX86140_20260227_093301.csv"  
OUT_DIR = r"C:\Users\User\OneDrive\Desktop\PPG_Data_Collection"        
OUT_PREFIX = "ppg_hr_hrv"

FORCE_FS = 128  # GUI is 128 sps
# FORCE_FS = None

PPG_PREFER = ["LEDC1", "LEDC2", "LEDC3", "LEDC4", "PPG", "IR", "GREEN", "RED"]

HR_WINDOW_SEC = 12
HR_MEAN_SEC = 60     # Smoothed HR window
HRV_WINDOW_SEC = 60

LOWCUT = 0.5
HIGHCUT = 4.0

PRINT_EVERY_SEC = 0.5
REALTIME_SIM = False


def load_max86140_csv_data(path: str):
    """Parse MAX GUI CSV (metadata + data section)."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()

    header_idx = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("timestamp"):
            header_idx = i
            break
    if header_idx is None:
        raise RuntimeError("No data header row starting with 'timestamp' found.")

    stop_idx = None
    for i in range(header_idx + 1, len(lines)):
        if lines[i].strip().lower().startswith("stop time"):
            stop_idx = i
            break
    if stop_idx is None:
        stop_idx = len(lines)

    df = pd.read_csv(StringIO("\n".join(lines[header_idx:stop_idx])))

    # pick PPG column (avoid tag* and ambient)
    cols = list(df.columns)

    def bad_col(c: str) -> bool:
        cl = c.lower()
        return cl.startswith("tag") or ("ambient" in cl)

    ppg_col = None
    for c in PPG_PREFER:
        if c in cols and not bad_col(c):
            ppg_col = c
            break
    if ppg_col is None:
        raise RuntimeError(f"No usable PPG column found. Your columns: {cols}")

    df2 = df.copy()
    df2["timestamp_num"] = pd.to_numeric(df2["timestamp"], errors="coerce")
    df2[ppg_col] = pd.to_numeric(df2[ppg_col], errors="coerce")
    df2 = df2.dropna(subset=["timestamp_num", ppg_col]).reset_index(drop=True)

    ts = df2["timestamp_num"].to_numpy(dtype=float)
    if np.nanmedian(ts) > 1e10:
        t = (ts - ts[0]) / 1000.0  # ms -> s
    else:
        t = ts - ts[0]

    x = df2[ppg_col].to_numpy(dtype=float)

    dt = np.diff(t)
    dt = dt[(dt > 0) & np.isfinite(dt)]
    fs_est = 1.0 / np.median(dt) if len(dt) else np.nan

    return t, x, fs_est, ppg_col


def butter_bandpass(lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return b, a


def compute_hr_hrv(t_buf, x_buf, fs):
    """Return hr_inst, hr_mean(optional), rmssd, sdnn or None."""
    if len(x_buf) < int(fs * 5):
        return None

    x = x_buf - np.mean(x_buf)
    b, a = butter_bandpass(LOWCUT, HIGHCUT, fs, order=3)
    try:
        xf = filtfilt(b, a, x)
    except Exception:
        return None

    min_distance = int(0.25 * fs)  # <=240 bpm
    prom = max(np.std(xf) * 0.15, 1e-6)
    peaks, _ = find_peaks(xf, distance=min_distance, prominence=prom)
    if len(peaks) < 3:
        return None

    peak_times = t_buf[peaks]
    rr_all = np.diff(peak_times)

    now = t_buf[-1]

    # HR (instant) in HR_WINDOW_SEC
    recent_peaks = peak_times[peak_times >= (now - HR_WINDOW_SEC)]
    hr_inst = np.nan
    if len(recent_peaks) >= 2:
        rr = np.diff(recent_peaks)
        rr = rr[(rr > 0.25) & (rr < 2.0)]
        if len(rr) > 0:
            hr_inst = 60.0 / np.mean(rr)

    # HR (mean/smoothed) in HR_MEAN_SEC
    hr_mean = np.nan
    if HR_MEAN_SEC is not None:
        mean_peaks = peak_times[peak_times >= (now - HR_MEAN_SEC)]
        if len(mean_peaks) >= 2:
            rr_m = np.diff(mean_peaks)
            rr_m = rr_m[(rr_m > 0.25) & (rr_m < 2.0)]
            if len(rr_m) > 0:
                hr_mean = 60.0 / np.mean(rr_m)

    # HRV in HRV_WINDOW_SEC
    end_peaks = peak_times[1:]
    hrv_mask = end_peaks >= (now - HRV_WINDOW_SEC)
    rr_hrv = rr_all[hrv_mask]
    rr_hrv = rr_hrv[(rr_hrv > 0.25) & (rr_hrv < 2.0)]

    rmssd = sdnn = np.nan
    if len(rr_hrv) >= 5:
        rmssd = np.sqrt(np.mean(np.diff(rr_hrv) ** 2)) * 1000.0
        sdnn = np.std(rr_hrv, ddof=1) * 1000.0

    if not np.isfinite(hr_inst) and not np.isfinite(hr_mean) and not np.isfinite(rmssd) and not np.isfinite(sdnn):
        return None

    return hr_inst, hr_mean, rmssd, sdnn


def main():
    t, x, fs_est, ppg_col = load_max86140_csv_data(CSV_PATH)
    print(f"[OK] Using PPG column: {ppg_col}")
    print(f"[OK] Estimated FS: {fs_est:.2f} Hz")

    if FORCE_FS is not None:
        fs = int(FORCE_FS)
        print(f"[OK] FORCE_FS: {fs} Hz")
    else:
        fs = int(round(fs_est)) if np.isfinite(fs_est) else 128
        print(f"[OK] Using FS: {fs} Hz")

    # prepare output csv
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(
        OUT_DIR,
        f"{OUT_PREFIX}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    # rolling buffers: last 2 minutes
    maxlen = int(fs * 120)
    x_ring = deque(maxlen=maxlen)
    t_ring = deque(maxlen=maxlen)

    # open csv writer
    with open(out_path, "w", encoding="utf-8") as f_out:
        f_out.write("t_sec,hr_inst_bpm,hr_mean_bpm,rmssd_ms,sdnn_ms\n")

        last_print_t = -1e9
        for i in range(len(x)):
            x_ring.append(x[i])
            t_ring.append(t[i])

            if t[i] - last_print_t >= PRINT_EVERY_SEC:
                last_print_t = t[i]

                t_buf = np.array(t_ring, dtype=float)
                x_buf = np.array(x_ring, dtype=float)

                out = compute_hr_hrv(t_buf, x_buf, fs)
                if out is None:
                    # still write a row with NaNs (optional)
                    hr_inst = hr_mean = rmssd = sdnn = np.nan
                    print(f"t={t_buf[-1]:6.1f}s | Calculating...")
                else:
                    hr_inst, hr_mean, rmssd, sdnn = out
                    print(
                        f"t={t_buf[-1]:6.1f}s | HR={hr_inst:6.1f} bpm | "
                        f"HR_mean={hr_mean:6.1f} bpm | RMSSD={rmssd:7.1f} ms | SDNN={sdnn:7.1f} ms"
                    )

                f_out.write(f"{t_buf[-1]:.3f},{hr_inst},{hr_mean},{rmssd},{sdnn}\n")
                f_out.flush()

            if REALTIME_SIM:
                time.sleep(1.0 / fs)

    print(f"\n[OK] Saved HR/HRV CSV to:\n{out_path}")


if __name__ == "__main__":
    main()
