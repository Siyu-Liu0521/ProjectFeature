import os
import time
import json
import numpy as np
import pandas as pd
from io import StringIO
from collections import deque
from datetime import datetime
from scipy.signal import butter, filtfilt, find_peaks

# ===================== USER SETTINGS =====================
WATCH_FOLDER = r"C:\projectPPG"  # Folder to watch for new CSV files
OUTPUT_FOLDER = r"C:\projectPPG\processed_features"  # Folder to save processed results
FORCE_FS = 128  # Auto-detect from data. Set to 128 only to override.
PPG_PREFER = ["LEDC1", "LEDC2", "LEDC3", "LEDC4", "PPG", "IR", "GREEN", "RED"]
HR_WINDOW_SEC = 12
HR_MEAN_SEC = 60
HRV_WINDOW_SEC = 60
LOWCUT = 0.5
HIGHCUT = 4.0
POLL_INTERVAL_SEC = 1
FILE_STABLE_CHECK_SEC = 1
FILE_STABLE_ROUNDS = 2
WARMUP_SEC = 30  # Discard first 30 seconds of data
PROCESSED_LOG = os.path.join(OUTPUT_FOLDER, "processed_files.json")

# Ensure output folder exists
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load or initialize processed files log
if os.path.exists(PROCESSED_LOG):
    with open(PROCESSED_LOG, "r") as f:
        processed_files = set(json.load(f))
else:
    processed_files = set()

def is_file_stable(file_path):
    """Check if a file is stable (size unchanged for consecutive checks)."""
    prev_size = -1
    for _ in range(FILE_STABLE_ROUNDS):
        try:
            curr_size = os.path.getsize(file_path)
            if curr_size == prev_size:
                return True
            prev_size = curr_size
            time.sleep(FILE_STABLE_CHECK_SEC)
        except OSError:
            return False
    return False

def load_max86140_csv_data(path):
    """Parse MAX86140 CSV file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.read().splitlines()

        # Find the header row starting with "timestamp"
        header_idx = None
        for i, line in enumerate(lines):
            if line.strip().lower().startswith("timestamp"):
                header_idx = i
                break
        if header_idx is None:
            raise ValueError("Header row starting with 'timestamp' not found in file.")

        # Find the stop time row
        stop_idx = None
        for i in range(header_idx + 1, len(lines)):
            if lines[i].strip().lower().startswith("stop time"):
                stop_idx = i
                break
        if stop_idx is None:
            stop_idx = len(lines)

        # Read the data section
        df = pd.read_csv(StringIO("\n".join(lines[header_idx:stop_idx])))

        # Pick PPG column with fallback
        cols = list(df.columns)

        def bad_col(c):
            cl = c.lower()
            return cl.startswith("tag") or ("ambient" in cl)

        for candidate_col in PPG_PREFER:
            if candidate_col not in cols or bad_col(candidate_col):
                continue

            df2 = df.copy()
            df2["timestamp_num"] = pd.to_numeric(df2["timestamp"], errors="coerce")
            df2[candidate_col] = pd.to_numeric(df2[candidate_col], errors="coerce")
            df2 = df2.dropna(subset=["timestamp_num", candidate_col]).reset_index(drop=True)

            ts = df2["timestamp_num"].to_numpy(dtype=float)
            if np.nanmedian(ts) > 1e10:
                t = (ts - ts[0]) / 1000.0  # ms -> s
            else:
                t = ts - ts[0]

            x = df2[candidate_col].to_numpy(dtype=float)

            # Discard first 30 seconds of data
            valid_idx = t >= WARMUP_SEC
            t = t[valid_idx]
            x = x[valid_idx]

            if len(t) == 0 or len(x) == 0:
                continue

            # Check signal quality
            cv = np.std(x) / (np.abs(np.mean(x)) + 1e-9)
            if cv < 0.01:
                print(f"Channel {candidate_col} looks flat (CV={cv:.4f}), trying next...")
                continue

            # Estimate sampling frequency
            dt = np.diff(t)
            dt = dt[(dt > 0) & np.isfinite(dt)]
            fs_est = 1.0 / np.median(dt) if len(dt) else np.nan

            return t, x, fs_est, candidate_col

        raise ValueError("No usable PPG channel found")

    except Exception as e:
        print(f"Error parsing file {path}: {e}")
        return None, None, None, None

def butter_bandpass(lowcut, highcut, fs, order=3):
    """Design a Butterworth bandpass filter."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def compute_hr_hrv(t_buf, x_buf, fs):
    """Return hr_inst, hr_mean(optional), rmssd, sdnn or None."""
    if len(x_buf) < int(fs * HR_WINDOW_SEC):
        return None

    x = x_buf - np.mean(x_buf)
    b, a = butter_bandpass(LOWCUT, HIGHCUT, fs, order=3)
    try:
        xf = filtfilt(b, a, x)
    except Exception:
        return None

    min_distance = int(0.5 * fs)  # Adjusted to cap detection at 120 bpm
    prom = max(np.std(xf) * 0.3, 1e-6)  # Adjusted to suppress dicrotic notch peaks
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
        rr = rr[(rr > 0.4) & (rr < 2.0)]  # Updated RR validity range
        if len(rr) > 0:
            hr_inst = 60.0 / np.mean(rr)

    # HR (mean/smoothed) in HR_MEAN_SEC
    hr_mean = np.nan
    if HR_MEAN_SEC is not None:
        mean_peaks = peak_times[peak_times >= (now - HR_MEAN_SEC)]
        if len(mean_peaks) >= 2:
            rr_m = np.diff(mean_peaks)
            rr_m = rr_m[(rr_m > 0.4) & (rr_m < 2.0)]  # Updated RR validity range
            if len(rr_m) > 0:
                hr_mean = 60.0 / np.mean(rr_m)

    # HRV in HRV_WINDOW_SEC
    end_peaks = peak_times[1:]
    hrv_mask = end_peaks >= (now - HRV_WINDOW_SEC)
    rr_hrv = rr_all[hrv_mask]
    rr_hrv = rr_hrv[(rr_hrv > 0.4) & (rr_hrv < 2.0)]  # Updated RR validity range

    rmssd = sdnn = np.nan
    if len(rr_hrv) >= 5:
        rmssd = np.sqrt(np.mean(np.diff(rr_hrv) ** 2)) * 1000.0
        sdnn = np.std(rr_hrv, ddof=1) * 1000.0

    if not np.isfinite(hr_inst) and not np.isfinite(hr_mean) and not np.isfinite(rmssd) and not np.isfinite(sdnn):
        return None

    return hr_inst, hr_mean, rmssd, sdnn

def snap_to_standard_rate(fs_est):
    """Round estimated fs to the nearest standard PPG sampling rate."""
    STANDARD_RATES = [25, 50, 64, 100, 128, 200, 256, 400, 512]
    return min(STANDARD_RATES, key=lambda r: abs(r - fs_est))

def process_file(file_path):
    """Process a single CSV file and save results."""
    try:
        t, x, fs_est, ppg_col = load_max86140_csv_data(file_path)
        if t is None or x is None or fs_est is None or ppg_col is None:
            print(f"Skipping file due to parsing error: {file_path}")
            return

        fs = FORCE_FS if FORCE_FS else snap_to_standard_rate(fs_est)

        if FORCE_FS is not None and abs(FORCE_FS - fs_est) / fs_est > 0.1:
            print(f"  WARNING: FORCE_FS={FORCE_FS} but estimated fs={fs_est:.1f} Hz. "
                  f"Mismatch of {abs(FORCE_FS - fs_est)/fs_est*100:.0f}%. "
                  f"Consider setting FORCE_FS = None for auto-detection.")

        print(f"  Estimated fs: {fs_est:.1f} Hz -> Using fs: {fs} Hz")

        # Prepare output paths
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        detailed_path = os.path.join(OUTPUT_FOLDER, f"{base_name}_features.csv")
        summary_path = os.path.join(OUTPUT_FOLDER, f"{base_name}_summary.csv")

        # Rolling buffers
        maxlen = int(fs * 120)
        x_ring = deque(maxlen=maxlen)
        t_ring = deque(maxlen=maxlen)

        # Collectors for summary statistics
        all_hr_inst = []
        all_hr_mean = []
        all_rmssd = []
        all_sdnn = []

        # Open detailed feature file
        with open(detailed_path, "w", encoding="utf-8") as f_out:
            f_out.write("t_sec,hr_inst_bpm,hr_mean_bpm,rmssd_ms,sdnn_ms\n")

            last_out = (np.nan, np.nan, np.nan, np.nan)
            for i in range(len(x)):
                x_ring.append(x[i])
                t_ring.append(t[i])

                if i % fs == 0:  # Compute once per second
                    t_buf = np.array(t_ring, dtype=float)
                    x_buf = np.array(x_ring, dtype=float)
                    out = compute_hr_hrv(t_buf, x_buf, fs)
                    if out is not None:
                        last_out = out

                hr_inst, hr_mean, rmssd, sdnn = last_out
                all_hr_inst.append(hr_inst)
                all_hr_mean.append(hr_mean)
                all_rmssd.append(rmssd)
                all_sdnn.append(sdnn)

                f_out.write(f"{t[i]:.3f},{hr_inst},{hr_mean},{rmssd},{sdnn}\n")

        # Save summary file
        duration_after_warmup = t[-1] - t[0]
        summary_data = {
            "source_file": os.path.basename(file_path),
            "ppg_column_used": ppg_col,
            "fs_used": fs,
            "duration_after_warmup_sec": duration_after_warmup,
            "final_hr_inst_bpm": hr_inst,
            "final_hr_mean_bpm": hr_mean,
            "final_rmssd_ms": rmssd,
            "final_sdnn_ms": sdnn,
            "median_hr_inst_bpm": np.nanmedian(all_hr_inst),
            "median_hr_mean_bpm": np.nanmedian(all_hr_mean),
            "median_rmssd_ms": np.nanmedian(all_rmssd),
            "median_sdnn_ms": np.nanmedian(all_sdnn),
            "processed_time": datetime.now().isoformat()
        }
        pd.DataFrame([summary_data]).to_csv(summary_path, index=False)

        print(f"Processed and saved: {file_path}")
        processed_files.add(file_path)
        with open(PROCESSED_LOG, "w") as f:
            json.dump(list(processed_files), f)

    except Exception as e:
        print(f"Error processing {file_path}: {e}")

def main():
    print(f"Watching folder: {WATCH_FOLDER}")
    known_files = set(os.listdir(WATCH_FOLDER))  # files present at startup — ignore these

    while True:
        try:
            current_files = set(os.listdir(WATCH_FOLDER))
            new_files = current_files - known_files

            for file_name in new_files:
                if not file_name.endswith(".csv"):
                    known_files.add(file_name)  # not a CSV, ignore permanently
                    continue

                file_path = os.path.join(WATCH_FOLDER, file_name)
                if file_path in processed_files:
                    known_files.add(file_name)
                    continue

                if is_file_stable(file_path):
                    print(f"New file detected: {file_name}")
                    process_file(file_path)
                    known_files.add(file_name)  # only mark as known AFTER processing
                else:
                    print(f"File not stable yet, will retry: {file_name}")
                    # do NOT add to known_files — retry next loop

            time.sleep(POLL_INTERVAL_SEC)
        except KeyboardInterrupt:
            print("Exiting...")
            break
        except Exception as e:
            print(f"Error in main loop: {e}")

if __name__ == "__main__":
    main()