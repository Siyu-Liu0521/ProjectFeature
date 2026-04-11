"""
calculate the time taken of each step
"""
import sys, time
import numpy as np

wav_path = sys.argv[1] if len(sys.argv) > 1 else "recordings/test.wav"

def t(label, fn):
    t0 = time.perf_counter()
    result = fn()
    ms = (time.perf_counter() - t0) * 1000
    print(f"  {ms:7.0f} ms  {label}")
    return result

print(f"\nProfiling: {wav_path}\n{'='*55}")

# 1. librosa.load
import librosa
y = t("librosa.load (first call)", lambda: librosa.load(wav_path, sr=16000, mono=True)[0])
dur = len(y) / 16000
print(f"           Audio: {dur:.1f}s, {len(y)} samples")

# 2. openSMILE
import opensmile, soundfile as sf, tempfile, os
_smile = opensmile.Smile(
    feature_set=opensmile.FeatureSet.eGeMAPSv02,
    feature_level=opensmile.FeatureLevel.Functionals,
)

# Try process_signal
def try_process_signal():
    try:
        df = _smile.process_signal(y, 16000)
        return "process_signal OK", df
    except AttributeError:
        return "process_signal NOT AVAILABLE", None

sig_result, df_sig = t("openSMILE.process_signal (in-memory)", try_process_signal)[1] if False else (None, None)

# Actually measure both
t0 = time.perf_counter()
try:
    df = _smile.process_signal(y, 16000)
    ms = (time.perf_counter()-t0)*1000
    print(f"  {ms:7.0f} ms  openSMILE.process_signal ✓")
except AttributeError:
    ms = (time.perf_counter()-t0)*1000
    print(f"  {ms:7.0f} ms  openSMILE.process_signal — NOT AVAILABLE (version too old)")
    # Fallback: temp file
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    sf.write(tmp_path, y, 16000)
    df = _smile.process_file(tmp_path)
    os.unlink(tmp_path)
    ms = (time.perf_counter()-t0)*1000
    print(f"  {ms:7.0f} ms  openSMILE.process_file (temp file fallback)")

# 3. pyin
t0 = time.perf_counter()
f0_pyin, voiced, _ = librosa.pyin(y, fmin=50, fmax=500, frame_length=1024, hop_length=160, sr=16000)
ms = (time.perf_counter()-t0)*1000
print(f"  {ms:7.0f} ms  librosa.pyin (probabilistic HMM)")

# 4. yin
t0 = time.perf_counter()
try:
    f0_yin = librosa.yin(y, fmin=50, fmax=500, frame_length=1024, hop_length=160, sr=16000)
    ms = (time.perf_counter()-t0)*1000
    print(f"  {ms:7.0f} ms  librosa.yin (deterministic)")
except Exception as e:
    ms = (time.perf_counter()-t0)*1000
    print(f"  {ms:7.0f} ms  librosa.yin FAILED: {e}")

# 5. RMS
t0 = time.perf_counter()
rms = librosa.feature.rms(y=y, frame_length=512, hop_length=160)[0]
ms = (time.perf_counter()-t0)*1000
print(f"  {ms:7.0f} ms  librosa.feature.rms")

# 6. librosa.load second call (simulating original code)
t0 = time.perf_counter()
y2, _ = librosa.load(wav_path, sr=16000)
ms = (time.perf_counter()-t0)*1000
print(f"  {ms:7.0f} ms  librosa.load (2nd call — simulating original redundancy)")

# 7. sf.write + unlink
t0 = time.perf_counter()
with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
    tmp_path = tmp.name
sf.write(tmp_path, y, 16000)
os.unlink(tmp_path)
ms = (time.perf_counter()-t0)*1000
print(f"  {ms:7.0f} ms  sf.write + os.unlink (temp file I/O)")

# openSMILE version
import pkg_resources
try:
    ver = pkg_resources.get_distribution("opensmile").version
    print(f"\n  opensmile version: {ver}")
    has_process_signal = hasattr(_smile, 'process_signal')
    print(f"  process_signal available: {has_process_signal}")
except:
    print("  opensmile version: unknown")

print(f"\n{'='*55}")
print("Diagnosis: the longest step above is the main bottleneck.")
