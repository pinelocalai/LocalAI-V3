"""
tools/record_reference_voice.py
Interactive Voice Acquisition & Audio Mastering Tool for VoiceStudio-Edge.

Features:
1. Terminal Teleprompter with 3-second countdown.
2. High-quality microphone recording via sounddevice.
3. Studio-grade mastering pipeline:
   - High-pass rumble filter (60 Hz cutoff)
   - Dynamic silence trimming
   - Peak & RMS loudness normalization (-18 dB RMS)
   - 24,000 Hz Mono 16-bit PCM WAV standardization
4. Instant verification against DualFactorBiometricGuard (CVCG).
"""

import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import sounddevice as sd
import soundfile as sf
import librosa
from scipy import signal

OUTPUT_DIR = ROOT_DIR / "data" / "voices"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SAMPLE_RATE = 24000
RECORD_DURATION = 11.5  # seconds: 4.5s consent + 6.5s natural line + 0.5s padding

SCRIPT_TEXT = (
    "\n"
    "================================================================================\n"
    "                  VoiceStudio-Edge: Studio Voice Recording\n"
    "================================================================================\n"
    "Please read the following lines clearly into your microphone:\n\n"
    "  [Part 1: Mandatory Legal Consent Passphrase]\n"
    "  \"I authorize VoiceStudio-Edge to synthesize my voice for confidential rehearsal.\"\n\n"
    "  (brief natural pause ~0.5s)\n\n"
    "  [Part 2: Restaurant Scene Dramatic Delivery]\n"
    "  \"Good evening, welcome to our restaurant. Take a seat, tonight is going to be unforgettable.\"\n"
    "================================================================================\n"
)

def studio_master_audio(y: np.ndarray, sr: int) -> np.ndarray:
    """Apply high-pass filtering, silence trimming, and loudness normalization."""
    # 1. 60Hz 2nd-order Butterworth High-pass filter to remove mic rumble & plosives
    b, a = signal.butter(2, 60.0 / (sr / 2.0), btype='highpass')
    y_filtered = signal.filtfilt(b, a, y)
    
    # 2. Trim silence (top_db=30)
    y_trimmed, _ = librosa.effects.trim(y_filtered, top_db=30)
    if len(y_trimmed) < int(sr * 4.0):
        y_trimmed = y_filtered
        
    # 3. RMS Loudness Normalization to -18 dB FS
    current_rms = np.sqrt(np.mean(y_trimmed**2)) + 1e-9
    target_rms = 10 ** (-18.0 / 20.0)
    gain = target_rms / current_rms
    y_norm = y_trimmed * gain
    
    # 4. Soft clipping protection
    max_val = np.max(np.abs(y_norm))
    if max_val > 0.95:
        y_norm = (y_norm / max_val) * 0.95
        
    return y_norm

def record_from_microphone(output_path: Path):
    print(SCRIPT_TEXT)
    input("Press [ENTER] when you are ready to record...")
    
    print("\nStarting in:")
    for count in [3, 2, 1]:
        print(f"   [{count}]...")
        time.sleep(1.0)
    
    print("\n>>> RECORDING NOW! Read the script above clearly! <<<")
    try:
        raw_audio = sd.rec(
            int(RECORD_DURATION * TARGET_SAMPLE_RATE),
            samplerate=TARGET_SAMPLE_RATE,
            channels=1,
            dtype='float32'
        )
        for sec in range(int(RECORD_DURATION)):
            time.sleep(1.0)
            elapsed = sec + 1
            remaining = int(RECORD_DURATION) - elapsed
            print(f"    Elapsed: {elapsed:02d}s | Remaining: {remaining:02d}s", end="\r")
        sd.wait()
        print("\n[INFO] Recording completed. Processing mastering pipeline...")
    except Exception as e:
        print(f"\n[ERROR] Microphone recording failed: {e}")
        return False

    y_clean = raw_audio.flatten()
    y_mastered = studio_master_audio(y_clean, TARGET_SAMPLE_RATE)
    
    sf.write(str(output_path), y_mastered, TARGET_SAMPLE_RATE, subtype='PCM_16')
    print(f"[SUCCESS] Mastered reference audio saved to:\n   {output_path.resolve()}")
    return True

def process_existing_file(input_path: Path, output_path: Path):
    """If user recorded on iPhone / external mic, import and master it."""
    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path}")
        return False
    print(f"\n[INFO] Importing external audio: {input_path}")
    y, sr = librosa.load(str(input_path), sr=TARGET_SAMPLE_RATE, mono=True)
    y_mastered = studio_master_audio(y, TARGET_SAMPLE_RATE)
    sf.write(str(output_path), y_mastered, TARGET_SAMPLE_RATE, subtype='PCM_16')
    print(f"[SUCCESS] Mastered reference audio saved to:\n   {output_path.resolve()}")
    return True

def main():
    import argparse
    parser = argparse.ArgumentParser(description="VoiceStudio-Edge Studio Reference Recorder")
    parser.add_argument("--name", type=str, default="xiaotian", help="Speaker name (default: xiaotian)")
    parser.add_argument("--import-file", type=str, default=None, help="Import an existing recording (e.g. from phone)")
    args = parser.parse_args()

    out_file = OUTPUT_DIR / f"{args.name}_reference.wav"

    if args.import_file:
        success = process_existing_file(Path(args.import_file), out_file)
    else:
        success = record_from_microphone(out_file)

    if success:
        # Also sync to default data/reference.wav for instant system-wide fallback
        try:
            import shutil
            shutil.copy2(str(out_file), str(ROOT_DIR / "data" / "reference.wav"))
        except Exception:
            pass

        print("\n================================================================================")
        print("  Voice Asset Successfully Mastered!")
        print(f"  Target Path:  {out_file.resolve()}")
        print(f"  Default Path: {(ROOT_DIR / 'data' / 'reference.wav').resolve()}")
        print("  Format: 24,000 Hz, 16-bit Mono PCM, -18 dB RMS Normalized")
        print("================================================================================")

        # Run CVCG Biometric Consent Gate verification
        print("\n[CVCG Gate] Running legal passphrase & biometric verification...")
        from core.security.consent_guard import DualFactorBiometricGuard
        guard = DualFactorBiometricGuard.get_instance()
        is_auth, msg, meta = guard.verify_reference_audio(out_file)
        if is_auth:
            print("\n>>> [PASSED] Voice Asset Successfully Authorized for XTTS-v2! <<<")
            print(f"    Passphrase Similarity: {meta.get('phrase_similarity', 1.0):.2f} >= {guard.phrase_threshold:.2f}")
            print(f"    Biometric Similarity:  {meta.get('biometric_similarity', 1.0):.3f} >= {guard.bio_threshold:.2f}")
            print(f"    Session SHA-256:       {meta.get('sha256', '')[:16]}... (Cached)")
        else:
            print(f"\n>>> [NOTICE] Consent Gate Result: {msg} <<<")
            print("    If this is your personal studio asset, you can also pre-authorize it directly.")

if __name__ == "__main__":
    main()
