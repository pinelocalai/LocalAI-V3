"""
Prepare Emotional Voice References for LocalStudio.

Generates 5 distinct emotional reference audio profiles from a baseline reference.wav:
1. neutral: Flat, natural studio baseline.
2. intense: Elevated pitch (+2.0 semitones), harmonic presence boost, increased energy.
3. whisper: Intimate breathiness, high-shelf air boost, subtle low-cut, gentle dynamic compression.
4. sorrow: Descending cadence, slightly lower pitch (-1.0 semitone), softer attack.
5. authoritative: Lower fundamental frequency (-2.0 semitones), chest resonance, firm transient attack.

Actors or voice directors can also directly record or place their own 8-second
emotional WAV recordings into data/voices/ to replace these seeds.
"""

from __future__ import annotations

import math
from pathlib import Path
import librosa
import numpy as np
import scipy.signal as signal
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
VOICES_DIR = DATA_DIR / "voices"
BASE_REF = DATA_DIR / "reference.wav"


def safe_normalize(audio: np.ndarray, peak: float = 0.92) -> np.ndarray:
    max_val = np.max(np.abs(audio))
    if max_val > 1e-5:
        return audio * (peak / max_val)
    return audio


def apply_eq(audio: np.ndarray, sr: int, low_gain_db: float = 0.0, high_gain_db: float = 0.0) -> np.ndarray:
    """Simple high/low shelf filtering via biquad / butterworth filters."""
    nyquist = sr / 2.0
    out = audio.copy()

    # Low shelf / cut
    if abs(low_gain_db) > 0.5:
        cutoff = 250.0 / nyquist
        b, a = signal.butter(1, cutoff, btype="lowpass")
        low_band = signal.lfilter(b, a, audio)
        scale = 10.0 ** (low_gain_db / 20.0)
        out = (out - low_band) + low_band * scale

    # High shelf / boost
    if abs(high_gain_db) > 0.5:
        cutoff = 4000.0 / nyquist
        b, a = signal.butter(1, cutoff, btype="highpass")
        high_band = signal.lfilter(b, a, audio)
        scale = 10.0 ** (high_gain_db / 20.0)
        out = out + high_band * (scale - 1.0)

    return out


def generate_emotional_profiles() -> dict[str, Path]:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)

    if not BASE_REF.exists():
        raise FileNotFoundError(f"Baseline reference voice not found at: {BASE_REF}")

    print(f"[VoiceBank] Reading baseline reference: {BASE_REF}")
    y, sr = sf.read(str(BASE_REF), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    results: dict[str, Path] = {}

    # 1. NEUTRAL: Pure studio baseline
    path_neutral = VOICES_DIR / "reference_neutral.wav"
    sf.write(str(path_neutral), safe_normalize(y), sr)
    results["neutral"] = path_neutral
    print(f"  [OK] Created: {path_neutral.name} (Baseline Studio Standard)")

    # 2. INTENSE: +2.2 semitones pitch, high-mid presence boost, firm dynamics
    path_intense = VOICES_DIR / "reference_intense.wav"
    y_intense = librosa.effects.pitch_shift(y, sr=sr, n_steps=2.2)
    y_intense = apply_eq(y_intense, sr, low_gain_db=-1.5, high_gain_db=3.5)
    # Subtle non-linear saturation for dramatic tension
    y_intense = np.tanh(y_intense * 1.35)
    sf.write(str(path_intense), safe_normalize(y_intense), sr)
    results["intense"] = path_intense
    print(f"  [OK] Created: {path_intense.name} (Intense / High-Stakes Conflict)")

    # 3. WHISPER: Gentle low-cut, +5dB high air resonance, breathy dynamic compression
    path_whisper = VOICES_DIR / "reference_whisper.wav"
    y_whisper = apply_eq(y, sr, low_gain_db=-6.0, high_gain_db=5.5)
    # Soft dynamic compression
    y_whisper = np.sign(y_whisper) * (np.abs(y_whisper) ** 0.8)
    sf.write(str(path_whisper), safe_normalize(y_whisper, peak=0.75), sr)
    results["whisper"] = path_whisper
    print(f"  [OK] Created: {path_whisper.name} (Whisper / Subtext & Intimacy)")

    # 4. SORROW: -1.2 semitone pitch, slight softening of highs, poignant descending tone
    path_sorrow = VOICES_DIR / "reference_sorrow.wav"
    y_sorrow = librosa.effects.pitch_shift(y, sr=sr, n_steps=-1.2)
    y_sorrow = apply_eq(y_sorrow, sr, low_gain_db=1.5, high_gain_db=-2.5)
    sf.write(str(path_sorrow), safe_normalize(y_sorrow, peak=0.85), sr)
    results["sorrow"] = path_sorrow
    print(f"  [OK] Created: {path_sorrow.name} (Sorrow / Melodramatic Heartbreak)")

    # 5. AUTHORITATIVE: -2.0 semitone pitch shift, chest resonance boost, commanding attack
    path_authoritative = VOICES_DIR / "reference_authoritative.wav"
    y_auth = librosa.effects.pitch_shift(y, sr=sr, n_steps=-2.0)
    y_auth = apply_eq(y_auth, sr, low_gain_db=3.5, high_gain_db=0.5)
    sf.write(str(path_authoritative), safe_normalize(y_auth, peak=0.95), sr)
    results["authoritative"] = path_authoritative
    print(f"  [OK] Created: {path_authoritative.name} (Authoritative / Commanding Director)")

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("  LocalStudio: Emotional Voice Bank Generator")
    print("=" * 60)
    generated = generate_emotional_profiles()
    print(f"\nSuccessfully generated {len(generated)} emotional voice profiles in {VOICES_DIR}")
