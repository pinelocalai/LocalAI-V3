"""
Audio Processing & Hardware Playback Utilities for LocalStudio.

Solves:
1. High-frequency electrical pops / clicks / DC offset transients at sentence boundaries.
2. Windows MME legacy driver latency and buffer underruns by prioritizing Windows WASAPI.
3. Sample rate mismatch (24000 Hz XTTS -> 48000 Hz hardware DAC) via high-quality polyphase upsampling.
4. Continuous, seamless playback across consecutive sentences without audio stream teardown/recreation gaps.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal
import sounddevice as sd
import soundfile as sf

from core.runtime_guard import PORTAUDIO_LOCK, safe_close_stream, safe_sd_play, safe_sd_stop


def clean_speech_waveform(
    audio: np.ndarray,
    sr: int = 24000,
    fade_ms: float = 12.0,
    peak: float = 0.85,
) -> np.ndarray:
    """
    Cleans synthesized speech audio:
    - Removes DC bias (centers waveform strictly around 0.0)
    - Applies smooth cosine/Hann fade-in and fade-out to prevent step-function inductive clicks
    - Normalizes to target peak amplitude with hard clipping protection
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return audio

    # Remove any NaN or Inf
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

    if audio.ndim > 1:
        audio = np.squeeze(audio)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # 1. DC Offset Removal
    audio = audio - float(np.mean(audio))

    # 2. Trim trailing low-energy babble, breathing, and hallucinated mumbling artifacts
    min_keep_samples = int(sr * 0.4)
    if len(audio) > min_keep_samples:
        win_size = int(sr * 0.04)
        peak_amp = float(np.max(np.abs(audio)))
        if peak_amp > 1e-4:
            cutoff_thresh = max(1e-4, peak_amp * 0.015)
            last_idx = len(audio)
            for i in range(len(audio) - win_size, min_keep_samples, -win_size):
                frame = audio[i : i + win_size]
                if np.max(np.abs(frame)) > cutoff_thresh:
                    # Keep 240ms of natural release decay so trailing consonants are never clipped
                    last_idx = min(len(audio), i + win_size + int(sr * 0.24))
                    break
            audio = audio[:last_idx]

    # 3. Smooth Hann Fade-in and Fade-out (prevents DAC step clicks)
    fade_len = int(sr * (fade_ms / 1000.0))
    if len(audio) > fade_len * 2 and fade_len > 0:
        fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
        fade_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
        audio[:fade_len] *= fade_in
        audio[-fade_len:] *= fade_out

    # 4. Loudness normalisation on voiced frames (consistent level chunk-to-chunk).
    #    Pure peak normalisation made every chunk's loudest sample hit `peak`:
    #    a quiet chunk got boosted several-fold, and a chunk with a single XTTS
    #    glitch spike was scaled around that spike -> audible jumps / harshness.
    audio = _normalise_speech_loudness(audio, sr=sr)

    # 5. Soft-knee limiter: transparent below the knee, smoothly saturates
    #    spikes instead of hard-clipping them into square-wave distortion.
    return _soft_limit(audio, ceiling=float(peak)).astype(np.float32)


_TARGET_SPEECH_RMS = 0.12   # ≈ -18.4 dBFS on voiced frames
_MIN_GAIN = 0.35
_MAX_GAIN = 2.5             # never amplify a chunk more than ~+8 dB


def _normalise_speech_loudness(audio: np.ndarray, sr: int = 24000) -> np.ndarray:
    if audio.size == 0:
        return audio
    frame = max(1, int(sr * 0.02))
    n_frames = len(audio) // frame
    if n_frames < 3:
        speech_rms = float(np.sqrt(np.mean(audio * audio) + 1e-12))
    else:
        frames = audio[: n_frames * frame].reshape(n_frames, frame)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        voiced = frame_rms[frame_rms > float(np.max(frame_rms)) * 0.1]
        if voiced.size == 0:
            voiced = frame_rms
        speech_rms = float(np.sqrt(np.mean(voiced * voiced)))
    if speech_rms < 1e-5:
        return audio
    gain = float(np.clip(_TARGET_SPEECH_RMS / speech_rms, _MIN_GAIN, _MAX_GAIN))
    return audio * gain


def _soft_limit(audio: np.ndarray, ceiling: float = 0.89, knee: float = 0.65) -> np.ndarray:
    ceiling = float(min(max(ceiling, 0.1), 0.99))
    threshold = ceiling * knee
    span = ceiling - threshold
    mag = np.abs(audio)
    over = mag > threshold
    if not np.any(over):
        return audio
    out = audio.copy()
    out[over] = np.sign(audio[over]) * (threshold + span * np.tanh((mag[over] - threshold) / span))
    return out


def get_optimal_playback_device() -> tuple[int | None, int]:
    """
    Discovers the optimal audio output device on Windows (prioritizing WASAPI for lowest latency
    and direct hardware clock access, bypassing legacy MME resampler).
    Returns (device_index, native_sample_rate).
    """
    try:
        hostapis = sd.query_hostapis()
        wasapi_idx = None
        for i, h in enumerate(hostapis):
            if "wasapi" in h.get("name", "").lower():
                wasapi_idx = i
                break

        if wasapi_idx is not None:
            default_out = hostapis[wasapi_idx].get("default_output_device", -1)
            if default_out >= 0:
                dev_info = sd.query_devices(default_out)
                sr = int(dev_info.get("default_samplerate", 48000))
                return default_out, sr
    except Exception:
        pass

    # Fallback to standard default device
    try:
        def_dev = sd.default.device[1] if sd.default.device[1] is not None and sd.default.device[1] >= 0 else 0
        info = sd.query_devices(def_dev) if def_dev >= 0 else None
        sr = int(info.get("default_samplerate", 48000)) if info else 48000
        return def_dev, sr
    except Exception:
        return None, 48000


def get_optimal_recording_device() -> tuple[int | None, int]:
    """
    Discovers the optimal audio recording input device on Windows (matching the output hostapi
    WASAPI for ultra-low latency and zero hostapi endpoint conflicts).
    Returns (device_index, native_sample_rate).
    """
    try:
        hostapis = sd.query_hostapis()
        wasapi_idx = None
        for i, h in enumerate(hostapis):
            if "wasapi" in h.get("name", "").lower():
                wasapi_idx = i
                break

        if wasapi_idx is not None:
            default_in = hostapis[wasapi_idx].get("default_input_device", -1)
            if default_in >= 0:
                dev_info = sd.query_devices(default_in)
                sr = int(dev_info.get("default_samplerate", 48000))
                return default_in, sr
    except Exception:
        pass

    try:
        def_dev = sd.default.device[0] if sd.default.device[0] is not None and sd.default.device[0] >= 0 else 0
        info = sd.query_devices(def_dev) if def_dev >= 0 else None
        sr = int(info.get("default_samplerate", 16000)) if info else 16000
        return def_dev, sr
    except Exception:
        return None, 16000


def resample_to_device(
    audio: np.ndarray,
    orig_sr: int = 24000,
    target_sr: int = 48000,
) -> np.ndarray:
    """
    High-fidelity polyphase resampler:
    Matches DAC hardware clocks without aliasing or quantization jitter.
    """
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32)

    # Exact 2:1 upsampling (24000 -> 48000)
    if orig_sr == 24000 and target_sr == 48000:
        out = scipy.signal.resample_poly(audio, 2, 1)
    # Common 24000 -> 44100 conversion
    elif orig_sr == 24000 and target_sr == 44100:
        out = scipy.signal.resample_poly(audio, 147, 80)
    else:
        num_target = int(len(audio) * target_sr / orig_sr)
        out = scipy.signal.resample(audio, num_target)
    # Interpolation filters can overshoot between samples; keep DAC headroom.
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def play_clean_audio(
    audio_or_path: np.ndarray | str | Path,
    sr: int = 24000,
    blocking: bool = True,
    stop_event: threading.Event | None = None,
) -> None:
    """
    Plays clean audio directly through the optimal WASAPI device.
    Eliminates driver crackles, DC pops, and stream initialization pauses.
    Uses non-deadlocking sliced polling so audio interruption from another thread never freezes.
    """
    if isinstance(audio_or_path, (str, Path)):
        p = Path(audio_or_path)
        if not p.exists():
            return
        data, read_sr = sf.read(str(p), dtype="float32")
        sr = int(read_sr)
    else:
        data = np.asarray(audio_or_path, dtype=np.float32)

    clean_data = clean_speech_waveform(data, sr=sr)
    dev_idx, dev_sr = get_optimal_playback_device()
    ready_audio = resample_to_device(clean_data, orig_sr=sr, target_sr=dev_sr)

    try:
        safe_sd_play(ready_audio, samplerate=dev_sr, device=dev_idx)
    except Exception:
        safe_sd_play(clean_data, samplerate=sr)
        dev_sr = sr
        ready_audio = clean_data

    if blocking:
        dur = len(ready_audio) / float(dev_sr)
        deadline = time.monotonic() + dur + 0.15
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                safe_sd_stop()
                break
            time.sleep(0.02)
            try:
                stream = sd.get_stream()
                if not stream.active:
                    break
            except Exception:
                pass


class SeamlessAudioStream:
    """
    Persistent continuous audio playback stream.
    Keeps the PortAudio WASAPI hardware stream open between sentences:
    - Completely eliminates device close/open overhead (0ms gap between sentences)
    - Eliminates electrical click/pop from DAC standby power cycles
    - Provides smooth, continuous dialogue playback
    """

    def __init__(self) -> None:
        self.dev_idx, self.dev_sr = get_optimal_playback_device()
        self._stream: sd.OutputStream | None = None
        self._lock = threading.Lock()
        self._is_active = False

    def start(self) -> None:
        with self._lock:
            if self._stream is not None and self._stream.active:
                return
            with PORTAUDIO_LOCK:
                try:
                    self._stream = sd.OutputStream(
                        device=self.dev_idx,
                        samplerate=self.dev_sr,
                        channels=1,
                        dtype="float32",
                    )
                    self._stream.start()
                    self._is_active = True
                except Exception:
                    # Fallback to default device if specific WASAPI fails
                    try:
                        self._stream = sd.OutputStream(
                            samplerate=self.dev_sr,
                            channels=1,
                            dtype="float32",
                        )
                        self._stream.start()
                        self._is_active = True
                    except Exception:
                        self._stream = None
                        self._is_active = False

    def write(self, audio: np.ndarray, sr: int = 24000) -> None:
        """Resample and write an audio chunk seamlessly to the active hardware stream."""
        if not self._is_active or self._stream is None:
            self.start()

        if self._stream is None:
            return

        resampled = resample_to_device(audio, orig_sr=sr, target_sr=self.dev_sr)
        chunk = resampled.reshape(-1, 1)

        try:
            self._stream.write(chunk)
        except Exception:
            pass

    def write_pause(self, seconds: float = 0.08) -> None:
        """Write smooth silence buffer between dialogue sentences to maintain natural cadence."""
        if not self._is_active or self._stream is None or seconds <= 0:
            return
        num_zeros = int(self.dev_sr * seconds)
        silence = np.zeros((num_zeros, 1), dtype=np.float32)
        try:
            self._stream.write(silence)
        except Exception:
            pass

    def stop(self) -> None:
        """Immediately abort playback and flush hardware buffers."""
        with self._lock:
            if self._stream is not None:
                safe_close_stream(self._stream)
                self._stream = None
            self._is_active = False

    def drain_and_close(self) -> None:
        """Gracefully allow buffers to finish and close stream."""
        with self._lock:
            if self._stream is not None:
                safe_close_stream(self._stream)
                self._stream = None
            self._is_active = False
