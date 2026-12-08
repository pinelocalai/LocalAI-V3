"""
Process-wide concurrency guards for LocalAI_V3.

These locks only SERIALIZE access to shared native resources (CUDA TTS models,
PortAudio recording). They never change any algorithm, parameter, or output.

Why: XTTS / F5-TTS / PortAudio are not thread-safe. When the main window, the
streaming TTS queue, and the script rehearsal deck touch them at the same time
(e.g. right after stopping one feature and starting another), the process can
die with a native access violation (0xC0000005) that Python cannot catch.
"""
from __future__ import annotations

import threading
import time

# Serializes every TTS model inference call (XTTS-v2 and F5-TTS).
GPU_TTS_LOCK = threading.RLock()

# Serializes PortAudio stream management (Pa_StartStream, Pa_StopStream, Pa_CloseStream).
# Prevents concurrent C calls into PortAudio that trigger 0xc0000374 Windows heap corruption.
PORTAUDIO_LOCK = threading.RLock()


def safe_sd_stop() -> None:
    """
    Process-wide thread-safe PortAudio stream stop and cleanup.
    Serializes all stream stop/close operations to prevent concurrent Pa_CloseStream
    calls that cause Windows heap corruption (0xc0000374).
    """
    with PORTAUDIO_LOCK:
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass


def safe_sd_play(audio, samplerate, device=None, **kwargs) -> None:
    """
    Process-wide thread-safe PortAudio playback initiation.
    Prevents race conditions between stream initialization and stream termination.
    """
    with PORTAUDIO_LOCK:
        try:
            import sounddevice as sd
            if device is not None:
                sd.play(audio, samplerate=samplerate, device=device, **kwargs)
            else:
                sd.play(audio, samplerate=samplerate, **kwargs)
        except Exception:
            pass


def safe_close_stream(stream) -> None:
    """
    Process-wide thread-safe stream stop and close for explicit Stream objects.
    """
    if stream is None:
        return
    with PORTAUDIO_LOCK:
        try:
            stream.stop()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass


def wait_for_recording(seconds: float, grace: float = 1.5) -> None:
    """
    Non-blocking replacement for ``sd.wait()`` after ``sd.rec()``.

    ``sd.wait()`` blocks inside PortAudio; if another thread calls ``sd.stop()``
    meanwhile, WASAPI can raise an access violation. Polling the stream state
    in short slices returns cleanly when the stream finishes or is stopped.
    The recorded samples are identical to the ``sd.wait()`` version.
    """
    import sounddevice as sd

    deadline = time.monotonic() + float(seconds) + float(grace)
    # Give the stream a moment to become active
    time.sleep(0.05)
    while time.monotonic() < deadline:
        try:
            stream = sd.get_stream()
            if stream is None or not stream.active:
                return
        except Exception:
            return
        time.sleep(0.02)
