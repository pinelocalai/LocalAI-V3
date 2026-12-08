from __future__ import annotations

import queue
import time
from pathlib import Path
from typing import Callable

import numpy as np
import sounddevice as sd
import soundfile as sf

from core.runtime_guard import PORTAUDIO_LOCK, safe_close_stream


class EnergyVADRecorder:
    """
    Lightweight local VAD recorder.

    No extra dependency.
    Uses microphone RMS energy to detect:
    - speech start
    - speech end
    """

    def __init__(
        self,
        root_dir: Path,
        sample_rate: int = 16000,
        block_ms: int = 30,
        start_threshold: float = 0.012,
        end_threshold: float = 0.007,
        silence_end_seconds: float = 0.80,
        pre_roll_seconds: float = 0.35,
        min_record_seconds: float = 0.40,
        max_record_seconds: float = 25.0,
        no_speech_timeout: float = 8.0,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.sample_rate = sample_rate
        self.block_ms = block_ms

        self.start_threshold = start_threshold
        self.end_threshold = end_threshold

        self.silence_end_seconds = silence_end_seconds
        self.pre_roll_seconds = pre_roll_seconds
        self.min_record_seconds = min_record_seconds
        self.max_record_seconds = max_record_seconds
        self.no_speech_timeout = no_speech_timeout

        self.temp_dir = self.root_dir / "data" / "temp"
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        self.output_path = self.temp_dir / "question_auto.wav"

    def record_auto_stop(
        self,
        output_path: Path | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Path | None:
        output_path = Path(output_path) if output_path else self.output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Allow audio hardware buffers and room reverberation to settle cleanly
        time.sleep(0.20)

        from core.audio_utils import get_optimal_recording_device
        rec_dev, rec_sr = get_optimal_recording_device()
        rec_sr = int(rec_sr or 48000)

        # Audio frame queue for non-blocking capture
        audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=300)

        def audio_callback(indata, frames, time_info, status):
            if status:
                pass
            try:
                audio_q.put_nowait(indata.copy())
            except queue.Full:
                pass

        # Device fallback chain: prioritized WASAPI -> system default 16k -> system default 48k
        candidates = [
            (rec_dev, rec_sr),
            (None, 16000),
            (None, 48000),
            (None, 44100),
        ]

        stream = None
        actual_dev = None
        actual_sr = 16000
        block_size = int(actual_sr * self.block_ms / 1000)

        for dev_cand, sr_cand in candidates:
            try:
                b_size = int(sr_cand * self.block_ms / 1000)
                kwargs = {
                    "samplerate": sr_cand,
                    "channels": 1,
                    "dtype": "float32",
                    "blocksize": b_size,
                    "callback": audio_callback,
                }
                if dev_cand is not None and dev_cand >= 0:
                    kwargs["device"] = dev_cand

                with PORTAUDIO_LOCK:
                    test_stream = sd.InputStream(**kwargs)
                    test_stream.start()
                stream = test_stream
                actual_dev = dev_cand
                actual_sr = sr_cand
                block_size = b_size
                break
            except Exception as stream_err:
                print(f"[VAD][WARN] InputStream candidate (dev={dev_cand}, sr={sr_cand}) failed: {stream_err}. Retrying fallback...")
                stream = None

        if stream is None:
            try:
                actual_sr = 16000
                block_size = int(actual_sr * self.block_ms / 1000)
                with PORTAUDIO_LOCK:
                    stream = sd.InputStream(
                        samplerate=actual_sr,
                        channels=1,
                        dtype="float32",
                        blocksize=block_size,
                        callback=audio_callback,
                    )
                    stream.start()
            except Exception as fatal_err:
                print(f"[VAD][ERROR] All InputStream candidates failed: {fatal_err}")
                return None

        pre_roll_blocks = max(1, int(self.pre_roll_seconds / (self.block_ms / 1000)))
        silence_end_blocks = max(1, int(self.silence_end_seconds / (self.block_ms / 1000)))

        pre_roll_buffer: list[np.ndarray] = []
        recorded_blocks: list[np.ndarray] = []

        started = False
        silent_blocks = 0
        ambient_samples: list[float] = []

        dyn_start = self.start_threshold
        dyn_end = self.end_threshold

        start_time = time.perf_counter()
        speech_start_time: float | None = None

        print(f"[VAD] Auto recording active (dev={actual_dev}, sr={actual_sr}).")
        print(f"[VAD] Listening for speech. Silence timeout: {self.silence_end_seconds:.1f}s.")

        try:
            while True:
                if should_stop and should_stop():
                    print("[VAD] Stop requested by caller.")
                    break

                try:
                    block = audio_q.get(timeout=0.08)
                except queue.Empty:
                    if time.perf_counter() - start_time >= self.no_speech_timeout:
                        print(f"[VAD] Stream timeout ({self.no_speech_timeout:.1f}s). Exiting listen.")
                        break
                    continue

                audio = np.asarray(block, dtype=np.float32).reshape(-1)
                rms = float(np.sqrt(np.mean(audio * audio) + 1e-12))
                elapsed = time.perf_counter() - start_time

                if not started:
                    # Dynamically learn room / fan noise floor from first few silent frames
                    if len(ambient_samples) < 8:
                        ambient_samples.append(rms)
                        ambient_floor = float(np.median(ambient_samples))
                        dyn_start = max(0.007, ambient_floor * 2.2 + 0.003)
                        dyn_end = max(0.0035, ambient_floor * 1.3 + 0.0015)

                    pre_roll_buffer.append(audio)
                    if len(pre_roll_buffer) > pre_roll_blocks:
                        pre_roll_buffer.pop(0)

                    if rms >= dyn_start:
                        started = True
                        speech_start_time = time.perf_counter()
                        recorded_blocks.extend(pre_roll_buffer)
                        recorded_blocks.append(audio)
                        print(f"[VAD] Speech detected. rms={rms:.5f} (threshold={dyn_start:.5f})")

                    # If no speech detected within no_speech_timeout, cleanly exit
                    if elapsed >= self.no_speech_timeout:
                        print(f"[VAD] No speech detected within {self.no_speech_timeout:.1f}s.")
                        break
                else:
                    recorded_blocks.append(audio)

                    speech_elapsed = (
                        time.perf_counter() - speech_start_time
                        if speech_start_time is not None
                        else 0.0
                    )

                    if rms < dyn_end:
                        silent_blocks += 1
                    else:
                        silent_blocks = 0

                    enough_speech = speech_elapsed >= self.min_record_seconds
                    enough_silence = silent_blocks >= silence_end_blocks

                    if enough_speech and enough_silence:
                        print("[VAD] Silence detected. Stop recording.")
                        break

                    if elapsed >= self.max_record_seconds:
                        print("[VAD] Max recording time reached. Stop recording.")
                        break
        finally:
            safe_close_stream(stream)

        if should_stop and should_stop():
            print("[VAD] Recording aborted by caller stop request.")
            return None

        if not recorded_blocks or not started:
            print("[VAD] No clear speech detected. Returning None.")
            return None

        audio_out = np.concatenate(recorded_blocks).astype(np.float32)
        # Preserve 100% native hardware acoustic fidelity (no Python-level FIR filtering loss).
        # Faster-Whisper uses native high-precision sinc resampler internally.
        audio_out = self._safe_normalize(audio_out, sr=actual_sr)
        sf.write(str(output_path), audio_out, actual_sr)

        seconds = len(audio_out) / float(actual_sr)
        print(f"[VAD] Saved native audio ({actual_sr}Hz): {output_path} | Duration: {seconds:.2f}s")
        return output_path

    def _safe_normalize(self, audio: np.ndarray, sr: int = 48000, peak: float = 0.90) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)
        if audio.size == 0:
            return audio

        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

        # Remove DC bias cleanly
        audio = audio - float(np.mean(audio))

        # Subtle 1.5ms micro-fade (prevents DAC step pops without eating initial/trailing consonants)
        fade_len = min(int(sr * 0.0015), len(audio) // 8)
        if fade_len > 0:
            fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
            fade_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
            audio[:fade_len] *= fade_in
            audio[-fade_len:] *= fade_out

        max_abs = float(np.max(np.abs(audio)))
        if max_abs > 1e-6:
            audio = audio / max_abs * peak

        return np.clip(audio, -1.0, 1.0).astype(np.float32)