from __future__ import annotations

import queue
import threading
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core.runtime_guard import safe_sd_play, safe_sd_stop


class TTSQueue:
    """
    Pipelined dual-worker TTS queue.

    Architecture:
        LLM stream → _text_queue
                        ↓
                [Worker-1: _synth_thread]   ← GPU synthesis (XTTS)
                        ↓ (audio numpy array)
                   _audio_queue
                        ↓
               [Worker-2: _playback_thread] ← CPU playback (sounddevice)

    While sentence 1 is playing, sentence 2 is already being synthesized
    on the GPU.  This eliminates the ~2-3 s dead silence gap between
    consecutive spoken sentences.

    Both workers shut down gracefully when:
      - close() is called (drain + finish), or
      - stop() is called (interrupt immediately).
    """

    # Sentinel objects for clean shutdown
    _SYNTH_POISON  = object()
    _PLAY_POISON   = object()

    def __init__(
        self,
        xtts,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.xtts      = xtts
        self.on_status = on_status

        # Text items: (text, speaker_wav, speed, temperature) | _SYNTH_POISON
        self._text_queue:  queue.Queue = queue.Queue()
        # Audio items:  (audio_np, sample_rate) | _PLAY_POISON
        self._audio_queue: queue.Queue = queue.Queue(maxsize=3)   # back-pressure

        self._stop_event = threading.Event()
        self._synth_thread:   threading.Thread | None = None
        self._playback_thread: threading.Thread | None = None

        self._started = False
        self._closed  = False

        # Temp directory for per-sentence wav files (avoids file-handle races)
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="localai_tts_"))

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        if self._started:
            return

        self._started = True

        self._synth_thread = threading.Thread(
            target=self._run_synth,
            name="LocalAI-TTSSynth",
            daemon=True,
        )
        self._playback_thread = threading.Thread(
            target=self._run_playback,
            name="LocalAI-TTSPlay",
            daemon=True,
        )

        self._synth_thread.start()
        self._playback_thread.start()

    def put(
        self,
        text: str,
        speaker_wav: Any | None = None,
        speed: float = 1.0,
        temperature: float = 0.65,
    ) -> None:
        text = str(text or "").strip()

        if not text:
            return
        if self._stop_event.is_set() or self._closed:
            return
        if not self._started:
            self.start()

        self._text_queue.put((text, speaker_wav, float(speed), float(temperature)))

    def close(self) -> None:
        """Signal end-of-stream.  Workers will drain then shut down."""
        if self._closed:
            return
        self._closed = True
        self._text_queue.put(self._SYNTH_POISON)

    def stop(self) -> None:
        """Interrupt immediately and discard everything pending."""
        self._stop_event.set()
        self._closed = True

        if hasattr(self, "_active_stream") and self._active_stream is not None:
            try:
                self._active_stream.stop()
            except Exception:
                pass

        safe_sd_stop()

        # Drain queues so workers unblock
        self._drain(self._text_queue)
        self._drain(self._audio_queue)

        # Push poisons so blocking .get() in each worker returns
        try:
            self._text_queue.put_nowait(self._SYNTH_POISON)
        except Exception:
            pass
        try:
            self._audio_queue.put_nowait(self._PLAY_POISON)
        except Exception:
            pass

    def wait_until_done(self, timeout: float | None = None) -> None:
        """Block until both worker threads have finished and hardware audio has drained."""
        if self._synth_thread is not None and self._synth_thread.is_alive():
            self._synth_thread.join(timeout=timeout)
        if self._playback_thread is not None and self._playback_thread.is_alive():
            self._playback_thread.join(timeout=timeout)
        # Hardware acoustic drain: guarantee speaker physical DAC buffers have completely stopped
        time.sleep(0.1)

    # ------------------------------------------------------------------ #
    #  Worker 1: Synthesis                                                 #
    # ------------------------------------------------------------------ #

    def _run_synth(self) -> None:
        idx = 0
        while not self._stop_event.is_set():
            item = self._text_queue.get()

            try:
                if item is self._SYNTH_POISON:
                    break

                if not isinstance(item, tuple):
                    continue

                text, spk_wav, spd, temp = item
                text = text.strip()
                if not text:
                    continue

                self._emit_status("🧠 Synthesizing...")

                # Write to a unique temp file per sentence
                out_path = self._tmp_dir / f"sent_{idx:04d}.wav"
                idx += 1

                try:
                    self.xtts.synthesize_to_file(
                        text=text,
                        output_path=out_path,
                        play_audio=False,          # ← do NOT block here
                        speaker_wav=spk_wav,
                        speed=spd,
                        temperature=temp,
                    )

                    # Load audio and push to playback queue
                    audio_np, sr = self._load_wav(out_path)
                    if audio_np is not None:
                        self._audio_queue.put((audio_np, sr))

                except Exception as exc:
                    self._emit_status(f"Synthesis error: {exc}")

            except Exception as exc:
                self._emit_status(f"TTS synth worker error: {exc}")
            finally:
                try:
                    self._text_queue.task_done()
                except Exception:
                    pass

        # Tell playback thread to stop after draining
        try:
            self._audio_queue.put(self._PLAY_POISON)
        except Exception:
            pass

        self._emit_status("Synthesis worker done.")

    # ------------------------------------------------------------------ #
    #  Worker 2: Playback                                                  #
    # ------------------------------------------------------------------ #

    def _run_playback(self) -> None:
        import sounddevice as sd
        from core.audio_utils import get_optimal_playback_device, resample_to_device

        # Same output path as normal dialogue (play_clean_audio): one sd.play()
        # per sentence on the WASAPI device. Persistent blocking streams were
        # producing harsh/buzzy output while the GPU synth thread was busy.
        dev_idx, dev_sr = get_optimal_playback_device()
        has_played_any = False

        while not self._stop_event.is_set():
            item = self._audio_queue.get()

            try:
                if item is self._PLAY_POISON:
                    break

                if not isinstance(item, tuple):
                    continue

                audio_np, sr = item
                if audio_np is None or len(audio_np) == 0:
                    continue

                self._emit_status("🔊 Speaking...")
                if has_played_any:
                    # Natural subtle pause between consecutive sentences
                    if self._stop_event.wait(0.12):
                        break

                ready = resample_to_device(audio_np, orig_sr=sr, target_sr=dev_sr)
                try:
                    safe_sd_play(ready, samplerate=dev_sr, device=dev_idx)
                except Exception:
                    safe_sd_play(audio_np, samplerate=sr)
                    ready = audio_np
                    dev_play_sr = sr
                else:
                    dev_play_sr = dev_sr

                # Wait in short slices so stop() can interrupt instantly, but NEVER break prematurely
                dur = len(ready) / float(dev_play_sr)
                deadline = time.monotonic() + dur + 0.12
                min_wait = time.monotonic() + dur * 0.95

                while time.monotonic() < deadline:
                    if self._stop_event.wait(0.02):
                        break
                    now = time.monotonic()
                    # Only check stream.active when we are near the end of actual audio duration
                    if now >= min_wait:
                        try:
                            stream = sd.get_stream()
                            if not stream.active:
                                break
                        except Exception:
                            pass

                if self._stop_event.is_set():
                    break
                has_played_any = True

            except Exception as exc:
                self._emit_status(f"Playback error: {exc}")
            finally:
                try:
                    self._audio_queue.task_done()
                except Exception:
                    pass

        safe_sd_stop()
        self._emit_status("Playback worker done.")

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_wav(path: Path):
        """Load a wav file as (numpy_array, sample_rate) or (None, 0) on error."""
        try:
            import soundfile as sf
            import numpy as np
            audio, sr = sf.read(str(path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            return np.asarray(audio, dtype="float32"), int(sr)
        except Exception:
            return None, 0

    @staticmethod
    def _drain(q: queue.Queue) -> None:
        while True:
            try:
                q.get_nowait()
                q.task_done()
            except (queue.Empty, Exception):
                break

    def _emit_status(self, text: str) -> None:
        if self.on_status is None:
            return
        try:
            self.on_status(str(text))
        except Exception:
            pass
