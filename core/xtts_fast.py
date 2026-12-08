from __future__ import annotations

import gc
import importlib.util
import os
import re
import stat
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf


_PATCHED = False
_ORIGINAL_FIND_SPEC = importlib.util.find_spec


def _patch_runtime_for_xtts() -> None:
    """
    Runtime compatibility patches for Coqui XTTS on local Windows GPU setup.

    This keeps the old stable behavior:
    - avoids torchcodec import path problems
    - makes torch.load compatible with old TTS checkpoints
    - makes torchaudio load/info use soundfile
    - relaxes some config deserialization edge cases
    """
    global _PATCHED

    if _PATCHED:
        return

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    # Hide torchcodec because some torchaudio / TTS paths try to detect it.
    def safe_find_spec(name: str, package: str | None = None):
        if name == "torchcodec" or name.startswith("torchcodec."):
            return None
        return _ORIGINAL_FIND_SPEC(name, package)

    importlib.util.find_spec = safe_find_spec

    for module_name in list(sys.modules.keys()):
        if module_name == "torchcodec" or module_name.startswith("torchcodec."):
            sys.modules.pop(module_name, None)

    # Patch torch.load so older Coqui checkpoints can load on newer PyTorch.
    try:
        import torch

        if not getattr(torch.load, "_xtts_patched", False):
            original_torch_load = torch.load

            def patched_torch_load(*args: Any, **kwargs: Any):
                kwargs.setdefault("weights_only", False)
                return original_torch_load(*args, **kwargs)

            patched_torch_load._xtts_patched = True  # type: ignore[attr-defined]
            torch.load = patched_torch_load  # type: ignore[assignment]

    except Exception:
        pass

    # Patch torchaudio.load/info to soundfile to avoid backend issues.
    try:
        import torchaudio
        import torch

        def patched_torchaudio_load(filepath: str | Path, *args: Any, **kwargs: Any):
            data, sample_rate = sf.read(str(filepath), dtype="float32", always_2d=True)
            data = data.T
            tensor = torch.from_numpy(data)
            return tensor, sample_rate

        def patched_torchaudio_info(filepath: str | Path, *args: Any, **kwargs: Any):
            info = sf.info(str(filepath))

            class AudioMetaData:
                def __init__(self) -> None:
                    self.sample_rate = info.samplerate
                    self.num_frames = info.frames
                    self.num_channels = info.channels
                    self.bits_per_sample = 16
                    self.encoding = "PCM_S"

                def __repr__(self) -> str:
                    return (
                        "AudioMetaData("
                        f"sample_rate={self.sample_rate}, "
                        f"num_frames={self.num_frames}, "
                        f"num_channels={self.num_channels}, "
                        f"bits_per_sample={self.bits_per_sample}, "
                        f"encoding={self.encoding!r})"
                    )

            return AudioMetaData()

        torchaudio.load = patched_torchaudio_load  # type: ignore[assignment]
        torchaudio.info = patched_torchaudio_info  # type: ignore[assignment]

    except Exception:
        pass

    # Lenient Coqpit deserialize patch.
    try:
        import coqpit

        Coqpit = getattr(coqpit, "Coqpit", None)

        if Coqpit is not None and hasattr(Coqpit, "deserialize"):
            original_deserialize = Coqpit.deserialize

            if not getattr(original_deserialize, "_xtts_patched", False):

                def patched_deserialize(self, data: Any) -> Any:
                    try:
                        return original_deserialize(self, data)
                    except TypeError:
                        if isinstance(data, dict):
                            for key, value in data.items():
                                try:
                                    setattr(self, key, value)
                                except Exception:
                                    pass
                        return self

                patched_deserialize._xtts_patched = True  # type: ignore[attr-defined]
                Coqpit.deserialize = patched_deserialize

    except Exception:
        pass

    # Lenient pydantic init patch for dependency edge cases.
    try:
        from pydantic import BaseModel

        original_init = BaseModel.__init__

        if not getattr(original_init, "_xtts_patched", False):

            def patched_base_model_init(self, **data: Any) -> None:
                try:
                    original_init(self, **data)
                except Exception:
                    for key, value in data.items():
                        try:
                            object.__setattr__(self, key, value)
                        except Exception:
                            pass

            patched_base_model_init._xtts_patched = True  # type: ignore[attr-defined]
            BaseModel.__init__ = patched_base_model_init  # type: ignore[assignment]

    except Exception:
        pass

    _PATCHED = True


class XTTSFast:
    def __init__(
        self,
        root_dir: Path,
        model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2",
        language: str = "en",
    ) -> None:
        self.root_dir = Path(root_dir)
        self.model_name = model_name
        self.language = language

        self.data_dir = self.root_dir / "data"
        self.temp_dir = self.data_dir / "temp"
        self.reference_path = self.data_dir / "reference.wav"
        self.output_path = self.data_dir / "output.wav"
        self.prepared_reference_path = self.temp_dir / "reference_prepared.wav"

        self.tts = None
        self.sample_rate = 24000
        self._conditioning_cache: dict[str, tuple[float, Any, Any]] = {}
        self._cancel_playback = threading.Event()

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    # XTTS-v2 physical limits (config.json): gpt_max_audio_tokens=605.
    # One audio token = gpt_code_stride_len (1024 samples) @ 22050 Hz ≈ 46.4 ms,
    # so 605 tokens ≈ 28 s per call. Keep 5 tokens for the stop token.
    MAX_AUDIO_TOKENS = 600
    MIN_AUDIO_TOKENS = 40          # ≈ 1.9 s: enough for a single short phrase
    TOKENS_PER_LATIN_CHAR = 3.0    # ≈ 0.139 s/char -> tolerates slow dramatic delivery (~7 chars/s; normal ≈ 15)
    TOKENS_PER_CJK_CHAR = 7.0      # ≈ 0.325 s/char -> Chinese normally runs at ~4-5 chars/s

    @classmethod
    def _audio_token_budget(cls, text: str) -> int:
        """
        Upper bound on generated audio tokens for one XTTS call.

        Generous enough that natural (even slow, dramatic) delivery is never cut
        off, but tight enough that if the GPT decoder fails to emit its stop
        token it cannot keep "talking" into babble / high-pitched noise for
        seconds after the text is finished.
        """
        text = str(text or "")
        cjk = sum(1 for ch in text if 0x4E00 <= ord(ch) <= 0x9FFF)
        latin = len(text) - cjk
        budget = latin * cls.TOKENS_PER_LATIN_CHAR + cjk * cls.TOKENS_PER_CJK_CHAR
        return int(min(cls.MAX_AUDIO_TOKENS, max(cls.MIN_AUDIO_TOKENS, budget)))

    def load(self) -> None:
        if self.tts is not None:
            return

        _patch_runtime_for_xtts()

        import torch
        from TTS.api import TTS

        device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"[XTTSFast] Loading XTTS model: {self.model_name}")
        print(f"[XTTSFast] Device: {device}")

        start = time.perf_counter()

        try:
            self.tts = TTS(
                model_name=self.model_name,
                progress_bar=False,
                gpu=(device == "cuda"),
            )
        except TypeError:
            self.tts = TTS(
                model_name=self.model_name,
                progress_bar=False,
            )
            if hasattr(self.tts, "to"):
                self.tts.to(device)

        try:
            if hasattr(self.tts, "synthesizer"):
                self.sample_rate = int(getattr(self.tts.synthesizer, "output_sample_rate", 24000))
        except Exception:
            self.sample_rate = 24000

        elapsed = time.perf_counter() - start
        print(f"[XTTSFast] Loaded in {elapsed:.2f}s | sample_rate={self.sample_rate}")

    def record_reference(
        self,
        seconds: int = 8,
        sample_rate: int = 24000,
        target_path: Path | str | None = None,
        auto_generate_emotion_bank: bool = True,
    ) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        dest = Path(target_path) if target_path else self.reference_path
        dest.parent.mkdir(parents=True, exist_ok=True)

        print(f"[XTTSFast] Recording reference voice for {seconds}s to {dest.name}...")
        print("[XTTSFast] Speak clearly and naturally.")

        audio = sd.rec(
            int(seconds * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        )
        from core.runtime_guard import wait_for_recording
        wait_for_recording(seconds)

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        audio = self._safe_normalize(audio)

        if dest.exists():
            try:
                os.chmod(dest, stat.S_IWRITE | stat.S_IREAD)
            except Exception:
                pass
        sf.write(str(dest), audio, sample_rate)
        try:
            os.chmod(dest, stat.S_IWRITE | stat.S_IREAD)
        except Exception:
            pass
        print(f"[XTTSFast] Reference saved: {dest}")
        return dest

    def import_reference(
        self,
        source_path: Path | str,
        target_path: Path | str | None = None,
        auto_generate_emotion_bank: bool = True,
    ) -> Path:
        src = Path(source_path)
        dest = Path(target_path) if target_path else self.reference_path
        dest.parent.mkdir(parents=True, exist_ok=True)

        if not src.exists():
            raise FileNotFoundError(f"Source audio not found: {src}")

        y, sr = sf.read(str(src), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        y = self._safe_normalize(np.asarray(y, dtype=np.float32))

        if sr != self.sample_rate:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sample_rate)
            sr = self.sample_rate

        sf.write(str(dest), y, sr)
        print(f"[XTTSFast] Imported reference voice to: {dest}")
        return dest

    def get_or_compute_latents(self, ref_path: Path | str) -> tuple[Any, Any]:
        """
        Computes or retrieves cached XTTS speaker conditioning latents (gpt_cond_latent, speaker_embedding).
        Avoids 1.5s per-sentence re-computation overhead and eliminates repetitive disk I/O.
        """
        ref = Path(ref_path).resolve()
        if not ref.exists():
            return None, None

        # Verify biometric and legal consent via CVCG gate (GDPR Art. 9 & SAG-AFTRA compliance)
        from core.security.consent_guard import DualFactorBiometricGuard
        guard = DualFactorBiometricGuard.get_instance()
        is_auth, msg, meta = guard.verify_reference_audio(ref)
        if not is_auth:
            print(f"[CVCG Intercept] {msg}")
            raise PermissionError(f"CVCG Security Gate Blocked Speaker Conditioning:\n{msg}")

        try:
            mtime = ref.stat().st_mtime
            key = str(ref)

            if key in self._conditioning_cache:
                cached_mtime, gpt_cond_latent, speaker_embedding = self._conditioning_cache[key]
                if cached_mtime == mtime:
                    return gpt_cond_latent, speaker_embedding

            if len(self._conditioning_cache) >= 3 and key not in self._conditioning_cache:
                oldest_key = next(iter(self._conditioning_cache))
                del self._conditioning_cache[oldest_key]
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

            syn = getattr(self.tts, "synthesizer", None)
            tm = getattr(syn, "tts_model", None) if syn else None
            if tm is not None and hasattr(tm, "get_conditioning_latents"):
                gpt_cond_latent, speaker_embedding = tm.get_conditioning_latents(
                    audio_path=str(ref),
                )
                self._conditioning_cache[key] = (mtime, gpt_cond_latent, speaker_embedding)
                return gpt_cond_latent, speaker_embedding
        except Exception as e:
            print(f"[XTTSFast] Could not get conditioning latents: {e}")

        return None, None

    def clear_conditioning_cache(self) -> None:
        self._conditioning_cache.clear()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def set_speaker_reference(self, ref_path: Path | str) -> None:
        p = Path(ref_path)
        if p.exists():
            from core.security.consent_guard import DualFactorBiometricGuard
            guard = DualFactorBiometricGuard.get_instance()
            is_auth, msg, meta = guard.verify_reference_audio(p)
            if not is_auth:
                print(f"[CVCG Intercept] {msg}")
                raise PermissionError(f"CVCG Security Gate Blocked Reference Configuration:\n{msg}")
            self.reference_path = p
        if len(self._conditioning_cache) > 2:
            key = str(self.reference_path.resolve())
            retained = {}
            if key in self._conditioning_cache:
                retained[key] = self._conditioning_cache[key]
            self._conditioning_cache = retained
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def cancel_playback(self) -> None:
        """Ask any in-flight synthesize_to_file(play_audio=True) to skip its playback."""
        self._cancel_playback.set()

    def synthesize_to_file(self, *args, **kwargs) -> tuple[Path, float, float, float]:
        """Thread-safe entry point: serializes GPU access, output is unchanged."""
        from core.runtime_guard import GPU_TTS_LOCK

        with GPU_TTS_LOCK:
            return self._synthesize_to_file_unlocked(*args, **kwargs)

    def _synthesize_to_file_unlocked(
        self,
        text: str,
        output_path: Path | str | None = None,
        play_audio: bool = False,
        speaker_wav: Path | str | None = None,
        speed: float = 1.0,
        temperature: float = 0.65,
        nfe_step: int | None = None,
        **kwargs,
    ) -> tuple[Path, float, float, float]:
        if self.tts is None:
            self.load()

        if play_audio:
            self._cancel_playback.clear()

        original_text = str(text).strip()
        text = self._sanitize_for_tts(original_text)

        out_p = Path(output_path) if output_path else self.output_path
        out_p.parent.mkdir(parents=True, exist_ok=True)

        if not text:
            print("[XTTSFast] No speakable text after sanitization.")
            return out_p, 0.0, 0.0, 0.0

        ref_target = Path(speaker_wav) if speaker_wav else self.reference_path
        if not ref_target.exists():
            ref_target = self.reference_path

        if not ref_target.exists():
            raise FileNotFoundError(
                f"Reference voice not found: {ref_target}\n"
                "Please configure or record the reference voice first."
            )

        print(f"[XTTSFast] Synthesizing (spd={speed:.2f}, temp={temperature:.2f}, ref={ref_target.name}): {text[:180]}")

        start = time.perf_counter()

        syn = getattr(self.tts, "synthesizer", None)
        tm = getattr(syn, "tts_model", None) if syn else None

        gpt_latent, spk_emb = self.get_or_compute_latents(ref_target)
        if tm is not None and gpt_latent is not None and spk_emb is not None and hasattr(tm, "inference"):
            try:
                max_new_tokens = self._audio_token_budget(text)
                out = tm.inference(
                    text=text,
                    language=self.language,
                    gpt_cond_latent=gpt_latent,
                    speaker_embedding=spk_emb,
                    speed=float(speed),
                    temperature=float(temperature),
                    repetition_penalty=10.0,
                    top_k=50,
                    top_p=0.85,
                    enable_text_splitting=False,
                    max_new_tokens=max_new_tokens,
                )
                wav = out["wav"] if isinstance(out, dict) and "wav" in out else out
            except Exception as e:
                print(f"[XTTSFast] Direct cached inference fallback: {e}")
                prepared_wav = self._prepare_temp_reference(ref_target)
                wav = self.tts.tts(
                    text=text,
                    speaker_wav=str(prepared_wav),
                    language=self.language,
                    speed=float(speed),
                    enable_text_splitting=False,
                    temperature=float(temperature),
                )
        else:
            prepared_wav = self._prepare_temp_reference(ref_target)
            try:
                wav = self.tts.tts(
                    text=text,
                    speaker_wav=str(prepared_wav),
                    language=self.language,
                    speed=float(speed),
                    enable_text_splitting=False,
                    temperature=float(temperature),
                )
            except TypeError:
                try:
                    wav = self.tts.tts(
                        text=text,
                        speaker_wav=str(prepared_wav),
                        language=self.language,
                        speed=float(speed),
                        split_sentences=False,
                    )
                except TypeError:
                    wav = self.tts.tts(
                        text=text,
                        speaker_wav=str(prepared_wav),
                        language=self.language,
                    )

        from core.audio_utils import clean_speech_waveform, play_clean_audio

        audio = self._to_numpy_audio(wav)
        # Apply DC offset removal and smooth anti-click Hann window
        audio = clean_speech_waveform(audio, sr=self.sample_rate)

        sf.write(str(out_p), audio, self.sample_rate)
        try:
            from core.security.consent_guard import DualFactorBiometricGuard
            DualFactorBiometricGuard.append_watermark_metadata(out_p)
        except Exception:
            pass

        synth_time = time.perf_counter() - start
        audio_seconds = len(audio) / float(self.sample_rate)
        rtf = synth_time / audio_seconds if audio_seconds > 0 else 0.0

        print(
            f"[XTTSFast] Synthesized in {synth_time:.2f}s | "
            f"audio={audio_seconds:.2f}s | RTF={rtf:.3f}"
        )
        print(f"[XTTSFast] Output saved: {out_p}")

        if play_audio:
            if self._cancel_playback.is_set():
                print("[XTTSFast] Playback cancelled by user.")
            else:
                # Play seamlessly via hardware WASAPI without MME resampler buzzing or pops
                play_clean_audio(audio, sr=self.sample_rate, blocking=True, stop_event=self._cancel_playback)

        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        return out_p, synth_time, audio_seconds, rtf

    def speak(
        self,
        text: str,
        speaker_wav: Path | str | None = None,
        speed: float = 1.0,
        temperature: float = 0.65,
        nfe_step: int | None = None,
        **kwargs,
    ) -> None:
        self.synthesize_to_file(
            text,
            output_path=self.output_path,
            play_audio=True,
            speaker_wav=speaker_wav,
            speed=speed,
            temperature=temperature,
            nfe_step=nfe_step,
            **kwargs,
        )

    def _sanitize_for_tts(self, text: str) -> str:
        if text is None:
            return ""

        text = str(text).strip()

        if not text:
            return ""

        text = unicodedata.normalize("NFKC", text)

        # Remove hidden/control characters.
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)

        # Remove Markdown code blocks.
        text = re.sub(r"```[\s\S]*?```", " code omitted. ", text)

        # Remove inline code marks.
        text = text.replace("`", "")

        # Replace URLs and emails with readable placeholders.
        text = re.sub(r"https?://\S+", " link ", text)
        text = re.sub(r"www\.\S+", " link ", text)
        text = re.sub(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            " email address ",
            text,
        )

        # Remove common Markdown symbols.
        text = re.sub(r"[*_~#]+", " ", text)

        # Convert block quotes and bullets into pauses.
        text = re.sub(r"^\s*>\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"^\s*[-•●▪▫]\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\n\s*[-•●▪▫]\s*", ". ", text)

        # Normalize line breaks into sentence pauses.
        text = re.sub(r"\n{2,}", ". ", text)
        text = text.replace("\n", ". ")

        # Replace common technical symbols.
        replacements = [
            ("=>", " to "),
            ("->", " to "),
            ("→", " to "),
            ("←", " from "),
            ("<=", " less than or equal to "),
            (">=", " greater than or equal to "),
            ("!=", " not equal to "),
            ("==", " equals "),
            ("=", " equals "),
            ("+", " plus "),
            ("&", " and "),
            ("@", " at "),
            ("%", " percent "),
            ("℃", " degrees Celsius "),
            ("°C", " degrees Celsius "),
            ("°F", " degrees Fahrenheit "),
            ("￥", " yuan "),
            ("$", " dollars "),
            ("€", " euros "),
            ("£", " pounds "),
            ("|", " "),
            ("\\", " "),
            ("/", " "),
            ("{", " "),
            ("}", " "),
            ("[", " "),
            ("]", " "),
            ("(", " "),
            (")", " "),
            ("<", " "),
            (">", " "),
        ]

        for old, new in replacements:
            text = text.replace(old, new)

        # Remove emojis and rare Unicode symbols.
        text = re.sub(
            r"[\U00010000-\U0010ffff]",
            " ",
            text,
            flags=re.UNICODE,
        )

        # Keep English, Chinese, numbers, and common punctuation.
        text = re.sub(
            r"[^A-Za-z0-9\u4e00-\u9fff.,!?;:'：，。！？；、 -]+",
            " ",
            text,
        )

        # Convert ellipses: end of line -> period; middle -> comma
        text = re.sub(r"(?:\.{2,}|…+)\s*$", ". ", text)
        text = re.sub(r"(?:\.{2,}|…+)", ", ", text)

        # Only replace em-dashes and spaced hyphens; PRESERVE compound word hyphens
        text = re.sub(r"(?:——|—|--+|\s-\s)", ", ", text)
        text = re.sub(r"[;；:：]", ", ", text)
        text = re.sub(r"[!！]{2,}", "!", text)
        text = re.sub(r"[?？]{2,}", "?", text)
        text = re.sub(r"[,，]{2,}", ",", text)
        text = re.sub(r"[.。]{2,}", ".", text)

        # Remove stray punctuation at start or end that causes awkward audio clicks
        text = re.sub(r"^[,\s;:\-—]+", "", text)
        text = re.sub(r"[,;:\-—\s]+$", ".", text)

        # Collapse spaces.
        text = re.sub(r"\s+", " ", text).strip()

        # Guard against ultra-short inputs that starve the autoregressive GPT decoder
        if len(text.split()) < 3 and len(text) < 18:
            clean_bare = text.lower().rstrip(".,!? ")
            if clean_bare in {"yes", "yeah", "no", "sure", "right", "agreed", "okay", "fine"}:
                text = f"Well, {text}"
            elif len(text) < 14:
                text = f"Yes, {text}"

        # Avoid sending extremely long text to XTTS at once.
        max_chars = 900

        if len(text) > max_chars:
            cut = text[:max_chars]

            last_stop = max(
                cut.rfind("."),
                cut.rfind("!"),
                cut.rfind("?"),
                cut.rfind("。"),
                cut.rfind("！"),
                cut.rfind("？"),
            )

            if last_stop > 200:
                text = cut[: last_stop + 1]
            else:
                text = cut.rsplit(" ", 1)[0].strip() + "."

        return text

    def _prepare_temp_reference(self, source_path: Path | str | None = None) -> Path:
        src = Path(source_path) if source_path else self.reference_path
        data, sample_rate = sf.read(str(src), dtype="float32")

        if data.ndim > 1:
            data = np.mean(data, axis=1)

        data = np.asarray(data, dtype=np.float32)
        data = self._safe_normalize(data)

        sf.write(str(self.prepared_reference_path), data, sample_rate)

        return self.prepared_reference_path

    def _safe_normalize(self, audio: np.ndarray, peak: float = 0.85) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)

        if audio.size == 0:
            return audio

        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

        max_abs = float(np.max(np.abs(audio)))

        if max_abs < 1e-8:
            return audio

        audio = audio / max_abs * peak
        audio = np.clip(audio, -1.0, 1.0)

        return audio.astype(np.float32)

    def _to_numpy_audio(self, wav: Any) -> np.ndarray:
        try:
            import torch

            if isinstance(wav, torch.Tensor):
                wav = wav.detach().cpu().numpy()
        except Exception:
            pass

        if isinstance(wav, list):
            wav = np.asarray(wav, dtype=np.float32)

        if isinstance(wav, tuple):
            wav = np.asarray(wav[0], dtype=np.float32)

        wav = np.asarray(wav, dtype=np.float32)

        if wav.ndim > 1:
            wav = np.squeeze(wav)

        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)

        return wav.astype(np.float32)

    def unload(self) -> None:
        self.tts = None
        gc.collect()

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass