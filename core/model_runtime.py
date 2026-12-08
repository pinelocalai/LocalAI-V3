from __future__ import annotations

import gc
import os
import re
import shutil
import stat
import threading
import time
from pathlib import Path
from typing import Callable


from core.asr import FasterWhisperASR
from core.f5_tts_fast import F5TTSFast
from core.gemma_chat import GemmaChat
# Note: Real-time Qwen-VL model is decommissioned to prioritize audio VRAM budget
from core.runtime_guard import safe_sd_stop
from core.sentence_buffer import SentenceBuffer
from core.text_utils import to_simplified_chinese
from core.tts_queue import TTSQueue
from core.vad_recorder import EnergyVADRecorder
from core.xtts_fast import XTTSFast


class ModelRuntime:
    # XTTS GPT sampling temperature for live streaming. Higher values make the
    # autoregressive decoder occasionally wander into sudden high-pitched /
    # distorted tokens; 0.60 keeps expressiveness while staying stable.
    LIVE_TTS_TEMPERATURE = 0.60

    def __init__(
        self,
        root_dir: Path,
        personality_mode: str = "dramatic_co_star",
        personality_enabled: bool = True,
        emotion_enabled: bool = True,
        memory_enabled: bool = True,
        rag_enabled: bool = False,
        agent_mode: bool = False,
        tts_enabled: bool = True,
        response_language: str = "en",
        tts_engine: str = "xtts",
    ) -> None:
        self.root_dir = Path(root_dir)
        self.tts_enabled = bool(tts_enabled)
        self.response_language = str(response_language or "en")
        self.tts_engine = str(tts_engine or "xtts").lower()

        self.gemma = GemmaChat(
            root_dir=self.root_dir,
            personality_mode=personality_mode,
            personality_enabled=personality_enabled,
            emotion_enabled=emotion_enabled,
            memory_enabled=memory_enabled,
            rag_enabled=rag_enabled,
            agent_mode=agent_mode,
            response_language=self.response_language,
        )

        if self.tts_engine == "xtts":
            self.tts = XTTSFast(root_dir=self.root_dir)
        else:
            self.tts = F5TTSFast(root_dir=self.root_dir, nfe_step=24)
        # Transparent backward-compatibility alias for components referencing self.xtts
        self.xtts = self.tts

        self.asr = FasterWhisperASR(root_dir=self.root_dir, model_name="medium")

        self._active_tts_queue: TTSQueue | None = None

    def load(self) -> None:
        print("[Runtime] Loading Gemma...")
        self.gemma.load()

        print(f"[Runtime] Loading TTS engine ({self.tts_engine})...")
        self.tts.load()

        print("[Runtime] Ready.")

    def load_asr(self) -> None:
        print("[Runtime] Loading ASR (Multilingual)...")
        self.asr.load()

    def set_response_language(self, lang: str) -> None:
        self.response_language = "en" if str(lang).lower().startswith("en") else "zh"
        self.gemma.set_response_language(self.response_language)
        print(f"[Runtime] Response language set to: {self.response_language}")

    def get_response_language(self) -> str:
        return self.response_language

    def set_personality_mode(self, mode: str) -> None:
        self.gemma.set_personality_mode(mode)

    def get_personality_mode(self) -> str:
        return self.gemma.get_personality_mode()

    def set_personality_enabled(self, enabled: bool) -> None:
        self.gemma.set_personality_enabled(enabled)

    def get_personality_enabled(self) -> bool:
        return self.gemma.get_personality_enabled()

    def set_emotion_enabled(self, enabled: bool) -> None:
        self.gemma.set_emotion_enabled(enabled)

    def set_emotion_mode(self, mode: str) -> None:
        self.gemma.emotion.set_emotion(mode)

    def get_emotion_mode(self) -> str:
        return self.gemma.emotion.get_emotion_key()

    def get_active_acoustic_profile(self) -> dict[str, Any]:
        return self.gemma.emotion.get_acoustic_profile(self.root_dir)

    def get_emotion_summary(self) -> str:
        return self.gemma.get_emotion_summary()

    def record_reference(
        self,
        seconds: int = 8,
        target_path: Path | str | None = None,
        auto_generate_emotion_bank: bool = True,
    ) -> Path:
        target = self.xtts.record_reference(
            seconds=seconds,
            target_path=target_path,
            auto_generate_emotion_bank=auto_generate_emotion_bank,
        )
        # Safely sync newly recorded reference to data/库/reference.wav and data/reference.wav
        ku_ref = self.root_dir / "data" / "库" / "reference.wav"
        base_ref = self.root_dir / "data" / "reference.wav"
        for dest in [ku_ref, base_ref]:
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.resolve() != target.resolve():
                    if dest.exists():
                        try:
                            os.chmod(dest, stat.S_IWRITE | stat.S_IREAD)
                        except Exception:
                            pass
                    shutil.copy2(target, dest)
                    try:
                        os.chmod(dest, stat.S_IWRITE | stat.S_IREAD)
                    except Exception:
                        pass
            except Exception as e:
                print(f"[Runtime] Note syncing recorded reference to {dest}: {e}")
        return target

    def set_speaker_reference(self, speaker_path: Path | str) -> Path:
        """
        Dynamically sets the active reference speaker WAV across the runtime,
        the emotion engine, and the TTS engine (XTTS or F5-TTS).
        PROTECTION: Only syncs to reference.wav if speaker_path is itself a reference baseline.
        Never overwrites reference.wav with character voices (e.g. Yao Yao or Tom Hiddleston).
        """
        p = Path(speaker_path)
        if not p.exists():
            raise FileNotFoundError(f"Speaker audio not found: {p}")

        # If and only if the voice is a reference baseline, synchronize across library & root data
        if p.stem.lower() in ("reference", "baseline") or p.name.lower().startswith("ref_"):
            base_ref = self.root_dir / "data" / "reference.wav"
            ku_ref = self.root_dir / "data" / "库" / "reference.wav"
            for dest in [base_ref, ku_ref]:
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.resolve() != p.resolve():
                        if dest.exists():
                            try:
                                os.chmod(dest, stat.S_IWRITE | stat.S_IREAD)
                            except Exception:
                                pass
                        shutil.copy2(p, dest)
                        try:
                            os.chmod(dest, stat.S_IWRITE | stat.S_IREAD)
                        except Exception:
                            pass
                except Exception as e:
                    print(f"[Runtime] Note syncing reference: {e}")

        # Update emotion engine override
        if hasattr(self, "gemma") and hasattr(self.gemma, "emotion"):
            self.gemma.emotion.set_speaker_override(p)

        # Update TTS engine reference
        if hasattr(self, "tts") and self.tts is not None:
            self.tts.reference_path = p
        if hasattr(self, "xtts") and self.xtts is not None:
            if hasattr(self.xtts, "set_speaker_reference"):
                self.xtts.set_speaker_reference(p)
            else:
                self.xtts.reference_path = p

        # Reset LLM KV cache and GPU tensors on speaker switch safely under lock
        if hasattr(self, "gemma") and self.gemma is not None:
            if hasattr(self.gemma, "reset_llm_cache"):
                self.gemma.reset_llm_cache()
            elif hasattr(self.gemma, "llm") and self.gemma.llm is not None:
                try:
                    self.gemma.llm.reset()
                except Exception:
                    pass

        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        print(f"[Runtime] Active speaker reference set to: {p.name}")
        return p

    def import_reference(
        self,
        source_path: Path | str,
        target_path: Path | str | None = None,
        auto_generate_emotion_bank: bool = True,
    ) -> Path:
        target = self.xtts.import_reference(
            source_path=source_path,
            target_path=target_path,
            auto_generate_emotion_bank=auto_generate_emotion_bank,
        )
        self.set_speaker_reference(target)
        return target


    def rebuild_emotion_bank(self) -> dict[str, Path]:
        from core.emotion_engine import generate_emotional_profiles_from_reference
        voices_dir = self.root_dir / "data" / "voices"
        return generate_emotional_profiles_from_reference(self.xtts.reference_path, voices_dir)

    def set_memory_enabled(self, enabled: bool) -> None:
        self.gemma.set_memory_enabled(enabled)

    def get_memory_summary(self) -> str:
        return self.gemma.get_memory_summary()

    def get_memory_context(self, query: str = "") -> str:
        return self.gemma.get_memory_context(query=query)

    def add_memory_fact(self, fact: str) -> None:
        self.gemma.add_memory_fact(fact)

    def clear_recent_memory_events(self) -> None:
        self.gemma.clear_recent_memory_events()

    def set_agent_mode(self, enabled: bool) -> None:
        self.gemma.set_agent_mode(enabled)

    def get_agent_mode(self) -> bool:
        return self.gemma.get_agent_mode()

    def set_tts_enabled(self, enabled: bool) -> None:
        self.tts_enabled = bool(enabled)
        print(f"[Runtime] TTS enabled set to: {self.tts_enabled}")

    def get_tts_enabled(self) -> bool:
        return self.tts_enabled

    def set_rag_enabled(self, enabled: bool) -> None:
        self.gemma.set_rag_enabled(enabled)

    def get_rag_enabled(self) -> bool:
        return self.gemma.get_rag_enabled()

    def get_rag_summary(self) -> str:
        return self.gemma.get_rag_summary()

    def listen(self, seconds: int = 5, language: str | None = None) -> str:
        if self.asr.model is None:
            self.load_asr()

        return self.asr.record_and_transcribe(seconds=seconds, language=language)

    def listen_auto(
        self,
        max_seconds: int = 30,
        language: str | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> str:
        if self.asr.model is None:
            self.load_asr()

        # Half-duplex gate: never open the microphone while the AI is still
        # speaking (prevents the AI from transcribing its own voice).
        gate_deadline = time.monotonic() + 120.0
        while self._active_tts_queue is not None and time.monotonic() < gate_deadline:
            if should_stop and should_stop():
                return ""
            time.sleep(0.05)

        recorder = EnergyVADRecorder(
            root_dir=self.root_dir,
            max_record_seconds=float(max_seconds),
            no_speech_timeout=8.0,
        )

        wav_path = recorder.record_auto_stop(should_stop=should_stop)

        if (should_stop and should_stop()) or wav_path is None:
            return ""

        return self.asr.transcribe_file(wav_path, language=language)

    def ask(
        self,
        text: str,
        on_step_callback: Callable[[str, dict], None] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        return self.gemma.ask(text, on_step_callback=on_step_callback, max_tokens=max_tokens)

    def ask_agent(
        self,
        text: str,
        on_step_callback: Callable[[str, dict], None] | None = None,
    ) -> str:
        return self.gemma.ask_agent(text, on_step_callback=on_step_callback)

    def speak(self, text: str, emotion_key: str | None = None) -> None:
        """
        Fast direct XTTS output with clean prosody formatting and stable studio parameters.
        """
        clean_text, _ = self.gemma.emotion.parse_and_strip_emotion_tags(text)
        clean_text = self.gemma.emotion.format_dialogue_prosody(clean_text)
        speaker_ref = getattr(self.xtts, "reference_path", self.root_dir / "data" / "reference.wav")

        self.xtts.speak(
            clean_text,
            speaker_wav=speaker_ref,
            speed=1.00,
            temperature=0.65,
        )

    def ask_stream_and_speak(
        self,
        text: str,
        live_mode: bool = True,
        live_fast_mode: bool = True,
        max_tokens: int = 1024,
        sentence_max_chars: int = 180,
        on_token: Callable[[str], None] | None = None,
        on_sentence: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> str:
        """
        Streaming live voice path with cinematic prosody and dynamic emotion modulation.
        """
        text = str(text or "").strip()

        if not text:
            return "I did not hear anything clearly."

        def emit_status(status: str) -> None:
            if on_status is None:
                return

            try:
                on_status(str(status))
            except Exception:
                pass

        def emit_token(token: str) -> None:
            if on_token is None:
                return

            try:
                on_token(str(token))
            except Exception:
                pass

        def emit_sentence(sentence: str) -> None:
            if on_sentence is None:
                return

            try:
                on_sentence(str(sentence))
            except Exception:
                pass

        def stop_requested() -> bool:
            if should_stop is None:
                return False

            try:
                return bool(should_stop())
            except Exception:
                return False

        # Chunk sizing is calibrated to the XTTS-v2 physical window
        # (gpt_max_audio_tokens=605 ≈ 12.9s per call):
        #   first chunk >= 35 chars  -> dispatched instantly (low time-to-first-audio)
        #   later chunks >= 45 chars -> enough phonetic context for stable prosody
        #   hard cap sentence_max_chars (180) ≈ 12s of English speech
        sentence_buffer = SentenceBuffer(
            max_chars=int(sentence_max_chars),
            min_chars=45,
            first_min_chars=35,
            soft_max_chars=min(120, int(sentence_max_chars)),
        )

        tts_queue = TTSQueue(
            xtts=self.xtts,
            on_status=emit_status,
        )

        self._active_tts_queue = tts_queue
        tts_queue.start()

        raw_parts: list[str] = []
        dispatched_count = 0

        emit_status("🧠 Thinking and streaming...")

        def prepare(sentence: str) -> str:
            clean_sent, _ = self.gemma.emotion.parse_and_strip_emotion_tags(sentence)
            safe_sentence = self._make_stream_sentence_tts_safe(clean_sent)
            if not safe_sentence:
                return ""
            return self.gemma.emotion.format_dialogue_prosody(safe_sentence)

        def dispatch(chunk: str, status: str = "🔊 Speaking...") -> None:
            """
            Zero hold-back dispatch: the chunk goes to the synth worker immediately.
            While the playback worker speaks chunk N, the synth worker is already
            rendering chunk N+1 and the LLM keeps generating chunk N+2.
            """
            nonlocal dispatched_count
            chunk = str(chunk or "").strip()
            if not chunk:
                return
            speaker_ref = getattr(self.xtts, "reference_path", self.root_dir / "data" / "reference.wav")

            # Only a whole response consisting of a single bare word gets a tiny
            # phonetic cushion (XTTS is unstable on 1-word inputs). Mid-stream and
            # tail chunks are never rewritten; the XTTS token budget bounds them.
            if dispatched_count == 0 and len(chunk.split()) == 1 and len(chunk) < 10:
                clean_bare = chunk.lower().rstrip(".,!? ")
                if clean_bare in {"yes", "yeah", "no", "sure", "right", "agreed", "okay", "fine"}:
                    chunk = f"Well, {chunk}"

            dispatched_count += 1
            emit_sentence(chunk)
            emit_status(status)
            tts_queue.put(
                chunk,
                speaker_wav=speaker_ref,
                speed=1.00,
                temperature=self.LIVE_TTS_TEMPERATURE,
            )

        try:
            for token_text in self.gemma.ask_stream(
                text=text,
                live_mode=live_mode,
                live_fast_mode=live_fast_mode,
                max_tokens=int(max_tokens),
                temperature=0.72,
                top_p=0.92,
            ):
                if stop_requested():
                    emit_status("Streaming stopped.")
                    break

                token_text = str(token_text or "")

                if not token_text:
                    continue

                raw_parts.append(token_text)
                emit_token(token_text)

                ready_sentences = sentence_buffer.add(token_text)

                for sentence in ready_sentences:
                    if stop_requested():
                        break

                    safe_sentence = prepare(sentence)
                    if not safe_sentence:
                        continue

                    dispatch(safe_sentence)

                if stop_requested():
                    emit_status("Streaming stopped.")
                    break

            if not stop_requested():
                for sentence in sentence_buffer.flush():
                    safe_sentence = prepare(sentence)
                    if not safe_sentence:
                        continue

                    dispatch(safe_sentence, "🔊 Speaking final...")

            if not stop_requested() and not "".join(raw_parts).strip():
                fallback = "我在听，你有什么要说的？" if self.gemma.response_language == "zh" else "I am listening. What do you have for me?"
                raw_parts.append(fallback)
                emit_token(fallback)
                emit_sentence(fallback)
                speaker_ref = getattr(self.xtts, "reference_path", self.root_dir / "data" / "reference.wav")
                tts_queue.put(
                    fallback,
                    speaker_wav=speaker_ref,
                    speed=1.00,
                    temperature=0.65,
                )

        finally:
            if stop_requested():
                tts_queue.stop()
            else:
                tts_queue.close()
                tts_queue.wait_until_done(timeout=None)
            self._active_tts_queue = None

        raw_response = "".join(raw_parts).strip()
        final_response = self.gemma.clean_response_for_display(raw_response)

        emit_status("✅ Ready.")

        return final_response

    def stop_streaming_speech(self) -> None:
        try:
            if self._active_tts_queue is not None:
                self._active_tts_queue.stop()
        except Exception:
            pass

        try:
            cancel = getattr(self.tts, "cancel_playback", None)
            if callable(cancel):
                cancel()
        except Exception:
            pass

        threading.Thread(target=safe_sd_stop, name="LocalAI-RuntimeStopSD", daemon=True).start()

    def ask_and_speak(self, text: str) -> str:
        response = self.ask(text)
        self.speak(response)
        return response

    def listen_ask_and_speak(self, seconds: int = 5) -> tuple[str, str]:
        user_text = self.listen(seconds=seconds)

        if not user_text:
            user_text = "I did not hear anything clearly."

        response = self.ask(user_text)
        self.speak(response)

        return user_text, response

    def listen_auto_ask_and_speak(self, max_seconds: int = 30) -> tuple[str, str]:
        user_text = self.listen_auto(max_seconds=max_seconds)

        if not user_text:
            user_text = "I did not hear anything clearly."

        response = self.ask(user_text)
        self.speak(response)

        return user_text, response

    def batch_render_adr(
        self,
        lines: list[str],
        output_dir: Path | str | None = None,
        callback: Callable[[int, int, str, float, float, float], None] | None = None,
        stop_requested: Callable[[], bool] | None = None,
    ) -> list[dict]:
        """
        Batch render an array of dialogue lines offline directly to output/.
        Supports emotion tags ([INTENSE], [WHISPER], etc.) per line.
        Returns metrics for each line: {take_index, text, emotion, audio_path, synth_time, duration, rtf}.
        """
        if self.tts.tts is None:
            self.tts.load()

        out_dir = Path(output_dir) if output_dir else self.root_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        results: list[dict] = []
        total = len(lines)

        for idx, line in enumerate(lines, start=1):
            if stop_requested and stop_requested():
                print(f"[Runtime] Batch ADR aborted at take {idx}/{total} by user request.")
                break

            line_str = str(line or "").strip()
            if not line_str:
                continue

            clean_text, detected_emotion = self.gemma.emotion.parse_and_strip_emotion_tags(line_str)
            clean_text = self.gemma.emotion.format_dialogue_prosody(clean_text)
            profile = self.gemma.emotion.get_acoustic_profile(self.root_dir, detected_emotion)

            take_wav = out_dir / f"take_{idx:03d}.wav"
            synth_kwargs = {
                "text": clean_text,
                "output_path": take_wav,
                "speaker_wav": profile["speaker_wav"],
                "speed": profile["speed"],
                "play_audio": False,
            }
            if getattr(self, "tts_engine", "") == "f5_tts":
                synth_kwargs["nfe_step"] = 24
            out_file, synth_time, audio_sec, rtf = self.tts.synthesize_to_file(**synth_kwargs)

            res = {
                "take_index": idx,
                "text": line_str,
                "clean_text": clean_text,
                "audio_path": str(out_file),
                "synth_time": synth_time,
                "duration": audio_sec,
                "rtf": rtf,
            }
            results.append(res)

            if callback:
                callback(idx, total, line_str, synth_time, audio_sec, rtf)

        # Save manifest
        try:
            import json
            manifest_path = out_dir / "manifest.json"
            manifest_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

        return results

    def analyze_image_safe(self, image_path: Path, question: str = "What is in this image?") -> str:
        """
        Qwen-VL vision module decommissioned to conserve 100% GPU VRAM for the core audio pipeline.
        """
        return (
            "Vision model decommissioned: To optimize GPU VRAM (8GB) exclusively for studio-grade "
            "dialogue and audio synthesis (Faster-Whisper, Gemma-4, XTTS-v2), real-time vision has been excluded."
        )

    def analyze_image_safe_and_speak(
        self,
        image_path: Path,
        question: str = "What is in this image?",
    ) -> tuple[str, str]:
        ans = self.analyze_image_safe(image_path=image_path, question=question)
        return ans, ans

    def _make_stream_sentence_tts_safe(self, text: str) -> str:
        text = str(text or "").strip()

        if not text:
            return ""

        prefixes = [
            "Assistant:",
            "assistant:",
            "LocalStudio:",
            "Co-Star:",
            "Director:",
            "AI:",
            "Spoken answer:",
            "English spoken answer:",
        ]

        changed = True

        while changed:
            changed = False

            for prefix in prefixes:
                if text.startswith(prefix):
                    text = text[len(prefix):].strip()
                    changed = True

        # Strip actor labels like "Actor B (AI Co-Star):", "Actor A (You):", "Tommy Shelby:", "【角色名】:"
        text = re.sub(r"^(?:(?:Actor\s+[A-Z](?:\s*\([^)]*\))?)|(?:\[[^\]]+\])|(?:【[^】]+】)|(?:[A-Z][a-zA-Z\s]{1,25})):\s*", "", text).strip()
        # Strip stage directions / action notes anywhere in text
        text = re.sub(r"\[[^\]]*\]", " ", text)
        text = re.sub(r"\([^)]*\)", " ", text)
        text = re.sub(r"\*[^*]*\*", " ", text)
        text = re.sub(r"【[^】]*】", " ", text)
        text = re.sub(r"（[^）]*）", " ", text)

        # Remove quotes, backticks, and markdown formatting that trigger XTTS token glitches
        text = text.replace('"', '').replace('"', '').replace('"', '').replace("`", "")
        text = re.sub(r"[*#_~]+", " ", text)

        # Convert ellipses: end of line -> period; middle -> comma
        text = re.sub(r"(?:\.{2,}|…+)\s*$", ". ", text)
        text = re.sub(r"(?:\.{2,}|…+)", ", ", text)

        # Only replace em-dashes and spaced hyphens; PRESERVE compound word hyphens
        text = re.sub(r"(?:——|—|--+|\s-\s)", ", ", text)
        text = re.sub(r"[;；:：]", ", ", text)

        # Collapse duplicate and conflicting punctuation
        text = re.sub(r"[,，]\s*[,，]+", ", ", text)
        text = re.sub(r"[,，]\s*[.。!?！？]+", ". ", text)
        text = re.sub(r"[.。!?！？]+\s*[,，]+", ". ", text)
        text = re.sub(r"[.。]{2,}", ".", text)
        text = re.sub(r",\s*(\b\w{1,7}\b)\s*,", r" \1,", text)

        text = re.sub(r"^[,\s;:\-—]+", "", text)
        text = re.sub(r"[,;:\-—\s]+$", "", text)
        text = re.sub(r"[.。]{2,}", ".", text)

        if getattr(self, "response_language", "en") == "en":
            cleaned_chars = [ch for ch in text if not (0x4E00 <= ord(ch) <= 0x9FFF)]
            text = "".join(cleaned_chars).strip()
        else:
            text = to_simplified_chinese(text)

        text = text.replace("\n", " ")
        text = " ".join(text.split())

        lower_text = text.lower()
        if (
            "do not have a physical body or a voice" in lower_text
            or "do not have a voice" in lower_text
            or "communicate purely through text" in lower_text
            or "purely through text" in lower_text
            or "as an ai" in lower_text
            or "i am an ai" in lower_text
        ):
            if hasattr(self, "current_script_context") and self.current_script_context:
                if getattr(self, "response_language", "en") == "zh":
                    return "在这场戏里，我的声音代表的就是局势。别出戏，接你的台词。"
                return "In this scene, my voice carries the weight of the story. Don't break character—deliver your line."
            return "Yes, my vocal track is synthesized locally using the authorized character voice reference."

        max_chars = 600

        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0].strip()

        if text and text[-1] not in ".!?。！？":
            text += "."

        return text

    def _make_vision_answer_tts_safe(self, text: str) -> str:
        """
        Lightweight safety cleanup only.

        This does not call Gemma again.
        It only prevents XTTS from reading extremely long image answers.
        """
        text = str(text or "").strip()

        if not text:
            return "I could not find enough visual information to describe."

        cleaned_chars: list[str] = []

        for ch in text:
            code = ord(ch)

            if 0x4E00 <= code <= 0x9FFF:
                continue

            cleaned_chars.append(ch)

        text = "".join(cleaned_chars).strip()
        text = text.replace("\n", " ")
        text = " ".join(text.split())

        if not text:
            return "I could not find enough visual information to describe."

        max_chars = 450

        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0].strip()
            text = text.rstrip(".,;:") + "."

        return text

    def unload_for_vision(self) -> None:
        print("[Runtime] Unloading Gemma / XTTSFast / ASR for vision...")

        try:
            self.stop_streaming_speech()
        except Exception:
            pass

        try:
            self.gemma.llm = None
        except Exception:
            pass

        try:
            self.xtts.tts = None
        except Exception:
            pass

        try:
            self.asr.model = None
        except Exception:
            pass

        self._release_memory()

        print("[Runtime] Memory prepared for vision.")

    def reset_conversation(self) -> None:
        self.gemma.reset_history()

    def clear_history(self) -> None:
        self.gemma.reset_history()

    def get_conversation_text(self) -> str:
        return self.gemma.get_history_text()

    def set_script_context(self, context: str) -> None:
        if self.gemma is not None:
            self.gemma.set_script_context(context)

    def get_script_context(self) -> str:
        if self.gemma is not None:
            return self.gemma.get_script_context()
        return ""

    def _release_memory(self) -> None:
        gc.collect()

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

        except Exception:
            pass

        time.sleep(1.0)
