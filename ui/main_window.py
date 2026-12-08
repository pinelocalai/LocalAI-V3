from __future__ import annotations

import os
import re
import shutil
import stat
import string
import sys
import threading
import time
from pathlib import Path

import sounddevice as sd

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import AppSettings
from core.model_runtime import ModelRuntime
from core.runtime_guard import safe_sd_stop
from ui.i18n import t


class BackgroundWidget(QWidget):
    """High-contrast studio dark theme background."""

    def __init__(self, bg_path: Path | None = None, parent=None) -> None:
        super().__init__(parent)

    def paintEvent(self, event) -> None:
        from PySide6.QtGui import QLinearGradient
        painter = QPainter(self)
        gradient = QLinearGradient(0, 0, self.width(), self.height())
        gradient.setColorAt(0.0, QColor("#080c14"))
        gradient.setColorAt(0.5, QColor("#0d131f"))
        gradient.setColorAt(1.0, QColor("#0a0e18"))
        painter.fillRect(self.rect(), gradient)


# ==================== Worker Threads ====================


class LoadRuntimeWorker(QThread):
    progress = Signal(str)
    loaded = Signal(object)
    error = Signal(str)

    def __init__(
        self,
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
        super().__init__()
        self.personality_mode = personality_mode
        self.personality_enabled = bool(personality_enabled)
        self.emotion_enabled = bool(emotion_enabled)
        self.memory_enabled = bool(memory_enabled)
        self.rag_enabled = bool(rag_enabled)
        self.agent_mode = bool(agent_mode)
        self.tts_enabled = bool(tts_enabled)
        self.response_language = str(response_language or "en")
        self.tts_engine = str(tts_engine or "xtts")

    def run(self) -> None:
        try:
            engine_label = "F5-TTS Flow Matching" if self.tts_engine == "f5_tts" else "XTTSFast"
            self.progress.emit(f"Loading Gemma and {engine_label}...")

            runtime = ModelRuntime(
                root_dir=ROOT_DIR,
                personality_mode=self.personality_mode,
                personality_enabled=self.personality_enabled,
                emotion_enabled=self.emotion_enabled,
                memory_enabled=self.memory_enabled,
                rag_enabled=self.rag_enabled,
                agent_mode=self.agent_mode,
                tts_enabled=self.tts_enabled,
                response_language=self.response_language,
                tts_engine=self.tts_engine,
            )

            runtime.load()

            self.progress.emit("Loading ASR...")
            runtime.load_asr()

            self.progress.emit("Runtime ready.")
            self.loaded.emit(runtime)

        except Exception as exc:
            self.error.emit(str(exc))


class AskSpeakWorker(QThread):
    progress = Signal(str)
    ai_response = Signal(str)
    completed = Signal()
    error = Signal(str)

    def __init__(self, runtime: ModelRuntime, text: str, speak: bool = True) -> None:
        super().__init__()
        self.runtime = runtime
        self.text = text
        self.speak = bool(speak)
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            if self._stop_requested:
                return

            self.progress.emit("Thinking...")

            def on_step(event: str, data: dict) -> None:
                if self._stop_requested:
                    return
                if event == "thinking":
                    step = data.get("step", 1)
                    self.progress.emit(f"🤖 [Agent] Thinking (step {step})...")
                elif event == "tool_start":
                    tool = data.get("tool", "")
                    self.progress.emit(f"🔍 [Agent] Calling tool: {tool}...")
                elif event == "tool_end":
                    tool = data.get("tool", "")
                    self.progress.emit(f"✅ [Agent] Tool '{tool}' finished.")
                elif event == "synthesizing":
                    self.progress.emit("✍️ [Agent] Synthesizing final answer...")

            response = self.runtime.ask(self.text, on_step_callback=on_step)
            if self._stop_requested:
                return

            self.ai_response.emit(response)

            if self.speak and not self._stop_requested:
                self.progress.emit("Speaking...")
                self.runtime.speak(response)

            if not self._stop_requested:
                self.progress.emit("Done.")
                self.completed.emit()

        except Exception as exc:
            if not self._stop_requested:
                self.error.emit(str(exc))


class VoiceAssistantWorker(QThread):
    progress = Signal(str)
    user_text = Signal(str)
    ai_response = Signal(str)
    completed = Signal()
    error = Signal(str)

    def __init__(self, runtime: ModelRuntime, seconds: int = 30, speak: bool = True) -> None:
        super().__init__()
        self.runtime = runtime
        self.seconds = int(seconds)
        self.speak = bool(speak)
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            if self._stop_requested:
                return

            self.progress.emit(f"Auto listening, max {self.seconds}s...")

            text = self.runtime.listen_auto(
                max_seconds=self.seconds,
                should_stop=lambda: self._stop_requested,
            )

            if self._stop_requested:
                return

            if not text:
                text = "I did not hear anything clearly."

            self.user_text.emit(text)
            self.progress.emit("Thinking...")

            def on_step(event: str, data: dict) -> None:
                if self._stop_requested:
                    return
                if event == "thinking":
                    step = data.get("step", 1)
                    self.progress.emit(f"🤖 [Agent] Thinking (step {step})...")
                elif event == "tool_start":
                    tool = data.get("tool", "")
                    self.progress.emit(f"🔍 [Agent] Calling tool: {tool}...")
                elif event == "tool_end":
                    tool = data.get("tool", "")
                    self.progress.emit(f"✅ [Agent] Tool '{tool}' finished.")
                elif event == "synthesizing":
                    self.progress.emit("✍️ [Agent] Synthesizing final answer...")

            response = self.runtime.ask(text, on_step_callback=on_step)
            if self._stop_requested:
                return

            self.ai_response.emit(response)

            if self.speak and not self._stop_requested:
                self.progress.emit("Speaking...")
                self.runtime.speak(response)

            if not self._stop_requested:
                self.progress.emit("Done.")
                self.completed.emit()

        except Exception as exc:
            if not self._stop_requested:
                self.error.emit(str(exc))


class VoiceTypeWorker(QThread):
    progress = Signal(str)
    transcribed_text = Signal(str)
    completed = Signal()
    error = Signal(str)

    def __init__(self, runtime: ModelRuntime, seconds: int = 30) -> None:
        super().__init__()
        self.runtime = runtime
        self.seconds = int(seconds)
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            if self._stop_requested:
                return

            self.progress.emit(f"🎙️ Auto listening for English input (max {self.seconds}s)...")
            text = self.runtime.listen_auto(
                max_seconds=self.seconds,
                language="en",
                should_stop=lambda: self._stop_requested,
            )
            if self._stop_requested:
                return

            self.transcribed_text.emit(text)
            self.progress.emit("Voice transcribed.")
            self.completed.emit()
        except Exception as exc:
            if not self._stop_requested:
                self.error.emit(str(exc))


class LiveChatWorker(QThread):
    progress = Signal(str)
    user_text = Signal(str)
    partial_response = Signal(str)
    speech_sentence = Signal(str)
    ai_response = Signal(str)
    completed = Signal()
    error = Signal(str)

    def __init__(
        self,
        runtime: ModelRuntime,
        seconds: int = 20,
        pause_after_speech: float = 0.65,
    ) -> None:
        super().__init__()
        self.runtime = runtime
        self.seconds = int(seconds)
        self.pause_after_speech = float(pause_after_speech)
        self._stop_requested = False
        self._last_ai_utterance = ""

    def request_stop(self) -> None:
        self._stop_requested = True
        try:
            self.runtime.stop_streaming_speech()
        except Exception:
            pass

    def _should_stop(self) -> bool:
        return bool(self._stop_requested)

    @staticmethod
    def _is_acoustic_echo(transcribed: str, last_spoken: str) -> bool:
        t = str(transcribed or "").strip().lower()
        if not t:
            return False

        # Strip all punctuation and normalise whitespace natively
        t_clean = t.translate(str.maketrans("", "", ",.?!;:\"'-\\/_~`*#^&()[]{}<>@$%=+")).strip()
        t_clean = " ".join(t_clean.split())

        # Suppress typical Whisper hallucinations on empty silence / background static
        hallucination_phrases = {
            "thank you for watching", "thanks for watching", "subtitles by",
            "please subscribe", "like and subscribe", "all rights reserved",
        }
        if t_clean in hallucination_phrases:
            return True

        s = str(last_spoken or "").strip().lower()
        if not s:
            return False

        s_clean = s.translate(str.maketrans("", "", ",.?!;:\"'-\\/_~`*#^&()[]{}<>@$%=+")).strip()
        s_clean = " ".join(s_clean.split())

        # Suppress if user transcription directly mirrors AI output (speaker echo)
        if len(t_clean) >= 12 and (t_clean in s_clean or s_clean in t_clean):
            return True

        from difflib import SequenceMatcher
        if len(t_clean) >= 12 and SequenceMatcher(None, t_clean, s_clean).ratio() >= 0.70:
            return True

        return False

    def run(self) -> None:
        try:
            target_lang = "zh" if getattr(self.runtime, "response_language", "en") == "zh" else "en"
            start_msg = "Live chat started." if target_lang == "en" else "实时对话已启动。"
            self.progress.emit(start_msg)

            while not self._stop_requested:
                try:
                    # Release any lingering audio handles before opening microphone
                    safe_sd_stop()

                    # STATE 1: LISTENING
                    listen_hint = (
                        "🟢 Listening... Please speak into microphone (English)."
                        if target_lang == "en"
                        else "🟢 正在倾听... 请对麦克风说话。"
                    )
                    self.progress.emit(listen_hint)

                    # Adaptive silence auto-stop ASR
                    text = self.runtime.listen_auto(
                        max_seconds=self.seconds,
                        language=target_lang,
                        should_stop=self._should_stop,
                    )
                    text = str(text or "").strip()

                    if self._stop_requested:
                        break

                    if not text:
                        time.sleep(0.12)
                        continue

                    # STATE 2: ECHO GUARD & VISUAL IMMEDIATE FEEDBACK
                    if self._last_ai_utterance and self._is_acoustic_echo(text, self._last_ai_utterance):
                        self.progress.emit("🛡️ Suppressed acoustic echo from speakers. Listening again...")
                        time.sleep(0.25)
                        continue

                    # Deliver user speech text to HUD/chat box immediately
                    self.user_text.emit(text)
                    self.progress.emit("⚡ Thinking and streaming response...")

                    # STATE 3: THINKING & SPEAKING (DUAL-WORKER PIPELINE)
                    response = self.runtime.ask_stream_and_speak(
                        text=text,
                        live_mode=True,
                        live_fast_mode=True,
                        max_tokens=1024,
                        sentence_max_chars=180,
                        on_token=lambda token: self.partial_response.emit(token),
                        on_sentence=lambda sentence: self.speech_sentence.emit(sentence),
                        on_status=lambda status: self.progress.emit(status),
                        should_stop=self._should_stop,
                    )

                    response = str(response or "").strip()

                    if self._stop_requested:
                        break

                    if not response:
                        response = "I am listening. What do you have for me?" if target_lang == "en" else "我在听，请讲。"

                    self._last_ai_utterance = response
                    self.ai_response.emit(response)

                    if self._stop_requested:
                        break

                    # STATE 4: ACOUSTIC REVERB DRAIN GUARD (350ms)
                    self.progress.emit("✅ Ready for next question.")
                    drain_time = max(0.35, self.pause_after_speech)
                    time.sleep(drain_time)

                except Exception as turn_exc:
                    if self._stop_requested:
                        break
                    err_name = type(turn_exc).__name__
                    print(f"[LiveChatWorker] Turn recovered ({err_name}): {turn_exc}")
                    safe_sd_stop()
                    time.sleep(0.3)
                    continue

            self.progress.emit("Live chat stopped.")

        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            # Always notify the UI so the session state/HUD is reset, even after an error
            self.completed.emit()


class BatchADRWorker(QThread):
    progress = Signal(str)
    take_rendered = Signal(int, int, str, float, float, float)
    completed = Signal(list)
    error = Signal(str)

    def __init__(self, runtime: ModelRuntime, lines: list[str]) -> None:
        super().__init__()
        self.runtime = runtime
        self.lines = [s.strip() for s in lines if s.strip()]
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            self.progress.emit(f"🎬 Batch ADR started ({len(self.lines)} takes)...")

            def cb(idx: int, total: int, line: str, synth_t: float, dur: float, rtf: float):
                if not self._stop_requested:
                    self.take_rendered.emit(idx, total, line, synth_t, dur, rtf)

            results = self.runtime.batch_render_adr(
                self.lines,
                callback=cb,
                stop_requested=lambda: self._stop_requested,
            )
            if not self._stop_requested:
                self.progress.emit("🎬 Batch ADR render finished.")
                self.completed.emit(results)
            else:
                self.progress.emit("🎬 Batch ADR stopped.")
        except Exception as exc:
            if not self._stop_requested:
                self.error.emit(str(exc))


class AnalyzeImageWorker(QThread):
    progress = Signal(str)
    completed = Signal(str, str)
    error = Signal(str)

    def __init__(
        self,
        runtime: ModelRuntime,
        image_path: Path,
        question: str,
    ) -> None:
        super().__init__()
        self.runtime = runtime
        self.image_path = Path(image_path)
        self.question = question

    def run(self) -> None:
        msg = (
            "Visual analysis excluded: Real-time Qwen-VL model is decommissioned to allocate 100% "
            "of 8GB GPU VRAM for the core studio audio pipeline (Faster-Whisper, Gemma-4, F5-TTS)."
        )
        self.completed.emit(msg, msg)


class SpeakOnlyWorker(QThread):
    progress = Signal(str)
    completed = Signal()
    error = Signal(str)

    def __init__(self, runtime: ModelRuntime, text: str) -> None:
        super().__init__()
        self.runtime = runtime
        self.text = text
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            if self._stop_requested:
                return
            self.progress.emit("Speaking...")
            self.runtime.speak(self.text)
            if not self._stop_requested:
                self.progress.emit("Done.")
                self.completed.emit()
        except Exception as exc:
            if not self._stop_requested:
                self.error.emit(str(exc))


class DirectDubWorker(QThread):
    progress = Signal(str)
    completed = Signal(str, float, float, float)
    error = Signal(str)

    def __init__(self, runtime: ModelRuntime, text: str) -> None:
        super().__init__()
        self.runtime = runtime
        self.text = text
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            if self._stop_requested:
                return
            engine_label = "F5-TTS" if getattr(self.runtime, "tts_engine", "") == "f5_tts" else "XTTS"
            self.progress.emit(f"🎙️ Synthesizing dialogue with {engine_label}...")
            clean_text, detected_emotion = self.runtime.gemma.emotion.parse_and_strip_emotion_tags(self.text)
            clean_text = self.runtime.gemma.emotion.format_dialogue_prosody(clean_text)
            profile = self.runtime.gemma.emotion.get_acoustic_profile(self.runtime.root_dir, detected_emotion)

            take_dir = self.runtime.root_dir / "output"
            take_dir.mkdir(parents=True, exist_ok=True)
            timestamp = int(time.time())
            take_file = take_dir / f"direct_take_{timestamp}.wav"

            synth_kwargs = {
                "text": clean_text,
                "output_path": take_file,
                "speaker_wav": profile["speaker_wav"],
                "speed": profile["speed"],
                "play_audio": True,
            }
            if getattr(self.runtime, "tts_engine", "") == "f5_tts":
                synth_kwargs["nfe_step"] = 24

            out_file, synth_time, audio_sec, rtf = self.runtime.tts.synthesize_to_file(**synth_kwargs)
            try:
                import shutil
                shutil.copy2(str(out_file), str(self.runtime.tts.output_path))
            except Exception:
                pass

            self.progress.emit("Done.")
            self.completed.emit(str(out_file), synth_time, audio_sec, rtf)
        except Exception as exc:
            self.error.emit(str(exc))


class RecordReferenceWorker(QThread):
    progress = Signal(str)
    completed = Signal()
    error = Signal(str)

    def __init__(
        self,
        runtime: ModelRuntime,
        seconds: int = 8,
        target_path: Path | str | None = None,
        auto_generate_emotion_bank: bool = True,
    ) -> None:
        super().__init__()
        self.runtime = runtime
        self.seconds = int(seconds)
        self.target_path = target_path
        self.auto_generate_emotion_bank = auto_generate_emotion_bank
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            if self._stop_requested:
                return
            target_name = Path(self.target_path).name if self.target_path else "reference.wav"
            self.progress.emit(f"Recording voice sample for {self.seconds}s into {target_name}...")
            self.runtime.record_reference(
                seconds=self.seconds,
                target_path=self.target_path,
                auto_generate_emotion_bank=self.auto_generate_emotion_bank,
            )
            if not self._stop_requested:
                self.progress.emit(f"Voice sample saved: {target_name}")
                self.completed.emit()
        except Exception as exc:
            if not self._stop_requested:
                self.error.emit(str(exc))


class WebKnowledgeWorker(QThread):
    progress = Signal(str)
    completed = Signal(str)
    error = Signal(str)

    def __init__(
        self,
        mode: str,
        value: str = "",
        max_results: int = 3,
        rebuild: bool = True,
    ) -> None:
        super().__init__()
        self.mode = str(mode)
        self.value = str(value or "").strip()
        self.max_results = int(max_results)
        self.rebuild = bool(rebuild)
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            from core.web_knowledge import WebKnowledgeIngestor

            ingestor = WebKnowledgeIngestor(root_dir=ROOT_DIR)
            lines: list[str] = []

            if self.mode == "search":
                if not self.value:
                    raise ValueError("Web search query is empty.")

                self.progress.emit("🌐 Searching web...")
                documents, errors = ingestor.search_and_ingest(
                    query=self.value,
                    max_results=self.max_results,
                )

                lines.append(f"Web search query: {self.value}")
                lines.append(f"Saved documents: {len(documents)}")

                for index, document in enumerate(documents, start=1):
                    lines.append(
                        f"{index}. {document.title}\n"
                        f"   URL: {document.url}\n"
                        f"   Path: {document.saved_path}\n"
                        f"   Text chars: {document.text_chars}"
                    )

                if errors:
                    lines.append("")
                    lines.append("Pages skipped or failed:")
                    for error in errors[:5]:
                        lines.append(f"- {error}")

            elif self.mode == "url":
                if not self.value:
                    raise ValueError("URL is empty.")

                self.progress.emit("🌐 Crawling URL...")
                document = ingestor.crawl_and_save(self.value)

                lines.append("Crawled URL successfully.")
                lines.append(f"Title: {document.title}")
                lines.append(f"URL: {document.url}")
                lines.append(f"Saved path: {document.saved_path}")
                lines.append(f"Text chars: {document.text_chars}")

            elif self.mode == "rebuild":
                self.progress.emit("🔁 Rebuilding RAG...")
                output = ingestor.rebuild_rag_index()
                lines.append("RAG rebuild completed.")
                lines.append(output)

            else:
                raise ValueError(f"Unsupported web knowledge mode: {self.mode}")

            if self.rebuild and self.mode in {"search", "url"}:
                self.progress.emit("🔁 Rebuilding RAG...")
                output = ingestor.rebuild_rag_index()
                lines.append("")
                lines.append("RAG rebuild completed.")
                lines.append(output)

            self.progress.emit("✅ Web knowledge ready.")
            self.completed.emit("\n".join(lines).strip())

        except Exception as exc:
            self.error.emit(str(exc))


class LiveChatDialog(QDialog):
    """
    Dedicated immersive HUD window for real-time hands-free conversation.
    Instantly stops all audio capture, LLM streaming, and speech synthesis upon exit.
    """
    closed = Signal()

    def __init__(self, parent: MainWindow) -> None:
        super().__init__(parent)
        self.main_win = parent
        self.setObjectName("liveChatDialog")
        self.setWindowTitle(t("live_dialog_title", self.main_win.current_lang))
        self._is_closing = False
        self._streaming_active = False

        # Responsive sizing based on available desktop area
        screen = self.main_win.screen() if self.main_win else QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        if avail:
            dlg_w = min(740, max(520, int(avail.width() * 0.55)))
            dlg_h = min(480, max(360, int(avail.height() * 0.55)))
            self.resize(dlg_w, dlg_h)
        else:
            self.resize(700, 460)
        self.setMinimumSize(460, 320)

        self._build_ui()
        self._apply_style()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        # Header bar
        header_row = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)

        self.title_lbl = QLabel(t("live_dialog_header", self.main_win.current_lang))
        self.title_lbl.setStyleSheet("color: #38bdf8; font-size: 15px; font-weight: bold;")
        title_box.addWidget(self.title_lbl)

        # Show active voice and lore info
        voice_name = "Default Reference"
        if hasattr(self.main_win, "character_voice_combo") and self.main_win.character_voice_combo.currentText():
            voice_name = self.main_win.character_voice_combo.currentText()
        elif hasattr(self.main_win, "current_speaker_wav") and self.main_win.current_speaker_wav:
            voice_name = self.main_win.current_speaker_wav.stem

        is_en = (self.main_win.current_lang == "en")
        script_title = "Freestyle Scene" if is_en else "自由发挥 (Freestyle)"
        if self.main_win.current_script_info and self.main_win.current_script_info.get("title"):
            script_title = f"《{self.main_win.current_script_info.get('title')}》"

        voice_lbl = "Voice" if is_en else "音色"
        world_lbl = "Scene" if is_en else "世界观"
        self.subtitle_lbl = QLabel(f"🎭 {voice_lbl}: {voice_name}   |   🎬 {world_lbl}: {script_title}")
        self.subtitle_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
        title_box.addWidget(self.subtitle_lbl)

        header_row.addLayout(title_box)
        header_row.addStretch()

        # Status badge with glow
        init_badge = "🟢 Listening... Please speak into microphone" if is_en else "🟢 正在倾听... 请对麦克风说话"
        self.status_badge = QLabel(init_badge)
        self.status_badge.setStyleSheet(
            "background: rgba(34, 197, 94, 0.18); color: #4ade80; "
            "border: 1px solid rgba(74, 222, 128, 0.45); border-radius: 10px; "
            "padding: 5px 12px; font-size: 12px; font-weight: bold;"
        )
        header_row.addWidget(self.status_badge)
        layout.addLayout(header_row)

        # Dialogue History View
        self.dialogue_box = QTextEdit()
        self.dialogue_box.setReadOnly(True)
        self.dialogue_box.setStyleSheet(
            "background-color: #070b13; color: #f1f5f9; border: 1px solid #1e293b; "
            "border-radius: 10px; padding: 10px; font-size: 13px; font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif;"
        )
        layout.addWidget(self.dialogue_box, stretch=1)

        # Footer control bar
        footer = QHBoxLayout()
        footer.setSpacing(10)

        self.hint_lbl = QLabel(t("live_dialog_hint", self.main_win.current_lang))
        self.hint_lbl.setStyleSheet("color: #64748b; font-size: 11px;")
        footer.addWidget(self.hint_lbl)
        footer.addStretch()

        # Prominent Red Exit Button
        self.exit_btn = QPushButton(t("live_dialog_exit_btn", self.main_win.current_lang))
        self.exit_btn.setStyleSheet(
            "QPushButton {"
            "  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #dc2626, stop:1 #b91c1c);"
            "  color: #ffffff; font-weight: bold; font-size: 12px; "
            "  border: 1px solid #ef4444; border-radius: 7px; padding: 6px 20px; min-height: 22px;"
            "}"
            "QPushButton:hover {"
            "  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #ef4444, stop:1 #dc2626);"
            "}"
            "QPushButton:pressed {"
            "  background: #991b1b;"
            "}"
        )
        self.exit_btn.setAutoDefault(False)
        self.exit_btn.setDefault(False)
        self.exit_btn.clicked.connect(self._on_exit_clicked)
        footer.addWidget(self.exit_btn)

        layout.addLayout(footer)

    def _apply_style(self) -> None:
        self.setStyleSheet("""
            QDialog#liveChatDialog {
                background-color: #090e18;
                border: 1.5px solid #2563eb;
                border-radius: 12px;
            }
        """)

    def set_status(self, text: str) -> None:
        if self._is_closing:
            return
        if "Listening" in text or "倾听" in text or "speak" in text.lower():
            self.status_badge.setText(f"🟢 {text}")
            self.status_badge.setStyleSheet(
                "background: rgba(34, 197, 94, 0.18); color: #4ade80; "
                "border: 1px solid rgba(74, 222, 128, 0.45); border-radius: 10px; "
                "padding: 5px 12px; font-size: 12px; font-weight: bold;"
            )
        elif "Thinking" in text or "思考" in text or "Streaming" in text:
            self.status_badge.setText(f"💭 {text}")
            self.status_badge.setStyleSheet(
                "background: rgba(147, 51, 234, 0.18); color: #c084fc; "
                "border: 1px solid rgba(192, 132, 252, 0.45); border-radius: 10px; "
                "padding: 5px 12px; font-size: 12px; font-weight: bold;"
            )
        elif "Speaking" in text or "配音" in text or "朗读" in text:
            self.status_badge.setText(f"🔊 {text}")
            self.status_badge.setStyleSheet(
                "background: rgba(59, 130, 246, 0.18); color: #60a5fa; "
                "border: 1px solid rgba(96, 165, 250, 0.45); border-radius: 10px; "
                "padding: 5px 12px; font-size: 12px; font-weight: bold;"
            )
        else:
            self.status_badge.setText(text)

    def add_user_line(self, text: str) -> None:
        if self._is_closing:
            return
        self.dialogue_box.moveCursor(QTextCursor.End)
        user_lbl = "You" if self.main_win.current_lang == "en" else "你"
        self.dialogue_box.insertPlainText(f"\n🗣️ {user_lbl}: {text}\n🤖 AI: ")
        self._streaming_active = True
        self.dialogue_box.moveCursor(QTextCursor.End)

    def append_ai_token(self, token: str) -> None:
        if self._is_closing:
            return
        self.dialogue_box.moveCursor(QTextCursor.End)
        self.dialogue_box.insertPlainText(token)
        self.dialogue_box.moveCursor(QTextCursor.End)

    def finish_ai_line(self, response: str) -> None:
        if self._is_closing:
            return
        if self._streaming_active:
            content = self.dialogue_box.toPlainText()
            if content.endswith("🤖 AI: "):
                self.dialogue_box.moveCursor(QTextCursor.End)
                self.dialogue_box.insertPlainText(str(response or ""))
            self.dialogue_box.moveCursor(QTextCursor.End)
            self.dialogue_box.insertPlainText("\n")
            self._streaming_active = False

    def _on_exit_clicked(self) -> None:
        if self._is_closing:
            return
        self._is_closing = True
        self.close()

    def closeEvent(self, event) -> None:
        if self._is_closing:
            event.accept()
            return
        self._is_closing = True
        event.accept()
        QTimer.singleShot(0, self.main_win._stop_live_chat)

    def reject(self) -> None:
        # Prevent accidental Escape key from abruptly terminating hands-free live chat
        # The user must explicitly click the red Exit button or the window close button.
        if self._is_closing:
            super().reject()
            return

    def keyPressEvent(self, event) -> None:
        # Ignore Escape, Enter, and Return keys to prevent accidental termination
        if event.key() in (Qt.Key_Escape, Qt.Key_Return, Qt.Key_Enter):
            event.ignore()
            return
        super().keyPressEvent(event)


# ==================== Main Window ====================


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.runtime: ModelRuntime | None = None
        self.settings = AppSettings.load(ROOT_DIR)
        self.selected_file_path: Path | None = None
        self.selected_image_path: Path | None = None
        self.current_chart_path: Path | None = None
        self.current_lang: str = getattr(self.settings, "ui_language", "zh")

        self.live_worker: LiveChatWorker | None = None
        self.live_dialog: LiveChatDialog | None = None
        self.live_chat_active = False
        self._live_ai_stream_open = False
        # Live session asked to stop but its worker thread is still finishing its current step
        self._live_shutting_down = False
        # Keep references to winding-down QThreads so they are never destroyed while running
        self._retiring_workers: list[QThread] = []

        self.current_script_info: dict | None = None
        self.current_script_context: str = ""
        self.current_speaker_wav: Path | None = ROOT_DIR / "data" / "reference.wav"

        # Responsive sizing based on available desktop area (supports 1080p, 2K with 125%/150%/175% scaling)
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        if avail:
            win_w = min(1220, max(920, int(avail.width() * 0.90)))
            win_h = min(820, max(560, int(avail.height() * 0.88)))
            self.resize(win_w, win_h)
            self.move(avail.x() + (avail.width() - win_w) // 2, avail.y() + (avail.height() - win_h) // 2)
        else:
            self.resize(1140, 680)
        self.setMinimumSize(860, 500)

        self._build_ui()
        self._refresh_character_voice_combo(preserve_selection=True)
        if hasattr(self, "rehearsal_deck") and self.rehearsal_deck and self.rehearsal_deck.engine.active_script:
            self._on_script_deck_changed(self.rehearsal_deck.engine.active_script)

        self._apply_gemini_theme()
        self._apply_language(self.current_lang)
        self._set_runtime_ready(False)

        if self.settings.auto_load_on_start:
            QTimer.singleShot(500, self._load_runtime)

    def _build_ui(self) -> None:
        bg_path = ROOT_DIR / "assets" / "ui" / "gemini_bg.png"
        if not bg_path.exists():
            bg_path = ROOT_DIR / "assets" / "ui" / "cute_ui_bg.png"

        self.bg_widget = BackgroundWidget(bg_path=bg_path)
        self.setCentralWidget(self.bg_widget)

        root_layout = QVBoxLayout(self.bg_widget)
        root_layout.setContentsMargins(12, 8, 12, 8)
        root_layout.setSpacing(8)

        # ---------------- 1. Top Header Bar ----------------
        top_bar = QFrame()
        top_bar.setObjectName("topBar")
        top_bar.setFixedHeight(48)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(12, 4, 12, 4)

        # Logo & Title
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        self.title_label = QLabel("🎬 LocalStudio")
        self.title_label.setObjectName("mainTitle")
        self.sub_label = QLabel(t("app_subtitle", self.current_lang))
        self.sub_label.setObjectName("mainSubtitle")
        title_box.addWidget(self.title_label)
        title_box.addWidget(self.sub_label)
        top_layout.addLayout(title_box)

        top_layout.addStretch()

        # Language Switcher Button (Prominent & Fast)
        self.lang_toggle_btn = QPushButton(t("btn_lang_toggle", self.current_lang))
        self.lang_toggle_btn.setObjectName("headerBtn")
        self.lang_toggle_btn.setFixedHeight(28)
        self.lang_toggle_btn.clicked.connect(self._toggle_ui_language)
        top_layout.addWidget(self.lang_toggle_btn)

        # Status Pill Badge
        self.status_label = QLabel(t("status_offline", self.current_lang))
        self.status_label.setObjectName("statusBadge")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setFixedHeight(28)
        top_layout.addWidget(self.status_label)

        # Header Quick Action Buttons
        self.load_button = QPushButton("☁️ Load Engines")
        self.load_button.setObjectName("headerBtnPrimary")
        self.load_button.setFixedHeight(28)
        self.load_button.clicked.connect(self._load_runtime)
        top_layout.addWidget(self.load_button)

        self.clear_history_button = QPushButton("🧹 Clear Slate")
        self.clear_history_button.setObjectName("headerBtn")
        self.clear_history_button.setFixedHeight(28)
        self.clear_history_button.clicked.connect(self._clear_history)
        top_layout.addWidget(self.clear_history_button)

        self.stop_audio_button = QPushButton("🛑 Stop Audio")
        self.stop_audio_button.setObjectName("headerBtnStop")
        self.stop_audio_button.setFixedHeight(28)
        self.stop_audio_button.clicked.connect(self._stop_audio)
        top_layout.addWidget(self.stop_audio_button)

        root_layout.addWidget(top_bar)

        # ---------------- 2. Main Content Splitter (Left: Chat / Right: Sidebar) ----------------
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setObjectName("mainSplitter")
        self.splitter.setHandleWidth(8)

        # ===== LEFT: Gemini-Style Chat & Prompt Column =====
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        # Chat Transcript Area
        self.chat_card = QFrame()
        self.chat_card.setObjectName("chatCard")
        self.chat_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        chat_card_layout = QVBoxLayout(self.chat_card)
        chat_card_layout.setContentsMargins(10, 10, 10, 10)

        chat_header = QHBoxLayout()
        self.chat_title = QLabel("🎙️ Real-Time Line Rehearsal & Audition Transcript")
        self.chat_title.setObjectName("sectionTitle")
        chat_header.addWidget(self.chat_title)
        chat_header.addStretch()
        chat_card_layout.addLayout(chat_header)

        self.response_box = QTextEdit()
        self.response_box.setObjectName("responseBox")
        self.response_box.setReadOnly(True)
        self.response_box.setPlaceholderText("Dialogue takes, live voice chat exchanges, and ADR logs appear here...")
        self.response_box.setMinimumHeight(80)
        chat_card_layout.addWidget(self.response_box)

        # Chart & Trend Preview Card removed from UI per specification
        self.chart_preview_box = None
        self.chart_image_label = None
        self.chart_title = None
        self.open_chart_button = None
        self.close_chart_button = None

        # Universal Screenplay & Production Asset Attachment Strip
        self.file_strip = QFrame()
        self.file_strip.setObjectName("imageStrip")
        file_strip_layout = QHBoxLayout(self.file_strip)
        file_strip_layout.setContentsMargins(10, 4, 10, 4)

        self.file_label = QLabel(t("no_file_attached", self.current_lang))
        self.file_label.setObjectName("imageStripText")
        file_strip_layout.addWidget(self.file_label)

        file_strip_layout.addStretch()

        self.clear_file_button = QPushButton(t("btn_remove_file", self.current_lang))
        self.clear_file_button.setObjectName("toolBtnDanger")
        self.clear_file_button.clicked.connect(self._clear_file)
        file_strip_layout.addWidget(self.clear_file_button)

        self.freestyle_file_btn = None
        self.inspect_file_button = None
        self.plot_chart_button = None

        self.file_strip.setVisible(False)
        chat_card_layout.addWidget(self.file_strip)

        left_layout.addWidget(self.chat_card, stretch=1)

        # Gemini Floating Prompt Dock (Bottom Input Container)
        prompt_dock = QFrame()
        prompt_dock.setObjectName("promptDock")
        prompt_dock.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        dock_layout = QVBoxLayout(prompt_dock)
        dock_layout.setContentsMargins(10, 6, 10, 6)
        dock_layout.setSpacing(4)

        # Text input box
        self.input_box = QTextEdit()
        self.input_box.setObjectName("geminiInput")
        self.input_box.setPlaceholderText("Enter dialogue line, director instruction, or plain text for direct dubbing...")
        self.input_box.setPlainText(self.settings.default_user_text)
        self.input_box.setMaximumHeight(56)
        self.input_box.setMinimumHeight(38)
        dock_layout.addWidget(self.input_box)

        # Row 1: Vocal Performance & Speech Actions
        action_row1 = QHBoxLayout()
        action_row1.setSpacing(6)

        # 1. SEND / CHAT (Primary Action)
        self.ask_speak_button = QPushButton(t("btn_send_chat", self.current_lang))
        self.ask_speak_button.setObjectName("sendBtn")
        self.ask_speak_button.setFixedHeight(28)
        self.ask_speak_button.setToolTip(t("btn_send_chat_tip", self.current_lang))
        self.ask_speak_button.clicked.connect(self._ask_and_speak)
        action_row1.addWidget(self.ask_speak_button)

        # 2. VOICE INPUT / DICTATION
        self.voice_type_button = QPushButton(t("btn_voice_input", self.current_lang))
        self.voice_type_button.setObjectName("dockActionBtnVoiceType")
        self.voice_type_button.setFixedHeight(28)
        self.voice_type_button.setToolTip(t("btn_voice_input_tip", self.current_lang))
        self.voice_type_button.clicked.connect(self._voice_type_to_input)
        action_row1.addWidget(self.voice_type_button)
        self.voice_button = self.voice_type_button  # alias

        # 3. LIVE HANDS-FREE CONVERSATION
        self.live_start_button = QPushButton(t("btn_live_start", self.current_lang))
        self.live_start_button.setObjectName("dockActionBtnLive")
        self.live_start_button.setFixedHeight(28)
        self.live_start_button.setToolTip(t("btn_live_start_tip", self.current_lang))
        self.live_start_button.clicked.connect(self._start_live_chat)
        action_row1.addWidget(self.live_start_button)

        self.live_stop_button = QPushButton(t("btn_live_stop", self.current_lang))
        self.live_stop_button.setObjectName("dockActionBtnStop")
        self.live_stop_button.setFixedHeight(28)
        self.live_stop_button.setToolTip("Stop continuous real-time conversation")
        self.live_stop_button.clicked.connect(self._stop_live_chat)
        self.live_stop_button.setVisible(False)
        action_row1.addWidget(self.live_stop_button)

        # 4. DIRECT DUB
        self.direct_dub_button = QPushButton(t("btn_direct_dub", self.current_lang))
        self.direct_dub_button.setObjectName("directDubBtn")
        self.direct_dub_button.setFixedHeight(28)
        self.direct_dub_button.setToolTip(t("btn_direct_dub_tip", self.current_lang))
        self.direct_dub_button.clicked.connect(self._direct_dub_text)
        action_row1.addWidget(self.direct_dub_button)

        # 5. TTS TOGGLE SWITCH
        self.tts_toggle_btn = QPushButton(t("tts_engine_on" if self.settings.tts_enabled else "tts_engine_off", self.current_lang))
        self.tts_toggle_btn.setObjectName("ttsToggleBtnOn" if self.settings.tts_enabled else "ttsToggleBtnOff")
        self.tts_toggle_btn.setFixedHeight(28)
        self.tts_toggle_btn.setToolTip(t("tts_engine_tip", self.current_lang))
        self.tts_toggle_btn.clicked.connect(self._toggle_tts)
        action_row1.addWidget(self.tts_toggle_btn)

        action_row1.addStretch()
        dock_layout.addLayout(action_row1)

        # Row 2: Screenplay Ingestion & Production Tools
        action_row2 = QHBoxLayout()
        action_row2.setSpacing(6)

        # 6. ATTACH SCRIPT / FILE
        self.choose_file_button = QPushButton(t("btn_attach_script", self.current_lang))
        self.choose_file_button.setObjectName("dockActionBtn")
        self.choose_file_button.setFixedHeight(28)
        self.choose_file_button.setToolTip(t("btn_attach_script_tip", self.current_lang))
        self.choose_file_button.clicked.connect(self._choose_file)
        action_row2.addWidget(self.choose_file_button)

        # 7. BATCH ADR
        self.batch_adr_button = QPushButton(t("btn_batch_adr", self.current_lang))
        self.batch_adr_button.setObjectName("dockActionBtn")
        self.batch_adr_button.setFixedHeight(28)
        self.batch_adr_button.setToolTip(t("btn_batch_adr_tip", self.current_lang))
        self.batch_adr_button.clicked.connect(self._batch_adr_render)
        action_row2.addWidget(self.batch_adr_button)

        self.freestyle_dock_btn = None

        action_row2.addStretch()

        # Air-Gapped Security Badge
        self.security_badge = QLabel(t("badge_airgap", self.current_lang))
        self.security_badge.setObjectName("securityBadge")
        action_row2.addWidget(self.security_badge)

        dock_layout.addLayout(action_row2)

        # Replay alias for backward-compatibility
        self.speak_response_button = QPushButton()
        self.speak_response_button.clicked.connect(self._speak_response_again)
        self.speak_response_button.setVisible(False)
        dock_layout.addWidget(self.speak_response_button)

        # Embedded Bottom Universal Script Rehearsal Deck
        from ui.script_rehearsal_widget import ScriptRehearsalWidget
        self.rehearsal_deck = ScriptRehearsalWidget(parent=self, runtime=self.runtime, lang=self.current_lang)
        self.rehearsal_deck.script_changed.connect(self._on_script_deck_changed)
        left_layout.addWidget(self.rehearsal_deck)

        left_layout.addWidget(prompt_dock)

        self.splitter.addWidget(left_container)

        # ===== RIGHT: Sidebar Control & Capabilities Panel =====
        right_scroll = QScrollArea()
        right_scroll.setObjectName("sidebarScroll")
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right_scroll.viewport().setObjectName("sidebarViewport")

        sidebar_widget = QWidget()
        sidebar_widget.setObjectName("sidebarWidget")
        sidebar_layout = QVBoxLayout(sidebar_widget)
        sidebar_layout.setContentsMargins(10, 10, 10, 10)
        sidebar_layout.setSpacing(10)

        # Card 1: ⚙️ Studio Intelligence & Capabilities
        card_persona = QFrame()
        card_persona.setObjectName("glassCard")
        cp_layout = QVBoxLayout(card_persona)
        cp_layout.setContentsMargins(12, 12, 12, 12)
        cp_layout.setSpacing(8)

        self.cp_title = QLabel("⚙️ Studio Intelligence & Capabilities")
        self.cp_title.setObjectName("cardTitle")
        cp_layout.addWidget(self.cp_title)

        # Response Language indicator
        lang_row = QHBoxLayout()
        self.lang_label = QLabel("🌐 Studio Language:")
        self.lang_label.setStyleSheet("color: #94a3b8; font-weight: bold; font-size: 11px;")
        self.language_label = QLabel("🇬🇧 English (Studio Master)")
        self.language_label.setStyleSheet("color: #38bdf8; font-weight: bold; font-size: 11px;")
        lang_row.addWidget(self.lang_label)
        lang_row.addWidget(self.language_label)
        lang_row.addStretch()
        cp_layout.addLayout(lang_row)

        # Capability Checkboxes (2-column balanced grid)
        checks_grid = QGridLayout()
        checks_grid.setSpacing(6)

        self.memory_checkbox = QCheckBox("Scene Memory")
        self.memory_checkbox.setChecked(self.settings.memory_enabled)
        checks_grid.addWidget(self.memory_checkbox, 0, 0)

        self.rag_checkbox = QCheckBox("Show Bible (RAG)")
        self.rag_checkbox.setChecked(self.settings.rag_enabled)
        checks_grid.addWidget(self.rag_checkbox, 0, 1)

        self.agent_checkbox = QCheckBox("Autonomous Agent")
        self.agent_checkbox.setChecked(self.settings.agent_mode)
        self.agent_checkbox.setToolTip("Autonomous Script & Cue Sheet Analysis via MCP")
        checks_grid.addWidget(self.agent_checkbox, 1, 0)

        self.auto_load_checkbox = QCheckBox("Auto-Load Engine")
        self.auto_load_checkbox.setChecked(self.settings.auto_load_on_start)
        checks_grid.addWidget(self.auto_load_checkbox, 1, 1)

        self.tts_checkbox = QCheckBox("F5-TTS Flow Engine")
        self.tts_checkbox.setChecked(self.settings.tts_enabled)
        self.tts_checkbox.setToolTip("Enable F5-TTS Flow Matching voice clone for dialogue takes")
        self.tts_checkbox.toggled.connect(self._on_tts_checkbox_toggled)
        checks_grid.addWidget(self.tts_checkbox, 2, 0)

        self.save_settings_button = QPushButton("💾 Save Config")
        self.save_settings_button.setObjectName("smallBtn")
        self.save_settings_button.clicked.connect(self._save_settings)
        checks_grid.addWidget(self.save_settings_button, 2, 1)

        cp_layout.addLayout(checks_grid)
        sidebar_layout.addWidget(card_persona)

        # Card 2: 🎙️ Actor Voice IP & Studio
        card_audio = QFrame()
        card_audio.setObjectName("glassCard")
        ca_layout = QVBoxLayout(card_audio)
        ca_layout.setContentsMargins(12, 12, 12, 12)
        ca_layout.setSpacing(8)

        self.ca_title = QLabel("🎙️ Actor Voice IP & Studio")
        self.ca_title.setObjectName("cardTitle")
        ca_layout.addWidget(self.ca_title)

        # Character Voice Selection Header & Dropdown
        char_v_header = QHBoxLayout()
        self.lbl_character_voice = QLabel(t("label_character_voice", self.current_lang))
        self.lbl_character_voice.setObjectName("subLabel")
        char_v_header.addWidget(self.lbl_character_voice)
        char_v_header.addStretch()

        self.refresh_voices_button = QPushButton("🔄")
        self.refresh_voices_button.setObjectName("smallBtn")
        self.refresh_voices_button.setFixedSize(28, 24)
        self.refresh_voices_button.setToolTip(t("btn_refresh_voices_tip", self.current_lang))
        self.refresh_voices_button.clicked.connect(lambda: self._refresh_character_voice_combo(preserve_selection=True))
        char_v_header.addWidget(self.refresh_voices_button)
        ca_layout.addLayout(char_v_header)

        self.character_voice_combo = QComboBox()
        self.character_voice_combo.setObjectName("styledCombo")
        self.character_voice_combo.currentIndexChanged.connect(self._on_character_voice_changed)
        ca_layout.addWidget(self.character_voice_combo)

        # CVCG Biometric Security Status Badge (Real-time compliance monitor)
        init_cvcg = "🛡️ CVCG: Initializing biometric consent monitor..." if self.current_lang == "en" else "🛡️ CVCG: 正在初始化声纹合规认证监控..."
        self.cvcg_badge = QLabel(init_cvcg)
        self.cvcg_badge.setWordWrap(True)
        self.cvcg_badge.setStyleSheet("""
            background: rgba(30, 41, 59, 0.7);
            border: 1px solid #3b82f6;
            color: #93c5fd;
            border-radius: 6px;
            padding: 6px 10px;
            font-size: 11px;
            font-weight: bold;
        """)
        ca_layout.addWidget(self.cvcg_badge)

        spin_grid = QGridLayout()
        spin_grid.setSpacing(6)

        self.lbl_vsec = QLabel("Listen Take (s):")
        self.lbl_vsec.setObjectName("subLabel")
        spin_grid.addWidget(self.lbl_vsec, 0, 0)

        self.voice_seconds_spin = QSpinBox()
        self.voice_seconds_spin.setObjectName("styledSpin")
        self.voice_seconds_spin.setRange(2, 60)
        self.voice_seconds_spin.setValue(self.settings.voice_question_seconds)
        spin_grid.addWidget(self.voice_seconds_spin, 0, 1)

        self.lbl_rsec = QLabel("Voice Sample (s):")
        self.lbl_rsec.setObjectName("subLabel")
        spin_grid.addWidget(self.lbl_rsec, 1, 0)

        self.reference_seconds_spin = QSpinBox()
        self.reference_seconds_spin.setObjectName("styledSpin")
        self.reference_seconds_spin.setRange(4, 20)
        self.reference_seconds_spin.setValue(self.settings.reference_voice_seconds)
        spin_grid.addWidget(self.reference_seconds_spin, 1, 1)

        ca_layout.addLayout(spin_grid)

        # Voice Action Buttons Grid
        voice_btn_grid = QGridLayout()
        voice_btn_grid.setSpacing(6)

        self.record_button = QPushButton(t("btn_record_ref", self.current_lang))
        self.record_button.setObjectName("smallBtn")
        self.record_button.setToolTip(t("btn_record_ref_tip", self.current_lang))
        self.record_button.clicked.connect(self._record_reference)
        voice_btn_grid.addWidget(self.record_button, 0, 0)

        self.import_voice_button = QPushButton("📂 Import My Voice WAV")
        self.import_voice_button.setObjectName("smallBtn")
        self.import_voice_button.setToolTip("Import your own pre-recorded WAV audio file as the reference voice")
        self.import_voice_button.clicked.connect(self._import_reference_voice)
        voice_btn_grid.addWidget(self.import_voice_button, 0, 1)

        self.audition_voice_button = QPushButton("🔊 Audition Active Sample")
        self.audition_voice_button.setObjectName("smallBtn")
        self.audition_voice_button.setToolTip("Listen back to the reference audio used for the active character voice")
        self.audition_voice_button.clicked.connect(self._audition_voice_profile)
        voice_btn_grid.addWidget(self.audition_voice_button, 1, 0, 1, 2)

        self.anti_clone_button = QPushButton(t("btn_anti_clone", self.current_lang))
        self.anti_clone_button.setToolTip(t("btn_anti_clone_tip", self.current_lang))
        self.anti_clone_button.setStyleSheet(
            "QPushButton {"
            "  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0f172a, stop:0.5 #1e1b4b, stop:1 #0c4a6e);"
            "  color: #7dd3fc; font-weight: bold; font-size: 11.5px;"
            "  border: 1.5px solid #38bdf8; border-radius: 7px; padding: 6px 10px; min-height: 22px;"
            "}"
            "QPushButton:hover {"
            "  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1e3a8a, stop:1 #0284c7);"
            "  color: #ffffff; border-color: #7dd3fc;"
            "}"
        )
        self.anti_clone_button.clicked.connect(self._open_anti_voice_cloning_dialog)
        voice_btn_grid.addWidget(self.anti_clone_button, 2, 0, 1, 2)

        ca_layout.addLayout(voice_btn_grid)
        sidebar_layout.addWidget(card_audio)

        # Card 3: 🌐 Cultural Slang & Localization Ingestion
        card_web = QFrame()
        card_web.setObjectName("glassCard")
        cw_layout = QVBoxLayout(card_web)
        cw_layout.setContentsMargins(12, 12, 12, 12)
        cw_layout.setSpacing(8)

        self.cw_title = QLabel("🌐 Cultural Slang & Localization")
        self.cw_title.setObjectName("cardTitle")
        cw_layout.addWidget(self.cw_title)

        self.web_input = QLineEdit()
        self.web_input.setObjectName("styledLine")
        self.web_input.setPlaceholderText("Enter target cultural slang, phrases, or show URL...")
        cw_layout.addWidget(self.web_input)

        web_btn_row = QHBoxLayout()
        web_btn_row.setSpacing(6)

        self.web_search_button = QPushButton("🔍 Search")
        self.web_search_button.setObjectName("smallBtn")
        self.web_search_button.clicked.connect(self._web_search_to_rag)
        web_btn_row.addWidget(self.web_search_button)

        self.web_crawl_button = QPushButton("🌐 Crawl")
        self.web_crawl_button.setObjectName("smallBtn")
        self.web_crawl_button.clicked.connect(self._crawl_url_to_rag)
        web_btn_row.addWidget(self.web_crawl_button)

        self.web_rebuild_button = QPushButton("🔁 Rebuild")
        self.web_rebuild_button.setObjectName("smallBtn")
        self.web_rebuild_button.clicked.connect(self._rebuild_rag_index)
        web_btn_row.addWidget(self.web_rebuild_button)

        cw_layout.addLayout(web_btn_row)

        web_opt_row = QHBoxLayout()
        self.web_opt_label = QLabel("Max Pages:")
        self.web_opt_label.setObjectName("subLabel")
        web_opt_row.addWidget(self.web_opt_label)

        self.web_results_spin = QSpinBox()
        self.web_results_spin.setObjectName("styledSpin")
        self.web_results_spin.setRange(1, 5)
        self.web_results_spin.setValue(3)
        web_opt_row.addWidget(self.web_results_spin)

        self.web_auto_rebuild_checkbox = QCheckBox("Auto-RAG")
        self.web_auto_rebuild_checkbox.setChecked(True)
        web_opt_row.addWidget(self.web_auto_rebuild_checkbox)

        cw_layout.addLayout(web_opt_row)
        sidebar_layout.addWidget(card_web)

        # Card 4: 📒 Studio Production & Render Logs
        card_log = QFrame()
        card_log.setObjectName("glassCard")
        cl_layout = QVBoxLayout(card_log)
        cl_layout.setContentsMargins(12, 12, 12, 12)
        cl_layout.setSpacing(6)

        self.cl_title = QLabel("📒 DAW Production & Render Logs")
        self.cl_title.setObjectName("cardTitle")
        cl_layout.addWidget(self.cl_title)

        self.log_box = QTextEdit()
        self.log_box.setObjectName("logBox")
        self.log_box.setReadOnly(True)
        self.log_box.setPlaceholderText("Studio takes, synthesis latency, and RTF metrics will appear here...")
        self.log_box.setMinimumHeight(140)
        cl_layout.addWidget(self.log_box)

        sidebar_layout.addWidget(card_log)
        sidebar_layout.addStretch()

        right_scroll.setWidget(sidebar_widget)
        self.splitter.addWidget(right_scroll)

        # Set initial splitter proportions (70% chat, 30% tools)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([760, 360])

        root_layout.addWidget(self.splitter, stretch=1)

    def _apply_gemini_theme(self) -> None:
        self.setStyleSheet(
            """
            /* Global Application Window */
            QMainWindow {
                background: #080c14;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
            }

            /* Top Navigation Bar */
            QFrame#topBar {
                background: #0d131f;
                border: 1.5px solid #1e293b;
                border-radius: 12px;
            }

            QLabel#mainTitle {
                color: #ffffff;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 16px;
                font-weight: 900;
            }

            QLabel#mainSubtitle {
                color: #94a3b8;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 600;
            }

            QLabel#statusBadge {
                background: #1e293b;
                color: #38bdf8;
                border: 1.5px solid #0284c7;
                border-radius: 10px;
                padding: 3px 12px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 800;
            }

            /* Header Buttons */
            QPushButton#headerBtnPrimary {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2563eb, stop:1 #7c3aed);
                color: #ffffff;
                border: 1px solid #60a5fa;
                border-radius: 8px;
                padding: 3px 12px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 800;
            }
            QPushButton#headerBtnPrimary:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1d4ed8, stop:1 #6d28d9);
                border-color: #93c5fd;
            }
            QPushButton#headerBtnPrimary:disabled {
                background: #1e293b;
                color: #475569;
                border: 1px solid #334155;
            }

            QPushButton#headerBtn {
                background: #1e293b;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 3px 10px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#headerBtn:hover {
                background: #334155;
                border-color: #60a5fa;
                color: #ffffff;
            }

            QPushButton#headerBtnStop {
                background: #7f1d1d;
                color: #fecaca;
                border: 1px solid #ef4444;
                border-radius: 8px;
                padding: 3px 10px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#headerBtnStop:hover {
                background: #991b1b;
                border-color: #f87171;
            }

            /* Splitter */
            QSplitter#mainSplitter::handle {
                background: #1e293b;
                border-radius: 3px;
            }

            /* Left: Chat Container Card */
            QFrame#chatCard {
                background: #0d131f;
                border: 1.5px solid #1e293b;
                border-radius: 12px;
            }

            QLabel#sectionTitle {
                color: #38bdf8;
                font-family: "Microsoft YaHei UI", "PingFang SC", "Segoe UI Variable Text", "Segoe UI", sans-serif;
                font-size: 14px;
                font-weight: 800;
            }

            QTextEdit#responseBox {
                background: #060911;
                color: #f8fafc;
                border: 1px solid #1e293b;
                border-radius: 8px;
                padding: 10px;
                font-family: "Microsoft YaHei UI", "PingFang SC", "Segoe UI Variable Text", "Segoe UI", sans-serif;
                font-size: 13px;
                line-height: 1.6;
                font-weight: 500;
                selection-background-color: #2563eb;
                selection-color: #ffffff;
            }

            /* Image Attachment Strip */
            QFrame#imageStrip {
                background: #0f172a;
                border: 1.5px solid #334155;
                border-radius: 8px;
            }
            QLabel#imageStripText {
                color: #38bdf8;
                font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
                font-weight: 800;
                font-size: 11px;
            }

            /* Gemini-Style Floating Bottom Prompt Dock */
            QFrame#promptDock {
                background: #0d131f;
                border: 1.5px solid #334155;
                border-radius: 12px;
            }

            QTextEdit#geminiInput {
                background: #060911;
                color: #f8fafc;
                border: 1px solid #334155;
                border-radius: 8px;
                font-family: "Microsoft YaHei UI", "PingFang SC", "Segoe UI Variable Text", "Segoe UI", sans-serif;
                font-size: 13px;
                font-weight: 500;
                padding: 6px 8px;
            }
            QTextEdit#geminiInput:focus {
                border: 1.5px solid #38bdf8;
            }

            /* Dock Action Buttons */
            QPushButton#dockActionBtn {
                background: #1e293b;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 4px 10px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#dockActionBtn:hover {
                background: #334155;
                border-color: #60a5fa;
                color: #ffffff;
            }

            QPushButton#dockActionBtnLive {
                background: #065f46;
                color: #ecfdf5;
                border: 1px solid #10b981;
                border-radius: 8px;
                padding: 4px 12px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 800;
            }
            QPushButton#dockActionBtnLive:hover {
                background: #047857;
                border-color: #34d399;
            }

            QPushButton#dockActionBtnStop {
                background: #991b1b;
                color: #fef2f2;
                border: 1px solid #ef4444;
                border-radius: 8px;
                padding: 4px 12px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 800;
            }
            QPushButton#dockActionBtnStop:hover {
                background: #b91c1c;
                border-color: #f87171;
            }

            /* Voice Type to Input Button */
            QPushButton#dockActionBtnVoiceType {
                background: #0c4a6e;
                color: #38bdf8;
                border: 1px solid #0284c7;
                border-radius: 8px;
                padding: 4px 10px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#dockActionBtnVoiceType:hover {
                background: #0369a1;
                border-color: #7dd3fc;
                color: #ffffff;
            }

            /* Freestyle Rehearsal Action Button (Violet Rose Gradient) */
            QPushButton#dockActionBtnFreestyle,
            QPushButton#toolBtnSpecial {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7c3aed, stop:1 #c026d3);
                color: #ffffff;
                border: 1px solid #d946ef;
                border-radius: 8px;
                padding: 4px 11px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 800;
            }
            QPushButton#dockActionBtnFreestyle:hover,
            QPushButton#toolBtnSpecial:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6d28d9, stop:1 #a21caf);
                border-color: #f0abfc;
            }

            /* Language Toggle Button States */
            QPushButton#langToggleBtnZh {
                background: #064e3b;
                color: #34d399;
                border: 1px solid #059669;
                border-radius: 8px;
                padding: 4px 10px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#langToggleBtnZh:hover {
                background: #065f46;
                border-color: #34d399;
            }

            QPushButton#langToggleBtnEn {
                background: #78350f;
                color: #fbbf24;
                border: 1px solid #d97706;
                border-radius: 8px;
                padding: 4px 10px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#langToggleBtnEn:hover {
                background: #92400e;
                border-color: #f59e0b;
            }

            /* TTS Toggle Button States */
            QPushButton#ttsToggleBtnOn {
                background: #1e3a8a;
                color: #60a5fa;
                border: 1px solid #2563eb;
                border-radius: 8px;
                padding: 4px 10px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#ttsToggleBtnOn:hover {
                background: #1d4ed8;
                border-color: #93c5fd;
            }

            QPushButton#ttsToggleBtnOff {
                background: #1e293b;
                color: #94a3b8;
                border: 1px solid #475569;
                border-radius: 8px;
                padding: 4px 10px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#ttsToggleBtnOff:hover {
                background: #334155;
                color: #cbd5e1;
            }

            /* Send Button (Gradient) */
            QPushButton#sendBtn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2563eb, stop:1 #7c3aed);
                color: #ffffff;
                border: 1px solid #60a5fa;
                border-radius: 8px;
                padding: 4px 14px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 12px;
                font-weight: 800;
            }
            QPushButton#sendBtn:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1d4ed8, stop:1 #6d28d9);
                border-color: #93c5fd;
            }
            QPushButton#sendBtn:disabled {
                background: #1e293b;
                color: #475569;
                border: 1px solid #334155;
            }

            /* Direct Dub Button (Amber Rose Gradient) */
            QPushButton#directDubBtn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #d97706, stop:1 #e11d48);
                color: #ffffff;
                border: 1px solid #f59e0b;
                border-radius: 8px;
                padding: 4px 14px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 12px;
                font-weight: 800;
            }
            QPushButton#directDubBtn:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #b45309, stop:1 #be123c);
                border-color: #fbbf24;
            }
            QPushButton#directDubBtn:disabled {
                background: #1e293b;
                color: #475569;
                border: 1px solid #334155;
            }

            /* Security Badge */
            QLabel#securityBadge {
                color: #64748b;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 600;
                padding-right: 4px;
            }

            /* Right Sidebar Scroll Area */
            QScrollArea#sidebarScroll,
            QWidget#sidebarViewport,
            QWidget#sidebarWidget {
                background: transparent;
                background-color: transparent;
                border: none;
            }

            QScrollBar:vertical {
                border: none;
                background: #0a0f1d;
                width: 6px;
                margin: 0px;
                border-radius: 3px;
            }
            QScrollBar::handle:vertical {
                background: #334155;
                min-height: 25px;
                border-radius: 3px;
            }
            QScrollBar::handle:vertical:hover {
                background: #60a5fa;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }

            /* Right Sidebar Cards */
            QFrame#glassCard {
                background: #0d131f;
                border: 1.5px solid #1e293b;
                border-radius: 12px;
            }

            QLabel#cardTitle {
                color: #38bdf8;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 13px;
                font-weight: 800;
            }

            QLabel#subLabel {
                color: #cbd5e1;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 12px;
                font-weight: 700;
            }

            QComboBox#styledCombo,
            QLineEdit#styledLine,
            QSpinBox#styledSpin {
                background: #060911;
                color: #ffffff;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 4px 8px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 12px;
                font-weight: 600;
            }
            QComboBox#styledCombo:focus,
            QLineEdit#styledLine:focus,
            QSpinBox#styledSpin:focus {
                border: 1px solid #38bdf8;
            }

            QComboBox QAbstractItemView {
                background: #0d131f;
                color: #ffffff;
                selection-background-color: #2563eb;
                selection-color: #ffffff;
                border: 1px solid #3b82f6;
                border-radius: 6px;
                padding: 4px;
            }

            QCheckBox {
                color: #cbd5e1;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 12px;
                font-weight: 600;
                spacing: 6px;
            }
            QCheckBox::indicator {
                width: 15px;
                height: 15px;
                border-radius: 4px;
                border: 1.5px solid #475569;
                background: #060911;
            }
            QCheckBox::indicator:checked {
                background: #2563eb;
                border: 1.5px solid #38bdf8;
            }

            QPushButton#smallBtn {
                background: #1e293b;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 4px 10px;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#smallBtn:hover {
                background: #334155;
                border-color: #60a5fa;
                color: #ffffff;
            }

            QPushButton#toolBtn {
                background: #1e3a8a;
                color: #ffffff;
                border: 1px solid #3b82f6;
                border-radius: 6px;
                padding: 3px 8px;
                font-weight: 700;
                font-size: 11px;
            }

            QPushButton#toolBtnDanger {
                background: #7f1d1d;
                color: #ffffff;
                border: 1px solid #ef4444;
                border-radius: 6px;
                padding: 3px 8px;
                font-weight: 700;
                font-size: 11px;
            }

            QFrame#chartPreviewBox {
                background: #0d131f;
                border: 1.5px solid #0284c7;
                border-radius: 10px;
                padding: 6px;
            }
            QLabel#chartTitle {
                color: #38bdf8;
                font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
                font-size: 12px;
                font-weight: 800;
            }
            QLabel#chartImageLabel {
                background: #060911;
                border: 1px solid #1e293b;
                border-radius: 6px;
            }

            QTextEdit#logBox {
                background: #060911;
                color: #38bdf8;
                border: 1px solid #1e293b;
                border-radius: 8px;
                padding: 6px;
                font-family: "Consolas", "Courier New", monospace;
                font-size: 11px;
                font-weight: 600;
            }
            """
        )

    # ==================== Core UI Event Handlers ====================

    def _toggle_tts(self) -> None:
        """Toggle TTS audio output for ordinary Ask."""
        current = bool(self.settings.tts_enabled)
        new_val = not current
        self.settings.tts_enabled = new_val

        if self.runtime is not None:
            self.runtime.set_tts_enabled(new_val)

        self.tts_checkbox.setChecked(new_val)
        self._update_tts_ui(new_val)
        self._log(f"INFO  TTS Voice synthesis toggled to: {'ON 🔊' if new_val else 'OFF 🔇'}")

    def _on_tts_checkbox_toggled(self, checked: bool) -> None:
        self.settings.tts_enabled = bool(checked)
        if self.runtime is not None:
            self.runtime.set_tts_enabled(bool(checked))
        self._update_tts_ui(bool(checked))

    def _update_tts_ui(self, enabled: bool) -> None:
        key = "tts_engine_on" if enabled else "tts_engine_off"
        self.tts_toggle_btn.setText(t(key, self.current_lang))
        if enabled:
            self.tts_toggle_btn.setObjectName("ttsToggleBtnOn")
        else:
            self.tts_toggle_btn.setObjectName("ttsToggleBtnOff")
        self.tts_toggle_btn.setStyle(self.tts_toggle_btn.style())

    def _toggle_ui_language(self) -> None:
        """Toggle UI language between 100% Simplified Chinese ('zh') and 100% English ('en')."""
        self.current_lang = "en" if self.current_lang == "zh" else "zh"
        self.settings.ui_language = self.current_lang
        self.settings.save(ROOT_DIR)
        self._apply_language(self.current_lang)
        self._log(f"INFO  UI Language switched to: {'🇨🇳 简体中文' if self.current_lang == 'zh' else '🇬🇧 English'}")

    def _apply_language(self, lang: str) -> None:
        """Apply 100% complete end-to-end localization across all UI elements, tooltips, and badges."""
        self.current_lang = str(lang or "zh")
        is_zh = (self.current_lang == "zh")

        # 1. Window & Header
        self.setWindowTitle(t("window_title", self.current_lang))
        if hasattr(self, "title_label"):
            self.title_label.setText(t("app_title", self.current_lang))
        if hasattr(self, "sub_label"):
            self.sub_label.setText(t("app_subtitle", self.current_lang))

        # Language toggle button
        if hasattr(self, "lang_toggle_btn"):
            if is_zh:
                self.lang_toggle_btn.setText("🌐 English")
                self.lang_toggle_btn.setObjectName("langToggleBtnZh")
            else:
                self.lang_toggle_btn.setText("🌐 中文")
                self.lang_toggle_btn.setObjectName("langToggleBtnEn")
            self.lang_toggle_btn.setStyle(self.lang_toggle_btn.style())

        # Header buttons
        if hasattr(self, "load_button"):
            self.load_button.setText(t("btn_load_engines", self.current_lang))
        if hasattr(self, "clear_history_button"):
            self.clear_history_button.setText(t("btn_clear_slate", self.current_lang))
        if hasattr(self, "stop_audio_button"):
            self.stop_audio_button.setText(t("btn_stop_audio", self.current_lang))

        # Status badge update
        if hasattr(self, "status_label"):
            if self.runtime is None:
                self.status_label.setText(t("status_offline", self.current_lang))
            else:
                self.status_label.setText(t("status_ready", self.current_lang))

        # 2. Chat Section & Strips
        if hasattr(self, "chat_title"):
            self.chat_title.setText(t("section_chat_title", self.current_lang))
        if hasattr(self, "response_box"):
            self.response_box.setPlaceholderText(t("response_placeholder", self.current_lang))

        if hasattr(self, "file_label") and (self.selected_file_path is None):
            self.file_label.setText(t("no_file_attached", self.current_lang))
        if hasattr(self, "clear_file_button"):
            self.clear_file_button.setText(t("btn_remove_file", self.current_lang))

        # 3. Bottom Prompt Dock
        if hasattr(self, "input_box"):
            self.input_box.setPlaceholderText(t("input_placeholder", self.current_lang))
        if hasattr(self, "ask_speak_button"):
            self.ask_speak_button.setText(t("btn_send_chat", self.current_lang))
            self.ask_speak_button.setToolTip(t("btn_send_chat_tip", self.current_lang))
        if hasattr(self, "voice_type_button"):
            self.voice_type_button.setText(t("btn_voice_input", self.current_lang))
            self.voice_type_button.setToolTip(t("btn_voice_input_tip", self.current_lang))
        if hasattr(self, "live_start_button"):
            self.live_start_button.setText(t("btn_live_start", self.current_lang))
            self.live_start_button.setToolTip(t("btn_live_start_tip", self.current_lang))
        if hasattr(self, "live_stop_button"):
            self.live_stop_button.setText(t("btn_live_stop", self.current_lang))
        if hasattr(self, "direct_dub_button"):
            self.direct_dub_button.setText(t("btn_direct_dub", self.current_lang))
            self.direct_dub_button.setToolTip(t("btn_direct_dub_tip", self.current_lang))
        if hasattr(self, "tts_toggle_btn"):
            tts_key = "tts_engine_on" if self.settings.tts_enabled else "tts_engine_off"
            self.tts_toggle_btn.setText(t(tts_key, self.current_lang))
            self.tts_toggle_btn.setToolTip(t("tts_engine_tip", self.current_lang))
        if hasattr(self, "choose_file_button"):
            self.choose_file_button.setText(t("btn_attach_script", self.current_lang))
            self.choose_file_button.setToolTip(t("btn_attach_script_tip", self.current_lang))
        if hasattr(self, "batch_adr_button"):
            self.batch_adr_button.setText(t("btn_batch_adr", self.current_lang))
            self.batch_adr_button.setToolTip(t("btn_batch_adr_tip", self.current_lang))
        if hasattr(self, "security_badge"):
            self.security_badge.setText(t("badge_airgap", self.current_lang))

        # 4. Universal Script Rehearsal Deck (Bottom Widget)
        if hasattr(self, "rehearsal_deck") and self.rehearsal_deck is not None:
            self.rehearsal_deck.set_language(self.current_lang)

        # 5. Right Sidebar - Card 1 (Persona & Intelligence)
        if hasattr(self, "cp_title"):
            self.cp_title.setText(t("card1_title", self.current_lang))

        if hasattr(self, "lang_label"):
            self.lang_label.setText(t("label_studio_lang", self.current_lang))
        if hasattr(self, "language_label"):
            self.language_label.setText(t("badge_lang_master", self.current_lang))

        if hasattr(self, "memory_checkbox"):
            self.memory_checkbox.setText(t("chk_memory", self.current_lang))
        if hasattr(self, "rag_checkbox"):
            self.rag_checkbox.setText(t("chk_rag", self.current_lang))
        if hasattr(self, "agent_checkbox"):
            self.agent_checkbox.setText(t("chk_agent", self.current_lang))
        if hasattr(self, "tts_checkbox"):
            self.tts_checkbox.setText(t("chk_tts", self.current_lang))
        if hasattr(self, "auto_load_checkbox"):
            self.auto_load_checkbox.setText(t("chk_autoload", self.current_lang))
        if hasattr(self, "save_settings_button"):
            self.save_settings_button.setText(t("btn_save_config", self.current_lang))

        # 6. Right Sidebar - Card 2 (Voice IP & Studio)
        if hasattr(self, "ca_title"):
            self.ca_title.setText(t("card2_title", self.current_lang))
        if hasattr(self, "lbl_character_voice"):
            self.lbl_character_voice.setText(t("label_character_voice", self.current_lang))
        if hasattr(self, "refresh_voices_button"):
            self.refresh_voices_button.setText(t("btn_refresh_voices", self.current_lang))
            self.refresh_voices_button.setToolTip(t("btn_refresh_voices_tip", self.current_lang))
        if hasattr(self, "lbl_vsec"):
            self.lbl_vsec.setText(t("label_listen_sec", self.current_lang))
        if hasattr(self, "lbl_rsec"):
            self.lbl_rsec.setText(t("label_ref_sec", self.current_lang))
        if hasattr(self, "record_button"):
            self.record_button.setText(t("btn_record_ref", self.current_lang))
            self.record_button.setToolTip(t("btn_record_ref_tip", self.current_lang))
        if hasattr(self, "import_voice_button"):
            self.import_voice_button.setText(t("btn_import_ref", self.current_lang))
            self.import_voice_button.setToolTip(t("btn_import_ref_tip", self.current_lang))
        if hasattr(self, "audition_voice_button"):
            self.audition_voice_button.setText(t("btn_audition_ref", self.current_lang))
            self.audition_voice_button.setToolTip(t("btn_audition_ref_tip", self.current_lang))
        if hasattr(self, "anti_clone_button"):
            self.anti_clone_button.setText(t("btn_anti_clone", self.current_lang))
            self.anti_clone_button.setToolTip(t("btn_anti_clone_tip", self.current_lang))

        # 7. Right Sidebar - Card 3 (RAG & Cultural Ingestion)
        if hasattr(self, "cw_title"):
            self.cw_title.setText(t("card3_title", self.current_lang))
        if hasattr(self, "web_input"):
            self.web_input.setPlaceholderText(t("web_placeholder", self.current_lang))
        if hasattr(self, "web_search_button"):
            self.web_search_button.setText(t("btn_web_search", self.current_lang))
        if hasattr(self, "web_crawl_button"):
            self.web_crawl_button.setText(t("btn_web_crawl", self.current_lang))
        if hasattr(self, "web_rebuild_button"):
            self.web_rebuild_button.setText(t("btn_web_rebuild", self.current_lang))
        if hasattr(self, "web_opt_label"):
            self.web_opt_label.setText(t("label_max_pages", self.current_lang))
        if hasattr(self, "web_auto_rebuild_checkbox"):
            self.web_auto_rebuild_checkbox.setText(t("chk_auto_rag", self.current_lang))

        # 8. Right Sidebar - Card 4 (DAW Production Logs)
        if hasattr(self, "cl_title"):
            self.cl_title.setText(t("card4_title", self.current_lang))
        if hasattr(self, "log_box"):
            self.log_box.setPlaceholderText(t("log_placeholder", self.current_lang))

        # 9. Dynamic Language Refresh for Character Voices & CVCG Compliance
        if hasattr(self, "character_voice_combo"):
            self._refresh_character_voice_combo(preserve_selection=True)

        # 10. Update Welcome Banner in Chat Slate if untouched
        if hasattr(self, "response_box"):
            curr_text = self.response_box.toPlainText().strip()
            if not curr_text or "欢迎使用" in curr_text or "Welcome to" in curr_text:
                self.response_box.setText(t("chat_welcome", self.current_lang))

    def _voice_type_to_input(self) -> None:
        """Transcribe user speech and insert directly into the input text box."""
        if self.runtime is None:
            return

        self._set_all_action_buttons(False)
        self._set_stop_audio_enabled(True)

        seconds = int(self.voice_seconds_spin.value())
        self.status_label.setText("🎙️ Listening...")
        self._log(f"INFO  Listening for voice typing into input box (max {seconds}s)...")

        self.voice_type_worker = VoiceTypeWorker(self.runtime, seconds=seconds)
        self.voice_type_worker.progress.connect(self._on_progress)
        self.voice_type_worker.transcribed_text.connect(self._on_voice_typed_text)
        self.voice_type_worker.completed.connect(self._on_action_done)
        self.voice_type_worker.error.connect(self._on_error)
        self.voice_type_worker.start()

    def _on_voice_typed_text(self, text: str) -> None:
        text = str(text or "").strip()
        if not text:
            self._log("WARN  No speech detected for input.")
            return

        curr = self.input_box.toPlainText().strip()
        if curr:
            new_text = f"{curr} {text}"
        else:
            new_text = text
        self.input_box.setPlainText(new_text)
        cursor = self.input_box.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.input_box.setTextCursor(cursor)
        self._log(f"ASR   Typed to input: {text}")

    def _load_runtime(self) -> None:
        self._set_all_action_buttons(False)

        self.status_label.setText("🟡 Loading...")
        self.status_label.setStyleSheet("background: rgba(245, 158, 11, 0.25); color: #fbbf24; border: 1.5px solid rgba(251, 191, 36, 0.5); border-radius: 12px;")
        self._log("INFO  Loading Llama 3.2 3B, XTTS/F5-TTS, and ASR...")

        memory_enabled = bool(self.memory_checkbox.isChecked())
        rag_enabled = bool(self.rag_checkbox.isChecked())
        agent_mode = bool(self.agent_checkbox.isChecked())
        tts_enabled = bool(self.settings.tts_enabled)
        tts_engine = getattr(self.settings, "tts_engine", "f5_tts")

        response_language = str(self.settings.response_language or "en")

        self.load_worker = LoadRuntimeWorker(
            personality_mode="standard",
            personality_enabled=False,
            emotion_enabled=False,
            memory_enabled=memory_enabled,
            rag_enabled=rag_enabled,
            agent_mode=agent_mode,
            tts_enabled=tts_enabled,
            response_language=response_language,
            tts_engine=tts_engine,
        )
        self.load_worker.progress.connect(self._on_progress)
        self.load_worker.loaded.connect(self._on_runtime_loaded)
        self.load_worker.error.connect(self._on_error)
        self.load_worker.start()

    def _on_runtime_loaded(self, runtime: ModelRuntime) -> None:
        self.runtime = runtime

        self.status_label.setText("🟢 Runtime Ready")
        self.status_label.setStyleSheet("background: rgba(37, 99, 235, 0.30); color: #38bdf8; border: 1.5px solid rgba(56, 189, 248, 0.5); border-radius: 12px;")
        self._log("INFO  Runtime ready (Llama 3.2 3B + ASR + TTS).")
        self._log(f"INFO  Agent mode (MCP): {self.runtime.get_agent_mode()}")
        self._log(f"INFO  TTS enabled: {self.runtime.get_tts_enabled()}")
        self._log(f"INFO  Memory state: {self.runtime.get_memory_summary()}")
        self._log(f"INFO  RAG state: {self.runtime.get_rag_summary()}")

        self._set_runtime_ready(True)

        if hasattr(self, "rehearsal_deck") and self.rehearsal_deck is not None:
            self.rehearsal_deck.runtime = runtime
            self.rehearsal_deck.engine.xtts = runtime.xtts
            self.rehearsal_deck.engine.asr = runtime.asr
            self.rehearsal_deck.engine.llm = runtime.gemma

        if self.current_script_context:
            self.runtime.set_script_context(self.current_script_context)
            self._log(f"INFO  Screenplay context active in runtime ({len(self.current_script_context)} chars).")

        # Sync active character voice to runtime
        if hasattr(self, "character_voice_combo") and self.character_voice_combo.currentData():
            wav_path = Path(self.character_voice_combo.currentData())
            if wav_path.exists():
                try:
                    self.runtime.set_speaker_reference(wav_path)
                    self._log(f"INFO  Loaded active character voice into runtime: {self.character_voice_combo.currentText()}")
                except Exception as e:
                    self._log(f"WARN  Sync active voice to runtime: {e}")


    def _ask_and_speak(self) -> None:
        if self.runtime is None:
            return

        # Ensure active script from teleprompter deck is synced if present
        if hasattr(self, "rehearsal_deck") and self.rehearsal_deck and self.rehearsal_deck.engine.active_script:
            if not self.current_script_context or (self.current_script_info and self.current_script_info.get("script_obj") != self.rehearsal_deck.engine.active_script and not self.selected_file_path):
                self._on_script_deck_changed(self.rehearsal_deck.engine.active_script)

        self._sync_runtime_personality()

        text = self.input_box.toPlainText().strip()
        if not text:
            self._log("WARN  No user input.")
            return

        self.response_box.clear()
        self._set_all_action_buttons(False)
        self._set_stop_audio_enabled(True)

        self.status_label.setText("💭 Thinking...")
        self._log(f"USER  {text}" + (f" [Attached File: {self.selected_file_path.name}]" if self.selected_file_path else ""))

        # Attach file context if present
        if self.selected_file_path and self.selected_file_path.exists():
            full_prompt = f"[Attached File: {self.selected_file_path.resolve()}]\n{text}"
        else:
            full_prompt = text

        # Check TTS setting
        speak_audio = bool(self.settings.tts_enabled)

        self.ask_worker = AskSpeakWorker(self.runtime, full_prompt, speak=speak_audio)
        self.ask_worker.progress.connect(self._on_progress)
        self.ask_worker.ai_response.connect(self._on_ai_response)
        self.ask_worker.completed.connect(self._on_action_done)
        self.ask_worker.error.connect(self._on_error)
        self.ask_worker.start()

    def _voice_question(self) -> None:
        if self.runtime is None:
            return

        self._sync_runtime_personality()

        seconds = int(self.voice_seconds_spin.value())

        self.input_box.clear()
        self.response_box.clear()

        self._set_all_action_buttons(False)
        self._set_stop_audio_enabled(True)

        self.status_label.setText("🎙️ Listening...")
        self._log(f"INFO  Auto listening. Max voice time: {seconds} seconds.")

        speak_audio = bool(self.settings.tts_enabled)

        self.voice_worker = VoiceAssistantWorker(self.runtime, seconds=seconds, speak=speak_audio)
        self.voice_worker.progress.connect(self._on_progress)
        self.voice_worker.user_text.connect(self._on_user_text)
        self.voice_worker.ai_response.connect(self._on_ai_response)
        self.voice_worker.completed.connect(self._on_action_done)
        self.voice_worker.error.connect(self._on_error)
        self.voice_worker.start()

    def _start_live_chat(self) -> None:
        if self.runtime is None:
            return

        if self.live_chat_active:
            self._log("WARN  Live dialogue is already running.")
            return

        # 1. A previous session or background task may still be finishing (ASR / LLM / GPU synth).
        #    Never force-kill it: just wait until it exits cleanly.
        if (
            self._live_shutting_down
            or (self.live_worker is not None and self.live_worker.isRunning())
            or (hasattr(self, "_retiring_workers") and any(w.isRunning() for w in self._retiring_workers))
        ):
            self._log("WARN  Previous session or background task is still winding down, please wait a moment.")
            return
        self.live_worker = None

        # Give audio device a brief pause to fully release stream handle
        safe_sd_stop()
        time.sleep(0.06)

        # 2. Sync with latest active script from teleprompter deck with dramatic rehearsal and creative freedom
        active_script = getattr(self.rehearsal_deck.engine, "active_script", None) if hasattr(self, "rehearsal_deck") and self.rehearsal_deck else None
        if active_script:
            self._on_script_deck_changed(active_script)
            title = active_script.title or "Active Screenplay"
            characters = active_script.characters or ["Character A", "Character B"]
            chars_str = ", ".join(characters)
            excerpt_lines = []
            for line in active_script.lines[:12]:
                excerpt_lines.append(f"{line.speaker}: {line.text}")
            excerpt_str = "\n".join(excerpt_lines)

            lore_framework = (
                f"Story Universe & Script: 《{title}》\n"
                f"Dramatis Personae: {chars_str}\n"
                f"Scene Foundation & Line Beats:\n{excerpt_str}\n\n"
                f"Dramatic Co-Star Rehearsal Directive:\n"
                f"- You are the user's dramatic scene partner and co-star in 《{title}》.\n"
                f"- Actively engage in dramatic scene rehearsal (对戏) with the user! Inhabit your character with authenticity, confidence, and emotional weight.\n"
                f"- High Creative Freedom & Intellectual Thinking: You are NOT constrained to rigid teleprompter reading. "
                f"Expand thoughts creatively, banter, improvise, challenge the user, and explore subtext while staying true to the story world.\n"
                f"- Deliver spoken dialogue directly without character tags or stage directions."
            )
            self.runtime.set_script_context(lore_framework)
        elif self.current_script_info and self.current_script_info.get("title"):
            title = self.current_script_info.get("title", "")
            characters = self.current_script_info.get("characters", [])
            chars_str = ", ".join(characters) if characters else "Characters"
            lore_framework = (
                f"Story Universe: 《{title}》\n"
                f"Characters: {chars_str}\n\n"
                f"Dramatic Co-Star Rehearsal Directive:\n"
                f"- You are the user's dramatic co-star in 《{title}》. Actively rehearse and banter with the user.\n"
                f"- High Creative Freedom: Expand thoughts, explore subtext, improvise freely, and keep the scene compelling and alive."
            )
            self.runtime.set_script_context(lore_framework)
        elif self.current_script_context:
            self.runtime.set_script_context(self.current_script_context)
        else:
            self.runtime.set_script_context("")

        # Clear history so the new live dialogue session has maximum token budget and zero context poisoning
        if self.runtime is not None:
            self.runtime.clear_history()

        self._sync_runtime_personality()

        seconds = int(self.voice_seconds_spin.value())
        self.live_chat_active = True

        self.live_start_button.setVisible(False)
        self.live_stop_button.setVisible(True)
        self.live_stop_button.setEnabled(True)

        self.response_box.clear()
        title_disp = self.current_script_info.get("title", "") if self.current_script_info else ("Freestyle" if self.current_lang == "en" else "自由发挥")
        self.response_box.append(
            f"🎭 [实时对话启动] 当前世界观：《{title_disp}》\n请对着麦克风说话，AI 将以对手戏角色实时与你对话！\n"
            if self.current_lang == "zh"
            else f"🎭 [Live Dialogue Started] Active Context: 《{title_disp}》\nPlease speak into the microphone, AI will rehearse in-character in real time!\n"
        )
        self.status_label.setText("🔴 实时对话中" if self.current_lang == "zh" else "🔴 Live Dialogue Active")
        self.status_label.setStyleSheet("background: rgba(239, 68, 68, 0.25); color: #f87171; border: 1.5px solid rgba(248, 113, 113, 0.6); border-radius: 12px;")
        self._log(f"INFO  Live dialogue started. Max listen time per turn: {seconds}s.")

        # Open dedicated Live Chat Dialog HUD
        self.live_dialog = LiveChatDialog(self)
        self.live_dialog.show()

        self.live_worker = LiveChatWorker(
            runtime=self.runtime,
            seconds=seconds,
            pause_after_speech=0.65,
        )

        self.live_worker.progress.connect(self._on_live_progress)
        self.live_worker.user_text.connect(self._on_live_user_text)
        self.live_worker.partial_response.connect(self._on_live_partial_response)
        self.live_worker.speech_sentence.connect(self._on_live_speech_sentence)
        self.live_worker.ai_response.connect(self._on_live_ai_response)
        self.live_worker.completed.connect(self._on_live_chat_done)
        self.live_worker.error.connect(self._on_error)
        self.live_worker.start()

    def _stop_live_chat(self) -> None:
        if not self.live_chat_active and self.live_worker is None and (not hasattr(self, "live_dialog") or self.live_dialog is None):
            return

        self.live_chat_active = False

        # 1. Instantly close HUD dialog without any lag or recursive signals
        if hasattr(self, "live_dialog") and self.live_dialog is not None:
            try:
                dlg = self.live_dialog
                self.live_dialog = None
                dlg._is_closing = True
                dlg.hide()
                dlg.deleteLater()
            except Exception:
                pass

        # 2. Instantly cancel streaming speech
        if self.runtime is not None:
            try:
                self.runtime.stop_streaming_speech()
            except Exception:
                pass

        # 3. Disconnect worker output signals safely so winding-down emissions never touch the UI
        worker = self.live_worker
        self.live_worker = None
        if worker is not None:
            try:
                worker.progress.disconnect()
                worker.user_text.disconnect()
                worker.partial_response.disconnect()
                worker.speech_sentence.disconnect()
                worker.ai_response.disconnect()
                worker.completed.disconnect()
                worker.error.disconnect()
            except Exception:
                pass
            try:
                worker.request_stop()
            except Exception:
                pass
            self._retire_worker(worker)

        # Mark shutting down if any retiring workers are still in progress
        retiring_busy = bool(hasattr(self, "_retiring_workers") and any(w.isRunning() for w in self._retiring_workers))
        self._live_shutting_down = retiring_busy

        # 4. Update UI controls safely
        self.live_start_button.setVisible(True)
        self.live_start_button.setEnabled(not retiring_busy)
        self.live_stop_button.setVisible(False)
        self.stop_audio_button.setEnabled(False)
        if retiring_busy:
            self.status_label.setText("🛑 正在停止中..." if self.current_lang == "zh" else "🛑 Stopping...")
            self._set_runtime_ready(False)
        else:
            self.status_label.setText("🟢 运行就绪" if self.current_lang == "zh" else "🟢 Runtime Ready")
            self.status_label.setStyleSheet("background: rgba(34, 197, 94, 0.20); color: #4ade80; border: 1.5px solid rgba(74, 222, 128, 0.5); border-radius: 12px;")
            self._set_runtime_ready(self.runtime is not None)
        self._log("INFO  Live dialogue ended cleanly.")

    def _retire_worker(self, worker: QThread) -> None:
        """Hold a reference to a winding-down QThread until it has truly finished."""
        if worker in self._retiring_workers:
            return
        self._retiring_workers.append(worker)
        worker.finished.connect(lambda w=worker: self._on_retired_worker_finished(w))
        if not worker.isRunning():
            # It finished between our check and connect(); the signal would never arrive.
            self._on_retired_worker_finished(worker)

    def _on_retired_worker_finished(self, worker: QThread) -> None:
        try:
            self._retiring_workers.remove(worker)
        except ValueError:
            pass
        if not any(w.isRunning() for w in self._retiring_workers):
            self._live_shutting_down = False
            if not self.live_chat_active:
                self.status_label.setText("🟢 运行就绪" if self.current_lang == "zh" else "🟢 Runtime Ready")
                self.status_label.setStyleSheet("background: rgba(34, 197, 94, 0.20); color: #4ade80; border: 1.5px solid rgba(74, 222, 128, 0.5); border-radius: 12px;")
                self._set_runtime_ready(self.runtime is not None)

    def _force_unlock_after_live_stop(self) -> None:
        if self._live_shutting_down and not self.live_chat_active:
            self._log("WARN  Live dialogue worker is slow to exit; unlocking controls anyway.")
            self._live_shutting_down = False
            self._set_runtime_ready(self.runtime is not None)

    def _on_live_progress(self, text: str) -> None:
        self.status_label.setText(str(text))
        if hasattr(self, "live_dialog") and self.live_dialog is not None and self.live_dialog.isVisible():
            self.live_dialog.set_status(str(text))
        self._log(f"LIVE {text}")

    def _on_live_user_text(self, text: str) -> None:
        self.input_box.setPlainText(text)
        self.response_box.moveCursor(QTextCursor.End)
        self.response_box.insertPlainText(f"\n🗣️ USER: {text}\n🤖 AI: ")
        self._live_ai_stream_open = True
        if hasattr(self, "live_dialog") and self.live_dialog is not None and self.live_dialog.isVisible():
            self.live_dialog.add_user_line(text)
        self._log(f"LIVE USER  {text}")

    def _on_live_partial_response(self, token: str) -> None:
        token = str(token or "")
        if not token:
            return

        self.response_box.moveCursor(QTextCursor.End)
        self.response_box.insertPlainText(token)
        self.response_box.moveCursor(QTextCursor.End)
        if hasattr(self, "live_dialog") and self.live_dialog is not None and self.live_dialog.isVisible():
            self.live_dialog.append_ai_token(token)

    def _on_live_speech_sentence(self, sentence: str) -> None:
        sentence = str(sentence or "").strip()
        if sentence:
            self._log(f"LIVE SPEAK  {sentence}")

    def _on_live_ai_response(self, response: str) -> None:
        response = str(response or "").strip()
        if self._live_ai_stream_open:
            content = self.response_box.toPlainText()
            if content.endswith("🤖 AI: "):
                self.response_box.moveCursor(QTextCursor.End)
                self.response_box.insertPlainText(response)
            self.response_box.moveCursor(QTextCursor.End)
            self.response_box.insertPlainText("\n")
            self._live_ai_stream_open = False
        else:
            self.response_box.append(f"🤖 AI: {response}\n")

        if hasattr(self, "live_dialog") and self.live_dialog is not None and self.live_dialog.isVisible():
            self.live_dialog.finish_ai_line(response)

        self._log(f"LIVE AI    {response}")

    def _on_live_chat_done(self) -> None:
        self.live_chat_active = False
        self._live_shutting_down = False
        if self.live_worker is not None:
            w = self.live_worker
            self.live_worker = None
            self._retire_worker(w)
        self._live_ai_stream_open = False

        if hasattr(self, "live_dialog") and self.live_dialog is not None:
            try:
                dlg = self.live_dialog
                self.live_dialog = None
                dlg._is_closing = True
                dlg.hide()
                dlg.deleteLater()
            except Exception:
                pass

        self.live_start_button.setVisible(True)
        self.live_start_button.setEnabled(True)
        self.live_stop_button.setVisible(False)

        self.status_label.setText("🟢 运行就绪" if self.current_lang == "zh" else "🟢 Runtime Ready")
        self.status_label.setStyleSheet("background: rgba(34, 197, 94, 0.20); color: #4ade80; border: 1.5px solid rgba(74, 222, 128, 0.5); border-radius: 12px;")
        self.response_box.append("\nLive chat ended.")
        self._log("INFO  Live chat stopped.")

        self._set_runtime_ready(self.runtime is not None)

    def _parse_attached_script(self, file_path: Path) -> dict:
        """
        Parses screenplay/cue sheet/production text file, extracts characters,
        builds dramatic context representation for Gemma & Freestyle Rehearsal.
        """
        path = Path(file_path)
        try:
            if hasattr(self, "rehearsal_deck") and self.rehearsal_deck and self.rehearsal_deck.engine:
                script_obj = self.rehearsal_deck.engine.import_script_file(path)
            else:
                from core.script_rehearsal_engine import UniversalScriptEngine
                engine = UniversalScriptEngine(root_dir=ROOT_DIR)
                script_obj = engine.import_script_file(path)

            title = script_obj.title or path.stem
            characters = script_obj.characters or ["Actor A", "Actor B"]
            line_count = len(script_obj.lines)

            # Build concise excerpt (up to 20 dialogue beats) for Gemma's prompt memory
            excerpt_lines = []
            for line in script_obj.lines[:20]:
                excerpt_lines.append(f"{line.speaker}: {line.text}")
            excerpt_str = "\n".join(excerpt_lines)

            # Build script context representation
            context_str = (
                f"Screenplay Title: 《{title}》\n"
                f"Characters: {', '.join(characters)}\n"
                f"Scene Dialogue Excerpt & Beats ({line_count} total lines):\n"
                f"{excerpt_str}"
            )

            return {
                "success": True,
                "title": title,
                "characters": characters,
                "line_count": line_count,
                "script_context": context_str,
                "script_obj": script_obj,
            }
        except Exception as exc:
            self._log(f"WARN  Script parsing exception: {exc}")
            # Fallback simple text read
            try:
                raw_text = path.read_text(encoding="utf-8", errors="ignore")[:3000]
                context_str = f"Screenplay: {path.stem}\nContent:\n{raw_text[:2000]}"
                return {
                    "success": True,
                    "title": path.stem,
                    "characters": ["Actor A", "Actor B"],
                    "line_count": 0,
                    "script_context": context_str,
                    "script_obj": None,
                }
            except Exception as e:
                return {
                    "success": False,
                    "error": str(e),
                    "title": path.stem,
                    "characters": [],
                    "line_count": 0,
                    "script_context": "",
                    "script_obj": None,
                }

    def _on_script_deck_changed(self, script) -> None:
        """Called automatically whenever the teleprompter script dropdown changes."""
        if not script:
            return

        title = script.title or "Active Screenplay"
        characters = script.characters or ["Actor A", "Actor B"]
        line_count = len(script.lines)

        excerpt_lines = []
        for line in script.lines[:20]:
            excerpt_lines.append(f"{line.speaker}: {line.text}")
        excerpt_str = "\n".join(excerpt_lines)

        context_str = (
            f"Screenplay Title: 《{title}》\n"
            f"Characters: {', '.join(characters)}\n"
            f"Scene Dialogue Excerpt & Beats ({line_count} total lines):\n"
            f"{excerpt_str}"
        )

        self.current_script_info = {
            "success": True,
            "title": title,
            "characters": characters,
            "line_count": line_count,
            "script_context": context_str,
            "script_obj": script,
        }
        self.current_script_context = context_str

        if self.runtime is not None:
            self.runtime.set_script_context(context_str)
            self.runtime.clear_history()

        # Clear any prior detached file so this active script takes full precedence
        self.selected_file_path = None

        char_prev = ", ".join(characters[:2])
        if hasattr(self, "file_label"):
            self.file_label.setText(f"🎬 《{title}》 ({char_prev} · {line_count} lines)")
        if hasattr(self, "file_strip"):
            self.file_strip.setVisible(True)

        if hasattr(self, "live_dialog") and self.live_dialog is not None and self.live_dialog.isVisible():
            voice_name = "Default"
            if hasattr(self, "character_voice_combo") and self.character_voice_combo.currentText():
                voice_name = self.character_voice_combo.currentText()
            voice_lbl = "Voice" if self.current_lang == "en" else "音色"
            world_lbl = "Scene" if self.current_lang == "en" else "世界观"
            self.live_dialog.subtitle_lbl.setText(f"🎭 {voice_lbl}: {voice_name}   |   🎬 {world_lbl}: 《{title}》")

        self._log(f"INFO  🎭 Studio script synchronized to: 《{title}》 ({len(characters)} characters, {line_count} lines)")

    def _start_freestyle_rehearsal(self) -> None:
        """
        Merged feature: Deeply studies the active screenplay/script and initiates in-character freestyle improvisation.
        """
        if self.runtime is None:
            self._log("WARN  Studio engines not loaded. Please click 'Load Studio Engines' first.")
            self.status_label.setText("⚠️ Engine Not Loaded")
            return

        # If live dialogue is running, stop it first cleanly
        if self.live_chat_active:
            self._stop_live_chat()

        # Always pull from the currently active teleprompter script or attached file!
        if hasattr(self, "rehearsal_deck") and self.rehearsal_deck and self.rehearsal_deck.engine.active_script:
            self._on_script_deck_changed(self.rehearsal_deck.engine.active_script)
        elif self.selected_file_path and self.selected_file_path.exists():
            parsed = self._parse_attached_script(self.selected_file_path)
            if parsed.get("success"):
                self.current_script_info = parsed
                self.current_script_context = parsed["script_context"]

        if not self.current_script_context:
            self._choose_file()
            if not self.current_script_context:
                self._log("WARN  No screenplay selected for freestyle rehearsal.")
                return

        # Ensure runtime has the script context loaded
        self.runtime.set_script_context(self.current_script_context)

        title = self.current_script_info.get("title", "Active Screenplay") if self.current_script_info else "Active Screenplay"
        characters_list = self.current_script_info.get("characters", ["Co-star"]) if self.current_script_info else ["Co-star"]
        chars = ", ".join(characters_list)
        primary_co_star = characters_list[0] if characters_list else "对手戏角色"

        if self.current_lang == "zh":
            kickoff_prompt = (
                f"【剧本研读与即兴对戏启动】\n"
                f"剧本名称：《{title}》\n"
                f"登场角色：{chars}\n\n"
                f"请按以下两步深入进行（保持虚拟演员深度入戏）：\n"
                f"第一步【AI深度研读与情境剖析】（1-2句）：深入拆解该剧本的核心戏剧冲突、人物潜台词与当前场景氛围。\n"
                f"第二步【开场即兴接戏】：选定你在本场戏中扮演的角色（在开头用中括号标明角色，如【{primary_co_star}】），以该角色的口吻和性格直接向我抛出第一句对戏台词，等待我接戏！\n\n"
                f"（原则：在剧本的世界观设定框架内自由即兴发挥，大胆展现心理博弈与丰富潜台词，但严密扎根于剧本设定，绝不脱离框架。）"
            )
        else:
            kickoff_prompt = (
                f"[SCREENPLAY IN-DEPTH STUDY & FREESTYLE REHEARSAL]\n"
                f"Screenplay: \"{title}\"\n"
                f"Characters: {chars}\n\n"
                f"Please execute the following two steps in-character:\n"
                f"Step 1 [Scene Analysis & Stakes] (1-2 sentences): Dissect the dramatic subtext, core objective, and emotional tension of this scene.\n"
                f"Step 2 [Opening Improv Cue]: Step into your character (specify in brackets, e.g. [{primary_co_star}]), and deliver your opening line directly to me to kick off our rehearsal!\n\n"
                f"(Principle: Improvise organically with sharp intelligence and subtext while staying strictly grounded within the screenplay's narrative framework and character stakes.)"
            )

        self.input_box.setPlainText(kickoff_prompt)
        self.status_label.setText(t("status_freestyle_active", self.current_lang))
        self._log(f"INFO  🎭 Screenplay study & freestyle rehearsal initiated for: 《{title}》")
        self._ask_and_speak()

    def _choose_file(self) -> None:
        initial_dir = str(ROOT_DIR / "data" / "scripts") if (ROOT_DIR / "data" / "scripts").exists() else str(Path.home() / "Desktop")
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Ingest Screenplay / Cue Sheet / Production Asset",
            initial_dir,
            "Supported Files (*.docx *.pdf *.txt *.md *.csv *.xlsx *.json);;Screenplays (*.docx *.pdf *.txt *.md);;ADR Cue Sheets (*.csv *.xlsx);;All Files (*.*)",
        )

        if not file_path:
            return

        self.selected_file_path = Path(file_path)
        ext = self.selected_file_path.suffix.lower()

        if ext in {".txt", ".md", ".docx", ".pdf", ".json"}:
            self.selected_image_path = None
            parsed = self._parse_attached_script(self.selected_file_path)
            if parsed.get("success"):
                self.current_script_info = parsed
                self.current_script_context = parsed["script_context"]
                if self.runtime is not None:
                    self.runtime.set_script_context(self.current_script_context)

                char_preview = ", ".join(parsed["characters"][:3]) or "Script"
                self.file_label.setText(f"🎬 《{parsed['title']}》 ({char_preview} · {parsed['line_count']} lines)")
                self.status_label.setText("🎬 Screenplay Loaded" if self.current_lang == "en" else "🎬 剧本已载入")

                # Update bottom rehearsal deck if present
                if hasattr(self, "rehearsal_deck") and self.rehearsal_deck is not None:
                    try:
                        self.rehearsal_deck._refresh_script_list()
                        self.rehearsal_deck._on_script_selected(0)
                    except Exception:
                        pass

                # Set inviting prompt for dialogue rehearsal
                if self.current_lang == "zh":
                    prompt_text = f"请先分析我的剧本《{parsed['title']}》，然后以角色口吻开启对戏（不要跳出剧本框架）"
                else:
                    prompt_text = f"Analyze the screenplay '{parsed['title']}' and kick off dialogue scene rehearsal (stay firmly within the script framework)"
                self.input_box.setPlainText(prompt_text)
                self._log(f"SUCCESS Screenplay 《{parsed['title']}》 ingested! Characters: {', '.join(parsed['characters'])}. Ready for rehearsal.")
            else:
                self.file_label.setText(f"🎬 Screenplay: {self.selected_file_path.name}")

        elif ext in {".xlsx", ".xls", ".csv"}:
            self.selected_image_path = None
            self.file_label.setText(f"📋 ADR Cue Sheet: {self.selected_file_path.name}")
            self.status_label.setText("📋 ADR Sheet Loaded")
            if not self.input_box.toPlainText().strip() or self.input_box.toPlainText() == self.settings.default_user_text:
                self.input_box.setPlainText(f"Inspect the ADR dialogue cue sheet '{self.selected_file_path.name}', verify timing constraints and line counts for dubbing.")

        elif ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            self.selected_image_path = self.selected_file_path
            self.file_label.setText(f"🎨 Storyboard Mood Frame: {self.selected_file_path.name}")
            self.status_label.setText("🎨 Storyboard Attached")
            if not self.input_box.toPlainText().strip() or self.input_box.toPlainText() == self.settings.default_user_text:
                self.input_box.setPlainText(f"Analyze the dramatic mood, scene lighting, and acting tone for storyboard frame: {self.selected_file_path.name}")

        else:
            self.selected_image_path = None
            self.file_label.setText(f"📁 Production Asset: {self.selected_file_path.name}")
            self.status_label.setText("📁 Asset Attached")

        self.file_strip.setVisible(True)
        self._log(f"USER  Ingested production file: {self.selected_file_path.name} ({ext})")

    def _clear_file(self) -> None:
        self.selected_file_path = None
        self.selected_image_path = None
        self.current_script_info = None
        self.current_script_context = ""
        if self.runtime is not None:
            self.runtime.set_script_context("")
        if getattr(self, "freestyle_file_btn", None) is not None:
            self.freestyle_file_btn.setVisible(False)
        self.file_strip.setVisible(False)
        self.status_label.setText("🧹 File Cleared" if self.current_lang == "en" else "🧹 附加文件已清除")
        self._log("INFO  Attached file and screenplay context cleared.")

    def _batch_adr_render(self) -> None:
        if self.runtime is None:
            self._log("WARN  Studio engines not loaded. Please click 'Load Studio Engines' first.")
            self.status_label.setText("⚠️ Engine Not Loaded")
            return

        text = self.input_box.toPlainText().strip()
        lines: list[str] = []

        if self.selected_file_path and self.selected_file_path.suffix.lower() in {".txt", ".md", ".csv"}:
            try:
                content = self.selected_file_path.read_text(encoding="utf-8")
                lines = [l.strip() for l in content.splitlines() if l.strip() and not l.startswith("#")]
            except Exception as e:
                self._log(f"WARN  Failed to read file lines: {e}")

        if not lines and text and text != self.settings.default_user_text:
            lines = [l.strip() for l in text.splitlines() if l.strip()]

        if not lines:
            lines = [
                "We tracked the carrier signal from the docks all the way to your safehouse. Where is the Quantum Core?",
                "You tracked a ghost signal, Detective. The Core was never at the docks.",
                "Don't play games with me, Zero. You have twelve minutes before Protocol 99.",
                "Protocol 99 doesn't frighten someone who has already died twice this week. Those twelve minutes belong to me.",
                "Give me the encryption frequency and I can still walk you out of here alive.",
            ]

        self._log(f"🎬 [BATCH ADR] Starting offline dubbing render for {len(lines)} dialogue takes...")
        self.status_label.setText("⚡ Rendering Takes...")
        self.batch_adr_button.setEnabled(False)

        self.batch_worker = BatchADRWorker(self.runtime, lines)
        self.batch_worker.take_rendered.connect(self._on_batch_take_rendered)
        self.batch_worker.completed.connect(self._on_batch_adr_completed)
        self.batch_worker.error.connect(self._on_batch_adr_error)
        self.batch_worker.start()

    def _on_batch_take_rendered(self, idx: int, total: int, line: str, synth_t: float, dur: float, rtf: float) -> None:
        self.status_label.setText(f"⚡ Render {idx}/{total} (RTF={rtf:.2f})")
        self._log(f"🎬 [TAKE {idx:02d}/{total:02d}] RTF={rtf:.3f} | Synth={synth_t:.2f}s | Audio={dur:.2f}s | \"{line[:45]}...\"")

    def _on_batch_adr_completed(self, results: list) -> None:
        self.batch_adr_button.setEnabled(True)
        self.status_label.setText("🟢 Batch Render Done")
        total = len(results)
        if total > 0:
            avg_rtf = sum(r["rtf"] for r in results) / total
            total_synth = sum(r["synth_time"] for r in results)
            total_audio = sum(r["duration"] for r in results)
            summary_msg = (
                f"\n🎬 ==================== BATCH ADR REPORT ====================\n"
                f"Total Takes Rendered : {total}\n"
                f"Total Audio Duration : {total_audio:.2f} s\n"
                f"Total Synthesis Time : {total_synth:.2f} s\n"
                f"Average RTF (Real-Time Factor): {avg_rtf:.3f} (Super-realtime < 1.0!)\n"
                f"Output Takes Directory: output/\n"
                f"===========================================================\n"
            )
            self._log(f"SUCCESS {summary_msg.strip()}")
            self.response_box.append(summary_msg)
        else:
            self._log("INFO  Batch ADR completed with no lines.")

    def _on_batch_adr_error(self, err: str) -> None:
        self.batch_adr_button.setEnabled(True)
        self.status_label.setText("❌ Render Error")
        self._log(f"ERROR Batch ADR rendering failed: {err}")

    def _inspect_attached_file(self) -> None:
        if self.selected_file_path is None or self.runtime is None:
            return

        ext = self.selected_file_path.suffix.lower()
        if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            prompt = f"Analyze the dramatic mood, scene lighting, and acting cues for storyboard frame '{self.selected_file_path.name}'."
        elif ext in {".txt", ".md", ".docx", ".pdf"}:
            prompt = f"Please inspect the screenplay '{self.selected_file_path.name}' in detail, extract characters, dialogue beats, and dramatic stakes."
        elif ext in {".xlsx", ".xls", ".csv"}:
            prompt = f"Please inspect the ADR cue sheet '{self.selected_file_path.name}', verify timing constraints, character cues, and syllable counts."
        else:
            prompt = f"Please inspect the production asset at '{self.selected_file_path}' in detail."

        self.input_box.setPlainText(prompt)
        self._ask_and_speak()

    def _plot_file_chart(self) -> None:
        if self.selected_file_path is None or self.runtime is None:
            return

        prompt = f"Please analyze the data in '{self.selected_file_path}', calculate the statistical trend and growth rate, and plot a high-resolution trend chart."
        self.input_box.setPlainText(prompt)
        self._ask_and_speak()

    def _open_current_chart(self) -> None:
        if self.current_chart_path and self.current_chart_path.exists():
            import os
            try:
                os.startfile(str(self.current_chart_path))
            except Exception as exc:
                self._log(f"WARN  Cannot open file: {exc}")

    def _close_chart_preview(self) -> None:
        if getattr(self, "chart_preview_box", None) is not None:
            self.chart_preview_box.setVisible(False)

    def _display_chart_image(self, image_path_str: str) -> None:
        pass

    def _analyze_image_and_speak(self) -> None:
        if self.runtime is None:
            return

        self._sync_runtime_personality()

        if self.selected_image_path is None:
            self._log("WARN  No image selected.")
            return

        question = self.input_box.toPlainText().strip() or "What is in this image?"

        self.response_box.clear()
        self._set_all_action_buttons(False)
        self._set_stop_audio_enabled(True)

        self.status_label.setText("🔎 Analyzing Image...")
        self._log(f"USER  Image question: {question}")

        self.image_worker = AnalyzeImageWorker(
            runtime=self.runtime,
            image_path=self.selected_image_path,
            question=question,
        )
        self.image_worker.progress.connect(self._on_progress)
        self.image_worker.completed.connect(self._on_image_analysis_done)
        self.image_worker.error.connect(self._on_error)
        self.image_worker.start()

    def _on_image_analysis_done(self, vision_answer: str, spoken_answer: str) -> None:
        text = (
            "Qwen-VL vision answer:\n"
            f"{vision_answer}\n\n"
            "Spoken answer:\n"
            f"{spoken_answer}"
        )
        self.response_box.setPlainText(text)
        self._log(f"INFO  Qwen-VL: {vision_answer}")
        self.status_label.setText("🟢 Runtime Ready")
        self._set_runtime_ready(True)

    def _speak_response_again(self) -> None:
        if self.runtime is None:
            return

        text = self.response_box.toPlainText().strip()
        if not text:
            self._log("WARN  No response to speak.")
            return

        if "Spoken answer:" in text:
            text = text.split("Spoken answer:", 1)[1].strip()

        self._set_all_action_buttons(False)
        self._set_stop_audio_enabled(True)

        self.status_label.setText("🔊 Speaking...")
        self._log(f"INFO  Speaking again: {text[:50]}...")

        self.speak_worker = SpeakOnlyWorker(self.runtime, text)
        self.speak_worker.progress.connect(self._on_progress)
        self.speak_worker.completed.connect(self._on_action_done)
        self.speak_worker.error.connect(self._on_error)
        self.speak_worker.start()

    def _direct_dub_text(self) -> None:
        if self.runtime is None:
            self._log("WARN  Studio engines not loaded. Please load models first.")
            self.status_label.setText("⚠️ Engine Not Loaded")
            return

        text = self.input_box.toPlainText().strip()
        if not text:
            self._log("WARN  Input box is empty. Please enter text to synthesize.")
            self.status_label.setText("⚠️ Enter Text First")
            return

        # CVCG Security Gate Enforcement
        if hasattr(self, "current_speaker_wav") and self.current_speaker_wav:
            from core.security.consent_guard import DualFactorBiometricGuard
            guard = DualFactorBiometricGuard.get_instance()
            is_auth, msg, _ = guard.verify_reference_audio(self.current_speaker_wav)
            if not is_auth:
                is_en = (self.current_lang == "en")
                self._log(f"SECURITY [401/403 Block] Voice failed CVCG gate: {msg}")
                crit_title = "🚨 CVCG Biometric Security Block" if is_en else "🚨 CVCG 声纹安全拦截"
                crit_body = (
                    f"[401/403 Compliance Block: Synthesis Prohibited]\n\n"
                    f"Selected voice asset ({self.current_speaker_wav.name}) failed mandatory consent passphrase or biometric verification!\n\n"
                    f"Reason: {msg}\n\n"
                    f"Under UK/EU GDPR Article 9 regulations, synthesis pipeline has been isolated."
                ) if is_en else (
                    f"【401/403 法律合规拦截：禁止合成】\n\n"
                    f"当前选择的音色资产 ({self.current_speaker_wav.name}) 未通过法定知情同意口令或声纹一致性认证！\n\n"
                    f"原因：{msg}\n\n"
                    f"根据英国/欧盟 GDPR 第 9 条法规，系统已物理切断合成管线！"
                )
                QMessageBox.critical(self, crit_title, crit_body)
                self.status_label.setText("Blocked by CVCG Gate.")
                return

        self._set_all_action_buttons(False)
        self._set_stop_audio_enabled(True)
        self.status_label.setText("🎙️ Dubbing Line...")
        self._log(f"USER  Direct Dub request: \"{text[:60]}...\"")

        self.direct_dub_worker = DirectDubWorker(self.runtime, text)
        self.direct_dub_worker.progress.connect(self._on_progress)
        self.direct_dub_worker.completed.connect(self._on_direct_dub_completed)
        self.direct_dub_worker.error.connect(self._on_error)
        self.direct_dub_worker.start()

    def _on_direct_dub_completed(self, out_file: str, synth_t: float, dur: float, rtf: float) -> None:
        self._set_all_action_buttons(True)
        self.status_label.setText(f"🟢 Take Ready (RTF={rtf:.2f})")
        report_line = (
            f"\n🎙️ [DIRECT DUB TAKE]\n"
            f"Line: \"{self.input_box.toPlainText().strip()}\"\n"
            f"Audio Take: {Path(out_file).name} | Duration: {dur:.2f}s | Synth: {synth_t:.2f}s | RTF: {rtf:.3f}\n"
        )
        self.response_box.append(report_line)
        self._log(f"SUCCESS Direct take synthesized: RTF={rtf:.3f}, Audio={dur:.2f}s -> {out_file}")

    def _record_reference(self) -> None:
        """Launch the studio-grade reference recorder teleprompter modal."""
        from ui.reference_recorder_dialog import StudioReferenceRecordingDialog
        dialog = StudioReferenceRecordingDialog(self, speaker_name="xiaotian", lang=self.current_lang)
        dialog.recording_succeeded.connect(self._on_studio_record_succeeded)
        dialog.exec()

    def _open_anti_voice_cloning_dialog(self) -> None:
        """Open standalone Anti-Voice Cloning & Deepfake Audio Forensics HUD modal."""
        from ui.anti_voice_cloning_dialog import AntiVoiceCloningDialog

        voice_lib: list[tuple[str, str]] = []
        if hasattr(self, "character_voice_combo"):
            for i in range(self.character_voice_combo.count()):
                lbl = self.character_voice_combo.itemText(i)
                data = self.character_voice_combo.itemData(i)
                if data:
                    voice_lib.append((lbl, str(data)))

        initial_wav = getattr(self, "current_speaker_wav", None)
        dialog = AntiVoiceCloningDialog(
            parent=self,
            lang=self.current_lang,
            voice_library=voice_lib,
            initial_audio_path=initial_wav,
        )
        dialog.exec()

    def _on_studio_record_succeeded(self, saved_path: str) -> None:
        p = Path(saved_path)
        success_msg = f"Baseline voice asset mastered and verified: {p.name}" if self.current_lang == "en" else f"专属基准声纹制作完成并自动认证: {p.name}"
        self._log(f"SUCCESS {success_msg}")
        self._refresh_character_voice_combo(preserve_selection=False)
        target_idx = 0
        for idx in range(self.character_voice_combo.count()):
            data_val = self.character_voice_combo.itemData(idx)
            txt_val = self.character_voice_combo.itemText(idx)
            if "xiaotian" in str(data_val).lower() or "小天" in txt_val:
                target_idx = idx
                break
        self.character_voice_combo.setCurrentIndex(target_idx)
        self.status_label.setText(f"Active Voice: {self.character_voice_combo.currentText()[:20]}")

    def _on_record_reference_completed(self) -> None:
        pass

    def _refresh_character_voice_combo(self, preserve_selection: bool = True) -> None:
        """Scan data/库, data/voices, and data/ for all audio files and populate the voice combo."""
        if not hasattr(self, "character_voice_combo"):
            return

        prev_data = self.character_voice_combo.currentData()

        self.character_voice_combo.blockSignals(True)
        self.character_voice_combo.clear()

        # Known signature character maps (Strictly restricted to verified biometric consented actors)
        is_en = (self.current_lang == "en")
        char_labels = {
            "yaoyao": "🍷 Yao Yao (Consent Verified)" if is_en else "🍷 瑶瑶 (已授权)",
            "瑶瑶": "🍷 Yao Yao (Consent Verified)" if is_en else "🍷 瑶瑶 (已授权)",
            "pine": "🎙️ Xiaotian (Consent Verified)" if is_en else "🎙️ 黄小天 (已授权)",
            "xiaotian": "🎙️ Xiaotian (Consent Verified)" if is_en else "🎙️ 黄小天 (已授权)",
            "黄小天": "🎙️ Xiaotian (Consent Verified)" if is_en else "🎙️ 黄小天 (已授权)",
            "xiaotian_reference": "🎙️ Xiaotian (Consent Verified)" if is_en else "🎙️ 黄小天 (已授权)",
            "reference": "🔒 Studio Baseline Voice (reference.wav)" if is_en else "🔒 基准授权原声 (reference.wav)",
        }

        # Directories to search
        dirs_to_scan = [
            ROOT_DIR / "data" / "voices",
            ROOT_DIR / "data" / "库",
            ROOT_DIR / "data" / "音色库",
            ROOT_DIR / "data",
        ]

        # Blacklist of unauthorized celebrity names purged for GDPR Art 9 / LSEPI compliance
        unauthorized_keywords = (
            "tom", "hiddleston", "shelby", "polly", "alfie", "arthur",
            "billy", "kimber", "loki", "洛基", "抖森", "汤米", "波莉", "阿尔菲", "亚瑟"
        )

        found_voices: dict[str, Path] = {}
        for d in dirs_to_scan:
            if not d.exists():
                continue
            for f in sorted(d.glob("*.wav")):
                # Avoid temp / test / output takes
                if f.name.startswith(("take_", "direct_take_", "prepared_", "test_", "f5_", "clean_ref_")) or f.stem in ("output", "f5_test", "f5_warm_test", "test_clean_f5", "clean_ref_5s"):
                    continue
                # Normalize key
                stem = f.stem.lower()
                clean_stem = stem.replace("_", "").replace("-", "")

                # Exclude unauthorized celebrity voice assets
                if any(k in stem for k in unauthorized_keywords):
                    continue

                # Assign friendly label
                display_label = None
                for k, v in char_labels.items():
                    if k.replace("_", "") in clean_stem:
                        display_label = v
                        break
                if not display_label:
                    display_label = f"🎙️ {f.stem}"

                # De-duplicate by display label
                if display_label not in found_voices:
                    found_voices[display_label] = f

        # Priority order for display:
        priority_order = [
            ("Yao Yao" if is_en else "瑶瑶"),
            ("Xiaotian" if is_en else "黄小天"),
            ("Studio Baseline" if is_en else "基准授权原声"),
        ]

        def sort_key(item: tuple[str, Path]):
            label, path = item
            for idx, p in enumerate(priority_order):
                if p in label:
                    return (0, idx, label)
            return (1, 0, label)

        sorted_items = sorted(found_voices.items(), key=sort_key)

        target_idx = 0
        for i, (label, path) in enumerate(sorted_items):
            self.character_voice_combo.addItem(label, str(path))
            if preserve_selection and prev_data and str(path) == str(prev_data):
                target_idx = i

        self.character_voice_combo.blockSignals(False)

        if self.character_voice_combo.count() > 0:
            self.character_voice_combo.setCurrentIndex(target_idx)
            current_path = Path(self.character_voice_combo.itemData(target_idx))
            self.current_speaker_wav = current_path
            self._on_character_voice_changed(target_idx)

    def _on_character_voice_changed(self, index: int) -> None:
        if index < 0 or not hasattr(self, "character_voice_combo"):
            return
        wav_str = self.character_voice_combo.currentData()
        if not wav_str:
            return
        wav_path = Path(wav_str)
        if not wav_path.exists():
            return

        self.current_speaker_wav = wav_path

        # Real-time CVCG Biometric Security Gate Check
        is_auth = False
        try:
            from core.security.consent_guard import DualFactorBiometricGuard
            guard = DualFactorBiometricGuard.get_instance()
            is_auth, msg, meta = guard.verify_reference_audio(wav_path)
            if hasattr(self, "cvcg_badge"):
                is_en = (self.current_lang == "en")
                if is_auth:
                    phrase_sim = meta.get("phrase_similarity", 1.0)
                    bio_sim = meta.get("biometric_similarity", 1.0)
                    badge_text = (
                        f"🛡️ [CVCG PASS] Verbal & Biometric Consent Verified (GDPR Art. 9 Compliant)\n"
                        f"  Passphrase: {phrase_sim*100:.0f}% | Voiceprint Sim: {bio_sim:.3f} | Encrypted & Air-Gapped"
                    ) if is_en else (
                        f"🛡️ [CVCG 安检通过] 生物声纹与法定口令合规认证 (GDPR Art. 9 合规)\n"
                        f"  口令匹配: {phrase_sim*100:.0f}% | 声纹一致度: {bio_sim:.3f} | 物理隔离安全"
                    )
                    self.cvcg_badge.setText(badge_text)
                    self.cvcg_badge.setStyleSheet("""
                        background: rgba(34, 197, 94, 0.15);
                        border: 1.5px solid #22c55e;
                        color: #4ade80;
                        border-radius: 6px;
                        padding: 6px 10px;
                        font-size: 11px;
                        font-weight: bold;
                    """)
                else:
                    blocked_text = (
                        "🚨 [CVCG BLOCKED: Unauthorized Voice] Missing legal consent passphrase or biometric mismatch! Cloning rejected!"
                    ) if is_en else (
                        "🚨 [CVCG 拦截: 非法外部声音] 缺失法定知情授权口令或声纹不匹配！禁止克隆！"
                    )
                    self.cvcg_badge.setText(blocked_text)
                    self.cvcg_badge.setStyleSheet("""
                        background: rgba(239, 68, 68, 0.25);
                        border: 2px solid #ef4444;
                        color: #f87171;
                        border-radius: 6px;
                        padding: 6px 10px;
                        font-size: 11px;
                        font-weight: bold;
                    """)
        except Exception as guard_err:
            print(f"[UI] CVCG badge update error: {guard_err}")

        # Update runtime if loaded
        if self.runtime is not None and is_auth:
            try:
                self.runtime.set_speaker_reference(wav_path)
            except Exception as e:
                self._log(f"WARN  Failed to set runtime speaker: {e}")

        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        label = self.character_voice_combo.currentText()
        self._log(f"INFO  🎭 Active voice switched to: {label} (CVCG: {'PASS' if is_auth else 'BLOCKED'})")
        self.status_label.setText(f"Voice: {label[:20]}")

    @staticmethod
    def _convert_and_save_reference(src_path: Path, target_wav: Path) -> Path:
        """Transcode any audio format (mp3, wav, m4a, flac, etc.) to 24kHz mono float32 WAV with permission safety."""
        target_wav = Path(target_wav)
        target_wav.parent.mkdir(parents=True, exist_ok=True)
        if target_wav.exists():
            try:
                os.chmod(target_wav, stat.S_IWRITE | stat.S_IREAD)
            except Exception:
                pass

        import soundfile as sf
        import numpy as np

        y = None
        sr = 24000

        try:
            data, orig_sr = sf.read(str(src_path), dtype="float32")
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            if orig_sr != 24000:
                try:
                    import librosa
                    data = librosa.resample(data, orig_sr=orig_sr, target_sr=24000)
                except Exception:
                    pass
            y = data
        except Exception:
            y = None

        if y is None:
            import subprocess
            try:
                import imageio_ffmpeg
                ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_bin = "ffmpeg"

            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                cmd = [
                    ffmpeg_bin, "-y", "-i", str(src_path),
                    "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le",
                    str(tmp_path)
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                data, _ = sf.read(str(tmp_path), dtype="float32")
                y = data
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except Exception:
                        pass

        if y is None or len(y) == 0:
            raise ValueError(f"Could not decode audio from: {src_path}")

        max_val = float(np.max(np.abs(y)))
        if max_val > 1e-4:
            y = (y / max_val) * 0.90

        sf.write(str(target_wav), y, 24000)
        try:
            os.chmod(target_wav, stat.S_IWRITE | stat.S_IREAD)
        except Exception:
            pass
        return target_wav

    def _import_reference_voice(self) -> None:
        initial_dir = ROOT_DIR / "data" / "库"
        if not initial_dir.exists():
            initial_dir = ROOT_DIR / "data"

        dlg_title = "Select Audio File" if self.current_lang == "en" else "选择音色音频"
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            dlg_title,
            str(initial_dir),
            "Audio Files (*.wav *.mp3 *.flac *.m4a *.aac *.ogg *.webm);;All Files (*.*)",
        )

        if not file_path:
            return

        src_path = Path(file_path)
        if not src_path.exists():
            return

        # CVCG Biometric Security Gate Check:
        from core.security.consent_guard import DualFactorBiometricGuard
        guard = DualFactorBiometricGuard.get_instance()
        is_auth, msg, meta = guard.verify_reference_audio(src_path, bypass_cache=True)
        if not is_auth:
            self._log(f"SECURITY [401/403 Compliance Block] External audio failed CVCG gate: {msg}")
            is_en = (self.current_lang == "en")
            if hasattr(self, "cvcg_badge"):
                blocked_badge = (
                    "🚨 [CVCG BLOCKED: Unauthorized Voice] Missing legal consent passphrase or biometric mismatch! Cloning rejected!"
                    if is_en
                    else "🚨 [CVCG 拦截: 非法外部声音] 缺失法定知情授权口令或声纹不匹配！禁止克隆！"
                )
                self.cvcg_badge.setText(blocked_badge)
                self.cvcg_badge.setStyleSheet("""
                    background: rgba(239, 68, 68, 0.3);
                    border: 2px solid #ef4444;
                    color: #f87171;
                    border-radius: 6px;
                    padding: 6px 10px;
                    font-size: 11px;
                    font-weight: bold;
                """)
            crit_title = "🚨 CVCG Legal & Biometric Guard" if is_en else "🚨 CVCG 法律与生物声纹拦截门"
            crit_body = (
                f"[401/403 Compliance Block: Unauthorized External Audio]\n\n"
                f"{msg}\n\n"
                f"Under BCS Code of Conduct, GDPR Article 9, and academic ethics regulations, "
                f"VoiceStudio-Edge strictly forbids importing voice assets lacking personal informed consent passphrase!\n"
                f"This asset has been quarantined and rejected from GPU memory!"
            ) if is_en else (
                f"【401/403 法律合规拦截：检测到非法外部声音】\n\n"
                f"{msg}\n\n"
                f"根据英国计算机学会 (BCS) 职业规范、GDPR 第 9 条以及学术伦理一票否决制，"
                f"VoiceStudio-Edge 物理禁止导入任何未经亲口法定知情口令授权的外部电影原声或抓取干音！\n"
                f"该资产已被系统安全拦截，禁止进入显存！"
            )
            QMessageBox.critical(self, crit_title, crit_body)
            self.status_label.setText("Import Blocked by CVCG.")
            return

        try:
            self.status_label.setText("Importing voice asset...")
            self._log(f"INFO  Processing voice import: {src_path.name}")

            target_ku_dir = ROOT_DIR / "data" / "库"
            target_ku_dir.mkdir(parents=True, exist_ok=True)
            
            # Protection for signature consented characters
            protected_stems = {
                "yaoyao", "瑶瑶",
                "xiaotian", "黄小天", "xiaotian_reference",
                "reference",
            }
            clean_stem = src_path.stem.lower().replace("_", "").replace("-", "")
            target_wav = target_ku_dir / f"{src_path.stem}.wav"
            if clean_stem in protected_stems and target_wav.exists() and src_path.resolve() != target_wav.resolve():
                target_wav = target_ku_dir / f"{src_path.stem}_imported.wav"
                rename_msg = f"Preserving signature character voice, imported file renamed to: {target_wav.name}" if self.current_lang == "en" else f"保留原签名角色音色，导入文件重命名为: {target_wav.name}"
                self._log(f"INFO  {rename_msg}")

            if src_path.suffix.lower() == ".wav" and src_path.parent.resolve() == target_ku_dir.resolve():
                dest_wav = src_path
            else:
                dest_wav = self._convert_and_save_reference(src_path, target_wav)

            # Only sync to data/reference.wav if the imported file is intended as reference/baseline
            if dest_wav.stem.lower() in ("reference", "baseline") or dest_wav.name.lower().startswith("ref_"):
                base_ref = ROOT_DIR / "data" / "reference.wav"
                try:
                    if base_ref.exists():
                        try:
                            os.chmod(base_ref, stat.S_IWRITE | stat.S_IREAD)
                        except Exception:
                            pass
                    if dest_wav.resolve() != base_ref.resolve():
                        shutil.copy2(dest_wav, base_ref)
                        try:
                            os.chmod(base_ref, stat.S_IWRITE | stat.S_IREAD)
                        except Exception:
                            pass
                except Exception as e:
                    self._log(f"WARN  Sync reference.wav: {e}")

            # If runtime is loaded, notify runtime
            if self.runtime is not None:
                try:
                    self.runtime.set_speaker_reference(dest_wav)
                except Exception as e:
                    self._log(f"WARN  Runtime speaker update: {e}")

            # Refresh character voice combo and select the newly imported voice
            self._refresh_character_voice_combo(preserve_selection=False)
            for idx in range(self.character_voice_combo.count()):
                if self.character_voice_combo.itemData(idx) == str(dest_wav):
                    self.character_voice_combo.setCurrentIndex(idx)
                    break

            self._log(f"SUCCESS Voice asset imported successfully to {dest_wav.name}!")
            self.status_label.setText(f"Voice Imported: {dest_wav.stem}")

        except Exception as exc:
            self._log(f"ERROR Failed to import voice: {exc}")
            self.status_label.setText("Import failed.")

    def _audition_voice_profile(self) -> None:
        target_wav = None
        display_name = "Voice Reference"
        if hasattr(self, "character_voice_combo") and self.character_voice_combo.currentData():
            target_wav = Path(self.character_voice_combo.currentData())
            display_name = self.character_voice_combo.currentText()
        elif hasattr(self, "current_speaker_wav") and self.current_speaker_wav:
            target_wav = Path(self.current_speaker_wav)
            display_name = target_wav.stem
        elif self.runtime is not None:
            profile = self.runtime.get_active_acoustic_profile()
            target_wav = Path(profile["speaker_wav"])
            display_name = profile.get("display_name", "Active Profile")
        else:
            target_wav = ROOT_DIR / "data" / "reference.wav"

        if not target_wav or not target_wav.exists():
            self._log(f"WARN  Reference WAV not found: {target_wav}")
            return

        self._log(f"AUDIO Auditioning [{display_name}]: {target_wav.name}")
        self.status_label.setText(f"🔊 Playing {display_name[:20]}...")

        import threading

        def play():
            try:
                from core.audio_utils import play_clean_audio
                play_clean_audio(target_wav, blocking=True)
                self.status_label.setText("Ready.")
            except Exception as e:
                self._log(f"Audition error: {e}")

        threading.Thread(target=play, daemon=True).start()

    def _web_search_to_rag(self) -> None:
        query = self.web_input.text().strip()
        if not query:
            self._log("WARN  Web search query is empty.")
            return

        self._start_web_knowledge_worker(
            mode="search",
            value=query,
            max_results=int(self.web_results_spin.value()),
            rebuild=bool(self.web_auto_rebuild_checkbox.isChecked()),
        )

    def _crawl_url_to_rag(self) -> None:
        url = self.web_input.text().strip()
        if not url:
            self._log("WARN  URL is empty.")
            return

        if not url.lower().startswith(("http://", "https://")):
            self._log("WARN  Please enter a full URL starting with http:// or https://")
            return

        self._start_web_knowledge_worker(
            mode="url",
            value=url,
            max_results=1,
            rebuild=bool(self.web_auto_rebuild_checkbox.isChecked()),
        )

    def _rebuild_rag_index(self) -> None:
        self._start_web_knowledge_worker(
            mode="rebuild",
            value="",
            max_results=1,
            rebuild=False,
        )

    def _start_web_knowledge_worker(
        self,
        mode: str,
        value: str,
        max_results: int,
        rebuild: bool,
    ) -> None:
        if self.live_chat_active:
            self._log("WARN  Stop Live Chat before changing the RAG knowledge base.")
            return

        self._set_all_action_buttons(False)
        self._set_web_buttons(False)

        if mode == "search":
            self.status_label.setText("🌐 Searching...")
            self._log(f"WEB   Search query: {value}")
        elif mode == "url":
            self.status_label.setText("🌐 Crawling...")
            self._log(f"WEB   Crawl URL: {value}")
        else:
            self.status_label.setText("🔁 Rebuilding...")
            self._log("WEB   Rebuild RAG index requested.")

        self.web_worker = WebKnowledgeWorker(
            mode=mode,
            value=value,
            max_results=max_results,
            rebuild=rebuild,
        )
        self.web_worker.progress.connect(self._on_progress)
        self.web_worker.completed.connect(self._on_web_knowledge_done)
        self.web_worker.error.connect(self._on_web_knowledge_error)
        self.web_worker.start()

    def _on_web_knowledge_done(self, summary: str) -> None:
        summary = str(summary or "Web knowledge task completed.").strip()
        self.response_box.setPlainText(
            "Web Knowledge Result:\n\n"
            f"{summary}\n\n"
            "Next step: turn on the RAG checkbox and ask questions about the crawled content."
        )
        self._log("WEB   Task completed.")
        self.status_label.setText("🟢 Web Ready")
        self._set_runtime_ready(self.runtime is not None)
        self._set_web_buttons(True)

    def _on_web_knowledge_error(self, error: str) -> None:
        self.status_label.setText("🔴 Web Error")
        self._log(f"WEB ERROR {error}")
        self.response_box.setPlainText(f"Web Knowledge Error:\n\n{error}")
        self._set_runtime_ready(self.runtime is not None)
        self._set_web_buttons(True)

    def _current_personality_mode(self) -> str:
        return "standard"

    def _sync_runtime_personality(self) -> None:
        if self.runtime is None:
            return

        memory_enabled = bool(self.memory_checkbox.isChecked())
        rag_enabled = bool(self.rag_checkbox.isChecked())
        agent_mode = bool(self.agent_checkbox.isChecked())
        tts_enabled = bool(self.settings.tts_enabled)
        response_language = str(self.settings.response_language or "en")

        self.runtime.set_personality_mode("standard")
        self.runtime.set_personality_enabled(False)
        self.runtime.set_emotion_enabled(False)
        self.runtime.set_memory_enabled(memory_enabled)
        self.runtime.set_rag_enabled(rag_enabled)
        self.runtime.set_agent_mode(agent_mode)
        self.runtime.set_tts_enabled(tts_enabled)
        self.runtime.set_response_language(response_language)

        self._log(f"INFO  Agent mode (MCP): {agent_mode}")
        self._log(f"INFO  TTS Voice synthesis: {tts_enabled}")
        self._log(f"INFO  Response Language: {'🇨🇳 中文' if response_language == 'zh' else '🇬🇧 English'} (Live mode forced English)")

    def _save_settings(self) -> None:
        self.voice_seconds_spin.setEnabled(True)
        self.reference_seconds_spin.setEnabled(True)
        self.settings.voice_question_seconds = int(self.voice_seconds_spin.value())
        self.settings.reference_voice_seconds = int(self.reference_seconds_spin.value())
        self.settings.default_user_text = self.input_box.toPlainText().strip() or "What can you do for me?"
        self.settings.auto_load_on_start = bool(self.auto_load_checkbox.isChecked())
        self.settings.personality_mode = "standard"
        self.settings.personality_enabled = False
        self.settings.emotion_enabled = False
        self.settings.memory_enabled = bool(self.memory_checkbox.isChecked())
        self.settings.rag_enabled = bool(self.rag_checkbox.isChecked())
        self.settings.agent_mode = bool(self.agent_checkbox.isChecked())
        self.settings.tts_enabled = bool(self.tts_checkbox.isChecked())
        if hasattr(self, "language_combo"):
            self.settings.response_language = str(self.language_combo.currentData() or self.settings.response_language or "zh")

        self._sync_runtime_personality()

        settings_path = self.settings.save(ROOT_DIR)
        self.status_label.setText("💾 Saved")
        self._log(f"INFO  Settings saved: {settings_path}")

    def _clear_history(self) -> None:
        if self.runtime is None:
            return
        self.runtime.reset_conversation()
        self.response_box.clear()
        self.status_label.setText("🧹 Cleared")
        self._log("INFO  Conversation history and emotion cleared.")

    def _stop_audio(self) -> None:
        try:
            # 0. If live dialogue session is currently active, shut it down cleanly first
            if self.live_chat_active or (hasattr(self, "live_worker") and self.live_worker is not None and self.live_worker.isRunning()):
                try:
                    self._stop_live_chat()
                except Exception:
                    pass

            # 1. Immediately signal all active background workers to abort before they start next steps
            active_worker_attrs = [
                "ask_worker",
                "voice_worker",
                "direct_dub_worker",
                "speak_worker",
                "voice_type_worker",
                "live_worker",
                "batch_worker",
                "image_worker",
                "web_worker",
                "record_worker",
            ]
            for worker_attr in active_worker_attrs:
                worker = getattr(self, worker_attr, None)
                if worker and worker.isRunning():
                    try:
                        worker.blockSignals(True)
                    except Exception:
                        pass
                    try:
                        if hasattr(worker, "request_stop"):
                            worker.request_stop()
                        self._retire_worker(worker)
                    except Exception:
                        pass

            # 2. Cancel active streaming queues and in-flight XTTS synthesis/playback
            try:
                if self.runtime is not None:
                    self.runtime.stop_streaming_speech()
            except Exception:
                pass

            # 3. Release hardware audio stream in a daemon background thread so the Qt GUI
            # thread NEVER deadlocks on PortAudio WASAPI driver mutex locks.
            threading.Thread(target=safe_sd_stop, name="LocalAI-AsyncSDStop", daemon=True).start()
        finally:
            # 4. GUARANTEE all UI buttons, inputs, and status labels are ALWAYS restored,
            # respecting any retiring background workers.
            retiring_busy = bool(hasattr(self, "_retiring_workers") and any(w.isRunning() for w in self._retiring_workers))
            if retiring_busy:
                self.status_label.setText("🛑 正在停止中..." if self.current_lang == "zh" else "🛑 Stopping...")
                self._set_runtime_ready(False)
                self._log("INFO  🛑 Audio stop requested; waiting for background thread to exit cleanly...")
            else:
                self._set_runtime_ready(self.runtime is not None)
                self.status_label.setText(t("status_audio_stopped", self.current_lang))
                self._log("INFO  🛑 Audio stopped and UI unlocked.")

    def _open_sonnet_rehearsal(self) -> None:
        try:
            from ui.sonnet_dialog import SonnetRehearsalDialog
            dialog = SonnetRehearsalDialog(parent=self, runtime=self.runtime)
            dialog.exec()
        except Exception as exc:
            self._log(f"ERROR Open Sonnet 18 dialog failed: {exc}")

    def _on_user_text(self, text: str) -> None:
        self.input_box.setPlainText(text)
        self._log(f"ASR   {text}")

    def _on_ai_response(self, response: str) -> None:
        self.response_box.setPlainText(response)
        self._log(f"AI    {response}")

        # Check if the response references a generated chart/image file
        img_match = re.search(r"([A-Za-z]:\\[^\n\r\t\"']+\.(?:png|jpg|jpeg))|((?:data/charts/|\./)?[^\n\r\t\"']+\.png)", response, re.IGNORECASE)
        if img_match:
            img_path = img_match.group(1) or img_match.group(2)
            if img_path:
                self._display_chart_image(img_path)

    def _on_action_done(self) -> None:
        self.status_label.setText("🟢 Runtime Ready")
        self.status_label.setStyleSheet("background: rgba(37, 99, 235, 0.30); color: #38bdf8; border: 1.5px solid rgba(56, 189, 248, 0.5); border-radius: 12px;")
        self._log("INFO  Ready.")
        self._set_runtime_ready(True)

    def _on_progress(self, text: str) -> None:
        self.status_label.setText(text[:32])
        self._log(f"INFO  {text}")

    def _on_error(self, error: str) -> None:
        self.live_chat_active = False
        self.status_label.setText("🔴 Error")
        self.status_label.setStyleSheet("background: rgba(239, 68, 68, 0.25); color: #f87171; border: 1.5px solid rgba(248, 113, 113, 0.6); border-radius: 12px;")
        self._log(f"ERROR {error}")
        self._set_runtime_ready(self.runtime is not None)

    def _set_runtime_ready(self, ready: bool) -> None:
        retiring_busy = bool(hasattr(self, "_retiring_workers") and any(w.isRunning() for w in self._retiring_workers))
        busy = bool(self.live_chat_active or getattr(self, "_live_shutting_down", False) or retiring_busy)
        effective_ready = bool(ready and not busy)

        self.load_button.setEnabled(not ready)
        self.ask_speak_button.setEnabled(effective_ready)
        self.direct_dub_button.setEnabled(effective_ready)
        self.voice_type_button.setEnabled(effective_ready)
        self.voice_button.setEnabled(effective_ready)
        self.speak_response_button.setEnabled(effective_ready)
        if hasattr(self, "lang_toggle_btn"):
            self.lang_toggle_btn.setEnabled(not busy)
        self.record_button.setEnabled(effective_ready)
        self.clear_history_button.setEnabled(effective_ready)

        self.live_start_button.setEnabled(effective_ready)
        self.live_stop_button.setEnabled(ready and self.live_chat_active)
        self.batch_adr_button.setEnabled(effective_ready)

        self.stop_audio_button.setEnabled(ready)
        self.choose_file_button.setEnabled(effective_ready)
        self.clear_file_button.setEnabled(True)
        if getattr(self, "inspect_file_button", None) is not None:
            self.inspect_file_button.setEnabled(effective_ready)
        if getattr(self, "plot_chart_button", None) is not None:
            self.plot_chart_button.setEnabled(effective_ready)
        if getattr(self, "freestyle_dock_btn", None) is not None:
            self.freestyle_dock_btn.setEnabled(effective_ready)
        if getattr(self, "freestyle_file_btn", None) is not None:
            self.freestyle_file_btn.setEnabled(effective_ready)

        if hasattr(self, "character_voice_combo"):
            self.character_voice_combo.setEnabled(effective_ready)
        if hasattr(self, "rehearsal_deck"):
            self.rehearsal_deck.setEnabled(effective_ready)

        self.save_settings_button.setEnabled(True)
        self.voice_seconds_spin.setEnabled(True)
        self.reference_seconds_spin.setEnabled(True)
        if hasattr(self, "language_combo"):
            self.language_combo.setEnabled(True)
        self.memory_checkbox.setEnabled(True)
        self.rag_checkbox.setEnabled(True)
        self.agent_checkbox.setEnabled(True)
        self.tts_checkbox.setEnabled(True)
        self.auto_load_checkbox.setEnabled(True)
        self._set_web_buttons(effective_ready)

    def _set_all_action_buttons(self, enabled: bool) -> None:
        self.load_button.setEnabled(enabled)
        self.ask_speak_button.setEnabled(enabled)
        self.direct_dub_button.setEnabled(enabled and not self.live_chat_active)
        self.voice_type_button.setEnabled(enabled and not self.live_chat_active)
        self.voice_button.setEnabled(enabled and not self.live_chat_active)
        self.batch_adr_button.setEnabled(enabled and not self.live_chat_active)
        if getattr(self, "freestyle_dock_btn", None) is not None:
            self.freestyle_dock_btn.setEnabled(enabled and not self.live_chat_active)
        if getattr(self, "freestyle_file_btn", None) is not None:
            self.freestyle_file_btn.setEnabled(enabled and not self.live_chat_active)
        self.speak_response_button.setEnabled(enabled)
        if hasattr(self, "lang_toggle_btn"):
            self.lang_toggle_btn.setEnabled(not self.live_chat_active)
        self.record_button.setEnabled(enabled)
        self.clear_history_button.setEnabled(enabled)

        self.live_start_button.setEnabled(enabled and not self.live_chat_active)
        self.live_stop_button.setEnabled(self.live_chat_active)

        self.stop_audio_button.setEnabled(self.runtime is not None)
        self.choose_file_button.setEnabled(enabled)
        self.clear_file_button.setEnabled(True)
        if getattr(self, "inspect_file_button", None) is not None:
            self.inspect_file_button.setEnabled(enabled)
        if getattr(self, "plot_chart_button", None) is not None:
            self.plot_chart_button.setEnabled(enabled)

        self.save_settings_button.setEnabled(True)
        self.voice_seconds_spin.setEnabled(True)
        self.reference_seconds_spin.setEnabled(True)
        if hasattr(self, "language_combo"):
            self.language_combo.setEnabled(True)
        self.memory_checkbox.setEnabled(True)
        self.rag_checkbox.setEnabled(True)
        self.agent_checkbox.setEnabled(True)
        self.tts_checkbox.setEnabled(True)
        self.auto_load_checkbox.setEnabled(True)
        self._set_web_buttons(enabled and not (self.live_chat_active or self._live_shutting_down))

    def _set_web_buttons(self, enabled: bool) -> None:
        try:
            self.web_input.setEnabled(bool(enabled))
            self.web_search_button.setEnabled(bool(enabled))
            self.web_crawl_button.setEnabled(bool(enabled))
            self.web_rebuild_button.setEnabled(bool(enabled))
            self.web_results_spin.setEnabled(bool(enabled))
            self.web_auto_rebuild_checkbox.setEnabled(bool(enabled))
        except Exception:
            pass

    def _set_stop_audio_enabled(self, enabled: bool) -> None:
        self.stop_audio_button.setEnabled(enabled and self.runtime is not None)

    def closeEvent(self, event) -> None:
        """Ensure all background workers are cleanly stopped before the window closes."""
        # 1. Silence everything first (non-blocking) and flag the live worker to stop
        self.live_chat_active = False
        if self.live_worker is not None:
            try:
                self.live_worker.request_stop()
            except Exception:
                pass

        if self.runtime is not None:
            try:
                self.runtime.stop_streaming_speech()
            except Exception:
                pass

        safe_sd_stop()

        # 2. Ask every other worker to stop cooperatively where supported
        worker_attrs = [
            "load_worker", "ask_worker", "voice_worker", "voice_type_worker",
            "record_worker", "direct_dub_worker", "batch_worker", "speak_worker",
        ]
        workers: list[QThread] = []
        if self.live_worker is not None:
            workers.append(self.live_worker)
        workers.extend(self._retiring_workers)
        for attr in worker_attrs:
            w = getattr(self, attr, None)
            if w is not None:
                workers.append(w)

        for w in workers:
            try:
                if w.isRunning() and hasattr(w, "request_stop"):
                    w.request_stop()
            except Exception:
                pass

        # 3. Give them a bounded time to exit by themselves (no terminate()).
        deadline = time.monotonic() + 2.5
        for w in workers:
            try:
                if w.isRunning():
                    w.wait(max(50, int((deadline - time.monotonic()) * 1000)))
            except Exception:
                pass

        # 4. Last resort: a worker stuck in a native call (GPU / audio driver) can neither be
        #    killed safely nor destroyed while running. End the process instead of hanging.
        try:
            if any(w.isRunning() for w in workers):
                import threading
                t = threading.Timer(0.5, os._exit, args=(0,))
                t.daemon = True
                t.start()
        except Exception:
            pass

        event.accept()

    def _log(self, text: str) -> None:
        if hasattr(self, "log_box"):
            self.log_box.append(str(text))
        else:
            try:
                print(f"[Studio] {text}")
            except Exception:
                pass