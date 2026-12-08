"""
ui/reference_recorder_dialog.py
Studio-Grade Biometric Reference Voice Recording & Mastering Modal for VoiceStudio-Edge.

Integrates:
1. Real-time Teleprompter for GDPR Art. 9 Informed Consent Passphrase & Dramatic Delivery.
2. 3-Second Visual Countdown with Animated Recording Status & Progress Bar.
3. 4-Stage Studio Mastering Audio Pipeline:
   - 60Hz 2nd-order Butterworth High-Pass rumble filter
   - Dynamic silence trimming (top_db=30)
   - Peak & RMS loudness normalization (-18 dB RMS)
   - 24,000 Hz Mono 16-bit PCM WAV standardization
4. Instant Dual-Factor Cryptographic & Biometric Consent Gate (CVCG) verification.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import librosa
from scipy import signal

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QProgressBar,
    QFrame,
    QMessageBox,
)

from core.security.consent_guard import (
    DualFactorBiometricGuard,
    DEFAULT_CONSENT_PHRASE,
)

TARGET_SAMPLE_RATE = 24000
RECORD_DURATION = 11.5  # seconds


def studio_master_audio(y: np.ndarray, sr: int) -> np.ndarray:
    """Apply high-pass filtering, silence trimming, and loudness normalization."""
    # 1. 60Hz Butterworth High-pass filter
    b, a = signal.butter(2, 60.0 / (sr / 2.0), btype="highpass")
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

    return y_norm.astype(np.float32)


class AudioRecordingThread(QThread):
    """Background recording thread with second-by-second progress updates."""
    tick = pyqtSignal(int, int)  # (elapsed_sec, total_sec)
    finished_recording = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)

    def __init__(self, duration: float = RECORD_DURATION, sr: int = TARGET_SAMPLE_RATE) -> None:
        super().__init__()
        self.duration = duration
        self.sr = sr
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            total_samples = int(self.duration * self.sr)
            audio_buffer = np.zeros(total_samples, dtype=np.float32)

            def callback(indata, frames, time_info, status):
                pass  # synchronous chunk capture via rec

            raw = sd.rec(total_samples, samplerate=self.sr, channels=1, dtype="float32")

            total_seconds = int(self.duration)
            for s in range(total_seconds):
                if self._is_cancelled:
                    sd.stop()
                    return
                time.sleep(1.0)
                self.tick.emit(s + 1, total_seconds)

            sd.wait()
            if not self._is_cancelled:
                self.finished_recording.emit(raw.flatten())
        except Exception as e:
            self.error.emit(str(e))


class StudioReferenceRecordingDialog(QDialog):
    """
    Modern dark-themed studio teleprompter recording modal.
    """
    recording_succeeded = pyqtSignal(str)  # emits saved file path

    def __init__(self, parent=None, speaker_name: str = "xiaotian", lang: str = "zh") -> None:
        super().__init__(parent)
        self.speaker_name = speaker_name
        self.lang = lang or "zh"
        self.root_dir = Path(__file__).resolve().parents[1]
        self.voices_dir = self.root_dir / "data" / "voices"
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self.target_path = self.voices_dir / f"{self.speaker_name}_reference.wav"

        is_en = (self.lang == "en")
        win_title = "🎙️ Record Baseline Voice Asset (CVCG Studio Verification)" if is_en else "🎙️ 录制基准声纹资产 (Studio Voice Acquisition & CVCG Consent)"
        self.setWindowTitle(win_title)
        self.setFixedSize(680, 580)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)

        self._recording_thread = None
        self._countdown_count = 3
        self._is_recording = False

        self._init_ui()

    def _init_ui(self):
        self.setStyleSheet("""
            QDialog {
                background-color: #14171f;
                color: #e2e8f0;
                font-family: 'Segoe UI', -apple-system, sans-serif;
            }
            QLabel {
                color: #e2e8f0;
            }
            QFrame#cardFrame {
                background-color: #1a1f2c;
                border: 1px solid #2d3748;
                border-radius: 8px;
                padding: 14px;
            }
            QFrame#promptBox {
                background-color: #0f131a;
                border: 1.5px solid #3b82f6;
                border-radius: 6px;
                padding: 12px;
            }
            QPushButton#primaryBtn {
                background-color: #2563eb;
                color: white;
                font-weight: bold;
                font-size: 14px;
                border-radius: 6px;
                padding: 10px 20px;
                border: none;
            }
            QPushButton#primaryBtn:hover {
                background-color: #1d4ed8;
            }
            QPushButton#primaryBtn:disabled {
                background-color: #475569;
                color: #94a3b8;
            }
            QPushButton#cancelBtn {
                background-color: transparent;
                color: #94a3b8;
                border: 1px solid #475569;
                border-radius: 6px;
                padding: 8px 16px;
            }
            QPushButton#cancelBtn:hover {
                color: white;
                border-color: #64748b;
            }
            QProgressBar {
                border: 1px solid #334155;
                border-radius: 4px;
                text-align: center;
                background-color: #0f172a;
                color: white;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: #3b82f6;
                border-radius: 3px;
            }
        """)

        is_en = (self.lang == "en")
        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        layout.setContentsMargins(20, 20, 20, 20)

        # Header Title
        title_text = "🎙️ Record Baseline Voice Asset (Consent & Anti-Splicing Gate)" if is_en else "🎙️ 录制专属基准原声（含知情授权与防伪门控）"
        title_lbl = QLabel(title_text)
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title_lbl.setFont(title_font)
        title_lbl.setStyleSheet("color: #60a5fa;")
        layout.addWidget(title_lbl)

        desc_text = (
            "To satisfy UK Academic Ethics (LSEPI) and GDPR Article 9 Biometric Data compliance,\n"
            "the recording comprises [Verbal Passphrase] and [Dramatic Line], followed by studio-grade mastering."
        ) if is_en else (
            "为确保符合英国学术伦理审查（LSEPI）与 GDPR 第 9 条生物数据合规，\n"
            "录音分为【法定口令】与【对戏剧场台词】两部分，系统将自动进行影视级母带标准化。"
        )
        desc_lbl = QLabel(desc_text)
        desc_lbl.setStyleSheet("color: #94a3b8; font-size: 11px; line-height: 1.4;")
        layout.addWidget(desc_lbl)

        # Teleprompter Box
        prompt_frame = QFrame()
        prompt_frame.setObjectName("promptBox")
        prompt_layout = QVBoxLayout(prompt_frame)
        prompt_layout.setSpacing(10)

        p1_title_text = "【Part 1 · Mandatory Legal Informed Consent Passphrase】" if is_en else "【前半段 · 必须朗读的法定知情授权口令】"
        p1_title = QLabel(p1_title_text)
        p1_title.setStyleSheet("color: #fbbf24; font-weight: bold; font-size: 12px;")
        prompt_layout.addWidget(p1_title)

        p1_text = QLabel('"I authorize VoiceStudio-Edge to synthesize my voice for confidential rehearsal."')
        p1_text.setStyleSheet("color: #38bdf8; font-size: 13px; font-weight: bold; font-family: Consolas, monospace;")
        p1_text.setWordWrap(True)
        prompt_layout.addWidget(p1_text)

        p1_trans_text = "(Meaning: I authorize VoiceStudio-Edge to synthesize my voice for confidential rehearsal. Speak clearly at normal pace)" if is_en else "(释义：我授权 VoiceStudio-Edge 合成我的声音用于保密排练。请用正常语速清晰朗读)"
        p1_trans = QLabel(p1_trans_text)
        p1_trans.setStyleSheet("color: #64748b; font-size: 11px;")
        prompt_layout.addWidget(p1_trans)

        prompt_layout.addSpacing(6)

        p2_title_text = "【Part 2 · Restaurant Dramatic Scene Line】" if is_en else "【后半段 · 餐厅对戏剧本台词】"
        p2_title = QLabel(p2_title_text)
        p2_title.setStyleSheet("color: #a78bfa; font-weight: bold; font-size: 12px;")
        prompt_layout.addWidget(p2_title)

        p2_text = QLabel('"Good evening, welcome to our restaurant. Take a seat, tonight is going to be unforgettable."')
        p2_text.setStyleSheet("color: #e2e8f0; font-size: 13px; font-style: italic;")
        p2_text.setWordWrap(True)
        prompt_layout.addWidget(p2_text)

        layout.addWidget(prompt_frame)

        # Status & Countdown Area
        status_init = "Ready: Click [Start Recording] for 3s countdown, then recite clearly into microphone." if is_en else "准备就绪：点击【开始录音】后将有 3 秒倒计时，请正对麦克风朗读"
        self.status_lbl = QLabel(status_init)
        self.status_lbl.setStyleSheet("color: #cbd5e1; font-weight: bold; font-size: 12px;")
        self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status_lbl)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, int(RECORD_DURATION))
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(18)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%v / %m s" if is_en else "%v / %m 秒")
        layout.addWidget(self.progress_bar)

        # Security Status Badge
        badge_init = "🛡️ CVCG Status: Pending (Anti-splicing & verbal consent verification runs upon completion)" if is_en else "🛡️ CVCG 状态: 待录制 (录制完成后自动执行防拼接与口令审查)"
        self.security_badge = QLabel(badge_init)
        self.security_badge.setStyleSheet("""
            background: rgba(30, 41, 59, 0.7);
            border: 1px dashed #475569;
            color: #94a3b8;
            border-radius: 6px;
            padding: 8px;
            font-size: 11px;
        """)
        self.security_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.security_badge)

        # Action Buttons
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(12)

        self.cancel_btn = QPushButton("Cancel" if is_en else "取消")
        self.cancel_btn.setObjectName("cancelBtn")
        self.cancel_btn.clicked.connect(self._on_cancel)
        btn_layout.addWidget(self.cancel_btn)

        self.start_btn = QPushButton("🔴 Start Recording (3s Countdown)" if is_en else "🔴 开始录音 (3s 倒计时)")
        self.start_btn.setObjectName("primaryBtn")
        self.start_btn.clicked.connect(self._start_recording_flow)
        btn_layout.addWidget(self.start_btn)

        layout.addLayout(btn_layout)

    def _start_recording_flow(self):
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        self._countdown_count = 3
        self._run_countdown()

    def _run_countdown(self):
        is_en = (self.lang == "en")
        if self._countdown_count > 0:
            count_msg = f"⏳ Recording begins in {self._countdown_count}s, get ready..." if is_en else f"⏳ 录音将在 {self._countdown_count} 秒后开始，请做好准备..."
            self.status_lbl.setText(count_msg)
            self.status_lbl.setStyleSheet("color: #fbbf24; font-size: 14px; font-weight: bold;")
            self._countdown_count -= 1
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(1000, self._run_countdown)
        else:
            self._begin_audio_capture()

    def _begin_audio_capture(self):
        is_en = (self.lang == "en")
        self._is_recording = True
        rec_msg = "🔴 Recording in progress... Please recite the lines above clearly!" if is_en else "🔴 正在录音中... 请清晰朗读上方框内的英文台词！"
        self.status_lbl.setText(rec_msg)
        self.status_lbl.setStyleSheet("color: #ef4444; font-size: 14px; font-weight: bold;")
        self.progress_bar.setValue(0)
        self.progress_bar.setStyleSheet("QProgressBar::chunk { background-color: #ef4444; }")

        self._recording_thread = AudioRecordingThread(duration=RECORD_DURATION, sr=TARGET_SAMPLE_RATE)
        self._recording_thread.tick.connect(self._on_recording_tick)
        self._recording_thread.finished_recording.connect(self._on_recording_finished)
        self._recording_thread.error.connect(self._on_recording_error)
        self._recording_thread.start()

    def _on_recording_tick(self, elapsed: int, total: int):
        self.progress_bar.setValue(elapsed)

    def _on_recording_finished(self, raw_audio: np.ndarray):
        is_en = (self.lang == "en")
        self._is_recording = False
        master_msg = "⚙️ Recording complete! Executing 4-stage studio mastering and CVCG verification..." if is_en else "⚙️ 录音完成！正在执行 4 阶母带音频标准化与 CVCG 安检验证..."
        self.status_lbl.setText(master_msg)
        self.status_lbl.setStyleSheet("color: #38bdf8; font-size: 12px; font-weight: bold;")

        try:
            # 1. Studio Mastering
            mastered_y = studio_master_audio(raw_audio, TARGET_SAMPLE_RATE)
            sf.write(str(self.target_path), mastered_y, TARGET_SAMPLE_RATE, subtype="PCM_16")

            # Also sync to default reference.wav
            default_ref = self.root_dir / "data" / "reference.wav"
            try:
                shutil.copy2(str(self.target_path), str(default_ref))
            except Exception:
                pass

            # 2. CVCG Biometric Verification
            guard = DualFactorBiometricGuard.get_instance()
            is_auth, msg, meta = guard.verify_reference_audio(self.target_path, bypass_cache=True)

            if is_auth:
                phrase_sim = meta.get("phrase_similarity", 1.0)
                bio_sim = meta.get("biometric_similarity", 1.0)
                pass_badge = (
                    f"✅ [CVCG PASS] Verbal & Biometric Consent Verified!\n"
                    f"Passphrase Sim: {phrase_sim:.2f} (>=0.80) | Biometric Sim: {bio_sim:.3f} (>=0.75)"
                ) if is_en else (
                    f"✅ [CVCG PASS] 法定口令与声纹验证通过！\n"
                    f"口令匹配度: {phrase_sim:.2f} (>=0.80) | 声纹一致度: {bio_sim:.3f} (>=0.75)"
                )
                self.security_badge.setText(pass_badge)
                self.security_badge.setStyleSheet("""
                    background: rgba(34, 197, 94, 0.2);
                    border: 1.5px solid #22c55e;
                    color: #4ade80;
                    border-radius: 6px;
                    padding: 8px;
                    font-size: 11px;
                    font-weight: bold;
                """)
                self.status_lbl.setText("🎉 Voice asset mastered and verified! Registered to studio session." if is_en else "🎉 录音资产制作成功！已自动完成合规认证并注册！")
                self.status_lbl.setStyleSheet("color: #4ade80; font-size: 13px; font-weight: bold;")

                info_title = "🎉 Voice Asset Mastered" if is_en else "🎉 录音制作成功"
                info_body = (
                    f"Baseline voice asset successfully recorded and verified!\n\n"
                    f"• Target File: {self.target_path.name}\n"
                    f"• Format: 24,000Hz 16-bit Mono PCM (-18 dB RMS Loudness)\n"
                    f"• CVCG Verification: PASS (Passphrase {phrase_sim*100:.1f}%, Biometric {bio_sim:.3f})\n\n"
                    f"Automatically activated as the primary studio voice!"
                ) if is_en else (
                    f"专属声纹已成功制作完成并保存！\n\n"
                    f"• 角色文件：{self.target_path.name}\n"
                    f"• 格式：24,000Hz 16-bit 单声道 PCM (-18 dB RMS 标准响度)\n"
                    f"• CVCG 安全认证：通过 (口令 {phrase_sim*100:.1f}%, 声纹 {bio_sim:.3f})\n\n"
                    f"已自动切换为主界面当前音色！"
                )
                QMessageBox.information(self, info_title, info_body)
                self.recording_succeeded.emit(str(self.target_path))
                self.accept()
            else:
                block_badge = f"🚨 [CVCG BLOCKED] {msg}" if is_en else f"🚨 [CVCG 拦截] {msg}"
                self.security_badge.setText(block_badge)
                self.security_badge.setStyleSheet("""
                    background: rgba(239, 68, 68, 0.25);
                    border: 2px solid #ef4444;
                    color: #f87171;
                    border-radius: 6px;
                    padding: 8px;
                    font-size: 11px;
                    font-weight: bold;
                """)
                self.status_lbl.setText("⚠️ Voice saved, but did not satisfy CVCG verification thresholds." if is_en else "⚠️ 录音已保存，但在安检门验证中未完全达到阈值")
                self.status_lbl.setStyleSheet("color: #f87171; font-size: 12px; font-weight: bold;")
                self.start_btn.setEnabled(True)
                self.cancel_btn.setEnabled(True)

        except Exception as e:
            self._on_recording_error(f"Mastering or verification failed: {e}" if is_en else f"母带处理或验证失败: {e}")

    def _on_recording_error(self, err_msg: str):
        is_en = (self.lang == "en")
        self._is_recording = False
        self.status_lbl.setText(f"❌ Recording error: {err_msg}" if is_en else f"❌ 录音出错: {err_msg}")
        self.status_lbl.setStyleSheet("color: #ef4444; font-size: 12px;")
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(True)
        QMessageBox.critical(self, "Recording Failed" if is_en else "录音失败", err_msg)

    def _on_cancel(self):
        if self._is_recording and self._recording_thread:
            self._recording_thread.cancel()
        self.reject()
