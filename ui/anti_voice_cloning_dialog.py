"""
ui/anti_voice_cloning_dialog.py
Dedicated Cyber-Forensics HUD Modal for Anti-Voice Cloning & Deepfake Audio Detection.

Features:
- 100% standalone PySide6 QDialog (zero coupling with live chat, LLM, or XTTS runtime).
- Custom QPainter Animated Neon Probability Gauge & Dual Waveform/Mel-Spectrum Visualizer.
- Supports Drag-and-Drop WAV/MP3/FLAC, Active Voice Library Inspection, and 4s Live Mic Forensics.
- Multi-dimensional acoustic breakdown (Vocoder HF Cutoff, Glottal Jitter/Shimmer,
  Spectral Flux, Noise-Floor Zero-Padding, Biometric Anti-Splicing, EU AI Act Art. 50 Watermark).
- One-click Forensic Certificate export.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
from PySide6.QtCore import Qt, QRectF, QThread, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.runtime_guard import PORTAUDIO_LOCK, safe_sd_play, safe_sd_stop, wait_for_recording
from core.security.anti_voice_clone_detector import (
    AntiCloneReport,
    AntiVoiceCloneDetector,
    ForensicMetric,
)


# ==================== Background Workers ====================


class ForensicScanWorker(QThread):
    progress = Signal(int, str)
    completed = Signal(object)  # AntiCloneReport
    error = Signal(str)

    def __init__(self, audio_path: Path) -> None:
        super().__init__()
        self.audio_path = Path(audio_path)
        self._detector = AntiVoiceCloneDetector()

    def run(self) -> None:
        try:
            report = self._detector.analyze_file(
                self.audio_path,
                progress_cb=lambda pct, msg: self.progress.emit(int(pct), str(msg)),
            )
            self.completed.emit(report)
        except Exception as exc:
            self.error.emit(str(exc))


class MicCaptureWorker(QThread):
    tick = Signal(int, int)
    completed = Signal(str)  # path to saved temp wav
    error = Signal(str)

    def __init__(self, output_path: Path, seconds: int = 4, sr: int = 24000) -> None:
        super().__init__()
        self.output_path = Path(output_path)
        self.seconds = int(seconds)
        self.sr = int(sr)
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True
        safe_sd_stop()

    def run(self) -> None:
        try:
            import sounddevice as sd

            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            total_samples = int(self.seconds * self.sr)
            with PORTAUDIO_LOCK:
                audio = sd.rec(total_samples, samplerate=self.sr, channels=1, dtype="float32")

            start = time.monotonic()
            for sec in range(1, self.seconds + 1):
                if self._stop_requested:
                    safe_sd_stop()
                    return
                self.tick.emit(sec, self.seconds)
                target = start + sec
                while time.monotonic() < target:
                    if self._stop_requested:
                        safe_sd_stop()
                        return
                    time.sleep(0.05)

            wait_for_recording(0.3, grace=0.5)
            safe_sd_stop()
            if self._stop_requested:
                return

            sf.write(str(self.output_path), audio, self.sr, subtype="PCM_16")
            self.completed.emit(str(self.output_path))
        except Exception as exc:
            if not self._stop_requested:
                self.error.emit(str(exc))


# ==================== Custom Cyber-Forensics Widgets ====================


class ProbabilityGaugeWidget(QWidget):
    """Animated neon radial gauge showing AI Synthetic Clone Probability (0-100%)."""

    def __init__(self, lang: str = "zh", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.lang = lang
        self._target_value = 0.0
        self._display_value = 0.0
        self._verdict = "IDLE"  # IDLE | AUTHENTIC_HUMAN | SUSPICIOUS | AI_CLONED
        self.setMinimumSize(210, 210)
        self.setMaximumSize(240, 240)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._step_animation)

    def set_result(self, ai_prob: float, verdict: str) -> None:
        self._target_value = max(0.0, min(100.0, float(ai_prob)))
        self._verdict = verdict
        self._anim_timer.start()

    def reset(self) -> None:
        self._anim_timer.stop()
        self._target_value = 0.0
        self._display_value = 0.0
        self._verdict = "IDLE"
        self.update()

    def _step_animation(self) -> None:
        diff = self._target_value - self._display_value
        if abs(diff) < 0.25:
            self._display_value = self._target_value
            self._anim_timer.stop()
        else:
            self._display_value += diff * 0.16
        self.update()

    def _accent_color(self) -> QColor:
        if self._verdict == "AI_CLONED":
            return QColor("#ef4444")  # Crimson
        if self._verdict == "SUSPICIOUS":
            return QColor("#f59e0b")  # Amber
        if self._verdict == "AUTHENTIC_HUMAN":
            return QColor("#22c55e")  # Neon Green
        return QColor("#38bdf8")      # Cyber Cyan

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        side = min(w, h) - 24
        rect = QRectF((w - side) / 2.0, (h - side) / 2.0, side, side)

        # Outer subtle glow circle
        accent = self._accent_color()
        glow_color = QColor(accent)
        glow_color.setAlpha(36)
        painter.setPen(QPen(glow_color, 18, Qt.SolidLine, Qt.RoundCap))
        painter.drawArc(rect, 225 * 16, -270 * 16)

        # Background track arc (270 deg)
        painter.setPen(QPen(QColor("#1e293b"), 12, Qt.SolidLine, Qt.RoundCap))
        painter.drawArc(rect, 225 * 16, -270 * 16)

        # Foreground value arc
        span = -int(270 * 16 * (self._display_value / 100.0))
        if span != 0:
            painter.setPen(QPen(accent, 12, Qt.SolidLine, Qt.RoundCap))
            painter.drawArc(rect, 225 * 16, span)

        # Center percentage text
        painter.setPen(QColor("#f8fafc"))
        font_val = QFont("Segoe UI", 28, QFont.Bold)
        painter.setFont(font_val)
        val_txt = "--.-%" if self._verdict == "IDLE" else f"{self._display_value:.1f}%"
        painter.drawText(
            QRectF(0, h * 0.30, w, 46),
            Qt.AlignCenter,
            val_txt,
        )

        # Subtitle
        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        sub = "AI CLONE PROBABILITY" if self.lang == "en" else "AI 克隆伪造概率"
        painter.drawText(QRectF(0, h * 0.56, w, 20), Qt.AlignCenter, sub)

        # Verdict label inside bottom gap
        verdict_map_zh = {
            "IDLE": "等待检测",
            "AUTHENTIC_HUMAN": "✓ 真实人声",
            "SUSPICIOUS": "⚠ 疑似异常",
            "AI_CLONED": "✕ AI 克隆",
        }
        verdict_map_en = {
            "IDLE": "READY",
            "AUTHENTIC_HUMAN": "✓ AUTHENTIC",
            "SUSPICIOUS": "⚠ SUSPICIOUS",
            "AI_CLONED": "✕ AI CLONED",
        }
        v_txt = (verdict_map_en if self.lang == "en" else verdict_map_zh).get(self._verdict, self._verdict)
        painter.setPen(accent)
        painter.setFont(QFont("Segoe UI", 11, QFont.Bold))
        painter.drawText(QRectF(0, h * 0.72, w, 26), Qt.AlignCenter, v_txt)


class ForensicSpectrumWidget(QWidget):
    """Dual Waveform Oscilloscope + 40-Band Mel-Spectrum Forensics Visualizer."""

    def __init__(self, lang: str = "zh", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.lang = lang
        self._waveform: List[float] = []
        self._spectrum: List[float] = []
        self._scanning = False
        self._scan_phase = 0.0
        self.setMinimumHeight(185)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self._scan_timer = QTimer(self)
        self._scan_timer.setInterval(30)
        self._scan_timer.timeout.connect(self._tick_scan)

    def set_scanning(self, active: bool) -> None:
        self._scanning = bool(active)
        if active:
            self._scan_timer.start()
        else:
            self._scan_timer.stop()
        self.update()

    def set_data(self, waveform: List[float], spectrum: List[float]) -> None:
        self._waveform = list(waveform or [])
        self._spectrum = list(spectrum or [])
        self.update()

    def _tick_scan(self) -> None:
        self._scan_phase = (self._scan_phase + 0.04) % 1.0
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()

        # Dark studio canvas
        painter.setBrush(QColor("#050912"))
        painter.setPen(QPen(QColor("#1e293b"), 1.2))
        painter.drawRoundedRect(QRectF(1, 1, w - 2, h - 2), 10, 10)

        # Subtle grid lines
        grid_pen = QPen(QColor(30, 41, 59, 120), 1, Qt.DotLine)
        painter.setPen(grid_pen)
        mid_split = int(h * 0.48)
        painter.drawLine(10, mid_split, w - 10, mid_split)
        for frac in (0.25, 0.5, 0.75):
            x = int(w * frac)
            painter.drawLine(x, 8, x, h - 8)

        # Labels
        painter.setPen(QColor("#64748b"))
        painter.setFont(QFont("Consolas", 8))
        wf_lbl = "TIME-DOMAIN WAVEFORM" if self.lang == "en" else "时域声波示波器 (WAVEFORM)"
        sp_lbl = "40-BAND MEL SPECTRUM · HF VOCODER ZONE →" if self.lang == "en" else "40 频段梅尔频谱 · 高频声码器截断检测区 →"
        painter.drawText(12, 17, wf_lbl)
        painter.drawText(12, mid_split + 15, sp_lbl)

        # 1. Waveform Oscilloscope (top half)
        wf_center_y = h * 0.26
        wf_amp = h * 0.17
        if self._waveform:
            path = QPainterPath()
            n = len(self._waveform)
            step = (w - 24) / float(max(1, n - 1))
            for i, val in enumerate(self._waveform):
                x = 12 + i * step
                y = wf_center_y - val * wf_amp
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            painter.setPen(QPen(QColor("#38bdf8"), 1.6))
            painter.drawPath(path)
        else:
            # Idle flatline / gentle sine
            painter.setPen(QPen(QColor(56, 189, 248, 90), 1.2))
            painter.drawLine(12, int(wf_center_y), w - 12, int(wf_center_y))

        # 2. 40-Band Spectrum Bars (bottom half)
        spec_bottom = h - 10
        spec_max_h = h - mid_split - 28
        n_bars = len(self._spectrum) if self._spectrum else 40
        bar_area_w = w - 24
        bar_w = max(2.0, (bar_area_w / float(n_bars)) - 2.0)

        for i in range(n_bars):
            if self._spectrum:
                v = self._spectrum[i]
            elif self._scanning:
                v = 0.25 + 0.55 * abs(math.sin(self._scan_phase * math.pi * 4 + i * 0.35))
            else:
                v = 0.06
            bh = max(2.0, v * spec_max_h)
            bx = 12 + i * (bar_area_w / float(n_bars))
            by = spec_bottom - bh

            # Color gradient: low/mid = cyan/indigo, high vocoder zone (>70%) = violet/crimson
            if i >= int(n_bars * 0.72):
                grad = QLinearGradient(bx, by, bx, spec_bottom)
                grad.setColorAt(0.0, QColor("#f43f5e"))
                grad.setColorAt(1.0, QColor("#7c3aed"))
            else:
                grad = QLinearGradient(bx, by, bx, spec_bottom)
                grad.setColorAt(0.0, QColor("#38bdf8"))
                grad.setColorAt(1.0, QColor("#2563eb"))

            painter.setBrush(QBrush(grad))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(QRectF(bx, by, bar_w, bh), 2, 2)

        # High-frequency cutoff zone divider line
        hf_x = int(12 + bar_area_w * 0.72)
        painter.setPen(QPen(QColor(244, 63, 94, 150), 1.2, Qt.DashLine))
        painter.drawLine(hf_x, mid_split + 18, hf_x, spec_bottom)

        # Animated cyber scan sweep laser
        if self._scanning:
            sx = int(12 + (w - 24) * self._scan_phase)
            laser_grad = QLinearGradient(sx - 28, 0, sx + 4, 0)
            laser_grad.setColorAt(0.0, QColor(56, 189, 248, 0))
            laser_grad.setColorAt(1.0, QColor(56, 189, 248, 130))
            painter.setBrush(QBrush(laser_grad))
            painter.setPen(Qt.NoPen)
            painter.drawRect(QRectF(sx - 28, 4, 32, h - 8))
            painter.setPen(QPen(QColor("#7dd3fc"), 2))
            painter.drawLine(sx, 4, sx, h - 4)


# ==================== Main Cyber-Forensics HUD Dialog ====================


class AntiVoiceCloningDialog(QDialog):
    """
    Standalone Cyber-Forensics HUD Dialog for Anti-Voice Cloning & Deepfake Detection.
    """

    def __init__(
        self,
        parent=None,
        lang: str = "zh",
        voice_library: Optional[List[tuple[str, str]]] = None,
        initial_audio_path: Optional[Path | str] = None,
    ) -> None:
        super().__init__(parent)
        self.lang = "en" if str(lang).lower() == "en" else "zh"
        self.voice_library = voice_library or []
        self.current_audio_path: Optional[Path] = Path(initial_audio_path) if initial_audio_path else None
        self.last_report: Optional[AntiCloneReport] = None
        self._scan_worker: Optional[ForensicScanWorker] = None
        self._mic_worker: Optional[MicCaptureWorker] = None
        self._metric_widgets: dict[str, dict] = {}

        self.setObjectName("antiCloneDialog")
        self.setAcceptDrops(True)
        self.setWindowTitle(
            "🛡️ Anti-Voice Cloning & Deepfake Audio Forensics Studio"
            if self.lang == "en"
            else "🛡️ Anti-Voice Cloning · AI 声音克隆防伪与声学取证中心"
        )
        self.setMinimumSize(940, 680)
        self.resize(1020, 740)

        self._build_ui()
        self._apply_style()

        if self.current_audio_path and self.current_audio_path.exists():
            self._set_target_file(self.current_audio_path, auto_scan=True)

    def _tr(self, zh: str, en: str) -> str:
        return en if self.lang == "en" else zh

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        # ---- 1. Header Bar ----
        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        title_lbl = QLabel(
            self._tr(
                "🛡️ ANTI-VOICE CLONING · AI 声纹克隆防伪取证中枢",
                "🛡️ ANTI-VOICE CLONING · AI DEEPFAKE AUDIO FORENSICS HUD",
            )
        )
        title_lbl.setStyleSheet("color: #38bdf8; font-size: 17px; font-weight: bold; letter-spacing: 0.5px;")
        title_col.addWidget(title_lbl)

        sub_lbl = QLabel(
            self._tr(
                "Wav2Vec2 神经网络鉴伪 + 五维声学 DSP 联合引擎 (纯 CPU 零显存) · 支持外部音频拖拽与 4s 活体测音",
                "Wav2Vec2 Neural Deepfake Net + 5-Dim Acoustic DSP Hybrid (CPU 0-VRAM) · Drag-Drop & 4s Live Mic",
            )
        )
        sub_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
        title_col.addWidget(sub_lbl)
        header.addLayout(title_col)
        header.addStretch()

        self.status_pill = QLabel(self._tr("🟢 取证引擎就绪 (0 MB VRAM)", "🟢 ENGINE READY (0 MB VRAM)"))
        self.status_pill.setStyleSheet(
            "background: rgba(34, 197, 94, 0.16); color: #4ade80; "
            "border: 1px solid rgba(74, 222, 128, 0.45); border-radius: 10px; "
            "padding: 5px 12px; font-size: 11px; font-weight: bold;"
        )
        header.addWidget(self.status_pill)
        root.addLayout(header)

        # ---- 2. Input Control Deck (Library / Drag-Drop File / Live Mic / Audition) ----
        input_card = QFrame()
        input_card.setObjectName("hudCard")
        ic_layout = QVBoxLayout(input_card)
        ic_layout.setContentsMargins(12, 10, 12, 10)
        ic_layout.setSpacing(8)

        row1 = QHBoxLayout()
        row1.setSpacing(8)

        lib_lbl = QLabel(self._tr("🎭 音色库快检:", "🎭 Library Asset:"))
        lib_lbl.setStyleSheet("color: #cbd5e1; font-size: 12px; font-weight: bold;")
        row1.addWidget(lib_lbl)

        self.library_combo = QComboBox()
        self.library_combo.setObjectName("hudCombo")
        self.library_combo.setMinimumWidth(240)
        for label, path_str in self.voice_library:
            self.library_combo.addItem(label, path_str)
        row1.addWidget(self.library_combo, stretch=1)

        self.btn_load_lib = QPushButton(self._tr("🔍 检测所选音色", "🔍 Scan Selected"))
        self.btn_load_lib.setObjectName("cyberBtn")
        self.btn_load_lib.clicked.connect(self._on_scan_library_clicked)
        row1.addWidget(self.btn_load_lib)

        self.btn_browse = QPushButton(self._tr("📂 导入外部音频 (支持拖拽)", "📂 Browse Audio (Drag & Drop)"))
        self.btn_browse.setObjectName("cyberBtn")
        self.btn_browse.clicked.connect(self._on_browse_clicked)
        row1.addWidget(self.btn_browse)

        self.btn_mic_scan = QPushButton(self._tr("🎙️ 麦克风 4s 活体检测", "🎙️ 4s Live Mic Scan"))
        self.btn_mic_scan.setObjectName("accentPurpleBtn")
        self.btn_mic_scan.clicked.connect(self._on_mic_scan_clicked)
        row1.addWidget(self.btn_mic_scan)

        ic_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.target_file_lbl = QLabel(
            self._tr(
                "💡 提示：可直接将任意 .wav / .mp3 / .flac 文件拖入本窗口，或点击上方按钮开始 AI 克隆鉴伪。",
                "💡 Tip: Drag & drop any .wav / .mp3 / .flac file directly into this window, or use the buttons above.",
            )
        )
        self.target_file_lbl.setStyleSheet("color: #93c5fd; font-size: 11px;")
        row2.addWidget(self.target_file_lbl, stretch=1)

        self.btn_audition = QPushButton(self._tr("🔊 试听音频", "🔊 Audition"))
        self.btn_audition.setObjectName("subtleBtn")
        self.btn_audition.setEnabled(False)
        self.btn_audition.clicked.connect(self._on_audition_clicked)
        row2.addWidget(self.btn_audition)

        self.btn_rescan = QPushButton(self._tr("⚡ 重新扫描", "⚡ Re-Scan"))
        self.btn_rescan.setObjectName("primaryScanBtn")
        self.btn_rescan.setEnabled(False)
        self.btn_rescan.clicked.connect(self._on_rescan_clicked)
        row2.addWidget(self.btn_rescan)

        ic_layout.addLayout(row2)
        root.addWidget(input_card)

        # ---- 3. Center Split: Left Gauge & Badges | Right Spectrum & 5-Dim Forensics ----
        center_row = QHBoxLayout()
        center_row.setSpacing(12)

        # Left Panel: Radial Gauge + Provenance Badges
        left_panel = QFrame()
        left_panel.setObjectName("hudCard")
        left_panel.setFixedWidth(275)
        lp_layout = QVBoxLayout(left_panel)
        lp_layout.setContentsMargins(14, 14, 14, 14)
        lp_layout.setSpacing(10)

        self.gauge = ProbabilityGaugeWidget(lang=self.lang)
        lp_layout.addWidget(self.gauge, alignment=Qt.AlignHCenter)

        self.verdict_banner = QLabel(self._tr("等待载入音频进行取证", "Awaiting Audio Sample"))
        self.verdict_banner.setAlignment(Qt.AlignCenter)
        self.verdict_banner.setWordWrap(True)
        self.verdict_banner.setStyleSheet(
            "background: rgba(30, 41, 59, 0.7); color: #cbd5e1; "
            "border: 1px solid #334155; border-radius: 8px; padding: 8px; font-size: 12px; font-weight: bold;"
        )
        lp_layout.addWidget(self.verdict_banner)

        # 3 Security Badges
        self.badge_watermark = self._make_badge(
            self._tr("🔏 EU AI Act Art.50 水印: 待测", "🔏 EU AI Act Art.50 Watermark: --")
        )
        self.badge_cvcg = self._make_badge(
            self._tr("🛡️ CVCG 授权白名单: 待测", "🛡️ CVCG Consent Whitelist: --")
        )
        self.badge_meta = self._make_badge(
            self._tr("📊 规格: -- Hz | -- s | -- ms", "📊 Specs: -- Hz | -- s | -- ms")
        )
        lp_layout.addWidget(self.badge_watermark)
        lp_layout.addWidget(self.badge_cvcg)
        lp_layout.addWidget(self.badge_meta)
        lp_layout.addStretch()

        center_row.addWidget(left_panel)

        # Right Panel: Waveform/Spectrum + Multi-Dimensional Forensic Bars
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        self.spectrum_widget = ForensicSpectrumWidget(lang=self.lang)
        right_col.addWidget(self.spectrum_widget)

        # Scrollable 5-Dimension Forensic Breakdown Card
        metrics_card = QFrame()
        metrics_card.setObjectName("hudCard")
        mc_layout = QVBoxLayout(metrics_card)
        mc_layout.setContentsMargins(12, 10, 12, 10)
        mc_layout.setSpacing(6)

        mc_title = QLabel(
            self._tr(
                "🧠 神经网络 + 五维声学取证指标拆解 (异常度越高 = AI 克隆嫌疑越大)",
                "🧠 NEURAL + 5-DIMENSIONAL ACOUSTIC FORENSIC BREAKDOWN (Higher = More Synthetic)",
            )
        )
        mc_title.setStyleSheet("color: #38bdf8; font-size: 12px; font-weight: bold;")
        mc_layout.addWidget(mc_title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: transparent;")
        scroll_inner = QWidget()
        scroll_inner.setStyleSheet("background: transparent;")
        self.metrics_layout = QVBoxLayout(scroll_inner)
        self.metrics_layout.setContentsMargins(0, 2, 4, 2)
        self.metrics_layout.setSpacing(8)

        placeholder_keys = [
            ("neural_wav2vec2", "🧠 Wav2Vec2 神经网络深度鉴伪", "🧠 Wav2Vec2 Neural Deepfake Net"),
            ("vocoder_hf", "高频截断与声码器伪影", "Vocoder HF Cutoff & Artifacts"),
            ("glottal_jitter", "声门微颤与基频抖动", "Glottal Jitter & Shimmer"),
            ("mfcc_trajectory", "频谱通量与共振峰动态", "Spectral Flux & Formant Dynamics"),
            ("noise_floor", "底噪残余与数字零填充", "Noise Floor & Zero-Padding"),
            ("biometric_consistency", "声纹一致性 (防拼接篡改)", "Biometric Voiceprint Consistency"),
        ]
        for key, zh_name, en_name in placeholder_keys:
            self._add_metric_row(key, en_name if self.lang == "en" else zh_name)

        self.metrics_layout.addStretch()
        scroll.setWidget(scroll_inner)
        mc_layout.addWidget(scroll, stretch=1)
        right_col.addWidget(metrics_card, stretch=1)

        center_row.addLayout(right_col, stretch=1)
        root.addLayout(center_row, stretch=1)

        # ---- 4. Diagnostic Log Box & Footer Actions ----
        self.diag_box = QTextEdit()
        self.diag_box.setReadOnly(True)
        self.diag_box.setMaximumHeight(92)
        self.diag_box.setStyleSheet(
            "background-color: #050912; color: #cbd5e1; border: 1px solid #1e293b; "
            "border-radius: 8px; padding: 6px 10px; font-size: 11px; font-family: 'Consolas', 'Microsoft YaHei';"
        )
        self.diag_box.setPlaceholderText(
            self._tr("取证扫描诊断日志将在此实时输出...", "Forensic diagnostic logs will stream here...")
        )
        root.addWidget(self.diag_box)

        footer = QHBoxLayout()
        footer.setSpacing(10)

        self.scan_progress = QProgressBar()
        self.scan_progress.setRange(0, 100)
        self.scan_progress.setValue(0)
        self.scan_progress.setFixedHeight(14)
        self.scan_progress.setTextVisible(False)
        self.scan_progress.setStyleSheet(
            "QProgressBar { background: #0f172a; border: 1px solid #1e293b; border-radius: 6px; }"
            "QProgressBar::chunk { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #0ea5e9, stop:1 #8b5cf6); border-radius: 5px; }"
        )
        footer.addWidget(self.scan_progress, stretch=1)

        self.btn_export = QPushButton(self._tr("📄 导出防伪鉴定证书", "📄 Export Forensic Certificate"))
        self.btn_export.setObjectName("cyberBtn")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export_certificate)
        footer.addWidget(self.btn_export)

        self.btn_close = QPushButton(self._tr("关闭窗口", "Close"))
        self.btn_close.setObjectName("closeBtn")
        self.btn_close.clicked.connect(self.close)
        footer.addWidget(self.btn_close)

        root.addLayout(footer)

    def _make_badge(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setWordWrap(True)
        lbl.setStyleSheet(
            "background: rgba(15, 23, 42, 0.85); color: #94a3b8; "
            "border: 1px solid #1e293b; border-radius: 6px; padding: 6px 8px; font-size: 11px;"
        )
        return lbl

    def _add_metric_row(self, key: str, title: str) -> None:
        box = QFrame()
        box.setStyleSheet("background: rgba(15, 23, 42, 0.6); border: 1px solid #1e293b; border-radius: 7px;")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(4)

        top = QHBoxLayout()
        name_lbl = QLabel(title)
        name_lbl.setStyleSheet("color: #f1f5f9; font-size: 12px; font-weight: bold; border: none;")
        top.addWidget(name_lbl)
        top.addStretch()

        raw_lbl = QLabel("--")
        raw_lbl.setStyleSheet("color: #64748b; font-size: 10px; font-family: 'Consolas'; border: none;")
        top.addWidget(raw_lbl)

        pct_lbl = QLabel("0.0%")
        pct_lbl.setStyleSheet("color: #38bdf8; font-size: 11px; font-weight: bold; border: none; min-width: 44px;")
        pct_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        top.addWidget(pct_lbl)
        lay.addLayout(top)

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setFixedHeight(7)
        bar.setTextVisible(False)
        bar.setStyleSheet(
            "QProgressBar { background: #0f172a; border: none; border-radius: 3px; }"
            "QProgressBar::chunk { background: #38bdf8; border-radius: 3px; }"
        )
        lay.addWidget(bar)

        detail_lbl = QLabel(self._tr("等待取证扫描...", "Awaiting scan..."))
        detail_lbl.setStyleSheet("color: #94a3b8; font-size: 10.5px; border: none;")
        detail_lbl.setWordWrap(True)
        lay.addWidget(detail_lbl)

        self.metrics_layout.addWidget(box)
        self._metric_widgets[key] = {
            "raw": raw_lbl,
            "pct": pct_lbl,
            "bar": bar,
            "detail": detail_lbl,
        }

    def _apply_style(self) -> None:
        self.setStyleSheet("""
            QDialog#antiCloneDialog {
                background-color: #070b13;
                border: 1.5px solid #2563eb;
            }
            QFrame#hudCard {
                background-color: #0b1220;
                border: 1px solid #1e293b;
                border-radius: 10px;
            }
            QComboBox#hudCombo {
                background-color: #0f172a;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 5px 10px;
                font-size: 12px;
            }
            QPushButton#cyberBtn {
                background: #172554;
                color: #93c5fd;
                border: 1px solid #3b82f6;
                border-radius: 6px;
                padding: 6px 12px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton#cyberBtn:hover { background: #1e3a8a; color: #ffffff; }
            QPushButton#cyberBtn:disabled { background: #0f172a; color: #475569; border-color: #1e293b; }
            QPushButton#accentPurpleBtn {
                background: #3b0764;
                color: #e9d5ff;
                border: 1px solid #a855f7;
                border-radius: 6px;
                padding: 6px 12px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton#accentPurpleBtn:hover { background: #581c87; color: #ffffff; }
            QPushButton#primaryScanBtn {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #0284c7, stop:1 #2563eb);
                color: #ffffff;
                border: 1px solid #38bdf8;
                border-radius: 6px;
                padding: 6px 14px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton#primaryScanBtn:hover { background: #0ea5e9; }
            QPushButton#primaryScanBtn:disabled { background: #0f172a; color: #475569; border-color: #1e293b; }
            QPushButton#subtleBtn {
                background: #1e293b;
                color: #cbd5e1;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 6px 12px;
                font-size: 12px;
            }
            QPushButton#subtleBtn:hover { background: #334155; color: #ffffff; }
            QPushButton#closeBtn {
                background: #7f1d1d;
                color: #fecaca;
                border: 1px solid #ef4444;
                border-radius: 6px;
                padding: 6px 16px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton#closeBtn:hover { background: #b91c1c; color: #ffffff; }
        """)

    # ---- Drag & Drop Support ----

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and url.toLocalFile().lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg"):
                    self._set_target_file(p, auto_scan=True)
                    event.acceptProposedAction()
                    return

    # ---- Actions ----

    def _set_target_file(self, path: Path, auto_scan: bool = True) -> None:
        self.current_audio_path = Path(path)
        self.target_file_lbl.setText(
            self._tr(f"🎯 当前待测音频: {self.current_audio_path.name}", f"🎯 Target Audio: {self.current_audio_path.name}")
        )
        self.btn_audition.setEnabled(True)
        self.btn_rescan.setEnabled(True)
        if auto_scan:
            self._start_scan(self.current_audio_path)

    def _on_scan_library_clicked(self) -> None:
        path_str = self.library_combo.currentData()
        if not path_str:
            return
        p = Path(path_str)
        if not p.exists():
            QMessageBox.warning(self, "File Not Found", f"Audio file does not exist:\n{p}")
            return
        self._set_target_file(p, auto_scan=True)

    def _on_browse_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            self._tr("选择需要鉴伪的音频文件", "Select Audio File for Deepfake Forensics"),
            "",
            "Audio Files (*.wav *.mp3 *.flac *.ogg);;All Files (*.*)",
        )
        if file_path:
            self._set_target_file(Path(file_path), auto_scan=True)

    def _on_rescan_clicked(self) -> None:
        if self.current_audio_path and self.current_audio_path.exists():
            self._start_scan(self.current_audio_path)

    def _on_audition_clicked(self) -> None:
        if not self.current_audio_path or not self.current_audio_path.exists():
            return
        try:
            safe_sd_stop()
            data, sr = sf.read(str(self.current_audio_path), dtype="float32")
            safe_sd_play(data, int(sr))
            self._append_log(self._tr(f"🔊 正在试听: {self.current_audio_path.name}", f"🔊 Playing: {self.current_audio_path.name}"))
        except Exception as exc:
            self._append_log(f"⚠️ Playback failed: {exc}")

    def _on_mic_scan_clicked(self) -> None:
        if self._mic_worker and self._mic_worker.isRunning():
            return
        if self._scan_worker and self._scan_worker.isRunning():
            return

        safe_sd_stop()
        temp_wav = Path(__file__).resolve().parents[1] / "data" / "temp" / "anti_clone_mic_probe.wav"
        self._set_busy(True, self._tr("🎙️ 正在录制 4 秒现场人声...", "🎙️ Recording 4s live mic..."))
        self.diag_box.clear()
        self._append_log(self._tr("🎙️ 请对着麦克风自然说话 4 秒，系统将检测活体声学特征...", "🎙️ Speak naturally for 4s for live authenticity scan..."))

        self._mic_worker = MicCaptureWorker(temp_wav, seconds=4, sr=24000)
        self._mic_worker.tick.connect(self._on_mic_tick)
        self._mic_worker.completed.connect(self._on_mic_completed)
        self._mic_worker.error.connect(self._on_worker_error)
        self._mic_worker.start()

    def _on_mic_tick(self, sec: int, total: int) -> None:
        self.scan_progress.setValue(int((sec / float(total)) * 45))
        self.status_pill.setText(self._tr(f"🎙️ 活体录音中 ({sec}/{total}s)...", f"🎙️ Recording ({sec}/{total}s)..."))

    def _on_mic_completed(self, saved_path: str) -> None:
        self._append_log(self._tr("✅ 4 秒录音完成，立即启动多维防伪取证引擎...", "✅ 4s mic capture done. Launching forensic scan..."))
        self._set_target_file(Path(saved_path), auto_scan=True)

    def _start_scan(self, path: Path) -> None:
        if self._scan_worker and self._scan_worker.isRunning():
            return

        self._set_busy(True, self._tr("🔬 正在执行声学取证扫描...", "🔬 Running Acoustic Forensics..."))
        self.spectrum_widget.set_scanning(True)
        self.scan_progress.setValue(5)
        self.diag_box.clear()
        self._append_log(self._tr(f"🚀 启动 Anti-Voice Cloning 深度取证: {path.name}", f"🚀 Launching Anti-Voice Cloning Forensics: {path.name}"))

        self._scan_worker = ForensicScanWorker(path)
        self._scan_worker.progress.connect(self._on_scan_progress)
        self._scan_worker.completed.connect(self._on_scan_completed)
        self._scan_worker.error.connect(self._on_worker_error)
        self._scan_worker.start()

    def _on_scan_progress(self, pct: int, msg: str) -> None:
        self.scan_progress.setValue(pct)
        self._append_log(f"[{pct:3d}%] {msg}")

    def _on_scan_completed(self, report: AntiCloneReport) -> None:
        self.last_report = report
        self.spectrum_widget.set_scanning(False)
        self.spectrum_widget.set_data(report.waveform_preview, report.spectrum_preview)
        self.gauge.set_result(report.ai_probability, report.verdict)
        self._set_busy(False, self._tr("🟢 取证完成 (0 MB VRAM)", "🟢 SCAN COMPLETE (0 MB VRAM)"))
        self.btn_export.setEnabled(True)

        # Verdict Banner
        if report.verdict == "AI_CLONED":
            banner_txt = self._tr(
                f"🚨 高危告警：检测到 AI 克隆/合成声音\n(AI 伪造概率 {report.ai_probability:.1f}%)",
                f"🚨 HIGH RISK: AI CLONED / SYNTHETIC SPEECH\n(AI Probability: {report.ai_probability:.1f}%)",
            )
            banner_css = "background: rgba(239, 68, 68, 0.22); color: #fca5a5; border: 1.5px solid #ef4444; border-radius: 8px; padding: 8px; font-size: 12px; font-weight: bold;"
        elif report.verdict == "SUSPICIOUS":
            banner_txt = self._tr(
                f"⚠️ 中危提示：检测到声学异常或重处理痕迹\n(嫌疑指数 {report.ai_probability:.1f}%)",
                f"⚠️ MEDIUM RISK: SUSPICIOUS ACOUSTIC ANOMALY\n(Synthetic Index: {report.ai_probability:.1f}%)",
            )
            banner_css = "background: rgba(245, 158, 11, 0.20); color: #fcd34d; border: 1.5px solid #f59e0b; border-radius: 8px; padding: 8px; font-size: 12px; font-weight: bold;"
        else:
            banner_txt = self._tr(
                f"✅ 验证通过：真实自然人类原声\n(真实人声置信度 {report.human_probability:.1f}%)",
                f"✅ VERIFIED: AUTHENTIC HUMAN VOICE\n(Human Confidence: {report.human_probability:.1f}%)",
            )
            banner_css = "background: rgba(34, 197, 94, 0.20); color: #86efac; border: 1.5px solid #22c55e; border-radius: 8px; padding: 8px; font-size: 12px; font-weight: bold;"

        self.verdict_banner.setText(banner_txt)
        self.verdict_banner.setStyleSheet(banner_css)

        # Badges
        if report.watermark_detected:
            self.badge_watermark.setText(
                self._tr(f"🚨 EU AI Act 水印: 已检出 AI50 合成标记!", f"🚨 EU AI Act Watermark: AI50 DETECTED!")
            )
            self.badge_watermark.setStyleSheet("background: rgba(239,68,68,0.2); color: #fca5a5; border: 1px solid #ef4444; border-radius: 6px; padding: 6px 8px; font-size: 11px; font-weight: bold;")
        else:
            self.badge_watermark.setText(
                self._tr("🔏 EU AI Act 水印: 未检出合成水印", "🔏 EU AI Act Watermark: None Found")
            )
            self.badge_watermark.setStyleSheet("background: rgba(15,23,42,0.85); color: #94a3b8; border: 1px solid #334155; border-radius: 6px; padding: 6px 8px; font-size: 11px;")

        if report.cvcg_preauthorized:
            self.badge_cvcg.setText(self._tr("🛡️ CVCG 白名单: 已登记合规授权资产", "🛡️ CVCG Whitelist: Pre-Authorized Asset"))
            self.badge_cvcg.setStyleSheet("background: rgba(34,197,94,0.16); color: #4ade80; border: 1px solid #22c55e; border-radius: 6px; padding: 6px 8px; font-size: 11px; font-weight: bold;")
        else:
            self.badge_cvcg.setText(self._tr("🛡️ CVCG 白名单: 外部/未登记音频", "🛡️ CVCG Whitelist: External / Unregistered"))
            self.badge_cvcg.setStyleSheet("background: rgba(15,23,42,0.85); color: #cbd5e1; border: 1px solid #334155; border-radius: 6px; padding: 6px 8px; font-size: 11px;")

        self.badge_meta.setText(
            f"📊 {report.sample_rate} Hz | {report.duration_sec:.2f}s | {report.analysis_time_ms:.0f} ms\n"
            f"🔑 SHA256: {report.sha256[:18]}..."
        )

        # Update 5 forensic metric rows
        for m in report.metrics:
            w = self._metric_widgets.get(m.key)
            if not w:
                continue
            pct = int(round(m.score * 100))
            w["raw"].setText(m.raw_value_str)
            w["pct"].setText(f"{m.score * 100:.1f}%")
            w["bar"].setValue(pct)
            w["detail"].setText(m.detail_en if self.lang == "en" else m.detail_zh)

            if m.score >= 0.60:
                color = "#ef4444"
            elif m.score >= 0.38:
                color = "#f59e0b"
            else:
                color = "#22c55e"
            w["pct"].setStyleSheet(f"color: {color}; font-size: 11px; font-weight: bold; border: none; min-width: 44px;")
            w["bar"].setStyleSheet(
                f"QProgressBar {{ background: #0f172a; border: none; border-radius: 3px; }}"
                f"QProgressBar::chunk {{ background: {color}; border-radius: 3px; }}"
            )

        notes = report.diagnostic_notes_en if self.lang == "en" else report.diagnostic_notes_zh
        for n in notes:
            self._append_log(f"• {n}")

    def _on_worker_error(self, err_msg: str) -> None:
        self.spectrum_widget.set_scanning(False)
        self._set_busy(False, self._tr("🔴 扫描出错", "🔴 SCAN ERROR"))
        self._append_log(f"❌ Error: {err_msg}")
        QMessageBox.warning(self, "Forensic Scan Error", err_msg)

    def _on_export_certificate(self) -> None:
        if not self.last_report:
            return
        default_name = f"forensic_report_{Path(self.last_report.file_name).stem}.txt"
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            self._tr("导出 AI 声音防伪鉴定报告", "Export Forensic Certificate"),
            default_name,
            "Text Report (*.txt)",
        )
        if out_path:
            Path(out_path).write_text(self.last_report.to_certificate_text(lang=self.lang), encoding="utf-8")
            self._append_log(self._tr(f"💾 鉴定证书已导出至: {out_path}", f"💾 Certificate exported to: {out_path}"))

    def _set_busy(self, busy: bool, status_text: str) -> None:
        self.btn_load_lib.setEnabled(not busy)
        self.btn_browse.setEnabled(not busy)
        self.btn_mic_scan.setEnabled(not busy)
        self.btn_rescan.setEnabled((not busy) and (self.current_audio_path is not None))
        self.status_pill.setText(status_text)

    def _append_log(self, line: str) -> None:
        self.diag_box.append(line)

    def closeEvent(self, event) -> None:
        safe_sd_stop()
        if self._mic_worker and self._mic_worker.isRunning():
            self._mic_worker.request_stop()
            self._mic_worker.wait(800)
        if self._scan_worker and self._scan_worker.isRunning():
            self._scan_worker.wait(800)
        event.accept()
