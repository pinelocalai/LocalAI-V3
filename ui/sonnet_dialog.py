"""
Shakespeare Sonnet 18 Interactive Rehearsal Dialog for LocalStudio.

Allows the user to recite Shakespeare's Sonnet 18 line by line:
- User recites the odd line (e.g. Line 1: 'Shall I compare thee to a summer's day?').
- AI co-star immediately delivers the even line (e.g. Line 2: 'Thou art more lovely and more temperate:')
  using the cloned reference voice and dynamic emotional prosody.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.sonnet_rehearsal import SONNET_18_LINES, SonnetRehearsalEngine, SonnetLine


class SonnetRehearsalDialog(QDialog):
    status_updated = Signal(str)
    line_advanced = Signal(int)

    def __init__(self, parent=None, runtime=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("🎭 Shakespeare Sonnet 18 - 实时对戏与声音克隆排练系统")
        self.setMinimumSize(960, 680)
        self.resize(1020, 720)

        self.runtime = runtime
        xtts = getattr(runtime, "xtts", None) if runtime else None
        asr = getattr(runtime, "asr", None) if runtime else None

        self.engine = SonnetRehearsalEngine(
            root_dir=ROOT_DIR,
            xtts=xtts,
            asr=asr,
            on_status=lambda msg: self.status_updated.emit(msg),
        )

        self.current_user_line_idx = 1  # 1, 3, 5, 7, 9, 11, 13
        self.is_playing = False
        self.line_widgets: dict[int, QFrame] = {}

        self.status_updated.connect(self._on_status)
        self.line_advanced.connect(self._on_line_advanced)

        self._build_ui()
        self._highlight_active_lines()

    def _build_ui(self) -> None:
        self.setStyleSheet("""
            QDialog {
                background-color: #0b101b;
                color: #e2e8f0;
                font-family: 'Segoe UI', 'Microsoft YaHei UI', sans-serif;
            }
            QFrame.topCard {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1a233a, stop:1 #131c2e);
                border: 1px solid #2d3748;
                border-radius: 8px;
            }
            QLabel.title {
                color: #60a5fa;
                font-size: 18px;
                font-weight: bold;
            }
            QLabel.subtitle {
                color: #94a3b8;
                font-size: 12px;
            }
            QScrollArea {
                border: 1px solid #1e293b;
                border-radius: 8px;
                background-color: #080d17;
            }
            QFrame.lineCard {
                background-color: #111827;
                border: 1px solid #1f2937;
                border-radius: 6px;
                margin-bottom: 4px;
            }
            QFrame.lineCardActiveUser {
                background-color: #1e293b;
                border: 2px solid #38bdf8;
                border-radius: 6px;
                margin-bottom: 4px;
            }
            QFrame.lineCardActiveAI {
                background-color: #1e293b;
                border: 2px solid #f59e0b;
                border-radius: 6px;
                margin-bottom: 4px;
            }
            QPushButton.actionBtn {
                background-color: #2563eb;
                color: white;
                font-weight: bold;
                font-size: 13px;
                padding: 10px 18px;
                border-radius: 6px;
                border: none;
            }
            QPushButton.actionBtn:hover {
                background-color: #1d4ed8;
            }
            QPushButton.micBtn {
                background-color: #059669;
                color: white;
                font-weight: bold;
                font-size: 13px;
                padding: 10px 18px;
                border-radius: 6px;
                border: none;
            }
            QPushButton.micBtn:hover {
                background-color: #047857;
            }
            QPushButton.secondaryBtn {
                background-color: #334155;
                color: #cbd5e1;
                font-size: 12px;
                padding: 8px 14px;
                border-radius: 6px;
                border: none;
            }
            QPushButton.secondaryBtn:hover {
                background-color: #475569;
            }
            QLabel.statusLabel {
                color: #38bdf8;
                font-size: 13px;
                font-weight: bold;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # 1. Header Card
        header_card = QFrame()
        header_card.setProperty("class", "topCard")
        h_layout = QHBoxLayout(header_card)
        h_layout.setContentsMargins(16, 12, 16, 12)

        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        lbl_title = QLabel("🎭 Shakespeare Sonnet 18 · 实时对戏排练系统")
        lbl_title.setProperty("class", "title")
        lbl_sub = QLabel("【演员A (你) 读单数句】 <---> 【演员B (AI克隆配音) 接双数句】 · 莎士比亚十四行诗实时合演")
        lbl_sub.setProperty("class", "subtitle")
        title_box.addWidget(lbl_title)
        title_box.addWidget(lbl_sub)
        h_layout.addLayout(title_box)

        h_layout.addStretch()

        self.btn_play_duet = QPushButton("🎶 连续朗诵全篇")
        self.btn_play_duet.setProperty("class", "secondaryBtn")
        self.btn_play_duet.clicked.connect(self._play_full_duet)
        h_layout.addWidget(self.btn_play_duet)

        layout.addWidget(header_card)

        # 2. Scrollable Script List
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll_content = QWidget()
        self.scroll_layout = QVBoxLayout(self.scroll_content)
        self.scroll_layout.setContentsMargins(8, 8, 8, 8)
        self.scroll_layout.setSpacing(6)

        for line in self.engine.lines:
            card = self._create_line_card(line)
            self.line_widgets[line.index] = card
            self.scroll_layout.addWidget(card)

        self.scroll_layout.addStretch()
        self.scroll.setWidget(self.scroll_content)
        layout.addWidget(self.scroll, stretch=1)

        # 3. Bottom Control Bar
        bottom_frame = QFrame()
        bottom_frame.setProperty("class", "topCard")
        b_layout = QVBoxLayout(bottom_frame)
        b_layout.setContentsMargins(16, 12, 16, 12)
        b_layout.setSpacing(10)

        # Status & Prompt
        status_box = QHBoxLayout()
        self.status_label = QLabel("🎬 准备就绪：请朗诵第 1 句，或点击按钮开始对戏。")
        self.status_label.setProperty("class", "statusLabel")
        status_box.addWidget(self.status_label)
        status_box.addStretch()

        self.take_label = QLabel("Take 1 / 7")
        self.take_label.setStyleSheet("color: #94a3b8; font-weight: bold;")
        status_box.addWidget(self.take_label)
        b_layout.addLayout(status_box)

        # Buttons
        btn_box = QHBoxLayout()
        btn_box.setSpacing(12)

        self.btn_mic = QPushButton("🎙️ 麦克风对上一句 (Speak via Mic)")
        self.btn_mic.setProperty("class", "micBtn")
        self.btn_mic.clicked.connect(self._record_and_advance)
        btn_box.addWidget(self.btn_mic)

        self.btn_advance = QPushButton("▶️ 我对上句，AI对下句 (Advance & AI Speak)")
        self.btn_advance.setProperty("class", "actionBtn")
        self.btn_advance.clicked.connect(self._advance_and_ai_speak)
        btn_box.addWidget(self.btn_advance)

        self.btn_repeat = QPushButton("🔁 重对本回合 (Re-take)")
        self.btn_repeat.setProperty("class", "secondaryBtn")
        self.btn_repeat.clicked.connect(self._repeat_take)
        btn_box.addWidget(self.btn_repeat)

        self.btn_reset = QPushButton("⏮️ 从头开始 (Reset)")
        self.btn_reset.setProperty("class", "secondaryBtn")
        self.btn_reset.clicked.connect(self._reset_rehearsal)
        btn_box.addWidget(self.btn_reset)

        btn_box.addStretch()

        self.btn_stop = QPushButton("🛑 停止播放")
        self.btn_stop.setProperty("class", "secondaryBtn")
        self.btn_stop.clicked.connect(self._stop_playback)
        btn_box.addWidget(self.btn_stop)

        b_layout.addLayout(btn_box)
        layout.addWidget(bottom_frame)

    def _create_line_card(self, line: SonnetLine) -> QFrame:
        card = QFrame()
        card.setProperty("class", "lineCard")
        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(12)

        # Role Badge
        is_user = (line.index % 2 == 1)
        role_label = QLabel(f"[{'👤 演员A (你)' if is_user else '🤖 演员B (AI)'}]")
        role_label.setFixedWidth(110)
        role_label.setStyleSheet(f"color: {'#38bdf8' if is_user else '#fbbf24'}; font-weight: bold;")
        layout.addWidget(role_label)

        # Line number
        num_label = QLabel(f"L{line.index:02d}")
        num_label.setFixedWidth(35)
        num_label.setStyleSheet("color: #64748b; font-weight: bold;")
        layout.addWidget(num_label)

        # Verse text & Chinese translation
        text_box = QVBoxLayout()
        text_box.setSpacing(2)

        en_label = QLabel(line.text)
        en_label.setStyleSheet("color: #f8fafc; font-size: 13px; font-weight: bold;")
        zh_label = QLabel(line.chinese)
        zh_label.setStyleSheet("color: #94a3b8; font-size: 11px;")

        text_box.addWidget(en_label)
        text_box.addWidget(zh_label)
        layout.addLayout(text_box, stretch=1)

        # Emotion & Stage Note
        emo_label = QLabel(f"[{line.emotion}]")
        emo_label.setFixedWidth(90)
        emo_label.setAlignment(Qt.AlignCenter)
        emo_label.setStyleSheet("color: #a78bfa; font-size: 11px; background: #2e1065; border-radius: 4px; padding: 2px;")
        layout.addWidget(emo_label)

        # Play single line button
        btn_play = QPushButton("▶ 试听")
        btn_play.setFixedSize(56, 26)
        btn_play.setStyleSheet("""
            QPushButton {
                background-color: #1e293b;
                color: #e2e8f0;
                border: 1px solid #334155;
                border-radius: 4px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #334155;
                color: #38bdf8;
            }
        """)
        btn_play.clicked.connect(lambda _, l=line: self._play_single_line(l))
        layout.addWidget(btn_play)

        return card

    def _highlight_active_lines(self) -> None:
        user_idx = self.current_user_line_idx
        ai_idx = user_idx + 1

        for idx, card in self.line_widgets.items():
            if idx == user_idx:
                card.setStyleSheet("background-color: #0c4a6e; border: 2px solid #38bdf8; border-radius: 6px;")
            elif idx == ai_idx:
                card.setStyleSheet("background-color: #78350f; border: 2px solid #f59e0b; border-radius: 6px;")
            else:
                card.setStyleSheet("background-color: #111827; border: 1px solid #1f2937; border-radius: 6px;")

        take_num = (user_idx // 2) + 1
        self.take_label.setText(f"Take {take_num} / 7")

    def _advance_and_ai_speak(self) -> None:
        if self.is_playing:
            return

        user_idx = self.current_user_line_idx
        ai_idx = user_idx + 1
        user_line = self.engine.get_line(user_idx)
        ai_line = self.engine.get_line(ai_idx)

        if not ai_line:
            self.status_label.setText("🎉 莎士比亚十四行诗全篇对戏已完成！")
            return

        self.is_playing = True
        self.status_label.setText(f"🔊 演员B (AI) 正在接第 {ai_idx} 句: \"{ai_line.text}\"")

        def worker():
            self.engine.synthesize_line(line=ai_line, play_audio=True)
            self.line_advanced.emit(user_idx + 2)

        threading.Thread(target=worker, daemon=True).start()

    def _record_and_advance(self) -> None:
        if self.is_playing:
            return

        self.is_playing = True
        self.status_label.setText("🎙️ 正在录音 (4秒)... 请朗读当前诗句")

        def worker():
            try:
                if self.engine.asr is None:
                    from core.asr import FasterWhisperASR
                    self.engine.asr = FasterWhisperASR(root_dir=ROOT_DIR, model_name="small")
                    self.engine.asr.load()

                text = self.engine.asr.record_and_transcribe(seconds=4, language="en")
                self.status_updated.emit(f"🎧 识别到你的声音: \"{text}\"")
                time.sleep(0.3)

                ai_idx = self.current_user_line_idx + 1
                ai_line = self.engine.get_line(ai_idx)
                if ai_line:
                    self.status_updated.emit(f"🔊 AI正在接第 {ai_idx} 句: \"{ai_line.text}\"")
                    self.engine.synthesize_line(line=ai_line, play_audio=True)

                self.line_advanced.emit(self.current_user_line_idx + 2)
            except Exception as e:
                self.status_updated.emit(f"录音识别错误: {e}")
                self.is_playing = False

        threading.Thread(target=worker, daemon=True).start()

    def _play_single_line(self, line: SonnetLine) -> None:
        def worker():
            self.status_updated.emit(f"🔊 播放第 {line.index} 句: \"{line.text}\"")
            self.engine.synthesize_line(line=line, play_audio=True)
            self.status_updated.emit("✅ 播放完毕")

        threading.Thread(target=worker, daemon=True).start()

    def _play_full_duet(self) -> None:
        if self.is_playing:
            return
        self.is_playing = True

        def worker():
            for line in self.engine.lines:
                if not self.is_playing:
                    break
                self.status_updated.emit(f"[{line.index}/14] 播放: \"{line.text}\"")
                self.engine.synthesize_line(line=line, play_audio=True)
                time.sleep(0.3)
            self.is_playing = False
            self.status_updated.emit("🎉 全篇连续朗诵完毕！")

        threading.Thread(target=worker, daemon=True).start()

    def _stop_playback(self) -> None:
        self.is_playing = False
        from core.runtime_guard import safe_sd_stop
        safe_sd_stop()
        self.status_label.setText("🛑 已停止播放。")

    def _repeat_take(self) -> None:
        self._highlight_active_lines()
        user_line = self.engine.get_line(self.current_user_line_idx)
        if user_line:
            self.status_label.setText(f"🔁 重对 Take: 请准备第 {user_line.index} 句 \"{user_line.text}\"")

    def _reset_rehearsal(self) -> None:
        self.current_user_line_idx = 1
        self._highlight_active_lines()
        self.status_label.setText("⏮️ 已重置：从第 1 句重新开始。")

    def _on_status(self, text: str) -> None:
        self.status_label.setText(text)

    def _on_line_advanced(self, next_user_idx: int) -> None:
        self.is_playing = False
        if next_user_idx > 14:
            self.status_label.setText("🎉 恭喜！莎士比亚十四行诗全篇对戏完美收官！")
            return

        self.current_user_line_idx = next_user_idx
        self._highlight_active_lines()
        user_line = self.engine.get_line(self.current_user_line_idx)
        if user_line:
            self.status_label.setText(f"👉 轮到你对第 {user_line.index} 句: \"{user_line.text}\"")
