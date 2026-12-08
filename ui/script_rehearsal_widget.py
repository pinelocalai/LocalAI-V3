"""
Embedded Bottom Universal Script Rehearsal Deck for LocalStudio.

Features:
1. Dynamic Model-Driven Line Identification:
   - Regardless of which line the user speaks (line 1, line 2, or jumping ahead),
     the AI identifies the exact line and delivers the following line in the script.
2. Universal Script Ingestion:
   - Supports any script, poem, or screenplay (.txt, .md, .docx, .json, or raw text pasted).
   - Allows switching between multiple scripts on the fly.
3. Expressive Voice Cloning:
   - Synthesizes and plays the AI co-star response using XTTS-v2 with emotional prosody.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.script_rehearsal_engine import (
    RehearsalScript,
    ScriptLine,
    UniversalScriptEngine,
)
from ui.i18n import t


class ScriptRehearsalWidget(QFrame):
    status_updated = Signal(str)
    turn_updated = Signal(dict)
    script_changed = Signal(object)

    def __init__(self, parent=None, runtime=None, lang: str = "zh") -> None:
        super().__init__(parent)
        self.setObjectName("scriptRehearsalDeck")
        self.runtime = runtime
        self.current_lang = lang

        xtts = getattr(runtime, "xtts", None) if runtime else None
        asr = getattr(runtime, "asr", None) if runtime else None
        llm = getattr(runtime, "gemma", None) if runtime else None

        self.engine = UniversalScriptEngine(
            root_dir=ROOT_DIR,
            xtts=xtts,
            asr=asr,
            llm=llm,
            on_status=lambda msg: self.status_updated.emit(msg),
        )

        self.expected_user_idx = 1
        self.is_recording = False
        self.is_playing = False
        self.is_collapsed = True

        self.status_updated.connect(self._on_status)
        self.turn_updated.connect(self._on_turn_updated)

        self._build_ui()
        self.set_collapsed(True)
        self._refresh_script_list()
        self._on_script_selected(self.combo_scripts.currentIndex())

    def _build_ui(self) -> None:
        self.setStyleSheet("""
            QFrame#scriptRehearsalDeck {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0f172a, stop:0.5 #111827, stop:1 #0f172a);
                border: 1px solid #334155;
                border-radius: 8px;
            }
            QLabel.deckTitle {
                color: #38bdf8;
                font-weight: bold;
                font-size: 13px;
            }
            QLabel.deckSubtitle {
                color: #94a3b8;
                font-size: 11px;
            }
            QComboBox.scriptCombo {
                background-color: #1e293b;
                color: #f8fafc;
                border: 1px solid #475569;
                border-radius: 4px;
                padding: 4px 8px;
                font-size: 12px;
                min-width: 200px;
            }
            QFrame.lineCard {
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 6px;
            }
            QFrame.lineCardUser {
                background-color: #0c4a6e;
                border: 1px solid #0284c7;
                border-radius: 6px;
                padding: 6px;
            }
            QFrame.lineCardAI {
                background-color: #78350f;
                border: 1px solid #d97706;
                border-radius: 6px;
                padding: 6px;
            }
            QPushButton.deckBtnPrimary {
                background-color: #0284c7;
                color: white;
                font-weight: bold;
                font-size: 12px;
                padding: 6px 12px;
                border-radius: 5px;
                border: none;
            }
            QPushButton.deckBtnPrimary:hover {
                background-color: #0369a1;
            }
            QPushButton.deckBtnMic {
                background-color: #059669;
                color: white;
                font-weight: bold;
                font-size: 12px;
                padding: 6px 14px;
                border-radius: 5px;
                border: none;
            }
            QPushButton.deckBtnMic:hover {
                background-color: #047857;
            }
            QPushButton.deckBtnSec {
                background-color: #334155;
                color: #cbd5e1;
                font-size: 11px;
                padding: 5px 10px;
                border-radius: 4px;
                border: none;
            }
            QPushButton.deckBtnSec:hover {
                background-color: #475569;
            }
            QLabel.statusText {
                color: #38bdf8;
                font-size: 11px;
                font-weight: bold;
            }
        """)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 8, 10, 8)
        main_layout.setSpacing(6)

        # ---------------- 1. Deck Header: Script Selector & Ingestion ----------------
        header_row = QHBoxLayout()
        header_row.setSpacing(8)

        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        self.lbl_title = QLabel("🎭 智能剧本与台词对戏提词器")
        self.lbl_title.setProperty("class", "deckTitle")
        self.lbl_sub = QLabel("AI 自动识别你念的任意台词，并无缝接读下一句 (通用多剧本对戏)")
        self.lbl_sub.setProperty("class", "deckSubtitle")
        title_box.addWidget(self.lbl_title)
        title_box.addWidget(self.lbl_sub)
        header_row.addLayout(title_box)

        header_row.addStretch()

        # Script dropdown
        self.lbl_script = QLabel("当前剧本:")
        self.lbl_script.setStyleSheet("color: #94a3b8; font-size: 11px;")
        header_row.addWidget(self.lbl_script)

        self.combo_scripts = QComboBox()
        self.combo_scripts.setProperty("class", "scriptCombo")
        self.combo_scripts.currentIndexChanged.connect(self._on_script_selected)
        header_row.addWidget(self.combo_scripts)

        # Ingestion Buttons
        self.btn_import_file = QPushButton("📁 导入文件")
        self.btn_import_file.setProperty("class", "deckBtnSec")
        self.btn_import_file.setToolTip("导入本地剧本文件 (.txt, .md, .docx, .json)")
        self.btn_import_file.clicked.connect(self._import_file)
        header_row.addWidget(self.btn_import_file)

        self.btn_paste_script = QPushButton("✍️ 贴入剧本")
        self.btn_paste_script.setProperty("class", "deckBtnSec")
        self.btn_paste_script.setToolTip("直接粘贴剧本台词文本进行解析与学习")
        self.btn_paste_script.clicked.connect(self._paste_script)
        header_row.addWidget(self.btn_paste_script)

        self.btn_toggle_collapse = QPushButton("🔽 收起")
        self.btn_toggle_collapse.setProperty("class", "deckBtnSec")
        self.btn_toggle_collapse.clicked.connect(self._toggle_collapse)
        header_row.addWidget(self.btn_toggle_collapse)

        main_layout.addLayout(header_row)

        # ---------------- 2. Teleprompter Body Container ----------------
        self.body_container = QWidget()
        body_layout = QVBoxLayout(self.body_container)
        body_layout.setContentsMargins(0, 4, 0, 0)
        body_layout.setSpacing(6)

        # Cards row: [你念的这句 / 上句] <---> [AI接的这句 / 下句]
        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(8)

        # Card Left: User Turn
        self.card_user = QFrame()
        self.card_user.setProperty("class", "lineCardUser")
        user_layout = QVBoxLayout(self.card_user)
        user_layout.setContentsMargins(8, 6, 8, 6)
        user_layout.setSpacing(2)

        u_top = QHBoxLayout()
        self.lbl_user_badge = QLabel("👤 演员A (你来念)")
        self.lbl_user_badge.setStyleSheet("color: #38bdf8; font-weight: bold; font-size: 11px;")
        self.lbl_user_num = QLabel("L01")
        self.lbl_user_num.setStyleSheet("color: #94a3b8; font-size: 11px;")
        u_top.addWidget(self.lbl_user_badge)
        u_top.addStretch()
        u_top.addWidget(self.lbl_user_num)
        user_layout.addLayout(u_top)

        self.lbl_user_text = QLabel("Shall I compare thee to a summer's day?")
        self.lbl_user_text.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 13px;")
        self.lbl_user_text.setWordWrap(True)
        user_layout.addWidget(self.lbl_user_text)

        self.lbl_user_trans = QLabel("我能否将你比作一个夏日？")
        self.lbl_user_trans.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.lbl_user_trans.setWordWrap(True)
        user_layout.addWidget(self.lbl_user_trans)

        cards_layout.addWidget(self.card_user, stretch=1)

        # Card Right: AI Co-Star Turn
        self.card_ai = QFrame()
        self.card_ai.setProperty("class", "lineCardAI")
        ai_layout = QVBoxLayout(self.card_ai)
        ai_layout.setContentsMargins(8, 6, 8, 6)
        ai_layout.setSpacing(2)

        a_top = QHBoxLayout()
        self.lbl_ai_badge = QLabel("🤖 演员B (AI 接戏)")
        self.lbl_ai_badge.setStyleSheet("color: #fbbf24; font-weight: bold; font-size: 11px;")
        self.lbl_ai_num = QLabel("L02")
        self.lbl_ai_num.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.lbl_ai_emo = QLabel("[neutral]")
        self.lbl_ai_emo.setStyleSheet("color: #cbd5e1; font-size: 10px; background: #451a03; border-radius: 3px; padding: 1px 4px;")
        a_top.addWidget(self.lbl_ai_badge)
        a_top.addWidget(self.lbl_ai_emo)
        a_top.addStretch()
        a_top.addWidget(self.lbl_ai_num)
        ai_layout.addLayout(a_top)

        self.lbl_ai_text = QLabel("Thou art more lovely and more temperate:")
        self.lbl_ai_text.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 13px;")
        self.lbl_ai_text.setWordWrap(True)
        ai_layout.addWidget(self.lbl_ai_text)

        self.lbl_ai_trans = QLabel("你却更加可爱，更加温婉：")
        self.lbl_ai_trans.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.lbl_ai_trans.setWordWrap(True)
        ai_layout.addWidget(self.lbl_ai_trans)

        cards_layout.addWidget(self.card_ai, stretch=1)

        body_layout.addLayout(cards_layout)

        # ---------------- 3. Deck Action Controls ----------------
        actions_row = QHBoxLayout()
        actions_row.setSpacing(8)

        # Mic button
        self.btn_mic_rec = QPushButton("🎙️ 麦克风对戏 (Speak & Auto-Match)")
        self.btn_mic_rec.setProperty("class", "deckBtnMic")
        self.btn_mic_rec.setToolTip("对着麦克风念台词，模型自动识别你读的是哪一句，并立刻念下一句接戏")
        self.btn_mic_rec.clicked.connect(self._on_mic_rehearse)
        actions_row.addWidget(self.btn_mic_rec)

        # Advance button
        self.btn_advance = QPushButton("▶️ 我对上句，AI对下句 (Advance)")
        self.btn_advance.setProperty("class", "deckBtnPrimary")
        self.btn_advance.setToolTip("直接确认当前台词，触发 AI 朗诵下一句接戏")
        self.btn_advance.clicked.connect(self._on_advance_take)
        actions_row.addWidget(self.btn_advance)

        # Replay AI take button
        self.btn_replay = QPushButton("🔊 重听AI接句")
        self.btn_replay.setProperty("class", "deckBtnSec")
        self.btn_replay.clicked.connect(self._on_replay_ai)
        actions_row.addWidget(self.btn_replay)

        # Reset button
        self.btn_reset = QPushButton("⏮️ 从头开始")
        self.btn_reset.setProperty("class", "deckBtnSec")
        self.btn_reset.clicked.connect(self._on_reset)
        actions_row.addWidget(self.btn_reset)

        actions_row.addStretch()

        # Status text
        self.lbl_status = QLabel("🟢 提词器就绪：请朗诵台词，或点击【麦克风对戏】")
        self.lbl_status.setProperty("class", "statusText")
        actions_row.addWidget(self.lbl_status)

        body_layout.addLayout(actions_row)
        main_layout.addWidget(self.body_container)

    # ------------------------------------------------------------------ #
    #  Logic & Interactivity                                              #
    # ------------------------------------------------------------------ #

    def _refresh_script_list(self) -> None:
        self.combo_scripts.blockSignals(True)
        self.combo_scripts.clear()
        scripts = self.engine.list_available_scripts()
        current_idx = 0
        for i, s in enumerate(scripts):
            self.combo_scripts.addItem(f"{s['title']} ({s['line_count']}句)", s["id"])
            if self.engine.active_script and s["id"] == self.engine.active_script.script_id:
                current_idx = i
        self.combo_scripts.setCurrentIndex(current_idx)
        self.combo_scripts.blockSignals(False)

    def _on_script_selected(self, index: int) -> None:
        script_id = self.combo_scripts.currentData()
        if script_id:
            script = self.engine.load_script(script_id)
            self.expected_user_idx = 1
            self._update_display_cards(None, self.engine.get_line_by_index(1), self.engine.get_line_by_index(2))
            if self.engine.active_script:
                self.lbl_status.setText(f"📜 已切换剧本: {self.engine.active_script.title}")
                self.script_changed.emit(self.engine.active_script)

    def _update_display_cards(
        self,
        prev_line: ScriptLine | None,
        user_line: ScriptLine | None,
        ai_line: ScriptLine | None,
    ) -> None:
        if user_line:
            self.lbl_user_num.setText(f"L{user_line.index:02d}")
            self.lbl_user_badge.setText(f"👤 {user_line.speaker}")
            self.lbl_user_text.setText(user_line.text)
            self.lbl_user_trans.setText(user_line.translation or user_line.stage_note)
        else:
            self.lbl_user_num.setText("--")
            self.lbl_user_badge.setText("👤 已到篇末")
            self.lbl_user_text.setText("（全篇台词对戏已完成）")
            self.lbl_user_trans.setText("")

        if ai_line:
            self.lbl_ai_num.setText(f"L{ai_line.index:02d}")
            self.lbl_ai_badge.setText(f"🤖 {ai_line.speaker}")
            self.lbl_ai_emo.setText(f"[{ai_line.emotion}]")
            self.lbl_ai_text.setText(ai_line.text)
            self.lbl_ai_trans.setText(ai_line.translation or ai_line.stage_note)
        else:
            self.lbl_ai_num.setText("--")
            self.lbl_ai_badge.setText("🤖 演员B")
            self.lbl_ai_emo.setText("")
            self.lbl_ai_text.setText("（等待下一轮接戏）")
            self.lbl_ai_trans.setText("")

    def set_language(self, lang: str) -> None:
        self.current_lang = lang
        self.lbl_title.setText(t("deck_title", lang))
        self.lbl_sub.setText(t("deck_subtitle", lang))
        self.lbl_script.setText(t("deck_current_script", lang))
        self.btn_import_file.setText(t("btn_import_file", lang))
        self.btn_import_file.setToolTip(t("btn_import_file_tip", lang))
        self.btn_paste_script.setText(t("btn_paste_script", lang))
        self.btn_paste_script.setToolTip(t("btn_paste_script_tip", lang))
        self.btn_toggle_collapse.setText(t("btn_expand" if self.is_collapsed else "btn_collapse", lang))
        self.lbl_user_badge.setText(t("card_user_badge", lang))
        self.lbl_ai_badge.setText(t("card_ai_badge", lang))
        self.btn_mic_rec.setText(t("btn_mic_rehearse", lang))
        self.btn_mic_rec.setToolTip(t("btn_mic_rehearse_tip", lang))
        self.btn_advance.setText(t("btn_advance", lang))
        self.btn_advance.setToolTip(t("btn_advance_tip", lang))
        self.btn_replay.setText(t("btn_replay_ai", lang))
        self.btn_reset.setText(t("btn_reset_deck", lang))
        self.lbl_status.setText(t("deck_ready_status", lang))

    def _on_mic_rehearse(self) -> None:
        """Record speech, let model identify line, and deliver following line."""
        if self.is_recording or self.is_playing:
            return

        self.is_recording = True
        is_en = (self.current_lang == "en")
        self.lbl_status.setText("🎙️ Recording (4s)... Please recite your line" if is_en else "🎙️ 正在录音 (4秒)... 请朗读你的台词")

        def worker():
            try:
                if self.engine.asr is None:
                    from core.asr import FasterWhisperASR
                    self.engine.asr = FasterWhisperASR(root_dir=ROOT_DIR, model_name="small")
                    self.engine.asr.load()

                text = self.engine.asr.record_and_transcribe(seconds=4, language="auto")
                self.is_recording = False

                if not text:
                    self.status_updated.emit("⚠️ No clear speech detected, please try again" if is_en else "⚠️ 未检测到清晰语音，请重新朗诵")
                    return

                self.status_updated.emit(f"🎧 Recognized spoken line: \"{text}\"" if is_en else f"🎧 识别到你念的语音: \"{text}\"")

                # Core: Dynamic Model Line Identification
                res = self.engine.get_response_for_spoken_line(text, expected_index=self.expected_user_idx)

                user_line = res.get("user_line")
                ai_line = res.get("ai_line")
                conf = res.get("confidence", 0.0)

                matched_idx = res.get("user_index", self.expected_user_idx)
                if is_en:
                    msg = f"🎯 AI identified script line #{matched_idx} ({conf:.0%})"
                    if ai_line:
                        msg += f" ➔ AI delivering line #{ai_line.index}..."
                else:
                    msg = f"🎯 模型识别出你念的是第 {matched_idx} 句 ({conf:.0%})"
                    if ai_line:
                        msg += f" ➔ AI 正在接第 {ai_line.index} 句..."
                self.status_updated.emit(msg)

                # Emit turn update to UI thread
                self.turn_updated.emit(res)

                # Synthesize & play AI response line
                if ai_line:
                    self.is_playing = True
                    self.engine.synthesize_and_play_line(ai_line, play_audio=True)
                    self.is_playing = False
                    self.status_updated.emit("✅ 接戏完毕，等待你的下一句台词")

            except Exception as e:
                self.is_recording = False
                self.is_playing = False
                self.status_updated.emit(f"❌ 对戏出错: {e}")

        threading.Thread(target=worker, daemon=True).start()

    def _on_advance_take(self) -> None:
        """Manually advance to next turn."""
        if self.is_playing:
            return

        curr_user_line = self.engine.get_line_by_index(self.expected_user_idx)
        ai_line = self.engine.get_line_by_index(self.expected_user_idx + 1)

        if not ai_line:
            self.lbl_status.setText("🎉 全篇剧本对戏已完成！")
            return

        res = {
            "user_line": curr_user_line,
            "user_index": self.expected_user_idx,
            "ai_line": ai_line,
            "ai_index": ai_line.index,
            "confidence": 1.0,
        }
        self.turn_updated.emit(res)

        def worker():
            self.is_playing = True
            self.status_updated.emit(f"🔊 AI 正在接第 {ai_line.index} 句: \"{ai_line.text}\"")
            self.engine.synthesize_and_play_line(ai_line, play_audio=True)
            self.is_playing = False
            self.status_updated.emit("✅ 接戏完毕")

        threading.Thread(target=worker, daemon=True).start()

    def _on_replay_ai(self) -> None:
        ai_idx = self.expected_user_idx + 1
        ai_line = self.engine.get_line_by_index(ai_idx)
        if not ai_line:
            return

        def worker():
            self.is_playing = True
            self.status_updated.emit(f"🔊 重听 AI 接句: \"{ai_line.text}\"")
            self.engine.synthesize_and_play_line(ai_line, play_audio=True)
            self.is_playing = False
            self.status_updated.emit("✅ 播放完毕")

        threading.Thread(target=worker, daemon=True).start()

    def _on_reset(self) -> None:
        self.expected_user_idx = 1
        self._update_display_cards(None, self.engine.get_line_by_index(1), self.engine.get_line_by_index(2))
        self.lbl_status.setText("⏮️ 已重置至剧本第 1 句")

    def set_collapsed(self, collapsed: bool) -> None:
        self.is_collapsed = bool(collapsed)
        if hasattr(self, "body_container"):
            self.body_container.setVisible(not self.is_collapsed)
        if hasattr(self, "btn_toggle_collapse"):
            self.btn_toggle_collapse.setText("▶ 展开对戏提词器" if self.is_collapsed else "▼ 收起提词器")

    def _toggle_collapse(self) -> None:
        self.set_collapsed(not self.is_collapsed)

    def _on_turn_updated(self, res: dict) -> None:
        user_line = res.get("user_line")
        ai_line = res.get("ai_line")
        user_idx = res.get("user_index", 1)

        # Next user turn is expected after this AI line
        next_user_idx = (user_idx + 2) if ai_line else (user_idx + 1)
        self.expected_user_idx = next_user_idx

        next_user_line = self.engine.get_line_by_index(next_user_idx)
        next_ai_line = self.engine.get_line_by_index(next_user_idx + 1)

        self._update_display_cards(user_line, next_user_line, next_ai_line)

    def _on_status(self, text: str) -> None:
        self.lbl_status.setText(text)

    # ------------------------------------------------------------------ #
    #  Script Ingestion Dialogs                                           #
    # ------------------------------------------------------------------ #

    def _import_file(self) -> None:
        is_en = (self.current_lang == "en")
        title = "Select Script File" if is_en else "选择剧本文件"
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            title,
            str(ROOT_DIR),
            "Script Files (*.txt *.md *.docx *.json);;All Files (*.*)",
        )
        if not file_path:
            return

        try:
            script = self.engine.import_script_file(file_path)
            self._refresh_script_list()
            self._on_script_selected(0)
            if is_en:
                QMessageBox.information(
                    self,
                    "Script Ingestion Complete",
                    f"Successfully learned script:\n\n《{script.title}》\nParsed {len(script.lines)} dialogue lines. Ready for rehearsal!",
                )
            else:
                QMessageBox.information(
                    self,
                    "剧本导入成功",
                    f"成功导入并学习剧本：\n\n《{script.title}》\n共解析出 {len(script.lines)} 句台词。",
                )
        except Exception as e:
            err_title = "Import Failed" if is_en else "导入失败"
            err_msg = f"Failed to parse script file: {e}" if is_en else f"无法解析剧本文件：{e}"
            QMessageBox.critical(self, err_title, err_msg)

    def _paste_script(self) -> None:
        is_en = (self.current_lang == "en")
        dlg = QDialog(self)
        dlg.setWindowTitle("✍️ Paste New Script Text" if is_en else "✍️ 贴入新剧本 / 台词文本")
        dlg.resize(600, 450)
        dlg.setStyleSheet("background-color: #0f172a; color: #e2e8f0;")

        d_layout = QVBoxLayout(dlg)
        prompt_text = (
            "Paste your script text (supports 'Character: Line' or alternating lines):"
            if is_en
            else "请粘贴你的剧本台词文本（支持 '角色名: 台词' 或每行一句诗词/对白）："
        )
        lbl = QLabel(prompt_text)
        lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        d_layout.addWidget(lbl)

        txt_edit = QTextEdit()
        txt_edit.setStyleSheet("background-color: #1e293b; color: #f8fafc; border: 1px solid #334155; font-size: 13px;")
        txt_edit.setPlaceholderText(
            "Example:\nRomeo: Lady, by yonder blessed moon I vow,\nJuliet: O, swear not by the moon, the inconstant moon,\nRomeo: What shall I swear by?"
        )
        d_layout.addWidget(txt_edit)

        btn_row = QHBoxLayout()
        btn_row.addStretch()

        btn_ok = QPushButton("Confirm & Learn Script" if is_en else "确认导入并学习")
        btn_ok.setStyleSheet("background-color: #0284c7; color: white; padding: 6px 16px; border-radius: 4px; font-weight: bold;")
        btn_cancel = QPushButton("Cancel" if is_en else "取消")
        btn_cancel.setStyleSheet("background-color: #334155; color: #cbd5e1; padding: 6px 12px; border-radius: 4px;")

        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        d_layout.addLayout(btn_row)

        btn_cancel.clicked.connect(dlg.reject)

        def do_import():
            raw = txt_edit.toPlainText().strip()
            if not raw:
                return
            first_line = raw.split("\n")[0][:25].strip()
            script_title = f"Custom: {first_line}..."
            try:
                script = self.engine.import_script_text(raw, title=script_title)
                self._refresh_script_list()
                self._on_script_selected(0)
                dlg.accept()
                if is_en:
                    QMessageBox.information(
                        self,
                        "Script Learned",
                        f"Successfully learned new script:\n《{script.title}》\nContains {len(script.lines)} lines. Ready to rehearse!",
                    )
                else:
                    QMessageBox.information(
                        self,
                        "剧本学习完成",
                        f"已成功学习新剧本：\n《{script.title}》\n包含 {len(script.lines)} 句台词，现在可以开始对戏！",
                    )
            except Exception as e:
                err_title = "Error" if is_en else "错误"
                err_msg = f"Parsing error: {e}" if is_en else f"解析失败: {e}"
                QMessageBox.critical(self, err_title, err_msg)

        btn_ok.clicked.connect(do_import)
        dlg.exec()
