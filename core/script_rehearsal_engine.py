"""
Universal Script & Screenplay Rehearsal Engine for LocalStudio.

Provides:
1. Universal Script Representation: Supports any screenplay, theatrical script, or poem.
2. Dynamic AI Line Identification:
   - Evaluates what line the user spoke (whether line 1, line 2, line N, or out-of-order).
   - Automatically determines the following line in the script and delivers it.
3. Universal Script Import & Learning:
   - Ingests custom scripts (.txt, .md, .json, .csv, raw text).
   - Automatically extracts dialogue lines, speakers, emotional tones, and stage directions.
4. Voice Synthesis & Prosody Routing:
   - Integrates with XTTS-v2 for expressive voice-cloned delivery.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass
class ScriptLine:
    index: int                  # 1-indexed
    speaker: str                # e.g., "Actor A", "Romeo", "AI", "User"
    text: str                   # Dialogue line
    translation: str = ""       # Optional translation / paraphrase
    emotion: str = "neutral"    # whisper, intense, sorrow, authoritative, neutral
    stage_note: str = ""        # Director instruction
    speed: float = 1.00
    temperature: float = 0.70


@dataclass
class RehearsalScript:
    script_id: str
    title: str
    description: str
    characters: list[str] = field(default_factory=list)
    lines: list[ScriptLine] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "script_id": self.script_id,
            "title": self.title,
            "description": self.description,
            "characters": self.characters,
            "lines": [asdict(l) for l in self.lines],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RehearsalScript":
        lines = [
            ScriptLine(
                index=int(item.get("index", idx + 1)),
                speaker=str(item.get("speaker", "Character")),
                text=str(item.get("text", "")).strip(),
                translation=str(item.get("translation", "")).strip(),
                emotion=str(item.get("emotion", "neutral")),
                stage_note=str(item.get("stage_note", "")),
                speed=float(item.get("speed", 1.0)),
                temperature=float(item.get("temperature", 0.70)),
            )
            for idx, item in enumerate(data.get("lines", []))
        ]
        return cls(
            script_id=str(data.get("script_id", "custom_script")),
            title=str(data.get("title", "Untitled Script")),
            description=str(data.get("description", "")),
            characters=list(data.get("characters", [])),
            lines=lines,
        )


class UniversalScriptEngine:
    """
    Manages loading, parsing, fuzzy matching, and automated line-by-line response
    for any script or screenplay.
    """

    def __init__(
        self,
        root_dir: Path,
        xtts=None,
        asr=None,
        llm=None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.xtts = xtts
        self.asr = asr
        self.llm = llm
        self.on_status = on_status

        self.scripts_dir = self.root_dir / "data" / "scripts"
        self.scripts_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = self.root_dir / "output" / "rehearsals"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.active_script: Optional[RehearsalScript] = None
        self._ensure_default_presets()
        if (self.scripts_dir / "peaky_blinders_billy_kimber_1919.json").exists():
            self.load_script("peaky_blinders_billy_kimber_1919")
        elif (self.scripts_dir / "peaky_blinders_birmingham_1919.json").exists():
            self.load_script("peaky_blinders_birmingham_1919")
        else:
            self.load_script("shakespeare_sonnet_18")

    def emit_status(self, msg: str) -> None:
        if self.on_status:
            try:
                self.on_status(msg)
            except Exception:
                pass
        try:
            print(f"[ScriptEngine] {msg}")
        except UnicodeEncodeError:
            safe = msg.encode("ascii", "replace").decode("ascii")
            print(f"[ScriptEngine] {safe}")

    # ------------------------------------------------------------------ #
    #  Preset & Storage Management                                        #
    # ------------------------------------------------------------------ #

    def _ensure_default_presets(self) -> None:
        """Seed default high-quality scripts if not present."""
        sonnet_path = self.scripts_dir / "shakespeare_sonnet_18.json"
        if not sonnet_path.exists():
            from core.sonnet_rehearsal import SONNET_18_LINES
            lines = [
                ScriptLine(
                    index=l.index,
                    speaker="Actor A (You)" if l.index % 2 == 1 else "Actor B (AI Co-Star)",
                    text=l.text,
                    translation=l.chinese,
                    emotion=l.emotion,
                    stage_note=l.stage_note,
                    speed=l.speed,
                    temperature=l.temperature,
                )
                for l in SONNET_18_LINES
            ]
            sonnet_script = RehearsalScript(
                script_id="shakespeare_sonnet_18",
                title="Shakespeare Sonnet 18 (Shall I compare thee...)",
                description="The ultimate romantic sonnet: alternating rehearsal duet across 14 lines.",
                characters=["Actor A (You)", "Actor B (AI Co-Star)"],
                lines=lines,
            )
            sonnet_path.write_text(json.dumps(sonnet_script.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

        # Preset 2: Romeo and Juliet Balcony Scene Take
        romeo_path = self.scripts_dir / "romeo_and_juliet_act2_scene2.json"
        if not romeo_path.exists():
            romeo_script = RehearsalScript(
                script_id="romeo_and_juliet_act2_scene2",
                title="Romeo & Juliet (Act II, Scene 2: Balcony Scene)",
                description="Classic dramatic scene rehearsal between Romeo and Juliet.",
                characters=["Romeo (Actor A)", "Juliet (AI Co-Star)"],
                lines=[
                    ScriptLine(1, "Romeo (Actor A)", "Lady, by yonder blessed moon I vow,", "夫人，我凭着那顶上的皎洁明月起誓，", "whisper", "Tender and reverent.", 0.92, 0.65),
                    ScriptLine(2, "Juliet (AI Co-Star)", "O, swear not by the moon, the inconstant moon,", "啊，不要指着月亮起誓，那变化无常的月亮，", "intense", "Urgent, cautionary yet deeply romantic.", 1.02, 0.75),
                    ScriptLine(3, "Romeo (Actor A)", "What shall I swear by?", "那我凭什么起誓呢？", "neutral", "Pleading, earnest inquiry.", 0.98, 0.68),
                    ScriptLine(4, "Juliet (AI Co-Star)", "Do not swear at all; or, if thou wilt, swear by thy gracious self.", "什么都不要指着起誓；或者，凭着你那优美的自身起誓。", "authoritative", "Decisive yet deeply affectionate.", 0.95, 0.60),
                    ScriptLine(5, "Romeo (Actor A)", "If my heart's dear love—", "要是我的心上那亲爱的爱人——", "sorrow", "Passionate hesitation.", 0.90, 0.70),
                    ScriptLine(6, "Juliet (AI Co-Star)", "Well, do not swear. Although I joy in thee, I have no joy of this contract to-night.", "好吧，不要起誓。虽然因你而欣喜，我今晚却不觉这约誓带来欢欣。", "sorrow", "Melancholy prescience of danger.", 0.88, 0.72),
                ],
            )
            romeo_path.write_text(json.dumps(romeo_script.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    def list_available_scripts(self) -> list[dict[str, str]]:
        """List all available scripts in data/scripts/."""
        scripts = []
        for file in sorted(self.scripts_dir.glob("*.json")):
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
                scripts.append({
                    "id": file.stem,
                    "title": data.get("title", file.stem),
                    "description": data.get("description", ""),
                    "line_count": str(len(data.get("lines", []))),
                })
            except Exception:
                pass
        return scripts

    def load_script(self, script_id: str) -> Optional[RehearsalScript]:
        target = self.scripts_dir / f"{script_id}.json"
        if not target.exists():
            target = self.scripts_dir / script_id
        if not target.exists():
            # Fallback to first available
            files = list(self.scripts_dir.glob("*.json"))
            if files:
                target = files[0]
            else:
                return None

        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            self.active_script = RehearsalScript.from_dict(data)
            self.emit_status(f"Loaded script: {self.active_script.title} ({len(self.active_script.lines)} lines)")
            return self.active_script
        except Exception as e:
            self.emit_status(f"Failed to load script {script_id}: {e}")
            return None

    # ------------------------------------------------------------------ #
    #  Universal Script Ingestion / Learning                             #
    # ------------------------------------------------------------------ #

    def import_script_text(
        self,
        raw_text: str,
        title: str = "Imported Script",
        description: str = "Imported by user",
    ) -> RehearsalScript:
        """
        Parses raw screenplay text or dialogue lines into a structured RehearsalScript.
        Supports:
          - Character headers: 'ROMEO: ...' or 'ACTOR: ...'
          - Numbered lines: '1. Shall I compare...'
          - Plain alternating paragraph dialogue.
        """
        raw_text = raw_text.strip()
        lines: list[ScriptLine] = []

        # Split into blocks/lines
        raw_chunks = [c.strip() for c in re.split(r"\n+", raw_text) if c.strip()]

        characters_seen = set()
        named_characters = set()
        chunks_to_process = [c for c in raw_chunks if not c.startswith(("#", "//", "/*"))]

        current_idx = 1
        for chunk in chunks_to_process:
            speaker = f"Character {(current_idx % 2) + 1}"
            dialogue = chunk
            stage_note = ""
            emotion = "neutral"

            # Check if formatted as "CHARACTER: Dialogue"
            colon_match = re.match(r"^([A-Za-z0-9_\s\(\)\u4e00-\u9fa5\u00b7\u2022\-]+?)[:：]\s*(.+)$", chunk)
            if colon_match:
                cand_speaker = colon_match.group(1).strip()
                # If speaker name looks reasonable (not an entire sentence)
                if len(cand_speaker) <= 30:
                    speaker = cand_speaker
                    dialogue = colon_match.group(2).strip()
                    named_characters.add(speaker)

            # Check if prefixed by number: "1. Dialogue" or "1) Dialogue"
            num_match = re.match(r"^\d+[\.\)\]\s]\s*(.+)$", dialogue)
            if num_match:
                dialogue = num_match.group(1).strip()

            # Check inline emotion tag: "[whisper] Dialogue"
            emo_match = re.match(r"^\[([a-zA-Z]+)\]\s*(.+)$", dialogue)
            if emo_match:
                cand_emo = emo_match.group(1).lower()
                if cand_emo in {"whisper", "intense", "sorrow", "authoritative", "neutral"}:
                    emotion = cand_emo
                    dialogue = emo_match.group(2).strip()

            # Auto-assign contrastive emotion if neutral
            if emotion == "neutral":
                if any(w in dialogue.lower() for w in ["love", "tender", "sweet", "whisper", "soft", "温柔", "爱"]):
                    emotion = "whisper"
                elif any(w in dialogue.lower() for w in ["death", "sorrow", "sad", "tear", "grief", "悲", "哭", "死"]):
                    emotion = "sorrow"
                elif any(w in dialogue.lower() for w in ["rage", "fury", "fight", "shout", "never", "吼", "怒"]):
                    emotion = "intense"
                elif any(w in dialogue.lower() for w in ["command", "decree", "rule", "order", "王", "命令"]):
                    emotion = "authoritative"

            characters_seen.add(speaker)
            lines.append(
                ScriptLine(
                    index=current_idx,
                    speaker=speaker,
                    text=dialogue,
                    translation="",
                    emotion=emotion,
                    stage_note=stage_note or f"Deliver with {emotion} inflection.",
                    speed=0.92 if emotion == "whisper" else (1.05 if emotion == "intense" else 1.0),
                    temperature=0.60 if emotion == "whisper" else (0.80 if emotion == "intense" else 0.70),
                )
            )
            current_idx += 1

        final_chars = sorted(named_characters) if named_characters else sorted(characters_seen)
        clean_id = re.sub(r"[^a-zA-Z0-9_]", "_", title.lower()).strip("_") or f"script_{int(time.time())}"
        new_script = RehearsalScript(
            script_id=clean_id,
            title=title,
            description=description,
            characters=final_chars,
            lines=lines,
        )

        # Save to data/scripts/
        dest = self.scripts_dir / f"{clean_id}.json"
        dest.write_text(json.dumps(new_script.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        self.active_script = new_script
        self.emit_status(f"Imported and learned script: '{title}' with {len(lines)} lines.")
        return new_script

    def import_script_file(self, file_path: Path | str) -> RehearsalScript:
        """Import script from text, markdown, docx or json file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Script file not found: {path}")

        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            script = RehearsalScript.from_dict(data)
            dest = self.scripts_dir / f"{script.script_id}.json"
            dest.write_text(json.dumps(script.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
            self.active_script = script
            return script

        elif path.suffix.lower() in {".txt", ".md"}:
            content = path.read_text(encoding="utf-8", errors="ignore")
            return self.import_script_text(content, title=path.stem, description=f"Imported from {path.name}")

        elif path.suffix.lower() == ".docx":
            import docx
            doc = docx.Document(str(path))
            full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            return self.import_script_text(full_text, title=path.stem, description=f"Imported from {path.name}")

        elif path.suffix.lower() == ".pdf":
            try:
                from core.office_tools import PDFTool
                pdf_info = PDFTool(root_dir=self.root_dir).inspect(str(path))
                full_text = pdf_info.get("text_preview", "")
                return self.import_script_text(full_text, title=path.stem, description=f"Imported from {path.name}")
            except Exception as e:
                raise ValueError(f"Could not parse PDF script: {e}")

        else:
            raise ValueError(f"Unsupported script file format: {path.suffix}")

    # ------------------------------------------------------------------ #
    #  Dynamic Model-Driven Line Identification & Call-and-Response      #
    # ------------------------------------------------------------------ #

    def identify_spoken_line(self, user_speech: str) -> tuple[Optional[ScriptLine], float]:
        """
        Dynamically analyzes what line the user spoke in the active script.
        Whichever line the user recited (line 1, line 2, line 7, etc.),
        returns the matching ScriptLine and a confidence score (0.0 to 1.0).
        """
        if not self.active_script or not self.active_script.lines:
            return None, 0.0

        user_clean = re.sub(r"[^a-zA-Z0-9\s\u4e00-\u9fa5]", "", user_speech.lower()).strip()
        if not user_clean:
            return None, 0.0

        user_words = set(user_clean.split())

        best_line: Optional[ScriptLine] = None
        best_score = 0.0

        for line in self.active_script.lines:
            target_clean = re.sub(r"[^a-zA-Z0-9\s\u4e00-\u9fa5]", "", line.text.lower()).strip()
            if not target_clean:
                continue

            # 1. Fuzzy character ratio
            char_ratio = difflib.SequenceMatcher(None, user_clean, target_clean).ratio()

            # 2. Token overlap ratio
            target_words = set(target_clean.split())
            token_ratio = len(user_words & target_words) / max(1, len(target_words)) if target_words else 0.0

            # 3. Substring containment boost
            sub_score = 0.0
            if user_clean in target_clean or target_clean in user_clean:
                sub_score = 0.85

            score = max(char_ratio, token_ratio, sub_score)

            # Weight by word count match
            if score > best_score:
                best_score = score
                best_line = line

        return best_line, best_score

    def get_response_for_spoken_line(
        self,
        user_speech: str,
        expected_index: int = 1,
    ) -> dict[str, Any]:
        """
        Core Rehearsal Router:
        1. Identifies which line the user recited.
        2. If user said line K, the AI determines the next line is K + 1.
        3. If matching is ambiguous or empty, defaults to expected_index -> expected_index + 1.
        4. Returns the full matched turn and AI response payload.
        """
        if not self.active_script or not self.active_script.lines:
            return {"error": "No active script loaded."}

        matched_line, score = self.identify_spoken_line(user_speech)

        if matched_line and score >= 0.35:
            user_idx = matched_line.index
            self.emit_status(f"🎯 Model identified user recited Line {user_idx}: '{matched_line.text}' (confidence: {score:.0%})")
        else:
            # Fallback to current expected line
            user_idx = expected_index
            matched_line = self.get_line_by_index(user_idx)
            self.emit_status(f"ℹ️ Speech fuzzy match low ({score:.0%}). Proceeding with current sequence Line {user_idx}.")

        # AI responds with the NEXT line!
        ai_idx = user_idx + 1
        ai_line = self.get_line_by_index(ai_idx)

        is_finished = (ai_line is None)

        return {
            "user_line": matched_line,
            "user_index": user_idx,
            "confidence": score,
            "ai_line": ai_line,
            "ai_index": ai_idx if ai_line else None,
            "is_finished": is_finished,
            "script_title": self.active_script.title,
            "total_lines": len(self.active_script.lines),
        }

    def get_line_by_index(self, index: int) -> Optional[ScriptLine]:
        if not self.active_script:
            return None
        for line in self.active_script.lines:
            if line.index == index:
                return line
        return None

    # ------------------------------------------------------------------ #
    #  Voice Synthesis & Playback                                         #
    # ------------------------------------------------------------------ #

    def synthesize_and_play_line(
        self,
        line: ScriptLine,
        speaker_wav: Path | str | None = None,
        play_audio: bool = True,
    ) -> Path:
        """Synthesize the AI co-star line and play aloud with cloned voice."""
        out_path = self.output_dir / f"{self.active_script.script_id}_line_{line.index:03d}.wav"

        # Check existing cached audio for instant response
        if out_path.exists() and out_path.stat().st_size > 4000:
            self.emit_status(f"⚡ Instant playback from cache: {out_path.name}")
            if play_audio:
                self._play_wav(out_path)
            return out_path

        if self.xtts is None:
            from core.xtts_fast import XTTSFast
            self.xtts = XTTSFast(root_dir=self.root_dir)
            self.xtts.load()

        if self.xtts.tts is None:
            self.xtts.load()

        ref_wav = speaker_wav or (self.root_dir / "data" / "reference.wav")
        if not Path(ref_wav).exists():
            ref_wav = self.root_dir / "data" / "reference.wav"

        self.emit_status(f"🎙️ Synthesizing AI Line {line.index}: {line.text}")
        temp = getattr(line, "temperature", 0.65)
        if temp <= 0 or temp > 1.2:
            temp = 0.65

        out_p, synth_time, audio_sec, rtf = self.xtts.synthesize_to_file(
            text=line.text,
            output_path=out_path,
            play_audio=play_audio,
            speaker_wav=ref_wav,
            speed=1.00,
            temperature=temp,
        )
        return out_p

    def _play_wav(self, path: Path) -> None:
        try:
            from core.audio_utils import play_clean_audio
            play_clean_audio(path, blocking=True)
        except Exception as e:
            self.emit_status(f"Playback error: {e}")
