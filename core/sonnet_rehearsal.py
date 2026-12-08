"""
Shakespeare Sonnet 18 Call-and-Response Real-Time Dubbing & Rehearsal Engine.

Provides:
1. Sonnet 18 dataset with full 14 lines, emotional profiles, and Chinese translations.
2. Intelligent fuzzy matching: match user's spoken or typed line to the poem.
3. Dual-role alternating rehearsal:
   - User says odd lines (1, 3, 5, 7, 9, 11, 13), AI speaks even lines (2, 4, 6, 8, 10, 12, 14),
   - or vice versa.
4. Voice cloning via XTTS-v2 with emotional prosody.
5. Pre-caching and real-time streaming synthesis support.
"""
from __future__ import annotations

import difflib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass
class SonnetLine:
    index: int                  # 1 to 14
    text: str                   # English original
    chinese: str                # Chinese translation
    emotion: str                # whisper, intense, sorrow, authoritative, neutral
    speed: float                # Speech speed
    temperature: float          # Pitch variation
    stage_note: str             # Dramatic direction


SONNET_18_LINES: list[SonnetLine] = [
    SonnetLine(
        index=1,
        text="Shall I compare thee to a summer's day?",
        chinese="我能否将你比作一个夏日？",
        emotion="whisper",
        speed=0.92,
        temperature=0.60,
        stage_note="Gentle, poetic inquiry with soft vocal attack.",
    ),
    SonnetLine(
        index=2,
        text="Thou art more lovely and more temperate:",
        chinese="你却更加可爱，更加温婉：",
        emotion="neutral",
        speed=0.96,
        temperature=0.68,
        stage_note="Warm, admiring, deliberate and affectionate.",
    ),
    SonnetLine(
        index=3,
        text="Rough winds do shake the darling buds of May,",
        chinese="狂风撕扯着五月娇嫩的蓓蕾，",
        emotion="intense",
        speed=1.04,
        temperature=0.80,
        stage_note="Vivid conflict, punchy rhythm on 'Rough winds'.",
    ),
    SonnetLine(
        index=4,
        text="And summer's lease hath all too short a date:",
        chinese="而夏日的租约又未免太过短暂：",
        emotion="sorrow",
        speed=0.88,
        temperature=0.70,
        stage_note="Melancholic sigh, acknowledging the transience of beauty.",
    ),
    SonnetLine(
        index=5,
        text="Sometime too hot the eye of heaven shines,",
        chinese="有时候苍天的明眸照得太炽烈，",
        emotion="authoritative",
        speed=0.98,
        temperature=0.62,
        stage_note="Grand, elevated presence on 'eye of heaven'.",
    ),
    SonnetLine(
        index=6,
        text="And often is his gold complexion dimm'd;",
        chinese="而金黄的面容又常常蒙上阴霾；",
        emotion="sorrow",
        speed=0.90,
        temperature=0.72,
        stage_note="Softening tone, trailing off on 'dimm'd'.",
    ),
    SonnetLine(
        index=7,
        text="And every fair from fair sometime declines,",
        chinese="世间一切华美终将褪色凋零，",
        emotion="sorrow",
        speed=0.88,
        temperature=0.75,
        stage_note="Philosophical sadness, deliberate cadence.",
    ),
    SonnetLine(
        index=8,
        text="By chance or nature's changing course untrimm'd;",
        chinese="或遭逢不测，或任自然之变剥蚀；",
        emotion="neutral",
        speed=0.95,
        temperature=0.65,
        stage_note="Steady, rhythmic and reflective.",
    ),
    SonnetLine(
        index=9,
        text="But thy eternal summer shall not fade",
        chinese="但你永恒的夏日将永不消逝，",
        emotion="intense",
        speed=1.02,
        temperature=0.78,
        stage_note="Dramatic turn! Resounding conviction on 'But thy eternal summer'.",
    ),
    SonnetLine(
        index=10,
        text="Nor lose possession of that fair thou ow'st;",
        chinese="也绝不丧失你所拥有的娇美；",
        emotion="authoritative",
        speed=0.95,
        temperature=0.62,
        stage_note="Firm, proud declaration of ownership.",
    ),
    SonnetLine(
        index=11,
        text="Nor shall death brag thou wand'rest in his shade,",
        chinese="死神亦不敢夸口你流连于其幽影之下，",
        emotion="intense",
        speed=1.05,
        temperature=0.82,
        stage_note="Defiant challenge against mortality.",
    ),
    SonnetLine(
        index=12,
        text="When in eternal lines to time thou grow'st:",
        chinese="当你在永恒的诗行中与时间一同滋长：",
        emotion="whisper",
        speed=0.90,
        temperature=0.58,
        stage_note="Reverent, intimate, immortal tone.",
    ),
    SonnetLine(
        index=13,
        text="So long as men can breathe or eyes can see,",
        chinese="只要人类尚能呼吸，双眼尚能凝视，",
        emotion="authoritative",
        speed=0.96,
        temperature=0.64,
        stage_note="Sweeping monumental opening of the closing couplet.",
    ),
    SonnetLine(
        index=14,
        text="So long lives this and this gives life to thee.",
        chinese="这诗篇就将永存，并赋予你永恒的生命。",
        emotion="whisper",
        speed=0.90,
        temperature=0.55,
        stage_note="Tender, eternal, conclusive vow.",
    ),
]


class SonnetRehearsalEngine:
    """
    Manages the Shakespeare Sonnet 18 interactive call-and-response session.
    """

    def __init__(
        self,
        root_dir: Path,
        xtts=None,
        asr=None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.xtts = xtts
        self.asr = asr
        self.on_status = on_status

        self.lines = SONNET_18_LINES
        self.output_dir = self.root_dir / "output" / "sonnet18"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.current_step = 1  # 1 to 14

    def emit_status(self, msg: str) -> None:
        if self.on_status:
            try:
                self.on_status(msg)
            except Exception:
                pass
        print(f"[Sonnet18] {msg}")

    def get_line(self, index: int) -> SonnetLine | None:
        if 1 <= index <= len(self.lines):
            return self.lines[index - 1]
        return None

    def match_user_input(self, user_text: str) -> tuple[SonnetLine | None, float]:
        """
        Fuzzy match user spoken/typed text against the 14 lines of Sonnet 18.
        Returns the closest matching SonnetLine and similarity score (0.0 - 1.0).
        """
        clean_input = re.sub(r"[^a-zA-Z0-9\s]", "", user_text.lower()).strip()
        if not clean_input:
            return None, 0.0

        best_line: SonnetLine | None = None
        best_score = 0.0

        for line in self.lines:
            clean_target = re.sub(r"[^a-zA-Z0-9\s]", "", line.text.lower()).strip()
            score = difflib.SequenceMatcher(None, clean_input, clean_target).ratio()

            # Also check substring / keyword match
            input_words = set(clean_input.split())
            target_words = set(clean_target.split())
            if target_words:
                overlap = len(input_words & target_words) / len(target_words)
                score = max(score, overlap)

            if score > best_score:
                best_score = score
                best_line = line

        return best_line, best_score

    def get_next_line(self, current_index: int) -> SonnetLine | None:
        next_idx = current_index + 1
        return self.get_line(next_idx)

    def synthesize_line(
        self,
        line: SonnetLine,
        play_audio: bool = True,
        speaker_wav: Path | str | None = None,
        force_regenerate: bool = False,
    ) -> Path:
        """
        Synthesize the target Sonnet line with XTTS-v2 and emotional prosody.
        Uses audio caching in output/sonnet18/ for instant response.
        """
        out_path = self.output_dir / f"line_{line.index:02d}_{line.emotion}.wav"

        # If already cached and not forced, optionally play cached
        if out_path.exists() and not force_regenerate and out_path.stat().st_size > 4000:
            self.emit_status(f"Using cached audio for Line {line.index}: {out_path.name}")
            if play_audio:
                self._play_wav(out_path)
            return out_path

        if self.xtts is None:
            from core.xtts_fast import XTTSFast
            self.xtts = XTTSFast(root_dir=self.root_dir)
            self.xtts.load()

        if self.xtts.tts is None:
            self.xtts.load()

        # Find emotional profile reference voice if available
        ref_wav = speaker_wav or (self.root_dir / "data" / "voices" / f"reference_{line.emotion}.wav")
        if not Path(ref_wav).exists():
            ref_wav = self.root_dir / "data" / "reference.wav"

        self.emit_status(f"Synthesizing Line {line.index} [{line.emotion}]: {line.text}")
        out_p, synth_time, audio_sec, rtf = self.xtts.synthesize_to_file(
            text=line.text,
            output_path=out_path,
            play_audio=play_audio,
            speaker_wav=ref_wav,
            speed=line.speed,
            temperature=line.temperature,
        )
        return out_p

    def pre_synthesize_all_ai_lines(
        self,
        ai_lines_indices: list[int],
        speaker_wav: Path | str | None = None,
    ) -> dict[int, Path]:
        """
        Pre-cache all AI response lines so live rehearsal has zero synthesis latency.
        """
        results = {}
        for idx in ai_lines_indices:
            line = self.get_line(idx)
            if line:
                wav_path = self.synthesize_line(
                    line=line,
                    play_audio=False,
                    speaker_wav=speaker_wav,
                    force_regenerate=False,
                )
                results[idx] = wav_path
        return results

    def _play_wav(self, path: Path) -> None:
        try:
            from core.audio_utils import play_clean_audio
            play_clean_audio(path, blocking=True)
        except Exception as e:
            self.emit_status(f"Playback error: {e}")
