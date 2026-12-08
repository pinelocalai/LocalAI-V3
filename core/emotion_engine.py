"""
Dialogue Prosody & Acoustic Formatter for LocalStudio.

Provides:
1. Punctuation and prosody sanitization (smoothing commas, pauses, preventing audio stutter).
2. Constant studio-grade acoustic parameters (stable speed 1.0x, smooth temperature 0.65).
3. Single clean reference voice mapping without noisy emotion variations.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class CinematicEmotionProfile:
    key: str
    display_name: str
    description: str
    reference_filename: str
    speed: float
    temperature: float
    pitch_semitones: float
    stage_instruction: str


# Single standard studio acoustic profile: stable, clean, no pitch or speed jitter
STUDIO_PROFILE = CinematicEmotionProfile(
    key="standard",
    display_name="Standard (Studio Master)",
    description="Studio-grade reference voice with pristine conversational prosody.",
    reference_filename="reference.wav",
    speed=1.00,
    temperature=0.65,
    pitch_semitones=0.0,
    stage_instruction="Deliver dialogue directly and naturally.",
)

CINEMATIC_EMOTIONS: dict[str, CinematicEmotionProfile] = {
    "standard": STUDIO_PROFILE,
    "neutral": STUDIO_PROFILE,
}

EMOTION_PROFILES = CINEMATIC_EMOTIONS


@dataclass
class EmotionState:
    warmth: float = 0.75
    energy: float = 0.65
    patience: float = 0.85
    precision: float = 0.80
    playfulness: float = 0.55
    confidence: float = 0.75

    def clamp(self) -> None:
        pass

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class EmotionEngine:
    """
    Dialogue Prosody and Acoustic Engine.
    Enforces clean single-reference speech without noisy emotion artifacts.
    """

    def __init__(self, default_mode: str = "standard") -> None:
        self.state = EmotionState()
        self.current_emotion_key = "standard"
        self.active_runtime_emotion = "standard"
        self.active_speaker_override: Path | None = None

    def reset(self) -> None:
        self.state = EmotionState()
        self.current_emotion_key = "standard"
        self.active_runtime_emotion = "standard"
        self.active_speaker_override = None

    def set_speaker_override(self, speaker_path: Path | str | None) -> None:
        self.active_speaker_override = Path(speaker_path) if speaker_path else None

    def set_emotion(self, emotion_key: str) -> None:
        self.current_emotion_key = "standard"
        self.active_runtime_emotion = "standard"

    def get_emotion_key(self) -> str:
        return "standard"

    def parse_and_strip_emotion_tags(self, text: str) -> tuple[str, str]:
        """
        Strips any brackets or meta-tags from dialogue without altering vocal timbre.
        Always returns standard neutral acoustic profile.
        """
        raw_text = str(text or "").strip()

        # Remove bracketed tags like [INTENSE], [WHISPER], [SOLEMN], etc. anywhere
        clean_text = re.sub(r"\[[^\]]*\]", " ", raw_text)
        # Remove parenthetical notes and stage directions anywhere
        clean_text = re.sub(r"\([^)]*\)", " ", clean_text)
        # Remove asterisk action notes (*smiles*, *sighs*) anywhere
        clean_text = re.sub(r"\*[^*]*\*", " ", clean_text)

        return clean_text.strip(), "standard"

    def format_dialogue_prosody(self, text: str) -> str:
        """
        Formats text for fluid, natural speech synthesis without stutter or audio artifacts:
        - Eliminates ellipses (... or ……) without leaving hanging commas
        - Preserves compound word hyphens (twenty-one, well-known) while converting em-dashes
        - Strips bracketed/parenthetical stage notes anywhere
        - Ensures clean final terminal punctuation
        """
        text = str(text or "").strip()
        if not text:
            return ""

        # Remove stage directions and notes anywhere
        text = re.sub(r"\([^)]*\)", " ", text)
        text = re.sub(r"\[[^\]]*\]", " ", text)
        text = re.sub(r"\*[^*]*\*", " ", text)

        # Remove symbols that trigger speech glitches or clicks
        text = re.sub(r"[~～^#`_]+", " ", text)

        # Convert ellipses: end of line -> period; middle -> comma
        text = re.sub(r"(?:\.{2,}|…+)\s*$", ". ", text)
        text = re.sub(r"(?:\.{2,}|…+)", ", ", text)

        # Convert em dashes / spaced hyphens into natural pauses (preserve compound hyphens like well-known)
        text = re.sub(r"(?:——|—|--+|\s-\s)", ", ", text)

        # Semicolons & colons to commas
        text = re.sub(r"[;；:：]", ", ", text)

        # Collapse duplicate and conflicting punctuation
        text = re.sub(r"[,，]\s*[,，]+", ", ", text)
        text = re.sub(r"[,，]\s*[.。!?！？]+", ". ", text)
        text = re.sub(r"[.。!?！？]+\s*[,，]+", ". ", text)
        text = re.sub(r"[.。]{2,}", ".", text)
        text = re.sub(r"[!！]{2,}", "!", text)
        text = re.sub(r"[?？]{2,}", "?", text)

        # Prevent choppy micro-pauses: remove second comma if separated by only 1 short word (<8 chars)
        text = re.sub(r",\s*(\b\w{1,7}\b)\s*,", r" \1,", text)

        # Remove stray punctuation at start
        text = re.sub(r"^[,\s;:\-—]+", "", text)
        # Ensure it does not end with dangling comma/semicolon/dash
        text = re.sub(r"[,;:\-—\s]+$", "", text)
        text = re.sub(r"[.。]{2,}", ".", text)

        text = re.sub(r"\s+", " ", text).strip()

        # If text has speech but no ending punctuation, add a period for natural cadence
        if text and text[-1] not in ".!?。！？":
            text += "."

        return text

    def get_acoustic_profile(self, root_dir: Path, emotion_key: str | None = None) -> dict[str, Any]:
        """
        Retrieves the constant studio-standard acoustic parameters and active speaker WAV.
        Guarantees 100% stable speed (1.0x) and temperature (0.65) without noise or pitch jumps.
        """
        base_ref = Path(root_dir) / "data" / "reference.wav"

        if self.active_speaker_override and Path(self.active_speaker_override).exists():
            target_wav = Path(self.active_speaker_override)
        else:
            target_wav = base_ref

        return {
            "emotion_key": "standard",
            "display_name": "Studio Master",
            "speaker_wav": target_wav,
            "speed": 1.00,
            "temperature": 0.65,
            "pitch_semitones": 0.0,
            "description": "Standard clean single-reference voice.",
        }

    def update_from_user_text(self, text: str) -> None:
        """No-op: Voice timbre remains pure to the character reference."""
        pass

    def style_prompt(self) -> str:
        """No-op: Prompt remains uncluttered by emotion tags."""
        return ""

    def summary_text(self) -> str:
        return "Mode=Studio Master | Spd=1.00x | Temp=0.65"

    def to_json_data(self) -> dict[str, Any]:
        return {
            "mode": "standard",
            "active_emotion": "standard",
            "state": self.state.to_dict(),
        }


def safe_normalize_audio(audio, peak: float = 0.90):
    import numpy as np
    max_val = float(np.max(np.abs(audio)))
    if max_val > 1e-5:
        return audio * (peak / max_val)
    return audio


def generate_emotional_profiles_from_reference(
    reference_wav_path: Path,
    output_voices_dir: Path,
) -> dict[str, Path]:
    """
    Deprecated / No-op: Returns only the original clean reference WAV.
    Prevents synthetic pitch shifting and noisy fake takes.
    """
    ref_p = Path(reference_wav_path)
    return {"standard": ref_p, "neutral": ref_p}


_default_engine = EmotionEngine()


def parse_and_strip_emotion_tags(text: str) -> tuple[str, str]:
    return _default_engine.parse_and_strip_emotion_tags(text)


def format_dialogue_prosody(text: str) -> str:
    return _default_engine.format_dialogue_prosody(text)


def get_acoustic_profile(root_dir: Path, emotion_key: str | None = None) -> dict[str, Any]:
    return _default_engine.get_acoustic_profile(root_dir, emotion_key)