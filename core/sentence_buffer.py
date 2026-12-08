from __future__ import annotations

import re


COMMON_ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "capt.", "lt.", "col.",
    "gen.", "sgt.", "st.", "no.", "vs.", "e.g.", "i.e.", "etc.",
    "vol.", "dept.", "est.", "inc.", "ltd.", "co.", "jr.", "sr."
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_SPEECH_RE = re.compile(r"[\w\u4e00-\u9fff]")

# Natural spoken boundaries, released as soon as the chunk is long enough:
#   - CJK terminal punctuation
#   - . ! ? only once the NEXT character has arrived (avoids "3." | "5 dollars")
#   - line breaks (poems, monologues, letters are written line by line)
#   - ; : (only when followed by whitespace, so "10:30" never splits)
_BOUNDARY_RE = re.compile(
    r"[。！？；：]"
    r"|[.!?](?=[\s\"'\)\]”’])"
    r"|[;:](?=\s)"
    r"|\n"
)
_COMMA_RE = re.compile(r"[,，、]")


class SentenceBuffer:
    """
    Convert streamed LLM tokens into speakable chunks for the TTS pipeline.

    Pipeline contract (live dialogue):
    - A chunk is returned the instant it is complete. Nothing is held back
      waiting for the following sentence, so the TTS worker can synthesize
      chunk N+1 while chunk N is still playing.
    - Every chunk is bounded so that one XTTS-v2 call stays inside the
      model's physical window (gpt_max_audio_tokens=605, ~12.9s of audio).
      English chunks are capped at max_chars (~180 chars, ~12s at a normal
      speaking rate); Chinese chunks at CJK_MAX_CHARS (~55 chars).
    - Poems / monologues: line breaks and ; : are treated as boundaries, so a
      sonnet is spoken as a steady stream of 1-2 line takes instead of one
      giant chunk that the TTS would cut off mid-way.
    """

    # Chinese speech runs at ~4-5 chars/s, so limits are much tighter.
    CJK_MIN_CHARS = 10
    CJK_FIRST_MIN_CHARS = 8
    CJK_SOFT_MAX_CHARS = 40
    CJK_MAX_CHARS = 55

    def __init__(
        self,
        max_chars: int = 180,
        min_chars: int = 45,
        first_min_chars: int | None = None,
        soft_max_chars: int | None = None,
    ) -> None:
        self.max_chars = max(40, int(max_chars))
        self.min_chars = int(min_chars)
        if first_min_chars is not None:
            self.first_min_chars = min(self.min_chars, int(first_min_chars))
        else:
            self.first_min_chars = self.min_chars

        # Above soft_max the buffer is allowed to split at a comma so a long
        # run-on sentence does not stall the pipeline.
        if soft_max_chars is not None:
            self.soft_max_chars = int(soft_max_chars)
        else:
            self.soft_max_chars = max(self.min_chars + 20, int(self.max_chars * 0.67))
        self.soft_max_chars = min(self.soft_max_chars, self.max_chars)
        # The first chunk uses a lower comma threshold: time-to-first-audio matters most.
        self.first_soft_max_chars = max(self.first_min_chars + 30, min(self.soft_max_chars, 90))

        self._buffer = ""
        self._is_first = True

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def add(self, text: str) -> list[str]:
        text = str(text or "")

        if not text:
            return []

        self._buffer = self._normalise_spacing(self._buffer + text)

        ready: list[str] = []

        while True:
            chunk = self._extract_one()

            if chunk is None:
                break

            chunk = self._finalise_chunk(chunk)

            if chunk:
                ready.append(chunk)
                self._is_first = False

        return ready

    def flush(self) -> list[str]:
        remaining = self._finalise_chunk(self._buffer)
        self._buffer = ""

        if not remaining or not _SPEECH_RE.search(remaining):
            return []

        out: list[str] = []
        _, _, mx, cjk = self._limits(remaining)

        while len(remaining) > mx:
            head, remaining = self._split_hard(remaining, mx, cjk)
            head = self._finalise_chunk(head)
            remaining = self._finalise_chunk(remaining)
            if head:
                out.append(head)

        if remaining:
            out.append(remaining)

        self._is_first = False
        return out

    def reset(self) -> None:
        self._buffer = ""
        self._is_first = True

    # ------------------------------------------------------------------ #
    #  Segmentation                                                        #
    # ------------------------------------------------------------------ #

    def _limits(self, text: str) -> tuple[int, int, int, bool]:
        if _CJK_RE.search(text):
            mn = self.CJK_FIRST_MIN_CHARS if self._is_first else self.CJK_MIN_CHARS
            return mn, self.CJK_SOFT_MAX_CHARS, self.CJK_MAX_CHARS, True

        mn = self.first_min_chars if self._is_first else self.min_chars
        soft = self.first_soft_max_chars if self._is_first else self.soft_max_chars
        return mn, soft, self.max_chars, False

    @staticmethod
    def _long_enough(candidate: str, min_len: int, cjk: bool) -> bool:
        candidate = candidate.strip()
        if not _SPEECH_RE.search(candidate):
            return False
        if cjk:
            return len(candidate) >= min_len
        return len(candidate) >= min_len and len(candidate.split()) >= 3

    @staticmethod
    def _is_false_boundary(candidate: str) -> bool:
        candidate = candidate.strip()
        if not candidate.endswith("."):
            return False
        tokens = candidate.split()
        last_token = tokens[-1].lower().lstrip("\"'“‘(").rstrip("\"'”’") if tokens else ""
        if last_token in COMMON_ABBREVIATIONS:
            return True
        # Single-letter initials ("J. R. R. Tolkien")
        if re.fullmatch(r"[a-z]\.", last_token):
            return True
        if re.search(r"\b(?:take|scene|act|part|no|step)\s+\d+\.$", candidate, re.IGNORECASE):
            return True
        return False

    def _extract_one(self) -> str | None:
        text = self._buffer

        if not text.strip():
            return None

        mn, soft, mx, cjk = self._limits(text)

        # 1. Earliest natural boundary that yields a long-enough chunk.
        for match in _BOUNDARY_RE.finditer(text):
            end = match.end()
            if end > mx:
                break
            candidate = text[:end]
            if self._is_false_boundary(candidate):
                continue
            if self._long_enough(candidate, mn, cjk):
                self._buffer = text[end:]
                return candidate

        # 2. Run-on sentence: past the soft limit, split at the last usable comma.
        if len(text) >= soft:
            best = -1
            for match in _COMMA_RE.finditer(text):
                end = match.end()
                if end > mx:
                    break
                if self._long_enough(text[:end], mn, cjk):
                    best = end
            if best > 0:
                candidate = text[:best]
                self._buffer = text[best:]
                return candidate

        # 3. Hard ceiling: never let a chunk exceed the TTS physical window.
        if len(text) >= mx:
            candidate, remaining = self._split_hard(text, mx, cjk)
            self._buffer = remaining
            return candidate

        return None

    @staticmethod
    def _split_hard(text: str, max_len: int, cjk: bool) -> tuple[str, str]:
        if len(text) <= max_len:
            return text, ""

        if cjk:
            return text[:max_len], text[max_len:]

        split_at = max(
            text.rfind(" ", 0, max_len),
            text.rfind("\n", 0, max_len),
        )
        if split_at < max(30, max_len // 3):
            split_at = max_len
        return text[:split_at], text[split_at:]

    # ------------------------------------------------------------------ #
    #  Text hygiene                                                        #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _finalise_chunk(text: str) -> str:
        text = str(text or "").replace("\n", " ")
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"^[,，、\s;；:：\-—]+", "", text).strip()
        return text

    def _normalise_spacing(self, text: str) -> str:
        text = str(text or "")
        text = text.replace("\r", "")

        # 1. Strip stage directions / action notes in parentheses, brackets, and asterisks
        text = re.sub(r"\([^)]*\)", " ", text)
        text = re.sub(r"\[[^\]]*\]", " ", text)
        text = re.sub(r"\*[^*]*\*", " ", text)

        # 2. Convert ellipses: at end of string to period; inside sentences to comma
        text = re.sub(r"(?:\.{2,}|…+)[ \t]*$", ". ", text)
        text = re.sub(r"(?:\.{2,}|…+)", ", ", text)

        # 3. Only replace em-dashes and spaced hyphens; PRESERVE intra-word hyphens (twenty-one, well-known)
        text = re.sub(r"(?:——|—|--+|[ \t]-[ \t])", ", ", text)

        # 4. Remove unwanted symbols
        text = re.sub(r"[~～^#`_]+", " ", text)

        # 5. Collapse duplicate punctuation
        text = re.sub(r"[,，]{2,}", ",", text)
        text = re.sub(r"[.。]{2,}", ".", text)
        text = re.sub(r"([.!?])[ \t]+\.(?=\s|$)", r"\1", text)
        text = re.sub(r"[!！]{2,}", "!", text)
        text = re.sub(r"[?？]{2,}", "?", text)

        # 6. Collapse spaces but KEEP line breaks (they are poem / verse boundaries)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" ?\n[\s]*", "\n", text)
        return text
