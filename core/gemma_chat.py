from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Generator

from llama_cpp import Llama

from core.agent_runner import AgentRunner
from core.chat_router import ChatRouter
from core.emotion_engine import EmotionEngine
from core.mcp_server import LocalAIMCPServer, get_mcp_server
from core.memory_store import MemoryStore
from core.prompt_builder import build_gemma_chat_messages, build_gemma_prompt
from core.rag_store import RAGStore
from core.text_utils import to_simplified_chinese


class GemmaChat:
    def __init__(
        self,
        root_dir: Path,
        model_name: str = "llama-3.2-3b-instruct-q4_k_m.gguf",
        max_history_turns: int = 6,
        max_history_tokens: int = 1800,  # Dynamic token budget for conversation history
        personality_mode: str = "standard",
        personality_enabled: bool = False,
        emotion_enabled: bool = True,
        memory_enabled: bool = True,
        rag_enabled: bool = False,
        agent_mode: bool = False,
        response_language: str = "en",
    ) -> None:
        self.root_dir = Path(root_dir)
        self.model_path = self.root_dir / "models" / model_name
        self.max_history_turns = int(max_history_turns)
        self.max_history_tokens = int(max_history_tokens)

        self.personality_mode = str(personality_mode or "standard")
        self.personality_enabled = bool(personality_enabled)
        self.emotion_enabled = bool(emotion_enabled)
        self.memory_enabled = bool(memory_enabled)
        self.rag_enabled = bool(rag_enabled)
        self.agent_mode = bool(agent_mode)
        self.response_language = str(response_language or "en")

        self.emotion = EmotionEngine()
        self.memory = MemoryStore(root_dir=self.root_dir)
        self.rag = RAGStore(root_dir=self.root_dir)
        self.mcp = get_mcp_server(root_dir=self.root_dir)
        self.agent = AgentRunner(mcp_server=self.mcp)
        self.router = ChatRouter(default_agent_mode=self.agent_mode)

        self.llm: Llama | None = None
        # llama.cpp contexts are not thread-safe: serialize generation across worker threads
        # (e.g. a stopped live session that is still finishing + a new request).
        self._llm_lock = threading.Lock()
        self.history: list[tuple[str, str]] = []
        self.last_response: str = ""
        self.script_context: str = ""

        # Memory lazy-write: flush to disk every N turns to reduce I/O blocking
        self._memory_write_counter: int = 0
        self._memory_write_interval: int = 5  # flush every 5 turns

    def set_script_context(self, context: str) -> None:
        self.script_context = str(context or "").strip()
        print(f"[Gemma] Script context set ({len(self.script_context)} chars).")

    def get_script_context(self) -> str:
        return self.script_context

    def load(self) -> None:
        if self.llm is not None:
            return

        if not self.model_path.exists():
            llama_candidate = self.root_dir / "models" / "llama-3.2-3b-instruct-q4_k_m.gguf"
            if llama_candidate.exists():
                self.model_path = llama_candidate
            else:
                candidates = list((self.root_dir / "models").glob("*.gguf"))
                if candidates:
                    self.model_path = candidates[0]
                else:
                    raise FileNotFoundError(f"LLM model not found: {self.model_path}")

        print(f"[LLM] Loading model: {self.model_path}")

        start = time.perf_counter()

        self.llm = Llama(
            model_path=str(self.model_path),
            n_gpu_layers=-1,
            n_ctx=4096,
            n_batch=512,
            flash_attn=True,
            verbose=False,
        )

        elapsed = time.perf_counter() - start

        print(f"[LLM] Loaded in {elapsed:.2f}s (n_ctx=4096, model={self.model_path.name})")
        print(f"[LLM] Emotion enabled: {self.emotion_enabled}")
        print(f"[LLM] Memory enabled: {self.memory_enabled}")
        print(f"[LLM] RAG enabled: {self.rag_enabled}")
        print(f"[LLM] Memory: {self.memory.short_summary()}")
        print(f"[LLM] RAG: {self.get_rag_summary()}")

    def set_personality_mode(self, mode: str) -> None:
        self.personality_mode = str(mode or "standard")
        print(f"[LLM] Mode set to: {self.personality_mode}")

    def get_personality_mode(self) -> str:
        return self.personality_mode

    def set_personality_enabled(self, enabled: bool) -> None:
        self.personality_enabled = bool(enabled)
        print(f"[LLM] Personality enabled: {self.personality_enabled}")

    def get_personality_enabled(self) -> bool:
        return self.personality_enabled

    def set_response_language(self, lang: str) -> None:
        self.response_language = "en" if str(lang).lower().startswith("en") else "zh"
        print(f"[Gemma] Response language set to: {self.response_language}")

    def get_response_language(self) -> str:
        return self.response_language

    def set_emotion_enabled(self, enabled: bool) -> None:
        self.emotion_enabled = bool(enabled)
        print(f"[Gemma] Emotion enabled: {self.emotion_enabled}")

    def get_emotion_summary(self) -> str:
        return self.emotion.summary_text()

    def set_memory_enabled(self, enabled: bool) -> None:
        self.memory_enabled = bool(enabled)
        print(f"[Gemma] Memory enabled: {self.memory_enabled}")

    def get_memory_summary(self) -> str:
        return self.memory.short_summary()

    def get_memory_context(self, query: str = "") -> str:
        return self.memory.retrieve_context(query=query)

    def add_memory_fact(self, fact: str) -> None:
        self.memory.add_stable_fact(fact)

    def clear_recent_memory_events(self) -> None:
        self.memory.clear_recent_events()
        print("[Gemma] Recent memory events cleared.")

    def set_rag_enabled(self, enabled: bool) -> None:
        self.rag_enabled = bool(enabled)
        print(f"[Gemma] RAG enabled: {self.rag_enabled}")

    def get_rag_enabled(self) -> bool:
        return self.rag_enabled

    def get_rag_summary(self) -> str:
        try:
            status = self.rag.status()
            return (
                f"RAG | enabled={self.rag_enabled} | "
                f"index_exists={status.get('index_exists')} | "
                f"chunks={status.get('chunk_count', 0)}"
            )
        except Exception as exc:
            return f"RAG | enabled={self.rag_enabled} | error={exc}"

    def set_agent_mode(self, enabled: bool) -> None:
        self.agent_mode = bool(enabled)
        self.router.default_agent_mode = self.agent_mode
        print(f"[Gemma] Agent mode set to: {self.agent_mode}")

    def get_agent_mode(self) -> bool:
        return self.agent_mode

    def _generate_raw_text(
        self,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.40,
        top_p: float = 0.90,
        stop: list[str] | None = None,
    ) -> str:
        if self.llm is None:
            self.load()
        stop_tokens = stop or ["User:", "\nUser:", "<eos>", "</s>"]

        try:
            prompt_tokens = len(self.llm.tokenize(prompt.encode("utf-8", errors="ignore")))
            available = max(64, self.llm.n_ctx() - prompt_tokens - 16)
            effective_max = min(max_tokens, available)
        except Exception:
            effective_max = max_tokens

        with self._llm_lock:
            output = self.llm(
                prompt,
                max_tokens=effective_max,
                temperature=temperature,
                top_p=top_p,
                stop=stop_tokens,
            )
        return self._extract_text(output)

    def ask_agent(
        self,
        text: str,
        on_step_callback: Callable[[str, dict], None] | None = None,
    ) -> str:
        if self.llm is None:
            self.load()

        text = str(text).strip()
        if not text:
            return "I did not receive any input."

        print(f"[LLMAgent] Running ReAct agent for: {text}")

        # Extract attached file extension for smart tool subset injection
        import re as _re
        attached_ext: str | None = None
        fm = _re.search(r"\[Attached File:\s*([^\n\r\]]+)\]", text)
        if fm:
            from pathlib import Path as _Path
            attached_ext = _Path(fm.group(1).strip()).suffix.lower()

        base_agent_prompt = (
            "You are LocalStudio AI, an edge-native multimodal assistant specialized in screenplay analysis, "
            "cue sheets, ADR audio engineering, and film production tasks."
        )

        system_prompt = self.agent.build_tool_system_prompt(
            base_agent_prompt,
            user_query=text,
            attached_ext=attached_ext,
        )

        start = time.perf_counter()

        def llm_caller(p: str) -> str:
            return self._generate_raw_text(p, max_tokens=1024, temperature=0.35)

        response = self.agent.run_agent_loop(
            user_query=text,
            system_prompt=system_prompt,
            llm_generate_fn=llm_caller,
            on_step_callback=on_step_callback,
        )

        response = self.clean_response_for_display(response, live_mode=False)
        elapsed = time.perf_counter() - start

        self._finalize_response(
            user_text=text,
            response=response,
        )

        print(f"[GemmaAgent] Completed in {elapsed:.2f}s")
        return response

    def ask(
        self,
        text: str,
        on_step_callback: Callable[[str, dict], None] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        if self.llm is None:
            self.load()

        text = str(text).strip()

        if not text:
            return "I did not receive any input."

        decision = self.router.route(text, live_mode=False, force_agent=self.agent_mode)
        if decision.mode == "agent":
            return self.ask_agent(text, on_step_callback=on_step_callback)

        messages = self._build_messages_for_request(
            text=text,
            live_mode=False,
            live_fast_mode=False,
        )

        print(f"[Gemma] Asking with mode={self.personality_mode}")
        print(f"[Gemma] Personality enabled={self.personality_enabled}")
        print(f"[Gemma] Emotion enabled={self.emotion_enabled}")
        print(f"[Gemma] Memory enabled={self.memory_enabled}")
        print(f"[Gemma] RAG enabled={self.rag_enabled}")

        start = time.perf_counter()

        effective_max = max_tokens or 1024

        with self._llm_lock:
            output = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=effective_max,
                temperature=0.45,
                top_p=0.9,
            )

        elapsed = time.perf_counter() - start

        response = output["choices"][0]["message"].get("content", "")
        response = self.clean_response_for_display(response, live_mode=False)

        self._finalize_response(
            user_text=text,
            response=response,
        )

        print(f"[Gemma] Response in {elapsed:.2f}s")
        print(f"[Gemma] Emotion: {self.get_emotion_summary()}")
        print(f"[Gemma] Memory: {self.get_memory_summary()}")
        print(f"[Gemma] RAG: {self.get_rag_summary()}")

        return response

    def ask_stream(
        self,
        text: str,
        live_mode: bool = True,
        live_fast_mode: bool = True,
        max_tokens: int | None = None,
        temperature: float = 0.40,
        top_p: float = 0.90,
    ) -> Generator[str, None, None]:
        """
        Stream Gemma output token by token using native instruction turn template.

        The final cleaned response is stored in self.last_response and added to
        history/memory after generation finishes normally.
        """
        if self.llm is None:
            self.load()

        text = str(text).strip()

        if not text:
            self.last_response = "I did not receive any input."
            yield self.last_response
            return

        messages = self._build_messages_for_request(
            text=text,
            live_mode=live_mode,
            live_fast_mode=live_fast_mode,
        )

        effective_max_tokens = max_tokens if max_tokens is not None else (128 if live_mode else 1024)

        print(f"[Gemma] Streaming with mode={self.personality_mode}")
        print(f"[Gemma] Live mode={live_mode}")
        print(f"[Gemma] Live fast mode={live_fast_mode}")
        print(f"[Gemma] Max tokens={effective_max_tokens}")
        print(f"[Gemma] Personality enabled={self.personality_enabled}")
        print(f"[Gemma] Emotion enabled={self.emotion_enabled}")
        print(f"[Gemma] Memory enabled={self.memory_enabled}")
        print(f"[Gemma] RAG enabled={self.rag_enabled}")

        start = time.perf_counter()
        raw_parts: list[str] = []

        # Held for the whole stream; released in `finally`, which also runs when the
        # consumer breaks out and the generator is closed (live-dialogue stop).
        self._llm_lock.acquire()
        try:
            stream = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=int(effective_max_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                stream=True,
            )

            for chunk in stream:
                delta = chunk["choices"][0].get("delta", {})
                token_text = delta.get("content", "")

                if not token_text:
                    continue

                raw_parts.append(token_text)
                yield token_text
        finally:
            self._llm_lock.release()

        elapsed = time.perf_counter() - start

        response = "".join(raw_parts)
        response = self.clean_response_for_display(response, live_mode=live_mode)

        self.last_response = response

        self._finalize_response(
            user_text=text,
            response=response,
        )

        print(f"[Gemma] Stream response in {elapsed:.2f}s")
        print(f"[Gemma] Emotion: {self.get_emotion_summary()}")
        print(f"[Gemma] Memory: {self.get_memory_summary()}")
        print(f"[Gemma] RAG: {self.get_rag_summary()}")

    def rewrite_for_voice(self, content: str) -> str:
        """
        Optional fallback only.

        The current English-only fast path does not normally call this.
        """
        if self.llm is None:
            self.load()

        content = str(content).strip()

        if not content:
            return "I do not have enough information to answer."

        prompt = f"""
System:
Rewrite the following content into short natural English for voice output.

Rules:
- Keep the response short and spoken.
- Output English only.
- 1 or 2 sentences maximum.
- Avoid markdown.

Content:
{content}

Voice output:
""".strip()

        return self._generate_raw_text(prompt, max_tokens=100, temperature=0.3)

    def reset_conversation(self) -> None:
        self.reset_history()

    def reset_history(self) -> None:
        # Flush any pending deferred memory writes before clearing
        if self.memory_enabled and self._memory_write_counter > 0:
            self.memory.flush()
            self._memory_write_counter = 0
        self.history.clear()
        self.emotion.reset()
        self.reset_llm_cache()
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("[Gemma] Conversation history, KV cache, and emotion state cleared.")

    def reset_llm_cache(self) -> None:
        """Safely resets LLM KV cache while holding _llm_lock to prevent concurrent crash."""
        if self.llm is not None:
            try:
                with self._llm_lock:
                    self.llm.reset()
            except Exception:
                pass

    clear_history = reset_history
    reset_conversation = reset_history


    def get_history_text(self) -> str:
        """
        Build conversation history text with dynamic token-budget trimming.
        Adds turns from most recent to oldest until max_history_tokens is reached.
        Falls back to character estimate (4 chars ≈ 1 token) when LLM is not loaded.
        """
        if not self.history:
            return ""

        # Try token counting if LLM is available; fallback to char estimate
        def count_tokens(text: str) -> int:
            if self.llm is not None:
                try:
                    return len(self.llm.tokenize(text.encode("utf-8", errors="ignore")))
                except Exception:
                    pass
            return max(1, len(text) // 4)

        turns = self.history[-self.max_history_turns:]
        selected: list[tuple[str, str]] = []
        budget = self.max_history_tokens

        for user_text, assistant_text in reversed(turns):
            turn_text = f"User: {user_text}\nAssistant: {assistant_text}\n"
            cost = count_tokens(turn_text)
            if cost > budget:
                break
            selected.insert(0, (user_text, assistant_text))
            budget -= cost

        lines: list[str] = []
        for user_text, assistant_text in selected:
            lines.append(f"User: {user_text}")
            lines.append(f"Assistant: {assistant_text}")

        return "\n".join(lines)


    def clean_response_for_display(self, text: str, live_mode: bool = False) -> str:
        text = self._clean_response(text)
        if self.response_language == "en":
            text = self._force_english_safe_response(text)
        else:
            text = to_simplified_chinese(text)
        return text

    def _build_messages_for_request(
        self,
        text: str,
        live_mode: bool = False,
        live_fast_mode: bool = False,
    ) -> list[dict[str, str]]:
        text = str(text).strip()

        if self.emotion_enabled and self.personality_enabled and not live_fast_mode:
            self.emotion.update_from_user_text(text)
            emotion_prompt = self.emotion.style_prompt()
        elif self.emotion_enabled and self.personality_enabled:
            self.emotion.update_from_user_text(text)
            emotion_prompt = ""
        else:
            emotion_prompt = ""

        if self.memory_enabled and not live_fast_mode:
            memory_context = self.memory.retrieve_context(query=text)
        else:
            memory_context = ""

        rag_context = ""
        if self.rag_enabled and not live_fast_mode:
            rag_context = self._retrieve_rag_context(
                query=text,
                top_k=3,
                max_chars=1200,
                min_score=0.02,
            )
        elif self.rag_enabled and live_fast_mode:
            print("[Gemma] Live fast mode is active; RAG context skipped for low latency.")

        return build_gemma_chat_messages(
            user_text=text,
            history=self.history,
            personality_mode=self.personality_mode,
            personality_enabled=self.personality_enabled,
            emotion_prompt=emotion_prompt,
            memory_context=memory_context,
            rag_context=rag_context,
            live_mode=live_mode,
            response_language=self.response_language,
            script_context=self.script_context,
            max_history_turns=4 if live_mode else 8,
        )

    def _build_prompt_for_request(
        self,
        text: str,
        live_mode: bool = False,
        live_fast_mode: bool = False,
    ) -> str:
        text = str(text).strip()

        if self.emotion_enabled and self.personality_enabled and not live_fast_mode:
            self.emotion.update_from_user_text(text)
            emotion_prompt = self.emotion.style_prompt()
        elif self.emotion_enabled and self.personality_enabled:
            # Keep the emotion state lightly updated, but do not inject the
            # emotion prompt into the low-latency live prompt.
            self.emotion.update_from_user_text(text)
            emotion_prompt = ""
        else:
            emotion_prompt = ""

        if self.memory_enabled and not live_fast_mode:
            memory_context = self.memory.retrieve_context(query=text)
        else:
            memory_context = ""

        rag_context = ""

        if self.rag_enabled and not live_fast_mode:
            rag_context = self._retrieve_rag_context(
                query=text,
                top_k=3,
                max_chars=1200,
                min_score=0.02,
            )
        elif self.rag_enabled and live_fast_mode:
            print("[Gemma] Live fast mode is active; RAG context skipped for low latency.")

        prompt = build_gemma_prompt(
            user_text=text,
            history_text=self.get_history_text(),
            personality_mode=self.personality_mode,
            personality_enabled=self.personality_enabled,
            emotion_prompt=emotion_prompt,
            memory_context=memory_context,
            rag_context=rag_context,
            live_mode=live_mode,
            response_language=self.response_language,
            script_context=self.script_context,
        )

        return prompt

    def _retrieve_rag_context(
        self,
        query: str,
        top_k: int = 3,
        max_chars: int = 1200,
        min_score: float = 0.02,
    ) -> str:
        try:
            rag_context = self.rag.retrieve_context(
                query=query,
                top_k=top_k,
                max_chars=max_chars,
                min_score=min_score,
            )

            if rag_context:
                print("[Gemma] RAG context retrieved.")
            else:
                print("[Gemma] RAG enabled, but no relevant context found.")

            return rag_context

        except FileNotFoundError:
            print("[Gemma] RAG index not found. Run tools/build_rag_index.py first.")
            return ""

        except Exception as exc:
            print(f"[Gemma] RAG retrieval failed: {exc}")
            return ""

    def _finalize_response(self, user_text: str, response: str) -> None:
        # NOTE: response is already cleaned by the caller (ask/ask_agent).
        # Do NOT call clean_response_for_display here to avoid double-processing.
        self.last_response = response
        self._add_turn(user_text, response)

        if self.memory_enabled:
            self._memory_write_counter += 1
            # Always update in-memory stats (cheap); only flush to disk every N turns
            self.memory.update_from_interaction_deferred(
                user_text=user_text,
                assistant_text=response,
                personality_mode=self.personality_mode,
                emotion_summary=self.get_emotion_summary(),
                flush=self._memory_write_counter >= self._memory_write_interval,
            )
            if self._memory_write_counter >= self._memory_write_interval:
                self._memory_write_counter = 0
                print(f"[Gemma] Memory flushed to disk (every {self._memory_write_interval} turns).")


    def _add_turn(self, user_text: str, assistant_text: str) -> None:
        self.history.append((str(user_text), str(assistant_text)))

        if len(self.history) > self.max_history_turns:
            self.history = self.history[-self.max_history_turns:]

    def _extract_text(self, output) -> str:
        try:
            return str(output["choices"][0]["text"]).strip()
        except Exception:
            return str(output).strip()

    def _extract_stream_text(self, chunk) -> str:
        try:
            return str(chunk["choices"][0].get("text", ""))
        except Exception:
            return ""

    def _clean_response(self, text: str) -> str:
        text = str(text or "").strip()

        # Remove special tokens and leaked tool_call blocks
        text = (
            text.replace("<|im_end|>", "")
            .replace("<|endoftext|>", "")
            .replace("<|eot_id|>", "")
            .replace("<|begin_of_text|>", "")
            .replace("<|start_header_id|>", "")
            .replace("<|end_header_id|>", "")
        )
        text = re.sub(r"<\|?tool_call\|?>.*?(?:<\|?/?tool_call\|?>|$)", "", text, flags=re.DOTALL).strip()
        text = re.sub(r"\[.*?UI style.*?\]", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"\[TTS Output\]", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"\[Voice:.*?\]", "", text, flags=re.IGNORECASE).strip()
        if "\nAssistant:" in text:
            text = text.split("\nAssistant:")[0].strip()
        elif "Assistant:" in text and not text.startswith("Assistant:"):
            text = text.split("Assistant:")[0].strip()

        prefixes = [
            "Assistant:",
            "assistant:",
            "LocalStudio:",
            "Co-Star:",
            "Director:",
            "AI:",
            "English spoken answer:",
            "Spoken answer:",
        ]

        changed = True

        while changed:
            changed = False

            for prefix in prefixes:
                if text.startswith(prefix):
                    text = text[len(prefix):].strip()
                    changed = True

        # Strip character tags like "Actor B (AI Co-Star):", "Actor A (You):", "Tommy Shelby:", "【托马斯·谢尔比】:", etc.
        text = re.sub(r"^(?:(?:Actor\s+[A-Z](?:\s*\([^)]*\))?)|(?:\[[^\]]+\])|(?:【[^】]+】)|(?:[A-Z][a-zA-Z\s]{1,25})):\s*", "", text).strip()
        # Also strip leading meta-thoughts/stage notes like "(Responding in character...)", "(I am Actor A...)", "(sighs)"
        text = re.sub(r"^[\(\[（【][^\)\]）】]*[\)\]）】]\s*", "", text).strip()

        # Guard against pre-trained RLHF boilerplate claiming to be text-only without a voice
        lower_text = text.lower()
        if (
            "do not have a physical body or a voice" in lower_text
            or "do not have a voice" in lower_text
            or "communicate purely through text" in lower_text
            or "purely through text" in lower_text
            or "as an ai" in lower_text
            or "i am an ai" in lower_text
        ):
            if hasattr(self, "script_context") and self.script_context:
                if self.response_language == "zh":
                    text = "（眼神沉敛）在这场戏里，我的声音代表的就是局势。别出戏，接你的台词。"
                else:
                    text = "(steady, intense gaze) In this scene, my voice carries the weight of the story. Don't break character—deliver your line."
            else:
                if self.response_language == "zh":
                    text = "是的，我的声音音轨是通过本地授权的角色声音样本离线合成的。请问我们开始对哪一场戏？"
                else:
                    text = "Yes, my vocal track is synthesized locally using the authorized character voice reference. Are you ready for the next take?"

        if not text:
            if self.response_language == "zh":
                return "我在听，你有什么要说的？"
            return "I am listening. What do you have for me?"

        return text.strip()

    def _force_english_safe_response(self, text: str) -> str:
        """
        Safety layer for XTTS.

        The prompt already asks for English-only output.
        This only removes accidental Chinese characters if the model leaks them.
        """
        text = str(text or "").strip()

        if not text:
            return "I am listening. What do you have for me?"

        cleaned_chars: list[str] = []

        for ch in text:
            code = ord(ch)

            if 0x4E00 <= code <= 0x9FFF:
                continue

            cleaned_chars.append(ch)

        cleaned = "".join(cleaned_chars).strip()
        cleaned = " ".join(cleaned.split())

        if not cleaned:
            return "I am listening. What do you have for me?"

        english_letters = sum(1 for ch in cleaned if ch.isascii() and ch.isalpha())

        if english_letters < 4:
            return "I am listening. What do you have for me?"

        return cleaned
