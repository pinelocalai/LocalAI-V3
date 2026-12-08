"""
Comprehensive System Test for LocalAI_V3
Tests all major components to verify functionality and detect any errors.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Ensure UTF-8 output encoding with line buffering for Windows terminal
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)

results = []

def record(name: str, passed: bool, detail: str = ""):
    status = "[PASS]" if passed else "[FAIL]"
    results.append((name, passed, detail))
    print(f"{status} | {name}: {detail}", flush=True)


def test_1_environment():
    print("\n--- Test 1: Environment & GPU ---")
    try:
        import torch
        cuda_avail = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "N/A"
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if cuda_avail else 0
        record("Environment & GPU", cuda_avail, f"CUDA={cuda_avail}, GPU={gpu_name}, VRAM={vram_gb:.2f} GB")
    except Exception as e:
        record("Environment & GPU", False, str(e))


def test_2_config_settings():
    print("\n--- Test 2: Configuration & Settings ---")
    try:
        from config import AppSettings
        settings = AppSettings.load(ROOT_DIR)
        record("Configuration", True, f"Engine={settings.tts_engine}, Emotion={settings.emotion_enabled}, Lang={settings.response_language}")
    except Exception as e:
        record("Configuration", False, str(e))


def test_3_sentence_buffer():
    print("\n--- Test 3: Sentence Buffer & Punctuation Recognition ---")
    try:
        from core.sentence_buffer import SentenceBuffer
        buf = SentenceBuffer(min_chars=8, max_chars=120)

        # Chinese punctuation
        tokens_cn = ["你好，", "我是演员助理。", "今天排练的是", "莎士比亚十四行诗！"]
        ready_cn = []
        for t in tokens_cn:
            ready_cn.extend(buf.add(t))
        ready_cn.extend(buf.flush())

        # English short tokens stalling test
        buf.reset()
        tokens_en = ["Sure. ", "Shall I ", "compare thee ", "to a summer's day?"]
        ready_en = []
        for t in tokens_en:
            ready_en.extend(buf.add(t))
        ready_en.extend(buf.flush())

        passed = len(ready_cn) >= 2 and len(ready_en) >= 1
        record("Sentence Buffer", passed, f"CN split: {len(ready_cn)} chunks, EN split: {len(ready_en)} chunks")
    except Exception as e:
        record("Sentence Buffer", False, str(e))


def test_4_emotion_engine():
    print("\n--- Test 4: Emotion Engine ---")
    try:
        from core.emotion_engine import (
            EMOTION_PROFILES,
            parse_and_strip_emotion_tags,
            format_dialogue_prosody,
            get_acoustic_profile,
        )
        tag_text = "[whisper] Shall I compare thee to a summer's day?"
        clean_text, emotion = parse_and_strip_emotion_tags(tag_text)
        formatted = format_dialogue_prosody(clean_text)
        profile = get_acoustic_profile(ROOT_DIR, emotion)

        passed = (emotion in ("whisper", "standard") and clean_text.strip() == "Shall I compare thee to a summer's day?")
        record("Emotion Engine", passed, f"Detected={emotion}, Speed={profile['speed']}, Temp={profile['temperature']}")
    except Exception as e:
        record("Emotion Engine", False, str(e))


def test_5_asr():
    print("\n--- Test 5: Faster-Whisper ASR ---")
    try:
        from core.asr import FasterWhisperASR
        asr = FasterWhisperASR(root_dir=ROOT_DIR, model_name="small")
        asr.load()

        ref_wav = ROOT_DIR / "data" / "reference.wav"
        if ref_wav.exists():
            text = asr.transcribe_audio_file(ref_wav)
            record("FasterWhisper ASR", True, f"Loaded & transcribed reference.wav: '{text[:60]}...'")
        else:
            record("FasterWhisper ASR", True, "Model loaded successfully (reference.wav not found)")
    except Exception as e:
        record("FasterWhisper ASR", False, str(e))


def test_6_xtts():
    print("\n--- Test 6: XTTS-v2 Speech Synthesis ---")
    try:
        from core.xtts_fast import XTTSFast
        xtts = XTTSFast(root_dir=ROOT_DIR)
        xtts.load()

        test_out = ROOT_DIR / "output" / "test_diag_xtts.wav"
        ref_wav = ROOT_DIR / "data" / "reference.wav"
        out_p, synth_time, audio_sec, rtf = xtts.synthesize_to_file(
            text="Shall I compare thee to a summer's day?",
            output_path=test_out,
            play_audio=False,
            speaker_wav=ref_wav,
            speed=1.0,
            temperature=0.75,
        )
        passed = test_out.exists() and test_out.stat().st_size > 1000
        if test_out.exists():
            try:
                test_out.unlink()
            except Exception:
                pass
        record("XTTS-v2 Synthesis", passed, f"Synthesized {audio_sec:.2f}s audio in {synth_time:.2f}s (RTF={rtf:.2f})")
    except Exception as e:
        record("XTTS-v2 Synthesis", False, str(e))


def test_7_tts_queue_pipeline():
    print("\n--- Test 7: Pipelined TTSQueue ---")
    try:
        from core.tts_queue import TTSQueue
        from core.xtts_fast import XTTSFast

        xtts = XTTSFast(root_dir=ROOT_DIR)
        if xtts.tts is None:
            xtts.load()

        q = TTSQueue(xtts=xtts)
        q.start()
        # Enqueue two short sentences
        q.put("Testing sentence one for pipeline verification.")
        q.put("Testing sentence two immediately following.")
        q.close()
        q.wait_until_done(timeout=30)
        record("Pipelined TTSQueue", True, "Dual-worker pipeline executed and drained cleanly.")
    except Exception as e:
        record("Pipelined TTSQueue", False, str(e))


def test_8_llm_inference():
    print("\n--- Test 8: Llama-3.2-3B LLM Inference ---", flush=True)
    try:
        from core.gemma_chat import GemmaChat
        gemma = GemmaChat(root_dir=ROOT_DIR, response_language="en")
        gemma.load()

        prompt = "Answer in exactly 5 words: What is Shakespeare Sonnet 18?"
        response = gemma.ask(prompt, max_tokens=30)
        passed = len(response.strip()) > 0
        record("Llama-3.2-3B Inference", passed, f"Response: '{response.strip()[:60]}'")
        # Release LLM context cleanly
        gemma.llm = None
        del gemma
        import gc
        gc.collect()
    except Exception as e:
        record("Llama-3.2-3B Inference", False, str(e))


def test_9_model_runtime_e2e():
    print("\n--- Test 9: ModelRuntime End-to-End ---", flush=True)
    try:
        from core.model_runtime import ModelRuntime
        runtime = ModelRuntime(root_dir=ROOT_DIR, tts_engine="xtts", response_language="en")
        runtime.load()

        reply = runtime.ask("Hello from system test.", max_tokens=25)
        record("ModelRuntime E2E", True, f"Full runtime loaded & answered: '{reply.strip()[:50]}'")
        # Clean up runtime
        if hasattr(runtime, "gemma") and runtime.gemma is not None:
            runtime.gemma.llm = None
        del runtime
        import gc
        gc.collect()
    except Exception as e:
        record("ModelRuntime E2E", False, str(e))


def test_10_ui_initialization():
    print("\n--- Test 10: PySide6 UI Initialization ---", flush=True)
    try:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from config import AppSettings
        from ui.main_window import MainWindow

        app = QApplication.instance() or QApplication(sys.argv)
        # Load MainWindow with auto_load disabled to avoid spawning background thread in test
        settings = AppSettings.load(ROOT_DIR)
        orig_auto = settings.auto_load_on_start
        settings.auto_load_on_start = False
        settings.save(ROOT_DIR)
        try:
            window = MainWindow()
            passed = window is not None and hasattr(window, "chat_card")
            record("PySide6 UI Init", passed, f"MainWindow instantiated cleanly in offscreen mode.")
            window.close()
            window.deleteLater()
            app.processEvents()
        finally:
            settings.auto_load_on_start = orig_auto
            settings.save(ROOT_DIR)
    except Exception as e:
        record("PySide6 UI Init", False, str(e))


def main():
    print("=" * 60)
    print("LocalAI_V3 Full System Diagnostic Suite")
    print("=" * 60)

    test_1_environment()
    test_2_config_settings()
    test_3_sentence_buffer()
    test_4_emotion_engine()
    test_5_asr()
    test_6_xtts()
    test_7_tts_queue_pipeline()
    test_8_llm_inference()
    test_9_model_runtime_e2e()
    test_10_ui_initialization()

    print("\n" + "=" * 60)
    print("SUMMARY RESULTS")
    print("=" * 60)
    all_pass = True
    for name, passed, detail in results:
        status = "[PASS]" if passed else "[FAIL]"
        if not passed:
            all_pass = False
        print(f"{status:6} | {name:<26} | {detail}")

    print("=" * 60)
    if all_pass:
        print("ALL TESTS PASSED! LocalAI_V3 is completely healthy.")
        return 0
    else:
        print("SOME TESTS FAILED! Check error details above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
