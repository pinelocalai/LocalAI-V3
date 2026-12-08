"""
Interactive Shakespeare Sonnet 18 Rehearsal & Live Dubbing Tool.

Usage:
    # 1. Interactive alternating rehearsal (User speaks odd lines, AI speaks even lines):
    python tools/sonnet18_rehearsal.py

    # 2. Pre-generate all AI lines for instant zero-latency rehearsal:
    python tools/sonnet18_rehearsal.py --preheat

    # 3. Speech-to-Speech microphone mode:
    python tools/sonnet18_rehearsal.py --voice
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Ensure Windows terminal UTF-8 output
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from core.sonnet_rehearsal import SONNET_18_LINES, SonnetRehearsalEngine, SonnetLine


def print_banner():
    print("=" * 72)
    print("  🎭 SHAKESPEARE SONNET 18 - LIVE CALL-AND-RESPONSE REHEARSAL")
    print("     莎士比亚十四行诗第18首 · 实时对戏与声音克隆配音系统")
    print("=" * 72)
    print("  Actors: [You / 演员A] (Odd Lines)  <--->  [AI Co-Star / 演员B] (Even Lines)")
    print("  Voice:  XTTS-v2 Cloned Reference Voice (data/reference.wav)")
    print("=" * 72)


def run_interactive_rehearsal(
    engine: SonnetRehearsalEngine,
    use_voice_asr: bool = False,
    speaker_wav: Path | None = None,
):
    print_banner()
    print("\n[Controls / 操作指南]:")
    print("  - Press [ENTER]  : Confirm line delivery and trigger AI co-star response")
    print("  - Type 'r'/'mic' : Speak into microphone (Faster-Whisper real-time ASR)")
    print("  - Type text      : Input customized line recitation")
    print("  - Type 'q'       : Exit rehearsal\n")

    # Odd lines: User (1, 3, 5, 7, 9, 11, 13)
    # Even lines: AI   (2, 4, 6, 8, 10, 12, 14)
    user_line_indices = [1, 3, 5, 7, 9, 11, 13]

    for user_idx in user_line_indices:
        user_line = engine.get_line(user_idx)
        ai_line = engine.get_line(user_idx + 1)
        if not user_line or not ai_line:
            continue

        print("-" * 72)
        print(f"🎬 [TAKE {user_idx // 2 + 1} / 7] - Line {user_idx} -> Line {user_idx + 1}")
        print(f"\n👉 [YOUR TURN - 演员A (你)]: Line {user_line.index}")
        print(f"   📜 Script : \"{user_line.text}\"")
        print(f"   🇨🇳 Meaning: {user_line.chinese}")
        print(f"   🎭 Note   : {user_line.stage_note} [{user_line.emotion}]")

        prompt_text = "\n[Recite line or press ENTER to advance, 'r' for mic, 'q' to quit]: "
        try:
            user_input = input(prompt_text).strip()
        except (KeyboardInterrupt, EOFError):
            print("\nRehearsal ended.")
            break

        if user_input.lower() in {"q", "quit", "exit"}:
            print("\nExiting rehearsal. Great job!")
            break

        # Check if user wants microphone recording
        if user_input.lower() in {"r", "mic", "v"} or use_voice_asr:
            print("\n🎙️ [Microphone] Speak your line now (recording 4 seconds)...")
            if engine.asr is None:
                from core.asr import FasterWhisperASR
                engine.asr = FasterWhisperASR(root_dir=ROOT_DIR, model_name="small")
                engine.asr.load()

            transcribed = engine.asr.record_and_transcribe(seconds=4, language="en")
            print(f"   🎧 Heard: \"{transcribed}\"")

            matched_line, score = engine.match_user_input(transcribed)
            if matched_line:
                print(f"   🎯 Matched: Line {matched_line.index} (Confidence: {score:.0%})")
            user_delivery = transcribed or user_line.text
        elif user_input:
            print(f"   🗣️ Delivered: \"{user_input}\"")
            user_delivery = user_input
        else:
            print(f"   ✅ You delivered: \"{user_line.text}\"")
            user_delivery = user_line.text

        if user_input:
            matched_line, score = engine.match_user_input(user_delivery)
            if matched_line and score >= 0.40:
                print(f"   🎯 模型判断你念的是第 {matched_line.index} 句: \"{matched_line.text}\" (置信度: {score:.0%})")
                next_ai = engine.get_line(matched_line.index + 1)
                if next_ai:
                    ai_line = next_ai
                    print(f"   👉 自动推断接戏目标: 第 {ai_line.index} 句")

        # Now AI delivers the next line!
        print(f"\n🔊 [AI CO-STAR - 演员B]: Line {ai_line.index}")
        print(f"   📜 Delivery: \"{ai_line.text}\"")
        print(f"   🇨🇳 Meaning : {ai_line.chinese}")
        print(f"   🎭 Emotion : [{ai_line.emotion}] (Speed: {ai_line.speed}x, Temp: {ai_line.temperature})")
        print("   ⏳ Speaking aloud with cloned voice...")

        t0 = time.perf_counter()
        engine.synthesize_line(
            line=ai_line,
            play_audio=True,
            speaker_wav=speaker_wav,
            force_regenerate=False,
        )
        elapsed = time.perf_counter() - t0
        print(f"   ✨ Delivered in {elapsed:.2f}s\n")
        time.sleep(0.4)

    print("=" * 72)
    print("🎉 BRAVO! Shakespeare Sonnet 18 Full Duet Completed Successfully!")
    print(f"📁 All synthesized voice takes saved in: {engine.output_dir}")
    print("=" * 72)


def run_preheat(engine: SonnetRehearsalEngine, speaker_wav: Path | None = None):
    print_banner()
    print("\n🔥 Pre-synthesizing all AI response lines (2, 4, 6, 8, 10, 12, 14)...")
    ai_lines = [2, 4, 6, 8, 10, 12, 14]
    results = engine.pre_synthesize_all_ai_lines(ai_lines, speaker_wav=speaker_wav)
    print("\n✅ All AI lines preheated! Summary:")
    for idx, path in sorted(results.items()):
        line = engine.get_line(idx)
        print(f"  Line {idx:02d} [{line.emotion}]: {path.name} ({path.stat().st_size // 1024} KB)")
    print(f"\nReady for instant zero-latency rehearsal in {engine.output_dir}!")


def run_generate_all(engine: SonnetRehearsalEngine, speaker_wav: Path | None = None):
    print_banner()
    print("\n🎬 Pre-synthesizing ALL 14 lines of Shakespeare's Sonnet 18...")
    all_lines = list(range(1, 15))
    results = engine.pre_synthesize_all_ai_lines(all_lines, speaker_wav=speaker_wav)
    print("\n✅ Full 14-line Sonnet 18 audio bank ready! Summary:")
    for idx, path in sorted(results.items()):
        line = engine.get_line(idx)
        print(f"  Line {idx:02d} [{line.emotion}]: {path.name} ({path.stat().st_size // 1024} KB)")
    print(f"\nSaved in: {engine.output_dir}")


def run_play_duet(engine: SonnetRehearsalEngine):
    print_banner()
    print("\n🎶 Playing Full 14-Line Alternating Rehearsal Duet...\n")
    for line in engine.lines:
        role = "Actor A (You)" if line.index % 2 == 1 else "Actor B (AI Co-Star)"
        print(f"[{line.index:02d}/14] {role} [{line.emotion}]:")
        print(f"     \"{line.text}\"")
        wav_path = engine.output_dir / f"line_{line.index:02d}_{line.emotion}.wav"
        if wav_path.exists():
            engine._play_wav(wav_path)
        else:
            engine.synthesize_line(line=line, play_audio=True)
        time.sleep(0.3)
    print("\n🎉 Duet playback complete!")


def main() -> int:
    parser = argparse.ArgumentParser(description="Shakespeare Sonnet 18 Call-and-Response Rehearsal")
    parser.add_argument("--preheat", action="store_true", help="Pre-synthesize all AI response lines")
    parser.add_argument("--generate-all", action="store_true", help="Pre-synthesize all 14 lines of the poem")
    parser.add_argument("--play-duet", action="store_true", help="Play the full 14-line poem continuously")
    parser.add_argument("--voice", action="store_true", help="Default to microphone speech recognition")
    parser.add_argument("--speaker", type=str, default=None, help="Path to custom reference voice WAV")
    args = parser.parse_args()

    ref_wav = Path(args.speaker) if args.speaker else ROOT_DIR / "data" / "reference.wav"
    engine = SonnetRehearsalEngine(root_dir=ROOT_DIR)

    if args.generate_all:
        run_generate_all(engine, speaker_wav=ref_wav)
    elif args.preheat:
        run_preheat(engine, speaker_wav=ref_wav)
    elif args.play_duet:
        run_play_duet(engine)
    else:
        run_interactive_rehearsal(engine, use_voice_asr=args.voice, speaker_wav=ref_wav)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
