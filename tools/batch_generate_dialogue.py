#!/usr/bin/env python3
"""
tools/batch_generate_dialogue.py

Batch Dialogue Generator for LocalAI-V3 Studio.
Directly synthesizes lines of dialogue with F5-TTS Flow Matching and saves WAV takes to an output directory.
Supports emotion tags like [INTENSE], [WHISPER], [SORROW], [AUTHORITATIVE], [NEUTRAL].
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from core.model_runtime import ModelRuntime


DEFAULT_SAMPLE_LINES = [
    "[INTENSE] Cut the chatter! Look at the radar screen right now—that signature is closing in fast!",
    "[WHISPER] Stay low behind the console... if they scan this frequency, we lose everything.",
    "[AUTHORITATIVE] All squad leaders, establish the defensive perimeter at waypoint alpha. Nobody fires without my direct order.",
    "[SORROW] We promised we would bring everyone home... but sometimes the mission demands too high a price.",
    "[NEUTRAL] Status check complete. System diagnostics are green, ready for the next sequence.",
]


def main():
    parser = argparse.ArgumentParser(description="Batch synthesize dialogue lines directly into an output folder with F5-TTS.")
    parser.add_argument(
        "--input-file",
        "-i",
        type=str,
        default="",
        help="Path to text file containing dialogue lines (one per line).",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="output",
        help="Target output directory (default: 'output' at project root).",
    )
    parser.add_argument(
        "--engine",
        "-e",
        type=str,
        default="xtts",
        choices=["xtts", "f5_tts"],
        help="TTS Voice Clone Engine: 'xtts' (XTTS-v2, rich emotional tone) or 'f5_tts' (F5-TTS, fast Flow Matching). Default: xtts.",
    )
    parser.add_argument(
        "--steps",
        "-s",
        type=int,
        default=24,
        help="F5-TTS Flow Matching ODE steps (only used if engine is f5_tts, default: 24).",
    )
    parser.add_argument(
        "--lines",
        nargs="+",
        help="Direct dialogue lines passed on command line.",
    )
    args = parser.parse_args()

    # Determine output directory
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine input lines
    lines = []
    if args.lines:
        lines = [s.strip() for s in args.lines if s.strip()]
    elif args.input_file:
        in_p = Path(args.input_file)
        if not in_p.is_absolute():
            in_p = ROOT_DIR / in_p
        if in_p.exists():
            print(f"[Batch Generator] Reading lines from file: {in_p}")
            content = in_p.read_text(encoding="utf-8")
            lines = [l.strip() for l in content.splitlines() if l.strip() and not l.startswith("#")]
        else:
            print(f"[Batch Generator] Error: Input file not found: {in_p}")
            sys.exit(1)

    if not lines:
        sample_path = ROOT_DIR / "data" / "sample_screenplay_lines.txt"
        if not sample_path.exists():
            sample_path.write_text("\n".join(DEFAULT_SAMPLE_LINES), encoding="utf-8")
        print(f"[Batch Generator] No input lines provided. Using sample screenplay lines from: {sample_path}")
        lines = DEFAULT_SAMPLE_LINES

    print(f"\n=======================================================")
    print(f"🎬 LocalAI-V3 Studio · Batch Dialogue Generator")
    print(f"📁 Target Output Folder : {out_dir}")
    print(f"📜 Total Dialogue Lines : {len(lines)}")
    engine_name = "XTTS-v2 (Expressive Autoregressive)" if args.engine == "xtts" else f"F5-TTS ({args.steps} steps)"
    print(f"⚡ Voice Engine         : {engine_name}")
    print(f"=======================================================\n")

    # Initialize runtime
    runtime = ModelRuntime(
        root_dir=ROOT_DIR,
        tts_enabled=True,
        tts_engine=args.engine,
    )
    print(f"⏳ Loading {engine_name} neural clone weights...")
    runtime.tts.load()
    print("✅ Speech synthesis engine ready!\n")

    total_start = time.time()
    results = []

    for idx, line in enumerate(lines, start=1):
        clean_text, detected_emotion = runtime.gemma.emotion.parse_and_strip_emotion_tags(line)
        clean_text = runtime.gemma.emotion.format_dialogue_prosody(clean_text)
        profile = runtime.gemma.emotion.get_acoustic_profile(ROOT_DIR, detected_emotion)

        take_filename = f"take_{idx:03d}_{detected_emotion}.wav"
        take_path = out_dir / take_filename

        print(f"[{idx:02d}/{len(lines):02d}] Synthesizing ({detected_emotion.upper()} | spd={profile['speed']:.2f}, temp={profile['temperature']:.2f}): \"{clean_text[:60]}...\"")
        t0 = time.time()

        synth_kwargs = {
            "text": clean_text,
            "output_path": take_path,
            "speaker_wav": profile["speaker_wav"],
            "speed": profile["speed"],
            "temperature": profile["temperature"],
            "play_audio": False,
        }
        if args.engine == "f5_tts":
            synth_kwargs["nfe_step"] = args.steps

        out_wav, synth_t, audio_sec, rtf = runtime.tts.synthesize_to_file(**synth_kwargs)

        res = {
            "take_index": idx,
            "filename": take_filename,
            "emotion": detected_emotion,
            "original_line": line,
            "synthesized_text": clean_text,
            "audio_duration_seconds": round(audio_sec, 2),
            "synthesis_time_seconds": round(synth_t, 2),
            "real_time_factor_rtf": round(rtf, 3),
            "file_path": str(take_path),
        }
        results.append(res)
        print(f"     -> Saved: {take_filename} | Audio: {audio_sec:.2f}s | Time: {synth_t:.2f}s | RTF: {rtf:.3f}\n")

    total_elapsed = time.time() - total_start
    total_audio = sum(r["audio_duration_seconds"] for r in results)
    avg_rtf = (sum(r["real_time_factor_rtf"] for r in results) / len(results)) if results else 0.0

    # Save manifest.json
    manifest_path = out_dir / "manifest.json"
    manifest_data = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_takes": len(results),
        "total_audio_seconds": round(total_audio, 2),
        "total_generation_seconds": round(total_elapsed, 2),
        "average_rtf": round(avg_rtf, 3),
        "engine": engine_name,
        "takes": results,
    }
    manifest_path.write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2), encoding="utf-8")

    # Generate Markdown Summary
    summary_path = out_dir / "SUMMARY.md"
    summary_content = [
        f"# 🎬 Batch Dialogue Dubbing Report",
        f"- **Generated At**: `{manifest_data['generated_at']}`",
        f"- **Engine**: `{engine_name}`",
        f"- **Total Takes**: `{len(results)}`",
        f"- **Total Audio Duration**: `{total_audio:.2f} s`",
        f"- **Total Render Time**: `{total_elapsed:.2f} s`",
        f"- **Average RTF**: `{avg_rtf:.3f}` *(Faster than real-time)*\n",
        f"## Takes Manifest\n",
        f"| Take | Emotion | Audio Duration | Synth Time | RTF | Dialogue Line |",
        f"| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in results:
        summary_content.append(
            f"| `{r['filename']}` | **{r['emotion'].upper()}** | {r['audio_duration_seconds']}s | {r['synthesis_time_seconds']}s | {r['real_time_factor_rtf']} | {r['synthesized_text']} |"
        )
    summary_path.write_text("\n".join(summary_content), encoding="utf-8")

    print(f"=======================================================")
    print(f"🎉 BATCH GENERATION COMPLETED SUCCESSFULLY!")
    print(f"📁 All files saved to: {out_dir}")
    print(f"📋 Manifest JSON     : {manifest_path.name}")
    print(f"📊 Summary Markdown  : {summary_path.name}")
    print(f"⏱️ Total Audio Rendered: {total_audio:.2f}s in {total_elapsed:.2f}s (Avg RTF: {avg_rtf:.3f})")
    print(f"=======================================================\n")


if __name__ == "__main__":
    main()
