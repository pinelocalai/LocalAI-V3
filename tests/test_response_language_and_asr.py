import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from config import AppSettings
from core.gemma_chat import GemmaChat
from core.prompt_builder import build_gemma_prompt


def test_language_and_prompt_rules():
    print("=== Testing Response Language Switching & Prompt Rules ===")

    # 1. Test AppSettings
    settings = AppSettings.load(ROOT_DIR)
    print(f"[1] AppSettings loaded response_language: {settings.response_language}")
    assert settings.response_language in {"zh", "en"}

    # 2. Test Prompt Builder in Regular Mode with Chinese
    prompt_zh = build_gemma_prompt(
        user_text="请帮我总结一下今天的工作",
        personality_mode="project_engineer",
        personality_enabled=True,
        live_mode=False,
        response_language="zh",
    )
    print("\n[2] Prompt (Regular Mode - Chinese):")
    print("-" * 40)
    print(prompt_zh[:350] + "...")
    assert "语言指令：请使用流畅、自然、专业" in prompt_zh
    assert "Live Mode Rule" not in prompt_zh

    # 3. Test Prompt Builder in Regular Mode with English
    prompt_en = build_gemma_prompt(
        user_text="Explain quantum computing briefly",
        personality_mode="project_engineer",
        personality_enabled=True,
        live_mode=False,
        response_language="en",
    )
    print("\n[3] Prompt (Regular Mode - English):")
    print("-" * 40)
    print(prompt_en[:350] + "...")
    assert "Language rule: Always respond in natural, professional English" in prompt_en
    assert "Live Mode Rule" not in prompt_en

    # 4. Test Prompt Builder in Live Mode (FORCED ENGLISH)
    prompt_live = build_gemma_prompt(
        user_text="你好呀，我们聊聊吧",
        personality_mode="project_engineer",
        personality_enabled=True,
        live_mode=True,
        response_language="zh",  # Even if response_language is zh, live_mode MUST force English!
    )
    print("\n[4] Prompt (Live Mode - Forced English):")
    print("-" * 40)
    print(prompt_live[:350] + "...")
    assert "Strict English Mandate: You MUST speak ONLY in fluent, natural English" in prompt_live

    # 5. Test GemmaChat clean_response_for_display with Chinese vs English
    gemma = GemmaChat(root_dir=ROOT_DIR, response_language="zh")
    zh_text = "这是一条中文回复，包含 Excel 数据的录入结果。"
    cleaned_zh = gemma.clean_response_for_display(zh_text, live_mode=False)
    print(f"\n[5] Cleaned Chinese response in zh mode: {cleaned_zh}")
    assert cleaned_zh == zh_text, f"Chinese text was altered: {cleaned_zh}"

    # In Live Mode, English safety applies
    cleaned_live = gemma.clean_response_for_display("Hello there! This is a test. 你好", live_mode=True)
    print(f"    Cleaned in Live Mode (forced English): {cleaned_live}")
    assert "你好" not in cleaned_live
    assert "Hello there! This is a test." in cleaned_live

    print("\n[OK] All response language and prompt switching tests PASSED successfully!")


if __name__ == "__main__":
    test_language_and_prompt_rules()
