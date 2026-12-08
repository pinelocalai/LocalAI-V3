import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from core.gemma_chat import GemmaChat
from core.text_utils import to_simplified_chinese


def test_simplified_chinese_and_token_limits():
    print("=== Testing Simplified Chinese & Token Limits ===")

    # 1. Test Traditional to Simplified Chinese conversion
    trad_text = "這是一個關於數據庫、繁體字轉簡體字、Excel報表填寫與折線圖趨勢分析的測試。"
    simp_text = to_simplified_chinese(trad_text)
    print(f"[1] Original Traditional: {trad_text}")
    print(f"    Converted Simplified: {simp_text}")
    assert "这是一个关于" in simp_text
    assert "繁体字转简体字" in simp_text
    assert "折线图趋势分析" in simp_text

    # 2. Test GemmaChat clean_response_for_display with Traditional Chinese input
    gemma = GemmaChat(root_dir=ROOT_DIR, response_language="zh")
    model_output_with_trad = "助手回覆：這是一條自動生成的繁體測試訊息。"
    cleaned = gemma.clean_response_for_display(model_output_with_trad, live_mode=False)
    print(f"\n[2] Cleaned output: {cleaned}")
    assert "这是一条自动生成的繁体测试讯息" in cleaned or "这是一条自动生成的繁体测试信息" in cleaned

    # 3. Test token limits
    assert gemma._generate_raw_text.__defaults__[0] == 1024, "Default max_tokens for _generate_raw_text should be 1024"
    print("\n[3] Verified max_tokens for full generation is 1024 (live_mode remains low latency 128).")

    print("\n[OK] All Simplified Chinese conversion & token limit tests PASSED successfully!")


if __name__ == "__main__":
    test_simplified_chinese_and_token_limits()
