from __future__ import annotations

import re

# Try to use opencc if installed
_OPENCC_INSTANCE = None
try:
    from opencc import OpenCC
    _OPENCC_INSTANCE = OpenCC("t2s")
except Exception:
    _OPENCC_INSTANCE = None


def to_simplified_chinese(text: str) -> str:
    """
    Converts Traditional Chinese (繁體中文) characters to Simplified Chinese (简体中文).
    Fast and safe with no-op on non-Chinese or already simplified text.
    """
    if not text:
        return ""

    text = str(text)

    # Use opencc if available
    if _OPENCC_INSTANCE is not None:
        try:
            return _OPENCC_INSTANCE.convert(text)
        except Exception:
            pass

    # Fallback to character-level mapping table for common traditional variants
    # if opencc encounters any issue
    return _manual_t2s_fallback(text)


# Fallback dictionary for common Traditional characters
_T2S_MAP = {
    "這": "这", "個": "个", "們": "们", "來": "来", "說": "说", "國": "国",
    "對": "对", "就": "就", "時": "时", "為": "为", "後": "后", "會": "会",
    "樣": "样", "點": "点", "開": "开", "發": "发", "經": "经", "過": "过",
    "現": "现", "動": "动", "問": "问", "題": "题", "進": "进", "長": "长",
    "見": "见", "兩": "两", "體": "体", "給": "给", "聽": "听", "應": "应",
    "當": "当", "幾": "几", "實": "实", "頭": "头", "認": "认", "電": "电",
    "話": "话", "語": "语", "車": "车", "機": "机", "寫": "写", "學": "学",
    "書": "书", "買": "买", "賣": "卖", "錢": "钱", "關": "关", "係": "系",
    "難": "难", "幫": "帮", "總": "总", "結": "结", "網": "网", "頁": "页",
    "資": "资", "訊": "讯", "料": "料", "產": "产", "品": "品", "標": "标",
    "題": "题", "表": "表", "格": "格", "圖": "图", "勢": "势", "數": "数",
    "據": "据", "創": "创", "建": "建", "檔": "档", "案": "案", "夾": "夹",
    "載": "载", "入": "入", "輸": "输", "出": "出", "測": "测", "試": "试",
    "顯": "显", "示": "示", "選": "选", "項": "项", "設": "设", "定": "定",
    "環": "环", "境": "境", "變": "变", "數": "数", "碼": "码", "錯": "错",
    "誤": "误", "權": "权", "限": "限", "執": "执", "行": "行", "項": "项",
    "目": "目", "錄": "录", "類": "类", "別": "别", "單": "单", "元": "元",
    "填": "填", "充": "充", "庫": "库", "閱": "阅", "覽": "览", "歷": "历",
    "史": "史", "紀": "纪", "錄": "录", "練": "练", "習": "习", "講": "讲",
}


def _manual_t2s_fallback(text: str) -> str:
    chars = []
    for ch in text:
        chars.append(_T2S_MAP.get(ch, ch))
    return "".join(chars)
