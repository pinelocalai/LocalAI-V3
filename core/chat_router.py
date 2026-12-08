from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

ChatMode = Literal["agent", "live", "direct"]


@dataclass
class RouteDecision:
    mode: ChatMode
    reason: str
    confidence: float = 1.0


class ChatRouter:
    """
    Intelligent router to choose the optimal execution strategy
    for user queries in LocalAI_V3.
    """

    TOOL_INTENT_PATTERNS = [
        r"(查一下|搜索|检索|搜一下|search|look up|find|google|bing)",
        r"(网页|链接|爬取|crawl|webpage|url|http)",
        r"(知识库|资料|文档|notes|rag|document|files)",
        r"(记住|偏好|提醒|save memory|remember|my preference)",
        r"(看图|这张图|图片|screenshot|image|photo)",
        r"(语法|改错|英语批改|grammar|check this sentence)",
        r"(excel|表格|xlsx|csv|sheet|单元格|写入|填|填充|填入|发票|invoice|账单|生成表格|客户|录入|名单|加一行|加上|修改表格|更新表格)",
        r"(word文档|word document|\bdocx\b|文档|模版|合同|报告|占位符|替换|写入文档|生成报告)",
        r"(画图|图表|趋势|折线图|柱状图|饼图|散点图|可视化|plot|chart|trend|graph|visualize|数据分析|统计|做图|求和|计算趋势)",
        r"(代码|脚本|函数|报错|debug|syntax|inspect code|python|javascript|code|查看代码|分析代码)",
    ]

    # Short fuzzy action words that hint at tool use even without explicit keywords
    FUZZY_ACTION_PATTERNS = [
        r"(帮我|帮忙|看看|分析|看一下|分析一下|处理|整理|读取|打开|检查|查看|解释|总结|概括)",
        r"(help me|take a look|analyze|check|open|read|inspect|summarize|explain|review|process)",
    ]

    def __init__(self, default_agent_mode: bool = False) -> None:
        self.default_agent_mode = bool(default_agent_mode)

    def route(
        self,
        query: str,
        live_mode: bool = False,
        force_agent: bool | None = None,
    ) -> RouteDecision:
        if force_agent is True:
            return RouteDecision(mode="agent", reason="Agent mode explicitly enabled by user.")

        if "[Attached File:" in query:
            return RouteDecision(mode="agent", reason="User provided an attached local file workspace.")

        if live_mode:
            return RouteDecision(mode="live", reason="Live real-time voice mode is active.")

        if self.default_agent_mode:
            return RouteDecision(mode="agent", reason="Agent mode default enabled.")

        # Check explicit tool intent heuristics
        query_lower = query.lower()
        for pattern in self.TOOL_INTENT_PATTERNS:
            if re.search(pattern, query_lower, re.IGNORECASE):
                return RouteDecision(
                    mode="agent",
                    reason=f"Detected tool-calling intent matching pattern: {pattern}",
                    confidence=0.85,
                )

        # Fuzzy fallback: short queries (≤ 25 words) containing action verbs
        word_count = len(query.split())
        if word_count <= 25:
            for pattern in self.FUZZY_ACTION_PATTERNS:
                if re.search(pattern, query, re.IGNORECASE):
                    return RouteDecision(
                        mode="agent",
                        reason=f"Fuzzy action intent detected in short query ({word_count} words).",
                        confidence=0.65,
                    )

        return RouteDecision(mode="direct", reason="Standard direct conversational query.")

