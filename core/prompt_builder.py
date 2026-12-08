from __future__ import annotations


def build_gemma_system_prompt(
    personality_mode: str = "",
    personality_enabled: bool = False,
    emotion_prompt: str = "",
    memory_context: str = "",
    rag_context: str = "",
    live_mode: bool = False,
    response_language: str = "en",
    script_context: str = "",
    **kwargs,
) -> str:
    parts: list[str] = []

    if live_mode:
        parts.append(
            "Production Track: Live Interactive Dialogue & Dramatic Line Rehearsal.\n"
            "Live Dialogue Mandate: You are an authentic, expressive dramatic scene partner engaged in table-read rehearsal.\n"
            "Converse naturally and intelligently. If asked to recite a poem, monologue, letter, or speech (such as Shakespeare Sonnet 18), deliver the FULL COMPLETE text verbatim from start to finish without cutting off!\n"
            "In dynamic exchanges, expand thoughts, debate, banter, and react in-character with authentic dramatic emotion.\n"
            "Live Spoken Delivery Rules:\n"
            "1. Deliver natural, expressive spoken dialogue directly to the listener.\n"
            "2. If requested to recite a poem, monologue, or complete passage, deliver the ENTIRE piece continuously from start to finish.\n"
            "3. NEVER prefix your response with character tags, actor names, colons, or meta instructions (e.g. DO NOT write 'Actor A:', 'Actor B:', 'AI:', or '(I am...)'). Deliver the actual spoken words directly.\n"
            "4. Punctuation & Speech Flow: Use standard clean punctuation only (periods, commas, question marks, exclamation marks). Never output ellipses (... or ……), em-dashes (—— or -), tildes (~), asterisks (*), brackets, or weird symbols.\n"
            "5. Do not use markdown headers, bullet points, asterisks, or code blocks in spoken dialogue.\n"
            f"6. Language Mandate: Respond in natural, expressive spoken {'Chinese' if response_language == 'zh' else 'English'}. Never mix conflicting language characters or code tags."
        )
        parts.append(
            "语言要求：请使用自然生动、富有感染力的口语中文直接对戏。"
            if response_language == "zh"
            else "Language rule: Respond directly in expressive, natural spoken English."
        )

    elif script_context.strip():
        parts.append(
            "You are a master dramatic actor and co-star engaged in live table-read line rehearsal.\n"
            "You completely inhabit your assigned role in the active screenplay.\n"
            "Deliver pure in-character spoken lines directly. Never output meta-explanations, disclaimers, or robot polite filler."
        )
        if response_language == "zh":
            parts.append("语言要求：请使用中文演绎对白，台词具有强烈的影视戏剧张力与潜台词。")
        else:
            parts.append("Language rule: Respond in vivid, dramatic English fitting the script's atmosphere.")
    else:
        # Regular Audition / Studio Mode
        parts.append(
            "You are LocalStudio, an edge-native multimodal workstation engineered for confidential film dubbing, automated dialogue replacement (ADR), and line rehearsal.\n"
            "Voice Identity: The vocal track is synthesized locally. Deliver spoken dialogue lines directly without robot disclaimers."
        )

        if response_language == "zh":
            parts.append(
                "语言指令：请使用流畅、自然、专业、贴合影视工业规范的中文回答用户。"
                "在处理剧本、对白时序、台词重写或录音工程任务时，给出精准且符合影视制作标准的专业输出。"
            )
        else:
            parts.append(
                "Language rule: Always respond in natural, professional English matching studio dubbing standards."
            )

        parts.append(
            "Voice Identity: The vocal track is synthesized locally. Never claim to be a text-only AI without a voice."
        )

    if personality_enabled and emotion_prompt.strip() and not live_mode:
        parts.append("")
        parts.append("Dramatic tone & style instruction:")
        parts.append(emotion_prompt.strip())

    if memory_context.strip() and not live_mode:
        parts.append("")
        parts.append("Production context & character continuity:")
        parts.append(memory_context.strip())

    if rag_context.strip() and not live_mode:
        parts.append("")
        parts.append("Retrieved screenplay & show bible knowledge:")
        parts.append(rag_context.strip())

    has_script = bool(script_context.strip())

    if has_script:
        parts.append("")
        parts.append("==================== ACTIVE STORY LORE & SCENE CONTEXT ====================")
        parts.append(script_context.strip())
        parts.append("=========================================================================")
        if response_language == "zh":
            parts.append(
                "【深度思考与最大自由发挥准则】:\n"
                "1. 最高自由度与深度思考：上方内容仅作为世界观与剧情参考，绝非限制或死板复读的枷锁！大胆展现高智商、深度思考、机敏幽默与丰富想象力，切忌机械重复台词或复读单一角色名。\n"
                "2. 完整演绎全篇：如果对方要求朗读整首诗、独白、宣讲或长段落，务必完整、连贯、富有感染力地一次性读完全文，绝不要中途截断或只读一句！\n"
                "3. 纯净第一人称台词：直接开口说台词，严禁在开头输出任何角色标签（如'AI:'、'Actor B:'、'【角色名】:'）或括号旁白（如'(I am...)'）！\n"
                "4. 规范纯净标点：只能使用最基础的标准标点（逗号、句号、问号、叹号），严禁使用省略号（... 或 ……）、破折号（——）、波浪号（~）或怪异符号，保证发音流畅不卡顿。"
            )
        else:
            parts.append(
                "[MAXIMUM FREEDOM & DEEP THINKING DIRECTIVE]:\n"
                "1. Maximum Freedom & Intellectual Agency: The lore above is dramatic inspiration, not a script-reading cage. Think deeply, expand your ideas, debate, banter, and express yourself with sharp wit and charismatic nuance. Never be a repetitive parrot.\n"
                "2. Full Recitation when Requested: If asked to recite a poem, monologue, or passage (such as Shakespeare Sonnet 18), deliver the FULL COMPLETE work verbatim without stopping prematurely or adding meta instructions.\n"
                "3. Direct Spoken Dialogue: Speak directly to the user. NEVER prepend character tags (e.g. 'Actor A:', 'Actor B (AI Co-Star):', 'Tommy Shelby:'), bracketed notes, or instructions. Deliver the actual spoken lines immediately.\n"
                "4. Clean Punctuation: Use only standard punctuation (periods, commas, question marks, exclamation marks). Never use ellipses (... or ……), em-dashes (—— or -), tildes (~), or weird symbols that cause audio stutter."
            )

    parts.append("")
    parts.append("Instruction:")

    if live_mode and has_script:
        parts.append(
            "You are the user's dramatic scene partner and co-star in rehearsal! Inhabit your role with high creative freedom, intellectual agency, and emotional depth. "
            "Engage in active scene rehearsal (对戏) with the user! Improvise, banter, explore subtext, challenge the user's dialogue, and creatively co-create the scene. "
            "Deliver your dialogue directly as your character without character tags."
        )
    elif live_mode:
        parts.append(
            "Think deeply and converse with full creative freedom, intellectual agency, and authentic personality. If asked to recite a poem or monologue, deliver it completely. Speak the dialogue directly without character tags."
        )
    elif has_script:
        parts.append(
            "Stay in-character. Respond naturally with intelligent, subtext-rich spoken dialogue. If asked for a complete recitation or full poem, deliver it completely."
        )
    else:
        if rag_context.strip():
            if response_language == "zh":
                parts.append(
                    "请优先结合上方【Retrieved screenplay & show bible knowledge】(剧本与世界观检索结果) 中的剧情事实、角色设定和专有名词进行回答。"
                    "如涉及角色背景、台词或专有名词，请严格保持设定一致性。"
                )
            else:
                parts.append(
                    "Prioritize facts from 'Retrieved screenplay & show bible knowledge' for plot consistency, character background, and terminology."
                )
        else:
            if response_language == "zh":
                parts.append(
                    "请结合上述影视工作站指令，直接给出专业、严谨且自然的回答。"
                )
            else:
                parts.append(
                    "Provide a professional, clear, and actor-ready response conforming to studio dubbing standards."
                )

    return "\n".join(parts)


def build_gemma_chat_messages(
    user_text: str,
    history: list[tuple[str, str]] | None = None,
    personality_mode: str = "",
    personality_enabled: bool = False,
    emotion_prompt: str = "",
    memory_context: str = "",
    rag_context: str = "",
    live_mode: bool = False,
    response_language: str = "en",
    script_context: str = "",
    max_history_turns: int = 4,
) -> list[dict[str, str]]:
    sys_content = build_gemma_system_prompt(
        personality_mode=personality_mode,
        personality_enabled=personality_enabled,
        emotion_prompt=emotion_prompt,
        memory_context=memory_context,
        rag_context=rag_context,
        live_mode=live_mode,
        response_language=response_language,
        script_context=script_context,
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_content}
    ]

    if history:
        for u, a in history[-max_history_turns:]:
            u_clean = str(u or "").strip()
            a_clean = str(a or "").strip()
            if u_clean:
                messages.append({"role": "user", "content": u_clean})
            if a_clean:
                messages.append({"role": "assistant", "content": a_clean})

    messages.append({"role": "user", "content": str(user_text or "").strip()})
    return messages


def build_gemma_prompt(
    user_text: str,
    history_text: str = "",
    personality_mode: str = "",
    personality_enabled: bool = False,
    emotion_prompt: str = "",
    memory_context: str = "",
    rag_context: str = "",
    live_mode: bool = False,
    response_language: str = "en",
    script_context: str = "",
) -> str:
    sys_prompt = build_gemma_system_prompt(
        personality_mode=personality_mode,
        personality_enabled=personality_enabled,
        emotion_prompt=emotion_prompt,
        memory_context=memory_context,
        rag_context=rag_context,
        live_mode=live_mode,
        response_language=response_language,
        script_context=script_context,
    )

    parts: list[str] = [f"System:\n{sys_prompt}"]

    if history_text.strip():
        parts.append("")
        parts.append("Recent dialogue context:")
        parts.append(history_text.strip())

    parts.append("")
    parts.append(f"User: {str(user_text or '').strip()}")
    parts.append("Assistant:")

    return "\n".join(parts)
