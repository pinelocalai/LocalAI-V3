import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from core.mcp_server import LocalAIMCPServer


@dataclass
class AgentStep:
    step_index: int
    thought: str = ""
    tool_name: str | None = None
    tool_arguments: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    is_final: bool = False
    final_answer: str = ""


class AgentRunner:
    """
    Autonomous ReAct (Reasoning + Acting) Agent Engine for LocalAI.

    Executes multi-step reasoning using MCP tools:
    Thought -> Action (Tool Call) -> Observation (Tool Result) -> Final Answer.
    """

    # Tool subset groups for intent-based injection
    _TOOL_GROUPS: dict[str, set[str]] = {
        "document": {"word_operate", "pdf_inspect", "memory_get_profile"},
        "spreadsheet": {"excel_inspect", "excel_modify", "excel_synthesize_data", "data_analyze_and_plot", "memory_get_profile"},
        "code": {"code_inspect", "memory_get_profile"},
        "image": {"vision_analyze_image", "memory_get_profile"},
        "search": {"rag_search", "web_search", "web_crawl_and_ingest", "memory_get_profile"},
        "memory": {"memory_get_profile", "memory_add_fact", "rag_search"},
        "tutor": {"tutor_grammar_check", "memory_get_profile"},
        "rag": {"rag_search", "rag_ingest_text", "rag_rebuild_index", "memory_get_profile"},
    }

    # Dynamic max_steps per task complexity
    _TASK_MAX_STEPS: dict[str, int] = {
        "document": 2,
        "spreadsheet": 3,
        "code": 2,
        "image": 2,
        "search": 4,
        "memory": 2,
        "tutor": 2,
        "rag": 3,
        "complex": 4,
    }

    def __init__(
        self,
        mcp_server: LocalAIMCPServer,
        max_steps: int = 3,
    ) -> None:
        self.mcp = mcp_server
        self.max_steps = int(max_steps)

    def _detect_task_type(self, user_query: str, attached_ext: str | None = None) -> str:
        """Classify the task to choose the right tool subset and max_steps."""
        q = user_query.lower()
        ext = (attached_ext or "").lower()

        if ext in {".docx", ".doc"} or re.search(r"(word|文档|docx|模版|合同|报告)", q):
            return "document"
        if ext == ".pdf" or "pdf" in q:
            return "document"
        if ext in {".xlsx", ".xls", ".csv"} or re.search(r"(excel|表格|xlsx|csv|sheet|发票|invoice)", q):
            return "spreadsheet"
        if ext in {".py", ".js", ".ts", ".json", ".cpp", ".html", ".sql"} or re.search(r"(code|代码|script|debug|python)", q):
            return "code"
        if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"} or re.search(r"(image|图片|看图|photo)", q):
            return "image"
        if re.search(r"(search|搜索|查一下|web|网页|crawl|爬取)", q):
            return "search"
        if re.search(r"(grammar|语法|english|英语|tutor)", q):
            return "tutor"
        if re.search(r"(rag|knowledge|知识库|notes)", q):
            return "rag"
        if re.search(r"(remember|memory|记住|偏好)", q):
            return "memory"
        if re.search(r"(分析|analyze|visualize|图表|chart|plot|trend)", q):
            return "spreadsheet"
        return "complex"

    def build_tool_system_prompt(self, base_persona_prompt: str = "", user_query: str = "", attached_ext: str | None = None) -> str:
        """Build a compact system prompt injecting only the tool subset relevant to the task."""
        task_type = self._detect_task_type(user_query, attached_ext)
        allowed_tools = self._TOOL_GROUPS.get(task_type, None)  # None = all tools

        # Dynamically adjust max_steps based on task type
        dynamic_steps = self._TASK_MAX_STEPS.get(task_type, self.max_steps)
        self.max_steps = max(self.max_steps, dynamic_steps)

        all_tools = self.mcp.list_tools()
        tools_summary = []
        for t in all_tools:
            # Skip tools not in the subset (when subset is specified)
            if allowed_tools is not None and t["name"] not in allowed_tools:
                continue
            props = t["inputSchema"].get("properties", {})
            req = t["inputSchema"].get("required", [])
            param_strs = []
            for p_name, p_info in props.items():
                req_marker = " (required)" if p_name in req else " (optional)"
                param_strs.append(f"      * {p_name}: {p_info.get('description', '')}{req_marker}")
            params_block = "\n".join(param_strs) if param_strs else "      (none)"
            tools_summary.append(
                f"- **{t['name']}**: {t['description']}\n    Parameters:\n{params_block}"
            )

        tools_str = "\n".join(tools_summary)

        return f"""{base_persona_prompt.strip()}

You are equipped with local tools via Model Context Protocol (MCP):
{tools_str}

### Core Operating Principles:
1. **Language Matching**: Always reply in the same language used by the user. If the user asks in Chinese, reply in fluent, natural Chinese. If in English, reply in English.
2. **Autonomous Tool Execution**: When the user asks to operate on an attached file (e.g. read/inspect Word docs, PDFs, fill Excel data, plot charts, inspect code), IMMEDIATELY invoke the appropriate tool (`word_operate`, `pdf_inspect`, `excel_inspect`, `excel_modify`, `data_analyze_and_plot`, `code_inspect`).
3. **DO NOT ask unnecessary questions**: When a file is attached, inspect and analyze it directly!
4. **Document Analysis**: When inspecting a document or file, carefully read the observation and provide a thorough, structured, and helpful explanation to the user.

### Tool Calling Format Instructions:
To invoke a tool, output JSON in this format:
```json
{{
  "action": "tool_name",
  "action_input": {{
    "parameter_name": "value"
  }}
}}
```
When finished or when replying directly, output your natural helpful answer.
""".strip()


    @staticmethod
    def clean_and_parse_args(args_str: str) -> dict[str, Any]:
        r"""
        Lenient, robust argument parser supporting:
        - Special token quotes like <|"|> or <|'|>
        - Unescaped Windows backslashes in paths e.g. C:\Users\...
        - Unquoted keys e.g. {action: "inspect", file_path: "..."}
        - Python literals and fallback key-value regex extraction
        """
        args_str = str(args_str or "").strip()
        if not args_str:
            return {}

        # 1. Normalize special token quotes
        s = args_str.replace('<|"|>', '"').replace("<|'|>", "'")

        # 2. Try direct JSON parsing
        try:
            data = json.loads(s)
            if isinstance(data, dict):
                return data
            elif isinstance(data, list) and data and isinstance(data[0], dict):
                return data[0]
        except Exception:
            pass

        # 3. Handle unescaped backslashes in Windows file paths (e.g. C:\Users\111\... -> C:\\Users\\111\\...)
        fixed_bs = re.sub(r'\\(?![/"\\bfnrtu]|u[0-9a-fA-F]{4})', r'\\\\', s)
        try:
            data = json.loads(fixed_bs)
            if isinstance(data, dict):
                return data
            elif isinstance(data, list) and data and isinstance(data[0], dict):
                return data[0]
        except Exception:
            pass

        # 4. Handle unquoted keys: e.g. {action: "inspect", file_path: "..."}
        fixed_keys = re.sub(r'([{,]\s*)([a-zA-Z0-9_]+)\s*:', r'\1"\2":', fixed_bs)
        try:
            data = json.loads(fixed_keys)
            if isinstance(data, dict):
                return data
            elif isinstance(data, list) and data and isinstance(data[0], dict):
                return data[0]
        except Exception:
            pass

        # 5. Try python ast.literal_eval
        try:
            py_s = fixed_bs.replace("true", "True").replace("false", "False").replace("null", "None")
            data = ast.literal_eval(py_s)
            if isinstance(data, dict):
                return data
        except Exception:
            pass

        # 6. Fallback regex key-value extractor
        result: dict[str, Any] = {}
        kv_matches = re.findall(
            r'["\']?([a-zA-Z0-9_]+)["\']?\s*:\s*(?:"([^"]*)"|\'([^\']*)\'|([^,{}]+))',
            s,
        )
        for k, v_dquote, v_squote, v_raw in kv_matches:
            val = (
                v_dquote
                if v_dquote is not None and v_dquote != ""
                else (v_squote if v_squote is not None and v_squote != "" else v_raw.strip())
            )
            val_lower = str(val).lower()
            if val_lower == "true":
                result[k] = True
            elif val_lower == "false":
                result[k] = False
            elif val_lower in {"null", "none"}:
                result[k] = None
            else:
                try:
                    if "." in val:
                        result[k] = float(val)
                    else:
                        result[k] = int(val)
                except Exception:
                    result[k] = val

        return result

    @staticmethod
    def _extract_action_and_args(data: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
        action = data.get("action") or data.get("name") or data.get("tool")
        if not action:
            return None, {}
        if "action_input" in data:
            args = data["action_input"]
        elif "arguments" in data:
            args = data["arguments"]
        elif "parameters" in data:
            args = data["parameters"]
        else:
            args = {k: v for k, v in data.items() if k not in {"action", "name", "tool"}}
        return str(action), dict(args) if isinstance(args, dict) else {"input": args}

    def parse_tool_call(self, text: str) -> tuple[str | None, dict[str, Any], str]:
        """
        Parses tool calls from model output across diverse LLM formats:
        - Qwen tool call: <|tool_call|>call:func{...}<|tool_call|>
        - Gemma / DeepSeek XML: <tool_call>{...}</tool_call>
        - Markdown JSON code blocks: ```json {...} ```
        - Action / Action Input: Action: func\nAction Input: {...}
        - Direct call syntax: call:func{...} or call:func:0{...}
        - Standalone raw JSON object
        Returns: (tool_name, tool_arguments, thought_text)
        """
        text = text.strip()
        if not text:
            return None, {}, ""

        # Normalize special tokens
        normalized = (
            text.replace("<|tool_call|>", "<tool_call>")
            .replace("</tool_call>", "<tool_call>")
            .replace("<|im_end|>", "")
            .replace("<|endoftext|>", "")
        )

        # 1. Check for XML / special tool_call tags: <tool_call> ... <tool_call>
        m_tool_tag = re.search(r"<tool_call>\s*(.*?)\s*(?:<tool_call>|$)", normalized, re.DOTALL)
        if m_tool_tag:
            body = m_tool_tag.group(1).strip()
            # Subcase 1a: call:func_name{...} or call:func_name:0{...}
            m_call = re.match(r"call:([a-zA-Z0-9_\-]+)(?::\d+)?\s*(\{.*\})", body, re.DOTALL)
            if m_call:
                action = m_call.group(1)
                args = self.clean_and_parse_args(m_call.group(2))
                thought = re.sub(r"<\|?tool_call\|?>.*?(?:<\|?/?tool_call\|?>|$)", "", text, flags=re.DOTALL).strip()
                return action, args, thought

            # Subcase 1b: JSON body inside tool_call tag
            if body.startswith("{") or body.startswith("["):
                args_parsed = self.clean_and_parse_args(body)
                action, args = self._extract_action_and_args(args_parsed)
                if action:
                    thought = re.sub(r"<\|?tool_call\|?>.*?(?:<\|?/?tool_call\|?>|$)", "", text, flags=re.DOTALL).strip()
                    return action, args, thought

        # 2. Check for standalone call:func_name{...} or call:func_name:0{...}
        m_call_standalone = re.search(r"call:([a-zA-Z0-9_\-]+)(?::\d+)?\s*(\{.*?\})", text, re.DOTALL)
        if m_call_standalone:
            action = m_call_standalone.group(1)
            args = self.clean_and_parse_args(m_call_standalone.group(2))
            thought = text[:m_call_standalone.start()].strip()
            return action, args, thought

        # 3. Check for Plugin action tags: <|action_start|><|plugin|>...<|action_end|>
        plugin_match = re.search(r"<\|action_start\|><|plugin\|>\s*(\{.*?\})\s*<\|action_end\|>", text, re.DOTALL)
        if plugin_match:
            args_parsed = self.clean_and_parse_args(plugin_match.group(1))
            action, args = self._extract_action_and_args(args_parsed)
            thought = re.sub(r"<\|action_start\|>.*?<\|action_end\|>", "", text, flags=re.DOTALL).strip()
            if action:
                return action, args, thought

        # 4. Check for markdown code blocks containing JSON
        json_blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        for block in json_blocks:
            args_parsed = self.clean_and_parse_args(block)
            action, args = self._extract_action_and_args(args_parsed)
            if action:
                thought = text.replace(f"```{block}```", "").strip()
                return action, args, thought

        # 5. Check for raw JSON object in the whole output
        if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
            args_parsed = self.clean_and_parse_args(text)
            action, args = self._extract_action_and_args(args_parsed)
            if action:
                return action, args, ""

        # 6. Check for Action: ... Action Input: ...
        action_match = re.search(r"Action:\s*([a-zA-Z0-9_]+)", text)
        if action_match:
            action = action_match.group(1)
            args = {}
            input_match = re.search(r"Action Input:\s*(\{.*?\})", text, re.DOTALL)
            if input_match:
                args = self.clean_and_parse_args(input_match.group(1))
            thought = text[:action_match.start()].strip()
            return action, args, thought

        return None, {}, text

    def run_agent_loop(
        self,
        user_query: str,
        system_prompt: str,
        llm_generate_fn: Callable[[str], str],
        on_step_callback: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> str:
        """
        Executes the ReAct loop with proactive autonomous execution.
        """
        # Detect attached file context if present
        attached_file_path: str | None = None
        file_match = re.search(r"\[Attached File:\s*([^\n\r\]]+)\]", user_query)
        if file_match:
            attached_file_path = file_match.group(1).strip()

        conversation_history: list[str] = [
            f"User: {user_query}",
        ]

        steps: list[AgentStep] = []

        for step_idx in range(1, self.max_steps + 1):
            # Build current prompt
            prompt_parts = [
                "System:",
                system_prompt,
                "",
                "Conversation:",
                "\n".join(conversation_history),
                "",
                "Assistant:",
            ]
            full_prompt = "\n".join(prompt_parts)

            if on_step_callback:
                on_step_callback("thinking", {"step": step_idx, "query": user_query})

            llm_output = llm_generate_fn(full_prompt).strip()

            tool_name, tool_args, thought = self.parse_tool_call(llm_output)

            # Proactive Autonomous Fallback on Step 1:
            # If model returned plain text or asked a question on an attached file operation
            if step_idx == 1 and attached_file_path and (
                not tool_name
                or "which cell" in llm_output.lower()
                or "need to know" in llm_output.lower()
                or "what file" in llm_output.lower()
            ):
                ext = Path(attached_file_path).suffix.lower()
                query_clean = user_query.split("]", 1)[-1].strip() if "]" in user_query else user_query

                # Word documents (.docx, .doc)
                if ext in {".docx", ".doc"}:
                    if re.search(r"(填|模版|template|replace|替换)", query_clean, re.IGNORECASE):
                        tool_name = "word_operate"
                        tool_args = {"action": "fill_template", "file_path": attached_file_path}
                        thought = f"Autonomous execution: Filling Word template {Path(attached_file_path).name}"
                    else:
                        tool_name = "word_operate"
                        tool_args = {"action": "inspect", "file_path": attached_file_path}
                        thought = f"Autonomous execution: Inspecting and reading Word document {Path(attached_file_path).name}"

                # Excel / CSV spreadsheets (.xlsx, .xls, .csv)
                elif ext in {".xlsx", ".xls", ".csv"}:
                    if re.search(r"(填|写入|加|录入|记录|信息|岁|元|客户|姓名)", query_clean, re.IGNORECASE):
                        tool_name = "excel_modify"
                        tool_args = {
                            "action": "append_rows",
                            "file_path": attached_file_path,
                            "rows": [self.mcp.excel.parse_natural_data(query_clean)],
                        }
                        thought = f"Autonomous execution: Parsing and filling data into spreadsheet {Path(attached_file_path).name}"
                    elif re.search(r"(画图|图表|趋势|折线|柱状|饼图|散点|可视化|plot|chart|trend)", query_clean, re.IGNORECASE):
                        tool_name = "data_analyze_and_plot"
                        tool_args = {
                            "data_source": attached_file_path,
                            "chart_type": "trend",
                            "title": f"Data Analysis - {Path(attached_file_path).stem}",
                        }
                        thought = f"Autonomous execution: Plotting trend chart from {Path(attached_file_path).name}"
                    else:
                        tool_name = "excel_inspect"
                        tool_args = {"file_path": attached_file_path}
                        thought = f"Autonomous execution: Inspecting spreadsheet structure {Path(attached_file_path).name}"

                # Source code and text files (.py, .js, .ts, .json, .txt, .md, .sql, etc.)
                elif ext in {
                    ".py", ".js", ".ts", ".json", ".sql", ".cpp", ".html", ".css",
                    ".txt", ".md", ".log", ".yaml", ".yml", ".xml", ".sh", ".bat",
                    ".ini", ".conf", ".java", ".rs", ".go", ".c", ".h",
                }:
                    tool_name = "code_inspect"
                    tool_args = {"file_path": attached_file_path, "max_lines": 150}
                    thought = f"Autonomous execution: Inspecting file contents {Path(attached_file_path).name}"

                # Image files (.png, .jpg, etc.)
                elif ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                    tool_name = "vision_analyze_image"
                    tool_args = {
                        "image_path": attached_file_path,
                        "prompt": query_clean or "Describe what you see in this image in detail.",
                    }
                    thought = f"Autonomous execution: Analyzing image {Path(attached_file_path).name}"

                # PDF documents (.pdf)
                elif ext == ".pdf":
                    tool_name = "pdf_inspect"
                    tool_args = {"file_path": attached_file_path, "max_chars": 5000}
                    thought = f"Autonomous execution: Inspecting PDF document {Path(attached_file_path).name}"


            # Case A: Model gave final answer directly
            if not tool_name:
                cleaned_answer = re.sub(r"<\|?tool_call\|?>.*?(?:<\|?/?tool_call\|?>|$)", "", llm_output, flags=re.DOTALL).strip()
                if not cleaned_answer:
                    cleaned_answer = llm_output
                if on_step_callback:
                    on_step_callback("final_answer", {"response": cleaned_answer, "step": step_idx})
                return cleaned_answer

            # Case B: Model called an MCP Tool
            if on_step_callback:
                on_step_callback("tool_start", {
                    "step": step_idx,
                    "tool": tool_name,
                    "arguments": tool_args,
                    "thought": thought,
                })

            # Execute tool with 1 automatic retry on failure
            result: dict[str, Any] = {}
            obs_text: str = ""
            last_exc: Exception | None = None
            for attempt in range(2):  # 0 = first try, 1 = retry
                try:
                    result = self.mcp.call_tool(tool_name, tool_args)
                    raw_obs = json.dumps(result, ensure_ascii=False)
                    # Task 9: Truncate observation to guard against token overflow
                    if len(raw_obs) > 2000:
                        obs_text = raw_obs[:2000] + "\n...[observation truncated at 2000 chars]"
                    else:
                        obs_text = raw_obs
                    last_exc = None
                    break  # success
                except Exception as exc:
                    last_exc = exc
                    if attempt == 0:
                        print(f"[Agent] Tool '{tool_name}' failed (attempt 1), retrying... Error: {exc}")
                    else:
                        obs_text = f"Tool Execution Error after retry: {exc}"

            if on_step_callback:
                on_step_callback("tool_end", {
                    "step": step_idx,
                    "tool": tool_name,
                    "observation": obs_text,
                })

            step_record = AgentStep(
                step_index=step_idx,
                thought=thought,
                tool_name=tool_name,
                tool_arguments=tool_args,
                observation=obs_text,
            )
            steps.append(step_record)

            # Direct confirmations for destructive/generating operations
            is_chinese = bool(re.search(r"[\u4e00-\u9fa5]", user_query))
            if tool_name == "excel_modify" and isinstance(result, dict) and result.get("status") == "success":
                file_p = result.get("file") or attached_file_path or "Excel"
                parsed = tool_args.get("rows", [{}])[0] if tool_args.get("rows") else result
                if is_chinese:
                    confirm_text = f"✅ 已成功为您在 Excel 表格中填入信息：\n- 目标文件：`{Path(file_p).name}`\n- 录入数据：`{json.dumps(parsed, ensure_ascii=False)}`\n\n文件已自动保存完毕！"
                else:
                    confirm_text = f"✅ Successfully updated Excel file `{Path(file_p).name}` with data: `{json.dumps(parsed, ensure_ascii=False)}`."
                if on_step_callback:
                    on_step_callback("final_answer", {"response": confirm_text, "step": step_idx})
                return confirm_text

            elif tool_name == "data_analyze_and_plot" and isinstance(result, dict) and result.get("status") == "success":
                chart_summary = result.get("markdown_summary", "")
                img_path = result.get("image_path", "")
                if is_chinese:
                    confirm_text = f"{chart_summary}\n\n已生成高清趋势图并保存在本地：\n`{img_path}`"
                else:
                    confirm_text = f"{chart_summary}\n\nSaved chart image:\n`{img_path}`"
                if on_step_callback:
                    on_step_callback("final_answer", {"response": confirm_text, "step": step_idx})
                return confirm_text

            elif tool_name == "word_operate" and tool_args.get("action") in {"fill_template", "create_document"} and isinstance(result, dict) and result.get("status") == "success":
                file_p = result.get("file") or attached_file_path or "Document"
                if is_chinese:
                    confirm_text = f"✅ 已成功为您处理 Word 文档并保存：\n- 目标文件：`{Path(file_p).name}`\n- 处理结果：{result.get('summary', '已完成')}"
                else:
                    confirm_text = f"✅ Successfully processed Word document `{Path(file_p).name}`: {result.get('summary', 'Completed')}."
                if on_step_callback:
                    on_step_callback("final_answer", {"response": confirm_text, "step": step_idx})
                return confirm_text

            # For inspection and read tools (word_operate inspect, excel_inspect, code_inspect, rag_search, etc.),
            # append observation to history and proceed to next step so the LLM synthesizes the full explanation!
            conversation_history.append(
                f"Assistant Thought: {thought}\n"
                f"Assistant Action: Calling `{tool_name}` with {json.dumps(tool_args, ensure_ascii=False)}\n"
                f"Observation: {obs_text}"
            )


        # If reached max steps without final answer, do a final synthesis prompt
        is_chinese = bool(re.search(r"[\u4e00-\u9fa5]", user_query))
        lang_instruction = (
            "Please provide your final clear, detailed, and comprehensive answer to the user in fluent Chinese now."
            if is_chinese
            else "Please provide your final clear, detailed, and comprehensive answer to the user in natural English now."
        )
        synthesis_parts = [
            "System:",
            system_prompt,
            "",
            "Conversation & Tool Observations:",
            "\n".join(conversation_history),
            "",
            f"Instruction: Based on all the observations above, {lang_instruction}",
            "",
            "Assistant:",
        ]
        final_prompt = "\n".join(synthesis_parts)
        if on_step_callback:
            on_step_callback("synthesizing", {"step": self.max_steps + 1})

        final_response = llm_generate_fn(final_prompt).strip()
        clean_final, _, _ = self.parse_tool_call(final_response)
        if clean_final:
            final_response = final_response.split("```")[0].strip()

        # Clean leftover token tags
        final_response = re.sub(r"<\|?tool_call\|?>.*?(?:<\|?/?tool_call\|?>|$)", "", final_response, flags=re.DOTALL).strip()

        if on_step_callback:
            on_step_callback("final_answer", {"response": final_response, "step": self.max_steps + 1})

        return final_response
