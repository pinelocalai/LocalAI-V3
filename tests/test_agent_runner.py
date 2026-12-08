from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.agent_runner import AgentRunner
from core.mcp_server import LocalAIMCPServer


def test_agent_runner() -> None:
    print("=== Testing Agent Runner & ReAct Loop ===")
    server = LocalAIMCPServer(root_dir=ROOT_DIR)
    runner = AgentRunner(mcp_server=server, max_steps=3)

    # 1. Test Parsing Various Tool Call Formats
    print("\n[1] Testing tool call formats parsing...")

    # Format A: markdown json code block
    output_a = """I should check the local knowledge base.
```json
{
  "action": "rag_search",
  "action_input": {
    "query": "system architecture"
  }
}
```"""
    tool, args, thought = runner.parse_tool_call(output_a)
    assert tool == "rag_search"
    assert args == {"query": "system architecture"}
    print("  - Format A (Markdown JSON): PASSED")

    # Format B: XML tags
    output_b = """<tool_call>
{"action": "memory_get_profile", "action_input": {}}
</tool_call>"""
    tool, args, thought = runner.parse_tool_call(output_b)
    assert tool == "memory_get_profile"
    assert args == {}
    print("  - Format B (XML Tool Call): PASSED")

    # Format C: Action / Action Input text
    output_c = """Thought: Let's check grammar.
Action: tutor_grammar_check
Action Input: {"text": "he go to school"}"""
    tool, args, thought = runner.parse_tool_call(output_c)
    assert tool == "tutor_grammar_check"
    assert args.get("text") == "he go to school"
    print("  - Format C (ReAct Action text): PASSED")

    # Format D: Direct answer (No tool call)
    output_d = "Hello! I am Mochi, your AI tutor. How can I help you today?"
    tool, args, thought = runner.parse_tool_call(output_d)
    assert tool is None
    assert args == {}
    print("  - Format D (Direct answer without tool): PASSED")

    # Format E: Qwen / Special token tool call with Windows backslashes & <|"|> quotes
    output_e = r'<|tool_call|>call:word_operate{action:<|"|>inspect<|"|>,file_path:<|"|>C:\Users\111\Downloads\CS7080.docx<|"|>}<|tool_call|>'
    tool_e, args_e, thought_e = runner.parse_tool_call(output_e)
    assert tool_e == "word_operate"
    assert args_e.get("action") == "inspect"
    assert "CS7080.docx" in args_e.get("file_path", "")
    print("  - Format E (Qwen <|tool_call|> & <|\"|> quotes): PASSED")

    # Format F: Standalone call:func_name{...}
    output_f = r'call:code_inspect{file_path: "C:\Workspace\main.py", max_lines: 50}'
    tool_f, args_f, thought_f = runner.parse_tool_call(output_f)
    assert tool_f == "code_inspect"
    assert "main.py" in args_f.get("file_path", "")
    print("  - Format F (Standalone call:func): PASSED")

    # 2. Test Multi-Step ReAct Simulation
    print("\n[2] Testing Simulated Multi-Step ReAct Loop...")

    call_count = 0

    def mock_llm(prompt: str) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # Step 1: Model decides to call memory tool
            return """I should first check the user's learning preferences.
```json
{
  "action": "memory_get_profile",
  "action_input": {}
}
```"""
        else:
            # Step 2: Model sees observation and answers directly
            return "Based on your learning preferences, I will provide English spoken tutoring with concise practical feedback!"

    events_captured = []

    def on_step(event: str, data: dict) -> None:
        events_captured.append((event, data))
        print(f"    -> Agent Event: {event} | {data.get('tool') or data.get('step')}")

    system_prompt = runner.build_tool_system_prompt("You are Mochi.")
    final_resp = runner.run_agent_loop(
        user_query="What are my study preferences?",
        system_prompt=system_prompt,
        llm_generate_fn=mock_llm,
        on_step_callback=on_step,
    )

    print(f"\nFinal Agent Response: {final_resp}")
    assert "preferences" in final_resp.lower()
    assert call_count == 2
    assert any(e[0] == "tool_start" for e in events_captured)
    assert any(e[0] == "tool_end" for e in events_captured)

    # 3. Test Word Document Inspection with Qwen Format in Agent Loop
    print("\n[3] Testing Word Document Inspection with Qwen Format in Agent Loop...")
    docx_test_path = ROOT_DIR / "data" / "test_workspace" / "sample_test.docx"
    docx_test_path.parent.mkdir(parents=True, exist_ok=True)
    server.word.create_document(
        output_path=str(docx_test_path),
        title="CS7080 Advanced Computing Syllabus",
        sections=[
            {"heading": "Course Overview", "content": "This course covers neural network architectures and local edge AI deployment."},
            {"heading": "Grading", "content": "Final Project: 60%, Lab Assignments: 40%"},
        ]
    )

    doc_call_count = 0

    def mock_doc_llm(prompt: str) -> str:
        nonlocal doc_call_count
        doc_call_count += 1
        if doc_call_count == 1:
            # Emits the exact Qwen tool calling format that the user encountered
            return rf'<|tool_call|>call:word_operate{{action:<|"|>inspect<|"|>,file_path:<|"|>{docx_test_path}<|"|>}}<|tool_call|>'
        else:
            return "This Word document is the CS7080 Advanced Computing Syllabus. It covers neural network architectures, edge AI, and grading policies."

    doc_events = []
    def on_doc_step(event: str, data: dict) -> None:
        doc_events.append((event, data))
        print(f"    -> Doc Event: {event} | {data.get('tool') or data.get('step')}")

    final_doc_resp = runner.run_agent_loop(
        user_query=f"[Attached File: {docx_test_path}]\nwhat this file say",
        system_prompt=system_prompt,
        llm_generate_fn=mock_doc_llm,
        on_step_callback=on_doc_step,
    )

    print(f"\nFinal Doc Summary Response: {final_doc_resp}")
    assert "syllabus" in final_doc_resp.lower() or "cs7080" in final_doc_resp.lower()
    assert doc_call_count == 2
    assert any(e[0] == "tool_start" and e[1].get("tool") == "word_operate" for e in doc_events)

    print("\n[OK] All Agent Runner tests PASSED successfully!")


if __name__ == "__main__":
    test_agent_runner()
